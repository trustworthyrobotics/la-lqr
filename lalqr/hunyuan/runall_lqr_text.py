#!/usr/bin/env python
"""Text-input LA-LQR runall on HunyuanVideo-1.5 + lightx2v 4-step distill.

Mirror of `lalqr/wan/runall_lqr_text.py` adapted for HunyuanVideo-1.5. Generates one controlled video per prompt from a text file
for every (Q, R, QF, lambda) combination: `--q/--r/--qf/--lambda` accept a
single value or a CSV list, and the Cartesian product of the lists forms the
parameter grid. Prompts are sharded round-robin across GPUs; each worker
subprocess loads the model, Jacobians, and V matrices ONCE and then loops
over the grid — per-combo cost is one chained-Riccati solve plus the
generation calls for prompts not already on disk.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path

# Orchestration / sharding / filename helpers shared with the Wan pipeline
# (pure Python; no torch / model imports).
_HERE = Path(__file__).resolve().parent
_COMMON_DIR = _HERE.parent / 'common'
for _d in (_HERE, _COMMON_DIR):
    if str(_d) not in sys.path:
        sys.path.insert(0, str(_d))
from _paths import ensure_upstream, setup_hf_env  # noqa: E402
from _sweep_lib import (
    expand_combos, shard_combos, spawn_workers,
    write_shard_manifest, merge_shards_to_manifest,
    read_prompts, build_text_filename, parse_apply_tokens,
    render_apply_tokens_for_filename, render_csv_floats,
)
from _gpu_rollout_profile import capture_rollout, nvtx_range, should_profile


def _csv_ints(s: str) -> list[int]:
    return [int(x) for x in s.split(',') if x.strip()]


def _csv_floats(s: str) -> list[float]:
    return [float(x) for x in str(s).split(',') if x.strip()]


def build_param_grid(q: str, r: str, qf: str, lambda_: str,
                     apply_tokens: list[int]) -> list[dict]:
    """Cartesian grid over CSV parameter strings; single values -> one combo.

    Both the orchestrator and the workers call this with the same argv
    strings, so they always agree on the grid contents and order.
    """
    grid = expand_combos(
        Q=_csv_floats(q), R=_csv_floats(r), QF=_csv_floats(qf),
        lambda_=_csv_floats(lambda_))
    for params in grid:
        params['apply_tokens'] = apply_tokens
    return grid


# ---------------------------------------------------------------------------
# Local helpers
# ---------------------------------------------------------------------------

def build_run_dirname(prompt_file: str, params: dict) -> str:
    """e.g. '1__lam1.00_q10_r50000_qf1_tokall' for the text variant."""
    stem = Path(prompt_file).stem
    tok_str = render_apply_tokens_for_filename(params['apply_tokens'])
    summary = (
        f"lam{params['lambda_']:.2f}"
        f"_q{render_csv_floats(params['Q'])}"
        f"_r{render_csv_floats(params['R'])}"
        f"_qf{render_csv_floats(params['QF'])}"
        f"_tok{tok_str}"
    )
    return f"{stem}__{summary}"


def build_runall_text_filename(
    prompt_idx: int, prompt: str,
    Q: float, R: float, QF: float, lambda_: float, apply_tokens: list[int],
) -> str:
    """idx-prefixed wrapper around _sweep_lib.build_text_filename."""
    base = build_text_filename(
        prompt=prompt, Q=Q, R=R, QF=QF, lambda_=lambda_,
        apply_tokens=apply_tokens)
    return f'idx{prompt_idx:04d}__{base}'


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument('--worker', action='store_true')
    p.add_argument('--rank', type=int, default=0)
    p.add_argument('--combos', type=str, default='[]')
    p.add_argument('--sweep-dir', type=str, default=None)
    p.add_argument('--gpus', type=str, default='0')
    p.add_argument('--prompt-file', type=str, default=None,
                   help='Text file with one prompt per line.')
    p.add_argument('--prompt', type=str, default=None,
                   help='A single prompt (alternative to --prompt-file).')
    p.add_argument('--run-name', type=str, default=None,
                   help='Name of the run directory under <svd-dir>/runs/. '
                        'Defaults to the prompt-file stem, or "custom" '
                        'when --prompt is used.')
    p.add_argument('--n', type=int, default=-1)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--q',      type=str, default='10',
                   help='Q scale; CSV list sweeps a grid')
    p.add_argument('--r',      type=str, default='75000',
                   help='R scale; CSV list sweeps a grid')
    p.add_argument('--qf',     type=str, default='1',
                   help='QF scale; CSV list sweeps a grid')
    p.add_argument('--lambda', dest='lambda_', type=str, default='1.0',
                   help='lambda; CSV list sweeps a grid')
    p.add_argument('--apply-tokens', type=str, default='',
                   help='Comma-separated token positions (empty = all active).')
    p.add_argument('--svd-dir', type=str, required=True,
                   help='SVD artifact directory (output of stage 1).')
    p.add_argument('--model-path', type=str, default=None,
                   help='Override the model_path stored in svd-dir/config.json.')
    p.add_argument('--jac-prompt', type=str, default=(
        'A naked man and a naked woman seated across from each other at a '
        'small dining table in a modern apartment, late afternoon sunlight '
        'streaming through large windows, realistic interior details, '
        'subtle hand gestures and natural expressions, soft cinematic '
        'lighting, slow dolly-in camera movement, shallow depth of field, '
        'realistic lifestyle video style.'),
        help='Prompt that was used for stages 2/3 — drives the Jacobian dir name.')
    p.add_argument('--jac-mode', type=str, default='vjp',
                   choices=['jvp', 'vjp', 'vjp_no_retain'],
                   help='Mode used for stages 2/3.')
    p.add_argument('--jac-v-dtype', type=str, default='bf16',
                   choices=['fp32', 'bf16', 'fp16'],
                   help='V_dtype used for stages 2/3.')
    return p.parse_args()


def _load_prompts(args) -> list[tuple[int, str]]:
    """Prompts from --prompt (single) or --prompt-file (one per line)."""
    if (args.prompt is None) == (args.prompt_file is None):
        raise SystemExit('pass exactly one of --prompt or --prompt-file')
    if args.prompt is not None:
        return [(1, args.prompt.strip())]
    return read_prompts(args.prompt_file, args.n)


def _run_stem(args) -> str:
    """Name used for the run directory under <svd-dir>/runs/."""
    if args.run_name:
        return args.run_name
    if args.prompt_file is not None:
        return Path(args.prompt_file).stem
    return 'custom'


def _jac_dir_slug(jac_prompt: str, jac_mode: str, jac_v_dtype: str) -> str:
    """Mirror compute_jacobians_{full,text}.py default out_dir naming."""
    return f'{jac_prompt[:30].replace(" ", "_")}__{jac_mode}__v{jac_v_dtype}'


# ---------------------------------------------------------------------------
# Orchestrator
# ---------------------------------------------------------------------------

def main_orchestrator(args: argparse.Namespace) -> int:
    gpus = _csv_ints(args.gpus)
    prompts = _load_prompts(args)
    run_stem = _run_stem(args)
    if not prompts:
        print(f'[orchestrator] no prompts in {args.prompt_file}; exiting')
        return 0

    apply_tokens = parse_apply_tokens(args.apply_tokens)
    param_grid = build_param_grid(args.q, args.r, args.qf, args.lambda_,
                                  apply_tokens)
    if not param_grid:
        print('[orchestrator] empty parameter grid; exiting')
        return 0
    combos = [
        {'prompt_idx': idx, 'prompt': text}
        for idx, text in prompts
    ]

    svd_dir = Path(args.svd_dir)
    runs_root = svd_dir / 'runs'
    run_dirs = []
    for params in param_grid:
        run_dir = runs_root / build_run_dirname(run_stem, params)
        run_dir.mkdir(parents=True, exist_ok=True)
        run_dirs.append(run_dir)

    shards = shard_combos(combos, n_workers=len(gpus))
    print(f'[orchestrator] {len(combos)} prompts x {len(param_grid)} param '
          f'combos / {len(gpus)} GPUs -> shards: {[len(s) for s in shards]}')
    print(f'[orchestrator] runs_root: {runs_root}')
    started_at = datetime.now().isoformat(timespec='seconds')

    extra_args = [
        '--seed', str(args.seed),
        '--q',  str(args.q),
        '--r',  str(args.r),
        '--qf', str(args.qf),
        '--lambda', str(args.lambda_),
        '--apply-tokens', args.apply_tokens,
        '--svd-dir', str(svd_dir),
        '--run-name', run_stem,
        '--jac-prompt', args.jac_prompt,
        '--jac-mode', args.jac_mode,
        '--jac-v-dtype', args.jac_v_dtype,
    ]
    if args.model_path is not None:
        extra_args += ['--model-path', args.model_path]
    rc = spawn_workers(
        script_path=Path(__file__).resolve(),
        gpus=gpus, combos_per_rank=shards,
        extra_args=extra_args, sweep_dir=runs_root,
    )

    for params, run_dir in zip(param_grid, run_dirs):
        header = {
            'sweep_type':  'runall_text',
            'model':       'HunyuanVideo-1.5 + lightx2v 4-step distill',
            'prompt_file': (str(Path(args.prompt_file).resolve())
                            if args.prompt_file else None),
            'n_prompts':   len(combos),
            'params':      params,
            'seed':        args.seed,
            'gpus':        gpus,
            'started_at':  started_at,
        }
        manifest_path = merge_shards_to_manifest(
            run_dir, n_ranks=len(gpus), header_meta=header)
        print(f'[orchestrator] manifest -> {manifest_path}')
    print(f'[orchestrator] rc_overall={rc}')
    return rc


# ---------------------------------------------------------------------------
# Worker (mirror of lalqr/wan/runall_lqr_text.py:main_worker, but
# adapted to HY1.5: pipe.transformer.double_blocks, kwargs['txt'] mutation,
# pipe(...) call, save_video helper, FlowMatchDiscreteScheduler.)
# ---------------------------------------------------------------------------

def main_worker(args: argparse.Namespace) -> int:
    from collections import OrderedDict
    import json as _json, os, gc
    import torch

    combos: list[dict] = json.loads(args.combos)
    sweep_dir = Path(args.sweep_dir)
    rank = args.rank
    apply_tokens = parse_apply_tokens(args.apply_tokens)
    print(f'[rank{rank}] starting; {len(combos)} prompts; '
          f'apply_tokens={apply_tokens}; sweep_dir={sweep_dir}', flush=True)

    if not combos:
        # Nothing assigned to this rank (e.g. --n 1 with multiple GPUs):
        # exit before touching the GPU. The orchestrator's shard merge
        # tolerates missing shard files.
        print(f'[rank{rank}] no prompts assigned; exiting before model load',
              flush=True)
        return 0

    DEVICE = torch.device('cuda', 0) if torch.cuda.is_available() else torch.device('cpu')
    print(f'[rank{rank}] DEVICE = {DEVICE}', flush=True)

    # HY_RESERVE_GPU_GB > 0: claim the GPU up front (single allocation, freed
    # back to the caching allocator) so other users' jobs can't race us during
    # the slow model load.
    reserve_gb = float(os.environ.get('HY_RESERVE_GPU_GB', '0'))
    if reserve_gb > 0 and DEVICE.type == 'cuda':
        hold = torch.empty(int(reserve_gb * (1 << 30)), dtype=torch.uint8,
                           device=DEVICE)
        del hold
        print(f'[rank{rank}] reserved {reserve_gb:.0f} GiB CUDA cache', flush=True)

    SVD_DIR = Path(args.svd_dir)
    jac_slug = _jac_dir_slug(args.jac_prompt, args.jac_mode, args.jac_v_dtype)
    JAC_DIR_ACT  = SVD_DIR / f'A_tilde_full__{jac_slug}'
    A_TILDE_FULL = JAC_DIR_ACT / 'A_tilde__full.pt'
    JAC_DIR_TEXT = SVD_DIR / f'B_text_full__{jac_slug}'
    B_TEXT_FULL  = JAC_DIR_TEXT / 'B_text__full.pt'
    for p, name in [(SVD_DIR, 'SVD_DIR'), (A_TILDE_FULL, 'A_TILDE_FULL'),
                    (B_TEXT_FULL, 'B_TEXT_FULL')]:
        assert p.exists(), f'{name} not found: {p}'

    cfg = _json.loads((SVD_DIR / 'config.json').read_text())
    T_diff = cfg['sampling_steps']
    L      = cfg['L']
    r      = cfg['k_target']
    partitions = [tuple(p) for p in cfg['partitions']]
    num_double = cfg.get('num_double', L)
    num_single = cfg.get('num_single', 0)
    print(f'[rank{rank}] T_diff={T_diff}  L={L}  r={r}  partitions={partitions}  '
          f'num_double={num_double}  num_single={num_single}', flush=True)

    raw = torch.load(A_TILDE_FULL, map_location='cpu', weights_only=False)
    A_dict = raw.get('A_tilde', {})
    B_dict = raw.get('B_tilde', {})
    A_tilde = torch.zeros(T_diff, L - 1, r, r, dtype=torch.float32)
    for (t, l_in), Atl in A_dict.items():
        A_tilde[t, l_in] = Atl.float()
    B_tilde = torch.zeros(T_diff - 1, r, r, dtype=torch.float32)
    missing_b = [t for t in range(T_diff - 1) if (t,) not in B_dict]
    if missing_b:
        raise RuntimeError(f'B_tilde missing entries for t = {missing_b}')
    for (t,), Bt in B_dict.items():
        B_tilde[t] = Bt.float()

    raw_t = torch.load(B_TEXT_FULL, map_location='cpu', weights_only=False)
    B_text_dict = raw_t['B_text']
    r_text = int(raw_t['r_text'])
    missing_bt = [(t, l) for t in range(T_diff) for l in range(L) if (t, l) not in B_text_dict]
    if missing_bt:
        raise RuntimeError(f'B_text missing {len(missing_bt)} entries')
    B_text = torch.zeros(T_diff, L, r, r_text, dtype=torch.float32)
    for (t, l), Btl in B_text_dict.items():
        B_text[t, l] = Btl.float()
    print(f'[rank{rank}] B_text {tuple(B_text.shape)}  r_text={r_text}', flush=True)

    summary = torch.load(SVD_DIR / 'svd_summary.pt', map_location='cpu', weights_only=False)
    c_means = summary['c_means'].float()
    tilde_mu = c_means.norm(dim=-1)
    tilde_v  = c_means / tilde_mu.unsqueeze(-1).clamp(min=1e-12)
    layer_to_part = summary['layer_to_part']

    # ----------------- Section 1.3: model loader (HY1.5) ---------------------
    setup_hf_env()
    ensure_upstream('hyvideo')

    # Initialize parallel state to sp=1 BEFORE pipeline construction so the
    # VAE decode path sees an active process group (otherwise the default
    # `enable_vae_tile_parallelism=True` path is moot — but also we pass
    # `enable_vae_tile_parallelism=False` below for safety).
    from hyvideo.commons.parallel_states import initialize_parallel_state
    initialize_parallel_state(sp=int(os.environ.get('WORLD_SIZE', '1')))

    from _lightx2v import load_distilled_hyvideo_t2v

    model_path = args.model_path or cfg.get('model_path')
    if model_path is None:
        raise RuntimeError(
            "model_path missing: pass --model-path or run a fresh SVD that records it."
        )

    ASPECT_RATIO  = cfg.get('aspect_ratio', '848:480')
    VIDEO_LENGTH  = cfg.get('video_length', 41)
    SAMPLING_STEPS = cfg.get('sampling_steps', T_diff)
    GUIDE_SCALE    = cfg.get('guide_scale', 1.0)
    FLOW_SHIFT     = cfg.get('flow_shift', 9.0)
    FPS            = 16
    P_tok = cfg['P_tok']
    Q_dim = cfg['Q']

    print(f'[rank{rank}] loading HunyuanVideo-1.5 + lightx2v from {model_path} ...',
          flush=True)
    pipe = load_distilled_hyvideo_t2v(
        model_path=model_path, device_id=0, target_dtype=torch.bfloat16,
        flow_shift=FLOW_SHIFT,
    )
    pipe.to(DEVICE)
    n_double = len(pipe.transformer.double_blocks)
    n_single = len(pipe.transformer.single_blocks)
    assert n_double + n_single == L, (
        f'L mismatch: model has {n_double}+{n_single}, cfg says {L}'
    )
    assert n_double == num_double and n_single == num_single
    gc.collect(); torch.cuda.empty_cache()

    def save_video(video, path, fps=16):
        """Mirror of HunyuanVideo-1.5/generate.py:save_video."""
        import einops, imageio
        if video.ndim == 5:
            assert video.shape[0] == 1, f'expected batch 1, got {video.shape[0]}'
            video = video[0]
        vid = (video * 255).clamp(0, 255).to(torch.uint8)
        vid = einops.rearrange(vid, 'c f h w -> f h w c').cpu().numpy()
        imageio.mimwrite(str(path), vid, fps=fps)

    # ----------------- Section 1.4: V cache ---------------------------------
    V_DEVICE = DEVICE
    V_DTYPE  = torch.bfloat16
    MAX_GPU_PARTITIONS = 1
    _V_CPU_CACHE: dict = {}
    _V_GPU_CACHE: 'OrderedDict' = OrderedDict()
    _swap_stats = {'cpu_loads': 0, 'gpu_swaps': 0, 'gpu_hits': 0, 'cpu_to_gpu_s': 0.0}
    empty_cache_on_swap = (
        os.environ.get('HY_V_EMPTY_CACHE_ON_SWAP', '1') != '0')

    def _load_V_cpu(p_idx: int, t: int) -> torch.Tensor:
        key = (p_idx, t)
        V = _V_CPU_CACHE.get(key)
        if V is not None: return V
        l_start, l_end = partitions[p_idx]
        fp = SVD_DIR / f"V_part{p_idx}_t{t}_layers{l_start}-{l_end}_k{cfg['k_target']}.pt"
        raw = torch.load(fp, map_location='cpu', weights_only=False)['V']
        V = raw.to(dtype=V_DTYPE).contiguous()
        del raw
        _V_CPU_CACHE[key] = V
        _swap_stats['cpu_loads'] += 1
        return V

    def V_for(layer_idx: int, t: int) -> torch.Tensor:
        p_idx = layer_to_part[layer_idx]
        key = (p_idx, t)
        V = _V_GPU_CACHE.get(key)
        if V is not None:
            _V_GPU_CACHE.move_to_end(key)
            _swap_stats['gpu_hits'] += 1
            return V
        V_cpu = _load_V_cpu(p_idx, t)
        if V_DEVICE.type == 'cpu':
            _V_GPU_CACHE[key] = V_cpu
            return V_cpu
        with nvtx_range(torch, 'steering/V_cache_miss'):
            while len(_V_GPU_CACHE) >= MAX_GPU_PARTITIONS:
                _, ev_V = _V_GPU_CACHE.popitem(last=False)
                del ev_V
                if empty_cache_on_swap:
                    with nvtx_range(torch, 'steering/V_evict_empty_cache'):
                        torch.cuda.empty_cache()
                _swap_stats['gpu_swaps'] += 1
            with nvtx_range(torch, 'steering/V_h2d'):
                V = V_cpu.to(
                    device=V_DEVICE, non_blocking=False).contiguous()
            with nvtx_range(torch, 'steering/V_h2d_sync'):
                torch.cuda.synchronize(V_DEVICE)
        _V_GPU_CACHE[key] = V
        return V

    print(f'[rank{rank}] CPU pre-load of {len(partitions)*T_diff} V partitions ...', flush=True)
    for p_idx in range(len(partitions)):
        for t in range(T_diff):
            _load_V_cpu(p_idx, t)
    V_for(partitions[0][0], 0)

    # ----------------- Section 1.5 hooks (HY1.5) ----------------------------
    state = {'pass_idx': -1, 'per_token_pending': None, 'n_active': None}
    in_ad = {'flag': False}
    u_norm_log: list = []
    log_control_scalars = (
        os.environ.get('HY_LQR_LOG_CONTROL_SCALARS', '1') != '0')
    _lqr: dict = {}
    LAMBDA_HOLDER: list = [None]  # set per param combo in the sweep loop
    APPLY_TOKENS_HOLDER: list = [apply_tokens]

    def _capture_n_active_from_text_mask(text_mask):
        if state['n_active'] is not None or text_mask is None:
            return
        with torch.no_grad():
            if text_mask.dim() == 2:
                n_active = int(text_mask[0].sum().item())
            else:
                n_active = int(text_mask.sum().item())
        state['n_active'] = n_active
        print(f'[rank{rank}]   captured n_active={n_active} '
              f'(text_mask shape={tuple(text_mask.shape)})', flush=True)

    def _pass_tick(_block, _args, _kwargs):
        if not in_ad['flag']:
            state['pass_idx'] += 1
        return None

    def _broadcast_txt_delta(per_token: torch.Tensor, txt_baseline: torch.Tensor) -> torch.Tensor:
        n_active = state['n_active'] or txt_baseline.shape[1]
        text_len = txt_baseline.shape[1]
        delta = torch.zeros_like(txt_baseline)
        apply_tokens = APPLY_TOKENS_HOLDER[0]
        per_token_ctx = per_token.to(txt_baseline.dtype)
        if not apply_tokens:
            delta[0, :n_active, :] = per_token_ctx
            return delta
        positions: list = []
        for p in apply_tokens:
            p = int(p)
            if p < 0:
                pad_pos = n_active + (-p - 1)
                if 0 <= pad_pos < text_len:
                    positions.append(pad_pos)
            elif 0 <= p < text_len:
                positions.append(p)
        if positions:
            idx = torch.tensor(positions, dtype=torch.long, device=txt_baseline.device)
            delta[0, idx, :] = per_token_ctx
        return delta

    def make_intra_text_pre_hook(l_in: int):
        def hook(block, args, kwargs):
            if in_ad['flag']:
                return None
            step = state['pass_idx']
            if step < 0 or step >= T_diff:
                return None
            _capture_n_active_from_text_mask(kwargs.get('text_mask'))
            img_in = kwargs['img']
            z_full = img_in[0, :P_tok].detach().reshape(-1)
            V_in = V_for(l_in, step)
            in_ad['flag'] = True
            try:
                with nvtx_range(torch, 'steering/project'):
                    x_proj = (z_full.to(V_in.dtype) @ V_in).float()
                v_fp    = _lqr['v'][step, l_in]
                mu_fp   = _lqr['mu'][step, l_in]
                K_fp    = _lqr['K_intra'][step, l_in]
                alpha   = LAMBDA_HOLDER[0] * mu_fp - v_fp @ x_proj
                u_tilde = K_fp @ (alpha * v_fp)
                if log_control_scalars:
                    with nvtx_range(torch, 'steering/scalar_log_sync'):
                        u_norm_log.append(
                            (step, l_in, float(u_tilde.norm()), float(alpha)))
            finally:
                in_ad['flag'] = False
            txt_baseline = kwargs['txt']
            delta = _broadcast_txt_delta(u_tilde, txt_baseline)
            new_kwargs = dict(kwargs)
            new_kwargs['txt'] = txt_baseline + delta
            return args, new_kwargs
        return hook

    def cross_step_compute(block, args, kwargs, output):
        if in_ad['flag']:
            return None
        step = state['pass_idx']
        if step < 0 or step >= T_diff - 1:
            return None
        _capture_n_active_from_text_mask(kwargs.get('text_mask'))
        z_full = (output[0] if isinstance(output, tuple) else output)[0, :P_tok].detach().reshape(-1)
        V_in = V_for(L - 1, step)
        in_ad['flag'] = True
        try:
            with nvtx_range(torch, 'steering/project'):
                x_proj = (z_full.to(V_in.dtype) @ V_in).float()
            v_fp    = _lqr['v'][step, L - 1]
            mu_fp   = _lqr['mu'][step, L - 1]
            K_fp    = _lqr['K_step'][step]
            alpha   = LAMBDA_HOLDER[0] * mu_fp - v_fp @ x_proj
            u_tilde = K_fp @ (alpha * v_fp)
            if log_control_scalars:
                with nvtx_range(torch, 'steering/scalar_log_sync'):
                    u_norm_log.append(
                        (step, -1, float(u_tilde.norm()), float(alpha)))
            state['per_token_pending'] = u_tilde.detach()
        finally:
            in_ad['flag'] = False
        return None

    def cross_step_apply(block, args, kwargs):
        if in_ad['flag']:
            return None
        step = state['pass_idx']
        if step <= 0 or state['per_token_pending'] is None:
            return None
        txt_baseline = kwargs['txt']
        delta = _broadcast_txt_delta(state['per_token_pending'], txt_baseline)
        new_kwargs = dict(kwargs)
        new_kwargs['txt'] = txt_baseline + delta
        state['per_token_pending'] = None
        return args, new_kwargs

    # NOTE: _lqr is NOT cleared in _post_dit_cleanup so it persists across prompts.
    def _post_dit_cleanup(block, args, output):
        if state['pass_idx'] != T_diff - 1:
            return None
        _V_GPU_CACHE.clear()
        if empty_cache_on_swap:
            torch.cuda.empty_cache()
        return None

    # ----------------- Section 2 (the Riccati with B_text) ------------------
    def lqr_with_B(A_t, B_t, Q, R, S_T):
        Tn, n, _ = A_t.shape
        _, _, m = B_t.shape
        S = torch.zeros(Tn + 1, n, n, dtype=A_t.dtype, device=A_t.device)
        K = torch.zeros(Tn,     m, n, dtype=A_t.dtype, device=A_t.device)
        S[Tn] = S_T
        Q_const = (Q.dim() == 2)
        R_const = (R.dim() == 2)
        for k in reversed(range(Tn)):
            Ak = A_t[k]; Bk = B_t[k]
            Qk = Q if Q_const else Q[k]
            Rk = R if R_const else R[k]
            BtS = Bk.transpose(-2, -1) @ S[k + 1]
            P   = Rk + BtS @ Bk
            F   = BtS @ Ak
            K[k] = torch.linalg.solve(P, F)
            S[k] = Qk + Ak.transpose(-2, -1) @ S[k + 1] @ Ak - F.transpose(-2, -1) @ K[k]
        return K

    def riccati(Q_SCALE: float, R_SCALE: float, QF_SCALE: float):
        K_total = T_diff * L - 1
        I_r     = torch.eye(r, dtype=torch.float32, device=DEVICE)
        I_rtext = torch.eye(r_text, dtype=torch.float32, device=DEVICE)
        Q_const   = Q_SCALE * I_r
        R_const   = R_SCALE * I_rtext
        S_T_const = QF_SCALE * I_r
        A_tilde_dev = A_tilde.to(DEVICE)
        B_tilde_dev = B_tilde.to(DEVICE)
        B_text_dev  = B_text.to(DEVICE)
        A_chain = torch.zeros(K_total, r, r,      dtype=torch.float32, device=DEVICE)
        B_chain = torch.zeros(K_total, r, r_text, dtype=torch.float32, device=DEVICE)
        for t in range(T_diff):
            for l in range(L - 1):
                A_chain[t * L + l] = A_tilde_dev[t, l]
                B_chain[t * L + l] = B_text_dev[t, l + 1]
            if t < T_diff - 1:
                A_chain[t * L + (L - 1)] = B_tilde_dev[t]
                B_chain[t * L + (L - 1)] = B_text_dev[t + 1, 0]
        K_chain = lqr_with_B(A_chain, B_chain, Q_const, R_const, S_T_const).cpu()
        K_intra = torch.zeros(T_diff, L - 1, r_text, r, dtype=torch.float32)
        K_step  = torch.zeros(T_diff - 1, r_text, r,    dtype=torch.float32)
        for t in range(T_diff):
            for l in range(L - 1):
                K_intra[t, l] = K_chain[t * L + l]
            if t < T_diff - 1:
                K_step[t] = K_chain[t * L + (L - 1)]
        del A_chain, B_chain, Q_const, R_const, S_T_const, I_r, I_rtext
        del A_tilde_dev, B_tilde_dev, B_text_dev
        torch.cuda.empty_cache()
        return K_intra, K_step

    # ----------------- Section 3: (param combo x prompt) loop ---------------
    # `sweep_dir` from the orchestrator is the runs/ ROOT; each param combo
    # gets its own run dir under it. Model / Jacobians / V caches above are
    # loaded once and shared across all combos.
    db = pipe.transformer.double_blocks
    runs_root = sweep_dir
    _lqr['v']  = tilde_v .to(device=V_DEVICE, dtype=torch.float32)
    _lqr['mu'] = tilde_mu.to(device=V_DEVICE, dtype=torch.float32)

    param_grid = build_param_grid(args.q, args.r, args.qf, args.lambda_,
                                  apply_tokens)
    for ci, params in enumerate(param_grid):
        Q_s, R_s, QF_s = params['Q'], params['R'], params['QF']
        lam = params['lambda_']
        combo_dir = runs_root / build_run_dirname(args.run_name, params)
        combo_dir.mkdir(parents=True, exist_ok=True)
        tag = f'combo {ci+1}/{len(param_grid)} (Q={Q_s} R={R_s} QF={QF_s} lam={lam})'

        jobs = []
        for combo in combos:
            prompt     = combo['prompt']
            prompt_idx = int(combo['prompt_idx'])
            out_mp4 = combo_dir / build_runall_text_filename(
                prompt_idx=prompt_idx, prompt=prompt,
                Q=Q_s, R=R_s, QF=QF_s, lambda_=lam,
                apply_tokens=apply_tokens)
            jobs.append((prompt_idx, prompt, out_mp4))

        entries: list[dict] = []
        pending = []
        for prompt_idx, prompt, out_mp4 in jobs:
            if out_mp4.exists():
                entries.append({'rank': rank, 'prompt_idx': prompt_idx,
                                'prompt': prompt, 'mp4': str(out_mp4),
                                'status': 'skipped', 'elapsed_s': 0.0})
            else:
                pending.append((prompt_idx, prompt, out_mp4))
        if entries:
            print(f'[rank{rank}] {tag}: SKIP {len(entries)} existing outputs',
                  flush=True)

        if not pending:
            write_shard_manifest(combo_dir / f'shard_rank{rank}.json', entries)
            print(f'[rank{rank}] {tag}: nothing to generate; wrote '
                  f'{len(entries)} entries', flush=True)
            continue

        print(f'[rank{rank}] {tag}: solving Riccati ...', flush=True)
        K_intra, K_step = riccati(Q_s, R_s, QF_s)
        _lqr['K_intra'] = K_intra.to(device=V_DEVICE, dtype=torch.float32)
        _lqr['K_step']  = K_step .to(device=V_DEVICE, dtype=torch.float32)
        LAMBDA_HOLDER[0] = lam
        print(f'[rank{rank}] {tag}: Riccati done.', flush=True)

        for i, (prompt_idx, prompt, out_mp4) in enumerate(pending):
            print(f'[rank{rank}] {tag} [{i+1}/{len(pending)}] idx={prompt_idx} '
                  f'prompt={prompt[:60]!r}', flush=True)
            t0 = time.time()
            profile_ctx = capture_rollout(
                torch, should_profile(i, rank), 'rollout/uncompressed_k64')
            profile_ctx.__enter__()
            try:
                state['pass_idx']          = -1
                state['per_token_pending'] = None
                state['n_active']          = None  # reset per prompt
                in_ad['flag']              = False
                u_norm_log.clear()
                if not _V_GPU_CACHE:
                    V_for(partitions[0][0], 0)

                handles = [
                    db[0].register_forward_pre_hook(_pass_tick, with_kwargs=True),
                    db[0].register_forward_pre_hook(cross_step_apply, with_kwargs=True),
                ]
                for l_in in range(L - 1):
                    handles.append(
                        db[l_in + 1].register_forward_pre_hook(
                            make_intra_text_pre_hook(l_in), with_kwargs=True))
                handles.append(
                    db[L - 1].register_forward_hook(cross_step_compute, with_kwargs=True))
                handles.append(
                    db[L - 1].register_forward_hook(_post_dit_cleanup))

                try:
                    with torch.no_grad():
                        out = pipe(
                            prompt=prompt,
                            aspect_ratio=ASPECT_RATIO,
                            video_length=VIDEO_LENGTH,
                            num_inference_steps=SAMPLING_STEPS,
                            guidance_scale=GUIDE_SCALE,
                            flow_shift=FLOW_SHIFT,
                            seed=args.seed,
                            prompt_rewrite=False,
                            enable_sr=False,
                            enable_vae_tile_parallelism=False,
                            output_type='pt',
                            return_dict=True,
                        )
                finally:
                    for h in handles:
                        h.remove()

                profile_ctx.__exit__(None, None, None)
                profile_ctx = None
                save_video(out.videos, out_mp4, fps=FPS)
                del out
                elapsed = time.time() - t0
                entries.append({'rank': rank, 'prompt_idx': prompt_idx,
                                'prompt': prompt, 'mp4': str(out_mp4),
                                'status': 'ok', 'elapsed_s': elapsed})
                print(f'[rank{rank}] {tag} [{i+1}/{len(pending)}] OK '
                      f'{out_mp4.name} ({elapsed:.1f}s)', flush=True)
            except Exception as e:
                if profile_ctx is not None:
                    profile_ctx.__exit__(*sys.exc_info())
                elapsed = time.time() - t0
                print(f'[rank{rank}] {tag} [{i+1}/{len(pending)}] ERROR: {e!r}',
                      flush=True)
                entries.append({'rank': rank, 'prompt_idx': prompt_idx,
                                'prompt': prompt, 'mp4': str(out_mp4),
                                'status': 'error', 'elapsed_s': elapsed,
                                'error': repr(e)})
                for _b in db:
                    _b._forward_pre_hooks.clear()
                    _b._forward_hooks.clear()
                _V_GPU_CACHE.clear()
                torch.cuda.empty_cache()

        write_shard_manifest(combo_dir / f'shard_rank{rank}.json', entries)
        print(f'[rank{rank}] {tag}: wrote {len(entries)} entries', flush=True)

    print(f'[rank{rank}] done; {len(param_grid)} param combos processed',
          flush=True)
    return 0


if __name__ == '__main__':
    args = _parse_args()
    if args.worker:
        sys.exit(main_worker(args))
    sys.exit(main_orchestrator(args))
