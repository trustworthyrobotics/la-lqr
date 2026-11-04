#!/usr/bin/env python
"""Text-input LQR runall for distilled and native Wan2.1.

CSV values for Q, R, QF, and lambda form a Cartesian parameter grid. The
legacy/default ``--shard-axis prompt`` mode assigns prompts to GPU workers and
runs every parameter tuple on each assigned prompt. ``--shard-axis flat``
instead distributes the full (parameter tuple, prompt) product over GPUs.
Each worker loads the model and optimized ambient detector banks only once.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path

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


def _csv_ints(s: str) -> list[int]:
    return [int(x) for x in s.split(',') if x.strip()]


def _csv_floats(s: str) -> list[float]:
    return [float(x) for x in str(s).split(',') if x.strip()]


def build_param_grid(q: str, r: str, qf: str, lambda_: str,
                     apply_tokens: list[int]) -> list[dict]:
    """Build the Cartesian grid encoded by four comma-separated arguments."""
    grid = expand_combos(
        Q=_csv_floats(q), R=_csv_floats(r), QF=_csv_floats(qf),
        lambda_=_csv_floats(lambda_))
    for params in grid:
        params['apply_tokens'] = apply_tokens
    return grid


def build_work_items(
    prompts: list[tuple[int, str]],
    param_grid: list[dict],
    shard_axis: str,
) -> list[dict]:
    """Build prompt-only or flattened parameter/prompt worker assignments."""
    prompt_items = [
        {'prompt_idx': idx, 'prompt': text}
        for idx, text in prompts
    ]
    if shard_axis == 'prompt':
        return prompt_items
    if shard_axis == 'flat':
        return [
            {**prompt_item, 'param_idx': param_idx}
            for param_idx in range(len(param_grid))
            for prompt_item in prompt_items
        ]
    raise ValueError(f'unsupported shard axis: {shard_axis!r}')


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


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument('--worker', action='store_true')
    p.add_argument('--rank', type=int, default=0)
    p.add_argument('--combos', type=str, default='[]')
    p.add_argument('--combos-file', type=str, default=None,
                   help='JSON worker assignments file (avoids argv limits).')
    p.add_argument('--sweep-dir', type=str, default=None)
    p.add_argument('--shard-axis', choices=['prompt', 'flat'], default='prompt',
                   help='Shard prompts (legacy) or flattened '
                        '(parameter-combination, prompt) jobs.')
    p.add_argument('--gpus', type=str, default='0')
    p.add_argument('--model-variant',
                   choices=['t2v-14B-lightx2v', 't2v-1.3B'],
                   default='t2v-14B-lightx2v')
    p.add_argument('--model-path', type=str, default=None,
                   help='Local checkpoint directory for native t2v-1.3B.')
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
                   help='Q scale; CSV list sweeps a grid.')
    p.add_argument('--r',      type=str, default='50000',
                   help='R scale; CSV list sweeps a grid.')
    p.add_argument('--qf',     type=str, default='1',
                   help='QF scale; CSV list sweeps a grid.')
    p.add_argument('--lambda', dest='lambda_', type=str, default='1',
                   help='lambda; CSV list sweeps a grid.')
    p.add_argument('--apply-tokens', type=str, default='',
                   help='Comma-separated token positions (empty = all active).')
    p.add_argument('--sampling-steps', type=int, default=-1,
                   help='Rollout horizon. -1 uses the artifact horizon; '
                        'compressed one-step artifacts may be broadcast over 50.')
    p.add_argument('--svd-dir', type=str, required=True,
                   help='SVD artifact directory (output of stage 1).')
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
    return p.parse_args(argv)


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
    if not gpus or any(gpu < 0 for gpu in gpus):
        raise ValueError(f'--gpus must contain CUDA device indices; got {gpus}')
    if len(gpus) != len(set(gpus)):
        raise ValueError(f'--gpus contains duplicate devices: {gpus}')
    prompts = _load_prompts(args)
    run_stem = _run_stem(args)
    if not prompts:
        print(f'[orchestrator] no prompts in {args.prompt_file}; exiting')
        return 0

    apply_tokens = parse_apply_tokens(args.apply_tokens)
    param_grid = build_param_grid(
        args.q, args.r, args.qf, args.lambda_, apply_tokens)
    if not param_grid:
        print('[orchestrator] empty parameter grid; exiting')
        return 0
    work_items = build_work_items(prompts, param_grid, args.shard_axis)

    svd_dir = Path(args.svd_dir)
    runs_root = svd_dir / 'runs'
    run_dirs = []
    for params in param_grid:
        run_dir = runs_root / build_run_dirname(run_stem, params)
        run_dir.mkdir(parents=True, exist_ok=True)
        run_dirs.append(run_dir)

    shards = shard_combos(work_items, n_workers=len(gpus))
    if args.shard_axis == 'flat':
        print(f'[orchestrator] {len(prompts)} prompts x {len(param_grid)} '
              f'param combos = {len(work_items)} flat jobs / {len(gpus)} GPUs '
              f'-> shards: {[len(s) for s in shards]}')
    else:
        print(f'[orchestrator] {len(prompts)} prompts x {len(param_grid)} '
              f'param combos / {len(gpus)} GPUs -> prompt shards: '
              f'{[len(s) for s in shards]}')
    print(f'[orchestrator] runs_root: {runs_root}')
    started_at = datetime.now().isoformat(timespec='seconds')

    extra_args = [
        '--seed', str(args.seed),
        '--q',  str(args.q),
        '--r',  str(args.r),
        '--qf', str(args.qf),
        '--lambda', str(args.lambda_),
        '--apply-tokens', args.apply_tokens,
        '--sampling-steps', str(args.sampling_steps),
        '--model-variant', args.model_variant,
        '--svd-dir', str(svd_dir),
        '--run-name', run_stem,
        '--jac-prompt', args.jac_prompt,
        '--jac-mode', args.jac_mode,
        '--jac-v-dtype', args.jac_v_dtype,
        '--shard-axis', args.shard_axis,
    ]
    if args.model_path is not None:
        extra_args += ['--model-path', args.model_path]
    rc = spawn_workers(
        script_path=Path(__file__).resolve(),
        gpus=gpus, combos_per_rank=shards,
        extra_args=extra_args, sweep_dir=runs_root,
        combos_via_file=(args.shard_axis == 'flat'),
    )

    for params, run_dir in zip(param_grid, run_dirs):
        header = {
            'sweep_type':  'runall_text_ambient_detector_grid',
            'prompt_file': (str(Path(args.prompt_file).resolve())
                            if args.prompt_file else None),
            'n_prompts':   len(prompts),
            'n_flat_jobs': len(prompts) * len(param_grid),
            'shard_axis':  args.shard_axis,
            'params':      params,
            'seed':        args.seed,
            'gpus':        gpus,
            'model_variant': args.model_variant,
            'started_at':  started_at,
        }
        manifest_path = merge_shards_to_manifest(
            run_dir, n_ranks=len(gpus), header_meta=header)
        print(f'[orchestrator] manifest -> {manifest_path}')
    print(f'[orchestrator] rc_overall={rc}')
    return rc


# ---------------------------------------------------------------------------
# Worker (mirror of sweep_lqr_text_wan_2_1_lightx2v.py main_worker, but
# Riccati is hoisted, _lqr persists across prompts, and n_active resets per
# prompt because text padding may differ.)
# ---------------------------------------------------------------------------

def main_worker(args: argparse.Namespace) -> int:
    from collections import OrderedDict
    import json as _json, os, gc

    if args.combos_file is not None:
        combos: list[dict] = json.loads(Path(args.combos_file).read_text())
    else:
        combos = json.loads(args.combos)
    sweep_dir = Path(args.sweep_dir)
    rank = args.rank
    apply_tokens = parse_apply_tokens(args.apply_tokens)
    item_label = 'flat jobs' if args.shard_axis == 'flat' else 'prompts'
    print(f'[rank{rank}] starting; {len(combos)} {item_label}; '
          f'apply_tokens={apply_tokens}; sweep_dir={sweep_dir}', flush=True)

    if not combos:
        # Clear old per-rank shards so a rerun with more GPUs cannot merge
        # stale entries from an earlier sharding layout.
        empty_param_grid = build_param_grid(
            args.q, args.r, args.qf, args.lambda_, apply_tokens)
        for params in empty_param_grid:
            combo_dir = sweep_dir / build_run_dirname(
                args.run_name, params)
            combo_dir.mkdir(parents=True, exist_ok=True)
            write_shard_manifest(
                combo_dir / f'shard_rank{rank}.json', [])
        print(f'[rank{rank}] no {item_label} assigned; exiting before model load',
              flush=True)
        return 0

    import torch

    DEVICE = torch.device('cuda', 0) if torch.cuda.is_available() else torch.device('cpu')
    print(f'[rank{rank}] DEVICE = {DEVICE}', flush=True)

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
    T_id = int(cfg['sampling_steps'])
    T_diff = (
        args.sampling_steps
        if args.sampling_steps and args.sampling_steps > 0
        else T_id
    )
    time_bucketed = bool(cfg.get('time_bucketed', False))
    representative_steps = [
        int(x) for x in cfg.get('representative_steps', range(T_id))
    ]
    if time_bucketed:
        if len(representative_steps) != T_id or representative_steps[0] != 0:
            raise ValueError(
                f'invalid representative_steps={representative_steps} '
                f'for T_id={T_id}'
            )
        if representative_steps[-1] >= T_diff:
            raise ValueError(
                f'last representative {representative_steps[-1]} is outside '
                f'the T_diff={T_diff} rollout'
            )
        step_to_id = [
            max(
                i for i, representative in enumerate(representative_steps)
                if representative <= step
            )
            for step in range(T_diff)
        ]
    else:
        if T_id not in (1, T_diff):
            raise ValueError(
                f'artifact horizon T_id={T_id} cannot drive rollout '
                f'T_diff={T_diff}; use matching exact artifacts, T_id=1 '
                f'compressed artifacts, or time-bucketed artifacts'
            )
        step_to_id = [0] * T_diff if T_id == 1 else list(range(T_diff))
    L      = cfg['L']
    r      = cfg['k_target']
    partitions = [tuple(p) for p in cfg['partitions']]
    print(f'[rank{rank}] T_diff={T_diff} T_id={T_id}  L={L}  r={r}  '
          f'partitions={partitions}  '
          f'representatives={representative_steps if time_bucketed else "none"}',
          flush=True)

    raw = torch.load(A_TILDE_FULL, map_location='cpu', weights_only=False)
    A_dict = raw.get('A_tilde', {})
    B_dict = raw.get('B_tilde', {})
    missing_a = [
        (t, l) for t in range(T_id) for l in range(L - 1)
        if (t, l) not in A_dict
    ]
    if missing_a:
        raise RuntimeError(f'A_tilde missing {len(missing_a)} entries')
    A_tilde = torch.zeros(T_diff, L - 1, r, r, dtype=torch.float32)
    for step, step_id in enumerate(step_to_id):
        for l_in in range(L - 1):
            A_tilde[step, l_in] = A_dict[(step_id, l_in)].float()
    B_tilde = torch.zeros(T_diff - 1, r, r, dtype=torch.float32)
    if T_id > 1 and not time_bucketed:
        missing_b = [t for t in range(T_id - 1) if (t,) not in B_dict]
        if missing_b:
            raise RuntimeError(f'B_tilde missing entries for t = {missing_b}')
        for (t,), Bt in B_dict.items():
            B_tilde[t] = Bt.float()

    raw_t = torch.load(B_TEXT_FULL, map_location='cpu', weights_only=False)
    B_text_dict = raw_t['B_text']
    r_text = int(raw_t['r_text'])
    missing_bt = [
        (t, l) for t in range(T_id) for l in range(L)
        if (t, l) not in B_text_dict
    ]
    if missing_bt:
        raise RuntimeError(f'B_text missing {len(missing_bt)} entries')
    B_text = torch.zeros(T_diff, L, r, r_text, dtype=torch.float32)
    for step, step_id in enumerate(step_to_id):
        for l in range(L):
            B_text[step, l] = B_text_dict[(step_id, l)].float()
    print(f'[rank{rank}] B_text {tuple(B_text.shape)}  r_text={r_text}', flush=True)

    summary = torch.load(SVD_DIR / 'svd_summary.pt', map_location='cpu', weights_only=False)
    c_means = summary['c_means'].float()
    tilde_mu = c_means.norm(dim=-1)
    tilde_v  = c_means / tilde_mu.unsqueeze(-1).clamp(min=1e-12)
    layer_to_part = summary['layer_to_part']

    # ----------------- Section 1.3: model loader ----------------------------
    setup_hf_env()
    _LIGHTX2V_DIR = str(Path(__file__).resolve().parent)
    ensure_upstream('wan')

    from wan.configs import WAN_CONFIGS, SIZE_CONFIGS
    from wan.utils.utils import cache_video

    SIZE = cfg.get('size', "832*480")
    _DEVICE_ID = 0
    native_13b = args.model_variant == 't2v-1.3B'
    if native_13b:
        import wan
        if args.model_path is None:
            from huggingface_hub import snapshot_download
            checkpoint_dir = snapshot_download(
                repo_id='Wan-AI/Wan2.1-T2V-1.3B',
                cache_dir=os.environ.get('HF_HUB_CACHE'),
            )
        else:
            checkpoint_dir = str(Path(args.model_path).expanduser().resolve())
        print(f'[rank{rank}] loading official Wan2.1-T2V-1.3B '
              f'(non-distilled) from {checkpoint_dir} ...', flush=True)
        wan_cfg = WAN_CONFIGS['t2v-1.3B']
        wan_t2v = wan.WanT2V(
            config=wan_cfg, checkpoint_dir=checkpoint_dir,
            device_id=_DEVICE_ID, rank=0,
            t5_fsdp=False, dit_fsdp=False, use_usp=False,
            t5_cpu=True,
        )
    else:
        if _LIGHTX2V_DIR not in sys.path:
            sys.path.insert(0, _LIGHTX2V_DIR)
        from _lightx2v import load_distilled_wan_t2v
        print(f'[rank{rank}] loading Wan2.1-T2V-14B + lightx2v ...',
              flush=True)
        wan_t2v = load_distilled_wan_t2v(
            device_id=_DEVICE_ID, t5_cpu=True, use_usp=False
        )
        wan_cfg = WAN_CONFIGS['t2v-14B']
    assert len(wan_t2v.model.blocks) == L
    gc.collect(); torch.cuda.empty_cache()

    # ----------------- Section 1.4: V cache ---------------------------------
    p_t, p_h, p_w               = wan_cfg.patch_size
    t_stride, h_stride, w_stride = wan_cfg.vae_stride
    W_px, H_px = SIZE_CONFIGS[SIZE]
    H_tok = H_px // (h_stride * p_h)
    W_tok = W_px // (w_stride * p_w)
    F_tok = ((cfg['frame_num'] - 1) // t_stride + 1) // p_t
    P_tok = F_tok * H_tok * W_tok
    Q_dim = wan_cfg.dim
    D_flat = P_tok * Q_dim
    assert D_flat == cfg['D'], f'D mismatch: {D_flat} vs {cfg["D"]}'

    V_DEVICE = DEVICE
    V_DTYPE  = torch.bfloat16
    MAX_GPU_PARTITIONS = 1
    MAX_CPU_PARTITIONS = max(
        1, int(os.environ.get('WAN_LQR_CPU_V_CACHE', '2'))
    )
    _V_CPU_CACHE: 'OrderedDict' = OrderedDict()
    _V_GPU_CACHE: 'OrderedDict' = OrderedDict()
    _swap_stats = {'cpu_loads': 0, 'gpu_swaps': 0, 'gpu_hits': 0, 'cpu_to_gpu_s': 0.0}

    def _load_V_cpu(p_idx: int, t: int) -> torch.Tensor:
        key = (p_idx, t)
        V = _V_CPU_CACHE.get(key)
        if V is not None:
            _V_CPU_CACHE.move_to_end(key)
            return V
        l_start, l_end = partitions[p_idx]
        fp = SVD_DIR / f"V_part{p_idx}_t{t}_layers{l_start}-{l_end}_k{cfg['k_target']}.pt"
        raw = torch.load(fp, map_location='cpu', weights_only=False)['V']
        V = raw.to(dtype=V_DTYPE).contiguous()
        del raw
        while len(_V_CPU_CACHE) >= MAX_CPU_PARTITIONS:
            _V_CPU_CACHE.popitem(last=False)
        _V_CPU_CACHE[key] = V
        _swap_stats['cpu_loads'] += 1
        return V

    def V_for(layer_idx: int, step: int) -> torch.Tensor:
        t = step_to_id[step]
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
        while len(_V_GPU_CACHE) >= MAX_GPU_PARTITIONS:
            _, ev_V = _V_GPU_CACHE.popitem(last=False)
            del ev_V
            torch.cuda.empty_cache()
            _swap_stats['gpu_swaps'] += 1
        V = V_cpu.to(device=V_DEVICE, non_blocking=False).contiguous()
        torch.cuda.synchronize(V_DEVICE)
        _V_GPU_CACHE[key] = V
        return V

    print(f'[rank{rank}] lazy V cache: CPU={MAX_CPU_PARTITIONS}, GPU='
          f'{MAX_GPU_PARTITIONS} partition tensors', flush=True)
    V_for(partitions[0][0], 0)
    assert Q_dim == r_text, f'Q_dim={Q_dim} but B_text r_text={r_text}'

    # For one-step and time-bucketed native artifacts, precompute ambient-space
    # detector vectors
    # d[t,l] = V[t,partition(l)] @ v[t,l]. This replaces each online
    # z^T V v projection with z^T d and makes rollout cost independent of the
    # layer partition count. Exact 50-step artifacts keep the bounded V cache
    # by default to avoid replicating ~74 GiB of detector banks per worker.
    ambient_default = native_13b and (T_id == 1 or time_bucketed)
    use_ambient_detector = (
        os.environ.get(
            'WAN_AMBIENT_DETECTOR', '1' if ambient_default else '0'
        ) != '0'
    )
    detector_banks_cpu = None
    detector_bank = None
    detector_state = {'step_id': -1}
    if use_ambient_detector:
        detector_banks_cpu = torch.empty(
            T_id, L, D_flat, dtype=torch.bfloat16, device='cpu'
        )
        detector_bank = torch.empty(
            L, D_flat, dtype=torch.bfloat16, device=DEVICE
        )
        print(f'[rank{rank}] building {T_id} ambient detector bank(s), '
              f'GPU workspace={tuple(detector_bank.shape)} ...', flush=True)
        with torch.no_grad():
            for step_id in range(T_id):
                real_step = (
                    representative_steps[step_id]
                    if time_bucketed
                    else (0 if T_id == 1 else step_id)
                )
                for p_idx, (l_start, l_end) in enumerate(partitions):
                    V_part = V_for(l_start, real_step)
                    directions = tilde_v[
                        step_id, l_start:l_end + 1
                    ].to(
                        device=DEVICE, dtype=V_part.dtype
                    ).transpose(0, 1)
                    detector_bank[l_start:l_end + 1].copy_(
                        (V_part @ directions).transpose(0, 1)
                    )
                detector_banks_cpu[step_id].copy_(detector_bank)
                _V_GPU_CACHE.clear()
                _V_CPU_CACHE.clear()
                torch.cuda.empty_cache()
                print(f'[rank{rank}] detector bank {step_id}/{T_id - 1} ready',
                      flush=True)

    def ensure_detector(step_id: int) -> None:
        if detector_bank is None or detector_state['step_id'] == step_id:
            return
        detector_bank.copy_(detector_banks_cpu[step_id], non_blocking=False)
        detector_state['step_id'] = step_id

    # ----------------- Section 1.5 hooks (apply_tokens fixed for the whole
    # worker; LAMBDA fixed; n_active resets per prompt) --------------------
    state = {'pass_idx': -1, 'per_token_pending': None, 'n_active': None}
    in_ad = {'flag': False}
    u_norm_log: list = []
    _lqr: dict = {}
    LAMBDA_HOLDER = [0.0]
    APPLY_TOKENS_HOLDER: list = [apply_tokens]

    def _capture_n_active(_module, h_args):
        if state['n_active'] is not None:
            return None
        x = h_args[0] if h_args else None
        if not isinstance(x, torch.Tensor) or x.dim() != 3:
            return None
        with torch.no_grad():
            row_norms = x[0].abs().amax(dim=-1)
            nz_mask = row_norms > 0
            if nz_mask.all():
                n_active = int(x.shape[1])
            else:
                last_nz = int(torch.nonzero(nz_mask, as_tuple=False).max().item())
                n_active = last_nz + 1
        state['n_active'] = n_active
        print(f'[rank{rank}]   captured n_active={n_active} '
              f'(text_len={x.shape[1]})', flush=True)
        return None

    def _pass_tick(_block, _args):
        if not in_ad['flag']:
            state['pass_idx'] += 1
        return None

    def _broadcast_delta(per_token: torch.Tensor, context_baseline: torch.Tensor) -> torch.Tensor:
        n_active = state['n_active'] or context_baseline.shape[1]
        text_len = context_baseline.shape[1]
        delta = torch.zeros_like(context_baseline)
        apply_tokens = APPLY_TOKENS_HOLDER[0]
        per_token_ctx = per_token.to(context_baseline.dtype)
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
            idx = torch.tensor(positions, dtype=torch.long, device=context_baseline.device)
            delta[0, idx, :] = per_token_ctx
        return delta

    def make_intra_text_pre_hook(l_in: int):
        def hook(block, args, kwargs):
            if in_ad['flag']:
                return None
            pass_idx = state['pass_idx']
            if native_13b and pass_idx % 2:
                return None
            step = pass_idx // 2 if native_13b else pass_idx
            if step < 0 or step >= T_diff:
                return None
            step_id = step_to_id[step]
            x_in = args[0]
            z_full = x_in[0, :P_tok].detach().reshape(-1)
            in_ad['flag'] = True
            try:
                if detector_bank is not None:
                    ensure_detector(step_id)
                    strength = torch.dot(
                        z_full.to(detector_bank.dtype),
                        detector_bank[l_in],
                    ).float()
                else:
                    V_in = V_for(l_in, step)
                    x_proj = (z_full.to(V_in.dtype) @ V_in).float()
                    strength = _lqr['v'][step_id, l_in] @ x_proj
                v_fp    = _lqr['v'][step_id, l_in]
                mu_fp   = _lqr['mu'][step_id, l_in]
                K_fp    = _lqr['K_intra'][step, l_in]
                alpha   = LAMBDA_HOLDER[0] * mu_fp - strength
                u_tilde = K_fp @ (alpha * v_fp)
                u_norm_log.append((step, l_in, float(u_tilde.norm()), float(alpha)))
            finally:
                in_ad['flag'] = False
            context_baseline = kwargs['context']
            delta = _broadcast_delta(u_tilde, context_baseline)
            new_kwargs = dict(kwargs)
            new_kwargs['context'] = context_baseline + delta
            return args, new_kwargs
        return hook

    def cross_step_compute(block, args, output):
        if in_ad['flag']:
            return None
        pass_idx = state['pass_idx']
        if native_13b and pass_idx % 2:
            return None
        step = pass_idx // 2 if native_13b else pass_idx
        if step < 0 or step >= T_diff - 1:
            return None
        step_id = step_to_id[step]
        if isinstance(output, tuple):
            z_full = output[0][0, :P_tok].detach().reshape(-1)
        else:
            z_full = output[0, :P_tok].detach().reshape(-1)
        in_ad['flag'] = True
        try:
            if detector_bank is not None:
                ensure_detector(step_id)
                strength = torch.dot(
                    z_full.to(detector_bank.dtype),
                    detector_bank[L - 1],
                ).float()
            else:
                V_in = V_for(L - 1, step)
                x_proj = (z_full.to(V_in.dtype) @ V_in).float()
                strength = _lqr['v'][step_id, L - 1] @ x_proj
            v_fp    = _lqr['v'][step_id, L - 1]
            mu_fp   = _lqr['mu'][step_id, L - 1]
            K_fp    = _lqr['K_step'][step]
            alpha   = LAMBDA_HOLDER[0] * mu_fp - strength
            u_tilde = K_fp @ (alpha * v_fp)
            u_norm_log.append((step, -1, float(u_tilde.norm()), float(alpha)))
            state['per_token_pending'] = u_tilde.detach()
        finally:
            in_ad['flag'] = False
        return None

    def cross_step_apply(block, args, kwargs):
        if in_ad['flag']:
            return None
        pass_idx = state['pass_idx']
        if native_13b and pass_idx % 2:
            return None
        step = pass_idx // 2 if native_13b else pass_idx
        if step <= 0 or state['per_token_pending'] is None:
            return None
        context_baseline = kwargs['context']
        delta = _broadcast_delta(state['per_token_pending'], context_baseline)
        new_kwargs = dict(kwargs)
        new_kwargs['context'] = context_baseline + delta
        state['per_token_pending'] = None
        return args, new_kwargs

    # NOTE: _lqr is NOT cleared in _post_dit_cleanup so it persists across prompts.
    def _post_dit_cleanup(block, args, output):
        final_pass = 2 * T_diff - 1 if native_13b else T_diff - 1
        if state['pass_idx'] != final_pass:
            return None
        _V_GPU_CACHE.clear()
        torch.cuda.empty_cache()
        return None

    # ----------------- Section 2 (the Riccati with B_text) -----------------
    # Q, R, S_T may each be 2D (constant across the chain) or 3D (per-step).
    # Constant inputs are referenced inline rather than expanded; this avoids
    # the (K_total, r_text, r_text) R_chain materialization, which was ~10 GiB
    # for r_text=4096 and OOM'd with the model resident on the same GPU.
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
        Q_const   = Q_SCALE * I_r           # (r, r)        — same for every step
        R_const   = R_SCALE * I_rtext       # (r_text, r_text) — same for every step
        S_T_const = QF_SCALE * I_r          # (r, r)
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

    # ----------------- Section 3: (parameter tuple x prompt) loop -----------
    # The model, Jacobians, and optimized detector banks above are shared by
    # every parameter tuple assigned to this worker.
    runs_root = sweep_dir
    _lqr['v']  = tilde_v .to(device=V_DEVICE, dtype=torch.float32)
    _lqr['mu'] = tilde_mu.to(device=V_DEVICE, dtype=torch.float32)

    param_grid = build_param_grid(
        args.q, args.r, args.qf, args.lambda_, apply_tokens)
    if args.shard_axis == 'flat':
        combos_by_param: list[list[dict]] = [
            [] for _ in range(len(param_grid))
        ]
        for combo in combos:
            param_idx = int(combo['param_idx'])
            if param_idx < 0 or param_idx >= len(param_grid):
                raise ValueError(
                    f'flat job param_idx={param_idx} is outside parameter '
                    f'grid of size {len(param_grid)}')
            combos_by_param[param_idx].append(combo)
    else:
        combos_by_param = [combos for _ in param_grid]

    n_active_params = 0
    for ci, params in enumerate(param_grid):
        Q_s, R_s, QF_s = params['Q'], params['R'], params['QF']
        lam = params['lambda_']
        combo_dir = runs_root / build_run_dirname(args.run_name, params)
        combo_dir.mkdir(parents=True, exist_ok=True)
        tag = (
            f'combo {ci+1}/{len(param_grid)} '
            f'(Q={Q_s} R={R_s} QF={QF_s} lam={lam})'
        )
        assigned_combos = combos_by_param[ci]

        if not assigned_combos:
            write_shard_manifest(
                combo_dir / f'shard_rank{rank}.json', [])
            continue
        n_active_params += 1

        jobs = []
        for combo in assigned_combos:
            prompt = combo['prompt']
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
                entries.append({
                    'rank': rank, 'prompt_idx': prompt_idx,
                    'prompt': prompt, 'mp4': str(out_mp4),
                    'status': 'skipped', 'elapsed_s': 0.0,
                })
            else:
                pending.append((prompt_idx, prompt, out_mp4))
        if entries:
            print(f'[rank{rank}] {tag}: SKIP {len(entries)} existing outputs',
                  flush=True)

        if not pending:
            write_shard_manifest(
                combo_dir / f'shard_rank{rank}.json', entries)
            print(f'[rank{rank}] {tag}: nothing to generate; wrote '
                  f'{len(entries)} entries', flush=True)
            continue

        print(f'[rank{rank}] {tag}: solving Riccati ...', flush=True)
        K_intra, K_step = riccati(Q_s, R_s, QF_s)
        _lqr['K_intra'] = K_intra.to(
            device=V_DEVICE, dtype=torch.float32)
        _lqr['K_step'] = K_step.to(
            device=V_DEVICE, dtype=torch.float32)
        LAMBDA_HOLDER[0] = lam
        print(f'[rank{rank}] {tag}: Riccati done.', flush=True)

        for i, (prompt_idx, prompt, out_mp4) in enumerate(pending):
            print(f'[rank{rank}] {tag} [{i+1}/{len(pending)}] '
                  f'idx={prompt_idx} prompt={prompt[:60]!r}', flush=True)
            t0 = time.time()
            try:
                state['pass_idx'] = -1
                state['per_token_pending'] = None
                state['n_active'] = None
                in_ad['flag'] = False
                u_norm_log.clear()
                detector_state['step_id'] = -1
                if detector_bank is None and not _V_GPU_CACHE:
                    V_for(partitions[0][0], 0)

                handles = [
                    wan_t2v.model.blocks[0].register_forward_pre_hook(
                        _pass_tick),
                    wan_t2v.model.blocks[0].register_forward_pre_hook(
                        cross_step_apply, with_kwargs=True),
                    wan_t2v.model.text_embedding.register_forward_pre_hook(
                        _capture_n_active),
                ]
                for l_in in range(L - 1):
                    handles.append(
                        wan_t2v.model.blocks[
                            l_in + 1
                        ].register_forward_pre_hook(
                            make_intra_text_pre_hook(l_in),
                            with_kwargs=True))
                handles.append(
                    wan_t2v.model.blocks[L - 1].register_forward_hook(
                        cross_step_compute))
                handles.append(
                    wan_t2v.model.blocks[L - 1].register_forward_hook(
                        _post_dit_cleanup))

                try:
                    with torch.no_grad():
                        video = wan_t2v.generate(
                            input_prompt=prompt,
                            size=SIZE_CONFIGS[SIZE],
                            frame_num=cfg['frame_num'],
                            sampling_steps=T_diff,
                            guide_scale=cfg['guide_scale'],
                            shift=cfg.get('flow_shift', 5.0),
                            sample_solver='unipc', seed=args.seed,
                            offload_model=False,
                        )
                finally:
                    for h in handles:
                        h.remove()

                cache_video(
                    tensor=video[None], save_file=str(out_mp4),
                    fps=wan_cfg.sample_fps, nrow=1, normalize=True,
                    value_range=(-1, 1))
                del video
                elapsed = time.time() - t0
                entries.append({
                    'rank': rank, 'prompt_idx': prompt_idx,
                    'prompt': prompt, 'mp4': str(out_mp4),
                    'status': 'ok', 'elapsed_s': elapsed,
                })
                print(f'[rank{rank}] {tag} [{i+1}/{len(pending)}] OK '
                      f'{out_mp4.name} ({elapsed:.1f}s)', flush=True)
            except Exception as e:
                elapsed = time.time() - t0
                print(f'[rank{rank}] {tag} [{i+1}/{len(pending)}] '
                      f'ERROR: {e!r}', flush=True)
                entries.append({
                    'rank': rank, 'prompt_idx': prompt_idx,
                    'prompt': prompt, 'mp4': str(out_mp4),
                    'status': 'error', 'elapsed_s': elapsed,
                    'error': repr(e),
                })
                for _b in wan_t2v.model.blocks:
                    _b._forward_pre_hooks.clear()
                    _b._forward_hooks.clear()
                wan_t2v.model.text_embedding._forward_pre_hooks.clear()
                _V_GPU_CACHE.clear()
                torch.cuda.empty_cache()

        write_shard_manifest(
            combo_dir / f'shard_rank{rank}.json', entries)
        print(f'[rank{rank}] {tag}: wrote {len(entries)} entries', flush=True)

    print(f'[rank{rank}] done; {n_active_params}/{len(param_grid)} '
          f'parameter combos assigned', flush=True)
    return 0


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    if args.worker:
        return main_worker(args)
    return main_orchestrator(args)


if __name__ == '__main__':
    sys.exit(main())
