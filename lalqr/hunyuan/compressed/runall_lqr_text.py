#!/usr/bin/env python
"""Text-input LA-LQR runall for compressed (single-timestep) HunyuanVideo-1.5 artifacts.

Rolls the 4-step distilled sampler out with the single-timestep V / A / B
matrices broadcast to every step, and uses resident ambient-space detectors
instead of online V projections. For every layer it precomputes

    w_l = V_partition(l) @ v_l

and replaces the online feature-strength calculation

    v_l.T @ (z.T @ V_partition(l))

with the algebraically equivalent dot product ``z.T @ w_l``. The full V
matrices are therefore used only while building the cached detector artifact
and never loaded during video inference. The 54 bf16 detector vectors occupy
about 3.60 GiB and remain resident for the whole process.

This script supports compressed, single-timestep artifacts (``_single`` V
files, 1-step A / B matrices) and one or more physical CUDA devices; pass
``--sampling-steps 4`` to roll out the full distilled schedule.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path

# Orchestration / sharding / filename helpers shared with the other runners
# (pure Python; no torch / model imports).
_COMMON_DIR = Path(__file__).resolve().parents[2] / 'common'
if str(_COMMON_DIR) not in sys.path:
    sys.path.insert(0, str(_COMMON_DIR))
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
                     apply_tokens: list[int],
                     param_configs_file: str | None = None) -> list[dict]:
    """Cartesian grid over CSV parameter strings; single values -> one combo.

    Both the orchestrator and the workers call this with the same argv
    strings, so they always agree on the grid contents and order.

    When ``param_configs_file`` is provided, its JSON list is used verbatim
    instead of expanding a Cartesian product. Each item must contain Q, R,
    QF, and either lambda or lambda_. This is useful for sparse parameter
    tables where a Cartesian expansion would run unwanted combinations.
    """
    if param_configs_file is None:
        grid = expand_combos(
            Q=_csv_floats(q), R=_csv_floats(r), QF=_csv_floats(qf),
            lambda_=_csv_floats(lambda_))
    else:
        config_path = Path(param_configs_file)
        raw_grid = json.loads(config_path.read_text())
        if not isinstance(raw_grid, list) or not raw_grid:
            raise ValueError(
                f'--param-configs-file must contain a non-empty JSON list; '
                f'got {type(raw_grid).__name__} from {config_path}')
        grid = []
        seen: set[tuple[float, float, float, float]] = set()
        for idx, raw in enumerate(raw_grid):
            if not isinstance(raw, dict):
                raise ValueError(
                    f'parameter config {idx} in {config_path} must be an '
                    f'object; got {type(raw).__name__}')
            missing = [key for key in ('Q', 'R', 'QF') if key not in raw]
            if 'lambda' not in raw and 'lambda_' not in raw:
                missing.append('lambda')
            if missing:
                raise ValueError(
                    f'parameter config {idx} in {config_path} is missing '
                    f'{", ".join(missing)}')
            params = {
                'Q': float(raw['Q']),
                'R': float(raw['R']),
                'QF': float(raw['QF']),
                'lambda_': float(raw.get('lambda_', raw.get('lambda'))),
            }
            key = (
                params['Q'], params['R'], params['QF'], params['lambda_'])
            if key in seen:
                raise ValueError(
                    f'duplicate parameter config {key} in {config_path}')
            seen.add(key)
            grid.append(params)
    for params in grid:
        params['apply_tokens'] = apply_tokens
    return grid


def build_work_items(
    prompts: list[tuple[int, str]],
    param_grid: list[dict],
    shard_axis: str,
) -> list[dict]:
    """Build worker assignments for prompt or flattened grid sharding.

    ``prompt`` preserves the original behavior: each item is a prompt and
    every worker loops over the full parameter grid for its prompt shard.

    ``flat`` expands the Cartesian product first. Each item carries a
    ``param_idx`` so round-robin sharding distributes (config, prompt) jobs
    across workers. This lets a one-prompt grid use every requested GPU.
    """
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
    p.add_argument('--gpus', type=str, default='0',
                   help='Comma-separated physical CUDA device indices.')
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
    p.add_argument(
        '--param-configs-file', type=str, default=None,
        help='JSON list of explicit {Q, R, QF, lambda} configs. When set, '
             'overrides the Cartesian --q/--r/--qf/--lambda grid.')
    p.add_argument('--apply-tokens', type=str, default='',
                   help='Comma-separated token positions (empty = all active).')
    p.add_argument('--sampling-steps', type=int, default=-1,
                   help='Number of diffusion sampling steps to run LQR over. '
                        'The single-timestep V/A/B matrices are reused on every '
                        'step, so this may differ from the SVD sampling_steps. '
                        '-1 (default) falls back to the SVD config value.')
    p.add_argument('--svd-dir', type=str, required=True,
                   help='Compressed single-timestep SVD artifact directory.')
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
    param_grid = build_param_grid(args.q, args.r, args.qf, args.lambda_,
                                  apply_tokens, args.param_configs_file)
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
        '--svd-dir', str(svd_dir),
        '--run-name', run_stem,
        '--jac-prompt', args.jac_prompt,
        '--jac-mode', args.jac_mode,
        '--jac-v-dtype', args.jac_v_dtype,
        '--shard-axis', args.shard_axis,
    ]
    if args.model_path is not None:
        extra_args += ['--model-path', args.model_path]
    if args.param_configs_file is not None:
        extra_args += [
            '--param-configs-file',
            str(Path(args.param_configs_file).resolve()),
        ]
    rc = spawn_workers(
        script_path=Path(__file__).resolve(),
        gpus=gpus, combos_per_rank=shards,
        extra_args=extra_args, sweep_dir=runs_root,
        combos_via_file=(args.shard_axis == 'flat'),
    )

    for params, run_dir in zip(param_grid, run_dirs):
        header = {
            'sweep_type':  'runall_text_ambient_detector_compressed',
            'model':       'HunyuanVideo-1.5 + lightx2v 4-step distill',
            'prompt_file': (str(Path(args.prompt_file).resolve())
                            if args.prompt_file else None),
            'n_prompts':   len(prompts),
            'n_flat_jobs': len(prompts) * len(param_grid),
            'shard_axis':  args.shard_axis,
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
# Worker (mirror of runall_lqr_text.py:main_worker, but
# adapted to HY1.5: pipe.transformer.double_blocks, kwargs['txt'] mutation,
# pipe(...) call, save_video helper, FlowMatchDiscreteScheduler.)
# ---------------------------------------------------------------------------

def main_worker(args: argparse.Namespace) -> int:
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
        # Clear this rank's old shards before exiting so a manifest cannot
        # absorb stale entries left by a previous sharding strategy.
        empty_param_grid = build_param_grid(
            args.q, args.r, args.qf, args.lambda_, apply_tokens,
            args.param_configs_file)
        for params in empty_param_grid:
            combo_dir = sweep_dir / build_run_dirname(
                args.run_name, params)
            combo_dir.mkdir(parents=True, exist_ok=True)
            write_shard_manifest(
                combo_dir / f'shard_rank{rank}.json', [])
        print(f'[rank{rank}] no {item_label} assigned; '
              f'exiting before model load',
              flush=True)
        return 0

    import torch

    visible_device = os.environ.get('CUDA_VISIBLE_DEVICES', '')
    if not visible_device.isdigit():
        raise RuntimeError(
            'compressed ambient-detector worker requires exactly one physical '
            'CUDA device index in CUDA_VISIBLE_DEVICES; '
            f'got {visible_device!r}')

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
    # T_diff drives the LQR horizon and the number of diffusion passes. The
    # single-timestep V/A/B matrices are reused on every step, so LQR may run
    # with more steps than the SVD was built with. --sampling-steps overrides;
    # -1 falls back to the SVD config value.
    svd_steps = cfg['sampling_steps']
    T_diff = args.sampling_steps if args.sampling_steps and args.sampling_steps > 0 else svd_steps
    L      = cfg['L']
    r      = cfg['k_target']
    partitions = [tuple(p) for p in cfg['partitions']]
    num_double = cfg.get('num_double', L)
    num_single = cfg.get('num_single', 0)
    if svd_steps != 1:
        raise ValueError(
            f'expected compressed sampling_steps=1 artifacts; '
            f'got k={r}, sampling_steps={svd_steps}')
    print(f'[rank{rank}] T_diff={T_diff} (SVD sampling_steps={svd_steps})  '
          f'L={L}  r={r}  partitions={partitions}  '
          f'num_double={num_double}  num_single={num_single}', flush=True)

    # Stages 2/3 ran a 1-step trajectory: A_tilde / B_text entries exist for
    # t=0 only and are broadcast across all T_diff slots. B_tilde (inter-step)
    # has no entries at all for a 1-step SVD — it stays zero.
    raw = torch.load(A_TILDE_FULL, map_location='cpu', weights_only=False)
    A_dict = raw.get('A_tilde', {})
    B_dict = raw.get('B_tilde', {})
    A_tilde = torch.zeros(T_diff, L - 1, r, r, dtype=torch.float32)
    for (t, l_in), Atl in A_dict.items():
        A_tilde[:, l_in] = Atl.float()
    B_tilde = torch.zeros(T_diff - 1, r, r, dtype=torch.float32)
    for (t,), Bt in B_dict.items():
        B_tilde[:] = Bt.float()

    raw_t = torch.load(B_TEXT_FULL, map_location='cpu', weights_only=False)
    B_text_dict = raw_t['B_text']
    r_text = int(raw_t['r_text'])
    B_text = torch.zeros(T_diff, L, r, r_text, dtype=torch.float32)
    for (t, l), Btl in B_text_dict.items():
        B_text[:, l] = Btl.float()
    print(f'[rank{rank}] B_text {tuple(B_text.shape)}  r_text={r_text}  '
          f'(A entries={len(A_dict)}, B_tilde entries={len(B_dict)})', flush=True)

    summary = torch.load(SVD_DIR / 'svd_summary.pt', map_location='cpu', weights_only=False)
    c_means = summary['c_means'].float()
    tilde_mu = c_means.norm(dim=-1)
    tilde_v  = c_means / tilde_mu.unsqueeze(-1).clamp(min=1e-12)
    layer_to_part = summary['layer_to_part']

    # -------- Build/load w_l = V_partition(l) @ v_l (offline once) ---------
    D = int(cfg['D'])
    detector_file = SVD_DIR / f'ambient_detectors_k{r}_compressed_bf16.pt'

    def load_detector_bank() -> torch.Tensor:
        payload = torch.load(
            detector_file, map_location='cpu', weights_only=False)
        bank = payload['detectors']
        if (tuple(bank.shape) != (L, D)
                or bank.dtype != torch.bfloat16
                or int(payload.get('k', -1)) != r):
            raise RuntimeError(
                f'invalid detector artifact: {detector_file} '
                f'shape={tuple(bank.shape)} dtype={bank.dtype}')
        print(f'[rank{rank}] loaded ambient detector bank '
              f'{tuple(bank.shape)} {bank.dtype} from {detector_file}',
              flush=True)
        return bank.contiguous()

    def build_detector_bank() -> torch.Tensor:
        """Return contiguous [L, D] bf16 detectors on CPU.

        V and v are multiplied in fp32; only the resulting detector bank is
        quantized to bf16 for storage and online use. A filesystem lock makes
        first-use construction safe when flat sharding starts every GPU.
        """
        if detector_file.exists():
            return load_detector_bank()

        import fcntl
        lock_path = detector_file.with_suffix(detector_file.suffix + '.lock')
        lock_fh = lock_path.open('a+b')
        try:
            print(f'[rank{rank}] waiting for detector build lock '
                  f'{lock_path}', flush=True)
            fcntl.flock(lock_fh.fileno(), fcntl.LOCK_EX)
            # Another rank may have completed the artifact while we waited.
            if detector_file.exists():
                return load_detector_bank()

            print(f'[rank{rank}] building ambient detector bank on '
                  f'{torch.cuda.get_device_name(DEVICE)} -> {detector_file}',
                  flush=True)
            bank = torch.empty((L, D), dtype=torch.bfloat16, device='cpu')
            for p_idx, (l_start, l_end) in enumerate(partitions):
                expected = list(range(l_start, l_end + 1))
                mapped = [
                    layer for layer in expected
                    if layer_to_part[layer] == p_idx
                ]
                if mapped != expected:
                    raise RuntimeError(
                        f'layer_to_part mismatch for partition {p_idx}: '
                        f'{mapped}')

                v_path = SVD_DIR / (
                    f'V_part{p_idx}_t0_layers{l_start}-{l_end}_k{r}_single.pt')
                print(f'[rank{rank}] detector partition {p_idx}: '
                      f'layers {l_start}-{l_end}', flush=True)
                V_cpu = torch.load(
                    v_path, map_location='cpu', weights_only=False)['V']
                if tuple(V_cpu.shape) != (D, r):
                    raise RuntimeError(
                        f'unexpected V shape in {v_path}: '
                        f'{tuple(V_cpu.shape)}')

                V_gpu = V_cpu.to(
                    device=DEVICE, dtype=torch.float32, non_blocking=False)
                v_gpu = tilde_v[0, l_start:l_end + 1].transpose(0, 1).to(
                    device=DEVICE, dtype=torch.float32)
                with torch.no_grad():
                    # [D,k] @ [k,n_layers] -> [D,n_layers]
                    w_gpu = V_gpu @ v_gpu
                    w_rows = w_gpu.transpose(0, 1).to(
                        device='cpu', dtype=torch.bfloat16).contiguous()
                bank[l_start:l_end + 1].copy_(w_rows)
                del V_cpu, V_gpu, v_gpu, w_gpu, w_rows
                torch.cuda.empty_cache()

            tmp_path = detector_file.with_suffix(
                detector_file.suffix + '.tmp')
            torch.save({
                'detectors': bank,
                'formula': (
                    'w[layer] = V[partition(layer),t0] '
                    '@ tilde_v[t0,layer]'
                ),
                'source_svd_dir': str(SVD_DIR.resolve()),
                'k': r,
                'D': D,
                'L': L,
                'compute_dtype': 'float32',
                'storage_dtype': 'bfloat16',
            }, tmp_path)
            tmp_path.replace(detector_file)
            print(f'[rank{rank}] saved '
                  f'{bank.numel() * bank.element_size() / 2**30:.3f} GiB '
                  f'ambient detector bank -> {detector_file}', flush=True)
            return bank
        finally:
            fcntl.flock(lock_fh.fileno(), fcntl.LOCK_UN)
            lock_fh.close()

    detector_bank_cpu = build_detector_bank()

    # ----------------- model loader (HY1.5) ---------------------
    setup_hf_env()
    # _lightx2v.py lives in the parent dir (lalqr/hunyuan/).
    _LIGHTX2V_DIR = str(Path(__file__).resolve().parent.parent)
    if _LIGHTX2V_DIR not in sys.path:
        sys.path.insert(0, _LIGHTX2V_DIR)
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
    # Generate with T_diff steps (the LQR horizon), NOT the SVD's 1-step config.
    SAMPLING_STEPS = T_diff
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

    # ----------------- one resident [L,D] ambient detector bank ---------
    CONTROL_DEVICE = DEVICE
    detector_bank = detector_bank_cpu.to(
        device=DEVICE, dtype=torch.bfloat16, non_blocking=False).contiguous()
    del detector_bank_cpu
    torch.cuda.synchronize(DEVICE)
    print(f'[rank{rank}] resident detector bank '
          f'{tuple(detector_bank.shape)} {detector_bank.dtype}: '
          f'{detector_bank.numel() * detector_bank.element_size() / 2**30:.3f} '
          f'GiB on {DEVICE}', flush=True)

    def detector_for(layer_idx: int) -> torch.Tensor:
        # The bank is [L,D], so each detector row is contiguous.
        return detector_bank[layer_idx]

    # ----------------- hooks (HY1.5) ----------------------------
    state = {'pass_idx': -1, 'per_token_pending': None, 'n_active': None}
    in_ad = {'flag': False}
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
            # Single-timestep compression: V / v / μ / K were built from a
            # 1-step SVD (their t axis has one slot), so every diffusion step
            # looks up index 0. `step` still gates the horizon and is logged.
            step_v = 0
            _capture_n_active_from_text_mask(kwargs.get('text_mask'))
            img_in = kwargs['img']
            z_full = img_in[0, :P_tok].detach().reshape(-1)
            detector = detector_for(l_in)
            in_ad['flag'] = True
            try:
                with nvtx_range(torch, 'steering/ambient_dot'):
                    strength = torch.dot(
                        z_full.to(detector.dtype), detector).float()
                v_fp    = _lqr['v'][step_v, l_in]
                mu_fp   = _lqr['mu'][step_v, l_in]
                K_fp    = _lqr['K_intra'][step_v, l_in]
                alpha   = LAMBDA_HOLDER[0] * mu_fp - strength
                u_tilde = K_fp @ (alpha * v_fp)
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
        # Single-timestep compression: look up index 0 (see intra hook).
        step_v = 0
        _capture_n_active_from_text_mask(kwargs.get('text_mask'))
        z_full = (output[0] if isinstance(output, tuple) else output)[0, :P_tok].detach().reshape(-1)
        detector = detector_for(L - 1)
        in_ad['flag'] = True
        try:
            with nvtx_range(torch, 'steering/ambient_dot'):
                strength = torch.dot(
                    z_full.to(detector.dtype), detector).float()
            v_fp    = _lqr['v'][step_v, L - 1]
            mu_fp   = _lqr['mu'][step_v, L - 1]
            K_fp    = _lqr['K_step'][step_v]
            alpha   = LAMBDA_HOLDER[0] * mu_fp - strength
            u_tilde = K_fp @ (alpha * v_fp)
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
    # gets its own run dir under it. Model / Jacobians / detector bank above are
    # loaded once and shared across all combos.
    db = pipe.transformer.double_blocks
    runs_root = sweep_dir
    _lqr['v']  = tilde_v .to(device=CONTROL_DEVICE, dtype=torch.float32)
    _lqr['mu'] = tilde_mu.to(device=CONTROL_DEVICE, dtype=torch.float32)

    param_grid = build_param_grid(args.q, args.r, args.qf, args.lambda_,
                                  apply_tokens, args.param_configs_file)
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
        tag = f'combo {ci+1}/{len(param_grid)} (Q={Q_s} R={R_s} QF={QF_s} lam={lam})'
        assigned_combos = combos_by_param[ci]

        if not assigned_combos:
            # Write an explicit empty shard so manifests cannot pick up a
            # stale shard_rank file from a previous sharding strategy.
            write_shard_manifest(
                combo_dir / f'shard_rank{rank}.json', [])
            continue
        n_active_params += 1

        jobs = []
        for combo in assigned_combos:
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
        _lqr['K_intra'] = K_intra.to(
            device=CONTROL_DEVICE, dtype=torch.float32)
        _lqr['K_step'] = K_step.to(
            device=CONTROL_DEVICE, dtype=torch.float32)
        LAMBDA_HOLDER[0] = lam
        print(f'[rank{rank}] {tag}: Riccati done.', flush=True)

        for i, (prompt_idx, prompt, out_mp4) in enumerate(pending):
            print(f'[rank{rank}] {tag} [{i+1}/{len(pending)}] idx={prompt_idx} '
                  f'prompt={prompt[:60]!r}', flush=True)
            t0 = time.time()
            profile_ctx = capture_rollout(
                torch, should_profile(i, rank),
                f'rollout/ambient_detector_compressed_k{r}')
            profile_ctx.__enter__()
            try:
                state['pass_idx']          = -1
                state['per_token_pending'] = None
                state['n_active']          = None  # reset per prompt
                in_ad['flag']              = False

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
                torch.cuda.empty_cache()

        write_shard_manifest(combo_dir / f'shard_rank{rank}.json', entries)
        print(f'[rank{rank}] {tag}: wrote {len(entries)} entries', flush=True)

    print(f'[rank{rank}] done; {n_active_params}/{len(param_grid)} '
          f'param combos assigned',
          flush=True)
    return 0


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    if args.worker:
        return main_worker(args)
    return main_orchestrator(args)


if __name__ == '__main__':
    sys.exit(main())
