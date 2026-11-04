"""Full-sweep projected Jacobian collection on HunyuanVideo-1.5 (lightx2v 4-step
distill) — COMPRESSED single-timestep V edition.

Compressed-pipeline edition of `../compute_jacobians_full.py`. Differences from
the parent-dir script:

  * Loads the single-timestep V saved by the compressed SVD stage
    (`V_part{p}_t0_layers{a}-{b}_k{K}_single.pt`); `V_for`'s `t` argument is
    ignored and the cache is keyed by partition only.
  * The SVD config has `sampling_steps=1`, so the trajectory is one denoising
    pass: A_tilde entries exist for t=0 only and the inter-step B_tilde loop
    (`range(T-1)`) is empty. The LQR stage broadcasts the t=0 matrices across
    its own (longer) horizon.
  * Lives in `compressed/`; `_lightx2v.py` is imported from the parent dir.

Mirror of `lalqr/wan/compute_jacobians_full.py`. Differences:

  * Targets `tencent/HunyuanVideo-1.5` reference DiT loaded via
    `_lightx2v.load_distilled_hyvideo_t2v(...)` with the distill checkpoint
    `distill_models/480p_t2v/distill_model.safetensors` swapped in.

  * The DiT has a unified `L = num_double + num_single = 60` block stack:
    indices [0, num_double) → `transformer.double_blocks`, indices
    [num_double, L) → `transformer.single_blocks`. A_tilde[(t, l_in)] uses the
    block at unified index l_in+1.

  * Two block kinds with different forward signatures and stream layouts:
      - Double block: kwargs include `img`/`txt`/`vec`/`freqs_cis`/`text_mask`/
        `attn_param`/`is_flash`/`block_idx`. Output is `(img_out, txt_out)`;
        we Jacobian only the `img` stream (shape `(B, P_tok, hidden)`).
      - Single block: kwargs include `x`/`vec`/`txt_len`/`freqs_cis`/`text_mask`/
        `attn_param`/`is_flash`. `x` is the concatenated `(img | txt)` of shape
        `(B, P_tok + txt_seq_len, hidden)`; we perturb `x[:, :P_tok]` (img part)
        and slice `x_out[:, :P_tok]` on the output side.

  * Across the double→single boundary (l_in = num_double - 1, l_out = num_double):
    the pre-hook fires on `single_blocks[0]`. Input is concatenated `x`, and the
    Jacobian probes the img portion only.

  * B_tilde (inter-step Jacobian) is implemented. The chain
    `final_layer → unpatchify → FlowMatchDiscreteScheduler.step → img_in
    → double_blocks[0]` is replayed under autograd. The HY1.5 scheduler has
    only `_step_index` (int) + `sigmas` (tensor) as mutable state, so
    snapshot/restore is just an int save/restore. The pipeline runs CFG-free
    at `guidance_scale=1.0`, so there is no uncond combine to splice in.

Typical use (full 4-GPU sweep):
    python compute_jacobians_full.py --gpus 0,1,2,3 --prompt guitar --mode vjp
or via the shell driver:
    bash run_jacobians_full.sh
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

_COMMON_DIR = Path(__file__).resolve().parents[2] / 'common'
if str(_COMMON_DIR) not in sys.path:
    sys.path.insert(0, str(_COMMON_DIR))
from _paths import ensure_upstream, setup_hf_env  # noqa: E402


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--gpus', type=str, default=None)
    p.add_argument('--svd-dir', type=Path, required=True,
                   help='Compressed (single-timestep) SVD artifact directory.')
    p.add_argument('--model-path', type=str, default=None,
                   help='Override the model_path from svd-dir/config.json '
                        '(local HunyuanVideo-1.5 ckpts directory).')
    p.add_argument('--prompt', type=str, default='guitar')
    p.add_argument('--mode', type=str, default='vjp',
                   choices=['jvp', 'vjp', 'vjp_no_retain'])
    p.add_argument('--v-device', type=str, default='cpu', choices=['cpu', 'cuda'])
    p.add_argument('--v-dtype', type=str, default='fp32',
                   choices=['fp32', 'bf16', 'fp16'])
    p.add_argument('--verify', action='store_true')
    p.add_argument('--out-name', type=str, default=None)
    p.add_argument('--resume', action='store_true')
    p.add_argument('--num-cpu-threads', type=int, default=None)
    p.add_argument('--skip-step-jacobian', action='store_true',
                   help='Skip the inter-step (B_tilde) Jacobian on rank 0.')

    p.add_argument('--worker', action='store_true')
    p.add_argument('--rank', type=int, default=0)
    p.add_argument('--num-shards', type=int, default=1)
    p.add_argument('--target-tl', type=str, default=None)
    p.add_argument('--out-dir', type=Path, default=None)

    return p.parse_args()


# ---------------------------------------------------------------------------
# Sharding
# ---------------------------------------------------------------------------

def make_layer_shards(num_l_in: int, num_shards: int) -> list[list[int]]:
    chunks: list[list[int]] = []
    base, extra = divmod(num_l_in, num_shards)
    start = 0
    for i in range(num_shards):
        size = base + (1 if i < extra else 0)
        chunks.append(list(range(start, start + size)))
        start += size
    return chunks


# ---------------------------------------------------------------------------
# Orchestrator
# ---------------------------------------------------------------------------

def run_orchestrator(args: argparse.Namespace) -> int:
    import torch

    gpus = [int(g) for g in args.gpus.split(',') if g.strip() != '']
    if not gpus:
        print('error: --gpus is empty', file=sys.stderr)
        return 2
    num_shards = len(gpus)

    cfg = json.loads((args.svd_dir / 'config.json').read_text())
    T = cfg['sampling_steps']
    summary = torch.load(args.svd_dir / 'svd_summary.pt',
                         map_location='cpu', weights_only=False)
    L = summary['c_means'].shape[1]
    num_l_in = L - 1
    total = T * num_l_in
    print(f'[orchestrator] T={T}  L={L}  -> {total} (t, l_in) pairs total')
    print(f'[orchestrator] partitions: {cfg["partitions"]}')
    print(f'[orchestrator] sharding by l_in across {num_shards} GPUs: {gpus}')
    if args.skip_step_jacobian:
        print('[orchestrator] B_tilde (inter-step) computation: SKIPPED')
    else:
        print(f'[orchestrator] B_tilde (inter-step) computation: ENABLED on rank 0 '
              f'({T - 1} step Jacobians)')

    layer_shards = make_layer_shards(num_l_in, num_shards)
    out_name = args.out_name or (
        f'A_tilde_full__{args.prompt[:30].replace(" ", "_")}__{args.mode}__v{args.v_dtype}'
    )
    out_dir = args.svd_dir / out_name
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f'[orchestrator] out_dir = {out_dir}')

    for rank, (gpu, layers) in enumerate(zip(gpus, layer_shards)):
        parts_touched = sorted({summary['layer_to_part'][l] for l in layers}
                                | {summary['layer_to_part'][l + 1] for l in layers})
        n_pairs = T * len(layers)
        l_lo, l_hi = (layers[0], layers[-1]) if layers else (None, None)
        print(f'  rank {rank}  gpu {gpu}  l_in [{l_lo}..{l_hi}]  '
              f'({len(layers)} layers × {T} steps = {n_pairs} pairs)  '
              f'V partitions touched: {parts_touched}')

    procs: list[tuple[int, int, subprocess.Popen, "Path"]] = []
    log_dir = out_dir / 'logs'
    log_dir.mkdir(exist_ok=True)
    for rank, (gpu, layers) in enumerate(zip(gpus, layer_shards)):
        if not layers:
            print(f'[orchestrator] rank {rank} has no layers; skipping')
            continue
        target = [[t, l_in] for t in range(T) for l_in in layers]
        env = os.environ.copy()
        env['CUDA_VISIBLE_DEVICES'] = str(gpu)
        cmd = [
            sys.executable, '-u', str(Path(__file__).resolve()),
            '--worker',
            '--rank', str(rank),
            '--num-shards', str(num_shards),
            '--target-tl', json.dumps(target),
            '--out-dir', str(out_dir),
            '--svd-dir', str(args.svd_dir),
            '--prompt', args.prompt,
            '--mode', args.mode,
            '--v-device', args.v_device,
            '--v-dtype', args.v_dtype,
        ]
        if args.model_path is not None:
            cmd.extend(['--model-path', args.model_path])
        if args.verify:
            cmd.append('--verify')
        if args.resume:
            cmd.append('--resume')
        if args.skip_step_jacobian or rank != 0:
            cmd.append('--skip-step-jacobian')
        if args.num_cpu_threads is not None:
            cmd.extend(['--num-cpu-threads', str(args.num_cpu_threads)])
        log_path = log_dir / f'rank{rank}.log'
        log_f = open(log_path, 'w')
        print(f'[orchestrator] launching rank {rank} on physical gpu {gpu} '
              f'(log: {log_path})')
        p = subprocess.Popen(cmd, env=env, stdout=log_f, stderr=subprocess.STDOUT)
        procs.append((rank, gpu, p, log_path))

    print(f'[orchestrator] {len(procs)} workers running; waiting ...')
    failed: list[int] = []
    t_start = time.time()
    for (rank, gpu, p, log_path) in procs:
        rc = p.wait()
        elapsed = time.time() - t_start
        status = 'OK' if rc == 0 else f'FAILED (rc={rc})'
        print(f'[orchestrator] rank {rank} gpu {gpu} {status}  '
              f'(t=+{elapsed:.0f}s)  see {log_path}')
        if rc != 0:
            failed.append(rank)

    if failed:
        print(f'[orchestrator] {len(failed)} ranks failed: {failed}; skipping merge.')
        return 1

    print('[orchestrator] merging shards ...')
    merged_a: dict[tuple[int, int], "torch.Tensor"] = {}
    merged_b: dict[tuple[int], "torch.Tensor"] = {}
    for (rank, _, _, _) in procs:
        shard_path = out_dir / f'shard_rank{rank}.pt'
        if not shard_path.exists():
            print(f'  [warn] missing {shard_path}')
            continue
        d = torch.load(shard_path, map_location='cpu', weights_only=False)
        merged_a.update(d['A_tilde'])
        if d.get('B_tilde'):
            merged_b.update(d['B_tilde'])
            print(f'  rank {rank}: {len(d["A_tilde"])} A entries, '
                  f'{len(d["B_tilde"])} B entries  ({shard_path.name})')
        else:
            print(f'  rank {rank}: {len(d["A_tilde"])} A entries  ({shard_path.name})')

    final_path = out_dir / 'A_tilde__full.pt'
    torch.save({
        'A_tilde':       merged_a,
        'B_tilde':       merged_b,
        'prompt':        args.prompt,
        'mode':          args.mode,
        'V_dtype':       args.v_dtype,
        'V_device':      args.v_device,
        'partitions':    cfg['partitions'],
        'layer_to_part': summary['layer_to_part'],
        'k':             cfg['k_target'],
        'T':             T,
        'L':             L,
        'num_double':    cfg.get('num_double'),
        'num_single':    cfg.get('num_single'),
        'num_shards':    num_shards,
        'gpus':          gpus,
        'verify':        bool(args.verify),
        'note': ('A_tilde[(t, l_in)] = V_{l_in+1}^T J_{block_{l_in+1}}(z_{t,l_in}) V_{l_in};'
                 ' unified l indexing: l<num_double -> double_blocks[l], else'
                 ' single_blocks[l-num_double]. B_tilde computation pending for HY1.5.'),
    }, final_path)
    have_a, want_a = len(merged_a), T * num_l_in
    print(f'[orchestrator] merged {have_a}/{want_a} A_tilde -> {final_path}  '
          f'({final_path.stat().st_size / 1e6:.1f} MB)')
    if have_a < want_a:
        missing = [(t, l) for t in range(T) for l in range(num_l_in)
                   if (t, l) not in merged_a]
        print(f'  [warn] {len(missing)} A_tilde pairs missing, e.g. {missing[:5]}')
    return 0 if have_a == want_a else 2


# ---------------------------------------------------------------------------
# Worker
# ---------------------------------------------------------------------------

def run_worker(args: argparse.Namespace) -> int:
    import torch

    rank = args.rank
    log = lambda msg: print(f'[rank {rank}] {msg}', flush=True)
    compute_step_jac = (rank == 0) and (not args.skip_step_jacobian)

    log(f'CUDA_VISIBLE_DEVICES={os.environ.get("CUDA_VISIBLE_DEVICES")!r}  '
        f'num_shards={args.num_shards}  mode={args.mode}  '
        f'v_device={args.v_device} v_dtype={args.v_dtype}  verify={args.verify}  '
        f'compute_step_jac={compute_step_jac}')

    # B_tilde implementation lives further down (after generate()).

    n_threads = args.num_cpu_threads
    if n_threads is None:
        n_threads = max(1, (os.cpu_count() or 1) // max(1, args.num_shards))
    torch.set_num_threads(n_threads)
    log(f'torch.set_num_threads({n_threads})')

    target_tl: set[tuple[int, int]] = {
        (int(t), int(l)) for t, l in json.loads(args.target_tl)
    }
    if not target_tl:
        log('TARGET_TL is empty; nothing to do.')
        return 0

    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f'shard_rank{rank}.pt'

    existing: dict[tuple[int, int], "torch.Tensor"] = {}
    existing_b: dict[tuple[int], "torch.Tensor"] = {}
    if args.resume and out_path.exists():
        d = torch.load(out_path, map_location='cpu', weights_only=False)
        existing = dict(d.get('A_tilde', {}))
        existing_b = dict(d.get('B_tilde', {}))
        before = len(target_tl)
        target_tl = {tl for tl in target_tl if tl not in existing}
        log(f'resume: {len(existing)} A already done; {before - len(target_tl)} '
            f'A skipped; {len(target_tl)} A remaining; '
            f'{len(existing_b)} B already done')
        if not target_tl and not compute_step_jac:
            log('all A targets already present and no B work; exiting.')
            return 0

    cfg = json.loads((args.svd_dir / 'config.json').read_text())
    summary = torch.load(args.svd_dir / 'svd_summary.pt',
                         map_location='cpu', weights_only=False)
    L = summary['c_means'].shape[1]
    T = cfg['sampling_steps']
    partitions = [tuple(p) for p in cfg['partitions']]
    layer_to_part = summary['layer_to_part']
    num_double = cfg.get('num_double', 20)
    num_single = cfg.get('num_single', L - num_double)
    P_tok = cfg['P_tok']
    Q_dim = cfg['Q']
    D_flat = cfg['D']

    layer_set = sorted({l for _, l in target_tl})
    log(f'A targets: {len(target_tl)} pairs over l_in [{layer_set[0]}..{layer_set[-1]}]  '
        f'(num_double={num_double}, num_single={num_single})')

    # _lightx2v.py lives in the parent dir (lalqr/hunyuan/).
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from _lightx2v import load_distilled_hyvideo_t2v

    model_path = args.model_path or cfg.get('model_path')
    if model_path is None:
        raise RuntimeError(
            "model_path missing: pass --model-path or run a fresh SVD that records it."
        )
    device = torch.device('cuda', 0)
    # HY_RESERVE_GPU_GB > 0: claim the GPU up front (single allocation, freed
    # back to the caching allocator) so other users' jobs can't race us during
    # the slow model load.
    reserve_gb = float(os.environ.get('HY_RESERVE_GPU_GB', '0'))
    if reserve_gb > 0:
        hold = torch.empty(int(reserve_gb * (1 << 30)), dtype=torch.uint8,
                           device=device)
        del hold
        log(f'reserved {reserve_gb:.0f} GiB CUDA cache')
    log(f'loading distilled HunyuanVideo-1.5 pipeline from {model_path} ...')
    pipe = load_distilled_hyvideo_t2v(
        model_path=model_path, device_id=0, target_dtype=torch.bfloat16,
        flow_shift=cfg.get('flow_shift', 9.0),
    )
    pipe.to(device)
    n_double = len(pipe.transformer.double_blocks)
    n_single = len(pipe.transformer.single_blocks)
    assert n_double + n_single == L, (
        f'L mismatch: model has {n_double}+{n_single}={n_double+n_single} blocks, '
        f'config says {L}'
    )
    log(f'loaded; {n_double} double + {n_single} single = {L} blocks total')

    _DTYPE_MAP = {
        'fp32': torch.float32, 'bf16': torch.bfloat16, 'fp16': torch.float16,
    }
    V_DEVICE = torch.device(args.v_device)
    V_DTYPE  = _DTYPE_MAP[args.v_dtype]
    _V_CACHE: dict[int, "torch.Tensor"] = {}

    def V_for(layer_idx: int, t: int = 0) -> "torch.Tensor":
        """Single-timestep V: `t` is ignored — the compressed SVD saved one V
        per partition (t=0, `_single` suffix), reused on every step."""
        p_idx = layer_to_part[layer_idx]
        V = _V_CACHE.get(p_idx)
        if V is not None:
            return V
        l_start, l_end = partitions[p_idx]
        fp = args.svd_dir / (
            f"V_part{p_idx}_t0_layers{l_start}-{l_end}_k{cfg['k_target']}_single.pt"
        )
        log(f'lazy-load {fp.name} ({fp.stat().st_size/1e9:.1f} GB) -> '
            f'{V_DEVICE} as {V_DTYPE} ...')
        Vt = torch.load(fp, map_location='cpu', weights_only=False)['V']
        Vt = Vt.to(device=V_DEVICE, dtype=V_DTYPE).contiguous()
        _V_CACHE[p_idx] = Vt
        gb = Vt.element_size() * Vt.numel() / 1e9
        log(f'  partition {p_idx}: {tuple(Vt.shape)}  ~{gb:.1f} GB resident')
        return Vt

    needed_parts = sorted({layer_to_part[l_in] for (_, l_in) in target_tl}
                           | {layer_to_part[l_in + 1] for (_, l_in) in target_tl})
    log(f'V partitions this rank will touch: {needed_parts}')

    # ----- Hook plumbing -----
    state   = {'pass_idx': -1}
    in_ad   = {'flag': False}
    jac_store: dict[tuple[int, int], "torch.Tensor"] = dict(existing)
    n_target_total = len(target_tl) + len(existing)
    _RUN_T0 = [0.0]

    # B_tilde capture state. Populated only when compute_step_jac.
    capture: dict[str, dict] = {
        'pass_double0_kwargs': {},   # double_blocks[0] kwargs at each step
        'pass_x_post_last':    {},   # output of single_blocks[-1] at each step
        'cond_latents':        None, # invariant across steps; captured at step 0
        'thw':                 None, # (tt, th, tw) for unpatchify; invariant
        'step_timestep':       {},   # scheduler.step's `timestep` arg per call
        'step_sample_in':      {},   # scheduler.step's `sample` arg per call
        'step_idx_before':     {},   # _step_index value just before each step
    }
    sched_state = {'real_step': None, 'patched': False, 'sched_ref': None}

    class _AllTargetsRecorded(Exception):
        pass

    def projected_jacobian(block_fn, z, V_in, V_out, mode='vjp',
                           verbose=True, log_every=25):
        """V_out^T J(block_fn)(z) V_in (matches Wan2.1 implementation)."""
        z = z.detach()
        z_dev, z_dt = z.device, z.dtype
        r_in, r_out = V_in.shape[1], V_out.shape[1]
        d_in, d_out = V_in.shape[0], V_out.shape[0]
        OUT_DTYPE = torch.float32

        def col(V, j):
            return V[:, j].contiguous().to(device=z_dev, dtype=z_dt)

        def to_out(t, dev):
            return t.to(device=dev, dtype=OUT_DTYPE)

        def _sync():
            if z_dev.type == 'cuda':
                torch.cuda.synchronize(z_dev)

        def _log_iter(i, total, t0):
            if not verbose or ((i + 1) % log_every != 0 and (i + 1) != total):
                return
            _sync()
            el = time.time() - t0
            rate = (i + 1) / el if el > 0 else 0.0
            eta = (total - i - 1) / rate if rate > 0 else float('inf')
            print(f'      [{i+1:3d}/{total}]  {el:6.1f}s  {rate:5.2f} it/s  '
                  f'ETA {eta:6.1f}s', flush=True)

        if verbose:
            print(f"    projected_jacobian(mode={mode!r}): r_in={r_in}, r_out={r_out}, "
                  f"d_in={d_in}, d_out={d_out}; z on {z_dev} {z_dt}; "
                  f"V on {V_in.device} {V_in.dtype}; accumulator dtype = {OUT_DTYPE}",
                  flush=True)

        if mode == 'jvp':
            with torch.enable_grad():
                M = torch.empty(r_in, d_out, dtype=OUT_DTYPE, device=V_out.device)
                t0 = time.time()
                for j in range(r_in):
                    _, jvp = torch.func.jvp(block_fn, (z,), (col(V_in, j),))
                    M[j].copy_(to_out(jvp, V_out.device))
                    _log_iter(j, r_in, t0)
            return (M @ V_out.to(OUT_DTYPE)).T.contiguous()

        if mode == 'vjp':
            with torch.enable_grad():
                z_g = z.clone().requires_grad_(True)
                out = block_fn(z_g)
                G = torch.empty(r_out, d_in, dtype=OUT_DTYPE, device=V_in.device)
                t0 = time.time()
                for i in range(r_out):
                    (g,) = torch.autograd.grad(
                        out, z_g, col(V_out, i),
                        retain_graph=(i < r_out - 1),
                    )
                    G[i].copy_(to_out(g, V_in.device))
                    _log_iter(i, r_out, t0)
            return G @ V_in.to(OUT_DTYPE)

        if mode == 'vjp_no_retain':
            with torch.enable_grad():
                G = torch.empty(r_out, d_in, dtype=OUT_DTYPE, device=V_in.device)
                t0 = time.time()
                for i in range(r_out):
                    z_g = z.clone().requires_grad_(True)
                    out = block_fn(z_g)
                    (g,) = torch.autograd.grad(out, z_g, col(V_out, i))
                    G[i].copy_(to_out(g, V_in.device))
                    del out, z_g, g
                    _log_iter(i, r_out, t0)
            return G @ V_in.to(OUT_DTYPE)

        raise ValueError(f"unknown mode {mode!r}")

    def _pass_tick(_block, _args, _kwargs):
        if not in_ad['flag']:
            state['pass_idx'] += 1
            if state['pass_idx'] == 0:
                print(f'  [t=+{time.time() - _RUN_T0[0]:.1f}s] pass 0 (t=0) '
                      f'started — first block about to run', flush=True)
        return None

    by_lin: dict[int, set[int]] = {}
    for (t, l_in) in target_tl:
        by_lin.setdefault(l_in, set()).add(t)

    def make_pre_hook(l_in: int, target_steps: set[int]):
        l_out = l_in + 1
        # Block kind for the *output* block (l_out) — that's the one being hooked
        # and whose Jacobian we compute.
        out_is_double = (l_out < num_double)

        def hook(block_next, h_args, kwargs):
            if in_ad['flag']:
                return None
            step = state['pass_idx']
            if step not in target_steps:
                return None
            if (step, l_in) in jac_store:
                return None

            # Snapshot kwargs so the inner block_fn can replay with a perturbed
            # img stream. We never mutate the captured templates.
            if out_is_double:
                # Double block: kwargs has img/txt/vec/freqs_cis/text_mask/
                # attn_param/is_flash/block_idx. We perturb img.
                img_t   = kwargs['img'].detach().clone()
                txt_t   = kwargs['txt'].detach().clone()
                vec_t   = kwargs['vec']
                freqs_t = kwargs.get('freqs_cis')
                tm_t    = kwargs.get('text_mask')
                ap_t    = kwargs.get('attn_param')
                isf_t   = kwargs.get('is_flash', False)
                bi_t    = kwargs.get('block_idx')
                z_full  = img_t[0, :P_tok].reshape(-1)

                def block_fn(z_flat):
                    img_in = img_t.clone()
                    img_in[0, :P_tok] = z_flat.reshape(P_tok, Q_dim)
                    img_out, _txt_out = block_next(
                        img=img_in, txt=txt_t, vec=vec_t, freqs_cis=freqs_t,
                        text_mask=tm_t, attn_param=ap_t, is_flash=isf_t,
                        block_idx=bi_t,
                    )
                    return img_out[0, :P_tok].reshape(-1)
            else:
                # Single block: kwargs has x/vec/txt_len/freqs_cis/text_mask/
                # attn_param/is_flash. x is concat (img | txt). Perturb img portion.
                x_t      = kwargs['x'].detach().clone()
                vec_t    = kwargs['vec']
                txt_len  = kwargs['txt_len']
                freqs_t  = kwargs.get('freqs_cis')
                tm_t     = kwargs.get('text_mask')
                ap_t     = kwargs.get('attn_param')
                isf_t    = kwargs.get('is_flash', False)
                z_full   = x_t[0, :P_tok].reshape(-1)

                def block_fn(z_flat):
                    x_in = x_t.clone()
                    x_in[0, :P_tok] = z_flat.reshape(P_tok, Q_dim)
                    x_out = block_next(
                        x=x_in, vec=vec_t, txt_len=txt_len, freqs_cis=freqs_t,
                        text_mask=tm_t, attn_param=ap_t, is_flash=isf_t,
                    )
                    return x_out[0, :P_tok].reshape(-1)

            print(f'  [t=+{time.time() - _RUN_T0[0]:.1f}s] hook t={step}, '
                  f'l_in={l_in} -> loading V (lazy) and starting projected_jacobian',
                  flush=True)
            t_v = time.time()
            V_in_  = V_for(l_in,  step)
            V_out_ = V_for(l_out, step)
            print(f'  [t=+{time.time() - _RUN_T0[0]:.1f}s] V ready '
                  f'({time.time()-t_v:.1f}s); entering projected_jacobian',
                  flush=True)

            in_ad['flag'] = True
            try:
                t_pj = time.time()
                J_tilde = projected_jacobian(
                    block_fn, z_full, V_in_, V_out_, mode=args_mode,
                )
                print(f'  [t=+{time.time() - _RUN_T0[0]:.1f}s] projected_jacobian '
                      f'done in {time.time()-t_pj:.1f}s', flush=True)
            finally:
                in_ad['flag'] = False

            jac_store[(step, l_in)] = J_tilde.detach().to(torch.float32).cpu()
            done, want = len(jac_store), n_target_total
            print(f'  recorded Ã[t={step}, l_in={l_in}]  '
                  f'shape={tuple(J_tilde.shape)}  ({done}/{want})', flush=True)

            if done % checkpoint_every == 0:
                _save_shard(out_path, jac_store, args, partitions, layer_to_part,
                            cfg, T, L, target_tl_full)
                print(f'  checkpoint -> {out_path.name}', flush=True)

            # Early-stop only when we're NOT collecting B_tilde — otherwise we
            # need every subsequent step's state too (notably the final
            # scheduler.step call) for the inter-step replay.
            if done >= want and not compute_step_jac:
                raise _AllTargetsRecorded
            return None

        return hook

    args_mode = args.mode
    checkpoint_every = 25
    target_tl_full = sorted(target_tl | set(existing.keys()))

    # Pass-tick on the first block (double_blocks[0] is unified index 0).
    handles = [pipe.transformer.double_blocks[0].register_forward_pre_hook(
        _pass_tick, with_kwargs=True)]
    for l_in, steps in by_lin.items():
        l_out = l_in + 1
        if l_out < num_double:
            target_block = pipe.transformer.double_blocks[l_out]
        else:
            target_block = pipe.transformer.single_blocks[l_out - num_double]
        handles.append(
            target_block.register_forward_pre_hook(
                make_pre_hook(l_in, steps), with_kwargs=True,
            )
        )

    # ---- B_tilde capture hooks (rank 0 only) -------------------------------
    if compute_step_jac:
        def _capture_double0_kwargs(_block, _args, _kwargs):
            if not in_ad['flag']:
                step = state['pass_idx']
                # The kwargs include img/txt/vec/freqs_cis/text_mask/attn_param/...
                # We snapshot the values we need; img is overwritten each step
                # but we never need step-t's img for B_tilde (we get z from the
                # post-single-last hook instead).
                snap = {
                    'txt': _kwargs['txt'].detach().clone(),
                    'vec': _kwargs['vec'].detach().clone(),
                    'freqs_cis': _kwargs.get('freqs_cis'),
                    'text_mask': _kwargs.get('text_mask'),
                    'attn_param': dict(_kwargs.get('attn_param') or {}),
                    'is_flash': _kwargs.get('is_flash', False),
                }
                capture['pass_double0_kwargs'][step] = snap
                if capture['thw'] is None and 'thw' in snap['attn_param']:
                    capture['thw'] = tuple(snap['attn_param']['thw'])
            return None

        # Capture the IMG portion of the LAST block's output, regardless of kind:
        #   double block: forward returns (img, txt) tuple — take img directly.
        #   single block: forward returns concatenated x — slice [:, :P_tok].
        # In either case the result is shaped (1, P_tok, hidden) and is what
        # final_layer consumes inside the transformer's chain.
        def _capture_last_block_img(_block, _args, _output):
            if not in_ad['flag']:
                step = state['pass_idx']
                if isinstance(_output, tuple):
                    capture['pass_x_post_last'][step] = _output[0].detach().clone()
                else:
                    capture['pass_x_post_last'][step] = _output[:, :P_tok].detach().clone()

        def _capture_cond_latents_pre(_module, _args):
            # Pre-hook on transformer.img_in: input is `latents_concat` along the
            # channel dim. Conditioning channels follow the in_channels latent
            # channels — for the 480p_t2v variant that's 32 latent + 33 cond = 65
            # total (the cond piece packs `cond_latents` from
            # _prepare_cond_latents plus the multitask_mask). Capture once.
            if capture['cond_latents'] is None and not in_ad['flag']:
                latents_concat = _args[0]
                in_channels = pipe.transformer.config.in_channels
                C_total = latents_concat.shape[1]
                if C_total <= in_channels:
                    raise RuntimeError(
                        f"img_in input has {C_total} channels but transformer "
                        f"in_channels={in_channels}; cannot split off cond_latents."
                    )
                capture['cond_latents'] = latents_concat[:, in_channels:].detach().clone()
                log(f'  captured cond_latents shape={tuple(capture["cond_latents"].shape)} '
                    f'(latents_concat had {C_total} channels; latent half = {in_channels})')

        handles.append(
            pipe.transformer.double_blocks[0].register_forward_pre_hook(
                _capture_double0_kwargs, with_kwargs=True,
            )
        )
        # The "last block" depends on whether single_blocks is non-empty.
        last_block = (pipe.transformer.single_blocks[-1] if num_single > 0
                      else pipe.transformer.double_blocks[-1])
        handles.append(
            last_block.register_forward_hook(_capture_last_block_img)
        )
        handles.append(
            pipe.transformer.img_in.register_forward_pre_hook(_capture_cond_latents_pre)
        )

        # Class-level monkey-patch FlowMatchDiscreteScheduler.step to capture
        # (timestep, sample, _step_index) per call. _step_index is the only
        # mutable state needed for restoration.
        from hyvideo.schedulers.scheduling_flow_match_discrete import (
            FlowMatchDiscreteScheduler,
        )
        sched_state['real_step'] = FlowMatchDiscreteScheduler.step

        def patched_step(self_sched, model_output, timestep, sample, *xargs, **xkwargs):
            if sched_state['sched_ref'] is None:
                sched_state['sched_ref'] = self_sched
            if (not in_ad['flag']):
                t_idx = len(capture['step_timestep'])
                ts = timestep.detach().clone() if isinstance(timestep, torch.Tensor) else timestep
                capture['step_timestep'][t_idx] = ts
                capture['step_sample_in'][t_idx] = sample.detach().clone()
                # _step_index becomes set on first step; if None it'll be
                # _init_step_index(timestep) inside .step. We snapshot what
                # IT WILL BE before step.step() returns.
                if self_sched._step_index is None:
                    self_sched._init_step_index(timestep)
                capture['step_idx_before'][t_idx] = int(self_sched._step_index)
            return sched_state['real_step'](
                self_sched, model_output, timestep, sample, *xargs, **xkwargs,
            )

        FlowMatchDiscreteScheduler.step = patched_step
        sched_state['patched'] = True

    log(f'registered 1 pass-tick + {len(by_lin)} Jacobian hook(s)'
        f'{" + B_tilde capture hooks" if compute_step_jac else ""}; '
        f'{len(target_tl)} pending pairs to record')

    _RUN_T0[0] = time.time()
    log('entering pipe(...)')
    try:
        with torch.no_grad():
            _ = pipe(
                prompt=args.prompt,
                aspect_ratio=cfg['aspect_ratio'],
                video_length=cfg['video_length'],
                num_inference_steps=cfg['sampling_steps'],
                guidance_scale=cfg['guide_scale'],
                flow_shift=cfg['flow_shift'],
                seed=cfg['seed'],
                prompt_rewrite=False,
                enable_sr=False,
                output_type='latent', return_dict=False,
            )
    except _AllTargetsRecorded:
        log(f'early-stop: all targets recorded after {time.time() - _RUN_T0[0]:.1f}s')
    finally:
        for h in handles:
            h.remove()
        if sched_state.get('patched'):
            from hyvideo.schedulers.scheduling_flow_match_discrete import (
                FlowMatchDiscreteScheduler,
            )
            FlowMatchDiscreteScheduler.step = sched_state['real_step']
            sched_state['patched'] = False
    elapsed = time.time() - _RUN_T0[0]
    log(f'inference elapsed {elapsed:.1f}s; recorded {len(jac_store)}/{n_target_total} A_tilde')

    # ----- B_tilde phase (rank 0 only) -------------------------------------
    b_tilde: dict[tuple[int], "torch.Tensor"] = dict(existing_b)
    if compute_step_jac:
        scheduler_inst = sched_state['sched_ref']
        if scheduler_inst is None:
            log('[warn] no scheduler instance was captured; skipping B_tilde')
        elif capture['thw'] is None:
            log('[warn] thw was not captured; skipping B_tilde')
        else:
            num_steps_seen = len(capture['step_timestep'])
            log(f'starting B_tilde phase: scheduler.step calls captured = {num_steps_seen}')
            assert num_steps_seen == T, (
                f'expected {T} scheduler.step calls, captured {num_steps_seen}'
            )
            tt, th, tw = capture['thw']
            cond_latents = capture['cond_latents']
            assert cond_latents is not None, "cond_latents was not captured"

            # Embed-weight dtype controls what img_in expects.
            emb_w_dtype = next(pipe.transformer.img_in.parameters()).dtype
            t_b0 = time.time()
            for t_idx in range(T - 1):
                if (t_idx,) in b_tilde:
                    continue

                # Already img-only, shape (1, P_tok, hidden) — see _capture_last_block_img.
                z_post_last = capture['pass_x_post_last'][t_idx]
                z_post_last_img_flat = z_post_last.reshape(-1).detach()

                kwargs_t   = capture['pass_double0_kwargs'][t_idx]
                kwargs_tp1 = capture['pass_double0_kwargs'][t_idx + 1]

                vec_t          = kwargs_t['vec']
                txt_tp1        = kwargs_tp1['txt']
                vec_tp1        = kwargs_tp1['vec']
                freqs_tp1      = kwargs_tp1.get('freqs_cis')
                tm_tp1         = kwargs_tp1.get('text_mask')
                ap_tp1         = kwargs_tp1.get('attn_param')
                isf_tp1        = kwargs_tp1.get('is_flash', False)

                timestep_t        = capture['step_timestep'][t_idx]
                sample_in_t       = capture['step_sample_in'][t_idx]
                step_idx_before_t = capture['step_idx_before'][t_idx]

                V_in_step  = V_for(L - 1, t_idx)
                V_out_step = V_for(0,     t_idx + 1)

                def step_block0_fn(z_perturbed_flat,
                                   _vec_t=vec_t,
                                   _ts=timestep_t, _sample=sample_in_t,
                                   _idx=step_idx_before_t,
                                   _txt_tp1=txt_tp1, _vec_tp1=vec_tp1,
                                   _freqs_tp1=freqs_tp1, _tm_tp1=tm_tp1,
                                   _ap_tp1=ap_tp1, _isf_tp1=isf_tp1):
                    # The original transformer forward runs inside
                    # `torch.autocast(cuda, dtype=bf16)` (see pipeline __call__),
                    # which auto-casts dtype-mixed inputs at op boundaries. We
                    # mirror that here so captured fp32-mode kwargs (e.g. txt
                    # post-text-encoder before any model bf16 cast) land on bf16
                    # weights cleanly.
                    z_dt = z_perturbed_flat.dtype
                    with torch.amp.autocast('cuda', dtype=emb_w_dtype, enabled=True):
                        img_post = z_perturbed_flat.reshape(P_tok, Q_dim).unsqueeze(0)
                        # final_layer + unpatchify -> noise_pred at step t
                        head_out = pipe.transformer.final_layer(img_post, _vec_t.to(z_dt))
                        noise_pred = pipe.transformer.unpatchify(head_out, tt, th, tw)
                        # Scheduler runs in fp32 internally; that's fine — its
                        # output goes back through autocast's casts on the next op.
                        scheduler_inst._step_index = _idx
                        step_out = scheduler_inst.step(
                            noise_pred, _ts, _sample, return_dict=False,
                        )
                        latents_tp1 = step_out[0]
                        # Concat with cond_latents (invariant) -> latents_concat at t+1.
                        latents_concat = torch.cat(
                            [latents_tp1.to(emb_w_dtype),
                             cond_latents.to(latents_tp1.device, dtype=emb_w_dtype)],
                            dim=1,
                        )
                        # img_in (PatchEmbed) -> tokens at step t+1
                        tokens = pipe.transformer.img_in(latents_concat).to(z_dt)
                        # double_blocks[0] at step t+1
                        img_out, _txt_out = pipe.transformer.double_blocks[0](
                            img=tokens, txt=_txt_tp1, vec=_vec_tp1,
                            freqs_cis=_freqs_tp1, text_mask=_tm_tp1,
                            attn_param=_ap_tp1, is_flash=_isf_tp1, block_idx=0,
                        )
                        return img_out[0, :P_tok].reshape(-1)

                in_ad['flag'] = True
                try:
                    t_pj = time.time()
                    J_step = projected_jacobian(
                        step_block0_fn, z_post_last_img_flat, V_in_step, V_out_step,
                        mode=args_mode, verbose=False,
                    )
                    log(f'  B_tilde[(t={t_idx},)] computed in {time.time()-t_pj:.1f}s  '
                        f'shape={tuple(J_step.shape)}')
                finally:
                    in_ad['flag'] = False

                b_tilde[(t_idx,)] = J_step.detach().to(torch.float32).cpu()

                if (t_idx + 1) % 5 == 0:
                    _save_shard(out_path, jac_store, args, partitions, layer_to_part,
                                cfg, T, L, target_tl_full, b_tilde=b_tilde)
                    log(f'  B checkpoint -> {out_path.name}  ({len(b_tilde)}/{T-1})')

            log(f'B_tilde phase done in {time.time()-t_b0:.1f}s; '
                f'{len(b_tilde)}/{T-1} step Jacobians')

    if torch.cuda.is_available():
        log(f'GPU peak: allocated {torch.cuda.max_memory_allocated()/2**30:.2f} GiB, '
            f'reserved {torch.cuda.max_memory_reserved()/2**30:.2f} GiB')
    _save_shard(out_path, jac_store, args, partitions, layer_to_part,
                cfg, T, L, target_tl_full, b_tilde=b_tilde)
    log(f'saved -> {out_path}  ({out_path.stat().st_size/1e6:.2f} MB)')
    a_done = (len(jac_store) == n_target_total)
    b_done = (not compute_step_jac) or (len(b_tilde) == T - 1)
    return 0 if (a_done and b_done) else 3


def _save_shard(out_path, jac_store, args, partitions, layer_to_part,
                cfg, T, L, target_tl_full, b_tilde=None):
    import torch
    torch.save({
        'A_tilde':       dict(jac_store),
        'B_tilde':       dict(b_tilde) if b_tilde else {},
        'rank':          args.rank,
        'num_shards':    args.num_shards,
        'prompt':        args.prompt,
        'mode':          args.mode,
        'V_dtype':       args.v_dtype,
        'V_device':      args.v_device,
        'partitions':    partitions,
        'layer_to_part': layer_to_part,
        'k':             cfg['k_target'],
        'T':             T,
        'L':             L,
        'targets':       target_tl_full,
    }, out_path)


def main() -> int:
    args = parse_args()
    if args.worker:
        if args.target_tl is None or args.out_dir is None:
            print('worker mode requires --target-tl and --out-dir', file=sys.stderr)
            return 2
        return run_worker(args)
    if args.gpus is None:
        print('orchestrator mode requires --gpus, e.g. --gpus 0,1,2,3',
              file=sys.stderr)
        return 2
    return run_orchestrator(args)


if __name__ == '__main__':
    sys.exit(main())
