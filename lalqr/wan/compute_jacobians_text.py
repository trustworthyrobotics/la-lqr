"""Full-sweep projected text Jacobian collection on Wan2.1-T2V-14B
(lightx2v 4-step distill), per-timestep V edition.

Mirror of `models/Wan2.1/compute_jacobians_text.py`, but:
  * Targets T2V-14B with the lightx2v rank-64 4-step distillation LoRA merged
    in (via `_lightx2v.load_distilled_wan_t2v`).
  * 4 sampling steps, guide_scale=1.0. _lightx2v patches WanT2V.generate
    to skip the uncond pass at guide_scale==1.0; pass_idx == step directly,
    no parity gate needed.
  * Reads V per-(t, l) from `V_part{p}_t{t}_layers...`. J_text[(t, l)] uses
    V_{l, t} on output.


For every (denoising step t, DiT block l) pair on a single Wan2.1 trajectory,
computes the projected Jacobian of the block's output w.r.t. the broadcast
text-context shift u in R^{Q_dim}:

    delta_c[pos, :] = u     for pos in [0, n_active)
                      0     otherwise
    J_text[(t, l)]  = V_l^T J_block_l(c -> output) at u = 0    in R^{k x Q_dim}

i.e. u is the per-token shift applied uniformly to every active token in the
cross-attention text context. No contrastive prompts, no SVD on the text side
-- the dynamics are linearized directly with respect to the mean-pooled text
embedding. r_text = Q_dim = wan_cfg.dim.

Total: T * L entries. The LQR notebook sources both within-step
(J_text[t, l_in+1]) and across-step (J_text[t+1, 0]) B-matrices from this
single sweep.

Two roles in one file (mirrors compute_jacobians_full.py):

  * Orchestrator (`--gpus 0,1,2,3`): shards the (t, l) sweep by contiguous l
    ranges (one shard per GPU), spawns one worker per GPU with
    CUDA_VISIBLE_DEVICES pinned, waits, and merges the per-shard `.pt` files
    into a single `B_text__full.pt`.

  * Worker (`--worker --rank R --target-tl <json> ...`): loads Wan2.1 on its
    pinned GPU, registers a single `_pass_tick` pre-hook on block 0 plus one
    Jacobian pre-hook per `l` in its shard, captures `n_active` via a
    one-shot pre-hook on `wan_t2v.model.text_embedding`, runs
    `wan_t2v.generate(...)` once, and saves its `jac_store` to
    `<out_dir>/shard_rank<R>.pt`. Resume is supported.

Unlike `compute_jacobians_full.py`, no scheduler-class monkey-patch is needed:
the text input enters the trajectory only via cross-attention inside DiT
blocks, never through `head` / `unpatchify` / `CFG combine` /
`scheduler.step` / `patch_embedding`. The across-step text Jacobian therefore
collapses to a regular block-Jacobian on `block_0` of step t+1.

Typical use:
    bash run_jacobians_text.sh
or directly:
    python compute_jacobians_text.py --gpus 0,1,2,3 --prompt "perfume bottle"
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

_COMMON_DIR = Path(__file__).resolve().parents[1] / 'common'
if str(_COMMON_DIR) not in sys.path:
    sys.path.insert(0, str(_COMMON_DIR))
from _paths import ensure_upstream, hf_hub_cache, setup_hf_env  # noqa: E402


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    # Orchestrator + worker:
    p.add_argument('--gpus', type=str, default=None,
                   help='Comma-separated physical GPU indices (orchestrator mode). '
                        'E.g. "0,1,2,3". If omitted, --worker must be set.')
    p.add_argument('--svd-dir', type=Path, required=True,
                   help='Directory containing config.json, svd_summary.pt, V_part*.pt.')
    p.add_argument('--prompt', type=str, default='guitar',
                   help='Prompt to drive the trajectory.')
    p.add_argument('--mode', type=str, default='vjp',
                   choices=['vjp', 'vjp_no_retain'])
    p.add_argument('--v-device', type=str, default='cpu', choices=['cpu', 'cuda'],
                   help='Where V partitions live. cpu (default) keeps GPU peak low.')
    p.add_argument('--v-dtype', type=str, default='fp32',
                   choices=['fp32', 'bf16', 'fp16'],
                   help='Storage dtype of the V projection matrices. '
                        'The autograd input u and the Jacobian accumulator are '
                        'always fp32 regardless of this setting -- this knob '
                        'only controls how V itself is stored / projected against.')
    p.add_argument('--out-name', type=str, default=None,
                   help='Override output directory name under svd-dir. '
                        "Default: 'B_text_full__<prompt>__<mode>__v<v_dtype>'.")
    p.add_argument('--resume', action='store_true',
                   help='Skip (t, l) already present in the per-rank shard file.')
    p.add_argument('--num-cpu-threads', type=int, default=None,
                   help='Override torch.set_num_threads in each worker.')

    # Worker-only:
    p.add_argument('--worker', action='store_true',
                   help='Run as one shard worker (set by orchestrator).')
    p.add_argument('--rank', type=int, default=0)
    p.add_argument('--num-shards', type=int, default=1)
    p.add_argument('--target-tl', type=str, default=None,
                   help='JSON list of [t, l] pairs for this worker.')
    p.add_argument('--out-dir', type=Path, default=None)

    return p.parse_args()


# ---------------------------------------------------------------------------
# HF env (shared by all modes that load WanT2V)
# ---------------------------------------------------------------------------

def _setup_hf_env() -> None:
    setup_hf_env()


def _import_wan():
    """Import wan and return (wan_module, WAN_CONFIGS, SIZE_CONFIGS)."""
    ensure_upstream("wan")
    import wan
    from wan.configs import WAN_CONFIGS, SIZE_CONFIGS
    return wan, WAN_CONFIGS, SIZE_CONFIGS


# ---------------------------------------------------------------------------
# Sharding (mirrors compute_jacobians_full.py)
# ---------------------------------------------------------------------------

def make_layer_shards(num_l: int, num_shards: int) -> list[list[int]]:
    """Split range(num_l) into `num_shards` contiguous chunks (sizes differ by ≤1)."""
    chunks: list[list[int]] = []
    base, extra = divmod(num_l, num_shards)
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
    num_l = L           # we sweep block index l in [0, L)
    total = T * num_l
    print(f'[orchestrator] T={T}  L={L}  -> {total} (t, l) pairs total')
    print(f'[orchestrator] partitions: {cfg["partitions"]}')
    print(f'[orchestrator] sharding by l across {num_shards} GPUs: {gpus}')

    layer_shards = make_layer_shards(num_l, num_shards)
    out_name = args.out_name or (
        f'B_text_full__{args.prompt[:30].replace(" ", "_")}__{args.mode}__v{args.v_dtype}'
    )
    out_dir = args.svd_dir / out_name
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f'[orchestrator] out_dir = {out_dir}')

    # Pre-print shard layout.
    for rank, (gpu, layers) in enumerate(zip(gpus, layer_shards)):
        parts_touched = sorted({summary['layer_to_part'][l] for l in layers})
        n_pairs = T * len(layers)
        l_lo, l_hi = (layers[0], layers[-1]) if layers else (None, None)
        print(f'  rank {rank}  gpu {gpu}  l [{l_lo}..{l_hi}]  '
              f'({len(layers)} layers × {T} steps = {n_pairs} pairs)  '
              f'V partitions touched: {parts_touched}')

    # Save run-level config alongside the shards.
    (out_dir / 'config.json').write_text(json.dumps({
        'svd_dir':       str(args.svd_dir),
        'prompt':        args.prompt,
        'mode':          args.mode,
        'v_device':      args.v_device,
        'v_dtype':       args.v_dtype,
        'gpus':          gpus,
        'partitions':    cfg['partitions'],
        'T':             T,
        'L':             L,
    }, indent=2))

    # Spawn workers.
    procs: list[tuple[int, int, subprocess.Popen, "Path"]] = []
    log_dir = out_dir / 'logs'
    log_dir.mkdir(exist_ok=True)
    for rank, (gpu, layers) in enumerate(zip(gpus, layer_shards)):
        if not layers:
            print(f'[orchestrator] rank {rank} has no layers; skipping')
            continue
        target = [[t, l] for t in range(T) for l in layers]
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
        if args.resume:
            cmd.append('--resume')
        if args.num_cpu_threads is not None:
            cmd.extend(['--num-cpu-threads', str(args.num_cpu_threads)])
        log_path = log_dir / f'rank{rank}.log'
        log_f = open(log_path, 'w')
        print(f'[orchestrator] launching rank {rank} on physical gpu {gpu} '
              f'(log: {log_path})')
        p = subprocess.Popen(cmd, env=env, stdout=log_f, stderr=subprocess.STDOUT)
        procs.append((rank, gpu, p, log_path))

    # Wait.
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

    # Merge.
    print('[orchestrator] merging shards ...')
    merged: dict[tuple[int, int], "torch.Tensor"] = {}
    n_active_seen: int | None = None
    for (rank, _, _, _) in procs:
        shard_path = out_dir / f'shard_rank{rank}.pt'
        if not shard_path.exists():
            print(f'  [warn] missing {shard_path}')
            continue
        d = torch.load(shard_path, map_location='cpu', weights_only=False)
        merged.update(d['B_text'])
        if n_active_seen is None:
            n_active_seen = d.get('n_active')
        elif d.get('n_active') is not None and d.get('n_active') != n_active_seen:
            print(f'  [warn] n_active mismatch across shards: '
                  f'{n_active_seen} vs {d.get("n_active")}')
        print(f'  rank {rank}: {len(d["B_text"])} entries  ({shard_path.name})')

    final_path = out_dir / 'B_text__full.pt'
    final_r_text = int(next(iter(merged.values())).shape[1]) if merged else None
    torch.save({
        'B_text':        merged,
        'prompt':        args.prompt,
        'mode':          args.mode,
        'V_dtype':       args.v_dtype,
        'V_device':      args.v_device,
        'partitions':    cfg['partitions'],
        'layer_to_part': summary['layer_to_part'],
        'k':             cfg['k_target'],
        'r_text':        final_r_text,
        'n_active':      n_active_seen,
        'T':             T,
        'L':             L,
        'num_shards':    num_shards,
        'gpus':          gpus,
        'note': ('B_text[(t, l)] = V_l^T J_block_l(c -> output) at u=0, where '
                 'delta_c[pos, :] = u for pos in [0, n_active), 0 otherwise; '
                 'u is the per-token shift in cross-attention text-context space '
                 '(R^Q_dim). Within-step transition (t, l_in) consumes '
                 'B_text[(t, l_in+1)]; across-step transition t consumes '
                 'B_text[(t+1, 0)].'),
    }, final_path)
    have, want = len(merged), T * num_l
    print(f'[orchestrator] merged {have}/{want} entries  '
          f'-> {final_path}  ({final_path.stat().st_size / 1e6:.1f} MB)')
    if have < want:
        missing = [(t, l) for t in range(T) for l in range(num_l)
                   if (t, l) not in merged]
        print(f'  [warn] {len(missing)} entries missing, e.g. {missing[:5]}')
    return 0 if have == want else 2


# ---------------------------------------------------------------------------
# Worker
# ---------------------------------------------------------------------------

def run_worker(args: argparse.Namespace) -> int:
    import torch

    rank = args.rank
    log = lambda msg: print(f'[rank {rank}] {msg}', flush=True)

    log(f'CUDA_VISIBLE_DEVICES={os.environ.get("CUDA_VISIBLE_DEVICES")!r}  '
        f'num_shards={args.num_shards}  mode={args.mode}  '
        f'v_device={args.v_device} v_dtype={args.v_dtype}')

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
    if args.resume and out_path.exists():
        d = torch.load(out_path, map_location='cpu', weights_only=False)
        existing = dict(d.get('B_text', {}))
        before = len(target_tl)
        target_tl = {tl for tl in target_tl if tl not in existing}
        log(f'resume: {len(existing)} already done; {before - len(target_tl)} skipped; '
            f'{len(target_tl)} remaining')
        if not target_tl:
            log('all targets already present; exiting.')
            return 0

    cfg = json.loads((args.svd_dir / 'config.json').read_text())
    summary = torch.load(args.svd_dir / 'svd_summary.pt',
                         map_location='cpu', weights_only=False)
    L = summary['c_means'].shape[1]
    T = cfg['sampling_steps']
    partitions = [tuple(p) for p in cfg['partitions']]
    layer_to_part = summary['layer_to_part']

    layer_set = sorted({l for _, l in target_tl})
    log(f'targets: {len(target_tl)} pairs over l [{layer_set[0]}..{layer_set[-1]}]  '
        f'({len(layer_set)} layers × steps)')

    # ------------------------------------------------------------------
    # Wan2.1 model load.
    # ------------------------------------------------------------------
    _setup_hf_env()
    wan, WAN_CONFIGS, SIZE_CONFIGS = _import_wan()
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from _lightx2v import load_distilled_wan_t2v

    SIZE = cfg.get('size', "832*480")

    wan_cfg = WAN_CONFIGS["t2v-14B"]
    log('loading distilled WanT2V (T2V-14B + lightx2v 4-step LoRA) ...')
    wan_t2v = load_distilled_wan_t2v(device_id=0, t5_cpu=True, use_usp=False)
    n_blocks = len(wan_t2v.model.blocks)
    log(f'loaded; {n_blocks} DiT blocks')
    assert n_blocks == L, f'L mismatch: model has {n_blocks} blocks, summary says {L}'

    # Token-space dims.
    p_t, p_h, p_w = wan_cfg.patch_size
    t_stride, h_stride, w_stride = wan_cfg.vae_stride
    W_px, H_px = SIZE_CONFIGS[SIZE]
    H_tok = H_px // (h_stride * p_h)
    W_tok = W_px // (w_stride * p_w)
    F_tok = ((cfg['frame_num'] - 1) // t_stride + 1) // p_t
    P_tok = F_tok * H_tok * W_tok
    Q_dim = wan_cfg.dim
    D_flat = P_tok * Q_dim
    assert D_flat == cfg['D'], f"D mismatch: derived {D_flat} vs cfg {cfg['D']}"
    log(f'F={F_tok} H={H_tok} W={W_tok} Q={Q_dim} -> P_tok={P_tok} D={D_flat:,}')

    # ------------------------------------------------------------------
    # Control-input space: u in R^{Q_dim} is the per-token shift applied
    # uniformly to every active token of the cross-attention text context.
    # No contrastive prompts, no SVD on the text side.
    # ------------------------------------------------------------------
    _DTYPE_MAP = {
        'fp32': torch.float32,
        'bf16': torch.bfloat16,
        'fp16': torch.float16,
    }
    # The autograd input u and the Jacobian accumulator are kept in fp32
    # regardless of --v-dtype, so that lowering V's storage dtype isolates
    # V's precision as the only variable affecting Jacobian quality.
    r_text   = Q_dim
    U_DTYPE  = torch.float32
    OUT_DTYPE = torch.float32
    U_DEVICE = torch.device('cuda', 0)   # CUDA_VISIBLE_DEVICES already pins this
    log(f'r_text = Q_dim = {r_text}; u on {U_DEVICE} as {U_DTYPE}; '
        f'Jacobian accumulator dtype = {OUT_DTYPE}')

    # ------------------------------------------------------------------
    # V loader (lazy, CPU-resident by default).
    # ------------------------------------------------------------------
    V_DEVICE = torch.device(args.v_device)
    V_DTYPE  = _DTYPE_MAP[args.v_dtype]
    _V_CACHE: dict[tuple[int, int], "torch.Tensor"] = {}

    def V_for(layer_idx: int, t: int) -> "torch.Tensor":
        p_idx = layer_to_part[layer_idx]
        key = (p_idx, t)
        V = _V_CACHE.get(key)
        if V is not None:
            return V
        l_start, l_end = partitions[p_idx]
        fp = args.svd_dir / (
            f"V_part{p_idx}_t{t}_layers{l_start}-{l_end}_k{cfg['k_target']}.pt"
        )
        log(f'lazy-load {fp.name} ({fp.stat().st_size/1e9:.1f} GB) -> '
            f'{V_DEVICE} as {V_DTYPE} ...')
        Vt = torch.load(fp, map_location='cpu', weights_only=False)['V']
        Vt = Vt.to(device=V_DEVICE, dtype=V_DTYPE).contiguous()
        _V_CACHE[key] = Vt
        gb = Vt.element_size() * Vt.numel() / 1e9
        log(f'  partition {p_idx} t={t}: {tuple(Vt.shape)}  ~{gb:.1f} GB resident')
        return Vt

    needed_parts = sorted({layer_to_part[l] for (_, l) in target_tl})
    log(f'V partitions this rank will touch: {needed_parts}')

    # ------------------------------------------------------------------
    # Hook plumbing.
    # ------------------------------------------------------------------
    state   = {'pass_idx': -1, 'n_active': None}
    in_ad   = {'flag': False}
    jac_store: dict[tuple[int, int], "torch.Tensor"] = dict(existing)
    n_target_total = len(target_tl) + len(existing)
    _RUN_T0 = [0.0]

    class _AllTargetsRecorded(Exception):
        pass

    def projected_jacobian_text(block_fn_u, V_out, mode='vjp',
                                verbose=True, log_every=25):
        """For block_fn_u: R^{r_text} -> R^{D_out}, compute V_out^T @ J(block_fn_u)(0).

        Mirrors compute_jacobians_full.py:projected_jacobian, but the input
        is the Q_dim-dim text-context shift u directly (broadcast across active
        tokens inside block_fn_u) rather than a flattened activation z.
        Returns (r_out, r_text).
        """
        r_out = V_out.shape[1]
        d_out = V_out.shape[0]
        u_zero = torch.zeros(r_text, dtype=U_DTYPE, device=U_DEVICE)

        def _sync():
            if U_DEVICE.type == 'cuda':
                torch.cuda.synchronize(U_DEVICE)

        def _log_iter(i, total, t0):
            if not verbose:
                return
            if (i + 1) % log_every != 0 and (i + 1) != total:
                return
            _sync()
            el = time.time() - t0
            rate = (i + 1) / el if el > 0 else 0.0
            eta = (total - i - 1) / rate if rate > 0 else float('inf')
            print(f'      [{i+1:3d}/{total}]  {el:6.1f}s  {rate:5.2f} it/s  '
                  f'ETA {eta:6.1f}s', flush=True)

        if verbose:
            print(f"    projected_jacobian_text(mode={mode!r}): r_text={r_text}, "
                  f"r_out={r_out}, d_out={d_out}; u on {u_zero.device} {u_zero.dtype}; "
                  f"V_out on {V_out.device} {V_out.dtype}; "
                  f"G accumulator dtype = {OUT_DTYPE}; "
                  f"torch.get_num_threads()={torch.get_num_threads()}", flush=True)

        if mode == 'vjp':
            with torch.enable_grad():
                u_g = u_zero.clone().requires_grad_(True)
                out = block_fn_u(u_g)                              # (D_out,)
                G = torch.empty(r_out, r_text,
                                dtype=OUT_DTYPE, device=V_out.device)
                t0 = time.time()
                for i in range(r_out):
                    cot = V_out[:, i].contiguous().to(device=out.device, dtype=out.dtype)
                    (g,) = torch.autograd.grad(
                        out, u_g, cot,
                        retain_graph=(i < r_out - 1),
                    )
                    G[i].copy_(g.to(device=V_out.device, dtype=OUT_DTYPE))
                    _log_iter(i, r_out, t0)
            return G

        if mode == 'vjp_no_retain':
            with torch.enable_grad():
                G = torch.empty(r_out, r_text,
                                dtype=OUT_DTYPE, device=V_out.device)
                t0 = time.time()
                for i in range(r_out):
                    u_g = u_zero.clone().requires_grad_(True)
                    out = block_fn_u(u_g)
                    cot = V_out[:, i].contiguous().to(device=out.device, dtype=out.dtype)
                    (g,) = torch.autograd.grad(out, u_g, cot)
                    G[i].copy_(g.to(device=V_out.device, dtype=OUT_DTYPE))
                    del out, u_g, g
                    _log_iter(i, r_out, t0)
            return G

        raise ValueError(f"unknown mode {mode!r}")

    # ------------------------------------------------------------------
    # n_active capture: pre-hook on text_embedding's first Linear sees the
    # un-padded T5 output. WanModel.forward then pads to text_len before
    # calling text_embedding (which is wan_t2v.model.text_embedding); but
    # the *pre-hook on text_embedding itself* sees the padded input. So we
    # hook the underlying T5 encoder's output instead -- easier: monkey-patch
    # the text_encoder to record the un-padded length.
    #
    # Simplest reliable route: pre-hook on text_embedding catches the input
    # right before padding-zero rows are appended. But WanModel.forward pads
    # *before* calling text_embedding. So instead, we infer n_active by
    # inspecting which trailing rows of the padded T5 input are exactly zero.
    # ------------------------------------------------------------------

    def _capture_n_active_pre(_module, h_args):
        """Pre-hook on text_embedding: input is the padded T5 output of shape
        (B, text_len, 4096). Active rows are those that are not the all-zero
        pad rows."""
        if state['n_active'] is not None:
            return None
        x = h_args[0] if h_args else None
        if not isinstance(x, torch.Tensor) or x.dim() != 3:
            return None
        # Find first pad row by scanning from the end. A pad row is exactly all-zero
        # since WanModel.forward pads with `u.new_zeros(...)`.
        with torch.no_grad():
            row_norms = x[0].abs().amax(dim=-1)              # (text_len,)
            nz_mask = row_norms > 0
            if nz_mask.all():
                n_active = int(x.shape[1])
            else:
                # Last True index + 1 = active length.
                last_nz = int(torch.nonzero(nz_mask, as_tuple=False).max().item())
                n_active = last_nz + 1
        state['n_active'] = n_active
        log(f'  [t=+{time.time() - _RUN_T0[0]:.1f}s] captured n_active={n_active} '
            f'(text_len={x.shape[1]})')
        return None

    def _pass_tick(_block, _args):
        if not in_ad['flag']:
            state['pass_idx'] += 1
            if state['pass_idx'] == 0:
                print(f'  [t=+{time.time() - _RUN_T0[0]:.1f}s] pass 0 (t=0) '
                      f'started — block 0 about to run', flush=True)
        return None

    by_l: dict[int, set[int]] = {}
    for (t, l) in target_tl:
        by_l.setdefault(l, set()).add(t)

    def make_pre_hook(l: int, target_steps: set[int]):

        def hook(block, h_args, kwargs):
            if in_ad['flag']:
                return None
            # _lightx2v patched WanT2V.generate to skip the uncond pass at
            # guide_scale==1.0; pass_idx == step directly (no parity gate).
            step = state['pass_idx']
            if step not in target_steps:
                return None
            if (step, l) in jac_store:    # resume: already recorded earlier
                return None

            (x,) = h_args
            e            = kwargs['e']
            seq_lens     = kwargs['seq_lens']
            grid_sizes   = kwargs['grid_sizes']
            freqs        = kwargs['freqs']
            context      = kwargs['context']
            context_lens = kwargs['context_lens']

            # Sanity: n_active should have been captured by now (text_embedding
            # runs once per pass, before any block).
            if state['n_active'] is None:
                print(f'  [warn] n_active not yet captured at hook fire (step={step}, '
                      f'l={l}); falling back to context.shape[1]', flush=True)
                n_active_local = int(context.shape[1])
            else:
                n_active_local = state['n_active']

            x_template       = x.detach().clone()
            context_baseline = context.detach().clone()
            ctx_dtype = context_baseline.dtype

            def block_fn_u(u_flat):
                # u_flat: (Q_dim,) on U_DEVICE with U_DTYPE.
                # delta_c: broadcast u across [0, n_active_local), 0 elsewhere.
                per_token = u_flat.to(ctx_dtype)                      # (Q_dim,)
                delta = torch.zeros_like(context_baseline)
                delta[0, :n_active_local, :] = per_token
                c_perturbed = context_baseline + delta
                out = block(x_template, e=e, seq_lens=seq_lens,
                            grid_sizes=grid_sizes, freqs=freqs,
                            context=c_perturbed, context_lens=context_lens)
                return out[0, :P_tok].reshape(-1)

            print(f'  [t=+{time.time() - _RUN_T0[0]:.1f}s] hook t={step}, l={l} '
                  f'(n_active={n_active_local}) -> loading V_{l} (lazy) and '
                  f'starting projected_jacobian_text', flush=True)
            t_v = time.time()
            V_out_ = V_for(l, step)
            print(f'  [t=+{time.time() - _RUN_T0[0]:.1f}s] V ready '
                  f'({time.time()-t_v:.1f}s); entering projected_jacobian_text',
                  flush=True)

            in_ad['flag'] = True
            try:
                t_pj = time.time()
                J_text = projected_jacobian_text(
                    block_fn_u, V_out_, mode=args_mode,
                )
                print(f'  [t=+{time.time() - _RUN_T0[0]:.1f}s] '
                      f'projected_jacobian_text done in {time.time()-t_pj:.1f}s',
                      flush=True)
            finally:
                in_ad['flag'] = False

            jac_store[(step, l)] = J_text.detach().to(torch.float32).cpu()
            done, want = len(jac_store), n_target_total
            print(f'  recorded J_text[t={step}, l={l}]  '
                  f'shape={tuple(J_text.shape)}  ({done}/{want})', flush=True)

            if done % checkpoint_every == 0:
                _save_shard(out_path, jac_store, args, partitions, layer_to_part,
                            cfg, T, L, target_tl_full, state['n_active'], r_text)
                print(f'  checkpoint -> {out_path.name}', flush=True)

            if done >= want:
                raise _AllTargetsRecorded
            return None

        return hook

    args_mode = args.mode
    checkpoint_every = 25
    target_tl_full = sorted(target_tl | set(existing.keys()))

    # Register hooks.
    handles = []
    handles.append(
        wan_t2v.model.text_embedding.register_forward_pre_hook(_capture_n_active_pre)
    )
    handles.append(
        wan_t2v.model.blocks[0].register_forward_pre_hook(_pass_tick)
    )
    for l, steps in by_l.items():
        handles.append(
            wan_t2v.model.blocks[l].register_forward_pre_hook(
                make_pre_hook(l, steps), with_kwargs=True,
            )
        )

    log(f'registered 1 n_active capture + 1 pass-tick + {len(by_l)} Jacobian hook(s); '
        f'{len(target_tl)} pending pairs to record')

    _RUN_T0[0] = time.time()
    log('entering wan_t2v.generate(...)')
    try:
        with torch.no_grad():
            _ = wan_t2v.generate(
                input_prompt=args.prompt,
                size=SIZE_CONFIGS[SIZE],
                frame_num=cfg['frame_num'],
                sampling_steps=cfg['sampling_steps'],
                guide_scale=cfg['guide_scale'], shift=5.0,
                sample_solver='unipc', seed=cfg['seed'],
                offload_model=False,
            )
    except _AllTargetsRecorded:
        log(f'early-stop: all targets recorded after {time.time() - _RUN_T0[0]:.1f}s')
    finally:
        for h in handles:
            h.remove()
    elapsed = time.time() - _RUN_T0[0]
    log(f'inference elapsed {elapsed:.1f}s; recorded {len(jac_store)}/{n_target_total}')

    _save_shard(out_path, jac_store, args, partitions, layer_to_part,
                cfg, T, L, target_tl_full, state['n_active'], r_text)
    log(f'saved -> {out_path}  ({out_path.stat().st_size/1e6:.2f} MB)')
    return 0 if (len(jac_store) == n_target_total) else 3


def _save_shard(out_path, jac_store, args, partitions, layer_to_part,
                cfg, T, L, target_tl_full, n_active, r_text):
    import torch
    torch.save({
        'B_text':        dict(jac_store),
        'rank':          args.rank,
        'num_shards':    args.num_shards,
        'prompt':        args.prompt,
        'mode':          args.mode,
        'V_dtype':       args.v_dtype,
        'V_device':      args.v_device,
        'partitions':    partitions,
        'layer_to_part': layer_to_part,
        'k':             cfg['k_target'],
        'r_text':        r_text,
        'n_active':      n_active,
        'T':             T,
        'L':             L,
        'targets':       target_tl_full,
    }, out_path)


# ---------------------------------------------------------------------------
# Entrypoint
# ---------------------------------------------------------------------------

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
