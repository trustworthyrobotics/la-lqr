"""Full-sweep projected Jacobian collection on Wan2.1-T2V-14B (lightx2v 4-step
distill), per-timestep V edition.

Mirror of `models/Wan2.1/compute_jacobians_full.py`, but:
  * Targets T2V-14B with the lightx2v rank-64 4-step distillation LoRA merged
    in (via `_lightx2v.load_distilled_wan_t2v`).
  * 4 sampling steps, guide_scale=1.0. _lightx2v patches WanT2V.generate
    to skip the uncond pass at guide_scale==1.0; pass_idx == step directly,
    no parity gate needed. step_block0_fn drops the CFG combine.
  * Reads V per-(t, l) from `V_part{p}_t{t}_layers...`. A_tilde[(t, l_in)]
    uses V_{l_in+1, t} on output and V_{l_in, t} on input. B_tilde[t] uses
    V_{0, t+1} on output and V_{L-1, t} on input.

Computes two complementary Jacobian families along a single Wan2.1 trajectory:

  Within-step (A_tilde):
    A_tilde[(t, l_in)] = V_{l_in+1}^T J_{block_{l_in+1}}(z_{t, l_in}) V_{l_in}
    for every (t in [0, T-1], l_in in [0, L-2]).

  Across-step (B_tilde):
    B_tilde[(t,)]      = V_0^T J_{step+block_0}(z_{t, L-1}) V_{L-1}
    for every t in [0, T-2], where J_{step+block_0} bridges the cond
    output of block L-1 at step t to the cond output of block 0 at step
    t+1, going through head -> unpatchify -> CFG combine -> scheduler.step
    -> patch_embedding -> block_0. Both ends sit in V-bases (V_{L-1} on
    input, V_0 on output) so B_tilde composes naturally with A_tilde for
    a full LQR-style linearisation along the trajectory.

The two families are computed in one generate() call, parallelised across
multiple GPUs.

Two roles in one file:

  * Orchestrator (`--gpus 0,1,2,3`): shards the (t, l_in) sweep by contiguous
    `l_in` ranges (one shard per GPU, so each shard touches as few V partitions
    as possible), spawns one worker subprocess per GPU with the corresponding
    GPU pinned via CUDA_VISIBLE_DEVICES, waits for them all, then merges the
    per-shard `.pt` files into a single full-sweep file. The B_tilde produced
    by rank 0 is merged in alongside the A_tilde dict.

  * Worker (`--worker --rank R --target-tl <json> ...`): loads Wan2.1 on its
    pinned GPU, registers a single `_pass_tick` pre-hook on block 0 plus one
    Jacobian pre-hook per `l_in` in its shard, runs `wan_t2v.generate(...)`
    once, and saves its `jac_store` (and on rank 0, B_tilde) to
    `<out_dir>/shard_rank<R>.pt`. Resume is supported (`--resume`): (t, l_in)
    pairs already saved are skipped.

  * On rank 0 only (and unless `--skip-step-jacobian`), the worker also:
      - hooks block[L-1] (post), wan_t2v.model (post), and time_embedding
        (post) to capture per-pass state needed to reconstruct the
        head/unpatchify/CFG/sched/patch_embed/block_0 chain;
      - monkey-patches `FlowUniPCMultistepScheduler.step` at the class level
        to snapshot scheduler `__dict__` immediately before each step;
      - after generate() returns, walks t in [0, T-2] and computes B_tilde
        by replaying the chain under autograd, restoring scheduler state from
        the pre-step snapshot before each probe call.
    Early-stop on completed A_tilde is disabled in this mode so the full
    trajectory state is captured.

The Jacobian routine itself (`projected_jacobian`) is the optimised version
documented in `notebooks/compute_lfs.md` (V on CPU, lazy partition load,
re-entrancy guard, batched final projection, row-major scratch, VJP with
retain_graph). All optimisations from the notebook are applied here.

Differences from the Wan2.2 5B version:
  * Uses `wan.WanT2V` + `WAN_CONFIGS["t2v-1.3B"]` (text-only generation).
  * `generate()` takes no `img`/`max_area` and the constructor uses `use_usp`
    (not `use_sp`); `init_on_cpu`/`convert_model_dtype` are not Wan2.1 args.
  * Default size `832*480` (the only sizes Wan2.1 1.3B supports are
    `480*832` and `832*480`).
  * The 1.3B DiT also has 30 blocks (so num_l_in = 29), so the shell
    sharding is identical — each of 4 GPUs handles ~7 layers.

Typical use (full 4-GPU sweep):
    python compute_jacobians_full.py --gpus 0,1,2,3 --prompt guitar --mode vjp

or via the shell driver:
    bash run_jacobians_full.sh
"""

from __future__ import annotations

import argparse
import copy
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
    p.add_argument('--gpus', type=str, default=None,
                   help='Comma-separated physical GPU indices (orchestrator mode). '
                        'E.g. "0,1,2,3". If omitted, --worker must be set.')
    p.add_argument('--svd-dir', type=Path, required=True,
                   help='Directory containing config.json, svd_summary.pt, V_part*.pt')
    p.add_argument('--prompt', type=str, default='guitar',
                   help='Prompt to drive the trajectory. Must be out-of-distribution '
                        'wrt the V-fitting negatives (objects.json).')
    p.add_argument('--mode', type=str, default='vjp',
                   choices=['jvp', 'vjp', 'vjp_no_retain'])
    p.add_argument('--v-device', type=str, default='cpu', choices=['cpu', 'cuda'],
                   help='Where V partitions live. cpu (default) keeps GPU peak low.')
    p.add_argument('--v-dtype', type=str, default='fp32',
                   choices=['fp32', 'bf16', 'fp16'],
                   help='Storage dtype of the V projection matrices. '
                        'The Jacobian accumulator and the final V projection '
                        'are always done in fp32 regardless of this setting -- '
                        'this knob only controls how V itself is stored / '
                        'projected against.')
    p.add_argument('--verify', action='store_true',
                   help='Run FD verification per (t, l_in). Adds ~10s per Jacobian.')
    p.add_argument('--out-name', type=str, default=None,
                   help='Override output directory name under svd-dir. '
                        "Default: 'A_tilde_full__<prompt>__<mode>__v<v_dtype>'.")
    p.add_argument('--resume', action='store_true',
                   help='Skip (t, l_in) already present in the per-rank shard file.')
    p.add_argument('--num-cpu-threads', type=int, default=None,
                   help='Override torch.set_num_threads in each worker. '
                        'Default: cpu_count // num_shards.')
    p.add_argument('--skip-step-jacobian', action='store_true',
                   help='Skip the inter-step (B_tilde) Jacobian computation on rank 0. '
                        'Default: compute B_tilde[(t,)] for t in [0, T-2] alongside A_tilde.')

    # Worker-only:
    p.add_argument('--worker', action='store_true',
                   help='Run as one shard worker (set by orchestrator).')
    p.add_argument('--rank', type=int, default=0)
    p.add_argument('--num-shards', type=int, default=1)
    p.add_argument('--target-tl', type=str, default=None,
                   help='JSON list of [t, l_in] pairs for this worker.')
    p.add_argument('--out-dir', type=Path, default=None)

    return p.parse_args()


# ---------------------------------------------------------------------------
# Sharding
# ---------------------------------------------------------------------------

def make_layer_shards(num_l_in: int, num_shards: int) -> list[list[int]]:
    """Split range(num_l_in) into `num_shards` contiguous chunks (sizes differ by ≤1).

    Contiguous-by-l_in keeps each shard within at most two V partitions.
    """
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
    num_l_in = L - 1   # block_{l_in+1} hooked, l_in in [0, L-2]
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

    # Pre-print the shard layout so the user can see what each rank will do.
    for rank, (gpu, layers) in enumerate(zip(gpus, layer_shards)):
        parts_touched = sorted({summary['layer_to_part'][l] for l in layers}
                                | {summary['layer_to_part'][l + 1] for l in layers})
        n_pairs = T * len(layers)
        l_lo, l_hi = (layers[0], layers[-1]) if layers else (None, None)
        extra = ''
        if rank == 0 and not args.skip_step_jacobian:
            # rank 0 also needs V_0 and V_{L-1} for the inter-step Jacobian.
            b_parts = sorted({summary['layer_to_part'][0], summary['layer_to_part'][L - 1]})
            extra = f"  (+ V partitions {b_parts} for B_tilde)"
        print(f'  rank {rank}  gpu {gpu}  l_in [{l_lo}..{l_hi}]  '
              f'({len(layers)} layers × {T} steps = {n_pairs} pairs)  '
              f'V partitions touched: {parts_touched}{extra}')

    # Spawn workers.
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
        if args.verify:
            cmd.append('--verify')
        if args.resume:
            cmd.append('--resume')
        if args.skip_step_jacobian or rank != 0:
            # Only rank 0 ever computes B_tilde; tell other ranks to skip explicitly.
            cmd.append('--skip-step-jacobian')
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
        'num_shards':    num_shards,
        'gpus':          gpus,
        'verify':        bool(args.verify),
        'note': ('A_tilde[(t, l_in)] = V_{l_in+1}^T J_{block_{l_in+1}}(z_{t,l_in}) V_{l_in};'
                 ' B_tilde[(t,)] = V_0^T J_{step+block_0}(z_{t,L-1}) V_{L-1};'
                 ' full sweep on cond CFG passes; multi-GPU shards merged.'),
    }, final_path)
    have_a, want_a = len(merged_a), T * num_l_in
    want_b = (T - 1) if not args.skip_step_jacobian else 0
    have_b = len(merged_b)
    print(f'[orchestrator] merged {have_a}/{want_a} A_tilde, {have_b}/{want_b} B_tilde '
          f'-> {final_path}  ({final_path.stat().st_size / 1e6:.1f} MB)')
    if have_a < want_a:
        missing = [(t, l) for t in range(T) for l in range(num_l_in)
                   if (t, l) not in merged_a]
        print(f'  [warn] {len(missing)} A_tilde pairs missing, e.g. {missing[:5]}')
    if have_b < want_b:
        missing_b = [(t,) for t in range(T - 1) if (t,) not in merged_b]
        print(f'  [warn] {len(missing_b)} B_tilde entries missing, e.g. {missing_b[:5]}')
    return 0 if (have_a == want_a and have_b == want_b) else 2


# ---------------------------------------------------------------------------
# Worker
# ---------------------------------------------------------------------------

def _snapshot_scheduler_dict(scheduler) -> dict:
    """Capture mutable instance attributes (deep-clone tensors and lists)."""
    import torch
    snap = {}
    for k, v in scheduler.__dict__.items():
        if isinstance(v, torch.Tensor):
            snap[k] = v.detach().clone()
        elif isinstance(v, list):
            snap[k] = [
                x.detach().clone() if isinstance(x, torch.Tensor) else x
                for x in v
            ]
        else:
            snap[k] = v
    return snap


def _restore_scheduler_dict(scheduler, snap: dict) -> None:
    """Overwrite `scheduler.__dict__` from a snapshot, deep-cloning mutables."""
    import torch
    for k, v in snap.items():
        if isinstance(v, torch.Tensor):
            scheduler.__dict__[k] = v.detach().clone()
        elif isinstance(v, list):
            scheduler.__dict__[k] = [
                x.detach().clone() if isinstance(x, torch.Tensor) else x
                for x in v
            ]
        else:
            scheduler.__dict__[k] = v


def run_worker(args: argparse.Namespace) -> int:
    import torch

    rank = args.rank
    log = lambda msg: print(f'[rank {rank}] {msg}', flush=True)
    compute_step_jac = (rank == 0) and (not args.skip_step_jacobian)

    log(f'CUDA_VISIBLE_DEVICES={os.environ.get("CUDA_VISIBLE_DEVICES")!r}  '
        f'num_shards={args.num_shards}  mode={args.mode}  '
        f'v_device={args.v_device} v_dtype={args.v_dtype}  verify={args.verify}  '
        f'compute_step_jac={compute_step_jac}')

    n_threads = args.num_cpu_threads
    if n_threads is None:
        n_threads = max(1, (os.cpu_count() or 1) // max(1, args.num_shards))
    torch.set_num_threads(n_threads)
    log(f'torch.set_num_threads({n_threads})')

    target_tl: set[tuple[int, int]] = {
        (int(t), int(l)) for t, l in json.loads(args.target_tl)
    }
    if not target_tl and not compute_step_jac:
        log('TARGET_TL is empty and no step Jacobians to compute; nothing to do.')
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

    if target_tl:
        layer_set = sorted({l for _, l in target_tl})
        log(f'A targets: {len(target_tl)} pairs over l_in [{layer_set[0]}..{layer_set[-1]}]  '
            f'({len(layer_set)} layers × steps)')
    else:
        log('no A targets remaining (resume found all)')

    # ------------------------------------------------------------------
    # Wan2.1 model load (after CUDA_VISIBLE_DEVICES is in effect, so
    # device 0 == the assigned physical GPU).
    # ------------------------------------------------------------------
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from _lightx2v import load_distilled_wan_t2v

    ensure_upstream("wan")
    from wan.configs import WAN_CONFIGS, SIZE_CONFIGS
    from wan.utils.fm_solvers_unipc import FlowUniPCMultistepScheduler

    SIZE = cfg.get('size', "832*480")

    log('loading distilled WanT2V (T2V-14B + lightx2v 4-step LoRA) ...')
    wan_t2v = load_distilled_wan_t2v(device_id=0, t5_cpu=True, use_usp=False)
    wan_cfg = WAN_CONFIGS["t2v-14B"]
    n_blocks = len(wan_t2v.model.blocks)
    log(f'loaded; {n_blocks} DiT blocks')

    # Token-space dims (must match the SVD config).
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
    # V loader (lazy, CPU-resident by default). Per-(t, l) — caches by
    # (p_idx, t) to avoid re-loading within a single trajectory.
    # ------------------------------------------------------------------
    _DTYPE_MAP = {
        'fp32': torch.float32,
        'bf16': torch.bfloat16,
        'fp16': torch.float16,
    }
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

    needed_parts = sorted({layer_to_part[l_in] for (_, l_in) in target_tl}
                           | {layer_to_part[l_in + 1] for (_, l_in) in target_tl})
    if compute_step_jac:
        needed_parts = sorted(set(needed_parts)
                              | {layer_to_part[0], layer_to_part[L - 1]})
    log(f'V partitions this rank will touch: {needed_parts}')

    # ------------------------------------------------------------------
    # Hook plumbing — same shape as notebook cell §7. The Jacobian routine
    # is inlined below so this script is self-contained.
    # ------------------------------------------------------------------
    state   = {'pass_idx': -1}
    in_ad   = {'flag': False}
    jac_store: dict[tuple[int, int], "torch.Tensor"] = dict(existing)
    n_target_total = len(target_tl) + len(existing)
    _RUN_T0 = [0.0]   # mutable ref so closures see the update

    # Inter-step state captured during generate(), populated only when
    # compute_step_jac. Indexed by pass_idx (== step under CFG-free 4-step
    # distillation) or by step index t.
    capture: dict[str, dict] = {
        'pass_e0':           {},   # block kwargs e (B, 6, dim)
        'pass_seq_lens':     {},
        'pass_grid_sizes':   {},
        'pass_context':      {},
        'pass_context_lens': {},
        'pass_x_post':       {},   # output of block L-1 (B, seq_len_pad, dim)
        'pass_noise_pred':   {},   # WanModel.forward output (C_out, F, H, W)
        'pass_e_head':       {},   # pre-projection time embedding (B, dim) used by head
        'step_timestep':     {},
        'step_sample_in':    {},
        'step_snap_before':  {},
    }
    transient = {'e_for_head_next': None}

    # Mutable holders for the class-level scheduler patch. Populated only
    # when compute_step_jac.
    sched_state = {'ref': None, 'real_step': None, 'patched': False}

    class _AllTargetsRecorded(Exception):
        pass

    def projected_jacobian(block_fn, z, V_in, V_out, mode='vjp',
                           verbose=True, log_every=25):
        """V_out^T J(block_fn)(z) V_in — see notebooks/compute_lfs.md §6.4–§6.6.

        The accumulator (G or M) and the final V projection are kept in fp32
        regardless of V's storage dtype. V_in/V_out can be bf16/fp16 to save
        memory; the only precision loss is the bf16/fp16 quantization of V's
        own values.
        """
        import torch.func  # noqa: F401
        z = z.detach()
        z_dev, z_dt = z.device, z.dtype
        r_in, r_out = V_in.shape[1], V_out.shape[1]
        d_in, d_out = V_in.shape[0], V_out.shape[0]
        OUT_DTYPE = torch.float32

        def col(V, j):
            return V[:, j].contiguous().to(device=z_dev, dtype=z_dt)

        def to_out(t, device):
            return t.to(device=device, dtype=OUT_DTYPE)

        def _sync():
            if z_dev.type == 'cuda':
                torch.cuda.synchronize(z_dev)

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
            scratch_elems = (r_in * d_out) if mode == 'jvp' else (r_out * d_in)
            scratch_gb = scratch_elems * torch.tensor([], dtype=OUT_DTYPE).element_size() / 1e9
            print(f"    projected_jacobian(mode={mode!r}): r_in={r_in}, r_out={r_out},"
                  f" d_in={d_in}, d_out={d_out};"
                  f" z on {z_dev} {z_dt}; V on {V_in.device} {V_in.dtype};"
                  f" accumulator dtype = {OUT_DTYPE};"
                  f" torch.get_num_threads()={torch.get_num_threads()};"
                  f" batched-projection scratch ~{scratch_gb:.2f} GB on {V_in.device}",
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

    def verify_projected_jacobian(block_fn, z, V_in, V_out, J_tilde,
                                  eps_list=(1.0, 1e-1, 1e-2, 1e-3),
                                  seed=0):
        """Finite-difference check of J̃ = V_out^T J_block V_in (notebook §6.5)."""
        z_dev, z_dt = z.device, z.dtype
        r_in = V_in.shape[1]
        with torch.no_grad():
            out0   = block_fn(z).detach()
            out0_b = block_fn(z).detach()
        floor = ((out0_b - out0).to(device=V_out.device, dtype=V_out.dtype) @ V_out).norm().item()
        gen = torch.Generator(device='cpu').manual_seed(seed)
        dx = torch.randn(r_in, generator=gen)
        dx = dx / dx.norm()
        dx_v = dx.to(device=V_in.device, dtype=V_in.dtype)
        dz = (V_in @ dx_v).to(device=z_dev, dtype=z_dt)
        with torch.no_grad():
            deltas = [(block_fn(z + eps * dz).detach() - out0).to(
                          device=V_out.device, dtype=V_out.dtype)
                      for eps in eps_list]
        deltas = torch.stack(deltas, dim=0)
        dx_meas_all = deltas @ V_out
        J_dx = J_tilde @ dx.to(device=J_tilde.device, dtype=J_tilde.dtype)
        for k, eps in enumerate(eps_list):
            dx_meas = dx_meas_all[k].to(device=J_dx.device, dtype=J_dx.dtype)
            dx_pred = eps * J_dx
            m, p = dx_meas.norm().item(), dx_pred.norm().item()
            cos = ((dx_meas @ dx_pred).item() / (m * p)) if (m * p) > 0 else float('nan')
            ratio = m / p if p > 0 else float('nan')
            snr = m / floor if floor > 0 else float('inf')
            print(f'      verify  eps={eps:.1e}  cos={cos:.5f}  ratio={ratio:.4f}  '
                  f'snr={snr:.2f}', flush=True)

    def _pass_tick(_block, _args, _kwargs):
        if not in_ad['flag']:
            state['pass_idx'] += 1
            # _lightx2v patched WanT2V.generate to skip the uncond pass at
            # guide_scale==1.0, so pass_idx == step directly.
            if compute_step_jac:
                step = state['pass_idx']
                # e0 here is the block-modulation tensor (B, 6, dim), distinct
                # from `e_for_head` (B, dim) which lives on `transient`.
                e0 = _kwargs.get('e')
                capture['pass_e0'][step] = e0.detach().clone() if e0 is not None else None
                capture['pass_seq_lens'][step]   = _kwargs.get('seq_lens')
                capture['pass_grid_sizes'][step] = _kwargs.get('grid_sizes')
                ctx = _kwargs.get('context')
                capture['pass_context'][step]    = ctx.detach().clone() if isinstance(ctx, torch.Tensor) else ctx
                capture['pass_context_lens'][step] = _kwargs.get('context_lens')
                # transient['e_for_head_next'] was populated by the
                # time_embedding post-hook earlier in this WanModel.forward call.
                capture['pass_e_head'][step] = transient['e_for_head_next']
                transient['e_for_head_next'] = None  # consume
            if state['pass_idx'] == 0:
                print(f'  [t=+{time.time() - _RUN_T0[0]:.1f}s] pass 0 (t=0) '
                      f'started — block 0 about to run', flush=True)
        return None

    def _capture_block_L1_out(_block, _args, _output):
        """Forward post-hook on block[L-1]: capture its output for the current step."""
        if (not in_ad['flag']) and compute_step_jac:
            step = state['pass_idx']
            capture['pass_x_post'][step] = _output.detach().clone()

    def _capture_model_out(_module, _args, _output):
        """Forward post-hook on wan_t2v.model: capture noise_pred for the current step."""
        if (not in_ad['flag']) and compute_step_jac:
            step = state['pass_idx']
            if isinstance(_output, list) and _output:
                capture['pass_noise_pred'][step] = _output[0].detach().clone()

    def _capture_e_head(_module, _args, _output):
        """Forward post-hook on wan_t2v.model.time_embedding.

        Fires just before block 0's pre-hook in each WanModel.forward call,
        so we stash the value on `transient` and `_pass_tick` consumes it.
        """
        if (not in_ad['flag']) and compute_step_jac:
            transient['e_for_head_next'] = _output.detach().clone()

    def _patch_scheduler_class():
        """Class-level monkey-patch on FlowUniPCMultistepScheduler.step.

        Captures `(timestep, sample_in, snapshot)` immediately before each call
        so we can replay the step under autograd later. The first call also
        latches `sched_state['ref']` to the active scheduler instance, which we
        keep alive (via this reference) past generate() so the B_tilde phase
        can call its `.step` directly.
        """
        sched_state['real_step'] = FlowUniPCMultistepScheduler.step

        def patched_step(self_sched, model_output, timestep, sample, *xargs, **xkwargs):
            if sched_state['ref'] is None:
                sched_state['ref'] = self_sched
            if (not in_ad['flag']) and compute_step_jac:
                t_idx = len(capture['step_timestep'])
                ts = timestep.detach().clone() if isinstance(timestep, torch.Tensor) else timestep
                capture['step_timestep'][t_idx] = ts
                capture['step_sample_in'][t_idx] = sample.detach().clone()
                capture['step_snap_before'][t_idx] = _snapshot_scheduler_dict(self_sched)
            return sched_state['real_step'](self_sched, model_output, timestep, sample,
                                             *xargs, **xkwargs)

        FlowUniPCMultistepScheduler.step = patched_step
        sched_state['patched'] = True

    def _unpatch_scheduler_class():
        if sched_state.get('patched'):
            FlowUniPCMultistepScheduler.step = sched_state['real_step']
            sched_state['patched'] = False

    by_lin: dict[int, set[int]] = {}
    for (t, l_in) in target_tl:
        by_lin.setdefault(l_in, set()).add(t)

    def make_pre_hook(l_in: int, target_steps: set[int]):
        l_out = l_in + 1

        def hook(block_next, h_args, kwargs):
            if in_ad['flag']:
                return None
            # _lightx2v.generate is CFG-free (skips uncond at scale=1.0).
            step = state['pass_idx']
            if step not in target_steps:
                return None
            if (step, l_in) in jac_store:   # resume: already recorded earlier
                return None

            (x,) = h_args
            e            = kwargs['e']
            seq_lens     = kwargs['seq_lens']
            grid_sizes   = kwargs['grid_sizes']
            freqs        = kwargs['freqs']
            context      = kwargs['context']
            context_lens = kwargs['context_lens']

            x_template = x.detach().clone()
            z_full = x_template[0, :P_tok].reshape(-1)

            def block_fn(z_flat):
                x_in = x_template.clone()
                x_in[0, :P_tok] = z_flat.reshape(P_tok, Q_dim)
                out = block_next(x_in, e=e, seq_lens=seq_lens,
                                 grid_sizes=grid_sizes, freqs=freqs,
                                 context=context, context_lens=context_lens)
                return out[0, :P_tok].reshape(-1)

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
                if do_verify:
                    verify_projected_jacobian(block_fn, z_full, V_in_, V_out_, J_tilde)
            finally:
                in_ad['flag'] = False

            jac_store[(step, l_in)] = J_tilde.detach().to(torch.float32).cpu()
            done, want = len(jac_store), n_target_total
            print(f'  recorded Ã[t={step}, l_in={l_in}]  '
                  f'shape={tuple(J_tilde.shape)}  ({done}/{want})', flush=True)

            # Periodic checkpoint of jac_store, in case of crash/preemption.
            if done % checkpoint_every == 0:
                _save_shard(out_path, jac_store, dict(existing_b), args, partitions,
                            layer_to_part, cfg, T, L, target_tl_full)
                print(f'  checkpoint -> {out_path.name}', flush=True)

            # Early-stop only when we are NOT collecting B_tilde — otherwise
            # we need every subsequent step's state too.
            if done >= want and not compute_step_jac:
                raise _AllTargetsRecorded
            return None

        return hook

    args_mode = args.mode
    do_verify = bool(args.verify)
    checkpoint_every = 25
    target_tl_full = sorted(target_tl | set(existing.keys()))

    # Register hooks.
    handles = [wan_t2v.model.blocks[0].register_forward_pre_hook(
        _pass_tick, with_kwargs=True)]
    for l_in, steps in by_lin.items():
        handles.append(
            wan_t2v.model.blocks[l_in + 1].register_forward_pre_hook(
                make_pre_hook(l_in, steps), with_kwargs=True,
            )
        )

    if compute_step_jac:
        # Block[L-1] forward post-hook to capture x_post.
        handles.append(
            wan_t2v.model.blocks[L - 1].register_forward_hook(_capture_block_L1_out)
        )
        # WanModel forward post-hook to capture noise_pred.
        handles.append(
            wan_t2v.model.register_forward_hook(_capture_model_out)
        )
        # time_embedding post-hook to capture e (pre-projection) for head().
        handles.append(
            wan_t2v.model.time_embedding.register_forward_hook(_capture_e_head)
        )
        # Class-level monkey-patch of scheduler.step.
        _patch_scheduler_class()

    log(f'registered 1 pass-tick + {len(by_lin)} Jacobian hook(s); '
        f'{len(target_tl)} pending pairs to record  '
        f'(+{3 if compute_step_jac else 0} step-Jacobian capture hook(s))')

    _RUN_T0[0] = time.time()
    log('entering wan_t2v.generate(...) (T5 encode + DiT init before block 0 fires)')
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
        _unpatch_scheduler_class()
    elapsed = time.time() - _RUN_T0[0]
    log(f'inference elapsed {elapsed:.1f}s; recorded {len(jac_store)}/{n_target_total} A_tilde')

    # ------------------------------------------------------------------
    # B_tilde (inter-step Jacobian) — rank 0 only, after generate().
    # ------------------------------------------------------------------
    b_tilde: dict[tuple[int], "torch.Tensor"] = dict(existing_b)
    if compute_step_jac:
        scheduler_inst = sched_state['ref']
        if scheduler_inst is None:
            log('[warn] no scheduler instance was captured; skipping B_tilde')
        else:
            num_steps_seen = len(capture['step_timestep'])
            log(f'starting B_tilde phase: scheduler.step calls captured = {num_steps_seen}')
            assert num_steps_seen == T, (
                f'expected {T} scheduler.step calls, captured {num_steps_seen}'
            )

            # Embed-weight dtype controls the dtype patch_embedding wants.
            emb_w_dtype = next(wan_t2v.model.patch_embedding.parameters()).dtype

            t_b0 = time.time()
            for t_idx in range(T - 1):
                if (t_idx,) in b_tilde:
                    continue   # resumed entry

                # CFG-free: pass index equals step, no uncond slot.
                step_t   = t_idx
                step_tp1 = t_idx + 1

                # Step t state.
                x_post_t       = capture['pass_x_post'][step_t]
                e_head_t       = capture['pass_e_head'][step_t]
                grid_sizes_t   = capture['pass_grid_sizes'][step_t]

                # Step t scheduler state.
                timestep_t     = capture['step_timestep'][t_idx]
                sample_in_t    = capture['step_sample_in'][t_idx]
                snap_before_t  = capture['step_snap_before'][t_idx]

                # Step t+1 kwargs for block 0.
                e0_tp1            = capture['pass_e0'][step_tp1]
                seq_lens_tp1      = capture['pass_seq_lens'][step_tp1]
                grid_sizes_tp1    = capture['pass_grid_sizes'][step_tp1]
                context_tp1       = capture['pass_context'][step_tp1]
                context_lens_tp1  = capture['pass_context_lens'][step_tp1]

                # Per-(t) V loading: input side at step t, output side at step t+1.
                V_in_step  = V_for(L - 1, t_idx)
                V_out_step = V_for(0,     t_idx + 1)

                z_post_flat = x_post_t[0, :P_tok].reshape(-1).detach()

                def step_block0_fn(z_post_perturbed_flat,
                                   _x_post=x_post_t,
                                   _e_head=e_head_t,
                                   _grid_sizes_t=grid_sizes_t,
                                   _timestep=timestep_t,
                                   _sample_in=sample_in_t,
                                   _snap=snap_before_t,
                                   _e0_tp1=e0_tp1,
                                   _seq_lens_tp1=seq_lens_tp1,
                                   _grid_sizes_tp1=grid_sizes_tp1,
                                   _context_tp1=context_tp1,
                                   _context_lens_tp1=context_lens_tp1):
                    z_dt = z_post_perturbed_flat.dtype
                    x_full = _x_post.clone().to(dtype=z_dt)
                    x_full[0, :P_tok] = z_post_perturbed_flat.reshape(P_tok, Q_dim)

                    # head + unpatchify -> noise_pred (CFG-free: this IS the noise_pred).
                    head_out = wan_t2v.model.head(x_full, _e_head)
                    noise_pred = wan_t2v.model.unpatchify(head_out, _grid_sizes_t)[0].float()

                    # Restore scheduler state and call .step (probe-resets).
                    _restore_scheduler_dict(scheduler_inst, _snap)
                    step_out = scheduler_inst.step(
                        noise_pred.unsqueeze(0), _timestep, _sample_in,
                        return_dict=True,
                    )
                    next_latent = (step_out.prev_sample if hasattr(step_out, 'prev_sample')
                                    else step_out[0])[0]

                    # patch_embed -> token grid (B=1, dim, F_tok, H_tok, W_tok)
                    embedded = wan_t2v.model.patch_embedding(
                        next_latent.unsqueeze(0).to(dtype=emb_w_dtype)
                    )
                    embedded_flat = embedded.flatten(2).transpose(1, 2)  # (1, P_tok, dim)

                    # Pad to seq_len if WanModel.forward would have padded.
                    seq_len = (_seq_lens_tp1.max().item() if isinstance(_seq_lens_tp1, torch.Tensor)
                               else int(_seq_lens_tp1))
                    if embedded_flat.shape[1] < seq_len:
                        pad = embedded_flat.new_zeros(
                            1, seq_len - embedded_flat.shape[1], embedded_flat.shape[2]
                        )
                        embedded_flat = torch.cat([embedded_flat, pad], dim=1)

                    embedded_flat = embedded_flat.to(dtype=z_dt)

                    # Run block 0 at step t+1.
                    with torch.amp.autocast('cuda', dtype=wan_t2v.param_dtype):
                        block0_out = wan_t2v.model.blocks[0](
                            embedded_flat,
                            e=_e0_tp1, seq_lens=_seq_lens_tp1, grid_sizes=_grid_sizes_tp1,
                            freqs=wan_t2v.model.freqs,
                            context=_context_tp1, context_lens=_context_lens_tp1,
                        )
                    return block0_out[0, :P_tok].reshape(-1)

                in_ad['flag'] = True
                try:
                    t_pj = time.time()
                    J_step = projected_jacobian(
                        step_block0_fn, z_post_flat, V_in_step, V_out_step,
                        mode=args_mode, verbose=False,
                    )
                    log(f'  B_tilde[(t={t_idx},)] computed in {time.time()-t_pj:.1f}s  '
                        f'shape={tuple(J_step.shape)}')
                finally:
                    in_ad['flag'] = False

                b_tilde[(t_idx,)] = J_step.detach().to(torch.float32).cpu()

                if (t_idx + 1) % 5 == 0:
                    _save_shard(out_path, jac_store, b_tilde, args, partitions,
                                layer_to_part, cfg, T, L, target_tl_full)
                    log(f'  B checkpoint -> {out_path.name}  ({len(b_tilde)}/{T-1})')

            log(f'B_tilde phase done in {time.time()-t_b0:.1f}s; '
                f'{len(b_tilde)}/{T-1} step Jacobians')

    _save_shard(out_path, jac_store, b_tilde, args, partitions, layer_to_part,
                cfg, T, L, target_tl_full)
    log(f'saved -> {out_path}  ({out_path.stat().st_size/1e6:.2f} MB)')
    a_done = (len(jac_store) == n_target_total)
    b_done = (not compute_step_jac) or (len(b_tilde) == T - 1)
    return 0 if (a_done and b_done) else 3


def _save_shard(out_path, jac_store, b_tilde, args, partitions, layer_to_part,
                cfg, T, L, target_tl_full):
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
