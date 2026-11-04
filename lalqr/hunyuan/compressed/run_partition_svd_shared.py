#!/usr/bin/env python
"""Partition-level streaming randomized SVD of HunyuanVideo-1.5 (lightx2v 4-step
distill) DiT block activations — COMPRESSED single-timestep variant.

Compressed-pipeline edition of `../run_partition_svd_shared.py`. Differences
from the parent-dir script:

  * Intended to run with `--sampling-steps 1` (the 4-step distill compressed to
    a single sampling step; see `scripts/run_pipeline_hunyuan.sh`, COMPRESSED=1).
    V matrices
    are saved with a `_single` filename suffix
    (`V_part{p}_t{t}_layers{a}-{b}_k{K}_single.pt`) so downstream compressed
    stages can't be confused with per-timestep production artifacts.
  * Lives in `compressed/`; `_lightx2v.py` is imported from the parent dir.
  * Upstream paths come from the environment: HYV_REPO (HunyuanVideo-1.5
    source checkout) and the optional LALQR_CACHE_ROOT (lalqr/common/_paths.py).
  * Scratch W/Y files for a partition are deleted as soon as that partition's
    SVD is finalized (unless --keep-scratch), reducing /dev/shm occupancy.

Mirror of `lalqr/wan/run_partition_svd_shared.py`. Key differences
vs Wan2.1:

  * The HY1.5 DiT has two block stacks: `double_blocks` (default 20, MMDoubleStreamBlock)
    and `single_blocks` (default 40, MMSingleStreamBlock). We treat them as one
    flat list with unified index l in [0, num_double + num_single), where
    l < num_double points at `double_blocks[l]` and l >= num_double points at
    `single_blocks[l - num_double]`. Default partitions tile the whole 60-block
    stack: "0-19,20-39,40-59" — boundaries align with the double/single split.

  * Activation captured per layer (img stream only, mirrors Wan's "tokens" view):
      - double block: forward returns `(img, txt)`; we capture
        `output[0][0, :P_tok].reshape(-1)`.
      - single block: forward returns concatenated `x` of shape
        `(B, P_tok + txt_seq_len, hidden)`; we capture `output[0, :P_tok].reshape(-1)`.
    Both yield a flattened bf16 vector of length D_flat = P_tok * hidden_size.

  * The pipeline (`HunyuanVideo_1_5_Pipeline.__call__`) drives the trajectory.
    With `guidance_scale=1.0` (the lightx2v 4-step regime) the uncond pass is
    skipped natively — pass_idx == step, no parity gate needed.

  * Shapes are derived from explicit CLI args (`--p-tok`, `--hidden`,
    `--num-double`, `--num-single`) since the HY1.5 bucket+VAE resolution
    pathway is non-trivial to replicate in the master without touching CUDA.
    Workers verify shapes against the loaded pipeline at startup and raise on
    mismatch.

Modes (same as Wan):
  --mode sketch : single Python invocation. Master allocates shared W + μ,
                  spawns `--world-size` GPU workers via mp.spawn, dumps shared
                  W to disk after all workers complete.
  --mode svd    : single-rank finalize. Reads shared W (one file per (p, t)) +
                  per-rank Y, μ; runs Halko one-pass per (p, t); saves V.
"""

import argparse
import gc
import json
import os
import shutil
import sys
import time
from pathlib import Path


_COMMON_DIR = Path(__file__).resolve().parents[2] / "common"
if str(_COMMON_DIR) not in sys.path:
    sys.path.insert(0, str(_COMMON_DIR))
from _paths import ensure_upstream, setup_hf_env  # noqa: E402

setup_hf_env()
ensure_upstream("hyvideo")

import numpy as np
import torch
import torch.multiprocessing as mp


# ====================================================================
# CLI
# ====================================================================

def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["sketch", "svd"], required=True)
    ap.add_argument("--world-size", type=int,
                    default=int(os.environ.get("WORLD_SIZE", 1)),
                    help="number of GPU workers to spawn (sketch mode)")

    ap.add_argument("--pos-prompts", type=Path, required=True)
    ap.add_argument("--neg-prompts", type=Path, required=True)
    ap.add_argument("--N", type=int, default=20)

    ap.add_argument("--k-target", type=int, default=64)
    ap.add_argument("--p-over", type=int, default=10)
    ap.add_argument("--partitions", type=str, default="0-19,20-39,40-59",
                    help="inclusive layer ranges over the unified 60-block stack")

    ap.add_argument("--aspect-ratio", type=str, default="16:9")
    ap.add_argument("--video-length", type=int, default=41)
    ap.add_argument("--sampling-steps", type=int, default=4)
    ap.add_argument("--guide-scale", type=float, default=1.0,
                    help="kept for parity with Wan; HY1.5 4-step distill is CFG-free")
    ap.add_argument("--flow-shift", type=float, default=9.0,
                    help="flow shift (9.0 for the lightx2v 4-step T2V distill)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--sketch-seed", type=int, default=0xC057)
    ap.add_argument("--model-path", type=Path, required=True,
                    help="local /path/to/HunyuanVideo-1.5/ assembled per "
                         "checkpoints-download.md (see README)")

    # Shape knobs — see derive_shapes(). Default for 480p_t2v 16:9 81 frames.
    ap.add_argument("--p-tok", type=int, default=8190,
                    help="image tokens after PatchEmbed (F_tok * H_tok * W_tok). "
                         "Default for 480p_t2v 16:9 video_length=81.")
    ap.add_argument("--hidden", type=int, default=3072,
                    help="DiT hidden size (3072 for HunyuanVideo-1.5)")
    ap.add_argument("--num-double", type=int, default=20)
    ap.add_argument("--num-single", type=int, default=40)

    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--scratch-dir", type=Path, default=None,
                    help="W / μ dump location (default: <out-dir>/scratch)")
    ap.add_argument("--keep-scratch", action="store_true")
    ap.add_argument("--svd-device", choices=["auto", "cpu", "cuda"], default="auto")
    ap.add_argument("--svd-chunk", type=int, default=2_000_000)
    return ap.parse_args()


def parse_partitions(spec, L):
    parts = []
    for tok in spec.split(","):
        a, b = tok.split("-")
        parts.append((int(a), int(b)))
    covered = [l for s, e in parts for l in range(s, e + 1)]
    if sorted(covered) != list(range(L)):
        raise ValueError(f"partitions {parts} must tile [0, {L-1}] exactly")
    return parts


def my_indices(N, rank, world_size):
    return list(range(rank, N, world_size))


def scratch_root(args):
    return args.scratch_dir or (args.out_dir / "scratch")


# ====================================================================
# Disk I/O — bf16 raw byte dumps (same as Wan)
# ====================================================================

def write_raw(path, tensor):
    path.parent.mkdir(parents=True, exist_ok=True)
    if tensor.dtype == torch.bfloat16:
        arr = tensor.detach().contiguous().view(torch.uint16).cpu().numpy()
    else:
        arr = tensor.detach().contiguous().cpu().numpy()
    arr.tofile(path)


def read_bf16_raw(path, shape):
    arr = np.fromfile(path, dtype=np.uint16).reshape(shape)
    return torch.from_numpy(arr).view(torch.bfloat16)


# ====================================================================
# Shape derivation (no model load — uses CLI knobs)
# ====================================================================

def derive_shapes(args):
    """Compute D_flat, T, partitions, k+p from CLI args. Workers check that
    the loaded HY1.5 pipeline produces matching tensor shapes at runtime."""
    L = args.num_double + args.num_single
    P_tok = args.p_tok
    Q_dim = args.hidden
    D_flat = P_tok * Q_dim
    T = args.sampling_steps
    partitions = parse_partitions(args.partitions, L)
    P_count = len(partitions)
    k_plus_p = args.k_target + args.p_over
    return {
        "P_tok": P_tok, "Q_dim": Q_dim, "D_flat": D_flat,
        "L": L, "T": T,
        "num_double": args.num_double, "num_single": args.num_single,
        "partitions": partitions, "P_count": P_count, "k_plus_p": k_plus_p,
    }


# ====================================================================
# Sketch worker (one per GPU)
# ====================================================================

def run_sketch_worker(rank, world_size, args, W_shared, W_locks,
                      mu_shared, mu_locks, shapes):
    args.rank = rank
    args.world_size = world_size

    torch.cuda.set_device(rank)
    device = torch.device(f"cuda:{rank}")

    # HY_RESERVE_GPU_GB > 0: claim the bulk of the GPU in one allocation before
    # the slow model load, so concurrently-launched jobs from other users can't
    # take the memory mid-load. Freed straight back to torch's caching
    # allocator, which keeps it reserved from other processes.
    reserve_gb = float(os.environ.get("HY_RESERVE_GPU_GB", "0"))
    if reserve_gb > 0:
        hold = torch.empty(int(reserve_gb * (1 << 30)), dtype=torch.uint8,
                           device=device)
        del hold
        print(f"[rank {rank}] reserved {reserve_gb:.0f} GiB CUDA cache",
              flush=True)

    # _lightx2v.py lives in the parent dir (lalqr/hunyuan/).
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from _lightx2v import (
        load_distilled_hyvideo_t2v, _bucket_metas_by_step, hyv_block_count,
    )

    with args.pos_prompts.open() as f:
        pos_all = json.load(f)
    with args.neg_prompts.open() as f:
        neg_all = json.load(f)
    pos_prompts = pos_all[: args.N]
    neg_prompts = neg_all[: args.N]
    idx = my_indices(args.N, rank, world_size)
    print(f"[rank {rank}/{world_size}] {len(idx)} pairs: "
          f"{idx[:5]}{'...' if len(idx) > 5 else ''}", flush=True)

    pipe = load_distilled_hyvideo_t2v(
        model_path=args.model_path,
        device_id=rank, target_dtype=torch.bfloat16,
        flow_shift=args.flow_shift,
    )
    pipe.to(device)

    nd, ns, L_runtime = hyv_block_count(pipe)
    assert L_runtime == shapes["L"], (
        f"L mismatch: model has {nd}+{ns}={L_runtime} blocks, "
        f"shapes['L']={shapes['L']}. Pass --num-double/--num-single correctly."
    )

    P_tok = shapes["P_tok"]
    D_flat = shapes["D_flat"]
    L = shapes["L"]
    T = shapes["T"]
    partitions = shapes["partitions"]
    k_plus_p = shapes["k_plus_p"]
    num_double = shapes["num_double"]

    print(f"[rank {rank}] D={D_flat:,} L={L} (double={num_double}, single={ns}) "
          f"T={T} k+p={k_plus_p}", flush=True)

    gen_gpu = torch.Generator(device=device).manual_seed(args.sketch_seed)
    omega_left = torch.randn(D_flat, k_plus_p, generator=gen_gpu,
                              dtype=torch.bfloat16, device=device)

    BUF_SIZE = 50

    gen_cpu = torch.Generator(device="cpu").manual_seed(args.sketch_seed + 1)
    part_bufs = []
    for p_idx, (l_start, l_end) in enumerate(partitions):
        L_p = l_end - l_start + 1
        R_pt = args.N * L_p
        slots = []
        for t in range(T):
            OR = torch.randn(R_pt, k_plus_p, generator=gen_cpu, dtype=torch.float32)
            Y = torch.zeros(R_pt, k_plus_p, dtype=torch.float32)
            slots.append({"Y": Y, "OR": OR})
        e_buf = torch.zeros(BUF_SIZE, D_flat, dtype=torch.bfloat16)
        part_bufs.append({
            "idx": p_idx, "l_start": l_start, "l_end": l_end,
            "L_p": L_p, "R_pt": R_pt,
            "slots": slots, "e_buf": e_buf,
            "meta_buf": [None] * BUF_SIZE, "buf_count": 0,
        })

    layer_to_part = [0] * L
    for p in part_bufs:
        for l in range(p["l_start"], p["l_end"] + 1):
            layer_to_part[l] = p["idx"]

    state = {"pass_idx": -1, "n": -1, "sign": 0.0}

    def flush_partition(p_idx):
        pbuf = part_bufs[p_idx]
        n_in_buf = pbuf["buf_count"]
        if n_in_buf == 0:
            return
        sign = state["sign"]
        E_b   = pbuf["e_buf"][:n_in_buf]
        metas = pbuf["meta_buf"][:n_in_buf]
        buckets = _bucket_metas_by_step(metas)
        for t, idxs in buckets.items():
            slot = pbuf["slots"][t]
            rows = [metas[i][2] for i in idxs]
            E_t = E_b[idxs]                                  # bf16 (n, D)
            OR_t_bf = slot["OR"][rows].T.to(torch.bfloat16)  # bf16 (k+p, n)
            slot_lock = W_locks[p_idx * T + t]
            with slot_lock:
                W_shared[p_idx, t].addmm_(OR_t_bf, E_t, alpha=sign)
            for j, i in enumerate(idxs):
                step_i, layer_i, _ = metas[i]
                mu_lock = mu_locks[step_i * L + layer_i]
                with mu_lock:
                    mu_shared[step_i, layer_i].add_(E_t[j], alpha=sign / args.N)
        pbuf["buf_count"] = 0

    def flush_all():
        for p in range(len(part_bufs)):
            flush_partition(p)

    def make_hook(layer_idx):
        p_idx = layer_to_part[layer_idx]
        l_start = part_bufs[p_idx]["l_start"]
        L_p = part_bufs[p_idx]["L_p"]
        pbuf = part_bufs[p_idx]
        is_double = layer_idx < num_double

        def hook(module, inputs, output):
            # Each block forward = one DiT pass = one denoising step (since CFG
            # is off for the 4-step distill). Block-0 of double_blocks ticks the
            # pass_idx counter; the unified `layer_idx == 0` is double_blocks[0].
            if layer_idx == 0:
                state["pass_idx"] += 1
            step = state["pass_idx"]
            if is_double:
                # output is (img, txt); take img.
                act_full = output[0]
            else:
                # output is concat (img+txt); slice img.
                act_full = output
            act_bf = act_full.detach()[0][:P_tok].reshape(-1)
            n = state["n"]
            row = n * L_p + (layer_idx - l_start)
            slot = pbuf["slots"][step]
            y_chunk = (act_bf @ omega_left).float().cpu()
            slot["Y"][row].add_(y_chunk, alpha=state["sign"])
            bi = pbuf["buf_count"]
            pbuf["e_buf"][bi].copy_(act_bf.cpu())
            pbuf["meta_buf"][bi] = (step, layer_idx, row)
            pbuf["buf_count"] = bi + 1
            if pbuf["buf_count"] >= BUF_SIZE:
                flush_partition(p_idx)
            return output
        return hook

    handles = []
    for li in range(num_double):
        handles.append(pipe.transformer.double_blocks[li].register_forward_hook(make_hook(li)))
    for lj in range(L - num_double):
        handles.append(pipe.transformer.single_blocks[lj].register_forward_hook(make_hook(num_double + lj)))

    def run_one(prompt, n, sign):
        state["pass_idx"] = -1
        state["n"] = int(n)
        state["sign"] = float(sign)
        with torch.no_grad():
            _ = pipe(
                prompt=prompt, aspect_ratio=args.aspect_ratio,
                video_length=args.video_length,
                num_inference_steps=args.sampling_steps,
                guidance_scale=args.guide_scale, flow_shift=args.flow_shift,
                seed=args.seed, prompt_rewrite=False,
                enable_sr=False, output_type="latent", return_dict=False,
            )
        flush_all()
        assert state["pass_idx"] + 1 == T, (
            f"got {state['pass_idx']+1} passes, expected {T} (CFG-free at "
            f"guidance_scale=1.0)"
        )

    t0 = time.time()
    for j, n in enumerate(idx):
        tp = time.time()
        run_one(pos_prompts[n], n, sign=+1.0)
        run_one(neg_prompts[n], n, sign=-1.0)
        print(f"[rank {rank}] ({j+1}/{len(idx)}) pair {n}: "
              f"{time.time()-tp:.1f}s  pos={pos_prompts[n]!r}  "
              f"neg={neg_prompts[n]!r}", flush=True)
    print(f"[rank {rank}] inference done: {time.time()-t0:.1f}s", flush=True)

    for h in handles:
        h.remove()
    del omega_left
    torch.cuda.empty_cache()

    scratch = scratch_root(args) / f"rank{rank}"
    scratch.mkdir(parents=True, exist_ok=True)
    print(f"[rank {rank}] dumping per-rank Y to {scratch} ...", flush=True)
    t_dump = time.time()
    for p in part_bufs:
        for t, slot in enumerate(p["slots"]):
            np.save(scratch / f"part{p['idx']}_t{t}_Y.npy", slot["Y"].numpy())
    print(f"[rank {rank}] dump: {time.time()-t_dump:.1f}s", flush=True)

    (scratch / "DONE").write_text(
        f"rank {rank} complete at {time.time()}\npairs={len(idx)}\n"
    )
    print(f"[rank {rank}] worker exiting", flush=True)


# ====================================================================
# Sketch master
# ====================================================================

def run_sketch_master(args):
    shapes = derive_shapes(args)
    P_count = shapes["P_count"]
    T = shapes["T"]
    k_plus_p = shapes["k_plus_p"]
    D_flat = shapes["D_flat"]
    L = shapes["L"]

    print(f"master: shapes derived. partitions={shapes['partitions']}, "
          f"D_flat={D_flat:,}, L={L} (double={shapes['num_double']}, "
          f"single={shapes['num_single']}), T={T}, k+p={k_plus_p}", flush=True)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    with args.pos_prompts.open() as f:
        pos_all = json.load(f)
    with args.neg_prompts.open() as f:
        neg_all = json.load(f)
    assert len(pos_all) >= args.N and len(neg_all) >= args.N, (
        f"need N={args.N}, got pos={len(pos_all)} neg={len(neg_all)}"
    )
    pos_prompts = pos_all[: args.N]
    neg_prompts = neg_all[: args.N]
    cfg_out = {
        "N": args.N, "k_target": args.k_target, "p_over": args.p_over,
        "partitions": shapes["partitions"],
        "aspect_ratio": args.aspect_ratio, "video_length": args.video_length,
        "sampling_steps": args.sampling_steps,
        "guide_scale": args.guide_scale, "flow_shift": args.flow_shift,
        "seed": args.seed, "sketch_seed": args.sketch_seed,
        "world_size": args.world_size,
        "model_path": str(args.model_path),
        "pos_prompts_path": str(args.pos_prompts),
        "neg_prompts_path": str(args.neg_prompts),
        "pos_prompts": pos_prompts, "neg_prompts": neg_prompts,
        "P_tok": shapes["P_tok"], "Q": shapes["Q_dim"], "D": D_flat,
        "L": L, "T": T,
        "num_double": shapes["num_double"], "num_single": shapes["num_single"],
        "model_id": "tencent/HunyuanVideo-1.5 + lightx2v 4-step distill ckpt",
        "per_timestep_V": True, "shared_W": True, "shared_mu": True,
        "W_dtype": "bfloat16",
        "mu_dtype": "bfloat16",
    }
    (args.out_dir / "config.json").write_text(json.dumps(cfg_out, indent=2))

    w_total_gb  = P_count * T * k_plus_p * D_flat * 2 / 1e9
    mu_ram_gb   = T * L * D_flat * 4 / 1e9
    mu_disk_gb  = T * L * D_flat * 2 / 1e9
    print(f"master: allocating shared W: ({P_count}, {T}, {k_plus_p}, "
          f"{D_flat:,}) bf16 ≈ {w_total_gb:.1f} GB ...", flush=True)
    t_alloc = time.time()
    W_shared = torch.zeros(P_count, T, k_plus_p, D_flat, dtype=torch.bfloat16)
    W_shared.share_memory_()
    print(f"master: W allocation: {time.time()-t_alloc:.1f}s  "
          f"now allocating shared μ: ({T}, {L}, {D_flat:,}) f32 ≈ "
          f"{mu_ram_gb:.1f} GB (RAM); will be cast to bf16 on dump "
          f"≈ {mu_disk_gb:.1f} GB ...", flush=True)
    t_alloc = time.time()
    mu_shared = torch.zeros(T, L, D_flat, dtype=torch.float32)
    mu_shared.share_memory_()
    print(f"master: μ allocation: {time.time()-t_alloc:.1f}s", flush=True)

    ctx = mp.get_context("spawn")
    W_locks  = [ctx.Lock() for _ in range(P_count * T)]
    mu_locks = [ctx.Lock() for _ in range(T * L)]
    print(f"master: locks: {len(W_locks)} W + {len(mu_locks)} μ", flush=True)

    print(f"master: spawning {args.world_size} workers ...", flush=True)
    t_workers = time.time()
    mp.spawn(run_sketch_worker,
             args=(args.world_size, args, W_shared, W_locks,
                   mu_shared, mu_locks, shapes),
             nprocs=args.world_size, join=True)
    print(f"master: workers complete in {time.time()-t_workers:.1f}s", flush=True)

    scratch = scratch_root(args)
    shared_dir = scratch / "shared"
    shared_dir.mkdir(parents=True, exist_ok=True)
    print(f"master: dumping shared W ({w_total_gb:.1f} GB bf16) + "
          f"μ ({mu_disk_gb:.1f} GB bf16, cast from f32) to {shared_dir}",
          flush=True)
    t_dump = time.time()
    for p_idx in range(P_count):
        for t in range(T):
            write_raw(shared_dir / f"part{p_idx}_t{t}_W.bin", W_shared[p_idx, t])
    # μ accumulator stays f32 in RAM (cancellation in pos-neg differencing
    # would lose signal at bf16). Downcast only at write time — V is bf16
    # downstream, so f32 on disk is wasted precision.
    mu_bf = mu_shared.to(torch.bfloat16)
    write_raw(shared_dir / "mu.bin", mu_bf)
    del mu_bf
    print(f"master: dump: {time.time()-t_dump:.1f}s", flush=True)

    (shared_dir / "DONE").write_text(
        f"shared sketch complete at {time.time()}\nworld_size={args.world_size}\n"
        f"W_dtype=bfloat16\nmu_dtype=bfloat16\n"
    )
    print(f"master: done", flush=True)


# ====================================================================
# SVD finalize (single-rank) — identical to Wan version after the rename
# of P_tok-derived fields.
# ====================================================================

def run_svd(args):
    cfg = json.loads((args.out_dir / "config.json").read_text())
    N, T, L = cfg["N"], cfg["T"], cfg["L"]
    P_tok, Q_dim, D_flat = cfg["P_tok"], cfg["Q"], cfg["D"]
    k_target, p_over = cfg["k_target"], cfg["p_over"]
    k_plus_p = k_target + p_over
    partitions = [(int(a), int(b)) for a, b in cfg["partitions"]]
    world_size = cfg["world_size"]
    shared_W  = cfg.get("shared_W", False)
    shared_mu = cfg.get("shared_mu", False)
    mu_dtype  = cfg.get("mu_dtype", "float32")

    if args.svd_device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.svd_device)
    chunk = max(1, int(args.svd_chunk))
    print(f"finalize device: {device}  D-chunk: {chunk:,}  D_flat: {D_flat:,}  "
          f"shared_W={shared_W} shared_mu={shared_mu}", flush=True)

    scratch = scratch_root(args)
    if shared_W:
        if not (scratch / "shared" / "DONE").exists():
            raise RuntimeError(
                f"shared sketch incomplete (missing {scratch/'shared'/'DONE'})"
            )
    for r in range(world_size):
        done = scratch / f"rank{r}" / "DONE"
        if not done.exists():
            raise RuntimeError(f"rank {r} per-rank dump incomplete (missing {done})")

    layer_to_part = [0] * L
    for p_idx, (l_start, l_end) in enumerate(partitions):
        for l in range(l_start, l_end + 1):
            layer_to_part[l] = p_idx

    gen_cpu = torch.Generator(device="cpu").manual_seed(cfg["sketch_seed"] + 1)

    Vs:      list[list["torch.Tensor"]] = [[None] * T for _ in partitions]
    sigmas:  list[list["torch.Tensor"]] = [[None] * T for _ in partitions]
    k_safes: list[list[int]]            = [[0] * T for _ in partitions]

    for p_idx, (l_start, l_end) in enumerate(partitions):
        L_p = l_end - l_start + 1
        R_pt = N * L_p
        for t in range(T):
            print(f"--- partition {p_idx} t={t}: R_pt={R_pt}, k+p={k_plus_p}",
                  flush=True)
            if R_pt < k_plus_p:
                print(f"  WARNING: R_pt={R_pt} < k+p={k_plus_p}; degenerate, "
                      f"emitting zero V.", flush=True)
                Vs[p_idx][t]      = torch.zeros(D_flat, k_target, dtype=torch.float32)
                sigmas[p_idx][t]  = torch.zeros(k_target, dtype=torch.float32)
                k_safes[p_idx][t] = 0
                _ = torch.randn(R_pt, k_plus_p, generator=gen_cpu, dtype=torch.float32)
                continue
            OR = torch.randn(R_pt, k_plus_p, generator=gen_cpu, dtype=torch.float32)

            Y = np.zeros((R_pt, k_plus_p), dtype=np.float32)
            for r in range(world_size):
                Y += np.load(scratch / f"rank{r}" / f"part{p_idx}_t{t}_Y.npy")
            Y_t = torch.from_numpy(Y)

            print(f"  loading W ({k_plus_p} x {D_flat:,}) bf16-on-disk -> "
                  f"f32 in RAM ({k_plus_p*D_flat*4/1e9:.2f} GB)", flush=True)
            W = torch.zeros(k_plus_p, D_flat, dtype=torch.float32)
            if shared_W:
                Wr_bf = read_bf16_raw(
                    scratch / "shared" / f"part{p_idx}_t{t}_W.bin",
                    (k_plus_p, D_flat),
                )
                for s in range(0, D_flat, chunk):
                    e = min(s + chunk, D_flat)
                    W[:, s:e].add_(Wr_bf[:, s:e].float())
                del Wr_bf
            else:
                for r in range(world_size):
                    Wr_bf = read_bf16_raw(
                        scratch / f"rank{r}" / f"part{p_idx}_t{t}_W.bin",
                        (k_plus_p, D_flat),
                    )
                    for s in range(0, D_flat, chunk):
                        e = min(s + chunk, D_flat)
                        W[:, s:e].add_(Wr_bf[:, s:e].float())
                    del Wr_bf

            Q_L, _ = torch.linalg.qr(Y_t)
            OR_Q = OR.T @ Q_L
            cond = torch.linalg.cond(OR_Q).item()
            print(f"  cond(Ω_R^T Q_L) = {cond:.3e}")
            del Q_L, OR, Y, Y_t

            LU, pivots = torch.linalg.lu_factor(OR_Q.to(device))

            G_dev = torch.zeros(k_plus_p, k_plus_p, dtype=torch.float32, device=device)
            for s in range(0, D_flat, chunk):
                e = min(s + chunk, D_flat)
                W_chunk = W[:, s:e].to(device, non_blocking=True)
                B_chunk = torch.linalg.lu_solve(LU, pivots, W_chunk)
                G_dev.addmm_(B_chunk, B_chunk.T)
                del W_chunk, B_chunk
            if device.type == "cuda":
                torch.cuda.synchronize()
            G = G_dev.to("cpu")
            del G_dev

            eigvals, U = torch.linalg.eigh(G)
            eigvals = eigvals.flip(0); U = U.flip(1)
            sigma = eigvals.clamp(min=0).sqrt()

            TAU_REL = 1e-6
            TAU_VNORM = 1.05
            sigma_max = sigma[0].item()
            k_rank = int((sigma > TAU_REL * sigma_max).sum().item())
            k_pre = min(k_target, R_pt - p_over, k_rank)
            print(f"  σ_max={sigma_max:.3e}  k_rank(τ_rel={TAU_REL:.0e})={k_rank}  "
                  f"k_pre={k_pre}/k_target={k_target}", flush=True)

            U_k_dev = U[:, :k_pre].to(device).contiguous()
            sigma_pre_dev = sigma[:k_pre].to(device)
            V_norm_sq_dev = torch.zeros(k_pre, dtype=torch.float64, device=device)
            V_k = torch.zeros(D_flat, k_target, dtype=torch.float32)
            for s in range(0, D_flat, chunk):
                e = min(s + chunk, D_flat)
                W_chunk = W[:, s:e].to(device, non_blocking=True)
                B_chunk = torch.linalg.lu_solve(LU, pivots, W_chunk)
                V_chunk = B_chunk.T @ U_k_dev
                V_chunk.div_(sigma_pre_dev)
                V_norm_sq_dev.add_(V_chunk.double().pow(2).sum(dim=0))
                V_k[s:e, :k_pre] = V_chunk.to("cpu")
                del W_chunk, B_chunk, V_chunk

            V_col_norms = V_norm_sq_dev.sqrt().to("cpu").float()
            bad_norm = V_col_norms > TAU_VNORM
            n_bad = int(bad_norm.sum().item())
            if n_bad > 0:
                bad_idx = bad_norm.nonzero(as_tuple=True)[0]
                print(f"  zeroing {n_bad} cols with ‖V‖ > {TAU_VNORM} "
                      f"(max ‖V‖ before zeroing: {V_col_norms[bad_idx].max():.3e})",
                      flush=True)
                V_k[:, bad_idx] = 0
            else:
                print(f"  ‖V‖ max = {V_col_norms.max():.3e}  (all ≤ {TAU_VNORM})",
                      flush=True)
            k_safe = k_pre - n_bad

            sigma_k = torch.zeros(k_target, dtype=torch.float32)
            sigma_k[:k_pre] = sigma[:k_pre]
            if n_bad > 0:
                sigma_k[bad_idx] = 0

            if device.type == "cuda":
                torch.cuda.synchronize()
                del LU, pivots, U_k_dev, sigma_pre_dev, V_norm_sq_dev
                torch.cuda.empty_cache()

            Vs[p_idx][t]      = V_k
            sigmas[p_idx][t]  = sigma_k
            k_safes[p_idx][t] = k_safe
            print(f"  top-10 σ: {[f'{s:.3g}' for s in sigma[:10].tolist()]}  "
                  f"k_safe={k_safe} (padded to k_target={k_target})", flush=True)
            del W, G, U
            gc.collect()

        if not args.keep_scratch:
            # Free this partition's sketch files as soon as its V is computed —
            # the μ projection below only reads mu.bin. Shrinks /dev/shm
            # occupancy partition by partition during the finalize.
            for t in range(T):
                (scratch / "shared" / f"part{p_idx}_t{t}_W.bin").unlink(missing_ok=True)
                for r in range(world_size):
                    (scratch / f"rank{r}" / f"part{p_idx}_t{t}_W.bin").unlink(missing_ok=True)
                    (scratch / f"rank{r}" / f"part{p_idx}_t{t}_Y.npy").unlink(missing_ok=True)
            print(f"  partition {p_idx}: scratch W/Y cleared", flush=True)

    # μ projection (same shape as Wan version).
    k_max = max(V.shape[1] for row in Vs for V in row)
    c_means  = torch.zeros(T, L, k_max, dtype=torch.float32)
    mu_norms = torch.zeros(T, L, dtype=torch.float32)
    c_norms  = torch.zeros(T, L, dtype=torch.float32)
    print("projecting μ -> c(t, l) per (partition, timestep)...", flush=True)
    t_proj_start = time.time()
    for p_idx, (l_start, l_end) in enumerate(partitions):
        L_p = l_end - l_start + 1
        t_agg = time.time()
        print(f"  partition {p_idx}: loading μ "
              f"(T={T}, L_p={L_p}, D={D_flat:,})", flush=True)
        if shared_mu and mu_dtype == "bfloat16":
            # bf16 has no numpy dtype; memmap as uint16 (byte-identical),
            # slice partition out of /dev/shm lazily, view as bf16.
            mu_full_u16 = np.memmap(
                scratch / "shared" / "mu.bin",
                dtype=np.uint16, mode="r", shape=(T, L, D_flat),
            )
            mu_part_u16 = np.array(mu_full_u16[:, l_start:l_end + 1, :])
            del mu_full_u16
            mu_part = torch.from_numpy(mu_part_u16).view(torch.bfloat16)
        elif shared_mu:
            mu_full = np.memmap(
                scratch / "shared" / "mu.bin",
                dtype=np.float32, mode="r", shape=(T, L, D_flat),
            )
            mu_part_np = np.array(mu_full[:, l_start:l_end + 1, :])
            del mu_full
            mu_part = torch.from_numpy(mu_part_np)
        else:
            mu_part_np = np.zeros((T, L_p, D_flat), dtype=np.float32)
            for r in range(world_size):
                mu_r = np.memmap(
                    scratch / f"rank{r}" / "mu.bin",
                    dtype=np.float32, mode="r", shape=(T, L, D_flat),
                )
                mu_part_np += np.asarray(mu_r[:, l_start:l_end + 1, :])
                del mu_r
            mu_part = torch.from_numpy(mu_part_np)
        print(f"    μ load: {time.time() - t_agg:.1f}s", flush=True)

        for t in range(T):
            V_p_t = Vs[p_idx][t]
            k_pt = V_p_t.shape[1]
            t_proj = time.time()
            c_acc     = torch.zeros(L_p, k_pt, dtype=torch.float32, device=device)
            mu_sq_acc = torch.zeros(L_p, dtype=torch.float32, device=device)
            for s in range(0, D_flat, chunk):
                e = min(s + chunk, D_flat)
                V_chunk = V_p_t[s:e].to(device, non_blocking=True)
                for li in range(L_p):
                    mu_chunk = mu_part[t, li, s:e].contiguous().to(
                        device, non_blocking=True)
                    if mu_chunk.dtype != torch.float32:
                        mu_chunk = mu_chunk.float()
                    c_acc[li].add_(mu_chunk @ V_chunk)
                    mu_sq_acc[li].add_(mu_chunk.pow(2).sum())
                    del mu_chunk
                del V_chunk
            if device.type == "cuda":
                torch.cuda.synchronize()
            print(f"    t={t}: GPU matmul {time.time() - t_proj:.1f}s", flush=True)
            for li in range(L_p):
                l = l_start + li
                c_means[t, l, :k_pt] = c_acc[li].to("cpu")
                mu_norms[t, l]       = mu_sq_acc[li].sqrt().to("cpu")
                c_norms[t, l]        = c_acc[li].norm().to("cpu")
            del c_acc, mu_sq_acc
        del mu_part
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
    print(f"projection total: {time.time() - t_proj_start:.1f}s", flush=True)
    captured = (c_norms / mu_norms.clamp(min=1e-12)).pow(2)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    for p_idx, (l_start, l_end) in enumerate(partitions):
        for t in range(T):
            V_k, sigma_k = Vs[p_idx][t], sigmas[p_idx][t]
            V_bf = V_k.to(torch.bfloat16).contiguous()
            # `_single` suffix marks compressed (1-sampling-step) artifacts;
            # downstream compressed stages load V_part{p}_t0_..._single.pt.
            V_path = args.out_dir / (
                f"V_part{p_idx}_t{t}_layers{l_start}-{l_end}_k{V_bf.shape[1]}_single.pt"
            )
            torch.save({
                "V": V_bf, "singular_values": sigma_k,
                "l_start": l_start, "l_end": l_end, "L_p": l_end - l_start + 1,
                "R_p": N * (l_end - l_start + 1),
                "t": t, "k_eff": V_bf.shape[1], "k_safe": k_safes[p_idx][t],
                "P_tok": P_tok, "Q": Q_dim, "D": D_flat,
                "V_dtype": "bfloat16",
            }, V_path)
            print(f"saved {V_path} ({V_path.stat().st_size / 1e9:.2f} GB)",
                  flush=True)

    summary_path = args.out_dir / "svd_summary.pt"
    torch.save({
        "c_means": c_means, "mu_norms": mu_norms, "c_norms": c_norms,
        "captured": captured, "singular_values": sigmas, "k_safes": k_safes,
        "layer_partitions": partitions, "layer_to_part": layer_to_part,
        "per_timestep_V": True, "shared_W": True, "shared_mu": True,
        **cfg,
    }, summary_path)
    print(f"saved {summary_path} ({summary_path.stat().st_size / 1e6:.2f} MB)",
          flush=True)

    print("\ncaptured ‖V_p^T μ‖² / ‖μ‖²  (summary across t, per layer):")
    print(f"{'layer':>5s} {'part':>4s}  {'min':>7s} {'mean':>7s} "
          f"{'max':>7s}   {'‖μ‖ mean':>12s}")
    for l in range(L):
        print(f"{l:5d} {layer_to_part[l]:>4d}  "
              f"{captured[:, l].min().item():>7.3f} "
              f"{captured[:, l].mean().item():>7.3f} "
              f"{captured[:, l].max().item():>7.3f}   "
              f"{mu_norms[:, l].mean().item():>12.3e}")

    if not args.keep_scratch:
        shutil.rmtree(scratch)
        print(f"cleaned scratch: {scratch}", flush=True)


def main():
    args = parse_args()
    if args.mode == "sketch":
        run_sketch_master(args)
    else:
        run_svd(args)


if __name__ == "__main__":
    main()
