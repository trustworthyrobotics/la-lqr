"""Full-sweep projected text Jacobian collection on HunyuanVideo-1.5
(lightx2v 4-step distill) — COMPRESSED single-timestep V edition.

Compressed-pipeline edition of `../compute_jacobians_text.py`. Differences from
the parent-dir script:

  * Loads the single-timestep V saved by the compressed SVD stage
    (`V_part{p}_t0_layers{a}-{b}_k{K}_single.pt`); `V_for`'s `t` argument is
    ignored and the cache is keyed by partition only.
  * The SVD config has `sampling_steps=1`, so B_text entries exist for t=0
    only; the LQR stage broadcasts them across its own (longer) horizon.
  * Lives in `compressed/`; `_lightx2v.py` is imported from the parent dir.

Mirror of `lalqr/wan/compute_jacobians_text.py`. Key differences:

  * Targets the HunyuanVideo-1.5 reference DiT loaded via
    `_lightx2v.load_distilled_hyvideo_t2v(...)` with the distill ckpt
    swapped in.

  * Unified layer index l in [0, num_double + num_single). For block at
    unified index l, we perturb the *post-projection* text-context tensor
    (`txt` in double blocks, the txt-tail of `x` in single blocks):
        delta[..., active, :] = u    for u in R^{hidden_size}, broadcast
                                     across the active txt positions
    so r_text = hidden_size = 3072 (in contrast to Wan's r_text = Q_dim,
    which happens to equal hidden_size since wan_cfg.dim is also the block
    hidden_size — same idea).

  * The text-context tensor lives in different positions in the two block
    kinds: double blocks have an explicit `txt` kwarg of shape
    (B, txt_seq_len, hidden); single blocks consume `x = concat(img, txt)`
    with txt at the END (HY1.5's MMSingleStreamBlock splits via
    `q[:, :-txt_len]` for img). We branch on block kind in the hook.

  * `n_active` is captured from the first `encoder_attention_mask` we see
    on a DiT block call (text_mask kwarg, both block kinds receive it).

Total: T * L entries.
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

_COMMON_DIR = Path(__file__).resolve().parents[2] / 'common'
if str(_COMMON_DIR) not in sys.path:
    sys.path.insert(0, str(_COMMON_DIR))
from _paths import ensure_upstream, setup_hf_env  # noqa: E402


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--gpus', type=str, default=None)
    p.add_argument('--svd-dir', type=Path, required=True,
                   help='Compressed (single-timestep) SVD artifact directory.')
    p.add_argument('--model-path', type=str, default=None,
                   help='Override the model_path from svd-dir/config.json.')
    p.add_argument('--prompt', type=str, default='guitar')
    p.add_argument('--mode', type=str, default='vjp',
                   choices=['vjp', 'vjp_no_retain'])
    p.add_argument('--v-device', type=str, default='cpu', choices=['cpu', 'cuda'])
    p.add_argument('--v-dtype', type=str, default='fp32',
                   choices=['fp32', 'bf16', 'fp16'])
    p.add_argument('--out-name', type=str, default=None)
    p.add_argument('--resume', action='store_true')
    p.add_argument('--num-cpu-threads', type=int, default=None)

    p.add_argument('--worker', action='store_true')
    p.add_argument('--rank', type=int, default=0)
    p.add_argument('--num-shards', type=int, default=1)
    p.add_argument('--target-tl', type=str, default=None)
    p.add_argument('--out-dir', type=Path, default=None)

    return p.parse_args()


def make_layer_shards(num_l: int, num_shards: int) -> list[list[int]]:
    chunks: list[list[int]] = []
    base, extra = divmod(num_l, num_shards)
    start = 0
    for i in range(num_shards):
        size = base + (1 if i < extra else 0)
        chunks.append(list(range(start, start + size)))
        start += size
    return chunks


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
    num_l = L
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

    for rank, (gpu, layers) in enumerate(zip(gpus, layer_shards)):
        parts_touched = sorted({summary['layer_to_part'][l] for l in layers})
        n_pairs = T * len(layers)
        l_lo, l_hi = (layers[0], layers[-1]) if layers else (None, None)
        print(f'  rank {rank}  gpu {gpu}  l [{l_lo}..{l_hi}]  '
              f'({len(layers)} layers × {T} steps = {n_pairs} pairs)  '
              f'V partitions touched: {parts_touched}')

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
        if args.model_path is not None:
            cmd.extend(['--model-path', args.model_path])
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
        'num_double':    cfg.get('num_double'),
        'num_single':    cfg.get('num_single'),
        'num_shards':    num_shards,
        'gpus':          gpus,
        'note': ('B_text[(t, l)] = V_l^T J_block_l(txt -> output) at u=0, where '
                 'u in R^{hidden_size} is a per-token shift broadcast across '
                 'active txt positions. For double blocks we perturb the `txt` '
                 'kwarg; for single blocks we perturb the txt tail of `x`.'),
    }, final_path)
    have, want = len(merged), T * num_l
    print(f'[orchestrator] merged {have}/{want} entries  '
          f'-> {final_path}  ({final_path.stat().st_size / 1e6:.1f} MB)')
    if have < want:
        missing = [(t, l) for t in range(T) for l in range(num_l)
                   if (t, l) not in merged]
        print(f'  [warn] {len(missing)} entries missing, e.g. {missing[:5]}')
    return 0 if have == want else 2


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
    num_double = cfg.get('num_double', 20)
    num_single = cfg.get('num_single', L - num_double)
    P_tok = cfg['P_tok']
    Q_dim = cfg['Q']

    layer_set = sorted({l for _, l in target_tl})
    log(f'targets: {len(target_tl)} pairs over l [{layer_set[0]}..{layer_set[-1]}]  '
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
        f'L mismatch: model has {n_double}+{n_single}={n_double+n_single}, '
        f'config says {L}'
    )
    log(f'loaded; {n_double} double + {n_single} single = {L} blocks total')

    r_text   = Q_dim                       # u lives in R^{hidden_size}
    U_DTYPE  = torch.float32
    OUT_DTYPE = torch.float32
    U_DEVICE = torch.device('cuda', 0)
    log(f'r_text = hidden = {r_text}; u on {U_DEVICE} as {U_DTYPE}; '
        f'Jacobian accumulator dtype = {OUT_DTYPE}')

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

    needed_parts = sorted({layer_to_part[l] for (_, l) in target_tl})
    log(f'V partitions this rank will touch: {needed_parts}')

    state   = {'pass_idx': -1, 'n_active': None}
    in_ad   = {'flag': False}
    jac_store: dict[tuple[int, int], "torch.Tensor"] = dict(existing)
    n_target_total = len(target_tl) + len(existing)
    _RUN_T0 = [0.0]

    class _AllTargetsRecorded(Exception):
        pass

    def projected_jacobian_text(block_fn_u, V_out, mode='vjp',
                                verbose=True, log_every=25):
        """V_out^T @ J(block_fn_u)(0)."""
        r_out = V_out.shape[1]
        d_out = V_out.shape[0]
        u_zero = torch.zeros(r_text, dtype=U_DTYPE, device=U_DEVICE)

        def _sync():
            if U_DEVICE.type == 'cuda':
                torch.cuda.synchronize(U_DEVICE)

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
            print(f"    projected_jacobian_text(mode={mode!r}): r_text={r_text}, "
                  f"r_out={r_out}, d_out={d_out}; u on {u_zero.device} {u_zero.dtype}; "
                  f"V_out on {V_out.device} {V_out.dtype}; "
                  f"G dtype = {OUT_DTYPE}", flush=True)

        if mode == 'vjp':
            with torch.enable_grad():
                u_g = u_zero.clone().requires_grad_(True)
                out = block_fn_u(u_g)
                G = torch.empty(r_out, r_text, dtype=OUT_DTYPE, device=V_out.device)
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
                G = torch.empty(r_out, r_text, dtype=OUT_DTYPE, device=V_out.device)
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

    def _capture_n_active(text_mask):
        """Capture the count of active txt positions from `text_mask` (B, txt_seq_len)
        on the first hook fire. text_mask is 0/1; .sum() over the active row gives n_active."""
        if state['n_active'] is not None or text_mask is None:
            return
        with torch.no_grad():
            if text_mask.dim() == 2:
                n_active = int(text_mask[0].sum().item())
            else:
                n_active = int(text_mask.sum().item())
        state['n_active'] = n_active
        log(f'  [t=+{time.time() - _RUN_T0[0]:.1f}s] captured n_active={n_active}')

    def _pass_tick(_block, _args, _kwargs):
        if not in_ad['flag']:
            state['pass_idx'] += 1
            if state['pass_idx'] == 0:
                print(f'  [t=+{time.time() - _RUN_T0[0]:.1f}s] pass 0 (t=0) '
                      f'started — first block about to run', flush=True)
        return None

    by_l: dict[int, set[int]] = {}
    for (t, l) in target_tl:
        by_l.setdefault(l, set()).add(t)

    def make_pre_hook(l: int, target_steps: set[int]):
        is_double = (l < num_double)

        def hook(block, h_args, kwargs):
            if in_ad['flag']:
                return None
            step = state['pass_idx']
            if step not in target_steps:
                return None
            if (step, l) in jac_store:
                return None

            tm = kwargs.get('text_mask')
            _capture_n_active(tm)
            n_active_local = state['n_active']
            if n_active_local is None:
                # fallback: derive from txt/x shape
                n_active_local = int(kwargs['txt'].shape[1] if is_double
                                      else kwargs['txt_len'])
                log(f'  [warn] n_active fallback at step={step} l={l}: '
                    f'using {n_active_local}')

            if is_double:
                img_t   = kwargs['img'].detach().clone()
                txt_t   = kwargs['txt'].detach().clone()
                vec_t   = kwargs['vec']
                freqs_t = kwargs.get('freqs_cis')
                tm_t    = kwargs.get('text_mask')
                ap_t    = kwargs.get('attn_param')
                isf_t   = kwargs.get('is_flash', False)
                bi_t    = kwargs.get('block_idx')
                txt_dtype = txt_t.dtype

                def block_fn_u(u_flat):
                    per_token = u_flat.to(txt_dtype)             # (hidden,)
                    delta = torch.zeros_like(txt_t)
                    delta[0, :n_active_local, :] = per_token
                    txt_perturbed = txt_t + delta
                    img_out, _txt_out = block(
                        img=img_t, txt=txt_perturbed, vec=vec_t,
                        freqs_cis=freqs_t, text_mask=tm_t, attn_param=ap_t,
                        is_flash=isf_t, block_idx=bi_t,
                    )
                    return img_out[0, :P_tok].reshape(-1)
            else:
                x_t      = kwargs['x'].detach().clone()
                vec_t    = kwargs['vec']
                txt_len  = int(kwargs['txt_len'])
                freqs_t  = kwargs.get('freqs_cis')
                tm_t     = kwargs.get('text_mask')
                ap_t     = kwargs.get('attn_param')
                isf_t    = kwargs.get('is_flash', False)
                x_dtype  = x_t.dtype
                # In single blocks, txt occupies the LAST `txt_len` positions
                # of x (see HY1.5 single-stream split: q[:, :-txt_len]).
                txt_start = x_t.shape[1] - txt_len

                def block_fn_u(u_flat):
                    per_token = u_flat.to(x_dtype)
                    delta = torch.zeros_like(x_t)
                    delta[0, txt_start:txt_start + n_active_local, :] = per_token
                    x_perturbed = x_t + delta
                    x_out = block(
                        x=x_perturbed, vec=vec_t, txt_len=txt_len,
                        freqs_cis=freqs_t, text_mask=tm_t, attn_param=ap_t,
                        is_flash=isf_t,
                    )
                    return x_out[0, :P_tok].reshape(-1)

            print(f'  [t=+{time.time() - _RUN_T0[0]:.1f}s] hook t={step}, l={l} '
                  f'({"double" if is_double else "single"}, n_active={n_active_local}) '
                  f'-> loading V (lazy) and starting projected_jacobian_text',
                  flush=True)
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

    handles = [pipe.transformer.double_blocks[0].register_forward_pre_hook(
        _pass_tick, with_kwargs=True)]
    for l, steps in by_l.items():
        if l < num_double:
            target_block = pipe.transformer.double_blocks[l]
        else:
            target_block = pipe.transformer.single_blocks[l - num_double]
        handles.append(
            target_block.register_forward_pre_hook(
                make_pre_hook(l, steps), with_kwargs=True,
            )
        )

    log(f'registered 1 pass-tick + {len(by_l)} Jacobian hook(s); '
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
    elapsed = time.time() - _RUN_T0[0]
    log(f'inference elapsed {elapsed:.1f}s; recorded {len(jac_store)}/{n_target_total}')
    if torch.cuda.is_available():
        log(f'GPU peak: allocated {torch.cuda.max_memory_allocated()/2**30:.2f} GiB, '
            f'reserved {torch.cuda.max_memory_reserved()/2**30:.2f} GiB')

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
