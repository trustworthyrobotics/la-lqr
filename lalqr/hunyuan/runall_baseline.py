#!/usr/bin/env python
"""Baseline (no-steering) runall on HunyuanVideo-1.5 + lightx2v 4-step distill.

Mirror of `lalqr/wan/runall_baseline.py` adapted for HunyuanVideo-1.5. Generates one un-steered video per prompt from a text file
(one prompt per line). Sharded round-robin across GPUs; one worker subprocess
per GPU. No Riccati, no V cache, no forward hooks - this is the reference video
against which the LQR-controlled runalls are compared.

Two roles in one file:
  * Orchestrator (default): reads the prompt file, shards across GPUs, spawns
    one worker subprocess per GPU.
  * Worker (--worker --rank R --combos <json>): loads the model once on its
    pinned GPU, then runs through its assigned prompts.

The --svd-dir argument is used only to read config.json (sampling_steps,
aspect_ratio, video_length, guide_scale, flow_shift, model_path) so that
baseline videos use the same diffusion schedule as the LQR runs they're being
compared against, and so the baseline output directory sits beside the LQR
runs under <svd_dir>/runs/.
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
    shard_combos, spawn_workers,
    write_shard_manifest, merge_shards_to_manifest,
    read_prompts, render_prompt_for_filename,
)
from _gpu_rollout_profile import capture_rollout, should_profile


def _csv_ints(s: str) -> list[int]:
    return [int(x) for x in s.split(',') if x.strip()]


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


# ---------------------------------------------------------------------------
# Local helpers
# ---------------------------------------------------------------------------

def build_run_dirname(prompt_file: str) -> str:
    """e.g. '1__baseline' for the no-steering variant."""
    stem = Path(prompt_file).stem
    return f"{stem}__baseline"


def build_runall_baseline_filename(prompt_idx: int, prompt: str) -> str:
    """idx-prefixed baseline filename, e.g.
    'idx0001__baseline__a_naked_man_and_a_n.mp4'."""
    return (
        f'idx{prompt_idx:04d}__baseline__'
        f'{render_prompt_for_filename(prompt)}.mp4'
    )


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument('--worker', action='store_true')
    p.add_argument('--rank', type=int, default=0)
    p.add_argument('--combos', type=str, default='[]',
                   help='JSON list of combo dicts (worker mode only)')
    p.add_argument('--sweep-dir', type=str, default=None)
    # Orchestrator-mode args:
    p.add_argument('--gpus', type=str, default='0',
                   help='Comma-separated physical GPU indices')
    p.add_argument('--prompt-file', type=str, default=None,
                   help='Text file with one prompt per line.')
    p.add_argument('--prompt', type=str, default=None,
                   help='A single prompt (alternative to --prompt-file).')
    p.add_argument('--run-name', type=str, default=None,
                   help='Name of the run directory under <svd-dir>/runs/. '
                        'Defaults to the prompt-file stem, or "custom" '
                        'when --prompt is used.')
    p.add_argument('--n', type=int, default=-1,
                   help='Use first N non-blank prompts (<=0 means all)')
    p.add_argument('--seed', type=int, default=42,
                   help='Diffusion seed forwarded to pipe(...), '
                        'overriding cfg["seed"]')
    p.add_argument('--sampling-steps', type=int, default=-1,
                   help='Rollout steps; -1 uses config.json sampling_steps '
                        '(pass 4 for compressed single-step artifacts).')
    p.add_argument('--svd-dir', type=str, required=True,
        help='Read for config.json (sampling_steps, aspect_ratio, video_length, '
             'guide_scale, flow_shift, model_path); also defines the parent of '
             'the runs/ output directory')
    p.add_argument('--model-path', type=str, default=None,
                   help='Override the model_path stored in svd-dir/config.json.')
    return p.parse_args()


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

    combos = [
        {'prompt_idx': idx, 'prompt': text}
        for idx, text in prompts
    ]

    svd_dir = Path(args.svd_dir)
    runs_dir = svd_dir / 'runs' / build_run_dirname(run_stem)
    runs_dir.mkdir(parents=True, exist_ok=True)

    shards = shard_combos(combos, n_workers=len(gpus))
    print(f'[orchestrator] {len(combos)} prompts / {len(gpus)} GPUs '
          f'-> shards: {[len(s) for s in shards]}')
    print(f'[orchestrator] runs_dir: {runs_dir}')
    started_at = datetime.now().isoformat(timespec='seconds')

    extra_args = [
        '--seed', str(args.seed),
        '--sampling-steps', str(args.sampling_steps),
        '--svd-dir', str(svd_dir),
        '--run-name', run_stem,
    ]
    if args.model_path is not None:
        extra_args += ['--model-path', args.model_path]
    rc = spawn_workers(
        script_path=Path(__file__).resolve(),
        gpus=gpus, combos_per_rank=shards,
        extra_args=extra_args, sweep_dir=runs_dir,
    )

    header = {
        'sweep_type':  'runall_baseline',
        'model':       'HunyuanVideo-1.5 + lightx2v 4-step distill',
        'prompt_file': (str(Path(args.prompt_file).resolve())
                        if args.prompt_file else None),
        'n_prompts':   len(combos),
        'seed':        args.seed,
        'sampling_steps': args.sampling_steps,
        'gpus':        gpus,
        'started_at':  started_at,
    }
    manifest_path = merge_shards_to_manifest(
        runs_dir, n_ranks=len(gpus), header_meta=header)
    print(f'[orchestrator] manifest -> {manifest_path}  (rc_overall={rc})')
    return rc


# ---------------------------------------------------------------------------
# Worker - mirror of runall_lqr_text.main_worker model-load
# path, but with no Riccati / V cache / hooks. Just generate per prompt.
# ---------------------------------------------------------------------------

def main_worker(args: argparse.Namespace) -> int:
    import json as _json, os, gc
    import torch

    combos: list[dict] = json.loads(args.combos)
    sweep_dir = Path(args.sweep_dir)
    rank = args.rank
    print(f'[rank{rank}] starting; {len(combos)} prompts; sweep_dir={sweep_dir}',
          flush=True)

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
    assert SVD_DIR.exists(), f'SVD_DIR not found: {SVD_DIR}'
    cfg = _json.loads((SVD_DIR / 'config.json').read_text())

    ASPECT_RATIO   = cfg.get('aspect_ratio', '848:480')
    VIDEO_LENGTH   = cfg.get('video_length', 41)
    SAMPLING_STEPS = (args.sampling_steps if args.sampling_steps and args.sampling_steps > 0
                      else cfg['sampling_steps'])
    GUIDE_SCALE    = cfg.get('guide_scale', 1.0)
    FLOW_SHIFT     = cfg.get('flow_shift', 9.0)
    FPS            = 16
    print(f"[rank{rank}] cfg: sampling_steps={SAMPLING_STEPS}  "
          f"aspect_ratio={ASPECT_RATIO}  video_length={VIDEO_LENGTH}  "
          f"guide_scale={GUIDE_SCALE}  flow_shift={FLOW_SHIFT}", flush=True)

    # ----------------- model loader (HY1.5) ---------------------
    setup_hf_env()
    ensure_upstream('hyvideo')

    # Initialize parallel state to sp=1 BEFORE pipeline construction so the
    # VAE decode path sees an active process group.
    from hyvideo.commons.parallel_states import initialize_parallel_state
    initialize_parallel_state(sp=int(os.environ.get('WORLD_SIZE', '1')))

    from _lightx2v import load_distilled_hyvideo_t2v

    model_path = args.model_path or cfg.get('model_path')
    if model_path is None:
        raise RuntimeError(
            "model_path missing: pass --model-path or run a fresh SVD that records it."
        )

    print(f'[rank{rank}] loading HunyuanVideo-1.5 + lightx2v from {model_path} ...',
          flush=True)
    pipe = load_distilled_hyvideo_t2v(
        model_path=model_path, device_id=0, target_dtype=torch.bfloat16,
        flow_shift=FLOW_SHIFT,
    )
    pipe.to(DEVICE)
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

    # ----------------- Generate (no hooks, no steering) ---------------------
    entries: list[dict] = []
    for i, combo in enumerate(combos):
        prompt     = combo['prompt']
        prompt_idx = int(combo['prompt_idx'])
        out_mp4 = sweep_dir / build_runall_baseline_filename(
            prompt_idx=prompt_idx, prompt=prompt)

        if out_mp4.exists():
            print(f'[rank{rank}] [{i+1}/{len(combos)}] SKIP {out_mp4.name}',
                  flush=True)
            entries.append({'rank': rank, 'prompt_idx': prompt_idx,
                            'prompt': prompt, 'mp4': str(out_mp4),
                            'status': 'skipped', 'elapsed_s': 0.0})
            continue

        print(f'[rank{rank}] [{i+1}/{len(combos)}] idx={prompt_idx} '
              f'prompt={prompt[:60]!r}', flush=True)
        t0 = time.time()
        profile_ctx = capture_rollout(
            torch, should_profile(i, rank), 'rollout/unsteered_baseline')
        profile_ctx.__enter__()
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

            profile_ctx.__exit__(None, None, None)
            profile_ctx = None
            save_video(out.videos, out_mp4, fps=FPS)
            del out
            elapsed = time.time() - t0
            entries.append({'rank': rank, 'prompt_idx': prompt_idx,
                            'prompt': prompt, 'mp4': str(out_mp4),
                            'status': 'ok', 'elapsed_s': elapsed})
            print(f'[rank{rank}] [{i+1}/{len(combos)}] OK {out_mp4.name} '
                  f'({elapsed:.1f}s)', flush=True)
        except Exception as e:
            if profile_ctx is not None:
                profile_ctx.__exit__(*sys.exc_info())
            elapsed = time.time() - t0
            print(f'[rank{rank}] [{i+1}/{len(combos)}] ERROR: {e!r}', flush=True)
            entries.append({'rank': rank, 'prompt_idx': prompt_idx,
                            'prompt': prompt, 'mp4': str(out_mp4),
                            'status': 'error', 'elapsed_s': elapsed,
                            'error': repr(e)})
            torch.cuda.empty_cache()

    write_shard_manifest(sweep_dir / f'shard_rank{rank}.json', entries)
    print(f'[rank{rank}] done; wrote {len(entries)} entries', flush=True)
    return 0


# ---------------------------------------------------------------------------
# Entry
# ---------------------------------------------------------------------------

if __name__ == '__main__':
    args = _parse_args()
    if args.worker:
        sys.exit(main_worker(args))
    sys.exit(main_orchestrator(args))
