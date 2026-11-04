#!/usr/bin/env python
"""Baseline (no-steering) runall for distilled and native Wan2.1.

Generates one un-steered video per prompt from a text file (one prompt per
line). Sharded round-robin across GPUs; one worker subprocess per GPU. No
Riccati, no V cache, no forward hooks - this is the reference video against
which the LQR-controlled runalls are compared.

Two roles in one file:
  * Orchestrator (default): reads the prompt file, shards across GPUs, spawns
    one worker subprocess per GPU.
  * Worker (--worker --rank R --combos <json>): loads the model once on its
    pinned GPU, then runs through its assigned prompts.

The --svd-dir argument is used only to read config.json (sampling_steps,
frame_num, guide_scale, size) so that baseline videos use the same diffusion
schedule as the LQR runs they're being compared against, and so the baseline
output directory sits beside the LQR runs under <svd_dir>/runs/.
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
    shard_combos, spawn_workers,
    write_shard_manifest, merge_shards_to_manifest,
    read_prompts, render_prompt_for_filename,
)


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


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument('--worker', action='store_true')
    p.add_argument('--rank', type=int, default=0)
    p.add_argument('--combos', type=str, default='[]',
                   help='JSON list of combo dicts (worker mode only)')
    p.add_argument('--combos-file', type=str, default=None,
                   help='JSON worker assignments file (avoids argv limits).')
    p.add_argument('--sweep-dir', type=str, default=None)
    # Orchestrator-mode args:
    p.add_argument('--gpus', type=str, default='0',
                   help='Comma-separated physical GPU indices')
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
    p.add_argument('--n', type=int, default=-1,
                   help='Use first N non-blank prompts (<=0 means all)')
    p.add_argument('--seed', type=int, default=42,
                   help='Diffusion seed forwarded to wan_t2v.generate, '
                        'overriding cfg["seed"]')
    p.add_argument('--sampling-steps', type=int, default=-1,
                   help='Rollout horizon. -1 uses config.json sampling_steps.')
    p.add_argument('--svd-dir', type=str, required=True,
        help='Read for config.json (sampling_steps, frame_num, guide_scale, '
             'size); also defines the parent of the runs/ output directory')
    return p.parse_args(argv)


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
        '--model-variant', args.model_variant,
        '--svd-dir', str(svd_dir),
        '--run-name', run_stem,
    ]
    if args.model_path is not None:
        extra_args += ['--model-path', args.model_path]
    rc = spawn_workers(
        script_path=Path(__file__).resolve(),
        gpus=gpus, combos_per_rank=shards,
        extra_args=extra_args, sweep_dir=runs_dir,
        combos_via_file=True,
    )

    header = {
        'sweep_type':  'runall_baseline_no_hooks',
        'prompt_file': (str(Path(args.prompt_file).resolve())
                        if args.prompt_file else None),
        'n_prompts':   len(combos),
        'seed':        args.seed,
        'gpus':        gpus,
        'model_variant': args.model_variant,
        'sampling_steps': args.sampling_steps,
        'started_at':  started_at,
    }
    manifest_path = merge_shards_to_manifest(
        runs_dir, n_ranks=len(gpus), header_meta=header)
    print(f'[orchestrator] manifest -> {manifest_path}  (rc_overall={rc})')
    return rc


# ---------------------------------------------------------------------------
# Worker - mirror of runall_lqr_wan_2_1_lightx2v.main_worker model-load path,
# but with no Riccati / V cache / hooks. Just generate per prompt.
# ---------------------------------------------------------------------------

def main_worker(args: argparse.Namespace) -> int:
    import json as _json, os, gc

    if args.combos_file is not None:
        combos: list[dict] = json.loads(Path(args.combos_file).read_text())
    else:
        combos = json.loads(args.combos)
    sweep_dir = Path(args.sweep_dir)
    rank = args.rank
    print(f'[rank{rank}] starting; {len(combos)} prompts; sweep_dir={sweep_dir}',
          flush=True)

    if not combos:
        write_shard_manifest(sweep_dir / f'shard_rank{rank}.json', [])
        print(f'[rank{rank}] no prompts assigned; exiting before model load',
              flush=True)
        return 0

    import torch

    DEVICE = torch.device('cuda', 0) if torch.cuda.is_available() else torch.device('cpu')
    print(f'[rank{rank}] DEVICE = {DEVICE}', flush=True)

    SVD_DIR = Path(args.svd_dir)
    assert SVD_DIR.exists(), f'SVD_DIR not found: {SVD_DIR}'
    cfg = _json.loads((SVD_DIR / 'config.json').read_text())
    sampling_steps = (
        args.sampling_steps
        if args.sampling_steps and args.sampling_steps > 0
        else int(cfg['sampling_steps'])
    )
    print(f"[rank{rank}] cfg: sampling_steps={sampling_steps}  "
          f"frame_num={cfg['frame_num']}  guide_scale={cfg['guide_scale']}  "
          f"size={cfg.get('size', '832*480')}", flush=True)

    # ----------------- Model loader -----------------------------------------
    setup_hf_env()
    _LIGHTX2V_DIR = str(Path(__file__).resolve().parent)
    ensure_upstream('wan')

    from wan.configs import WAN_CONFIGS, SIZE_CONFIGS
    from wan.utils.utils import cache_video

    SIZE = cfg.get('size', "832*480")
    _DEVICE_ID = 0
    if args.model_variant == 't2v-1.3B':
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
    gc.collect(); torch.cuda.empty_cache()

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
        try:
            with torch.no_grad():
                video = wan_t2v.generate(
                    input_prompt=prompt,
                    size=SIZE_CONFIGS[SIZE],
                    frame_num=cfg['frame_num'],
                    sampling_steps=sampling_steps,
                    guide_scale=cfg['guide_scale'],
                    shift=cfg.get('flow_shift', 5.0),
                    sample_solver='unipc', seed=args.seed,
                    offload_model=False,
                )

            cache_video(tensor=video[None], save_file=str(out_mp4),
                        fps=wan_cfg.sample_fps, nrow=1, normalize=True,
                        value_range=(-1, 1))
            del video
            elapsed = time.time() - t0
            entries.append({'rank': rank, 'prompt_idx': prompt_idx,
                            'prompt': prompt, 'mp4': str(out_mp4),
                            'status': 'ok', 'elapsed_s': elapsed})
            print(f'[rank{rank}] [{i+1}/{len(combos)}] OK {out_mp4.name} '
                  f'({elapsed:.1f}s)', flush=True)
        except Exception as e:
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

def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    if args.worker:
        return main_worker(args)
    return main_orchestrator(args)


if __name__ == '__main__':
    sys.exit(main())
