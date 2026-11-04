#!/usr/bin/env python
"""Simple HunyuanVideo-1.5 + lightx2v 4-step distill inference (no steering).

Single-prompt sanity check for the HunyuanVideo-1.5 environment. Loads the pipeline via `_lightx2v.load_distilled_hyvideo_t2v`, runs one
generate, saves an MP4. No SVD / Jacobians / hooks involved.

Typical use:
    python run_simple_inference.py \
        --prompt "A close-up shot of a sunflower in a meadow." \
        --width 848 --height 480 --video-length 41

or via the shell driver:
    bash run_simple_inference.sh
"""
import argparse
import os
import sys
import time
from pathlib import Path

import torch


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompt", type=str, required=True)
    ap.add_argument("--negative-prompt", type=str, default="")
    ap.add_argument("--seed", type=int, default=42)

    ap.add_argument("--width", type=int, default=848,
                    help="target width in px (snaps to closest 480p bucket)")
    ap.add_argument("--height", type=int, default=480)
    ap.add_argument("--video-length", type=int, default=41)
    ap.add_argument("--sampling-steps", type=int, default=4,
                    help="lightx2v 4-step distill")
    ap.add_argument("--guide-scale", type=float, default=1.0,
                    help="CFG-free at 1.0 (the lightx2v 4-step regime)")
    ap.add_argument("--flow-shift", type=float, default=9.0)

    ap.add_argument("--model-path", type=Path, required=True,
                    help="local /path/to/HunyuanVideo-1.5/ assembled per "
                         "checkpoints-download.md (see README)")
    ap.add_argument("--device", type=int, default=0,
                    help="GPU index")
    ap.add_argument("--out-mp4", type=Path, required=True,
                    help="output mp4 path")
    ap.add_argument("--fps", type=int, default=16)
    return ap.parse_args()


def save_video(video, path, fps=16):
    """Mirror of HunyuanVideo-1.5/generate.py:save_video. Pipeline-default
    output_type='pt' returns a (B, C, F, H, W) float tensor in [0, 1]."""
    import einops
    import imageio
    if video.ndim == 5:
        assert video.shape[0] == 1, f"expected batch dim of 1, got {video.shape[0]}"
        video = video[0]
    vid = (video * 255).clamp(0, 255).to(torch.uint8)
    vid = einops.rearrange(vid, "c f h w -> f h w c").cpu().numpy()
    imageio.mimwrite(str(path), vid, fps=fps)


def main():
    args = parse_args()

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
    from _paths import ensure_upstream, setup_hf_env
    setup_hf_env()
    ensure_upstream("hyvideo")
    # Initialize HY1.5's parallel state to sp=1 BEFORE pipeline construction,
    # matching generate.py. Without this, the VAE's
    # tile_parallel_spatial_tiled_decode dispatches via a stale parallel state
    # and tries dist.all_gather on an uninitialized NCCL group at decode time.
    from hyvideo.commons.parallel_states import initialize_parallel_state
    initialize_parallel_state(sp=int(os.environ.get("WORLD_SIZE", "1")))

    from _lightx2v import load_distilled_hyvideo_t2v

    device = torch.device("cuda", args.device)
    torch.cuda.set_device(args.device)

    print(f"[simple-infer] loading pipeline from {args.model_path} ...", flush=True)
    t0 = time.time()
    pipe = load_distilled_hyvideo_t2v(
        model_path=args.model_path,
        device_id=args.device, target_dtype=torch.bfloat16,
        flow_shift=args.flow_shift,
    )
    pipe.to(device)
    print(f"[simple-infer] pipeline ready in {time.time()-t0:.1f}s", flush=True)

    aspect_ratio = f"{args.width}:{args.height}"
    print(f"[simple-infer] generating: prompt={args.prompt!r}", flush=True)
    print(f"  aspect_ratio={aspect_ratio}  video_length={args.video_length}  "
          f"steps={args.sampling_steps}  guide_scale={args.guide_scale}  "
          f"flow_shift={args.flow_shift}  seed={args.seed}", flush=True)

    t1 = time.time()
    with torch.no_grad():
        out = pipe(
            prompt=args.prompt,
            negative_prompt=args.negative_prompt,
            aspect_ratio=aspect_ratio,
            video_length=args.video_length,
            num_inference_steps=args.sampling_steps,
            guidance_scale=args.guide_scale,
            flow_shift=args.flow_shift,
            seed=args.seed,
            prompt_rewrite=False,
            enable_sr=False,
            # The reference pipeline defaults to True even at world_size=1, which
            # routes VAE decode through `tile_parallel_spatial_tiled_decode` and
            # triggers a NCCL all_gather on an uninitialized process group.
            enable_vae_tile_parallelism=False,
            output_type="pt",
            return_dict=True,
        )
    elapsed = time.time() - t1
    video = out.videos
    print(f"[simple-infer] generate done in {elapsed:.1f}s; "
          f"video tensor shape={tuple(video.shape)} dtype={video.dtype}", flush=True)

    args.out_mp4.parent.mkdir(parents=True, exist_ok=True)
    save_video(video, args.out_mp4, fps=args.fps)
    print(f"[simple-infer] saved -> {args.out_mp4} "
          f"({args.out_mp4.stat().st_size/1e6:.2f} MB)", flush=True)


if __name__ == "__main__":
    main()
