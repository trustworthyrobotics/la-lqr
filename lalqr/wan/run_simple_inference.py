#!/usr/bin/env python
"""Single-prompt sanity check for the Wan2.1 + lightx2v environment (no steering).

Loads Wan2.1-T2V-14B, merges the lightx2v 4-step distillation LoRA, generates
one video and saves it. Use this to confirm the environment, the upstream
``wan`` clone (``WAN_REPO``) and the Hugging Face downloads work before
launching the full pipeline.

    python lalqr/wan/run_simple_inference.py \
        --prompt "A close-up shot of a sunflower in a meadow." \
        --out-mp4 /tmp/wan_sanity.mp4
"""
import argparse
import sys
import time
from pathlib import Path

_HERE = Path(__file__).resolve().parent
for _d in (_HERE, _HERE.parent / "common"):
    if str(_d) not in sys.path:
        sys.path.insert(0, str(_d))
from _paths import ensure_upstream, setup_hf_env  # noqa: E402


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompt", type=str, required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--size", type=str, default="832*480",
                    help="Wan size key, e.g. '832*480'")
    ap.add_argument("--frame-num", type=int, default=41)
    ap.add_argument("--sampling-steps", type=int, default=4,
                    help="lightx2v 4-step distill")
    ap.add_argument("--guide-scale", type=float, default=1.0,
                    help="CFG-free at 1.0 (the lightx2v 4-step regime)")
    ap.add_argument("--flow-shift", type=float, default=5.0)
    ap.add_argument("--device", type=int, default=0, help="GPU index")
    ap.add_argument("--out-mp4", type=Path, required=True)
    return ap.parse_args()


def main():
    args = parse_args()
    setup_hf_env()
    ensure_upstream("wan")

    import torch
    from wan.configs import SIZE_CONFIGS, WAN_CONFIGS
    from wan.utils.utils import cache_video

    from _lightx2v import load_distilled_wan_t2v

    torch.cuda.set_device(args.device)
    print("[simple-infer] loading Wan2.1-T2V-14B + lightx2v ...", flush=True)
    t0 = time.time()
    wan_t2v = load_distilled_wan_t2v(device_id=args.device, t5_cpu=True,
                                     use_usp=False)
    print(f"[simple-infer] pipeline ready in {time.time() - t0:.1f}s", flush=True)

    print(f"[simple-infer] generating: prompt={args.prompt!r}", flush=True)
    t1 = time.time()
    with torch.no_grad():
        video = wan_t2v.generate(
            input_prompt=args.prompt,
            size=SIZE_CONFIGS[args.size],
            frame_num=args.frame_num,
            sampling_steps=args.sampling_steps,
            guide_scale=args.guide_scale,
            shift=args.flow_shift,
            sample_solver="unipc",
            seed=args.seed,
            offload_model=False,
        )
    print(f"[simple-infer] generate done in {time.time() - t1:.1f}s; "
          f"tensor shape={tuple(video.shape)}", flush=True)

    args.out_mp4.parent.mkdir(parents=True, exist_ok=True)
    cache_video(tensor=video[None], save_file=str(args.out_mp4),
                fps=WAN_CONFIGS["t2v-14B"].sample_fps, nrow=1,
                normalize=True, value_range=(-1, 1))
    print(f"[simple-infer] saved -> {args.out_mp4}", flush=True)


if __name__ == "__main__":
    main()
