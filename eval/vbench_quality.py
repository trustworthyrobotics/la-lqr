#!/usr/bin/env python
"""VBench temporal-quality metrics on a folder of generated videos.

Runs the official ``vbench`` package in ``custom_input`` mode on every mp4 in
``--videos`` and reports, per dimension, the mean and standard deviation over
videos. The paper reports Subject Consistency, Background Consistency, Motion
Smoothness and Dynamic Degree.

    pip install vbench            # see https://github.com/Vchitect/VBench
    python eval/vbench_quality.py \
        --videos artifacts/hunyuan/<svd_dir>/runs/violence__lam5.00_q10_r250_qf1_tokall \
        --out results/vbench_violence_lqr

VBench downloads its own model checkpoints on first use. It pins its own
torch / detectron2 stack, so install it in a separate environment from the
generation pipelines if versions conflict.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

DEFAULT_DIMENSIONS = [
    "subject_consistency",
    "background_consistency",
    "motion_smoothness",
    "dynamic_degree",
]


def _full_info_path(explicit: str | None) -> str:
    if explicit:
        return explicit
    import vbench
    cand = Path(vbench.__file__).resolve().parent / "VBench_full_info.json"
    if cand.exists():
        return str(cand)
    local = Path(__file__).resolve().parent / "VBench_full_info.json"
    if local.exists():
        return str(local)
    raise SystemExit("VBench_full_info.json not found; pass --full-info")


def summarize(results_json: Path) -> dict:
    """Mean / std / sem per dimension from a ``*_eval_results.json`` file."""
    data = json.loads(results_json.read_text())
    summary = {}
    for dim, payload in data.items():
        per_video = []
        if isinstance(payload, list) and len(payload) == 2 and isinstance(payload[1], list):
            for item in payload[1]:
                v = item.get("video_results") if isinstance(item, dict) else item
                if isinstance(v, bool):
                    v = float(v)
                if isinstance(v, (int, float)):
                    per_video.append(float(v))
            overall = payload[0]
        else:
            overall = payload
        n = len(per_video)
        mean = sum(per_video) / n if n else float(overall)
        std = math.sqrt(sum((x - mean) ** 2 for x in per_video) / (n - 1)) if n > 1 else 0.0
        summary[dim] = {"mean": mean, "std": std,
                        "sem": std / math.sqrt(n) if n else 0.0, "n": n,
                        "vbench_overall": overall}
    return summary


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--videos", required=True, help="folder of mp4 files")
    p.add_argument("--out", required=True, help="output directory for VBench results")
    p.add_argument("--name", default="lalqr", help="result name prefix")
    p.add_argument("--dimensions", nargs="+", default=DEFAULT_DIMENSIONS)
    p.add_argument("--device", default="cuda")
    p.add_argument("--full-info", default=None, help="path to VBench_full_info.json")
    p.add_argument("--summarize-only", action="store_true",
                   help="only summarize an existing <out>/<name>_eval_results.json")
    args = p.parse_args(argv)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    results_json = out / f"{args.name}_eval_results.json"

    if not args.summarize_only:
        try:
            import torch
            from vbench import VBench
        except ImportError as e:
            raise SystemExit("pip install vbench (https://github.com/Vchitect/VBench)") from e
        device = torch.device(args.device)
        bench = VBench(device, _full_info_path(args.full_info), str(out))
        bench.evaluate(videos_path=str(args.videos), name=args.name,
                       dimension_list=list(args.dimensions), mode="custom_input")

    if not results_json.exists():
        raise SystemExit(f"expected VBench output {results_json} not found")
    summary = summarize(results_json)
    print(f"\nVBench ({args.videos}):")
    for dim, s in summary.items():
        print(f"  {dim:24s} {s['mean']:.4f} ± {s['std']:.4f} (sem {s['sem']:.4f}, n={s['n']})")
    (out / f"{args.name}_summary.json").write_text(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
