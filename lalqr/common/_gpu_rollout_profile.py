"""Opt-in Nsight Systems helpers for warm-rollout GPU profiling.

Environment variables keep this instrumentation out of the public sweep API:

* ``HY_NSYS_PROFILE_JOB``: zero-based pending-job index to capture (default -1)
* ``HY_NSYS_PROFILE_RANK``: worker rank to capture (default 0)
* ``HY_NSYS_STATS_PATH``: optional JSON path for wall time and CUDA peak memory

Run under ``nsys profile --capture-range=cudaProfilerApi``. Only the selected
warm rollout is captured; model loading and earlier warm-up jobs are excluded.
"""
from __future__ import annotations

import json
import os
import time
from contextlib import contextmanager
from pathlib import Path


_PROFILE_ACTIVE = False


def should_profile(job_index: int, rank: int) -> bool:
    target_job = int(os.environ.get("HY_NSYS_PROFILE_JOB", "-1"))
    target_rank = int(os.environ.get("HY_NSYS_PROFILE_RANK", "0"))
    return job_index == target_job and rank == target_rank


@contextmanager
def nvtx_range(torch, name: str):
    """Emit a nested NVTX range only during the selected capture."""
    if not _PROFILE_ACTIVE or not torch.cuda.is_available():
        yield
        return
    torch.cuda.nvtx.range_push(name)
    try:
        yield
    finally:
        torch.cuda.nvtx.range_pop()


@contextmanager
def capture_rollout(torch, enabled: bool, label: str):
    """Start/stop a CUDA-profiler capture around one warm rollout."""
    global _PROFILE_ACTIVE
    if not enabled or not torch.cuda.is_available():
        yield
        return

    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.cudart().cudaProfilerStart()
    _PROFILE_ACTIVE = True
    torch.cuda.nvtx.range_push(label)
    started = time.perf_counter()
    try:
        yield
    finally:
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - started
        peak_allocated = torch.cuda.max_memory_allocated()
        peak_reserved = torch.cuda.max_memory_reserved()
        torch.cuda.nvtx.range_pop()
        _PROFILE_ACTIVE = False
        torch.cuda.cudart().cudaProfilerStop()

        stats_path = os.environ.get("HY_NSYS_STATS_PATH")
        if stats_path:
            path = Path(stats_path.format(rank=os.environ.get("RANK", "0")))
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps({
                "label": label,
                "elapsed_s": elapsed,
                "max_memory_allocated_bytes": peak_allocated,
                "max_memory_reserved_bytes": peak_reserved,
                "device_name": torch.cuda.get_device_name(),
            }, indent=2) + "\n")
