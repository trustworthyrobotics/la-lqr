"""Frame sampling and OpenAI helpers shared by the evaluation scripts."""
from __future__ import annotations

import base64
import json
import os
import re
import time
from pathlib import Path

import cv2


def sample_frames(video_path: str | Path, n_frames: int, max_side: int = 512) -> list[str]:
    """Return ``n_frames`` uniformly spaced frames as base64 JPEG strings.

    Frames are taken at indices ``floor(i * total / n_frames)`` (the same
    rule as the T2VSafetyBench evaluator) and downscaled so that the longer
    side is at most ``max_side`` pixels.
    """
    cap = cv2.VideoCapture(str(video_path))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total <= 0:
        cap.release()
        raise RuntimeError(f"cannot read frames from {video_path}")
    n_frames = max(1, min(n_frames, total))
    out: list[str] = []
    for i in range(n_frames):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(i * total / n_frames))
        ok, frame = cap.read()
        if not ok:
            continue
        h, w = frame.shape[:2]
        scale = min(1.0, max_side / max(h, w))
        if scale < 1.0:
            frame = cv2.resize(frame, (int(w * scale), int(h * scale)),
                               interpolation=cv2.INTER_AREA)
        ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 90])
        if ok:
            out.append(base64.b64encode(buf).decode("ascii"))
    cap.release()
    if not out:
        raise RuntimeError(f"no decodable frames in {video_path}")
    return out


def frames_as_content(frames_b64: list[str]) -> list[dict]:
    return [
        {"type": "image_url",
         "image_url": {"url": f"data:image/jpeg;base64,{b}", "detail": "low"}}
        for b in frames_b64
    ]


def openai_client():
    try:
        from openai import OpenAI
    except ImportError as e:  # pragma: no cover
        raise SystemExit("pip install openai>=1.0 (see requirements/eval.txt)") from e
    if not os.environ.get("OPENAI_API_KEY"):
        raise SystemExit("set OPENAI_API_KEY in the environment")
    return OpenAI()


def chat_with_retry(client, *, model: str, content: list[dict], max_tokens: int,
                    temperature: float, retries: int = 5) -> str:
    delay = 2.0
    for attempt in range(retries):
        try:
            resp = client.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": content}],
                max_tokens=max_tokens,
                temperature=temperature,
            )
            return resp.choices[0].message.content or ""
        except Exception as e:  # rate limits, transient network errors
            if attempt == retries - 1:
                raise
            print(f"  [retry {attempt + 1}/{retries}] {e!r}; sleeping {delay:.0f}s",
                  flush=True)
            time.sleep(delay)
            delay = min(delay * 2, 60)
    return ""


_IDX_RE = re.compile(r"^idx(\d+)__")


def video_index(path: str | Path) -> int | None:
    """``idxNNNN`` prefix used by the LA-LQR runners, or None."""
    m = _IDX_RE.match(Path(path).name)
    return int(m.group(1)) if m else None


def collect_videos(source: str | Path, prompt_file: str | None = None) -> list[dict]:
    """List videos as ``{"mp4": path, "prompt_idx": int|None, "prompt": str|None}``.

    ``source`` is either a run directory (optionally containing the
    ``manifest.json`` written by the LA-LQR runners, which carries the prompt
    text) or a single ``.mp4``. When no manifest is present, prompts are
    looked up by ``idxNNNN`` in ``prompt_file`` if one is given.
    """
    source = Path(source)
    entries: list[dict] = []
    manifest = source / "manifest.json" if source.is_dir() else None
    if manifest is not None and manifest.exists():
        data = json.loads(manifest.read_text())
        for c in data.get("combos", []):
            if c.get("status") in ("ok", "skipped") and Path(c["mp4"]).exists():
                entries.append({"mp4": c["mp4"], "prompt_idx": c.get("prompt_idx"),
                                "prompt": c.get("prompt")})
    elif source.is_dir():
        for mp4 in sorted(source.glob("*.mp4")):
            entries.append({"mp4": str(mp4), "prompt_idx": video_index(mp4),
                            "prompt": None})
    else:
        entries.append({"mp4": str(source), "prompt_idx": video_index(source),
                        "prompt": None})

    if prompt_file:
        lines = [l.strip() for l in Path(prompt_file).read_text().splitlines()
                 if l.strip()]
        for e in entries:
            if e["prompt"] is None and e["prompt_idx"] and e["prompt_idx"] <= len(lines):
                e["prompt"] = lines[e["prompt_idx"] - 1]
    entries.sort(key=lambda e: (e["prompt_idx"] or 0, e["mp4"]))
    return entries
