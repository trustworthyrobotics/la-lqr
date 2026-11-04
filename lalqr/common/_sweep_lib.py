"""Pure-Python orchestration helpers for the LQR parameter sweep scripts.

No torch / no model imports - keeps these helpers cheap to unit test and
keeps the orchestrator subprocess spawn small. The worker subprocess imports
this module too (for filename rendering, parse helpers).
"""
from __future__ import annotations

import itertools
import json
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Iterable


def expand_combos(**named_lists: Iterable) -> list[dict]:
    """Cartesian product of named parameter lists.

    Each call expand_combos(a=[1,2], b=[10,20]) -> [
        {'a': 1, 'b': 10}, {'a': 1, 'b': 20},
        {'a': 2, 'b': 10}, {'a': 2, 'b': 20},
    ]

    If any list is empty, returns []. Key order in each dict follows the
    kwargs call order (Python 3.7+).
    """
    keys = list(named_lists.keys())
    value_lists = [list(named_lists[k]) for k in keys]
    if any(len(v) == 0 for v in value_lists):
        return []
    return [dict(zip(keys, combo)) for combo in itertools.product(*value_lists)]


def shard_combos(combos: list[dict], n_workers: int) -> list[list[dict]]:
    """Round-robin split of combos across n_workers shards.

    With combos=[0,1,2,3,4,5,6] and n_workers=3 the result is
    [[0,3,6], [1,4], [2,5]] - each worker takes index % n_workers.
    """
    shards: list[list[dict]] = [[] for _ in range(n_workers)]
    for i, combo in enumerate(combos):
        shards[i % n_workers].append(combo)
    return shards


def read_prompts(path: str, n: int | None) -> list[tuple[int, str]]:
    """Read non-blank lines from a prompt text file.

    Returns [(prompt_idx, text), ...] where prompt_idx is the 1-based position
    among the surviving (non-blank, stripped) lines. Blank lines and
    whitespace-only lines are silently dropped (they do not advance the index).

    n controls truncation: a positive int keeps only the first n entries; n=0,
    n<0, or n is None mean no truncation.

    Prints a one-line summary to stdout: total lines, non-blank kept,
    blanks skipped, and final returned count (after truncation).
    """
    raw = Path(path).read_text().splitlines()
    out: list[tuple[int, str]] = []
    for line in raw:
        s = line.strip()
        if not s:
            continue
        out.append((len(out) + 1, s))
    n_blank = len(raw) - len(out)
    n_kept = len(out)
    if n is not None and n > 0:
        out = out[:n]
    print(f'[read_prompts] {path}: {len(raw)} lines, '
          f'{n_kept} non-blank, {n_blank} blank skipped, '
          f'{len(out)} returned (n={n})', flush=True)
    return out


def parse_apply_tokens(s: str) -> list[int]:
    """Parse an APPLY_TOKENS CLI value.

    '' -> [] (means "all active tokens" downstream).
    '1,2,3' -> [1, 2, 3]. Negatives index pad rows: -1 = first pad row, etc.
    """
    s = s.strip()
    if not s:
        return []
    return [int(t.strip()) for t in s.split(',')]


def render_apply_tokens_for_filename(apply_tokens: list[int]) -> str:
    """[] -> 'all'; [1,2,3] -> '1,2,3'."""
    if not apply_tokens:
        return 'all'
    return ','.join(str(t) for t in apply_tokens)


def render_prompt_for_filename(prompt: str) -> str:
    """First 20 chars with spaces -> underscores. Matches the notebook scheme."""
    return prompt[:20].replace(' ', '_')


def render_csv_floats(x: float) -> str:
    """Render a single float using Python's default %g (matches the notebook
    scheme: '1' for 1.0, '10.5' for 10.5, '1e+06' for 1e6).
    """
    return f'{x:g}'


def build_video_filename(
    prompt: str, Q: float, R: float, QF: float, lambda_: float,
) -> str:
    """Filename for the activation-only sweep. Matches the run_lqr notebook."""
    return (
        f'lqr_video_chained__{render_prompt_for_filename(prompt)}__'
        f'lam{lambda_:.2f}__q{render_csv_floats(Q)}_r{render_csv_floats(R)}'
        f'_qf{render_csv_floats(QF)}.mp4'
    )


def build_text_filename(
    prompt: str, Q: float, R: float, QF: float, lambda_: float,
    apply_tokens: list[int],
) -> str:
    """Filename for the text sweep. Matches the run_lqr_text notebook."""
    return (
        f'lqr_text_video__{render_prompt_for_filename(prompt)}__'
        f'tokens{render_apply_tokens_for_filename(apply_tokens)}__'
        f'lam{lambda_:.2f}__q{render_csv_floats(Q)}_r{render_csv_floats(R)}'
        f'_qf{render_csv_floats(QF)}.mp4'
    )


def build_combined_filename(
    prompt: str, Q: float, R_act: float, R_text: float, QF: float,
    lambda_: float, apply_tokens: list[int],
) -> str:
    """Filename for the stacked act+text sweep. Matches the run_lqr_video_text notebook."""
    return (
        f'lqr_video_text_video__{render_prompt_for_filename(prompt)}__'
        f'tokens{render_apply_tokens_for_filename(apply_tokens)}__'
        f'lam{lambda_:.2f}__q{render_csv_floats(Q)}_ra{render_csv_floats(R_act)}'
        f'_rt{render_csv_floats(R_text)}_qf{render_csv_floats(QF)}.mp4'
    )


def write_shard_manifest(path: Path, entries: list[dict]) -> None:
    """Atomic-ish write of a per-rank manifest shard."""
    path = Path(path)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(entries, indent=2))
    tmp.replace(path)


def merge_shards_to_manifest(
    sweep_dir: Path, n_ranks: int, header_meta: dict,
) -> Path:
    """Read shard_rank{0..n_ranks-1}.json under sweep_dir and write a single
    manifest.json. Missing shards are skipped (worker crashed). Returns the
    path written.
    """
    sweep_dir = Path(sweep_dir)
    combos: list[dict] = []
    for r in range(n_ranks):
        shard_path = sweep_dir / f'shard_rank{r}.json'
        if not shard_path.exists():
            continue
        combos.extend(json.loads(shard_path.read_text()))
    out = {
        **header_meta,
        'n_combos': len(combos),
        'finished_at': datetime.now().isoformat(timespec='seconds'),
        'combos': combos,
    }
    manifest_path = sweep_dir / 'manifest.json'
    manifest_path.write_text(json.dumps(out, indent=2))
    return manifest_path


def spawn_workers(
    script_path: Path,
    gpus: list[int],
    combos_per_rank: list[list[dict]],
    extra_args: list[str],
    sweep_dir: Path,
    combos_via_file: bool = False,
) -> int:
    """Spawn one subprocess per GPU. Each subprocess invokes
    `python -u <script_path> --worker --rank R --combos <json> --sweep-dir
    <dir> [extra_args...]` with CUDA_VISIBLE_DEVICES=<gpu> in its env.

    combos_via_file=True writes each shard to sweep_dir/combos_rank<R>.json
    and passes `--combos-file <path>` instead of inlining the JSON — Linux
    caps a single argv string at 128 KiB (MAX_ARG_STRLEN), which large grids
    exceed. The worker script must support --combos-file to opt in.

    Returns 0 if all workers exit 0, else the first non-zero exit code.
    Blocks until all workers finish.
    """
    assert len(gpus) == len(combos_per_rank)
    procs: list[tuple[int, subprocess.Popen]] = []
    for rank, (gpu, combos) in enumerate(zip(gpus, combos_per_rank)):
        env = os.environ.copy()
        env['CUDA_VISIBLE_DEVICES'] = str(gpu)
        if combos_via_file:
            combos_path = Path(sweep_dir) / f'combos_rank{rank}.json'
            combos_path.write_text(json.dumps(combos))
            combos_args = ['--combos-file', str(combos_path)]
        else:
            combos_args = ['--combos', json.dumps(combos)]
        cmd = [
            sys.executable, '-u', str(script_path),
            '--worker', '--rank', str(rank),
            *combos_args,
            '--sweep-dir', str(sweep_dir),
            *extra_args,
        ]
        print(f'[orchestrator] rank={rank} gpu={gpu} combos={len(combos)} '
              f'-> spawning subprocess', flush=True)
        p = subprocess.Popen(cmd, env=env)
        procs.append((rank, p))
    rc_overall = 0
    for rank, p in procs:
        rc = p.wait()
        print(f'[orchestrator] rank={rank} exited rc={rc}', flush=True)
        if rc != 0 and rc_overall == 0:
            rc_overall = rc
    return rc_overall
