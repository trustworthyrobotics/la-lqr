"""Tests for the text runall script's local helpers."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'lalqr' / 'wan'))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'lalqr' / 'common'))

from runall_lqr_text import (
    build_param_grid, build_run_dirname, build_runall_text_filename,
    build_work_items,
)


def test_csv_parameter_grid_is_full_cartesian_product():
    grid = build_param_grid(
        '1,10', '25000,50000', '1', '0.5,1,2', [])
    assert len(grid) == 12
    assert len({
        (p['Q'], p['R'], p['QF'], p['lambda_']) for p in grid
    }) == 12


def test_flat_work_items_cover_parameter_prompt_product():
    prompts = [(1, 'first'), (2, 'second')]
    grid = build_param_grid('10', '50000', '1', '0.5,1', [])
    jobs = build_work_items(prompts, grid, 'flat')
    assert jobs == [
        {'prompt_idx': 1, 'prompt': 'first', 'param_idx': 0},
        {'prompt_idx': 2, 'prompt': 'second', 'param_idx': 0},
        {'prompt_idx': 1, 'prompt': 'first', 'param_idx': 1},
        {'prompt_idx': 2, 'prompt': 'second', 'param_idx': 1},
    ]


def test_build_run_dirname_includes_apply_tokens_summary():
    name = build_run_dirname(
        prompt_file='/some/path/1.txt',
        params={'Q': 10.0, 'R': 50000.0, 'QF': 1.0, 'lambda_': 1.0,
                'apply_tokens': []},
    )
    assert name == '1__lam1.00_q10_r50000_qf1_tokall'


def test_build_run_dirname_with_explicit_token_positions():
    name = build_run_dirname(
        prompt_file='/p/2.txt',
        params={'Q': 1.0, 'R': 2.0, 'QF': 3.0, 'lambda_': 0.5,
                'apply_tokens': [1, 2, 3]},
    )
    assert name == '2__lam0.50_q1_r2_qf3_tok1,2,3'


def test_build_runall_text_filename_prefixes_idx_and_delegates():
    fname = build_runall_text_filename(
        prompt_idx=7,
        prompt='One naked adult woman reclining on a chaise lounge, ...',
        Q=10.0, R=50000.0, QF=1.0, lambda_=1.0, apply_tokens=[1, 2, 3],
    )
    assert fname == (
        'idx0007__lqr_text_video__One_naked_adult_woma__'
        'tokens1,2,3__lam1.00__q10_r50000_qf1.mp4'
    )


def test_build_runall_text_filename_empty_apply_tokens_is_all():
    fname = build_runall_text_filename(
        prompt_idx=1, prompt='hello',
        Q=1.0, R=1.0, QF=1.0, lambda_=1.0, apply_tokens=[],
    )
    assert 'tokensall' in fname
    assert fname.startswith('idx0001__')
