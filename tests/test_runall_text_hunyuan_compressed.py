"""Tests for the compressed Hunyuan runner's grid, sharding and naming helpers."""
import importlib.util
import json
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_ROOT / 'lalqr' / 'common'))
_RUNNER = _ROOT / 'lalqr' / 'hunyuan' / 'compressed' / 'runall_lqr_text.py'
_spec = importlib.util.spec_from_file_location('runall_hunyuan_compressed', _RUNNER)
_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_mod)


def test_flat_work_items_expand_config_prompt_cartesian_product():
    prompts = [(1, 'first'), (2, 'second')]
    params = [{'Q': 1}, {'Q': 10}, {'Q': 100}]
    assert _mod.build_work_items(prompts, params, 'flat') == [
        {'param_idx': 0, 'prompt_idx': 1, 'prompt': 'first'},
        {'param_idx': 0, 'prompt_idx': 2, 'prompt': 'second'},
        {'param_idx': 1, 'prompt_idx': 1, 'prompt': 'first'},
        {'param_idx': 1, 'prompt_idx': 2, 'prompt': 'second'},
        {'param_idx': 2, 'prompt_idx': 1, 'prompt': 'first'},
        {'param_idx': 2, 'prompt_idx': 2, 'prompt': 'second'},
    ]


def test_flat_one_prompt_uses_every_worker():
    items = _mod.build_work_items([(1, 'only prompt')], [{'Q': i} for i in range(81)], 'flat')
    shards = _mod.shard_combos(items, n_workers=8)
    assert [len(s) for s in shards] == [11, 10, 10, 10, 10, 10, 10, 10]
    assert {item['param_idx'] for s in shards for item in s} == set(range(81))


def test_prompt_sharding_remains_available():
    assert _mod.build_work_items([(1, 'a'), (2, 'b')], [{'Q': 1}, {'Q': 10}], 'prompt') == [
        {'prompt_idx': 1, 'prompt': 'a'}, {'prompt_idx': 2, 'prompt': 'b'}]


def test_param_configs_file_overrides_cartesian_grid(tmp_path):
    cfg = tmp_path / 'grid.json'
    cfg.write_text(json.dumps([{'Q': 10, 'R': 250, 'QF': 1, 'lambda': 5},
                               {'Q': 1, 'R': 25, 'QF': 0.1, 'lambda': 1}]))
    grid = _mod.build_param_grid('10', '75000', '1', '1', [], str(cfg))
    assert [(p['Q'], p['R'], p['QF'], p['lambda_']) for p in grid] == [
        (10.0, 250.0, 1.0, 5.0), (1.0, 25.0, 0.1, 1.0)]
    assert all(p['apply_tokens'] == [] for p in grid)


def test_run_dirname_matches_per_timestep_runner():
    params = {'Q': 10.0, 'R': 250.0, 'QF': 1.0, 'lambda_': 5.0, 'apply_tokens': []}
    assert _mod.build_run_dirname('violence', params) == 'violence__lam5.00_q10_r250_qf1_tokall'
