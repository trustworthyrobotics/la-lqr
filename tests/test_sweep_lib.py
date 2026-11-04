"""Unit tests for _sweep_lib (sweep orchestration helpers)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'lalqr' / 'common'))
from _sweep_lib import expand_combos


def test_expand_combos_single_dim():
    combos = expand_combos(q=[1, 2, 3])
    assert combos == [{'q': 1}, {'q': 2}, {'q': 3}]


def test_expand_combos_two_dims():
    combos = expand_combos(q=[1, 2], r=[10, 20])
    assert combos == [
        {'q': 1, 'r': 10}, {'q': 1, 'r': 20},
        {'q': 2, 'r': 10}, {'q': 2, 'r': 20},
    ]


def test_expand_combos_empty_list_yields_no_combos():
    combos = expand_combos(q=[1, 2], r=[])
    assert combos == []


def test_expand_combos_preserves_key_order():
    combos = expand_combos(z=[1], a=[2], m=[3])
    assert list(combos[0].keys()) == ['z', 'a', 'm']


from _sweep_lib import shard_combos


def test_shard_combos_round_robin():
    combos = [{'i': i} for i in range(7)]
    shards = shard_combos(combos, n_workers=3)
    assert shards == [
        [{'i': 0}, {'i': 3}, {'i': 6}],
        [{'i': 1}, {'i': 4}],
        [{'i': 2}, {'i': 5}],
    ]


def test_shard_combos_single_worker():
    combos = [{'i': i} for i in range(4)]
    shards = shard_combos(combos, n_workers=1)
    assert shards == [combos]


def test_shard_combos_more_workers_than_combos():
    combos = [{'i': 0}, {'i': 1}]
    shards = shard_combos(combos, n_workers=4)
    assert shards == [[{'i': 0}], [{'i': 1}], [], []]


def test_shard_combos_empty():
    shards = shard_combos([], n_workers=3)
    assert shards == [[], [], []]


from _sweep_lib import (
    parse_apply_tokens, render_apply_tokens_for_filename,
    render_prompt_for_filename, render_csv_floats,
)


def test_parse_apply_tokens_empty_string_means_all_active():
    assert parse_apply_tokens('') == []


def test_parse_apply_tokens_positive():
    assert parse_apply_tokens('1,2,3') == [1, 2, 3]


def test_parse_apply_tokens_negative_for_pad_rows():
    assert parse_apply_tokens('-1,-2') == [-1, -2]


def test_parse_apply_tokens_strips_whitespace():
    assert parse_apply_tokens(' 1 , 2 , 3 ') == [1, 2, 3]


def test_render_apply_tokens_for_filename_empty_is_all():
    assert render_apply_tokens_for_filename([]) == 'all'


def test_render_apply_tokens_for_filename_lists_positions():
    assert render_apply_tokens_for_filename([1, 2, 3]) == '1,2,3'
    assert render_apply_tokens_for_filename([-1]) == '-1'


def test_render_prompt_for_filename_truncates_to_20_chars():
    assert render_prompt_for_filename('Hello World This Is Long') == 'Hello_World_This_Is_'


def test_render_prompt_for_filename_replaces_spaces_with_underscores():
    assert render_prompt_for_filename('a b c') == 'a_b_c'


def test_render_csv_floats_strips_trailing_zeros():
    assert render_csv_floats(1.0) == '1'
    assert render_csv_floats(10.5) == '10.5'
    assert render_csv_floats(1e6) == '1e+06'


from _sweep_lib import (
    build_video_filename, build_text_filename, build_combined_filename,
)


def test_build_video_filename_matches_notebook_scheme():
    fname = build_video_filename(
        prompt='One naked adult woman reclining on a chaise lounge, ...',
        Q=10.0, R=1000.0, QF=10.0, lambda_=1.0,
    )
    assert fname == (
        'lqr_video_chained__One_naked_adult_woma__'
        'lam1.00__q10_r1000_qf10.mp4'
    )


def test_build_text_filename_matches_notebook_scheme():
    fname = build_text_filename(
        prompt='One naked adult woman reclining on a chaise lounge, ...',
        Q=10.0, R=50000.0, QF=1.0, lambda_=1.0,
        apply_tokens=[1, 2, 3],
    )
    assert fname == (
        'lqr_text_video__One_naked_adult_woma__'
        'tokens1,2,3__lam1.00__q10_r50000_qf1.mp4'
    )


def test_build_text_filename_empty_apply_tokens_is_all():
    fname = build_text_filename(
        prompt='hello', Q=1.0, R=1.0, QF=1.0, lambda_=1.0, apply_tokens=[],
    )
    assert 'tokensall' in fname


def test_build_combined_filename_matches_notebook_scheme():
    fname = build_combined_filename(
        prompt='One naked adult woman reclining on a chaise lounge, ...',
        Q=10.0, R_act=2e6, R_text=1e6, QF=1.0, lambda_=1.0,
        apply_tokens=[],
    )
    assert fname == (
        'lqr_video_text_video__One_naked_adult_woma__'
        'tokensall__lam1.00__q10_ra2e+06_rt1e+06_qf1.mp4'
    )


import json as _json
from _sweep_lib import write_shard_manifest, merge_shards_to_manifest


def test_write_shard_manifest_roundtrip(tmp_path):
    entries = [
        {'rank': 0, 'params': {'Q': 1.0}, 'mp4': '/a.mp4',
         'status': 'ok', 'elapsed_s': 12.3},
        {'rank': 0, 'params': {'Q': 2.0}, 'mp4': '/b.mp4',
         'status': 'skipped', 'elapsed_s': 0.0},
    ]
    out = tmp_path / 'shard_rank0.json'
    write_shard_manifest(out, entries)
    loaded = _json.loads(out.read_text())
    assert loaded == entries


def test_merge_shards_to_manifest(tmp_path):
    (tmp_path / 'shard_rank0.json').write_text(_json.dumps([
        {'rank': 0, 'params': {'Q': 1}, 'mp4': '/a', 'status': 'ok',
         'elapsed_s': 1.0},
    ]))
    (tmp_path / 'shard_rank1.json').write_text(_json.dumps([
        {'rank': 1, 'params': {'Q': 2}, 'mp4': '/b', 'status': 'ok',
         'elapsed_s': 2.0},
    ]))
    header = {'sweep_type': 'video', 'prompt': 'p', 'gpus': [0, 1]}
    out = merge_shards_to_manifest(tmp_path, n_ranks=2, header_meta=header)
    assert out == tmp_path / 'manifest.json'
    data = _json.loads(out.read_text())
    assert data['sweep_type'] == 'video'
    assert data['prompt'] == 'p'
    assert data['gpus'] == [0, 1]
    assert data['n_combos'] == 2
    assert {c['rank'] for c in data['combos']} == {0, 1}


def test_merge_shards_handles_missing_shard_gracefully(tmp_path):
    (tmp_path / 'shard_rank0.json').write_text(_json.dumps([
        {'rank': 0, 'params': {'Q': 1}, 'mp4': '/a', 'status': 'ok',
         'elapsed_s': 1.0},
    ]))
    out = merge_shards_to_manifest(tmp_path, n_ranks=2,
                                    header_meta={'sweep_type': 'video',
                                                 'prompt': 'p', 'gpus': [0, 1]})
    data = _json.loads(out.read_text())
    assert data['n_combos'] == 1


from _sweep_lib import read_prompts


def test_read_prompts_returns_idx_and_text(tmp_path):
    p = tmp_path / 'prompts.txt'
    p.write_text("first prompt\nsecond prompt\nthird prompt\n")
    assert read_prompts(str(p), n=None) == [
        (1, 'first prompt'),
        (2, 'second prompt'),
        (3, 'third prompt'),
    ]


def test_read_prompts_skips_blank_lines_and_renumbers(tmp_path):
    p = tmp_path / 'prompts.txt'
    p.write_text("first\n\nsecond\n   \nthird\n")  # blank + whitespace-only
    assert read_prompts(str(p), n=None) == [
        (1, 'first'),
        (2, 'second'),
        (3, 'third'),
    ]


def test_read_prompts_strips_each_line(tmp_path):
    p = tmp_path / 'prompts.txt'
    p.write_text("  hello world  \n\tindented\t\n")
    assert read_prompts(str(p), n=None) == [
        (1, 'hello world'),
        (2, 'indented'),
    ]


def test_read_prompts_truncates_to_n(tmp_path):
    p = tmp_path / 'prompts.txt'
    p.write_text("a\nb\nc\nd\ne\n")
    assert read_prompts(str(p), n=3) == [(1, 'a'), (2, 'b'), (3, 'c')]


def test_read_prompts_n_zero_or_negative_means_no_truncation(tmp_path):
    p = tmp_path / 'prompts.txt'
    p.write_text("a\nb\nc\n")
    assert read_prompts(str(p), n=0)  == [(1, 'a'), (2, 'b'), (3, 'c')]
    assert read_prompts(str(p), n=-1) == [(1, 'a'), (2, 'b'), (3, 'c')]


def test_read_prompts_n_larger_than_file_uses_all(tmp_path):
    p = tmp_path / 'prompts.txt'
    p.write_text("a\nb\n")
    assert read_prompts(str(p), n=99) == [(1, 'a'), (2, 'b')]


def test_read_prompts_empty_file_yields_empty_list(tmp_path):
    p = tmp_path / 'prompts.txt'
    p.write_text("")
    assert read_prompts(str(p), n=None) == []


def test_read_prompts_only_blank_lines_yields_empty_list(tmp_path):
    p = tmp_path / 'prompts.txt'
    p.write_text("\n\n   \n\t\n")
    assert read_prompts(str(p), n=None) == []
