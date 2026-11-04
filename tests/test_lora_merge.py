"""Unit tests for _lightx2v._merge_lora_state_dict (pure function, no GPU).

The lightx2v Wan2.1 distillation LoRA mixes three delta families per the
probe (see probe_lightx2v_keys.md):

  1. Rank-64 LoRA on Linears: <base>.lora_down.weight + <base>.lora_up.weight
     -> <base>.weight += (alpha/r) * (lora_up @ lora_down)

  2. Bias deltas: <base>.diff_b
     -> <base>.bias += diff_b

  3. Weight deltas (non-Linear, e.g., RMSNorm scale): <base>.diff
     -> <base>.weight += diff

All keys carry a `diffusion_model.` prefix that must be stripped to align
with `WanModel.named_parameters()` names.
"""
import sys
from pathlib import Path

import pytest
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'lalqr' / 'wan'))

from _lightx2v import _merge_lora_state_dict


def _make_model():
    """Toy model with a Linear (q), a LayerNorm (norm3), and a bias-less
    Linear (o) — exercises all three delta families."""
    m = nn.Module()
    m.q = nn.Linear(8, 16, bias=True)
    m.o = nn.Linear(16, 8, bias=False)
    m.norm3 = nn.LayerNorm(8)
    return m


def _make_lora_sd(prefix: str = "diffusion_model."):
    """Synthetic LoRA exercising lora_down/lora_up + diff + diff_b."""
    torch.manual_seed(0)
    sd = {}
    # q (Linear with bias): lora pair + bias diff.
    sd[f"{prefix}q.lora_down.weight"] = torch.randn(2, 8)    # (r, in)
    sd[f"{prefix}q.lora_up.weight"]   = torch.randn(16, 2)   # (out, r)
    sd[f"{prefix}q.diff_b"]           = torch.randn(16)
    # o (Linear without bias): lora pair only, no diff_b.
    sd[f"{prefix}o.lora_down.weight"] = torch.randn(2, 16)
    sd[f"{prefix}o.lora_up.weight"]   = torch.randn(8, 2)
    # norm3 (LayerNorm): both .diff (weight) and .diff_b (bias).
    sd[f"{prefix}norm3.diff"]         = torch.randn(8)
    sd[f"{prefix}norm3.diff_b"]       = torch.randn(8)
    return sd


def test_merge_all_three_families():
    model = _make_model()
    sd = _make_lora_sd()
    # Snapshot expected post-merge values.
    r = 2
    scale = 1.0  # alpha defaults to r => alpha/r = 1
    expected_q_w = (
        model.q.weight.detach().clone()
        + scale * (sd["diffusion_model.q.lora_up.weight"]
                   @ sd["diffusion_model.q.lora_down.weight"])
    )
    expected_q_b = model.q.bias.detach().clone() + sd["diffusion_model.q.diff_b"]
    expected_o_w = (
        model.o.weight.detach().clone()
        + scale * (sd["diffusion_model.o.lora_up.weight"]
                   @ sd["diffusion_model.o.lora_down.weight"])
    )
    expected_norm_w = model.norm3.weight.detach().clone() + sd["diffusion_model.norm3.diff"]
    expected_norm_b = model.norm3.bias.detach().clone() + sd["diffusion_model.norm3.diff_b"]

    n_merged = _merge_lora_state_dict(model, sd, prefix_strip="diffusion_model.")

    # 7 keys consumed: q (down+up+diff_b=3), o (down+up=2), norm3 (diff+diff_b=2).
    assert n_merged == 7

    torch.testing.assert_close(model.q.weight, expected_q_w, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(model.q.bias, expected_q_b, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(model.o.weight, expected_o_w, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(model.norm3.weight, expected_norm_w, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(model.norm3.bias, expected_norm_b, rtol=1e-5, atol=1e-6)


def test_unmatched_base_raises():
    model = _make_model()
    sd = _make_lora_sd()
    sd["diffusion_model.nonexistent.lora_down.weight"] = torch.randn(2, 4)
    sd["diffusion_model.nonexistent.lora_up.weight"]   = torch.randn(4, 2)
    with pytest.raises(KeyError, match="nonexistent"):
        _merge_lora_state_dict(model, sd, prefix_strip="diffusion_model.")


def test_orphan_lora_pair_raises():
    """A lora_down without its matching lora_up is also an error."""
    model = _make_model()
    sd = _make_lora_sd()
    del sd["diffusion_model.q.lora_up.weight"]
    with pytest.raises(KeyError, match="q"):
        _merge_lora_state_dict(model, sd, prefix_strip="diffusion_model.")


def test_dtype_cast_preserves_target():
    """Merge into a bf16 base; the in-place add_ keeps target dtype."""
    torch.manual_seed(0)
    base = nn.Linear(4, 4, bias=True).to(torch.bfloat16)
    base_w0 = base.weight.detach().clone().float()
    base_b0 = base.bias.detach().clone().float()
    A = torch.randn(2, 4)
    B = torch.randn(4, 2)
    db = torch.randn(4)
    sd = {
        "diffusion_model.lora_down.weight": A,
        "diffusion_model.lora_up.weight": B,
        "diffusion_model.diff_b": db,
    }
    expected_w = (base_w0 + (B @ A)).to(torch.bfloat16)
    expected_b = (base_b0 + db).to(torch.bfloat16)

    wrap = nn.Module()
    wrap.add_module("inner", base)
    sd2 = {k.replace("diffusion_model.", "diffusion_model.inner."): v for k, v in sd.items()}

    _merge_lora_state_dict(wrap, sd2, prefix_strip="diffusion_model.")
    assert wrap.inner.weight.dtype == torch.bfloat16
    assert wrap.inner.bias.dtype == torch.bfloat16
    torch.testing.assert_close(wrap.inner.weight, expected_w, rtol=1e-2, atol=1e-2)
    torch.testing.assert_close(wrap.inner.bias, expected_b, rtol=1e-2, atol=1e-2)
