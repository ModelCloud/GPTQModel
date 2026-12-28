# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

import gptqmodel_torch.vision_windows as vision_windows
from gptqmodel.models.ports.native.got_ocr2.configuration_got_ocr2 import GotOcr2VisionConfig
from gptqmodel.models.ports.native.got_ocr2.modeling_got_ocr2 import GotOcr2VisionAttention
from gptqmodel.models.ports.pp_formulanet.configuration import PPFormulaNetVisionConfig
from gptqmodel.models.ports.pp_formulanet.modeling import PPFormulaNetVisionAttention
from gptqmodel.models.ports.runtime.output_capturing import _active_collector
from gptqmodel_torch.vision_windows import (
    decomposed_relative_position,
    decomposed_relative_position_attention,
)


def _make_attention(family: str, *, image_size: int, patch_size: int, hidden_size: int, heads: int,
                    use_rel_pos: bool = True, dispatch_sdpa: bool = False):
    if family == "pp_formulanet":
        cfg = PPFormulaNetVisionConfig(
            image_size=image_size,
            patch_size=patch_size,
            hidden_size=hidden_size,
            num_attention_heads=heads,
            use_rel_pos=use_rel_pos,
            attention_dropout=0.0,
        )
        attn = PPFormulaNetVisionAttention(cfg, image_size // patch_size)
    else:
        cfg = GotOcr2VisionConfig(
            image_size=image_size,
            patch_size=patch_size,
            hidden_size=hidden_size,
            num_attention_heads=heads,
            use_rel_pos=use_rel_pos,
            attention_dropout=0.0,
        )
        attn = GotOcr2VisionAttention(cfg, 0)
        attn.dispatch_sdpa = dispatch_sdpa
    if use_rel_pos:
        with torch.no_grad():
            attn.rel_pos_h.normal_(0, 0.2)
            attn.rel_pos_w.normal_(0, 0.2)
    return attn.eval()


@pytest.mark.parametrize("family", ["pp_formulanet", "got_ocr2"])
@pytest.mark.parametrize("use_rel_pos", [False, True])
@pytest.mark.parametrize("dispatch_sdpa", [False, True])
def test_chunked_attention_matches_full_and_respects_output_attentions(family, use_rel_pos, dispatch_sdpa):
    if family == "pp_formulanet" and dispatch_sdpa:
        pytest.skip("PPFormulaNetVisionAttention always uses eager FP32 softmax")
    torch.manual_seed(17)
    attn = _make_attention(
        family, image_size=12, patch_size=1, hidden_size=32, heads=4,
        use_rel_pos=use_rel_pos, dispatch_sdpa=dispatch_sdpa,
    )
    hidden = torch.randn(2, 9, 7, 32)
    with torch.inference_mode():
        default_out, default_weights = attn(hidden)
        full_out, full_weights = attn(hidden, output_attentions=True)
    assert default_weights is None
    assert full_weights is not None and full_weights.shape == (8, 63, 63)
    torch.testing.assert_close(default_out, full_out, atol=1e-5, rtol=1e-5)

    # Active OutputRecorder collector restores full attention output automatically.
    token = _active_collector.set({"attentions": []})
    try:
        with torch.inference_mode():
            rec_out, rec_weights = attn(hidden)
    finally:
        _active_collector.reset(token)
    assert rec_weights is not None and rec_weights.shape == (8, 63, 63)
    torch.testing.assert_close(rec_out, full_out, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(rec_weights, full_weights, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("family", ["pp_formulanet", "got_ocr2"])
def test_chunked_relative_position_attention_gradients_match_full(family):
    torch.manual_seed(23)
    attn = _make_attention(family, image_size=10, patch_size=1, hidden_size=16, heads=2)
    base_hidden = torch.randn(1, 8, 6, 16)
    target = torch.randn_like(base_hidden)

    grads = {}
    for mode, flag in (("chunked", False), ("full", True)):
        attn.zero_grad(set_to_none=True)
        h = base_hidden.clone().requires_grad_(True)
        out, weights = attn(h, output_attentions=flag)
        assert (weights is not None) == flag
        ((out - target) ** 2).sum().backward()
        grads[mode] = (
            h.grad.detach().clone(),
            attn.rel_pos_h.grad.detach().clone(),
            attn.rel_pos_w.grad.detach().clone(),
        )
    for g_chunk, g_full in zip(grads["chunked"], grads["full"], strict=True):
        torch.testing.assert_close(g_chunk, g_full, atol=1e-5, rtol=1e-5)


def test_decomposed_relative_position_attention_forced_chunking_and_empty(monkeypatch):
    torch.manual_seed(31)
    q = torch.randn(4, 16, 8)
    k = torch.randn(4, 16, 8)
    v = torch.randn(4, 16, 8)
    rh = torch.randn(7, 8)
    rw = torch.randn(7, 8)

    monkeypatch.setattr(vision_windows, "_ATTENTION_CHUNK_ELEMENTS", 16)
    full_bias = decomposed_relative_position(q, rh, rw, (4, 4), (4, 4))
    assert full_bias.shape == (4, 16, 16)
    out_c, w_c = decomposed_relative_position_attention(
        q, k, v, batch=2, heads=2, grid=(4, 4), scaling=8**-0.5,
        rel_pos_h=rh, rel_pos_w=rw, softmax_dtype=torch.float32, return_weights=False,
    )
    out_sdpa, w_sdpa = decomposed_relative_position_attention(
        q, k, v, batch=2, heads=2, grid=(4, 4), scaling=8**-0.5,
        rel_pos_h=rh, rel_pos_w=rw, use_sdpa=True, return_weights=False,
    )
    out_f, w_f = decomposed_relative_position_attention(
        q, k, v, batch=2, heads=2, grid=(4, 4), scaling=8**-0.5,
        rel_pos_h=rh, rel_pos_w=rw, softmax_dtype=torch.float32, return_weights=True,
    )
    assert w_c is None and w_sdpa is None and w_f is not None
    torch.testing.assert_close(out_c, out_f, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(out_sdpa, out_f, atol=1e-5, rtol=1e-5)

    empty_q = torch.empty(2, 0, 8)
    empty_out, empty_w = decomposed_relative_position_attention(
        empty_q, empty_q, empty_q, batch=1, heads=2, grid=(0, 0), scaling=8**-0.5, return_weights=False,
    )
    empty_out_w, empty_w_t = decomposed_relative_position_attention(
        empty_q, empty_q, empty_q, batch=1, heads=2, grid=(0, 0), scaling=8**-0.5, return_weights=True,
    )
    assert empty_out.shape == (2, 0, 8) and empty_w is None
    assert empty_out_w.shape == (2, 0, 8) and empty_w_t is not None and empty_w_t.shape == (2, 0, 0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize(("family", "dispatch_sdpa"), [
    ("pp_formulanet", False),
    ("got_ocr2", False),
    ("got_ocr2", True),
])
def test_global_48x48_vision_attention_bounds_cuda_inference_peak(family, dispatch_sdpa):
    torch.manual_seed(0)
    x = torch.randn(1, 48, 48, 768, device="cuda", dtype=torch.float16)
    attn = _make_attention(
        family, image_size=48 * 16, patch_size=16, hidden_size=768, heads=12,
        use_rel_pos=True, dispatch_sdpa=dispatch_sdpa,
    ).half().cuda()

    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    with torch.inference_mode():
        out, weights = attn(x)
    torch.cuda.synchronize()
    peak_mib = (torch.cuda.max_memory_allocated() - base) / (1024 ** 2)
    assert weights is None
    assert out.shape == x.shape and torch.isfinite(out).all()
    assert peak_mib < 64.0, f"{family} (sdpa={dispatch_sdpa}) peaked at {peak_mib:.3f} MiB"
