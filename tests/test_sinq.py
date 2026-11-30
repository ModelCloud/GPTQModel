# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""SINQ quantizer, packing, kernel, checkpoint, and HF-alias coverage."""

from __future__ import annotations

import copy
import json
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from gptqmodel import GPTQModel
from gptqmodel._quant_methods import (
    REFUSED_HF_QUANT_METHODS,
    SINQ_EXPORT_QUANT_METHOD,
)
from gptqmodel.models.base import BaseQModel
from gptqmodel.models.writer import hf_compat_warnings
from gptqmodel.nn_modules.qlinear.sinq import SinqLinear
from gptqmodel.quantization import (
    FORMAT,
    METHOD,
    SINQ_SUPPORTED_GROUP_SIZES,
    QuantizeConfig,
    RTNConfig,
    SINQConfig,
)
from gptqmodel.quantization.rtn import RTN
from gptqmodel.quantization.sinq import SINQ, _sinkhorn_scales
from gptqmodel.utils.backend import BACKEND
from gptqmodel.utils.importer import select_quant_linear


pytestmark = [pytest.mark.cpu]

_FLOOR = 2.0**-24


def _oracle_sinkhorn(matrix: torch.Tensor, iters: int = 16, dtype=torch.float64):
    """Independent scalar-tile Sinkhorn oracle.

    The published algorithm evaluates the walk in FP32.  The best-multiplier
    gate is precision-sensitive, so an FP64 replay can legitimately freeze on
    a different iteration; callers that compare the exact trajectory must use
    the implementation's precision.
    """

    m = matrix.to(dtype)
    rows, columns = m.shape

    def std(value, dim):
        return torch.std(value, dim=dim)

    def imbalance(value):
        row_std, col_std = std(value, 1), std(value, 0)
        smallest = torch.minimum(row_std.min(), col_std.min()).clamp_min(1e-12)
        largest = torch.maximum(row_std.max(), col_std.max())
        return largest / smallest

    target = (
        torch.minimum(
            m.std(1).clamp(1e-3, 1e3).min(),
            m.std(0).clamp(1e-3, 1e3).min(),
        )
        + 1e-6
    )
    log_mu_col = torch.zeros(columns, dtype=dtype)
    log_mu_row = torch.zeros(rows, 1, dtype=dtype)
    best = imbalance(m)
    best_mu_col = torch.ones(columns, dtype=dtype)
    best_mu_row = torch.ones(rows, 1, dtype=dtype)
    gate = torch.tensor(0.0, dtype=dtype)

    for _ in range(iters):
        current = m / log_mu_col.exp() / log_mu_row.exp()
        value = imbalance(current)
        better = value <= best
        best = torch.minimum(best, value)
        if bool(better):
            best_mu_col = log_mu_col.exp().clone()
            best_mu_row = log_mu_row.exp().clone()
        gate = torch.clamp(gate + (~better).to(dtype), max=1.0)
        running = 1.0 - gate
        std_row = std(current, 1).clamp(1e-3, 1e3)
        std_col = std(current, 0).clamp(1e-3, 1e3)
        sal_col = (std_col / target).clamp(0.7, 2.0).log()
        sal_row = (std_row[:, None] / target).clamp(0.7, 2.0).log()
        log_mu_col = (log_mu_col + sal_col * running).clip(-0.3, 10.0)
        log_mu_row = (log_mu_row + sal_row * running).clip(-0.3, 10.0)

    return m / best_mu_col / best_mu_row, best_mu_row, best_mu_col


def _oracle_sinkhorn_batched(blocks: torch.Tensor, iters: int = 16, dtype=torch.float64):
    normalized = []
    row_scales = []
    col_scales = []
    for block in blocks:
        norm, row, col = _oracle_sinkhorn(block, iters, dtype=dtype)
        normalized.append(norm)
        row_scales.append(row)
        col_scales.append(col)
    return (
        torch.stack(normalized),
        torch.stack(row_scales),
        torch.stack(col_scales).unsqueeze(1),
    )


def _oracle_affine(normalized: torch.Tensor, row_scale: torch.Tensor, bits: int):
    """Independent affine fit using the project's zero-inclusive grid."""

    maxq = (1 << bits) - 1
    value = normalized.to(torch.float64)
    zero_like = torch.zeros_like(value)
    xmin = torch.minimum(value.amin(dim=2, keepdim=True), zero_like.amin(dim=2, keepdim=True))
    xmax = torch.maximum(value.amax(dim=2, keepdim=True), zero_like.amax(dim=2, keepdim=True))
    both_zero = (xmin == 0) & (xmax == 0)
    xmin = torch.where(both_zero, xmin - 1, xmin)
    xmax = torch.where(both_zero, xmax + 1, xmax)
    scale = (xmax - xmin) / maxq
    scale = torch.where(scale < _FLOOR, torch.full_like(scale, _FLOOR), scale)
    zero = torch.round(-xmin / scale)
    codes = torch.clamp(torch.round(value / scale + zero), 0, maxq)
    dequant = (codes - zero) * scale * row_scale.to(torch.float64)
    stored_scale = scale * row_scale.to(torch.float64)
    return dequant, stored_scale, zero


def _make_linear(in_features=64, out_features=32, *, dtype=torch.bfloat16, device="cpu"):
    torch.manual_seed(1234)
    linear = nn.Linear(in_features, out_features, bias=False, dtype=dtype, device=device)
    with torch.no_grad():
        linear.weight.copy_(
            torch.randn(out_features, in_features, dtype=dtype, device=device) * 0.02
        )
    return linear


def _quantize_and_pack(
    *,
    in_features=64,
    out_features=32,
    group_size=32,
    bits=4,
    dtype=torch.bfloat16,
    device="cpu",
    kurtosis_threshold=5.0,
):
    source = _make_linear(in_features, out_features, dtype=dtype, device=device)
    qcfg = SINQConfig(
        bits=bits,
        group_size=group_size,
        kurtosis_threshold=kurtosis_threshold,
    )
    task = SINQ(source, qcfg)
    replay, scales, zeros, g_idx, *_ = task.quantize()

    pack_source = nn.Linear(
        in_features, out_features, bias=False, dtype=dtype, device=device
    )
    with torch.no_grad():
        pack_source.weight.copy_(replay)

    module = SinqLinear(
        bits=bits,
        group_size=group_size,
        desc_act=False,
        sym=False,
        in_features=in_features,
        out_features=out_features,
        bias=False,
        register_buffers=False,
        dtype=dtype,
        compile=False,
    ).to(device)
    module.pack(
        pack_source,
        scales,
        zeros,
        g_idx,
        s_extra=task.sinq_scale,
    )
    module.post_init()
    return source, task, module


def test_sinkhorn_matches_scalar_fp32_oracle():
    torch.manual_seed(17)
    blocks = torch.randn(4, 16, 32, dtype=torch.float32) * 0.03
    actual_norm, actual_row, actual_col = _sinkhorn_scales(blocks, 16)
    expected_norm, expected_row, expected_col = _oracle_sinkhorn_batched(
        blocks, 16, dtype=torch.float32
    )

    torch.testing.assert_close(
        actual_norm.double(), expected_norm.double(), rtol=1e-6, atol=1e-8
    )
    torch.testing.assert_close(
        actual_row.double(), expected_row.double(), rtol=1e-6, atol=1e-8
    )
    torch.testing.assert_close(
        actual_col.double(), expected_col.double(), rtol=1e-6, atol=1e-8
    )


def test_sinkhorn_degenerate_tiles_are_finite():
    blocks = torch.zeros(3, 8, 16, dtype=torch.float32)
    blocks[0, :, :] = 3.0
    blocks[1, :, :] = -2.0
    blocks[2, :, 0] = 1.0
    blocks[2, :, 1] = -1.0
    normalized, row_scale, col_scale = _sinkhorn_scales(blocks, 8)

    assert torch.isfinite(normalized).all()
    assert torch.isfinite(row_scale).all()
    assert torch.isfinite(col_scale).all()
    assert (row_scale > 0).all()
    assert (col_scale > 0).all()


def test_affine_fit_matches_fp64_oracle():
    torch.manual_seed(23)
    blocks = torch.randn(3, 16, 32, dtype=torch.float32) * 0.04
    normalized, row_scale, col_scale = _sinkhorn_scales(blocks, 16)
    expected_dequant, expected_scale, expected_zero = _oracle_affine(
        normalized, row_scale, bits=4
    )

    source = _make_linear(32, 16, dtype=torch.float32)
    task = SINQ(source, SINQConfig(bits=4, group_size=32))
    dequant, stored_scale, zero, actual_col = task._fit_tiles(
        blocks,
        apply=True,
        iters=16,
        weight_dtype=torch.float32,
    )

    torch.testing.assert_close(dequant.double(), expected_dequant, rtol=1e-6, atol=1e-7)
    torch.testing.assert_close(stored_scale.double(), expected_scale, rtol=1e-6, atol=1e-7)
    torch.testing.assert_close(zero.double(), expected_zero, rtol=0, atol=0)
    torch.testing.assert_close(
        actual_col.double(), col_scale.double(), rtol=1e-6, atol=1e-8
    )


@pytest.mark.parametrize(
    "values",
    [
        torch.zeros(8, 32),
        torch.full((8, 32), 3.0),
        torch.full((8, 32), -3.0),
        torch.full((8, 32), 1e20),
        torch.full((8, 32), 1e-20),
    ],
)
def test_affine_fit_boundary_values_stay_finite(values):
    source = _make_linear(32, 8, dtype=torch.float32)
    task = SINQ(source, SINQConfig(bits=4, group_size=32))
    dequant, stored_scale, zero, col_scale = task._fit_tiles(
        values.unsqueeze(0),
        apply=False,
        iters=1,
        weight_dtype=torch.float32,
    )
    maxq = 15

    assert torch.isfinite(dequant).all()
    assert torch.isfinite(stored_scale).all()
    assert torch.isfinite(zero).all()
    assert torch.isfinite(col_scale).all()
    assert (zero >= 0).all() and (zero <= maxq).all()


def test_kurtosis_gate_falls_back_to_rtn_exactly():
    linear = _make_linear(128, 64, dtype=torch.bfloat16)
    rtn = RTN(
        linear,
        RTNConfig(bits=4, group_size=32, sym=False, desc_act=False),
    )
    expected = rtn.quantize()

    task = SINQ(
        linear,
        SINQConfig(bits=4, group_size=32, kurtosis_threshold=0.001),
    )
    actual = task.quantize()

    assert task.sinkhorn_stats["applied"] is False
    for expected_tensor, actual_tensor in zip(expected[:4], actual[:4]):
        assert torch.equal(expected_tensor, actual_tensor)
    assert torch.equal(task.sinq_scale, torch.ones_like(task.sinq_scale))


def test_sinq_quantizer_returns_gptq_shaped_tensors():
    linear = _make_linear(64, 32, dtype=torch.bfloat16)
    task = SINQ(linear, SINQConfig(bits=4, group_size=32))
    replay, scales, zeros, g_idx, duration, loss, damp, samples = task.quantize()

    assert replay.shape == linear.weight.shape
    assert replay.dtype == linear.weight.dtype
    assert scales.shape == (32, 2)
    assert zeros.shape == (32, 2)
    assert g_idx.shape == (64,)
    assert g_idx.dtype == torch.int32
    assert task.sinq_scale.shape == (64,)
    assert task.sinkhorn_stats["applied"] is True
    assert duration >= 0
    assert loss.startswith("sinq: ")
    assert damp == 0.0
    assert samples == 0
    assert torch.isfinite(replay).all()
    assert torch.isfinite(scales).all()
    assert torch.isfinite(zeros).all()
    assert torch.all(task.sinq_scale > 0)

    effective = replay * task.sinq_scale.unsqueeze(0)
    error = (effective - linear.weight).abs().mean()
    assert error < 0.02


def test_sinq_pack_and_forward_match_effective_weight():
    source, task, module = _quantize_and_pack()

    assert isinstance(module, SinqLinear)
    assert module.sinq_scale.shape == (64,)
    assert module.checkpoint_required_buffers() == (
        "qweight",
        "scales",
        "qzeros",
        "sinq_scale",
    )
    state = module.state_dict()
    assert {"qweight", "qzeros", "scales", "g_idx", "sinq_scale"} <= set(state)

    x = torch.randn(3, 64, dtype=torch.bfloat16)
    expected = F.linear(x, module.effective_weight().T)
    actual = module(x)
    torch.testing.assert_close(actual, expected, rtol=2e-3, atol=2e-3)
    assert actual.dtype == x.dtype

    scaled_input = x * module.sinq_scale
    raw_weight = module.dequantize_weight(dtype=x.dtype)
    scaled_expected = F.linear(scaled_input, raw_weight.T)
    torch.testing.assert_close(actual, scaled_expected, rtol=2e-3, atol=2e-3)

    # The effective weight is the packed decode with the input-column scale.
    torch.testing.assert_close(
        module.effective_weight(),
        raw_weight * module.sinq_scale.unsqueeze(-1),
        rtol=0,
        atol=0,
    )


@pytest.mark.parametrize("bits", [2, 3, 4, 8])
def test_sinq_all_advertised_bits_pack_and_forward(bits):
    _, _, module = _quantize_and_pack(bits=bits)
    x = torch.randn(3, 64, dtype=torch.bfloat16)

    expected = F.linear(x * module.sinq_scale, module.dequantize_weight(dtype=x.dtype).T)
    actual = module(x)

    torch.testing.assert_close(actual, expected, rtol=2e-3, atol=2e-3)
    assert actual.dtype == x.dtype


@pytest.mark.parametrize(
    ("in_features", "out_features", "group_size"),
    [
        (64, 33, 32),
        (33, 32, 32),
        (96, 32, 64),
        (33, 33, -1),
        (33, 32, -1),
    ],
)
def test_sinq_pack_handles_non_32_aligned_widths(
    in_features, out_features, group_size
):
    _, _, module = _quantize_and_pack(
        in_features=in_features,
        out_features=out_features,
        group_size=group_size,
    )
    x = torch.randn(3, in_features, dtype=torch.bfloat16)

    expected = F.linear(x * module.sinq_scale, module.dequantize_weight(dtype=x.dtype).T)
    actual = module(x)

    torch.testing.assert_close(actual, expected, rtol=2e-3, atol=2e-3)
    assert actual.shape == (3, out_features)


def test_sinq_3bit_rejects_non_32_aligned_layout():
    with pytest.raises(NotImplementedError, match="out_features"):
        _quantize_and_pack(in_features=64, out_features=33, group_size=32, bits=3)

    with pytest.raises(NotImplementedError, match="in_features"):
        _quantize_and_pack(in_features=33, out_features=32, group_size=-1, bits=3)


def test_sinq_pack_rejects_missing_or_invalid_scale():
    source, task, module = _quantize_and_pack()
    replay, scales, zeros, g_idx, *_ = task.quantize()
    with pytest.raises(ValueError, match="s_extra"):
        module.pack(
            source,
            scales,
            zeros,
            g_idx,
        )

    with pytest.raises(ValueError, match="finite and positive"):
        module.pack(
            source,
            scales,
            zeros,
            g_idx,
            s_extra=torch.zeros(64),
        )


def test_sinq_forward_dtype_contract():
    _, _, module = _quantize_and_pack(dtype=torch.bfloat16)
    x = torch.randn(2, 64, dtype=torch.bfloat16)
    first = module(x)
    second = module(x)
    assert torch.equal(first, second)

    with pytest.raises(RuntimeError):
        module(x.to(torch.float16))


def test_sinq_config_round_trip_and_alias():
    config = SINQConfig(
        bits=4,
        group_size=64,
        sinkhorn_iters=8,
        kurtosis_threshold=4.5,
        tiling_mode="1d",
    )
    payload = config.to_dict()

    assert payload["method"] is METHOD.SINQ
    assert payload["quant_method"] == SINQ_EXPORT_QUANT_METHOD
    assert payload["format"] is FORMAT.SINQ
    assert payload["sinkhorn_iters"] == 8
    assert payload["kurtosis_threshold"] == pytest.approx(4.5)
    assert payload["tiling_mode"] == "1d"
    assert payload["meta"]["weight_only"]["method"] == "sinq"

    reloaded = QuantizeConfig.from_quant_config(payload)
    assert isinstance(reloaded, SINQConfig)
    assert reloaded.method is METHOD.SINQ
    assert reloaded.format is FORMAT.SINQ
    assert reloaded.sinkhorn_iters == 8
    assert reloaded.kurtosis_threshold == pytest.approx(4.5)
    assert reloaded.tiling_mode == "1d"

    alias_only = {
        "quant_method": SINQ_EXPORT_QUANT_METHOD,
        "bits": 4,
        "group_size": 64,
        "format": "sinq",
    }
    assert QuantizeConfig.from_quant_config(alias_only).method is METHOD.SINQ

    legacy_only = {
        "quant_method": "sinq",
        "bits": 4,
        "group_size": 64,
        "format": "sinq",
    }
    assert QuantizeConfig.from_quant_config(legacy_only).method is METHOD.SINQ


def test_sinq_config_rejects_unsupported_options():
    with pytest.raises(ValueError):
        SINQConfig(bits=5)
    with pytest.raises(ValueError):
        SINQConfig(group_size=7)
    with pytest.raises(ValueError):
        SINQConfig(pack_dtype=torch.int16)
    with pytest.raises(ValueError):
        SINQConfig(tiling_mode="2d")
    with pytest.raises(ValueError):
        SINQConfig(sinkhorn_iters=0)
    with pytest.raises((TypeError, ValueError)):
        SINQConfig(kurtosis_threshold="high")


def test_sinq_config_group_sizes_match_kernel_declaration():
    assert tuple(SinqLinear.SUPPORTS_GROUP_SIZE) == SINQ_SUPPORTED_GROUP_SIZES
    for group_size in SINQ_SUPPORTED_GROUP_SIZES:
        assert SINQConfig(group_size=group_size).group_size == group_size
    with pytest.raises(ValueError):
        SINQConfig(group_size=24)


def test_sinq_kernel_selection_and_hf_warning():
    kernel = select_quant_linear(
        bits=4,
        group_size=64,
        desc_act=False,
        sym=False,
        device="cpu",
        backend=BACKEND.AUTO,
        format=FORMAT.SINQ,
        quant_method=METHOD.SINQ,
        pack=True,
        pack_dtype=torch.int32,
    )
    assert kernel is SinqLinear

    warnings = hf_compat_warnings(SINQConfig(), FORMAT.SINQ)
    assert len(warnings) == 1
    assert SINQ_EXPORT_QUANT_METHOD in warnings[0]
    assert "SinqHfQuantizer" in warnings[0]
    assert "GPTQModel.load" in warnings[0]
    assert "random-initializes" in warnings[0]
    assert REFUSED_HF_QUANT_METHODS[SINQ_EXPORT_QUANT_METHOD] == "SINQ"


@pytest.mark.parametrize("group_size", [-1, 8, 16, 1024])
def test_sinq_kernel_selection_supports_advertised_group_sizes(group_size):
    kernel = select_quant_linear(
        bits=4,
        group_size=group_size,
        desc_act=False,
        sym=False,
        device="cpu",
        backend=BACKEND.AUTO,
        format=FORMAT.SINQ,
        quant_method=METHOD.SINQ,
        pack=True,
        pack_dtype=torch.int32,
    )
    assert kernel is SinqLinear


def test_sinq_checkpoint_tensor_rules():
    rules = SinqLinear.checkpoint_tensor_rules(
        {
            "in_features": 64,
            "out_features": 32,
            "bits": 4,
            "group_size": 32,
            "pack_dtype": "int32",
            "bias": False,
        }
    )
    assert set(rules) == {"qweight", "qzeros", "scales", "g_idx", "qzeros_format", "sinq_scale"}
    assert rules["sinq_scale"].accepts((64,), torch.bfloat16)
    assert rules["sinq_scale"].accepts((64,), torch.float16)
    assert rules["sinq_scale"].accepts((64,), torch.float32)
    assert not rules["sinq_scale"].accepts((32,), torch.bfloat16)


class _TinyMLP(nn.Module):
    def __init__(self, hidden_size: int):
        super().__init__()
        self.up_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.down_proj = nn.Linear(hidden_size, hidden_size, bias=False)


class _TinyBlock(nn.Module):
    def __init__(self, hidden_size: int):
        super().__init__()
        self.mlp = _TinyMLP(hidden_size)


class _TinyBackbone(nn.Module):
    def __init__(self, hidden_size: int, layers: int):
        super().__init__()
        self.layers = nn.ModuleList([_TinyBlock(hidden_size) for _ in range(layers)])


class _TinyModel(nn.Module):
    def __init__(self, hidden_size: int = 32, layers: int = 2):
        super().__init__()
        self.model = _TinyBackbone(hidden_size=hidden_size, layers=layers)
        self.config = SimpleNamespace(
            use_cache=False,
            tie_word_embeddings=False,
            model_type="tiny_sinq_test",
        )


class _TinyQModel(BaseQModel):
    module_tree = [
        "model",
        "layers",
        "#",
        {
            "mlp": ("up_proj:0", "down_proj:1"),
        },
    ]


def test_baseqmodel_weight_only_sinq_pipeline():
    torch.manual_seed(123)
    native = _TinyModel(hidden_size=32, layers=2).to(dtype=torch.bfloat16).eval()
    original = copy.deepcopy(native.state_dict())
    config = SINQConfig(
        bits=4,
        group_size=32,
        offload_to_disk=False,
        device="cpu",
    )
    model = _TinyQModel(
        model=native,
        quantized=False,
        quantize_config=config,
        tokenizer=None,
    )

    result = model.quantize(backend=BACKEND.TORCH)

    assert "weight_only_sinq" in result
    assert model.quantized is True
    assert model.qlinear_kernel is SinqLinear
    qmodules = [
        module
        for _, module in model.model.named_modules()
        if isinstance(module, SinqLinear)
    ]
    assert len(qmodules) == 4
    for module in qmodules:
        assert module.qweight.device.type == "cpu"
        assert module.qzeros.device.type == "cpu"
        assert module.scales.device.type == "cpu"
        assert module.sinq_scale.device.type == "cpu"
        assert torch.isfinite(module.effective_weight()).all()

    first_name = "model.layers.0.mlp.up_proj"
    qmodule = model.model.get_submodule(first_name)
    original_weight = original[f"{first_name}.weight"]
    effective = qmodule.effective_weight().T.to(dtype=torch.float32)
    error = (effective - original_weight.to(dtype=torch.float32)).abs().mean()
    assert error < 0.02


def test_sinq_quantize_save_reload_round_trip(tmp_path):
    from transformers import Qwen2Config, Qwen2ForCausalLM

    from tests.tiny_remote_models import build_wordlevel_tokenizer

    source_dir = tmp_path / "source"
    source_dir.mkdir()
    config = Qwen2Config(
        num_hidden_layers=1,
        hidden_size=32,
        intermediate_size=64,
        num_attention_heads=4,
        num_key_value_heads=4,
        vocab_size=64,
        pad_token_id=0,
        bos_token_id=1,
        eos_token_id=2,
        tie_word_embeddings=False,
        max_position_embeddings=64,
    )
    torch.manual_seed(0)
    Qwen2ForCausalLM(config).save_pretrained(source_dir)
    build_wordlevel_tokenizer().save_pretrained(source_dir)

    qcfg = SINQConfig(bits=4, group_size=32, offload_to_disk=False, device="cpu")
    model = GPTQModel.load(str(source_dir), qcfg, dtype=torch.bfloat16)
    model.quantize(None)

    input_ids = torch.tensor([[1, 3, 5, 7, 9, 11]])
    with torch.inference_mode():
        before = model.model(input_ids).logits.clone()

    output_dir = tmp_path / "quantized"
    model.save_quantized(str(output_dir))
    payload = json.loads((output_dir / "config.json").read_text())
    quantization = payload["quantization_config"]
    assert quantization["quant_method"] == SINQ_EXPORT_QUANT_METHOD
    assert quantization["method"] == "sinq"
    assert quantization["format"] == "sinq"
    assert quantization["sinkhorn_iters"] == 16

    reloaded = GPTQModel.load(str(output_dir), dtype=torch.bfloat16, device="cpu")
    reloaded_modules = [
        module
        for _, module in reloaded.model.named_modules()
        if isinstance(module, SinqLinear)
    ]
    assert reloaded_modules
    assert all(module.sinq_scale.dtype is torch.bfloat16 for module in reloaded_modules)

    with torch.inference_mode():
        after = reloaded.model(input_ids).logits.clone()
    torch.testing.assert_close(before, after, rtol=0, atol=0)
