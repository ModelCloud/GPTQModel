# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""FP16 4-bit decode must not overflow individual products before cancellation.

The vendor CUDA 4-bit path can form each product in FP16 before accumulating in
FP32.  A finite product outside the FP16 range then becomes ``inf`` (or ``nan``
after exact cancellation) even when the final result is representable.  The
dispatch boundary depends on the device architecture and layer shape, so these
tests cover more than one output width and both sides of the custom-kernel
handoff.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from tests.accelerator_gates import requires_nvidia_cuda


pytestmark = pytest.mark.skipif(
    not requires_nvidia_cuda(),
    reason="bitsandbytes 4-bit product-range defect requires NVIDIA CUDA",
)

IN_FEATURES = 512
BLOCK_SIZE = 64


def _build_layer(
    fmt: str,
    case: str,
    *,
    out_features: int = 128,
    compressed: bool = False,
    weight_value: float = 2.0,
    in_features: int = IN_FEATURES,
    weight_dtype: torch.dtype = torch.float16,
) -> tuple[object, torch.Tensor, torch.Tensor | None]:
    pytest.importorskip("bitsandbytes")
    from gptqmodel.nn_modules.qlinear.bitsandbytes import (
        BitsAndBytesLinear,
        bitsandbytes_available,
    )

    if not bitsandbytes_available():
        pytest.skip("bitsandbytes backend unavailable")

    source = nn.Linear(
        in_features,
        out_features,
        bias=case != "bias_free",
        dtype=weight_dtype,
    )
    with torch.no_grad():
        source.weight.zero_()
        if case in ("bias_free", "zero_bias"):
            source.weight[:, :2] = weight_value
        else:
            source.weight[:, 0] = weight_value
        if source.bias is not None:
            source.bias.zero_()
            if case == "bias_cancel":
                source.bias.fill_(-65504.0)

    layer = BitsAndBytesLinear(
        bits=4,
        group_size=-1,
        sym=True,
        desc_act=False,
        in_features=in_features,
        out_features=out_features,
        bias=source.bias is not None,
        format=fmt,
        block_size=BLOCK_SIZE,
        compress_statistics=compressed,
        dtype=weight_dtype,
        register_buffers=False,
    ).eval()
    layer.pack_original(source, None, None)
    layer.post_init()
    layer = layer.cuda()

    weight = source.weight.detach().to(torch.float64)
    bias = None if source.bias is None else source.bias.detach().to(torch.float64)
    return layer, weight, bias


def _input(rows: int, case: str, in_features: int = IN_FEATURES) -> torch.Tensor:
    x = torch.zeros((rows, in_features), dtype=torch.float16, device="cuda")
    if case in ("bias_free", "zero_bias"):
        x[:, 0] = 32768.0
        x[:, 1] = -32768.0
    else:
        x[:, 0] = 32768.0
    return x


@pytest.mark.parametrize("fmt", ["nf4", "fp4"])
@pytest.mark.parametrize("compressed", [False, True])
@pytest.mark.parametrize("case", ["bias_free", "zero_bias", "bias_cancel"])
def test_small_batch_fp16_cancellation_is_range_safe(
    fmt: str, compressed: bool, case: str
):
    layer, weight, bias = _build_layer(fmt, case, compressed=compressed)
    expected_weight = weight.cuda()
    expected_bias = None if bias is None else bias.cuda()

    for rows in (1, 2, 5, 7, 8, 16, 23, 24, 32):
        x = _input(rows, case)
        expected = F.linear(
            x.to(torch.float64),
            expected_weight,
            expected_bias,
        ).to(torch.float16)

        with torch.inference_mode():
            actual = layer(x)

        assert actual.dtype == x.dtype
        assert torch.isfinite(actual).all(), (
            f"{fmt}/{case} M={rows} produced nonfinite values"
        )
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)

        if layer.bias is not None:
            assert layer.bias.dtype == torch.float16


@pytest.mark.parametrize("fmt", ["nf4", "fp4"])
def test_wide_output_cancellation_is_shape_independent(fmt: str):
    """The vendor custom-kernel handoff is shape-dependent, not M<24."""

    layer, weight, _ = _build_layer(fmt, "zero_bias", out_features=1024)
    expected_weight = weight.cuda()

    for rows in (1, 7, 8, 23, 24, 32):
        x = _input(rows, "zero_bias")
        expected = F.linear(x.to(torch.float64), expected_weight).to(torch.float16)

        with torch.inference_mode():
            actual = layer(x)

        assert torch.isfinite(actual).all(), (
            f"{fmt} wide output M={rows} produced nonfinite values"
        )
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize("fmt", ["nf4", "fp4"])
@pytest.mark.parametrize("compressed", [False, True])
def test_range_guard_dispatch_without_a_dense_cache(
    fmt: str, compressed: bool, monkeypatch
):
    pytest.importorskip("bitsandbytes")
    from gptqmodel.nn_modules.qlinear import bitsandbytes as kernel_module

    bnb = kernel_module.import_bitsandbytes()

    calls: list[tuple[int, torch.dtype]] = []
    original_matmul = bnb.matmul_4bit

    def recording_matmul(x, weight, *args, **kwargs):
        calls.append((x.numel() // IN_FEATURES, x.dtype))
        return original_matmul(x, weight, *args, **kwargs)

    vendor = SimpleNamespace(functional=bnb.functional, matmul_4bit=recording_matmul)
    monkeypatch.setattr(kernel_module, "import_bitsandbytes", lambda: vendor)

    risky, _, _ = _build_layer(fmt, "bias_cancel", compressed=compressed)
    # A weight bound of 0.5 keeps every finite FP16 product within range.
    safe, _, _ = _build_layer(
        fmt,
        "bias_cancel",
        compressed=compressed,
        weight_value=0.5,
    )

    def buffer_signature(layer):
        return [
            (name, tuple(tensor.shape), tensor.dtype, tensor.device)
            for name, tensor in layer.named_buffers()
        ]

    before = buffer_signature(risky)
    with torch.inference_mode():
        risky(_input(4, "bias_cancel"))
        safe(_input(4, "bias_cancel"))
        safe(_input(32, "bias_cancel"))
        risky(_input(8, "bias_cancel"))
        risky(_input(32, "bias_cancel"))

    # Risky small rows use the vendor FP32 kernel; larger rows bypass the
    # vendor FP16 custom kernel.  Safe-weight layers keep the FP16 vendor path.
    assert calls == [
        (4, torch.float32),
        (4, torch.float16),
        (32, torch.float16),
    ]
    assert buffer_signature(risky) == before
    assert all(
        tensor.dtype != torch.float16
        or tuple(tensor.shape) != (IN_FEATURES, 128)
        for tensor in risky.buffers()
    )


@pytest.mark.parametrize("fmt", ["nf4", "fp4"])
@pytest.mark.parametrize("rows", [2, 32])
def test_risky_graph_replay_matches_eager(fmt: str, rows: int):
    layer, _, _ = _build_layer(fmt, "zero_bias", out_features=1024)
    x = _input(rows, "zero_bias")
    with torch.inference_mode():
        layer(x)
    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.inference_mode(), torch.cuda.graph(graph):
        captured = layer(x)

    x[:, 1] = -32752.0
    graph.replay()
    torch.cuda.synchronize()
    with torch.inference_mode():
        eager = layer(x)

    torch.testing.assert_close(captured, eager, rtol=0, atol=0)
    torch.testing.assert_close(eager, torch.full_like(eager, 32.0), rtol=0, atol=0)


def test_risky_grad_enabled_forward_remains_finite():
    layer, weight, bias = _build_layer("nf4", "bias_cancel", out_features=1024)
    x = _input(8, "bias_cancel").reshape(2, 4, IN_FEATURES)
    expected_weight = weight.cuda()
    expected = F.linear(x.double(), expected_weight, bias.cuda()).half()

    with torch.no_grad():
        torch.testing.assert_close(layer(x), expected, rtol=0, atol=0)
    x.requires_grad_(True)
    layer.bias.requires_grad_(True)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        out = layer(x)
    torch.testing.assert_close(out, expected, rtol=0, atol=0)
    out.float().sum().backward()

    expected_grad = torch.zeros_like(x)
    expected_grad[..., 0] = expected_weight[:, 0].sum()
    torch.testing.assert_close(x.grad, expected_grad, rtol=0, atol=0)
    torch.testing.assert_close(layer.bias.grad, torch.full_like(layer.bias, 8), rtol=0, atol=0)


@pytest.mark.parametrize(("rows", "in_features"), [(2, IN_FEATURES + 4), (8, IN_FEATURES)])
def test_risky_4bit_bias_cancellation_under_autocast(rows, in_features):
    layer, weight, bias = _build_layer("nf4", "bias_cancel", in_features=in_features)
    x = _input(rows, "bias_cancel", in_features)
    expected = F.linear(x.double(), weight.cuda(), bias.cuda()).half()

    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        actual = layer(x)

    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_risky_4bit_cancellation_with_strided_batch():
    layer, weight, bias = _build_layer("nf4", "bias_cancel")
    x = _input(8, "bias_cancel").reshape(2, 4, IN_FEATURES).transpose(0, 1)
    expected = F.linear(x.double(), weight.cuda(), bias.cuda()).half()

    with torch.inference_mode():
        actual = layer(x)

    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_compressed_range_probe_reloads_offset_before_first_forward():
    layer, _, _ = _build_layer("nf4", "bias_cancel", compressed=True, weight_value=0.625)
    loaded, weight, bias = _build_layer("nf4", "bias_cancel", compressed=True, weight_value=2.625)
    layer.post_init()
    assert layer.weight_quant_state.shape == loaded.weight_quant_state.shape
    layer.load_state_dict(loaded.state_dict())

    x = _input(2, "bias_cancel")
    expected = F.linear(x.double(), weight.cuda(), bias.cuda()).half()
    with torch.inference_mode():
        actual = layer(x)

    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_fp32_checkpoint_weight_outside_fp16_range():
    loaded, weight, _ = _build_layer(
        "nf4", "bias_free", weight_value=131072.0, weight_dtype=torch.float32
    )
    layer, _, _ = _build_layer("nf4", "bias_free")
    layer.load_state_dict(loaded.state_dict())
    layer.post_init()

    for rows in (2, 8):
        x = torch.zeros((rows, IN_FEATURES), dtype=torch.float16, device="cuda")
        x[:, :2] = x.new_tensor([0.125, -0.0625])
        expected = F.linear(x.double(), weight.cuda()).half()
        with torch.inference_mode():
            actual = layer(x)

        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
