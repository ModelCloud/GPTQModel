# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import pytest
import torch

from gptqmodel.models._const import DEVICE
from gptqmodel.nn_modules.qlinear.torch_aten_kernel_awq import TorchAtenAwqLinear
from gptqmodel.nn_modules.qlinear.torch_cpu_avx512 import (
    TorchCpuAvx512Linear,
    pack_hf_int4,
)
from gptqmodel.nn_modules.qlinear.torch_cpu_avx512_awq import (
    TorchCpuAvx512AwqLinear,
)
from gptqmodel.quantization import FORMAT, METHOD
from gptqmodel.quantization.awq.utils.packing_utils import (
    dequantize_gemm,
    pack_awq,
    reverse_awq_order,
    unpack_awq,
)
from gptqmodel.utils.backend import BACKEND
from gptqmodel.utils.cpu_features import avx512_bf16_error, has_avx512_bf16
from gptqmodel.utils.importer import clear_validation_cache, select_quant_linear


pytestmark = [pytest.mark.cpu]


def _skip_unless_avx512_bf16() -> None:
    if not has_avx512_bf16():
        pytest.skip(avx512_bf16_error())
    ok, err = TorchCpuAvx512AwqLinear.cached_validate_once()
    if not ok:
        pytest.skip(str(err))


def _awq_layout_oracle(
    qweight: torch.Tensor,
    qzeros: torch.Tensor,
    out_features: int,
    in_features: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Convert AWQ words with the upstream unpack/reorder reference."""

    codes, zeros = unpack_awq(qweight, qzeros, 4, count=out_features)
    codes, zeros = reverse_awq_order(codes, zeros, 4)
    codes = (codes & 0xF).to(torch.uint8)
    zeros = (zeros & 0xF).to(torch.uint8).reshape(-1, out_features)
    return pack_hf_int4(codes.t().contiguous()), zeros.contiguous()


def _make_awq_buffers(
    in_features: int,
    out_features: int,
    group_size: int,
    *,
    kind: str = "random",
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    groups = in_features // group_size
    if kind == "random":
        codes = torch.randint(0, 16, (in_features, out_features), dtype=torch.uint8)
        zeros = torch.randint(0, 16, (groups, out_features), dtype=torch.uint8)
    elif kind == "zero":
        codes = torch.zeros((in_features, out_features), dtype=torch.uint8)
        zeros = torch.zeros((groups, out_features), dtype=torch.uint8)
    elif kind == "max":
        codes = torch.full((in_features, out_features), 15, dtype=torch.uint8)
        zeros = torch.full((groups, out_features), 15, dtype=torch.uint8)
    elif kind == "alternating":
        rows = torch.arange(in_features, dtype=torch.int64)[:, None]
        cols = torch.arange(out_features, dtype=torch.int64)[None, :]
        codes = (((rows + cols) & 1) * 15).to(torch.uint8)
        groups_idx = torch.arange(groups, dtype=torch.int64)[:, None]
        zeros = (((groups_idx + cols) & 1) * 15).to(torch.uint8)
    else:
        raise ValueError(f"unknown fixture kind: {kind}")

    qweight, qzeros = pack_awq(codes, zeros, 4)
    scales = torch.rand((groups, out_features), dtype=torch.float16) * 0.04 + 0.01
    return qweight, qzeros, scales


def _make_layer(
    *,
    in_features: int,
    out_features: int,
    group_size: int,
    desc_act: bool = False,
    bias: bool = False,
) -> TorchCpuAvx512AwqLinear:
    layer = TorchCpuAvx512AwqLinear(
        bits=4,
        group_size=group_size,
        sym=True,
        desc_act=desc_act,
        in_features=in_features,
        out_features=out_features,
        bias=bias,
        pack_dtype=torch.int32,
        register_buffers=True,
    )
    layer.eval()
    return layer


def _make_aten_layer(
    *,
    in_features: int,
    out_features: int,
    group_size: int,
    desc_act: bool = False,
    bias: bool = False,
) -> TorchAtenAwqLinear:
    layer = TorchAtenAwqLinear(
        bits=4,
        group_size=group_size,
        sym=True,
        desc_act=desc_act,
        in_features=in_features,
        out_features=out_features,
        bias=bias,
        pack_dtype=torch.int32,
        register_buffers=True,
    )
    layer.post_init()
    layer.eval()
    return layer


def _skip_unless_aten_cpu() -> None:
    ok, err = TorchAtenAwqLinear.cached_validate_once()
    if not ok:
        pytest.skip(str(err))


def _fill_layer(
    layer: TorchCpuAvx512AwqLinear,
    qweight: torch.Tensor,
    qzeros: torch.Tensor,
    scales: torch.Tensor,
) -> None:
    layer.qweight.copy_(qweight)
    layer.qzeros.copy_(qzeros)
    layer.scales.copy_(scales)


def _awq_affine_oracle(
    qweight: torch.Tensor,
    qzeros: torch.Tensor,
    scales: torch.Tensor,
    *,
    group_size: int,
) -> torch.Tensor:
    """Reference for AWQ's signed-code plus rounded zero-offset ATen contract."""

    codes, zeros = unpack_awq(qweight, qzeros, 4)
    codes, zeros = reverse_awq_order(codes, zeros, 4)
    codes = (codes & 0xF).to(torch.float32)
    zeros = (zeros & 0xF).reshape(-1, scales.shape[-1])
    group_index = torch.arange(codes.shape[0]) // group_size
    scale = scales.to(torch.float32).index_select(0, group_index)
    zero_offset = (
        (8 - zeros).to(dtype=scales.dtype) * scales
    ).index_select(0, group_index).to(torch.float32)
    return (codes - 8.0) * scale + zero_offset


@pytest.mark.parametrize(
    ("out_features", "in_features", "group_size"),
    ((32, 64, 16), (64, 128, 32), (96, 256, 64), (128, 512, 128)),
)
@pytest.mark.parametrize("kind", ("random", "zero", "max", "alternating"))
def test_awq_packer_matches_independent_layout_oracle(
    out_features,
    in_features,
    group_size,
    kind,
):
    _skip_unless_avx512_bf16()
    torch.manual_seed(1000 + out_features + in_features + group_size)
    qweight, qzeros, _ = _make_awq_buffers(
        in_features,
        out_features,
        group_size,
        kind=kind,
    )

    packed, zero_codes = TorchCpuAvx512AwqLinear.pack_awq_int4_kernel(
        qweight,
        qzeros,
        out_features,
        in_features,
    )
    expected_packed, expected_zeros = _awq_layout_oracle(
        qweight,
        qzeros,
        out_features,
        in_features,
    )

    assert torch.equal(packed, expected_packed)
    assert torch.equal(zero_codes, expected_zeros)


def test_awq_packer_rejects_invalid_inputs():
    _skip_unless_avx512_bf16()
    kernel = TorchCpuAvx512AwqLinear.pack_awq_int4_kernel
    out_features, in_features, group_size = 64, 256, 64
    groups = in_features // group_size
    qweight = torch.zeros((in_features, out_features // 8), dtype=torch.int32)
    qzeros = torch.zeros((groups, out_features // 8), dtype=torch.int32)

    with pytest.raises(RuntimeError, match="qweight must be int32"):
        kernel(qweight.float(), qzeros, out_features, in_features)
    with pytest.raises(RuntimeError, match="qzeros must be int32"):
        kernel(qweight, qzeros.long(), out_features, in_features)
    with pytest.raises(RuntimeError, match="qweight must be 2D"):
        kernel(qweight.unsqueeze(0), qzeros, out_features, in_features)
    with pytest.raises(RuntimeError, match="qzeros must be 2D"):
        kernel(qweight, qzeros.flatten(), out_features, in_features)
    with pytest.raises(RuntimeError, match="qweight must be contiguous"):
        kernel(
            qweight.repeat_interleave(2, dim=1)[:, ::2],
            qzeros,
            out_features,
            in_features,
        )
    with pytest.raises(RuntimeError, match="qzeros must be contiguous"):
        kernel(
            qweight,
            qzeros.repeat_interleave(2, dim=1)[:, ::2],
            out_features,
            in_features,
        )
    with pytest.raises(RuntimeError, match="divisible by 32"):
        kernel(qweight, qzeros, 33, in_features)
    with pytest.raises(
        RuntimeError,
        match="in_features must be even",
    ):
        kernel(
            torch.zeros((in_features - 1, out_features // 8), dtype=torch.int32),
            qzeros,
            out_features,
            in_features - 1,
        )
    with pytest.raises(
        RuntimeError,
        match="qweight feature dimension does not match in_features",
    ):
        kernel(qweight[:-1], qzeros, out_features, in_features)
    with pytest.raises(
        RuntimeError,
        match="qweight output dimension does not match out_features",
    ):
        kernel(
            torch.zeros((in_features, out_features // 8 + 1), dtype=torch.int32),
            qzeros,
            out_features,
            in_features,
        )
    with pytest.raises(
        RuntimeError,
        match="qzeros output dimension does not match out_features",
    ):
        kernel(
            qweight,
            torch.zeros((groups, out_features // 8 + 1), dtype=torch.int32),
            out_features,
            in_features,
        )
    with pytest.raises(
        RuntimeError,
        match="qzeros group count must be > 0",
    ):
        kernel(
            qweight,
            torch.zeros((0, out_features // 8), dtype=torch.int32),
            out_features,
            in_features,
        )
    with pytest.raises(
        RuntimeError,
        match="qzeros group count must divide in_features",
    ):
        kernel(
            qweight,
            torch.zeros((3, out_features // 8), dtype=torch.int32),
            out_features,
            in_features,
        )


@pytest.mark.parametrize("desc_act", (False, True))
def test_awq_layer_transform_and_dequantize_match_oracle(desc_act):
    _skip_unless_avx512_bf16()
    torch.manual_seed(2026 if desc_act else 2025)
    in_features, out_features, group_size = 256, 64, 64
    qweight, qzeros, scales = _make_awq_buffers(
        in_features,
        out_features,
        group_size,
    )
    layer = _make_layer(
        in_features=in_features,
        out_features=out_features,
        group_size=group_size,
        desc_act=desc_act,
    )
    _fill_layer(layer, qweight, qzeros, scales)

    expected_weight = dequantize_gemm(
        qweight=qweight,
        qzeros=qzeros,
        scales=scales,
        bits=4,
        group_size=group_size,
    )
    torch.testing.assert_close(
        layer.dequantize_weight(),
        expected_weight,
        atol=2e-3,
        rtol=2e-3,
    )

    expected_packed, expected_zeros = _awq_layout_oracle(
        qweight,
        qzeros,
        out_features,
        in_features,
    )
    layer.transform_cpu()
    assert layer.scales.dtype == torch.float32
    assert torch.equal(layer.qweight, expected_packed)
    assert torch.equal(layer.qzeros, expected_zeros)

    packed = layer.qweight.clone()
    zero_codes = layer.qzeros.clone()
    layer.transform_cpu()
    assert torch.equal(layer.qweight, packed)
    assert torch.equal(layer.qzeros, zero_codes)

    restored = layer.dequantize_weight()
    torch.testing.assert_close(restored, expected_weight, atol=2e-3, rtol=2e-3)


@pytest.mark.parametrize("bias", (False, True))
def test_awq_layer_train_mode_uses_differentiable_dequant_path(bias):
    # HF/PEFT load with BACKEND.AUTO, which selects this kernel, then call
    # model.train() for LoRA fine-tuning. The eval forward must not pin the
    # cached dispatch to the no-grad fused kernel.
    _skip_unless_avx512_bf16()
    torch.manual_seed(2027)
    in_features, out_features, group_size = 256, 64, 64
    qweight, qzeros, scales = _make_awq_buffers(
        in_features,
        out_features,
        group_size,
    )
    layer = _make_layer(
        in_features=in_features,
        out_features=out_features,
        group_size=group_size,
        bias=bias,
    )
    _fill_layer(layer, qweight, qzeros, scales)
    if bias:
        layer.bias.copy_(torch.randn(out_features, dtype=torch.float16) * 0.01)

    layer.eval()
    x_eval = torch.randn(5, in_features, dtype=torch.bfloat16)
    with torch.no_grad():
        layer(x_eval)
    assert layer.linear_mode == "inference"
    assert layer._cpu_transformed is True
    if bias:
        assert layer.bias.dtype == torch.float16

    assert layer.train(True) is layer
    assert layer.training
    assert layer.linear_mode is None

    weight = dequantize_gemm(
        qweight=qweight,
        qzeros=qzeros,
        scales=scales,
        bits=4,
        group_size=group_size,
    ).to(torch.bfloat16)

    x = torch.randn(5, in_features, dtype=torch.bfloat16, requires_grad=True)
    output = layer(x)
    output.float().sum().backward()

    assert layer.linear_mode == "train"
    assert layer._cpu_transformed is True
    assert output.dtype == torch.bfloat16
    # The training fallback reduces in FP32 and rounds once, so the reference
    # must not add a BF16 accumulation round of its own: ``x @ weight`` in BF16
    # differs from that by a full output ulp.
    reference = x.detach().float() @ weight.float()
    if bias:
        reference = reference + layer.bias.float()
    reference = reference.to(torch.bfloat16)
    visible_ulp = (
        torch.nextafter(reference, torch.full_like(reference, float("inf"))).float()
        - reference.float()
    ).abs().max().item()
    torch.testing.assert_close(
        output.float(),
        reference.float(),
        rtol=0,
        atol=max(visible_ulp, torch.finfo(torch.bfloat16).tiny),
    )
    expected_grad = torch.ones(5, out_features, dtype=torch.bfloat16) @ weight.t()
    torch.testing.assert_close(x.grad, expected_grad, atol=2e-3, rtol=2e-3)


def test_awq_autocast_keeps_same_dtype_bias_in_reduction():
    _skip_unless_avx512_bf16()
    layer = TorchCpuAvx512AwqLinear(
        bits=4, group_size=32, desc_act=False, sym=False, in_features=32,
        out_features=32, bias=True, pack_dtype=torch.int32, dtype=torch.bfloat16,
    ).eval()
    codes = torch.ones((32, 32), dtype=torch.uint8)
    zeros = torch.zeros((1, 32), dtype=torch.uint8)
    qweight, qzeros = pack_awq(codes, zeros, 4)
    layer.qweight.copy_(qweight)
    layer.qzeros.copy_(qzeros)
    layer.scales.fill_(1)
    layer.bias = torch.full((32,), -256, dtype=torch.bfloat16)
    x = torch.zeros((1, 32), dtype=torch.bfloat16)
    x[0, :2] = torch.tensor([256.0, 1.0])
    weight = codes.double() - zeros.double()
    expected = (x.double() @ weight + layer.bias.double()).bfloat16()
    x.requires_grad_(True)

    torch.testing.assert_close(layer(x), expected, atol=0, rtol=0)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        actual = layer(x)
        assert torch.is_autocast_enabled("cpu")
    assert layer.linear_mode is None
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    actual.sum().backward()
    torch.testing.assert_close(x.grad, weight.sum(dim=1).bfloat16()[None], atol=0, rtol=0)

    with torch.inference_mode(), torch.autocast("cpu", dtype=torch.bfloat16):
        native = layer(x.detach())
    assert layer.linear_mode == "inference"
    torch.testing.assert_close(native, expected, atol=0, rtol=0)


def test_awq_training_bias_rounds_once_after_addition(monkeypatch):
    # Casting the FP32 bias to BF16 before adding rounds -3.99609375 to -4.0,
    # turning 4 + (-3.99609375) into 0 instead of the representable
    # 0.00390625. The ATen path adds the FP32 bias in place and rounds the sum
    # once, so the training fallback must do the same.
    _skip_unless_avx512_bf16()
    in_features, out_features, group_size = 64, 64, 64
    layer = _make_layer(
        in_features=in_features,
        out_features=out_features,
        group_size=group_size,
        bias=True,
    )
    layer.bias.data.fill_(-3.99609375)
    layer.train()

    weight = torch.zeros((in_features, out_features), dtype=torch.bfloat16)
    weight[0, :] = 4.0
    monkeypatch.setattr(layer, "dequantize_weight", lambda num_itr=1: weight)

    x = torch.zeros((1, in_features), dtype=torch.bfloat16)
    x[0, 0] = 1.0
    output = layer(x)

    assert output.dtype == torch.bfloat16
    expected = torch.full((1, out_features), 0.00390625, dtype=torch.bfloat16)
    torch.testing.assert_close(output, expected, atol=0, rtol=0)


@pytest.mark.parametrize(
    ("tokens", "in_features", "out_features", "group_size"),
    (
        (1, 512, 64, 16),
        (1, 256, 64, 32),
        (7, 512, 128, 32),
        (7, 1024, 128, 256),
        (7, 1024, 128, 512),
        (1, 256, 64, 64),
        (7, 512, 128, 128),
        (31, 1024, 128, 256),
        (31, 1024, 128, 512),
        (31, 1024, 256, 128),
        (64, 2048, 512, 64),
    ),
)
def test_awq_layer_matches_dequantize_gemm_oracle(
    tokens,
    in_features,
    out_features,
    group_size,
):
    _skip_unless_avx512_bf16()
    torch.manual_seed(3000 + tokens + in_features + out_features)
    qweight, qzeros, scales = _make_awq_buffers(
        in_features,
        out_features,
        group_size,
    )
    layer = _make_layer(
        in_features=in_features,
        out_features=out_features,
        group_size=group_size,
    )
    _fill_layer(layer, qweight, qzeros, scales)

    x = torch.randn(tokens, in_features, dtype=torch.bfloat16)
    reference_weight = dequantize_gemm(
        qweight=qweight,
        qzeros=qzeros,
        scales=scales,
        bits=4,
        group_size=group_size,
    )
    reference = torch.matmul(x.float(), reference_weight.float()).to(torch.bfloat16)
    output = layer(x)

    assert output.dtype == torch.bfloat16
    torch.testing.assert_close(output, reference, atol=0.2, rtol=0.01)
    relative_error = torch.linalg.vector_norm(
        (output.float() - reference.float()).flatten()
    ) / torch.linalg.vector_norm(reference.float().flatten())
    assert relative_error < 2e-3


@pytest.mark.parametrize("dtype", (torch.float16, torch.bfloat16))
def test_awq_layer_preserves_activation_dtype_and_rank(dtype):
    _skip_unless_avx512_bf16()
    torch.manual_seed(4000 + (1 if dtype == torch.float16 else 0))
    in_features, out_features, group_size = 256, 64, 64
    qweight, qzeros, scales = _make_awq_buffers(
        in_features,
        out_features,
        group_size,
    )
    layer = _make_layer(
        in_features=in_features,
        out_features=out_features,
        group_size=group_size,
    )
    _fill_layer(layer, qweight, qzeros, scales)

    x = torch.randn(2, 3, 5, in_features, dtype=dtype)
    reference_weight = dequantize_gemm(
        qweight=qweight,
        qzeros=qzeros,
        scales=scales,
        bits=4,
        group_size=group_size,
    )
    reference = torch.matmul(x, reference_weight.to(dtype))
    output = layer(x)

    assert output.shape == (2, 3, 5, out_features)
    assert output.dtype == dtype
    if dtype == torch.bfloat16:
        assert layer.linear_mode == "inference"
        assert layer._cpu_transformed is True
    else:
        # ``#5447`` removed the eval-mode training latch. FP16 has no fused
        # layout here, so the call takes the dense fall-back without pinning a
        # mode; only a training-mode forward latches ``"train"``.
        assert layer.linear_mode is None
        assert layer._cpu_transformed is False
    torch.testing.assert_close(output, reference, atol=0.25, rtol=0.02)

    empty = torch.empty((0, in_features), dtype=dtype)
    empty_output = layer(empty)
    assert empty_output.shape == (0, out_features)
    assert empty_output.dtype == dtype


def test_awq_layer_adds_bias_after_shared_kernel():
    _skip_unless_avx512_bf16()
    torch.manual_seed(5000)
    in_features, out_features, group_size = 256, 64, 64
    qweight, qzeros, scales = _make_awq_buffers(
        in_features,
        out_features,
        group_size,
    )
    layer = _make_layer(
        in_features=in_features,
        out_features=out_features,
        group_size=group_size,
        bias=True,
    )
    _fill_layer(layer, qweight, qzeros, scales)
    bias = torch.randn(out_features, dtype=torch.float16)
    layer.bias.copy_(bias)

    x = torch.randn(7, in_features, dtype=torch.bfloat16)
    reference_weight = dequantize_gemm(
        qweight=qweight,
        qzeros=qzeros,
        scales=scales,
        bits=4,
        group_size=group_size,
    )
    reference = (torch.matmul(x.float(), reference_weight.float()) + bias.float()).to(
        torch.bfloat16
    )
    output = layer(x)

    torch.testing.assert_close(output, reference, atol=0.2, rtol=0.01)


@pytest.mark.parametrize(
    ("dtype", "checkpoint_scale_dtype"),
    (
        (torch.float16, torch.float16),
        (torch.bfloat16, torch.float16),
    ),
)
def test_aten_awq_layer_matches_affine_oracle(dtype, checkpoint_scale_dtype):
    _skip_unless_aten_cpu()
    torch.manual_seed(6000 + (1 if dtype == torch.bfloat16 else 0))
    tokens, in_features, out_features, group_size = 7, 512, 128, 128
    qweight, qzeros, scales = _make_awq_buffers(
        in_features,
        out_features,
        group_size,
    )
    scales = scales.to(checkpoint_scale_dtype)
    layer = _make_aten_layer(
        in_features=in_features,
        out_features=out_features,
        group_size=group_size,
    )
    _fill_layer(layer, qweight, qzeros, scales)

    x = torch.randn(tokens, in_features, dtype=dtype)
    arithmetic_scales = scales.float()
    weight = _awq_affine_oracle(
        qweight,
        qzeros,
        arithmetic_scales,
        group_size=group_size,
    )
    reference_fp32 = torch.matmul(x.float(), weight)

    with torch.inference_mode():
        output = layer(x)

    assert output.dtype == dtype
    assert layer.linear_mode == "inference"
    assert layer._cpu_transformed is True
    assert layer._cpu_transform_dtype == dtype
    # The checkpoint scale buffer keeps the dtype it was loaded with (#4178);
    # the wider FP32 affine metadata is the packed runtime tensor.
    assert layer.scales.dtype == checkpoint_scale_dtype
    assert layer.scales_and_zeros.dtype == torch.float32
    torch.testing.assert_close(output, reference_fp32.to(dtype), atol=2e-3, rtol=2e-3)
    normalized_error = (output.float() - reference_fp32).norm() / reference_fp32.norm()
    assert normalized_error.item() < 2e-3


@pytest.mark.parametrize(
    ("first_dtype", "second_dtype"),
    (
        (torch.float16, torch.bfloat16),
        (torch.bfloat16, torch.float16),
    ),
)
def test_aten_awq_rejects_mixed_activation_dtype_after_transform(first_dtype, second_dtype):
    _skip_unless_aten_cpu()
    torch.manual_seed(7000)
    in_features, out_features, group_size = 256, 64, 64
    qweight, qzeros, scales = _make_awq_buffers(
        in_features,
        out_features,
        group_size,
    )
    layer = _make_aten_layer(
        in_features=in_features,
        out_features=out_features,
        group_size=group_size,
    )
    _fill_layer(layer, qweight, qzeros, scales)

    with torch.inference_mode():
        layer(torch.randn(1, in_features, dtype=first_dtype))
        with pytest.raises(RuntimeError, match="activation dtype|received"):
            layer(torch.randn(1, in_features, dtype=second_dtype))


def test_awq_reuses_the_gptq_compute_kernel():
    _skip_unless_avx512_bf16()
    ok, err = TorchCpuAvx512Linear.cached_validate_once()
    if not ok:
        pytest.skip(str(err))

    assert (
        TorchCpuAvx512AwqLinear.gemm_int4_qzero_group_scaled_cpu_kernel
        is TorchCpuAvx512Linear.gemm_int4_qzero_group_scaled_cpu_kernel
    )


def test_awq_auto_selection_prefers_shared_avx512_kernel():
    if not has_avx512_bf16():
        pytest.skip(avx512_bf16_error())
    ok, err = TorchCpuAvx512AwqLinear.cached_validate_once()
    if not ok:
        pytest.skip(str(err))

    clear_validation_cache()
    selected = select_quant_linear(
        bits=4,
        group_size=128,
        desc_act=False,
        sym=True,
        device=DEVICE.CPU,
        backend=BACKEND.AUTO,
        format=FORMAT.GEMM,
        quant_method=METHOD.AWQ,
        pack_dtype=torch.int32,
    )
    assert selected is TorchCpuAvx512AwqLinear

    if TorchAtenAwqLinear.cached_validate_once()[0]:
        candidates = select_quant_linear(
            bits=4,
            group_size=128,
            desc_act=False,
            sym=True,
            device=DEVICE.CPU,
            backend=BACKEND.AUTO,
            format=FORMAT.GEMM,
            quant_method=METHOD.AWQ,
            pack_dtype=torch.int32,
            multi_select=True,
        )
        assert candidates.index(TorchCpuAvx512AwqLinear) < candidates.index(
            TorchAtenAwqLinear
        )


@pytest.mark.parametrize("dtype", (torch.float32, torch.float16, torch.bfloat16))
def test_fused_layer_keeps_fp32_affine_abi_after_forward(dtype):
    """Post-forward dtype moves are rejected; the FP32 affine ABI stays intact.

    ``transform_cpu`` packs the weight once and keeps ``scales`` in
    FP32 because the shared AVX512 kernel rejects any other ``absmax`` dtype.
    Weight dtypes are frozen after the first forward
    (contracts/kernel/forward-dtype.md), so a cast that would change any tensor
    raises before touching the layer. A cast that changes nothing is a no-op.
    """

    _skip_unless_avx512_bf16()
    torch.manual_seed(2026)
    in_features, out_features, group_size = 256, 64, 64

    qweight, qzeros, scales = _make_awq_buffers(in_features, out_features, group_size)
    layer = _make_layer(
        in_features=in_features,
        out_features=out_features,
        group_size=group_size,
        bias=True,
    )
    _fill_layer(layer, qweight, qzeros, scales)
    source_bias = layer.bias.clone()
    x = torch.randn(2, 5, in_features, dtype=torch.bfloat16)

    with torch.inference_mode():
        expected = layer(x)
    # The first fused forward is what installs the packed layout and FP32 operands.
    assert layer._cpu_transformed
    reference_weight = _awq_affine_oracle(
        qweight,
        qzeros,
        layer.scales.cpu(),
        group_size=group_size,
    )
    # Compute the mathematical result in FP32 and round once to the visible
    # dtype; mirroring the kernel's BF16 intermediate rounding would make the
    # oracle itself differ by a full step near a bias tie.
    oracle = (x.reshape(-1, in_features).float() @ reference_weight) + layer.bias.float()
    torch.testing.assert_close(
        expected.reshape(-1, out_features), oracle.to(torch.bfloat16), rtol=2e-2, atol=2e-2
    )

    targets = {"to": dtype, "float": torch.float32, "half": torch.float16}
    for move, target in targets.items():
        moved = layer
        changes = any(
            tensor.is_floating_point() and tensor.dtype != target
            for tensor in (*layer.parameters(), *layer.buffers())
        )
        cast = {"to": lambda: moved.to(dtype), "float": moved.float, "half": moved.half}[move]
        if changes:
            with pytest.raises(RuntimeError, match="frozen after the first forward"):
                cast()
        else:
            cast()
        # The launch uses FP32, while the checkpoint bias stays canonical.
        assert moved.scales.dtype == torch.float32, move
        torch.testing.assert_close(moved.bias, source_bias, rtol=0, atol=0, msg=move)
        torch.testing.assert_close(moved.state_dict()["bias"], source_bias, rtol=0, atol=0, msg=move)
        with torch.inference_mode():
            actual = moved(x)
        assert actual.dtype == torch.bfloat16, move
        torch.testing.assert_close(actual, expected, rtol=2e-3, atol=2e-3)
        # The packed codes are integer and must never be repacked by a move.
        assert moved._cpu_transformed, move


@pytest.mark.parametrize("group_size", (256, 512))
def test_awq_auto_selection_supports_large_groups(group_size):
    if not has_avx512_bf16():
        pytest.skip(avx512_bf16_error())
    ok, err = TorchCpuAvx512AwqLinear.cached_validate_once()
    if not ok:
        pytest.skip(str(err))

    clear_validation_cache()
    selected = select_quant_linear(
        bits=4,
        group_size=group_size,
        desc_act=False,
        sym=True,
        device=DEVICE.CPU,
        backend=BACKEND.AUTO,
        format=FORMAT.GEMM,
        quant_method=METHOD.AWQ,
        pack_dtype=torch.int32,
    )
    assert selected is TorchCpuAvx512AwqLinear
