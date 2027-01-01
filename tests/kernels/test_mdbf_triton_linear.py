# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""MDBF Triton decode contract and oracle tests."""

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from gptqmodel.kernel_capabilities import KERNEL_FEATURE
from gptqmodel.models._const import DEVICE
from gptqmodel.nn_modules.qlinear.mdbf import MDBFLinear
from gptqmodel.nn_modules.qlinear.mdbf_native import MDBFNativeLinear
from gptqmodel.nn_modules.qlinear.mdbf_triton import MDBFTritonLinear
from gptqmodel.quantization import FORMAT, METHOD
from gptqmodel.quantization.mdbf import decode_factor
from gptqmodel.quantization.mdbf_triton_kernel import (
    TRITON_AVAILABLE,
    mdbf_triton_decode,
    mdbf_triton_decode_pair,
    mdbf_triton_split_or_accumulate,
)
from gptqmodel.utils import mdbf_native
from gptqmodel.utils.backend import BACKEND
from gptqmodel.utils.importer import normalize_backend, select_quant_linear
from tests.kernels._mdbf_accuracy import assert_mdbf_close, mixed_range_projection


requires_gpu = pytest.mark.skipif(
    not TRITON_AVAILABLE or not torch.cuda.is_available(),
    reason="MDBF Triton inference requires Triton and a CUDA or ROCm GPU",
)


def _pair(in_features, out_features, *, dtype, target_bits=2.5, paths=2, envelope_rank=2):
    torch.manual_seed(19)
    source = nn.Linear(in_features, out_features, bias=True, dtype=dtype)
    reference = MDBFLinear(
        1,
        in_features,
        out_features,
        bias=True,
        target_bits=target_bits,
        envelope_rank=envelope_rank,
        paths=paths,
        admm_steps=2,
    )
    candidate = MDBFTritonLinear(
        1,
        in_features,
        out_features,
        bias=True,
        target_bits=target_bits,
        envelope_rank=envelope_rank,
        paths=paths,
        admm_steps=2,
    )
    reference.pack_original(source)
    candidate.pack_original(source)
    return source, reference.cuda().eval(), candidate.cuda().eval()


def _dense_oracle(module, inputs):
    weight = module.dequantize_weight().double()
    bias = None if module.bias is None else module.bias.double()
    return F.linear(inputs.double(), weight, bias)


@requires_gpu
@pytest.mark.parametrize("envelopes", [1, 2, 3])
@pytest.mark.parametrize("shape", [(17, 31), (65, 67)])
def test_decode_matches_torch_reference(envelopes, shape):
    rows, rank = shape
    generator = torch.Generator().manual_seed(23 + envelopes)
    signs = torch.randint(
        0,
        256,
        ((rows * rank + 7) // 8,),
        generator=generator,
        dtype=torch.uint8,
    ).cuda()
    row_envelopes = (torch.randn(rows, envelopes, generator=generator) * 0.1).half().cuda()
    rank_envelopes = (torch.randn(rank, envelopes, generator=generator) * 0.1).half().cuda()

    expected = decode_factor(signs, row_envelopes, rank_envelopes)
    actual = mdbf_triton_decode(
        signs, row_envelopes, rank_envelopes, dtype=torch.float32
    )
    torch.testing.assert_close(actual, expected, rtol=1e-6, atol=1e-6)

    half_actual = mdbf_triton_decode(
        signs, row_envelopes, rank_envelopes, dtype=torch.float16
    )
    torch.testing.assert_close(
        half_actual.float(),
        expected.to(torch.float16).float(),
        rtol=0,
        atol=0,
    )

    split = mdbf_triton_decode_pair(signs, row_envelopes, rank_envelopes)
    # Both modes share a kernel. The second launch must specialize to
    # write the residual without changing the first plane.
    torch.testing.assert_close(split[0], half_actual, rtol=0, atol=0)
    torch.testing.assert_close(split[1], (actual - half_actual.float()).half(), rtol=0, atol=0)
    reconstructed = split[0].float() + split[1].float()
    torch.testing.assert_close(reconstructed, expected, rtol=1e-6, atol=1e-6)


@requires_gpu
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("in_features,out_features", [(67, 65), (129, 67)])
def test_forward_matches_independent_dense_oracle(dtype, in_features, out_features):
    _, _, module = _pair(
        in_features, out_features, dtype=dtype, target_bits=2.5, paths=2
    )
    generator = torch.Generator().manual_seed(31)
    for tokens in (0, 1, 7, 512):
        inputs = torch.randn(
            tokens, in_features, generator=generator, dtype=dtype
        ).cuda()
        expected = _dense_oracle(module, inputs)
        with torch.inference_mode():
            actual = module(inputs)
        assert actual.dtype == dtype
        assert actual.shape == (tokens, out_features)
        if tokens:
            assert_mdbf_close(actual, expected)
        else:
            assert actual.numel() == 0


@requires_gpu
def test_repeated_forward_is_deterministic_and_retains_no_factor_scratch():
    _, _, module = _pair(67, 65, dtype=torch.float16)
    inputs = torch.randn(7, 67, dtype=torch.float16, device="cuda")

    with torch.inference_mode():
        first = module(inputs)
        second = module(inputs)
    assert torch.equal(first, second)

    allowed = {
        "mdbf_u_signs",
        "mdbf_v_signs",
        "mdbf_u_row",
        "mdbf_u_rank",
        "mdbf_v_row",
        "mdbf_v_rank",
        "bias",
    }
    for name, _ in module.named_buffers():
        assert name in allowed
    for name, value in module.__dict__.items():
        if isinstance(value, torch.Tensor) and value.ndim == 2:
            assert value.shape != (module.out_features, module.in_features), name


@requires_gpu
def test_forward_dtype_lock_and_gradient_fallback():
    _, _, module = _pair(67, 65, dtype=torch.float16)
    with torch.inference_mode():
        module(torch.randn(2, 67, dtype=torch.float16, device="cuda"))
    with pytest.raises(Exception):
        module(torch.randn(2, 67, dtype=torch.bfloat16, device="cuda"))

    gradient_module = MDBFTritonLinear(
        1, 67, 65, bias=True, target_bits=2.5, paths=1, admm_steps=0
    )
    source = nn.Linear(67, 65, bias=True, dtype=torch.float32)
    gradient_module.pack_original(source)
    gradient_module = gradient_module.cuda().eval()
    inputs = torch.randn(3, 67, device="cuda", requires_grad=True)
    output = gradient_module(inputs)
    assert output.requires_grad
    output.sum().backward()
    assert inputs.grad is not None and torch.isfinite(inputs.grad).all()


@requires_gpu
def test_envelopes_outside_fp16_range_keep_fp32_path():
    _, reference, candidate = _pair(
        67, 65, dtype=torch.float16, target_bits=2.5, paths=1
    )
    with torch.no_grad():
        candidate.mdbf_u_row.fill_(256)
        candidate.mdbf_u_rank.fill_(256)
    candidate.clear_weight_cache()
    reference.mdbf_u_row.copy_(candidate.mdbf_u_row)
    reference.mdbf_u_rank.copy_(candidate.mdbf_u_rank)
    assert candidate._fp16_factors_safe() is False

    inputs = torch.full((4, 67), 1e-7, dtype=torch.float16, device="cuda")
    with torch.inference_mode():
        expected = reference(inputs)
        actual = candidate(inputs)
    torch.testing.assert_close(actual, expected, rtol=2e-3, atol=2e-3)


def _fill_overflowing_projection(module):
    rank = module._rank
    with torch.no_grad():
        for name, buf in module.named_buffers():
            if name.endswith("signs"):
                buf.zero_()
            elif name == "mdbf_u_row":
                buf.fill_(0.25 / rank)
            elif name in ("mdbf_u_rank", "mdbf_v_rank"):
                buf.fill_(1.0)
            elif name == "mdbf_v_row":
                buf.fill_(128.0)


@requires_gpu
@pytest.mark.parametrize("tokens", [1, 64])
def test_projected_activation_overflow_stays_finite(tokens):
    reference = MDBFLinear(
        1,
        16,
        16,
        bias=False,
        target_bits=2.5,
        envelope_rank=1,
        paths=1,
        admm_steps=0,
        register_buffers=True,
    )
    candidate = MDBFTritonLinear(
        1,
        16,
        16,
        bias=False,
        target_bits=2.5,
        envelope_rank=1,
        paths=1,
        admm_steps=0,
        register_buffers=True,
    )
    _fill_overflowing_projection(reference)
    _fill_overflowing_projection(candidate)
    candidate.clear_weight_cache()
    reference = reference.cuda().eval()
    candidate = candidate.cuda().eval()
    assert candidate._fp16_factors_safe() is True

    inputs = torch.zeros((tokens, 16), dtype=torch.float16, device="cuda")
    inputs[:, 0] = 1000.0
    with torch.inference_mode():
        expected = reference(inputs)
        actual = candidate(inputs)
    assert torch.isfinite(actual).all()
    torch.testing.assert_close(actual, expected, rtol=2e-3, atol=2e-3)


@requires_gpu
@pytest.mark.parametrize("paths", [1, 2])
def test_projection_overflow_preserves_small_components(paths):
    module, inputs, expected = mixed_range_projection(MDBFTritonLinear, 64, paths)
    with torch.inference_mode():
        torch.testing.assert_close(module(inputs), expected, rtol=0, atol=0)
        # Exercise the ordinary FP16 split again with the same loaded weights.
        torch.testing.assert_close(module(inputs[1:]), expected[1:], rtol=0, atol=0)


@requires_gpu
def test_multi_path_projection_overflow_preserves_path_sum():
    reference = MDBFLinear(
        1, 64, 64, bias=False, target_bits=2.5, envelope_rank=1,
        paths=2, admm_steps=0, register_buffers=True,
    )
    candidate = MDBFTritonLinear(
        1, 64, 64, bias=False, target_bits=2.5, envelope_rank=1,
        paths=2, admm_steps=0, register_buffers=True,
    )
    for module in (reference, candidate):
        rank = module._rank
        with torch.no_grad():
            for name, buf in module.named_buffers():
                if name.endswith("signs"):
                    buf.zero_()
                elif name == "mdbf_u_row":
                    buf.fill_(0.25 / rank)
                elif name in ("mdbf_u_rank", "mdbf_v_rank"):
                    buf.fill_(1.0)
                elif name == "mdbf_v_row":
                    buf[0].fill_(128.0)
                    buf[1].fill_(64.0)
    candidate.clear_weight_cache()
    reference = reference.cuda().eval()
    candidate = candidate.cuda().eval()

    inputs = torch.zeros((64, 64), dtype=torch.float16, device="cuda")
    inputs[:, 0] = 1000.0
    with torch.inference_mode():
        expected = reference(inputs)
        actual = candidate(inputs)
    assert torch.isfinite(actual).all()
    torch.testing.assert_close(actual, expected, rtol=2e-3, atol=2e-3)


@requires_gpu
def test_split_fp16_path_passes_worst_case_large_projection():
    module = MDBFTritonLinear(
        1,
        1024,
        1024,
        bias=True,
        target_bits=1.5,
        envelope_rank=2,
        paths=1,
        admm_steps=0,
        register_buffers=True,
    )
    generator = torch.Generator().manual_seed(97)
    with torch.no_grad():
        for name, tensor in module.named_buffers():
            if tensor is None:
                continue
            if "signs" in name:
                tensor.copy_(
                    torch.randint(
                        0, 256, tensor.shape, generator=generator, dtype=torch.uint8
                    )
                )
            elif name == "bias":
                tensor.copy_(torch.randn(tensor.shape, generator=generator) * 0.1)
            else:
                tensor.copy_((torch.randn(tensor.shape, generator=generator) * 0.1).half())
    module = module.cuda().eval()
    reference = MDBFLinear(
        1,
        1024,
        1024,
        bias=True,
        target_bits=1.5,
        envelope_rank=2,
        paths=1,
        admm_steps=0,
        register_buffers=True,
    ).cuda().eval()
    reference.load_state_dict(module.state_dict())

    inputs = torch.randn(256, 1024, dtype=torch.float16, device="cuda")
    with torch.inference_mode():
        expected = reference(inputs)
        actual = module(inputs)
    torch.testing.assert_close(actual, expected, rtol=2e-3, atol=2e-3)


def test_backend_alias_and_auto_selection():
    assert normalize_backend(BACKEND.TRITON, quant_method=METHOD.MDBF) == BACKEND.MDBF_TRITON
    assert normalize_backend(BACKEND.TORCH, quant_method=METHOD.MDBF) == BACKEND.MDBF_TORCH

    cpu_kernel = select_quant_linear(
        bits=1,
        group_size=-1,
        desc_act=False,
        sym=True,
        backend=BACKEND.AUTO,
        format=FORMAT.MDBF,
        quant_method=METHOD.MDBF,
        device=DEVICE.CPU,
        pack_dtype=torch.int32,
        dtype=torch.float16,
    )
    assert cpu_kernel is MDBFLinear

    if TRITON_AVAILABLE and torch.cuda.is_available():
        gpu_kernel = select_quant_linear(
            bits=1,
            group_size=-1,
            desc_act=False,
            sym=True,
            backend=BACKEND.AUTO,
            format=FORMAT.MDBF,
            quant_method=METHOD.MDBF,
            device=DEVICE.CUDA,
            pack_dtype=torch.int32,
            dtype=torch.float16,
        )
        native_targets = [
            torch.device("cuda", index)
            for index in range(torch.cuda.device_count())
        ]
        if native_targets and all(
            mdbf_native.supported(target) and mdbf_native.available(target)
            for target in native_targets
        ):
            assert gpu_kernel is MDBFNativeLinear
        else:
            assert gpu_kernel is MDBFTritonLinear


def test_kernel_declares_explicit_device_families():
    assert MDBFTritonLinear.CONSTRAINTS.devices == (DEVICE.CUDA, DEVICE.ROCM)
    assert (KERNEL_FEATURE.GRAPH_CAPTURE in MDBFTritonLinear.SUPPORTS) is False
    assert MDBFTritonLinear.CONSTRAINTS.methods == (METHOD.MDBF,)
    assert MDBFTritonLinear.CONSTRAINTS.formats == {FORMAT.MDBF: 110}


@requires_gpu
def test_split_rejects_strided_accumulator_before_wide_write():
    projection = torch.full((2, 1), 70000.0, device="cuda")
    storage = torch.zeros((2, 4), device="cuda")
    signs = torch.zeros(1, dtype=torch.uint8, device="cuda")
    row = torch.ones((2, 1), dtype=torch.float16, device="cuda")
    with pytest.raises(ValueError, match="contiguous"):
        mdbf_triton_split_or_accumulate(projection, storage[:, ::2], signs, row, row[:1])
    assert not storage.count_nonzero()


@requires_gpu
def test_factor_views_use_logical_values():
    signs = torch.tensor([0, 255, 0, 255], device="cuda", dtype=torch.uint8)[::2]
    row = torch.ones((4, 1), device="cuda", dtype=torch.float16)._neg_view()
    rank = torch.tensor([[1, 2]] * 4, device="cuda", dtype=torch.float16)[:, :1]
    expected = torch.full((4, 4), -1.0, device="cuda")
    actual = mdbf_triton_decode(signs, row, rank, dtype=torch.float32)
    torch.testing.assert_close(actual, expected)
    pair = mdbf_triton_decode_pair(signs, row, rank)
    torch.testing.assert_close(pair.float().sum(0), expected)

    projection = torch.full((1, 4), 70000.0, device="cuda")
    output = torch.zeros_like(projection)
    mdbf_triton_split_or_accumulate(projection, output, signs.contiguous(), row, rank.contiguous())
    torch.testing.assert_close(output, projection @ expected.T)
