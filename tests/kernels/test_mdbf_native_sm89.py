# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""SM89 native MDBF v1 kernel contract and oracle tests."""

import pytest
import torch
import torch.nn.functional as F

from gptqmodel.nn_modules.qlinear.mdbf import MDBFLinear
from gptqmodel.quantization.mdbf import decode_factor
from gptqmodel.utils import mdbf_native_sm89 as native
from tests.kernels._mdbf_accuracy import assert_mdbf_close


SM89_AVAILABLE = native.supported()
requires_sm89 = pytest.mark.skipif(
    not SM89_AVAILABLE,
    reason="MDBF native SM89 kernels require an NVIDIA SM89 (RTX 4090) GPU",
)


def _random_module(in_features, out_features, *, dtype, target_bits=8.0, paths=2, envelope_rank=2, bias=True):
    module = MDBFLinear(
        1,
        in_features,
        out_features,
        bias=bias,
        target_bits=target_bits,
        envelope_rank=envelope_rank,
        paths=paths,
        admm_steps=0,
        register_buffers=True,
    )
    generator = torch.Generator().manual_seed(17 + in_features + out_features)
    for name, tensor in list(module.named_buffers()):
        if tensor is None:
            continue
        if "signs" in name:
            tensor.copy_(torch.randint(0, 256, tensor.shape, generator=generator, dtype=torch.uint8))
        elif name == "bias":
            tensor.copy_(torch.randn(tensor.shape, generator=generator) * 0.1)
        else:
            tensor.copy_((torch.randn(tensor.shape, generator=generator) * 0.1).half())
    return module.cuda().eval()


def _dense_oracle(module, inputs):
    weight = module.dequantize_weight().double()
    bias = None if module.bias is None else module.bias.double()
    return F.linear(inputs.double(), weight, bias)


@requires_sm89
@pytest.mark.parametrize("envelopes", [1, 2, 3, 4])
@pytest.mark.parametrize("rows,rank", [(17, 31), (17, 32), (65, 67)])
def test_native_decode_matches_independent_torch_oracle(envelopes, rows, rank):
    generator = torch.Generator().manual_seed(23 + envelopes + rank)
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
    actual = native.decode(signs, row_envelopes, rank_envelopes)
    torch.testing.assert_close(actual, expected, rtol=1e-6, atol=1e-6)

    pair = native.decode_pair(signs, row_envelopes, rank_envelopes)
    reconstructed = pair[0].float() + pair[1].float()
    torch.testing.assert_close(reconstructed, expected, rtol=1e-6, atol=1e-6)

    src = torch.randn(rows, rank, device="cuda", dtype=torch.float32)
    split = native.split_pair(src)
    torch.testing.assert_close(split[0].float() + split[1].float(), src, rtol=1e-6, atol=1e-6)


@requires_sm89
def test_native_extension_registers_cuda_ops():
    assert native.prewarm()
    ops = torch.ops.gptqmodel_mdbf_sm89
    assert callable(ops.forward)
    assert callable(ops.decode)
    assert callable(ops.decode_pair)
    assert callable(ops.split_pair)


@requires_sm89
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("envelopes", [1, 2, 3, 4])
@pytest.mark.parametrize("paths", [1, 2])
@pytest.mark.parametrize("in_features,out_features", [(67, 65), (129, 67)])
def test_native_forward_matches_independent_dense_oracle(dtype, envelopes, paths, in_features, out_features):
    module = _random_module(
        in_features,
        out_features,
        dtype=dtype,
        paths=paths,
        envelope_rank=envelopes,
    )
    generator = torch.Generator().manual_seed(31 + in_features)
    for tokens in (0, 1, 4, 7, 8, 9, 16, 17, 512, 2048):
        inputs = torch.randn(tokens, in_features, generator=generator, dtype=dtype).cuda()
        expected = _dense_oracle(module, inputs)
        with torch.inference_mode():
            actual = native.forward_module(module, inputs)
        assert actual.dtype == dtype
        assert actual.shape == (tokens, out_features)
        if tokens:
            assert_mdbf_close(actual, expected)
        else:
            assert actual.numel() == 0


@requires_sm89
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
def test_native_forward_preserves_leading_dimensions_and_empty_batch(dtype):
    module = _random_module(31, 29, dtype=dtype, paths=1, envelope_rank=2)
    for shape in ((2, 3, 31), (2, 0, 31)):
        inputs = torch.randn(shape, dtype=dtype, device="cuda")
        with torch.inference_mode():
            actual = native.forward_module(module, inputs)
        assert actual.dtype == dtype
        assert actual.shape == (*shape[:-1], 29)
        if inputs.numel():
            assert_mdbf_close(actual, _dense_oracle(module, inputs))


@requires_sm89
def test_native_forward_is_deterministic_and_retains_no_factor_scratch():
    module = _random_module(67, 65, dtype=torch.float16, paths=2, envelope_rank=2)
    inputs = torch.randn(7, 67, dtype=torch.float16, device="cuda")

    with torch.inference_mode():
        native.forward_module(module, inputs)
        torch.cuda.synchronize()
        baseline = torch.cuda.memory_allocated()
        first = native.forward_module(module, inputs)
        second = native.forward_module(module, inputs)
        torch.cuda.synchronize()
    assert torch.equal(first, second)
    del first, second
    torch.cuda.synchronize()
    assert torch.cuda.memory_allocated() == baseline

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


@requires_sm89
def test_native_generic_envelope_rank_and_no_bias():
    module = _random_module(67, 65, dtype=torch.float32, paths=1, envelope_rank=5, bias=False)
    for tokens in (0, 1, 8, 17, 512):
        inputs = torch.randn(tokens, 67, dtype=torch.float32, device="cuda")
        expected = _dense_oracle(module, inputs)
        with torch.inference_mode():
            actual = native.forward_module(module, inputs)
        assert actual.shape == (tokens, 65)
        if tokens:
            assert_mdbf_close(actual, expected)


@requires_sm89
def test_native_forward_dtype_and_shape_errors():
    module = _random_module(31, 29, dtype=torch.float16, paths=1, envelope_rank=2)
    with pytest.raises(RuntimeError):
        native.forward_module(module, torch.randn(2, 30, dtype=torch.float16, device="cuda"))
    with pytest.raises(RuntimeError):
        native.forward_module(module, torch.randn(2, 31, dtype=torch.float64, device="cuda"))


@requires_sm89
def test_native_forward_gradient_fallback():
    module = _random_module(67, 65, dtype=torch.float32, paths=1, envelope_rank=2)
    inputs = torch.randn(3, 67, device="cuda", requires_grad=True)
    output = native.forward_module(module, inputs)
    assert output.requires_grad
    output.sum().backward()
    assert inputs.grad is not None and torch.isfinite(inputs.grad).all()


@requires_sm89
def test_native_forward_falls_back_to_fp32_decode_for_large_envelopes():
    module = _random_module(67, 65, dtype=torch.float16, paths=1, envelope_rank=2)
    with torch.no_grad():
        module.mdbf_u_row.fill_(256)
        module.mdbf_u_rank.fill_(256)
    assert not native.fp16_factors_safe(
        module.mdbf_u_row,
        module.mdbf_u_rank,
        module.mdbf_v_row,
        module.mdbf_v_rank,
    )
    inputs = torch.full((4, 67), 1e-7, dtype=torch.float16, device="cuda")
    expected = module(inputs)
    actual = native.forward_module(module, inputs, fp16_fast=False)
    torch.testing.assert_close(actual, expected, rtol=2e-3, atol=2e-3)


@requires_sm89
def test_native_large_projection_fp16_path_passes_worst_case_gate():
    module = _random_module(
        1024,
        1024,
        dtype=torch.float16,
        target_bits=1.5,
        paths=1,
        envelope_rank=2,
    )
    inputs = torch.randn(256, 1024, dtype=torch.float16, device="cuda")
    with torch.inference_mode():
        expected = module(inputs)
        actual = native.forward_module(module, inputs)
    tolerance = 2e-3 + 2e-3 * expected.float().abs()
    ratio = float(((actual.float() - expected.float()).abs() / tolerance).max())
    assert ratio <= 1.0, ratio


@requires_sm89
def test_native_forward_dispatches_native_kernels_not_triton():
    module = _random_module(67, 65, dtype=torch.float16, paths=1, envelope_rank=2)
    inputs = torch.randn(4, 67, dtype=torch.float16, device="cuda")
    with torch.inference_mode():
        native.forward_module(module, inputs)
        torch.cuda.synchronize()
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as profile:
            native.forward_module(module, inputs)
            torch.cuda.synchronize()
    names = {event.key for event in profile.key_averages()}
    assert any("xv_kernel" in name for name in names)
    assert any("zu_kernel" in name for name in names)
    assert not any("mdbf_decode_kernel" in name for name in names)


@requires_sm89
@pytest.mark.parametrize(
    "dtype,limit_mib",
    [(torch.float16, 64), (torch.bfloat16, 70), (torch.float32, 52)],
)
def test_native_prefill_scratch_is_bounded_and_matches_dense_oracle(dtype, limit_mib):
    module = _random_module(
        2048,
        2048,
        dtype=dtype,
        target_bits=1.5,
        paths=1,
        envelope_rank=2,
        bias=True,
    )
    inputs = torch.randn(2048, 2048, dtype=dtype, device="cuda")
    with torch.inference_mode():
        expected = _dense_oracle(module, inputs)
        warm = native.forward_module(module, inputs)
        del warm
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        base = torch.cuda.memory_allocated()
        actual = native.forward_module(module, inputs)
        torch.cuda.synchronize()
        peak = torch.cuda.max_memory_allocated() - base
    assert_mdbf_close(actual, expected)
    assert peak <= limit_mib * 1024 * 1024, (
        f"SM89 prefill transient scratch {peak / 1024**2:.1f} MiB exceeds the {limit_mib} MiB bound"
    )
