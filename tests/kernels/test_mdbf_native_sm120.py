# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""MDBF native SM120 CUDA decode and projection contract tests."""

from __future__ import annotations

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from gptqmodel.nn_modules.qlinear.mdbf import MDBFLinear
from gptqmodel.quantization.mdbf import decode_factor
from gptqmodel.utils import mdbf_native_sm120 as native
from tests.accelerator_gates import cuda_only_skip_reason
from tests.kernels._mdbf_accuracy import assert_mdbf_close, mixed_range_projection


def _skip_reason() -> str | None:
    reason = cuda_only_skip_reason("MDBF native SM120")
    if reason is not None:
        return reason
    if not torch.cuda.is_available():
        return "MDBF native SM120 requires an NVIDIA CUDA GPU"
    if not native.supported():
        capability = torch.cuda.get_device_capability()
        return f"MDBF native SM120 requires an SM120 device; found sm{capability[0]}{capability[1]}"
    if not native.available():
        return "MDBF native SM120 build tools or prebuilt library are unavailable"
    return None


_NATIVE_SKIP = _skip_reason()
pytestmark = pytest.mark.skipif(
    _NATIVE_SKIP is not None,
    reason=_NATIVE_SKIP or "MDBF native SM120 is unavailable",
)


def _module_args(module):
    return (
        module.mdbf_u_signs,
        module.mdbf_u_row,
        module.mdbf_u_rank,
        module.mdbf_v_signs,
        module.mdbf_v_row,
        module.mdbf_v_rank,
        module.bias,
    )


def _packed_reference(
    in_features,
    out_features,
    *,
    dtype,
    target_bits=2.5,
    envelope_rank=2,
    paths=2,
    seed=19,
):
    torch.manual_seed(seed)
    source = nn.Linear(in_features, out_features, bias=True, dtype=dtype)
    reference = MDBFLinear(
        1,
        in_features,
        out_features,
        bias=True,
        target_bits=target_bits,
        envelope_rank=envelope_rank,
        paths=paths,
        admm_steps=0,
        register_buffers=True,
    )
    reference.pack_original(source)
    return reference.cuda().eval()


def _random_state(module, seed=97):
    generator = torch.Generator().manual_seed(seed)
    state = {}
    for name, tensor in module.named_buffers():
        if tensor is None:
            continue
        if "signs" in name:
            state[name] = torch.randint(0, 256, tensor.shape, generator=generator, dtype=torch.uint8)
        elif name == "bias":
            state[name] = torch.randn(tensor.shape, generator=generator) * 0.1
        else:
            state[name] = (torch.randn(tensor.shape, generator=generator) * 0.1).half()
    return state


def _max_tolerance_ratio(actual, expected):
    if actual.numel() == 0:
        return 0.0
    error = (actual.float() - expected.float()).abs()
    tolerance = 2e-3 + 2e-3 * expected.float().abs()
    return float((error / tolerance).max())


@pytest.mark.parametrize("envelopes", [1, 2, 3, 4, 5])
@pytest.mark.parametrize("rows,rank", [(17, 31), (17, 64), (17, 3016)])
def test_decode_matches_independent_torch_oracle(envelopes, rows, rank):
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

    split = native.decode_pair(signs, row_envelopes, rank_envelopes)
    reconstructed = split[0].float() + split[1].float()
    torch.testing.assert_close(reconstructed, expected, rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize(
    "in_features,out_features,envelope_rank,paths",
    [(67, 65, 2, 2), (129, 67, 3, 1), (257, 193, 5, 1)],
)
def test_forward_matches_reference_over_dispatch_domain(dtype, in_features, out_features, envelope_rank, paths):
    reference = _packed_reference(
        in_features,
        out_features,
        dtype=dtype,
        envelope_rank=envelope_rank,
        paths=paths,
    )
    args = _module_args(reference)
    generator = torch.Generator().manual_seed(31)
    batch_sizes = [0, 1, 2, 4, 7, 8, 9, 16, 512]
    if dtype == torch.float16 and in_features <= 129:
        batch_sizes.append(2048)

    for tokens in batch_sizes:
        inputs = torch.randn(tokens, in_features, generator=generator, dtype=dtype).cuda()
        with torch.inference_mode():
            expected = reference(inputs)
            actual, path = native.linear_debug(inputs, *args, use_fp16_factors=True, mode=0)

        assert actual.dtype == dtype
        assert actual.shape == (tokens, out_features)
        assert _max_tolerance_ratio(actual, expected) < 1.0
        if tokens == 0:
            assert path == 0
        elif tokens <= 8:
            assert path == (3 if dtype == torch.bfloat16 else 1)
        elif dtype == torch.float16 and tokens >= 2048:
            assert path == 2
        else:
            assert path == 3


def test_forced_modes_match_reference_and_preserve_dtype():
    reference = _packed_reference(129, 67, dtype=torch.float16, paths=2)
    args = _module_args(reference)
    generator = torch.Generator().manual_seed(43)
    for tokens in (1, 4, 8, 9, 16):
        inputs = torch.randn(tokens, 129, generator=generator, dtype=torch.float16).cuda()
        with torch.inference_mode():
            expected = reference(inputs)
            modes = (0, 3)
            if tokens <= 8:
                modes += (1,)
            for mode in modes:
                actual, path = native.linear_debug(inputs, *args, use_fp16_factors=True, mode=mode)
                assert actual.dtype == torch.float16
                assert _max_tolerance_ratio(actual, expected) < 1.0
                if mode:
                    assert path == mode

    # FP16 high/low decomposition is exact enough for every supported dtype
    # boundary and is tested separately from the auto threshold.
    inputs = torch.randn(32, 129, generator=generator, dtype=torch.float16).cuda()
    with torch.inference_mode():
        expected = reference(inputs)
        actual, path = native.linear_debug(inputs, *args, use_fp16_factors=True, mode=2)
    assert path == 2
    assert actual.dtype == torch.float16
    assert _max_tolerance_ratio(actual, expected) < 1.0


def test_fp16_factors_disabled_keeps_fp32_gemm():
    reference = _packed_reference(129, 67, dtype=torch.float16)
    inputs = torch.randn(2048, 129, dtype=torch.float16, device="cuda")
    with torch.inference_mode():
        expected = reference(inputs)
        actual, path = native.linear_debug(inputs, *_module_args(reference), use_fp16_factors=False, mode=0)
    assert path == 3
    assert _max_tolerance_ratio(actual, expected) < 1.0


def test_fp16_high_low_projection_overflow_stays_finite():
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
    rank = reference._rank
    with torch.no_grad():
        for name, buf in reference.named_buffers():
            if name.endswith("signs"):
                buf.zero_()
            elif name == "mdbf_u_row":
                buf.fill_(0.25 / rank)
            elif name in ("mdbf_u_rank", "mdbf_v_rank"):
                buf.fill_(1.0)
            elif name == "mdbf_v_row":
                buf.fill_(128.0)
    reference = reference.cuda().eval()
    inputs = torch.zeros((2048, 16), dtype=torch.float16, device="cuda")
    inputs[:, 0] = 1000.0
    with torch.inference_mode():
        expected = reference(inputs)
        actual, path = native.linear_debug(
            inputs, *_module_args(reference), use_fp16_factors=True, mode=2
        )
    assert path == 2
    assert torch.isfinite(actual).all()
    assert _max_tolerance_ratio(actual, expected) < 1.0


@pytest.mark.parametrize("paths", [1, 2])
def test_projection_overflow_preserves_small_components(paths):
    module, inputs, expected = mixed_range_projection(MDBFLinear, 64, paths)
    with torch.inference_mode():
        actual, path = native.linear_debug(
            inputs, *_module_args(module), use_fp16_factors=True, mode=2
        )
    assert path == 2
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_fp16_high_low_empty_reduction_adds_bias():
    inputs = torch.ones((4, 2), dtype=torch.float16, device="cuda")
    signs = torch.empty((1, 0), dtype=torch.uint8, device="cuda")
    rank = torch.empty((1, 0, 1), dtype=torch.float16, device="cuda")
    row = torch.zeros((1, 3, 1), dtype=torch.float16, device="cuda")
    bias = torch.arange(3, dtype=torch.float32, device="cuda")
    actual, path = native.linear_debug(
        inputs, signs, row, rank, signs, row[:, :2], rank, bias,
        use_fp16_factors=True, mode=2,
    )
    assert path == 2
    torch.testing.assert_close(actual, bias.half().expand_as(actual), rtol=0, atol=0)


def test_fused_gemv_rejects_bfloat16_rounding_boundary():
    reference = _packed_reference(129, 67, dtype=torch.bfloat16)
    inputs = torch.randn(4, 129, dtype=torch.bfloat16, device="cuda")
    with pytest.raises(RuntimeError, match="bfloat16 rounding boundary"):
        native.linear_debug(inputs, *_module_args(reference), mode=1)


def test_repeated_forward_is_deterministic_and_retains_no_factor_scratch():
    reference = _packed_reference(67, 65, dtype=torch.float16)
    inputs = torch.randn(7, 67, dtype=torch.float16, device="cuda")
    state_before = {name: value.clone() for name, value in reference.state_dict(keep_vars=False).items()}

    with torch.inference_mode():
        first, first_path = native.linear_debug(inputs, *_module_args(reference), mode=0)
        second, second_path = native.linear_debug(inputs, *_module_args(reference), mode=0)
    assert first_path == second_path
    assert torch.equal(first, second)

    for name, value in reference.state_dict(keep_vars=False).items():
        assert torch.equal(value, state_before[name])

    allowed = {
        "mdbf_u_signs",
        "mdbf_v_signs",
        "mdbf_u_row",
        "mdbf_u_rank",
        "mdbf_v_row",
        "mdbf_v_rank",
        "bias",
    }
    for name, _ in reference.named_buffers():
        assert name in allowed
    for name, value in reference.__dict__.items():
        if isinstance(value, torch.Tensor) and value.ndim == 2:
            assert value.shape != (reference.out_features, reference.in_features), name
    assert not hasattr(native, "_factor_cache")


def test_fp32_bias_and_noncontiguous_input_epilogue():
    reference = _packed_reference(67, 65, dtype=torch.float32)
    with torch.no_grad():
        reference.bias.fill_(1e9)

    # A transposed view is materialised by the native entry point, and the
    # large FP32 bias proves it is added before the single output cast.
    contiguous = torch.randn(4, 67, dtype=torch.float32, device="cuda")
    inputs = contiguous.t().contiguous().t()
    assert not inputs.is_contiguous()
    with torch.inference_mode():
        expected = reference(inputs)
        actual, path = native.linear_debug(inputs, *_module_args(reference), mode=0)
    assert path == 1
    assert torch.isfinite(actual).all()
    assert actual.dtype == torch.float32
    assert _max_tolerance_ratio(actual, expected) < 1.0


def test_empty_batch_preserves_shape_and_dtype():
    reference = _packed_reference(67, 65, dtype=torch.float16)
    empty = torch.empty(0, 67, dtype=torch.float16, device="cuda")
    with torch.inference_mode():
        output, path = native.linear_debug(empty, *_module_args(reference), mode=0)
    assert output.shape == (0, 65)
    assert output.dtype == torch.float16
    assert path == 0


def test_large_projection_high_low_path_matches_dense_oracle():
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
    )
    reference.load_state_dict(_random_state(reference))
    reference = reference.cuda().eval()
    inputs = torch.randn(256, 1024, dtype=torch.float16, device="cuda")

    with torch.inference_mode():
        expected = reference(inputs)
        actual, path = native.linear_debug(inputs, *_module_args(reference), mode=2, use_fp16_factors=True)
    assert path == 2
    assert actual.dtype == torch.float16
    ratio = _max_tolerance_ratio(actual, expected)
    assert ratio < 1.0, ratio


def test_bfloat16_two_path_case_matches_independent_dense_oracle():
    reference = _packed_reference(
        129,
        67,
        dtype=torch.bfloat16,
        target_bits=2.5,
        envelope_rank=2,
        paths=2,
    )
    inputs = torch.randn(512, 129, dtype=torch.bfloat16, device="cuda")
    weight = reference.dequantize_weight().double()
    with torch.inference_mode():
        actual, path = native.linear_debug(inputs, *_module_args(reference), use_fp16_factors=True, mode=0)
    assert path == 3
    oracle64 = F.linear(inputs.double(), weight, reference.bias.double())
    assert_mdbf_close(actual, oracle64)


def test_native_entry_rejects_invalid_arguments():
    reference = _packed_reference(67, 65, dtype=torch.float16)
    inputs = torch.randn(9, 67, dtype=torch.float16, device="cuda")
    with pytest.raises(RuntimeError, match="at most 8 rows"):
        native.linear(inputs, *_module_args(reference), use_fp16_factors=True, mode=1)

    bad_dtype = torch.randn(1, 67, dtype=torch.float64, device="cuda")
    with pytest.raises(ValueError, match="does not support input dtype"):
        native.linear(bad_dtype, *_module_args(reference), use_fp16_factors=True)

    with pytest.raises(RuntimeError, match="mode must be 0"):
        native.linear(inputs[:1], *_module_args(reference), use_fp16_factors=True, mode=4)


@pytest.mark.parametrize(
    "dtype,limit_mib",
    [(torch.float16, 90), (torch.bfloat16, 102), (torch.float32, 80)],
)
def test_native_prefill_scratch_is_bounded_and_matches_dense_oracle(dtype, limit_mib):
    module = MDBFLinear(
        1,
        2048,
        2048,
        bias=True,
        target_bits=1.5,
        envelope_rank=2,
        paths=1,
        admm_steps=0,
        register_buffers=True,
    )
    module.load_state_dict(_random_state(module))
    module = module.cuda().eval()
    inputs = torch.randn(2048, 2048, dtype=dtype, device="cuda")
    with torch.inference_mode():
        weight = module.dequantize_weight().double()
        bias = None if module.bias is None else module.bias.double()
        expected = F.linear(inputs.double(), weight, bias)
        warm, _ = native.linear_debug(inputs, *_module_args(module), use_fp16_factors=True, mode=0)
        del warm
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        base = torch.cuda.memory_allocated()
        actual, path = native.linear_debug(inputs, *_module_args(module), use_fp16_factors=True, mode=0)
        torch.cuda.synchronize()
        peak = torch.cuda.max_memory_allocated() - base
    if dtype == torch.float16:
        assert path == 2
    assert_mdbf_close(actual, expected)
    assert peak <= limit_mib * 1024 * 1024, (
        f"SM120 prefill transient scratch {peak / 1024**2:.1f} MiB exceeds the {limit_mib} MiB bound"
    )
