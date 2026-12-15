# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import math
from fractions import Fraction

import pytest
import torch

from gptqmodel.looper.awq_processor import AWQProcessor
from gptqmodel.nn_modules.qlinear.gemv_awq import AwqGEMVLinear
from gptqmodel.nn_modules.qlinear.gemv_fast_awq import AwqGEMVFastLinear, LLMAwqLinear
from gptqmodel.nn_modules.qlinear.torch_awq import AwqTorchLinear
from gptqmodel.quantization.config import FORMAT, AWQConfig
from gptqmodel.utils.packing_math import awq_packed_codes
from gptqmodel_torch.awq import awq_affine_codes, reverse_awq_order, unpack_awq


def _stub(bits=4, dynamic=None):
    class Stub:
        qcfg = AWQConfig(bits=bits, group_size=-1, sym=True, dynamic=dynamic)
        pseudo_quantize_tensor = AWQProcessor.pseudo_quantize_tensor
        _pseudo_quantize_tensor_into = AWQProcessor._pseudo_quantize_tensor_into

    return Stub()


@pytest.mark.parametrize("value", [1.0, -1.0])
def test_asymmetric_one_sided_group_preserves_constant(value):
    stub = _stub()
    stub.qcfg.group_size = 16
    stub.qcfg.sym = False

    actual, _, _ = stub.pseudo_quantize_tensor(
        torch.full((8, 16), value, dtype=torch.float16)
    )

    torch.testing.assert_close(
        actual,
        torch.full_like(actual, value),
        rtol=0,
        atol=torch.finfo(torch.float16).eps,
    )

def test_asymmetric_finite_fp16_extrema_do_not_overflow():
    stub = _stub()
    stub.qcfg.group_size = 16
    stub.qcfg.sym = False
    weight = torch.tensor(
        [-65504.0, 65504.0] * 8,
        dtype=torch.float16,
    ).repeat(8, 1)

    actual, scales, _ = stub.pseudo_quantize_tensor(weight)

    assert actual.isfinite().all()
    assert scales.isfinite().all()
    assert actual.min().item() >= torch.finfo(torch.float16).min
    assert actual.max().item() <= torch.finfo(torch.float16).max


def _boundary_row(kind: str, scale: float, width: int) -> torch.Tensor:
    half_step = torch.tensor(scale / 2, dtype=torch.float16)
    lower = torch.nextafter(half_step, torch.tensor(-torch.inf, dtype=half_step.dtype))
    upper = torch.nextafter(half_step, torch.tensor(torch.inf, dtype=half_step.dtype))
    positive = [lower.item(), half_step.item(), upper.item()]
    negative = [-value for value in reversed(positive)]
    if kind == "negative":
        values = [-65504.0, -65504.0, 0.0, -0.0, *negative]
    elif kind == "positive":
        values = [65504.0, 65504.0, 0.0, -0.0, *positive]
    elif kind == "mixed":
        values = [-65504.0, 65504.0, 0.0, -0.0, *negative, *positive]
    else:
        values = [-7.0, 8.0, 0.0, -0.0, *negative, *positive]
    return torch.tensor((values * ((width + len(values) - 1) // len(values)))[:width], dtype=torch.float16)


def _finite_code_oracle(weight: torch.Tensor, scales: torch.Tensor, zeros: torch.Tensor):
    """Choose the nearest representable reconstruction by enumerating all INT4 codes."""
    codes = torch.empty(weight.shape, dtype=torch.int32)
    decoded = torch.empty_like(weight)
    for row in range(weight.shape[0]):
        scale, zero = scales[row].item(), int(zeros[row].item())
        candidates = []
        for code in range(16):
            value = torch.tensor((code - zero) * scale, dtype=torch.float16).item()
            if math.isfinite(value):
                candidates.append((code, value))
        for col in range(weight.shape[1]):
            source = weight[row, col].item()
            # The affine tie rule rounds the zero-centered integer to even.
            code, value = min(
                candidates,
                key=lambda pair: (abs(source - pair[1]), (pair[0] - zero) & 1),
            )
            codes[row, col] = code
            decoded[row, col] = value
    return codes, decoded


def _pack_awq_oracle(codes: torch.Tensor) -> torch.Tensor:
    """Pack complete INT4 words from Python integers in the AWQ wire order."""
    rows = []
    for row in codes.tolist():
        words = []
        for start in range(0, len(row), 8):
            block = row[start:start + 8]
            words.append(sum((block[index] & 15) << (4 * slot)
                             for slot, index in enumerate((0, 2, 4, 6, 1, 3, 5, 7))))
        rows.append(words)
    return torch.tensor(rows, dtype=torch.int64).to(torch.int32)


def _unpack_awq_oracle(packed: torch.Tensor, output_width: int) -> torch.Tensor:
    codes = torch.empty((packed.shape[0], output_width), dtype=torch.int32)
    for row, words in enumerate(packed.tolist()):
        for word_index, signed_word in enumerate(words):
            word = signed_word & 0xFFFFFFFF
            for slot, index in enumerate((0, 2, 4, 6, 1, 3, 5, 7)):
                codes[row, word_index * 8 + index] = (word >> (slot * 4)) & 15
    return codes


def _staged_boundary_weights(format: FORMAT, width: int, outputs: int):
    # Expected metadata comes from the FP16 format bounds, independent of the
    # production qparam helper. One-sided 4368 would overflow at code 15;
    # mixed GEMM needs 8736, while GEMV-fast must fit its FP16 scaled offset.
    mixed_scale = 8180.0 if format in (FORMAT.GEMV_FAST, FORMAT.LLM_AWQ) else 8736.0
    negative_scale = 4352.0 if format in (FORMAT.GEMV_FAST, FORMAT.LLM_AWQ) else 4364.0
    cases = [("negative", negative_scale), ("positive", 4364.0),
             ("mixed", mixed_scale), ("ordinary", 1.0)]
    cases = (cases * ((outputs + len(cases) - 1) // len(cases)))[:outputs]
    weight = torch.stack([_boundary_row(kind, scale, width) for kind, scale in cases])
    expected_scales = torch.tensor([[scale] for _, scale in cases], dtype=torch.float16)
    expected_zeros = (-weight.amin(dim=-1, keepdim=True).double() / expected_scales.double()).round()
    expected_zeros = expected_zeros.clamp(0, 15).half()
    return weight, expected_scales, expected_zeros


def test_fp16_affine_boundary_staging_and_gemm_packed_decode_match_oracle():
    stub = _stub()
    stub.qcfg.group_size = 16
    stub.qcfg.sym = False
    stub.qcfg.format = FORMAT.GEMM
    weight, scales_ref, zeros_ref = _staged_boundary_weights(FORMAT.GEMM, 16, 8)
    codes_ref, decoded_ref = _finite_code_oracle(weight, scales_ref, zeros_ref)

    staged, scales, zeros = stub.pseudo_quantize_tensor(weight)
    in_place = torch.empty_like(weight)
    stub._pseudo_quantize_tensor_into(weight, in_place)
    assert torch.equal(scales, scales_ref)
    assert torch.equal(zeros, zeros_ref)
    torch.testing.assert_close(staged, decoded_ref, rtol=0, atol=0)
    torch.testing.assert_close(in_place, decoded_ref, rtol=0, atol=0)
    assert staged.isfinite().all()
    assert (staged.float() - weight.float()).abs().amax() <= 1.1 * scales_ref.amax()

    source = torch.nn.Linear(16, 8, bias=False, dtype=torch.float16)
    source.weight.data.copy_(staged)
    packed = AwqTorchLinear(bits=4, group_size=16, sym=False, desc_act=False,
                            in_features=16, out_features=8, dtype=torch.float16)
    packed.pack(source, scales, zeros)
    assert torch.equal(packed.qweight, _pack_awq_oracle(codes_ref.T))
    assert torch.equal(packed.qzeros, _pack_awq_oracle(zeros_ref.to(torch.int32).T))
    assert torch.equal(packed.scales, scales_ref.T)

    decoded_codes = _unpack_awq_oracle(packed.qweight, 8)
    decoded_zeros = _unpack_awq_oracle(packed.qzeros, 8)
    assert torch.equal(decoded_codes, codes_ref.T)
    assert torch.equal(decoded_zeros, zeros_ref.to(torch.int32).T)
    decoded_packed = ((decoded_codes - decoded_zeros).to(torch.float16)
                      * packed.scales.repeat_interleave(16, dim=0)).T
    torch.testing.assert_close(decoded_packed, decoded_ref, rtol=0, atol=0)
    runtime_weight = packed._dequantize_weight_for_inference(
        torch.empty(1, 16, dtype=torch.float16), dtype=torch.float16,
    )
    torch.testing.assert_close(runtime_weight.T, decoded_ref, rtol=0, atol=0)


@pytest.mark.parametrize("device, native", [
    ("cpu", False),
    pytest.param("cuda", False, marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")),
    pytest.param("cuda", True, marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")),
])
def test_awq_gemv_fast_stages_the_stored_rounded_offset(device, native):
    from gptqmodel.nn_modules.qlinear.gemv_fast_awq import AwqGEMVFastLinear, AwqGEMVFastTorchLinear
    from gptqmodel.utils.awq import awq_runtime_available, awq_runtime_error

    if native and not awq_runtime_available():
        pytest.skip(str(awq_runtime_error()))
    processor = _stub(4)
    processor.qcfg = AWQConfig(bits=4, group_size=128, sym=False, format=FORMAT.GEMV_FAST)
    weight = torch.zeros((128, 128), dtype=torch.float16, device=device)
    weight[:, 0], weight[:, 1] = -0.9, 0.65
    staged, scales, zeros = processor.pseudo_quantize_tensor(weight, group_size=128, sym=False)
    simulated = torch.empty_like(staged)
    processor._pseudo_quantize_tensor_into(weight, simulated, group_size=128, sym=False)
    source = torch.nn.Linear(128, 128, bias=False, dtype=weight.dtype, device=device)
    if processor.pack_weight is None:
        with torch.no_grad():
            source.weight.copy_(staged)
    else:
        source.weight = torch.nn.Parameter(processor.pack_weight)
    kernel_cls = AwqGEMVFastLinear if native else AwqGEMVFastTorchLinear
    kernel = kernel_cls(bits=4, group_size=128, sym=False, desc_act=False,
                        in_features=128, out_features=128, dtype=weight.dtype).to(device)
    kernel.pack(source, scales, zeros)
    codes = (weight.double() / scales.double()).round().add(zeros).clamp(0, 15)
    expected_words = _pack_gemv_fast_oracle(codes.cpu().to(torch.int32))
    torch.testing.assert_close(kernel.qweight.cpu(), expected_words, rtol=0, atol=0)
    offset = kernel.qzeros[:1].T.double()
    expected = (codes * kernel.scales[:1].T.double() + offset).to(weight.dtype)
    x = torch.zeros((2, 128), dtype=weight.dtype, device=device)
    x[0, 2] = 64
    x[1, 1] = 1
    with torch.inference_mode():
        actual = kernel(x)
    torch.testing.assert_close(actual, (x.double() @ expected.double().T).half(), rtol=0, atol=0)
    assert expected[0, 2].item() == -0.00018310546875
    torch.testing.assert_close(staged, expected, rtol=0, atol=0)
    torch.testing.assert_close(simulated, expected, rtol=0, atol=0)


def _gemv_fast_positions(input_width: int) -> list[int]:
    inner = [a * 8 + b * 2 + c for b in range(4) for a in range(4) for c in range(2)]
    ordered = [inner[start + offset] for start in range(0, 32, 8)
               for offset in (0, 2, 4, 6, 1, 3, 5, 7)]
    return [base + position for base in range(0, input_width, 32) for position in ordered]


def _pack_gemv_fast_oracle(codes: torch.Tensor) -> torch.Tensor:
    """Reference the GEMV-fast 4-row/32-column permutation with scalar words."""
    output_width, input_width = codes.shape
    positions = _gemv_fast_positions(input_width)
    words = []
    for row in range(0, output_width, 4):
        packed_row = []
        for block in range(0, input_width, 64):
            for position in range(64):
                word = 0
                for lane in range(4):
                    # The layout reshapes four 64-value row tiles into
                    # 64 halfwords, rather than interleaving whole rows.
                    flat_index = position * 4 + lane
                    source_row = row + flat_index // 64
                    source_col = positions[block + flat_index % 64]
                    word |= int(codes[source_row, source_col]) << (lane * 4)
                packed_row.append(word)
        words.append(packed_row)
    return torch.tensor(words, dtype=torch.int64).to(torch.int16)


def _unpack_gemv_fast_oracle(packed: torch.Tensor) -> torch.Tensor:
    input_width = packed.shape[1]
    positions = _gemv_fast_positions(input_width)
    codes = torch.empty((packed.shape[0] * 4, input_width), dtype=torch.int32)
    for group, packed_row in enumerate(packed.tolist()):
        for block in range(0, input_width, 64):
            for position in range(64):
                word = packed_row[block + position] & 0xFFFF
                for lane in range(4):
                    flat_index = position * 4 + lane
                    source_row = group * 4 + flat_index // 64
                    source_col = positions[block + flat_index % 64]
                    codes[source_row, source_col] = (word >> (lane * 4)) & 15
    return codes


@pytest.mark.parametrize("format,kernel", [
    (FORMAT.GEMV_FAST, AwqGEMVFastLinear),
    (FORMAT.LLM_AWQ, LLMAwqLinear),
])
def test_fp16_affine_boundary_gemv_fast_packed_decode_matches_oracle(format, kernel):
    stub = _stub()
    stub.qcfg.group_size = 128
    stub.qcfg.sym = False
    stub.qcfg.format = format
    weight, scales_ref, zeros_ref = _staged_boundary_weights(format, 128, 128)
    codes_ref, decoded_ref = _finite_code_oracle(weight, scales_ref, zeros_ref)
    staged, scales, zeros = stub.pseudo_quantize_tensor(weight)
    assert torch.equal(scales, scales_ref)
    assert torch.equal(zeros, zeros_ref)
    torch.testing.assert_close(staged, decoded_ref, rtol=0, atol=0)

    source = torch.nn.Linear(128, 128, bias=False, dtype=torch.float16)
    source.weight.data.copy_(staged)
    packed = kernel(bits=4, group_size=128, sym=False, desc_act=False,
                    in_features=128, out_features=128)
    packed.pack(source, scales, zeros)
    assert torch.equal(packed.qweight, _pack_gemv_fast_oracle(codes_ref))
    unpacked_codes = _unpack_gemv_fast_oracle(packed.qweight)
    assert torch.equal(unpacked_codes, codes_ref)
    stored_zeros = getattr(packed, packed.zeros_name)[0]
    expected_offsets = (-scales_ref.float() * zeros_ref.float()).half().flatten()
    assert torch.equal(stored_zeros, expected_offsets)
    assert torch.isfinite(packed.scales).all()
    assert torch.isfinite(stored_zeros).all()
    # Native GEMV-fast uses half FMA: code * scale + stored scaled-zero.
    decoded_packed = (unpacked_codes.float() * packed.scales[0].float()[:, None]
                      + stored_zeros.float()[:, None]).half()
    assert torch.isfinite(decoded_packed).all()
    torch.testing.assert_close(decoded_packed, decoded_ref, rtol=0, atol=0)
    assert (decoded_packed.float() - weight.float()).abs().amax() <= 1.1 * scales_ref.amax()


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires CUDA",
))])
def test_awq_affine_zero_point_uses_wide_endpoint_quotient(device):
    from gptqmodel_torch.awq_quantize import quantize_awq_weight

    weight = torch.tensor([
        [-0.1259765625, -0.1, 0.0, 0.0537109375],
        [-7.46875, 0.0, 1.0, 7.53125],
        [-7.5, 0.0, 1.0, 7.5],
        [-7.53125, 0.0, 1.0, 7.46875],
    ], device=device, dtype=torch.bfloat16).repeat(2, 1)
    packed = quantize_awq_weight(weight, group_size=-1)
    codes = _unpack_awq_oracle(packed["qweight"].cpu(), 8).T
    zeros = _unpack_awq_oracle(packed["qzeros"].cpu(), 8).T
    scale = packed["scales"].T.double()
    zero_ref = (-weight.amin(dim=1, keepdim=True).double() / scale).round().clamp(0, 15)
    code_ref = ((weight.double() / scale).round() + zero_ref).clamp(0, 15)
    assert zero_ref[:4, 0].tolist() == [11, 7, 8, 8]
    torch.testing.assert_close(zeros, zero_ref.cpu().to(zeros.dtype), rtol=0, atol=0)
    torch.testing.assert_close(codes, code_ref.cpu().to(codes.dtype), rtol=0, atol=0)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires CUDA",
))])
def test_awq_symmetric_code_rounds_on_the_stored_scale(device):
    dtype = torch.bfloat16
    weight = torch.tensor([
        [0.0, 0.03125, -0.03125, 0.048583984375, -0.048583984375, 0.0, 0.0, 0.0],
        [0.0, 4.46875, 4.5, 4.53125, -4.46875, -4.5, -4.53125, 7.0],
    ], device=device, dtype=dtype).repeat(4, 1)
    processor = _stub(4)
    staged, scales, zeros = processor.pseudo_quantize_tensor(weight, sym=True, group_size=8)
    candidate = torch.empty_like(weight)
    processor._pseudo_quantize_tensor_into(weight, candidate, sym=True, group_size=8)
    reference = (weight.double() / scales.double()).round().clamp(-7, 7)
    decoded = (reference * scales.double()).to(dtype)
    torch.testing.assert_close(staged, decoded, rtol=0, atol=0)
    torch.testing.assert_close(candidate, decoded, rtol=0, atol=0)
    source = torch.nn.Linear(8, 8, bias=False, device=device, dtype=dtype)
    with torch.no_grad():
        source.weight.copy_(staged)
    packed = AwqTorchLinear(bits=4, group_size=8, sym=True, desc_act=False,
                            in_features=8, out_features=8, dtype=dtype).to(device)
    packed.pack(source, scales, zeros)
    codes = _unpack_awq_oracle(packed.qweight.cpu(), 8).T
    torch.testing.assert_close(codes, (reference.cpu() + 8).to(codes.dtype), rtol=0, atol=0)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("bits", [3, 4, 8])
def test_standalone_rtn_checkpoint_matches_processor_grid(dtype, bits):
    from gptqmodel_torch.awq import dequantize_gemm
    from gptqmodel_torch.awq_quantize import quantize_awq_weight

    weight = torch.linspace(-7, 9, 128).reshape(16, 8).to(dtype).T
    if dtype == torch.float16:
        weight[0, :2] = torch.tensor([-65504, 65504], dtype=dtype)
    processor = _stub(bits)
    expected, scales, _ = processor.pseudo_quantize_tensor(weight, bits=bits, sym=False, group_size=-1)
    packed = quantize_awq_weight(weight, bits=bits, group_size=-1)
    torch.testing.assert_close(packed["scales"], scales.T, rtol=0, atol=0)
    decoded = dequantize_gemm(**packed, bits=bits, group_size=-1).T
    torch.testing.assert_close(decoded, expected, rtol=0, atol=0)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires CUDA",
))])
def test_awq_affine_codes_use_the_stored_grid_before_rounding(device):
    from gptqmodel_torch.awq import reverse_awq_order, unpack_awq
    from gptqmodel_torch.awq_quantize import quantize_awq_weight

    weight = torch.tensor(
        [[0.0, 0.125, 0.1259765625, 0.126953125, 0.1796875]], device=device,
        dtype=torch.bfloat16,
    ).expand(8, -1).contiguous()
    center = weight.new_tensor(7.5)
    below = torch.nextafter(center, weight.new_tensor(0))
    above = torch.nextafter(center, weight.new_tensor(15))
    weight[4:] = torch.stack((weight.new_tensor(0), below, center, above, weight.new_tensor(15)))
    packed = quantize_awq_weight(weight, group_size=-1)
    codes, zeros = unpack_awq(packed["qweight"], packed["qzeros"], 4, weight.shape[0])
    codes, zeros = reverse_awq_order(codes, zeros, 4)
    scales = packed["scales"].T
    expected = (weight.double() / scales.double()).round().clamp(0, 15)
    assert not any(zeros.flatten().tolist())
    assert expected[0].tolist() == [0, 10, 11, 11, 15]
    assert expected[4].tolist() == [0, 7, 8, 8, 15]
    torch.testing.assert_close(codes.T, expected.to(codes.dtype), rtol=0, atol=0)

    processor = _stub(4)
    staged, stage_scale, _ = processor.pseudo_quantize_tensor(weight, sym=False, group_size=-1)
    simulated = torch.empty_like(weight)
    processor._pseudo_quantize_tensor_into(weight, simulated, sym=False, group_size=-1)
    expected_decode = (expected * scales.double()).to(weight.dtype)
    torch.testing.assert_close(stage_scale, scales, rtol=0, atol=0)
    torch.testing.assert_close(staged, expected_decode, rtol=0, atol=0)
    torch.testing.assert_close(simulated, expected_decode, rtol=0, atol=0)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize(
    "dtype, values",
    [
        (torch.float16, [-132.0, 127.125, -25.90625]),
        (torch.bfloat16, [-113.5, 142.0, -25.625]),
    ],
)
def test_affine_range_is_wide_until_scale_goes_to_storage(device, dtype, values):
    from gptqmodel_torch.awq_quantize import quantize_awq_weight

    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")

    weight = torch.tensor(values + [0.0] * 29, device=device, dtype=dtype).repeat(8, 1)
    packed = quantize_awq_weight(weight, bits=4, group_size=32)
    wide = weight.double()
    scale = ((wide.amax(dim=1) - wide.amin(dim=1)) / 15).to(dtype)
    zero = (-wide.amin(dim=1) / scale.double()).round().clamp(0, 15).int()
    codes = ((wide / scale.double()[:, None]).round() + zero[:, None]).clamp(0, 15).int()
    torch.testing.assert_close(packed["scales"].squeeze(0), scale, rtol=0, atol=0)
    assert torch.equal(packed["qweight"].cpu(), _pack_awq_oracle(codes.T.cpu()))
    assert torch.equal(packed["qzeros"].cpu(), _pack_awq_oracle(zero[None].cpu()))


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_awq_module_pack_uses_zero_centered_even_ties(device):
    from gptqmodel_torch.awq_quantize import quantize_awq_weight

    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")

    source = torch.nn.Linear(16, 8, bias=False, device=device, dtype=torch.float16)
    row = [-7.0, 8.0, -0.5, 0.5, -0.50048828125, 0.50048828125] + [0.0] * 10
    with torch.no_grad():
        source.weight.copy_(torch.tensor(row, device=device))
    standalone = quantize_awq_weight(source.weight, bits=4, group_size=16)
    zeros = torch.full((8, 1), 7, dtype=torch.float16, device=device)
    kernel = AwqTorchLinear(
        bits=4, group_size=16, sym=False, desc_act=False, in_features=16, out_features=8, bias=False,
    )
    kernel.pack(source, standalone["scales"].T, zeros)
    codes = torch.tensor([0, 15, 7, 7, 6, 8] + [7] * 10).reshape(-1, 1).expand(-1, 8)
    expected = _pack_awq_oracle(codes)
    assert torch.equal(standalone["qweight"].cpu(), expected)
    assert torch.equal(kernel.qweight.cpu(), expected)
    assert torch.equal(kernel.qzeros, standalone["qzeros"])



@pytest.mark.skipif(not torch.cuda.is_available() or torch.version.hip is not None, reason="NVIDIA CUDA required")
@pytest.mark.parametrize("kernel_type", [AwqGEMVLinear, AwqGEMVFastLinear, LLMAwqLinear])
def test_native_awq_packers_use_centered_even_ties(kernel_type):
    source = torch.nn.Linear(128, 128, bias=False, device="cuda", dtype=torch.float16)
    row = [-7.0, 8.0, -0.5, 0.5, -0.50048828125, 0.50048828125] + [0.0] * 122
    with torch.no_grad():
        source.weight.copy_(torch.tensor(row, device="cuda"))
    scales = torch.ones((128, 1), dtype=torch.float16, device="cuda")
    zeros = torch.full_like(scales, 7)
    kernel = kernel_type(
        bits=4, group_size=128, sym=False, desc_act=False, in_features=128, out_features=128, bias=False,
    )
    kernel.pack(source, scales, zeros)

    expected_codes = [0, 15, 7, 7, 6, 8] + [7] * 122
    if kernel_type is AwqGEMVLinear:
        words = [
            sum(code << (slot * 4) for slot, code in enumerate(expected_codes[start:start + 8]))
            for start in range(0, 128, 8)
        ]
        expected_packed = torch.tensor(words, dtype=torch.int64).int().expand(128, -1)
    else:
        expected_packed = _pack_gemv_fast_oracle(torch.tensor(expected_codes).expand(128, -1))
    assert torch.equal(kernel.qweight.cpu(), expected_packed)

    x = torch.eye(128, device="cuda", dtype=torch.float16)[2:6].contiguous()
    expected = torch.tensor([0.0, 0.0, -1.0, 1.0], device="cuda", dtype=torch.float16).view(-1, 1)
    torch.testing.assert_close(kernel(x), expected.expand(-1, 128), rtol=0, atol=0)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("sign", [-1, 1])
def test_fp32_awq_rounds_non_ties_on_the_exact_stored_grid(device, sign):
    from gptqmodel_torch.awq_quantize import quantize_awq_weight

    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")

    midpoint_neighbor = torch.tensor(5.38023567199707, dtype=torch.float32)
    below = torch.nextafter(midpoint_neighbor, torch.tensor(-torch.inf))
    above = torch.nextafter(midpoint_neighbor, torch.tensor(torch.inf))
    row = torch.tensor([0.0, 17.934118270874023, below, midpoint_neighbor, above] + [0.0] * 27)
    weight = (row * sign).to(device).repeat(8, 1)
    packed = quantize_awq_weight(weight, bits=4, group_size=32)
    scale = packed["scales"][0, 0].item()
    assert scale == 1.1956079006195068
    zero = 0 if sign > 0 else 15
    expected = (weight.double().div(scale).round() + zero).clamp(0, 15).int()
    assert torch.equal(packed["qweight"].cpu(), _pack_awq_oracle(expected.T.cpu()))


@pytest.mark.parametrize(
    "device",
    ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="requires GPU"))],
)
def test_fp32_quotient_tiles_preserve_midpoint_codes(device):
    from gptqmodel_torch.awq_quantize import _awq_round_quotient

    numerator = torch.full((1025, 1024), 5.38023567199707, device=device, dtype=torch.float32)
    divisor = torch.full((1025, 1), 1.1956079006195068, device=device, dtype=torch.float32)

    quotient = _awq_round_quotient(numerator, divisor)

    torch.testing.assert_close(quotient, torch.full_like(numerator, 5), rtol=0, atol=0)


_FP32_FALSE_TIE_SCALE = 1.1956079006195068
_FP32_FALSE_TIE_EXTREME = 17.934118270874023
_FP32_FALSE_TIE_VALUE = 5.38023567199707


def _fp32_false_tie_grid(device: str, sign: int):
    """One-group FP32 grid whose midpoint value rounds onto the tie in FP32."""
    midpoint = torch.tensor(_FP32_FALSE_TIE_VALUE, dtype=torch.float32, device=device) * sign
    below = torch.nextafter(midpoint, torch.full_like(midpoint, -torch.inf))
    above = torch.nextafter(midpoint, torch.full_like(midpoint, torch.inf))
    row = torch.zeros(32, dtype=torch.float32, device=device)
    row[0] = 0.0
    row[1] = _FP32_FALSE_TIE_EXTREME * sign
    row[2], row[3], row[4] = below, midpoint, above
    weight = row.repeat(8, 1)
    return weight, midpoint, below, above


def _fp32_false_tie_expectation(weight, scales, zeros):
    """Codes from exact FP64 quotients on the stored grid."""
    return (weight.double().div(scales.double()).round() + zeros.double()).clamp(0, 15).to(torch.int64)


@pytest.mark.parametrize("sign", [1, -1])
@pytest.mark.parametrize(
    "device",
    ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="requires GPU"))],
)
def test_fp32_false_midpoint_packers_match_the_wide_grid(device, sign):
    from gptqmodel_torch.awq_quantize import quantize_awq_weight

    weight, midpoint, _, _ = _fp32_false_tie_grid(device, sign)
    encoder = quantize_awq_weight(weight, bits=4, group_size=32)
    scales = encoder["scales"].T.contiguous()
    scale = scales[0, 0]
    assert scale.item() == _FP32_FALSE_TIE_SCALE
    zeros = torch.full_like(scales, 0 if sign > 0 else 15)

    # Premise: the source operands are an exact FP32 tie but not an exact
    # rational midpoint, so FP32 division must not decide the code.
    assert (midpoint / scale).item() == 4.5 * sign
    assert abs((midpoint.double() / scale.double()).item()) > 4.5

    wide = _fp32_false_tie_expectation(weight, scales, zeros)
    assert wide[0, 2].item() == (4 if sign > 0 else 10)
    assert wide[0, 3].item() == (5 if sign > 0 else 10)
    assert wide[0, 4].item() == (5 if sign > 0 else 11)

    decoded_codes, _ = unpack_awq(encoder["qweight"], encoder["qzeros"], 4, 8)
    decoded_codes, _ = reverse_awq_order(decoded_codes, decoded_codes, 4)
    assert torch.equal(decoded_codes.T, wide)

    linear = torch.nn.Linear(32, 8, bias=False, dtype=torch.float32, device=device)
    linear.weight.data.copy_(weight)
    packed = AwqTorchLinear(bits=4, group_size=32, sym=False, desc_act=False,
                            in_features=32, out_features=8, bias=False)
    packed.pack(linear, scales, zeros)
    stored, stored_zeros = unpack_awq(packed.qweight, packed.qzeros, 4, 8)
    stored, stored_zeros = reverse_awq_order(stored, stored_zeros, 4)
    assert torch.equal(stored.T, wide)
    assert torch.equal(stored_zeros.T, zeros.to(torch.int64))
    assert torch.equal(packed.scales, scales.t().contiguous())


@pytest.mark.parametrize("sign", [1, -1])
@pytest.mark.parametrize(
    "device",
    ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="requires GPU"))],
)
def test_fp32_false_midpoint_code_helpers_match_the_wide_grid(device, sign):
    from gptqmodel_torch.awq_quantize import quantize_awq_weight

    weight, _, _, _ = _fp32_false_tie_grid(device, sign)
    encoder = quantize_awq_weight(weight, bits=4, group_size=32)
    scales = encoder["scales"].T.contiguous()
    zeros = torch.full_like(scales, 0 if sign > 0 else 15)
    g_idx = torch.arange(weight.shape[1], device=device) // 32
    wide = _fp32_false_tie_expectation(weight, scales, zeros)

    assert torch.equal(awq_affine_codes(weight, scales, zeros, 32, 15).to(torch.int64), wide)
    assert torch.equal(
        awq_packed_codes(weight, scales, zeros, g_idx, bits=4, scale_dtype=torch.float32).to(torch.int64), wide
    )


@pytest.mark.parametrize(
    "device",
    ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="requires GPU"))],
)
def test_fp32_false_midpoint_pack_codes_tile_large_weights(device):
    width = 1 << 18
    weight = torch.full((8, width), _FP32_FALSE_TIE_VALUE, dtype=torch.float32, device=device)
    scales = torch.full((8, width // 32), _FP32_FALSE_TIE_SCALE, dtype=torch.float32, device=device)
    zeros = torch.zeros_like(scales)

    codes = awq_affine_codes(weight, scales, zeros, 32, 15)

    assert codes.shape == weight.shape
    assert torch.equal(codes, torch.full_like(codes, 5))


@pytest.mark.parametrize(
    "device",
    ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="requires GPU"))],
)
def test_exact_half_steps_still_round_to_even_before_the_zero_point(device):
    scale = torch.ones((1, 1), dtype=torch.float32, device=device)
    zeros = torch.full_like(scale, 7.0)
    values = [-0.5, 0.5, -1.5, 1.5, 2.5, -2.5, 0.0, -0.0]
    weight = torch.tensor([values], dtype=torch.float32, device=device)
    expected = [[7, 7, 5, 9, 9, 5, 7, 7]]

    assert awq_affine_codes(weight, scale, zeros, 8, 15).tolist() == expected
    assert awq_affine_codes(
        weight.to(torch.float16), scale.to(torch.float16), zeros.to(torch.float16), 8, 15
    ).tolist() == expected


def _exact_half_even_codes(weight: torch.Tensor, scale: float, zero: int, max_code: int):
    """Round exact rational quotients half-to-even, then add the zero point."""
    codes = []
    for value in weight.flatten().tolist():
        quotient = Fraction(value) / Fraction(scale)
        floor = quotient.numerator // quotient.denominator
        remainder = quotient.numerator - floor * quotient.denominator
        twice = 2 * remainder
        code = floor + 1 if twice > quotient.denominator or (twice == quotient.denominator and floor % 2) else floor
        codes.append(min(max(code + zero, 0), max_code))
    return codes


@pytest.mark.parametrize(
    "device",
    ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="requires GPU"))],
)
def test_half_precision_operands_keep_the_fp32_quotient(device):
    values = [0.0, 0.1, 0.3, 0.5, 0.7, 1.1, -0.2, 2.0]
    weight = torch.tensor([values], dtype=torch.float16, device=device)
    scale = torch.tensor([[0.7]], dtype=torch.float16, device=device)
    zeros = torch.full_like(scale, 3)

    codes = awq_affine_codes(weight, scale, zeros, 8, 15)

    assert codes.flatten().tolist() == _exact_half_even_codes(weight, scale.item(), 3, 15)
