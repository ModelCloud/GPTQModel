# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace

import pytest
import torch

from gptqmodel.adapter.adapter import Lora
from gptqmodel.nn_modules.qlinear.aqlm_torch import AQLMLinear
from gptqmodel.quantization.aqlm_codec import pack_codebook_indices
from gptqmodel.utils.backend import BACKEND


def _make_result(
    *,
    out_features=3,
    in_features=4,
    in_group_size=2,
    num_codebooks=2,
    codebook_bits=8,
    storage_dtype=torch.float32,
):
    groups = in_features // in_group_size
    codebook_size = 1 << codebook_bits
    generator = torch.Generator().manual_seed(7)
    codebooks = torch.randn(
        (num_codebooks, codebook_size, 1, in_group_size),
        generator=generator,
        dtype=storage_dtype,
    )
    # Keep indices small so the manual oracle is easy to inspect.
    indices = torch.randint(0, min(codebook_size, 7), (out_features, groups, num_codebooks), generator=generator)
    codes = pack_codebook_indices(indices, codebook_bits)
    scales = torch.rand((out_features, 1, 1, 1), generator=generator, dtype=storage_dtype) + 0.25
    return codebooks, indices, codes, scales


def _manual_weight(codebooks, indices, scales, in_features):
    out_features, groups, num_codebooks = indices.shape
    in_group_size = codebooks.shape[-1]
    weight = torch.zeros((out_features, in_features), dtype=torch.float64)
    for out_index in range(out_features):
        for group in range(groups):
            start = group * in_group_size
            stop = start + in_group_size
            vector = torch.zeros(in_group_size, dtype=torch.float64)
            for codebook in range(num_codebooks):
                code = int(indices[out_index, group, codebook])
                vector += codebooks[codebook, code, 0].to(torch.float64)
            weight[out_index, start:stop] = vector * float(scales[out_index, 0, 0, 0])
    return weight


@pytest.mark.parametrize("codebook_bits", [8, 12, 16])
def test_aqlm_linear_pack_forward_and_dequantize_match_independent_oracle(codebook_bits):
    in_features, out_features, in_group_size = 4, 3, 2
    num_codebooks = 2
    codebooks, indices, codes, scales = _make_result(
        out_features=out_features,
        in_features=in_features,
        in_group_size=in_group_size,
        num_codebooks=num_codebooks,
        codebook_bits=codebook_bits,
    )
    bias = torch.tensor([0.25, -0.5, 1.0], dtype=torch.float32)
    source = torch.nn.Linear(in_features, out_features, bias=True, dtype=torch.float32)
    source.bias.data.copy_(bias)

    layer = AQLMLinear(
        bits=2,
        in_features=in_features,
        out_features=out_features,
        bias=True,
        backend=BACKEND.AQLM_TORCH,
        num_codebooks=num_codebooks,
        nbits_per_codebook=codebook_bits,
        in_group_size=in_group_size,
        out_group_size=1,
        dtype=torch.float32,
    )
    result = type(
        "AQLMResult",
        (),
        {"codebooks": codebooks, "codes": codes, "scales": scales, "stats": {}},
    )()
    layer.pack(linear=source, aqlm_result=result)

    x = torch.tensor([[0.5, -1.0, 0.25, 2.0], [1.0, 0.0, -0.5, 0.75]], dtype=torch.float32)
    expected_weight = _manual_weight(codebooks, indices, scales, in_features)
    expected = x.to(torch.float64) @ expected_weight.t() + bias.to(torch.float64)

    actual = layer(x)
    torch.testing.assert_close(actual, expected.to(actual.dtype), atol=2e-6, rtol=2e-6)
    torch.testing.assert_close(
        layer.dequantize().to(torch.float64),
        expected_weight,
        atol=2e-6,
        rtol=2e-6,
    )


def test_aqlm_linear_preserves_checkpoint_bytes_and_has_no_dense_cache():
    codebooks, _, codes, scales = _make_result(
        storage_dtype=torch.float16,
    )
    layer = AQLMLinear(
        bits=2,
        in_features=4,
        out_features=3,
        bias=True,
        backend=BACKEND.AQLM_TORCH,
        num_codebooks=2,
        nbits_per_codebook=8,
        in_group_size=2,
        out_group_size=1,
        dtype=torch.float16,
    )
    source = torch.nn.Linear(4, 3, bias=True, dtype=torch.float16)
    result = type(
        "AQLMResult",
        (),
        {"codebooks": codebooks, "codes": codes, "scales": scales, "stats": {}},
    )()
    layer.pack(linear=source, aqlm_result=result)

    before = {name: tensor.clone() for name, tensor in layer.named_buffers()}
    x = torch.randn(2, 4, dtype=torch.float16)
    for _ in range(3):
        layer(x)
    after = {name: tensor.clone() for name, tensor in layer.named_buffers()}
    assert before.keys() == after.keys()
    for name in before:
        assert torch.equal(before[name].view(torch.uint8), after[name].view(torch.uint8))
    assert "weight" not in layer.state_dict()

    reloaded = AQLMLinear(
        bits=2,
        in_features=4,
        out_features=3,
        bias=True,
        backend=BACKEND.AQLM_TORCH,
        num_codebooks=2,
        nbits_per_codebook=8,
        in_group_size=2,
        out_group_size=1,
        dtype=torch.float16,
        register_buffers=True,
    )
    reloaded.load_state_dict(layer.state_dict(), strict=True)
    for name in ("codebooks", "codes", "scales", "bias"):
        assert torch.equal(
            layer.state_dict()[name].view(torch.uint8),
            reloaded.state_dict()[name].view(torch.uint8),
        )


def test_aqlm_linear_rejects_unsupported_geometry_and_code_range():
    with pytest.raises(ValueError, match="positive"):
        AQLMLinear(
            bits=2,
            in_features=4,
            out_features=0,
            in_group_size=2,
            nbits_per_codebook=8,
        )
    with pytest.raises(NotImplementedError, match="divisible"):
        AQLMLinear(
            bits=2,
            in_features=5,
            out_features=2,
            in_group_size=2,
            nbits_per_codebook=8,
        )
    with pytest.raises(ValueError, match="nbits_per_codebook"):
        AQLMLinear(
            bits=2,
            in_features=4,
            out_features=2,
            in_group_size=2,
            nbits_per_codebook=7,
        )
    with pytest.raises(NotImplementedError, match="out_group_size"):
        AQLMLinear(
            bits=2,
            in_features=4,
            out_features=2,
            in_group_size=2,
            out_group_size=2,
            nbits_per_codebook=8,
        )

    codebooks = torch.zeros((2, 256, 1, 2), dtype=torch.float32)
    codes = torch.zeros((3, 2, 2), dtype=torch.int16)
    codes[0, 0, 0] = 300
    scales = torch.ones((3, 1, 1, 1), dtype=torch.float32)
    layer = AQLMLinear(
        bits=2,
        in_features=4,
        out_features=3,
        bias=False,
        backend=BACKEND.AQLM_TORCH,
        num_codebooks=2,
        nbits_per_codebook=8,
        in_group_size=2,
    )
    result = type(
        "AQLMResult",
        (),
        {"codebooks": codebooks, "codes": codes, "scales": scales, "stats": {}},
    )()
    with pytest.raises(ValueError, match="signed 8-bit"):
        layer.pack(linear=None, aqlm_result=result)

    floating_codes = type(
        "AQLMResult",
        (),
        {
            "codebooks": codebooks,
            "codes": torch.zeros((3, 2, 2), dtype=torch.float32),
            "scales": scales,
            "stats": {},
        },
    )()
    with pytest.raises(TypeError, match="integer"):
        layer.pack(linear=None, aqlm_result=floating_codes)

    integer_codebooks = type(
        "AQLMResult",
        (),
        {
            "codebooks": torch.zeros((2, 256, 1, 2), dtype=torch.int8),
            "codes": torch.zeros((3, 2, 2), dtype=torch.int16),
            "scales": scales,
            "stats": {},
        },
    )()
    with pytest.raises(TypeError, match="floating"):
        layer.pack(linear=None, aqlm_result=integer_codebooks)


def test_aqlm_linear_handles_empty_batch_and_locks_forward_dtype():
    codebooks, _, codes, scales = _make_result()
    layer = AQLMLinear(
        bits=2,
        in_features=4,
        out_features=3,
        bias=False,
        backend=BACKEND.AQLM_TORCH,
        num_codebooks=2,
        nbits_per_codebook=8,
        in_group_size=2,
        dtype=torch.float32,
    )
    result = type(
        "AQLMResult",
        (),
        {"codebooks": codebooks, "codes": codes, "scales": scales, "stats": {}},
    )()
    layer.pack(linear=None, aqlm_result=result)

    empty = layer(torch.empty(0, 4, dtype=torch.float32))
    assert empty.shape == (0, 3)
    assert empty.dtype == torch.float32

    layer(torch.ones(2, 4, dtype=torch.float32))
    with pytest.raises(RuntimeError, match="forward received"):
        layer(torch.ones(2, 4, dtype=torch.float16))


PAIRED12_LAYOUT = "paired12-v1"


def _paired12_result(out_features=3, in_features=16, in_group_size=8, storage_dtype=torch.float32):
    num_codebooks = 2
    num_groups = in_features // in_group_size
    generator = torch.Generator().manual_seed(41)
    codebooks = torch.randn(
        (num_codebooks, 1 << 12, 1, in_group_size),
        generator=generator,
        dtype=storage_dtype,
    )
    indices = torch.tensor(
        [
            [[0, 4095], [2047, 2048]],
            [[2048, 2047], [4095, 0]],
            [[1, 4094], [4094, 1]],
        ],
        dtype=torch.int64,
    )[:, :num_groups, :]
    codes = pack_codebook_indices(indices, 12, layout_version=PAIRED12_LAYOUT)
    scales = torch.rand((out_features, 1, 1, 1), generator=generator, dtype=storage_dtype) + 0.25
    return codebooks, indices, codes, scales


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_aqlm_linear_paired12_layout_forward_reload_and_bytes(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA or ROCm")
    in_features, out_features, in_group_size = 16, 3, 8
    codebooks, indices, codes, scales = _paired12_result(
        out_features=out_features,
        in_features=in_features,
        in_group_size=in_group_size,
    )
    assert codes.dtype is torch.uint8
    assert tuple(codes.shape) == (out_features, in_features // in_group_size, 3)
    assert codes.nbytes == out_features * (in_features // in_group_size) * 3

    layer = AQLMLinear(
        bits=3,
        in_features=in_features,
        out_features=out_features,
        bias=False,
        backend=BACKEND.AQLM_TORCH,
        num_codebooks=2,
        nbits_per_codebook=12,
        in_group_size=in_group_size,
        out_group_size=1,
        layout_version=PAIRED12_LAYOUT,
        dtype=torch.float32,
    )
    result = type(
        "AQLMResult",
        (),
        {"codebooks": codebooks, "codes": codes, "scales": scales, "stats": {}},
    )()
    layer.pack(linear=None, aqlm_result=result)
    layer.to(device)
    layer.DECODE_TILE_VALUES = 2 * in_features
    assert layer.codes.dtype is torch.uint8
    assert tuple(layer.codes.shape) == (out_features, in_features // in_group_size, 3)

    x = torch.tensor(
        [
            [0.5, -1.0, 0.25, 2.0, -0.5, 1.5, 0.75, -1.25, 1.0, 0.5, -0.25, 0.75, 1.5, -0.75, 0.25, -0.5],
            [1.0, 0.0, -0.5, 0.75, 0.25, -1.0, 0.5, 1.0, -0.5, 0.25, 1.0, -0.75, 0.5, -0.25, 1.0, 0.0],
        ],
        dtype=torch.float32,
    )
    expected_weight = _manual_weight(codebooks, indices, scales, in_features)
    expected = x.to(torch.float64) @ expected_weight.t()
    x = x.to(device)
    actual = layer(x)
    torch.testing.assert_close(actual.cpu(), expected.to(actual.dtype), atol=2e-6, rtol=2e-6)
    torch.testing.assert_close(
        layer.dequantize(device=torch.device(device)).cpu().to(torch.float64),
        expected_weight,
        atol=2e-6,
        rtol=2e-6,
    )

    reloaded = AQLMLinear(
        bits=3,
        in_features=in_features,
        out_features=out_features,
        bias=False,
        backend=BACKEND.AQLM_TORCH,
        num_codebooks=2,
        nbits_per_codebook=12,
        in_group_size=in_group_size,
        out_group_size=1,
        layout_version=PAIRED12_LAYOUT,
        dtype=torch.float32,
        register_buffers=True,
    ).to(device)
    reloaded.DECODE_TILE_VALUES = layer.DECODE_TILE_VALUES
    reloaded.load_state_dict(layer.state_dict(), strict=True)
    for name in ("codebooks", "codes", "scales"):
        assert torch.equal(
            layer.state_dict()[name].view(torch.uint8),
            reloaded.state_dict()[name].view(torch.uint8),
        )
    torch.testing.assert_close(reloaded(x), actual, rtol=0, atol=0)


def test_aqlm_linear_rejects_mismatched_code_layouts():
    codebooks, _, signed_codes, scales = _make_result(
        out_features=3,
        in_features=4,
        in_group_size=2,
        num_codebooks=2,
        codebook_bits=12,
        storage_dtype=torch.float32,
    )
    paired_codebooks, _, paired_codes, paired_scales = _paired12_result()
    signed_result = type(
        "AQLMResult",
        (),
        {"codebooks": codebooks, "codes": signed_codes, "scales": scales, "stats": {}},
    )()
    paired_result = type(
        "AQLMResult",
        (),
        {
            "codebooks": paired_codebooks,
            "codes": paired_codes,
            "scales": paired_scales,
            "stats": {},
        },
    )()
    paired_layer = AQLMLinear(
        bits=3,
        in_features=4,
        out_features=3,
        bias=False,
        backend=BACKEND.AQLM_TORCH,
        num_codebooks=2,
        nbits_per_codebook=12,
        in_group_size=2,
        out_group_size=1,
        layout_version=PAIRED12_LAYOUT,
        dtype=torch.float32,
    )
    with pytest.raises((TypeError, ValueError), match="paired12|uint8|codes"):
        paired_layer.pack(linear=None, aqlm_result=signed_result)

    signed_layer = AQLMLinear(
        bits=3,
        in_features=16,
        out_features=3,
        bias=False,
        backend=BACKEND.AQLM_TORCH,
        num_codebooks=2,
        nbits_per_codebook=12,
        in_group_size=8,
        out_group_size=1,
        dtype=torch.float32,
    )
    with pytest.raises((TypeError, ValueError), match="int16|codes"):
        signed_layer.pack(linear=None, aqlm_result=paired_result)


@pytest.mark.parametrize("assign", [False, True])
def test_aqlm_linear_rejects_wrong_paired12_state_dict_dtype_before_copy(assign):
    codebooks, _, codes, scales = _paired12_result()
    layer = AQLMLinear(
        bits=3, in_features=16, out_features=3, num_codebooks=2,
        nbits_per_codebook=12, layout_version=PAIRED12_LAYOUT,
        dtype=torch.float32, register_buffers=True,
    )
    before = {name: value.clone() for name, value in layer.state_dict().items()}
    state = {"codebooks": codebooks, "codes": codes, "scales": scales}
    malformed = {**state, "codes": codes.to(torch.int16) + 256}

    with pytest.raises(RuntimeError, match=r"codes.*torch.uint8.*torch.int16"):
        layer.load_state_dict(malformed, assign=assign)
    for name, value in layer.state_dict().items():
        torch.testing.assert_close(value, before[name], rtol=0, atol=0)

    layer.load_state_dict(state, assign=assign)
    for name, value in layer.state_dict().items():
        torch.testing.assert_close(value, state[name], rtol=0, atol=0)
    layer(torch.ones(1, layer.in_features))
    with pytest.raises(RuntimeError, match="first forward"):
        layer.load_state_dict(state, assign=assign)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA or ROCm")
@pytest.mark.parametrize("codebook_bits", [8, 12])
def test_aqlm_linear_accelerator_matches_cpu_oracle(codebook_bits):
    in_features, out_features, in_group_size = 16, 9, 8
    num_codebooks = 2
    codebooks, indices, codes, scales = _make_result(
        out_features=out_features,
        in_features=in_features,
        in_group_size=in_group_size,
        num_codebooks=num_codebooks,
        codebook_bits=codebook_bits,
    )
    bias = torch.linspace(-0.5, 0.5, out_features)
    source = torch.nn.Linear(in_features, out_features, bias=True)
    source.bias.data.copy_(bias)
    layer = AQLMLinear(
        bits=2,
        in_features=in_features,
        out_features=out_features,
        bias=True,
        backend=BACKEND.AQLM_TORCH,
        num_codebooks=num_codebooks,
        nbits_per_codebook=codebook_bits,
        in_group_size=in_group_size,
        out_group_size=1,
        dtype=torch.float32,
    )
    result = type(
        "AQLMResult",
        (),
        {"codebooks": codebooks, "codes": codes, "scales": scales, "stats": {}},
    )()
    layer.pack(linear=source, aqlm_result=result)
    layer.to(torch.device("cuda:0"))

    x = torch.randn(3, in_features, generator=torch.Generator().manual_seed(19))
    expected_weight = _manual_weight(codebooks, indices, scales, in_features)
    expected = (x.to(torch.float64) @ expected_weight.t() + bias.to(torch.float64)).to(torch.float32)

    actual = layer(x.to("cuda:0")).to("cpu")
    torch.testing.assert_close(actual, expected, atol=2e-6, rtol=2e-6)
    decoded = layer.dequantize(device="cpu")
    torch.testing.assert_close(decoded, expected_weight.to(torch.float32), atol=2e-6, rtol=2e-6)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_aqlm_forward_keeps_reduction_wide_under_autocast(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA or ROCm")
    layer = AQLMLinear(
        bits=1, in_features=8, out_features=1, bias=True,
        nbits_per_codebook=8, dtype=torch.float32, register_buffers=True,
    ).to(device)
    layer.codebooks[0, 0, 0, 0] = 1 + 2**-10
    layer.scales.fill_(1)
    layer.bias.fill_(-1)
    x = torch.tensor([[1 + 2**-10] + [0.0] * 7], device=device)
    expected = torch.tensor([[(1 + 2**-10)**2 - 1]], device=device)
    torch.testing.assert_close(layer(x), expected, rtol=0, atol=0)

    autocast_dtype = torch.bfloat16 if device == "cpu" else torch.float16
    with torch.autocast(device, dtype=autocast_dtype):
        torch.testing.assert_close(layer(x), expected, rtol=0, atol=0)


@pytest.mark.parametrize("tile_values", [8, 16])
def test_aqlm_lora_cancels_wide_base_without_retaining_decoded_weight(tile_values):
    layer = AQLMLinear(
        bits=1, in_features=8, out_features=2,
        nbits_per_codebook=8, dtype=torch.float16, register_buffers=True,
    )
    layer.DECODE_TILE_VALUES = tile_values
    layer.codebooks[0, 0, 0, 0] = 256
    layer.scales.fill_(1)
    lora_a = torch.zeros(8, 1, dtype=torch.float16)
    lora_a[0, 0] = 1
    layer.adapter = Lora(rank=1, lora_A=lora_a, lora_B=torch.full((1, 2), -256, dtype=torch.float16))
    x = torch.zeros((2, 8), dtype=torch.float16)
    x[:, 0] = torch.tensor([256, 1], dtype=x.dtype)
    x.requires_grad_()
    saved_shapes = []

    def record(tensor):
        saved_shapes.append(tensor.shape)
        return tensor

    with torch.autograd.graph.saved_tensors_hooks(record, lambda tensor: tensor):
        actual = layer(x)

    torch.testing.assert_close(actual, torch.zeros_like(actual), rtol=0, atol=0)
    assert not saved_shapes


@pytest.mark.parametrize("assign", [False, True])
@pytest.mark.parametrize("invalid", [-2049, 2048])
def test_aqlm_linear_rejects_out_of_range_signed12_state_before_copy(assign, invalid):
    layer = AQLMLinear(
        bits=3, in_features=16, out_features=3, num_codebooks=2,
        nbits_per_codebook=12, dtype=torch.float32, register_buffers=True,
    )
    before = {name: value.clone() for name, value in layer.state_dict().items()}
    state = {name: torch.ones_like(value) for name, value in before.items()}
    state["codes"][0, 0, 0] = invalid
    with pytest.raises(RuntimeError, match="signed 12-bit"):
        layer.load_state_dict(state, assign=assign)
    for name, value in layer.state_dict().items():
        assert torch.equal(value, before[name])

    state["codes"][0, 0] = torch.tensor([-2048, 2047])
    layer.load_state_dict(state, assign=assign)
    assert torch.equal(layer.codes, state["codes"])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA memory statistics")
def test_aqlm_load_signed_bytes_without_widening_codes():
    layer = AQLMLinear(
        bits=2, in_features=4096, out_features=1024, num_codebooks=2,
        nbits_per_codebook=8, in_group_size=8, dtype=torch.float16,
    )
    result = SimpleNamespace()
    result.codebooks = torch.ones((2, 256, 1, 8), device="cuda", dtype=torch.float16)
    result.scales = torch.ones((1024, 1, 1, 1), device="cuda", dtype=torch.float16)
    result.codes = torch.randint(-128, 128, layer.code_shape, device="cuda", dtype=torch.int8)
    result.codes[0, 0] = torch.tensor([-128, 127], device="cuda", dtype=torch.int8)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    before = torch.cuda.memory_allocated()
    layer.load_quant_result(result)
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated() - before
    assert torch.equal(layer.codes, result.codes)
    assert peak < 2 * result.codes.nbytes


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA memory statistics")
def test_aqlm_load_cpu_codes_directly_into_cuda_buffer():
    layer = AQLMLinear(
        bits=2, in_features=4096, out_features=1024, num_codebooks=2,
        nbits_per_codebook=8, in_group_size=8, dtype=torch.float16,
    )
    result = SimpleNamespace(
        codebooks=torch.ones((2, 256, 1, 8), device="cuda", dtype=torch.float16),
        scales=torch.ones((1024, 1, 1, 1), device="cpu", dtype=torch.float16),
        codes=torch.randint(-128, 128, layer.code_shape, device="cpu", dtype=torch.int8),
    )
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    before = torch.cuda.memory_allocated()
    layer.load_quant_result(result)
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated() - before
    assert layer.codes.is_cuda
    assert torch.equal(layer.codes.cpu(), result.codes)
    assert torch.equal(layer.scales.cpu(), result.scales)
    assert peak < 2 * result.codes.nbytes
