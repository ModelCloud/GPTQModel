# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
import subprocess
import sys
from textwrap import dedent

import pytest
import torch


def test_awq_checkpoint_inference_without_transformers(tmp_path):
    subprocess.run([sys.executable, "-c", dedent("""
        import sys

        class BlockTransformers:
            def find_spec(self, fullname, path=None, target=None):
                if fullname.split('.')[0] in {'transformers', 'gptqmodel'}:
                    raise AssertionError(f'unexpected dependency: {fullname}')

        sys.meta_path.insert(0, BlockTransformers())
        import torch
        from safetensors.torch import load_file, save_file
        from gptqmodel_torch.awq import dequantize_gemm, pack_awq
        from gptqmodel_torch.layout import is_transformers_conv1d

        layer = torch.nn.Linear(12, 16, bias=False)
        assert not is_transformers_conv1d(layer)
        x = torch.arange(24, dtype=torch.float32).view(2, 12)
        for bits in range(2, 9):
            limit = 1 << bits
            codes = torch.arange(192).reshape(12, 16) % limit
            zeros = torch.arange(48).reshape(3, 16) % limit
            scales = torch.arange(1, 49).reshape(3, 16).float() / 32
            qw, qz = pack_awq(codes, zeros, bits)
            save_file(dict(qweight=qw, qzeros=qz, scales=scales), sys.argv[1])
            state = load_file(sys.argv[1])
            decoded = dequantize_gemm(**state, bits=bits, group_size=4)
            dense = (codes - zeros.repeat_interleave(4, 0)) * scales.repeat_interleave(4, 0)
            torch.testing.assert_close(x @ decoded, x @ dense, atol=0, rtol=0)
    """), str(tmp_path / "layer.safetensors")], check=True)


def test_dense_weight_quantization_and_packed_reload_without_transformers(tmp_path):
    # Each side starts in its own interpreter, including the import blocker.
    imports = dedent("""
        import sys

        class BlockModelFrameworks:
            def find_spec(self, fullname, path=None, target=None):
                if fullname.split('.')[0] in {'transformers', 'gptqmodel'}:
                    raise AssertionError(f'unexpected dependency: {fullname}')

        sys.meta_path.insert(0, BlockModelFrameworks())
        import torch
        from safetensors import safe_open
        from safetensors.torch import save_file
        torch.manual_seed(23)
        layer = torch.nn.Linear(12, 16)
        path = sys.argv[1]
    """)
    quantize = dedent("""
        from gptqmodel_torch.awq_quantize import quantize_awq_weight
        for bits in range(2, 9):
            packed = quantize_awq_weight(layer.weight, bits=bits, group_size=4)
            save_file({**packed, 'bias': layer.bias.detach()}, f'{path}/{bits}.safetensors',
                      metadata={'bits': str(bits), 'group_size': '4'})
    """)
    infer = dedent("""
        from gptqmodel_torch.awq import awq_linear
        x = torch.randn(2, 3, 12)
        groups = layer.weight.detach().reshape(16, 3, 4)
        low = groups.amin(-1, keepdim=True).clamp(max=0)
        high = groups.amax(-1, keepdim=True).clamp(min=0)
        for bits in range(2, 9):
            with safe_open(f'{path}/{bits}.safetensors', framework='pt') as archive:
                packed = {key: archive.get_tensor(key) for key in archive.keys()}
                layout = {key: int(val) for key, val in archive.metadata().items()}
            limit = (1 << bits) - 1
            scale = (high - low).clamp(min=1e-5) / limit
            zero = (-low / scale).round().clamp(0, limit)
            codes = ((groups / scale).round() + zero).clamp(0, limit)
            reference = ((codes - zero) * scale).reshape_as(layer.weight)
            actual = awq_linear(x, **packed, **layout)
            torch.testing.assert_close(actual, torch.nn.functional.linear(x, reference, layer.bias))
    """)
    for stage in (quantize, infer):
        subprocess.run([sys.executable, "-c", imports + stage, str(tmp_path)], check=True)


@pytest.mark.parametrize(
    "device",
    ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA"))],
)
@pytest.mark.parametrize("shape", [(0, 32), (3, 0, 32)])
def test_standalone_awq_empty_inference_does_not_decode_weights(device, shape):
    from torch.utils._python_dispatch import TorchDispatchMode

    from gptqmodel_torch.awq import awq_linear

    class DenseAllocations(TorchDispatchMode):
        decoded = False

        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            if func == torch.ops.aten.empty.memory_format and tuple(args[0]) == (32, 16):
                self.decoded = True
            return func(*args, **(kwargs or {}))

    x = torch.empty(shape, dtype=torch.bfloat16, device=device)
    qweight = torch.full((32, 2), 0x33333333, dtype=torch.int32, device=device)
    qzeros = torch.zeros((1, 2), dtype=torch.int32, device=device)
    scales = torch.full((1, 16), 0.125, dtype=torch.bfloat16, device=device)
    bias = torch.arange(16, dtype=torch.float32, device=device)
    with torch.inference_mode(), DenseAllocations() as allocations:
        empty = awq_linear(x, qweight, qzeros, scales, bits=4, group_size=32, bias=bias)
    assert empty.shape == (*x.shape[:-1], 16)
    assert empty.device == x.device and empty.dtype == x.dtype
    assert not allocations.decoded

@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires CUDA"))])
def test_standalone_awq_empty_result_keeps_requested_gradients(device):
    from gptqmodel_torch.awq import awq_linear

    x = torch.empty((0, 32), dtype=torch.float16, device=device, requires_grad=True)
    qweight = torch.full((32, 2), 0x33333333, dtype=torch.int32, device=device)
    qzeros = torch.zeros((1, 2), dtype=torch.int32, device=device)
    scales = torch.full((1, 16), 0.125, dtype=torch.float16, device=device, requires_grad=True)
    bias = torch.ones(16, dtype=torch.float32, device=device, requires_grad=True)

    awq_linear(x, qweight, qzeros, scales, bits=4, group_size=32, bias=bias).sum().backward()

    assert x.grad is not None and x.grad.shape == x.shape
    torch.testing.assert_close(scales.grad, torch.zeros_like(scales), rtol=0, atol=0)
    torch.testing.assert_close(bias.grad, torch.zeros_like(bias), rtol=0, atol=0)


def test_standalone_quantization_rejects_invalid_inputs():
    import pytest
    import torch

    from gptqmodel_torch.awq import awq_linear
    from gptqmodel_torch.awq_quantize import quantize_awq_weight

    weight = torch.randn(16, 12)
    with pytest.raises(ValueError, match="divisor"):
        quantize_awq_weight(weight, group_size=5)
    with pytest.raises(ValueError, match="divisible by 8"):
        quantize_awq_weight(weight[:7], group_size=4)
    packed = quantize_awq_weight(weight, group_size=4)
    with pytest.raises(ValueError, match="Scale group count"):
        awq_linear(weight[0], **packed, group_size=6, bits=4)
    with pytest.raises(ValueError, match="Packed AWQ shapes"):
        awq_linear(weight[0], **{**packed, "qzeros": packed["qzeros"][:, :1]}, group_size=4, bits=4)
    weight[1, 2] = float("nan")
    with pytest.raises(ValueError, match="finite"):
        quantize_awq_weight(weight, group_size=4)


@pytest.mark.parametrize(
    "device",
    ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA"))],
)
def test_classic_awq_pack_does_not_gather_full_code_matrix(device):
    from torch.utils._python_dispatch import TorchDispatchMode

    from gptqmodel_torch.awq import AWQ_ORDER, pack_awq_columns

    class GatherSizes(TorchDispatchMode):
        largest = 0

        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            if func == torch.ops.aten.index.Tensor:
                self.largest = max(self.largest, args[0].numel())
            return func(*args, **(kwargs or {}))

    values = torch.arange(33 * 27, dtype=torch.int32, device=device).reshape(27, 33).T - 121
    with GatherSizes() as gathers:
        actual = pack_awq_columns(values, 4, order=AWQ_ORDER)

    expected = [
        [
            sum((int(row[start + lane]) & 15) << (4 * slot) for slot, lane in enumerate(AWQ_ORDER))
            for start in range(0, 24, 8)
        ]
        for row in values.cpu().tolist()
    ]
    assert torch.equal(actual.cpu(), torch.tensor(expected, dtype=torch.int64).int())
    assert gathers.largest < values.shape[0] * 24


def test_standalone_awq_cuda_rounds_once_after_reduction():
    import pytest
    import torch

    from gptqmodel_torch.awq import awq_linear, pack_awq

    if not torch.cuda.is_available() or torch.version.hip is not None or not torch.cuda.is_bf16_supported():
        pytest.skip("NVIDIA CUDA BF16 required")
    generator = torch.Generator(device="cuda").manual_seed(402)
    width, outputs, group = 3072, 256, 128
    codes = torch.randint(16, (width, outputs), generator=generator, device="cuda")
    zero = torch.randint(16, (width // group, outputs), generator=generator, device="cuda")
    scales = (torch.rand(zero.shape, generator=generator, device="cuda") / 128).to(torch.bfloat16)
    values = torch.randn(9, width, generator=generator, device="cuda", dtype=torch.bfloat16)
    weight = ((codes - zero.repeat_interleave(group, 0)) * scales.repeat_interleave(group, 0)).contiguous()
    packed_weight, packed_zero = pack_awq(codes, zero, 4)
    bias = torch.randn(outputs, generator=generator, device="cuda")
    with torch.inference_mode():
        for offset in (None, bias):
            if offset is None:
                expected = torch.mm(values, weight, out_dtype=torch.float32)
            else:
                expected = torch.addmm(offset, values, weight, out_dtype=torch.float32)
            actual = awq_linear(values, packed_weight, packed_zero, scales, bits=4, group_size=group, bias=offset)
            torch.testing.assert_close(actual, expected.to(values.dtype), atol=0, rtol=0)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("bits", [2, 3, 5, 6, 7, 8])
def test_generic_awq_unpack_allocates_the_requested_code_tile(device, bits):
    from torch.utils._python_dispatch import TorchDispatchMode

    from gptqmodel_torch.awq import _unpack_columnwise

    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")

    width = 207
    blocks = (width + 31) // 32
    words = torch.randint(
        -(1 << 31), (1 << 31) - 1, (3, (width * bits + 31) // 32),
        generator=torch.Generator().manual_seed(8887), dtype=torch.int32,
    )
    scalar_codes = []
    mask = (1 << bits) - 1
    for row in words.tolist():
        stream = sum((word & 0xFFFFFFFF) << (32 * index) for index, word in enumerate(row))
        scalar_codes.append([(stream >> (bits * column)) & mask for column in range(width)])
    expected = torch.tensor(scalar_codes, dtype=torch.int32)
    tile_shape = (*words.shape, 32 // bits) if bits in (2, 8) else (3, blocks, 32)

    class CodeTiles(TorchDispatchMode):
        def __init__(self):
            self.dtypes = []

        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            if func == torch.ops.aten.empty.memory_format and tuple(args[0]) == tile_shape:
                self.dtypes.append(kwargs["dtype"])
            return func(*args, **(kwargs or {}))

    with CodeTiles() as tiles:
        output = _unpack_columnwise(words.to(device), bits, width, dtype=torch.int32)
    assert torch.equal(output.cpu(), expected)
    assert tiles.dtypes == [torch.int32]


@pytest.mark.parametrize("bits", [2, 3, 5, 6, 7, 8])
@pytest.mark.parametrize("width", [1, 17, 33, 79])
@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires CUDA",
))])
def test_generic_awq_packer_matches_scalar_little_endian_words(device, bits, width):
    from gptqmodel_torch.awq import pack_awq

    mask = (1 << bits) - 1
    weights = torch.arange(width * 4, dtype=torch.int32, device=device).reshape(width, 4).T - 9
    zeros = weights[1::2]

    def oracle(values):
        result = []
        for row in values.tolist():
            stream = sum((value & mask) << (index * bits) for index, value in enumerate(row))
            words = [(stream >> offset) & 0xffffffff for offset in range(0, width * bits, 32)]
            result.append([word if word < 2**31 else word - 2**32 for word in words])
        return torch.tensor(result, dtype=torch.int32, device=device)

    reference_weight = oracle(weights)
    reference_zeros = oracle(zeros)
    original = weights.clone()
    qweight, qzeros = pack_awq(weights, zeros, bits)
    assert qweight.is_contiguous() and qzeros.is_contiguous()
    torch.testing.assert_close(weights, original, rtol=0, atol=0)
    torch.testing.assert_close(qweight, reference_weight, rtol=0, atol=0)
    torch.testing.assert_close(qzeros, reference_zeros, rtol=0, atol=0)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize(
    "dtype, scale, activation, oracle",
    [
        (torch.float16, 8192.0, 2.0**-15, 3.75),
        (torch.bfloat16, 2.0**125, 2.0**-125, 15.0),
    ],
)
def test_standalone_awq_keeps_large_decoded_weights_finite(device, dtype, scale, activation, oracle):
    from gptqmodel_torch.awq import awq_linear, pack_awq

    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    codes = torch.zeros((16, 8), dtype=torch.int32, device=device)
    codes[0] = 15
    zeros = torch.zeros((1, 8), dtype=torch.int32, device=device)
    scales = torch.full((1, 8), scale, dtype=dtype, device=device)
    qweight, qzeros = pack_awq(codes, zeros, 4)
    x = torch.zeros((1, 16), dtype=dtype, device=device)
    x[0, 0] = activation

    expected = (x.double() @ ((codes - zeros).double() * scales.double())).to(dtype)
    assert torch.equal(expected, torch.full_like(expected, oracle))
    torch.testing.assert_close(awq_linear(x, qweight, qzeros, scales, bits=4, group_size=16), expected, rtol=0, atol=0)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize(
    "dtype,bits,endpoints",
    [
        (torch.bfloat16, 2, (-2.9774707105582116e38, 4.619067285352583e37)),
        (torch.bfloat16, 3, (-2456721293312.0, 54425825574912.0)),
        (torch.bfloat16, 4, (-0.026123046875, 1.75)),
        (torch.bfloat16, 6, (-26.375, 2848.0)),
        (torch.float32, 5, (0, torch.finfo(torch.float32).max)),
        (torch.float32, 7, (0, torch.finfo(torch.float32).max)),
        (torch.float16, 2, (0, 65504)),
        (torch.float16, 5, (0, 65504)),
        (torch.float16, 4, (-23840, 65504)),
        (torch.float16, 4, (-1, 65504)),
    ],
)
def test_standalone_awq_affine_endpoint_rounding(device, dtype, bits, endpoints):
    from gptqmodel_torch.awq_quantize import quantize_awq_weight

    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")

    max_code = (1 << bits) - 1

    def stored_words(code):
        # Every output channel has the same code. The INT4 interleave therefore
        # leaves this word unchanged.
        stream = sum(code << (index * bits) for index in range(8))
        words = [(stream >> shift) & 0xffffffff for shift in range(0, 8 * bits, 32)]
        return [word if word < (1 << 31) else word - (1 << 32) for word in words]

    for sign in (-1, 1):
        weight = torch.tensor(endpoints, dtype=dtype).mul_(sign).repeat(8, 1)
        values = weight[0].tolist()
        low, high = min(0, *values), max(0, *values)
        scale = torch.tensor((high - low) / max_code, dtype=dtype)

        def decode(distance):
            return torch.tensor(distance * scale.item(), dtype=dtype).item()

        if low == 0 or high == 0:
            while abs(decode(max_code)) == float("inf"):
                scale = torch.nextafter(scale, torch.zeros_like(scale))

        zero = min(max(round(-low / scale.item()), 0), max_code)
        codes = [min(max(round(value / scale.item()) + zero, 0), max_code) for value in values]
        for index, code in enumerate(codes):
            if abs(decode(code - zero)) == float("inf"):
                codes[index] += 1 if code < zero else -1

        packed = quantize_awq_weight(weight.to(device), bits=bits, group_size=-1)
        assert torch.equal(packed["scales"].cpu(), scale.expand(1, 8))
        assert packed["qzeros"].tolist() == [stored_words(zero)]
        assert packed["qweight"].tolist() == [stored_words(code) for code in codes]


@pytest.mark.parametrize("invalid", [float("nan"), float("inf"), -float("inf")])
def test_standalone_awq_rejects_nonfinite_group_extrema(invalid):
    from gptqmodel_torch.awq_quantize import quantize_awq_weight

    weights = torch.linspace(-1, 1, 8 * 16).reshape(8, 16)
    weights[1, 3] = invalid
    with pytest.raises(ValueError, match="finite"):
        quantize_awq_weight(weights, group_size=8)


def test_standalone_awq_validation_uses_group_sized_tensors():
    from torch.utils._python_dispatch import TorchDispatchMode

    from gptqmodel_torch.awq_quantize import quantize_awq_weight

    class FiniteChecks(TorchDispatchMode):
        def __init__(self):
            self.checked_shapes = []

        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            # isfinite decomposes to abs and a comparison against infinity.
            if func == torch.ops.aten.ne.Scalar and args[1] == float("inf"):
                self.checked_shapes.append(tuple(args[0].shape))
            return func(*args, **(kwargs or {}))

    weight = torch.linspace(-1, 1, 8 * 128).reshape(8, 128)
    with FiniteChecks() as checks:
        quantize_awq_weight(weight, group_size=32)

    assert checks.checked_shapes
    assert max(torch.Size(shape).numel() for shape in checks.checked_shapes) <= 4 * weight.numel() // 32



def test_affine_endpoint_repair_keeps_decode_precision_with_wide_metadata():
    from gptqmodel_torch.awq_quantize import _awq_bound_affine_codes

    # Standalone calibration widens the metadata while accumulating errors.
    # The code still represents a grid decoded in checkpoint precision.
    codes = torch.tensor([15, 15], dtype=torch.float16)
    zeros = torch.tensor([4, 0], dtype=torch.float32)
    scales = torch.tensor([5956, 4368], dtype=torch.float32)
    expected = torch.tensor([15, 14], dtype=torch.float16)
    torch.testing.assert_close(_awq_bound_affine_codes(codes, zeros, scales, 15), expected, rtol=0, atol=0)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("dense_repair", [False, True])
def test_standalone_awq_affine_repair_limits_sparse_endpoint_checks(device, dense_repair):
    from torch.utils._python_dispatch import TorchDispatchMode

    from gptqmodel_torch.awq_quantize import quantize_awq_weight

    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")

    class DecodeChecks(TorchDispatchMode):
        def __init__(self):
            self.elements = []

        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            if func == torch.ops.aten.eq.Scalar and abs(args[1]) == float("inf"):
                self.elements.append(args[0].numel())
            return func(*args, **(kwargs or {}))

    weights = torch.tensor([-1.75, 2.0], device=device, dtype=torch.float16).repeat(8, 64)
    weights[:8 if dense_repair else 1] = weights.new_tensor([-1, 65504]).repeat(64)
    with DecodeChecks() as probe:
        packed = quantize_awq_weight(weights, bits=4, group_size=-1)

    code_word = -286331154 if dense_repair else -2
    zero_word = 0 if dense_repair else 0x77777770
    assert packed["qweight"][::2].eq(0).all()
    assert packed["qweight"][1::2].eq(code_word).all()
    assert packed["qzeros"].item() == zero_word
    scales = [4368] * 8 if dense_repair else [4368] + [0.25] * 7
    assert packed["scales"].tolist() == [scales]
    if not dense_repair:
        assert probe.elements and max(probe.elements) <= weights.shape[1]
