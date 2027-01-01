# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import json
import math
import weakref
from types import SimpleNamespace

import pytest
import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from tokenizers import Tokenizer, models
from torch.utils._python_dispatch import TorchDispatchMode
from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

from gptqmodel import (
    CalibrationConfig,
    CodebookConfig,
    CPTCConfig,
    CPTCodebookConfig,
    DtypeConfig,
    GPTQModel,
    HubConfig,
    OffloadConfig,
    PlacementConfig,
)
from gptqmodel.models._const import DEVICE
from gptqmodel.nn_modules.qlinear.cptc import CPTCLinear
from gptqmodel.quantization import FORMAT, METHOD, QuantizeConfig
from gptqmodel.quantization.cptc import (
    CPTC_CODEBOOK_BF16,
    CPTC_CODEBOOK_E2M5,
    CPTC_CODEBOOK_INSTREAM,
    CPTCSpec,
    _resolve_storage_device,
    decode_e2m5,
    decode_weight,
    fit_gaussian_table,
    fit_projection_codebook,
    gaussian_table,
    pack_states,
    quantize_weight,
    snap_e2m5,
    state_indices,
    unpack_states,
    viterbi_encode,
)
from gptqmodel.quantization.cptc_hessian import HessianSketch, collect_hessian_sketches
from gptqmodel.quantization.cptc_parity import encode_parity, packed_scale_codes
from gptqmodel.quantization.cptc_yaqa import (
    _wavefront_tiles,
    block_feedback,
    quantize_calibrated_weight,
    rotate_matrix,
)
from gptqmodel.utils import arch, cptc
from gptqmodel.utils.backend import BACKEND
from gptqmodel.utils.importer import select_quant_linear


def _e2m5_oracle(code):
    sign = -1 if code & 128 else 1
    exponent, fraction = divmod(code % 128, 32)
    if code % 128 == 127:
        return math.nan
    if exponent == 0:
        return sign * (fraction / 32)
    return math.ldexp(sign * (1 + fraction / 32), exponent - 1)


def _decode_oracle(packed, table, coeffs, scales, spec, in_features):
    """Decode via independent integer bitstreams and scalar E2M5 arithmetic."""
    rows = []
    coefficients = coeffs.tolist()
    lookup = [_e2m5_oracle(code) for code in table.tolist()]
    for row, row_scales in zip(packed.tolist(), scales.tolist()):
        weights = []
        for block, scale in zip(row, row_scales):
            stream = int.from_bytes(bytes(block) + bytes(block), byteorder="little")
            for t in range(spec.block_size):
                state = (stream >> (t * spec.bits)) % (2**spec.trellis_depth)
                taps = [((a * state) % 65536) // (2**spec.shift) for a in coefficients]
                index = sum(taps)
                code = lookup[index] if index < len(lookup) else -lookup[2 * len(lookup) - 2 - index]
                weights.append(code * scale)
        rows.append(weights[:in_features])
    return torch.tensor(rows, dtype=torch.float32)


def _operands(spec, k, n, *, unified=False):
    rng = torch.Generator().manual_seed(7531)
    shape = (n, spec.blocks(k))
    packed = torch.randint(256, (*shape, spec.block_bytes), dtype=torch.uint8, generator=rng)
    table = gaussian_table(spec, "cpu")
    coeffs = torch.tensor(spec.coefficients(unified=unified), dtype=torch.int32)
    scales = torch.rand(shape, generator=rng) * 0.05
    scales[0, 0] = 0
    return packed, table, coeffs, scales


def _walsh(size):
    matrix = torch.ones((1, 1), dtype=torch.float64)
    while matrix.shape[0] < size:
        matrix = torch.cat((torch.cat((matrix, matrix), dim=1), torch.cat((matrix, -matrix), dim=1)))
    return matrix / math.sqrt(size)


@pytest.fixture(scope="module")
def cptc_gpu():
    if not torch.cuda.is_available():
        pytest.skip("CPTC native kernels need a CUDA SM80+ or ROCm RDNA4 device")
    device = torch.device("cuda", torch.cuda.current_device())
    if not cptc.native_supported(device):
        pytest.skip("CPTC has native kernels for CUDA SM80+ and ROCm gfx1200/gfx1201")
    ops = cptc.native_ops(device)
    assert ops is not None, cptc._EXTENSION.last_error_message()
    return device, ops


@pytest.fixture(scope="module")
def cptc_two_accelerators():
    if torch.cuda.device_count() < 2:
        pytest.skip("CPTC cross-device storage needs two accelerator devices")
    return torch.device("cuda", 0), torch.device("cuda", 1)


@pytest.mark.parametrize("device", ("cpu", "cuda"))
@pytest.mark.parametrize("dtype", (torch.float16, torch.bfloat16, torch.float32, torch.float64))
def test_e2m5_bytes_and_rounding_boundaries(device, dtype):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("E2M5 accelerator rounding needs a CUDA or ROCm device")
    codes = torch.arange(256, dtype=torch.uint8, device=device)
    values = decode_e2m5(codes)
    expected = torch.tensor([_e2m5_oracle(code) for code in range(256)], dtype=torch.float32, device=device)
    torch.testing.assert_close(values, expected, atol=0, rtol=0, equal_nan=True)
    assert values[128].signbit() and not values[0].signbit()

    lower = torch.arange(126, dtype=torch.uint8, device=device)
    upper = lower + 1
    middle = ((expected[lower.long()] + expected[upper.long()]) / 2).to(dtype)
    before = torch.nextafter(middle, torch.full_like(middle, -math.inf))
    after = torch.nextafter(middle, torch.full_like(middle, math.inf))
    tie = torch.where(lower % 2 == 0, lower, upper)
    for points, magnitudes in ((before, lower), (middle, tie), (after, upper)):
        assert torch.equal(snap_e2m5(points), magnitudes)
        assert torch.equal(snap_e2m5(-points), magnitudes | 128)
    extremes = torch.tensor([-math.inf, -7.75, -0.0, 0.0, 7.75, math.inf], device=device, dtype=dtype)
    assert snap_e2m5(extremes).tolist() == [254, 254, 128, 0, 126, 126]


def test_snap_e2m5_fake_tensor_does_not_affect_eager():
    from torch._subclasses.fake_tensor import FakeTensorMode

    points = torch.tensor([1.0, -7.0])
    expected = torch.tensor([32, 248], dtype=torch.uint8)
    for _ in range(2):
        with FakeTensorMode():
            fake_codes = snap_e2m5(torch.empty(2))
            assert fake_codes.shape == points.shape
            assert fake_codes.dtype == torch.uint8
        assert torch.equal(snap_e2m5(points), expected)


def test_snap_e2m5_cold_graph_capture_does_not_affect_eager(monkeypatch):
    from gptqmodel.quantization import cptc as cptc_module

    if not torch.cuda.is_available():
        pytest.skip("CPTC graph capture requires a CUDA or ROCm device")
    points = torch.tensor([1.0, -7.0], device="cuda")
    expected = torch.tensor([32, 248], dtype=torch.uint8)
    original_decode = cptc_module.decode_e2m5
    builds = []

    def decode(codes):
        builds.append(codes.device)
        return original_decode(codes)

    monkeypatch.setattr(cptc_module, "decode_e2m5", decode)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = snap_e2m5(points)
    assert torch.equal(snap_e2m5(points).cpu(), expected)
    assert builds == [points.device, points.device]

    points.copy_(torch.tensor([-0.0, 0.5], device=points.device))
    graph.replay()
    assert captured.tolist() == [128, 16]


def test_fit_gaussian_table_reuses_grid_within_each_fit(monkeypatch):
    from gptqmodel.quantization import cptc as cptc_module

    original_grid = cptc_module._e2m5_grid
    builds = []

    def build_grid(*args):
        builds.append(args[0])
        return original_grid(*args)

    monkeypatch.setattr(cptc_module, "_e2m5_grid", build_grid)
    spec = CPTCSpec(bits=2, trellis_depth=2, table_q=2)
    first = fit_gaussian_table(spec, device="cpu", sample_blocks=4, rounds=6, seed=0)
    assert first.tolist() == [213, 161, 32, 84]
    assert builds == [first.device]

    second = fit_gaussian_table(spec, device="cpu", sample_blocks=4, rounds=6, seed=1)
    assert second.tolist() == [213, 159, 35, 86]
    assert builds == [first.device, second.device]


@pytest.mark.parametrize("device", ("cpu", "cuda"))
def test_fitted_bf16_replay_preserves_tiny_projection_energy(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA or ROCm")
    device = torch.device(device)
    rng = torch.Generator().manual_seed(8886)
    source = torch.randn((32, 128), generator=rng).to(device)
    tokens = torch.randn((65, 128), generator=rng).to(device).double()
    divisor = 2.0**77
    spec = CPTCSpec(bits=4, trellis_depth=4)
    options = {"device": device, "codebook_format": CPTC_CODEBOOK_BF16}
    ordinary = quantize_weight(source, spec, **options)
    tiny = quantize_weight(source / divisor, spec, **options)

    projected = tokens @ source.double().T
    expected = tokens @ decode_weight(*ordinary, spec, source.shape[1]).double().T
    actual = tokens @ (decode_weight(*tiny, spec, source.shape[1]).double() * divisor).T
    expected_loss = (expected - projected).square().sum() / projected.square().sum()
    actual_loss = (actual - projected).square().sum() / projected.square().sum()
    assert expected_loss < 0.02
    torch.testing.assert_close(actual_loss, expected_loss, rtol=0, atol=0)
    torch.testing.assert_close(tiny[0], ordinary[0], rtol=0, atol=0)
    torch.testing.assert_close(
        tiny[1].view(torch.bfloat16).float() * divisor, ordinary[1].view(torch.bfloat16).float(), rtol=0, atol=0
    )


def test_codebook_fits_keep_candidate_selection_on_the_device():
    from gptqmodel.utils.cptc import encoder_ops

    spec = CPTCSpec(bits=4, trellis_depth=4)
    weight = torch.randn(32, 128, generator=torch.Generator().manual_seed(11)).bfloat16()
    native = encoder_ops(torch.device("cpu"), bits=spec.bits, trellis_depth=spec.trellis_depth)

    def scalar_reads(run):
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as profile:
            run()
        return sum(e.count for e in profile.key_averages() if e.key == "aten::_local_scalar_dense")

    # Only the pre-loop RMS and exact-sum guards drain the stream; every candidate loss is
    # compared and selected on the device (#8669).
    reads = scalar_reads(
        lambda: fit_projection_codebook(
            weight, spec, device=torch.device("cpu"), native=native, seed=1
        )
    )
    assert reads <= 4
    assert scalar_reads(
        lambda: fit_gaussian_table(spec, device="cpu", sample_blocks=64, rounds=6, seed=0)
    ) == 0


def test_fit_gaussian_table_respects_deterministic_cuda_mode():
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA or ROCm")
    spec = CPTCSpec(bits=4, trellis_depth=4)
    options = {"device": "cuda", "sample_blocks": 96, "rounds": 5, "seed": 8785}
    enabled = torch.are_deterministic_algorithms_enabled()
    warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    try:
        torch.use_deterministic_algorithms(False)
        expected = fit_gaussian_table(spec, **options)
        torch.use_deterministic_algorithms(True)
        first = fit_gaussian_table(spec, **options)
        second = fit_gaussian_table(spec, **options)
    finally:
        torch.use_deterministic_algorithms(enabled, warn_only=warn_only)

    assert first.dtype == torch.uint8
    assert torch.unique(expected).numel() > 10
    assert torch.equal(first, expected)
    assert torch.equal(second, first)


@pytest.mark.parametrize("device", ("cpu", "cuda"))
def test_fitted_bf16_lloyd_updates_use_fixed_cell_storage(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA or ROCm")
    from gptqmodel.utils.cptc import encoder_ops

    device = torch.device(device)
    spec = CPTCSpec(bits=4, trellis_depth=4, block_size=256)
    rng = torch.Generator().manual_seed(8815)
    w = torch.randn((128, 4096), generator=rng).bfloat16().to(device)
    native = encoder_ops(device, bits=spec.bits, trellis_depth=spec.trellis_depth)
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU], record_shapes=True) as profile:
        table = fit_projection_codebook(w, spec, device=device, native=native, seed=8815)

    assert table.dtype == torch.bfloat16
    assert torch.isfinite(table).all()
    assert table.unique().numel() > 10
    shape = [96 * spec.block_size, spec.table_size]
    dense = [
        event.key for event in profile.key_averages(group_by_input_shape=True)
        if event.key in ("aten::sum", "aten::mul") and shape in event.input_shapes
    ]
    assert not dense


@pytest.mark.parametrize("device", ("cpu", "cuda"))
def test_fitted_bf16_lloyd_retains_wide_range_reduction(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA or ROCm")
    from gptqmodel.quantization.cptc import _exact_cell_sum_range

    ordinary = torch.tensor([1.0, -0.125, 0.0, 0.125], device=device)
    extreme = ordinary.clone()
    extreme[-1] = 2.0**-51
    assert _exact_cell_sum_range(ordinary, torch.float32)
    assert not _exact_cell_sum_range(extreme, torch.float32)


@pytest.mark.parametrize("bits", range(1, 7))
@pytest.mark.parametrize("block_size", (128, 256))
def test_packing_and_decoder_match_independent_oracle(bits, block_size):
    spec = CPTCSpec(bits=bits, block_size=block_size)
    k = block_size + 11
    for unified in (False, True):
        operands = _operands(spec, k, 3, unified=unified)
        states = unpack_states(operands[0], spec)
        assert torch.equal(pack_states(states, spec), operands[0])
        torch.testing.assert_close(decode_weight(*operands, spec, k), _decode_oracle(*operands, spec, k), atol=0, rtol=0)


@pytest.mark.parametrize("bits", range(1, 7))
@pytest.mark.parametrize("block_size", (128, 256))
def test_pack_states_matches_wide_word_oracle(bits, block_size):
    """The byte-sliced fast path must equal the plain shift-and-sum packing."""
    spec = CPTCSpec(bits=bits, block_size=block_size)
    states = torch.randint(0, 1 << spec.trellis_depth, (5, block_size), generator=torch.Generator().manual_seed(17))
    expected = states.reshape(5, spec.block_size // 8, 8).long() & ((1 << bits) - 1)
    code_shifts = torch.arange(8) * bits
    byte_shifts = torch.arange(bits) * 8
    words = (expected << code_shifts).sum(dim=-1, keepdim=True)
    oracle = (words >> byte_shifts).to(torch.uint8).flatten(-2)
    assert torch.equal(pack_states(states, spec), oracle)


def test_min_index_split_matches_fused_reduction_with_ties():
    from gptqmodel.quantization.cptc import _min_index

    values = torch.tensor([
        [[3.0, 1.0, 1.0], [2.0, 2.0, 0.0]],
        [[5.0, 4.0, 4.0], [7.0, 6.0, 6.0]],
    ])
    expected_values, expected_indices = values.min(dim=-1)
    actual_values, actual_indices = _min_index(values, -1)
    assert torch.equal(actual_values, expected_values)
    assert torch.equal(actual_indices, expected_indices)
    # Exercise the large-tensor branch too: both must pick the first minimum.
    large = torch.zeros((8, 2, 128, 16))
    large[..., 3] = -1.0
    large[..., 7] = -1.0
    expected_values, expected_indices = large.min(dim=-1)
    actual_values, actual_indices = _min_index(large, -1)
    assert torch.equal(actual_values, expected_values)
    assert torch.equal(actual_indices, expected_indices)


def test_scalar_trellis_threshold_and_tail_biting():
    scalar = CPTCSpec(bits=1, trellis_depth=1, table_q=1)
    midpoint = torch.tensor(0.5)
    before = torch.nextafter(midpoint, torch.tensor(0.0))
    after = torch.nextafter(midpoint, torch.tensor(1.0))
    # Make the rounding-threshold samples the first state of their own block
    # to avoid FP32 accumulation turning neighbors into path-cost ties.
    scalar_targets = torch.stack([before, midpoint, after])[:, None].repeat(1, 128)
    states = viterbi_encode(scalar_targets, torch.tensor([0.0, 1.0]), scalar)
    assert states[:, 0].tolist() == [0, 0, 1]

    spec = CPTCSpec(bits=2, trellis_depth=7)
    rng = torch.Generator().manual_seed(39)
    # A known closed path with a distinct value for every state has zero
    # distortion and is the unique optimum conditional on that same seam.
    codes = torch.randint(4, (128,), generator=rng)
    whole = sum(int(code) << (2 * t) for t, code in enumerate(codes))
    ring = whole | (whole << 256)
    path = torch.tensor([(ring >> (2 * t)) & 127 for t in range(128)], dtype=torch.int32)[None]
    codebook = (torch.randperm(128, generator=rng) - 64).float() / 32
    assert torch.equal(viterbi_encode(codebook[path.long()], codebook, spec), path)
    assert bytes(pack_states(path, spec)[0].tolist()) == whole.to_bytes(32, "little")


@pytest.mark.parametrize("device_name", ("cpu", "native"))
def test_tail_biting_optimizes_all_states_at_fixed_overlap(device_name, request):
    device, ops = request.getfixturevalue("cptc_gpu") if device_name == "native" else (torch.device("cpu"), None)
    spec = CPTCSpec(bits=3, trellis_depth=16)
    torch_rng = torch.Generator().manual_seed(617)
    targets = torch.randn((64, 128), generator=torch_rng)[[18, 36, 51]].to(device) * 2
    coefficients = torch.tensor(spec.coefficients(), dtype=torch.int32, device=device)
    states = torch.arange(65536, device=device)
    table = gaussian_table(spec, device)
    values = torch.tensor([_e2m5_oracle(v) for v in table.tolist()], device=device)
    values = torch.cat((values, -values[:-1].flip(0)))[state_indices(states, coefficients, spec.shift)]
    paths = viterbi_encode(targets, values.half() if ops else values, spec, native=ops).long()
    assert torch.equal(paths, unpack_states(pack_states(paths, spec), spec))

    # The paper's reverse recursion groups its running costs by the low
    # L-K bits. Compare the exact optimum conditioned on the encoded overlap.
    overlap = paths[:, 0] & 8191
    cost = (targets[:, -1:].double() - values.double()).square()
    high = states >> spec.bits
    cost.masked_fill_(high != overlap[:, None], math.inf)
    for target in targets[:, :-1].flip(1).T:
        best = cost.reshape(-1, 8, 8192).amin(dim=1)
        cost = best[:, high] + (target[:, None].double() - values.double()).square()
    optimum = cost.reshape(-1, 8, 8192).amin(dim=1).gather(1, overlap[:, None]).flatten()
    actual = (targets.double() - values[paths].double()).square().sum(dim=1)
    torch.testing.assert_close(actual, optimum, rtol=0, atol=1e-10)


@pytest.mark.parametrize("bits", (3, 4))
@pytest.mark.parametrize("device_name", ("cpu", "native"))
def test_block_scale_preserves_isolated_outliers(bits, device_name, request):
    device = request.getfixturevalue("cptc_gpu")[0] if device_name == "native" else torch.device("cpu")
    source = torch.nn.Linear(145, 2, bias=False, dtype=torch.bfloat16, device=device)
    with torch.no_grad():
        source.weight[0].fill_(0.125)
        source.weight[0, 0] = 64
        source.weight[0, 144] = -64
        source.weight[1].zero_()
    layer = CPTCLinear(bits, 145, 2, dtype=source.weight.dtype).to(device)
    layer.pack_original(source, device=device)
    assert layer.cptc_scale_bits[1].tolist() == [0, 0]

    # Each basis vector isolates the coefficient at one side of the stream,
    # including the last valid position in a zero-padded block.
    inputs = torch.zeros((2, 145), dtype=source.weight.dtype, device=device)
    inputs[0, 0] = inputs[1, 144] = 1
    expected = source(inputs).detach()
    with torch.inference_mode():
        result = layer(inputs)
    torch.testing.assert_close(result, expected, atol=0, rtol=0.08)


@pytest.mark.parametrize("bits", range(1, 7))
def test_native_decoder_and_encoder(cptc_gpu, bits):
    device, ops = cptc_gpu
    spec = CPTCSpec(bits=bits, block_size=256)
    k = 293
    operands = _operands(spec, k, 17, unified=bits == 4)
    actual = ops.decode(*(t.to(device) for t in operands), bits, spec.trellis_depth, spec.shift, k)
    torch.testing.assert_close(actual.cpu(), _decode_oracle(*operands, spec, k), atol=0, rtol=0)

    indices = state_indices(torch.arange(65536), operands[2], spec.shift)
    full_table = torch.tensor([_e2m5_oracle(v) for v in operands[1].tolist()])
    full_table = torch.cat((full_table, -full_table[:-1].flip(0)))
    rng = torch.Generator().manual_seed(312)
    values = torch.randn((3, 256), generator=rng)
    decoded = full_table[indices]
    torch_path = viterbi_encode(values, decoded, spec)
    gpu_path = viterbi_encode(values.to(device), decoded.to(device), spec, native=ops).cpu()
    assert torch.equal(gpu_path, torch_path)
    cached_path = viterbi_encode(values.to(device), decoded.to(device, torch.float16), spec, native=ops).cpu()
    assert torch.equal(cached_path, torch_path)
    packed = pack_states(gpu_path, spec)
    assert torch.equal(unpack_states(packed, spec), torch_path)


@pytest.mark.parametrize("dtype", (torch.float16, torch.bfloat16, torch.float32))
@pytest.mark.parametrize("rows", (1, 15, 17))
def test_native_linear_matches_fp64_and_keeps_packed_state(cptc_gpu, dtype, rows, monkeypatch):
    device, ops = cptc_gpu
    k, n = 1031, 71
    spec = CPTCSpec(bits=3, trellis_depth=10)
    layer = CPTCLinear(spec.bits, k, n, True, trellis_depth=spec.trellis_depth).to(device)
    packed, table, coefficients, scales = _operands(spec, k, n)
    for name, tensor in zip(layer.CHECKPOINT_REQUIRED_BUFFERS, (packed, table, coefficients, scales.view(torch.int32))):
        getattr(layer, name).copy_(tensor)
    layer.bias.copy_(torch.linspace(-0.10003, 0.10003, n))
    layer.post_init()
    weight = _decode_oracle(packed, table, coefficients, scales, spec, k).double()
    rng = torch.Generator().manual_seed(633)
    x = torch.randn((rows, k, 1), generator=rng).transpose(1, 2).to(dtype=dtype, device=device)
    y64 = (x.cpu().double() @ weight.T) + layer.bias.cpu().double()
    before = {name: tensor.clone() for name, tensor in layer.state_dict().items()}

    calls = []

    class NativeCalls:
        def mma(self, *args):
            calls.append("mma")
            wide = ops.mma(*args)
            torch.testing.assert_close(wide.cpu(), (y64 - layer.bias.cpu().double()).view(rows, n).float(), atol=2e-4, rtol=2e-4)
            return wide

        def decode(self, *args):
            calls.append("decode")
            return ops.decode(*args)

        def repair(self, *args):
            return ops.repair(*args)

    monkeypatch.setattr("gptqmodel.nn_modules.qlinear.cptc.native_ops", lambda _: NativeCalls())
    for _ in range(3):
        result = layer(x).cpu()
        assert result.dtype == dtype
        torch.testing.assert_close(result, y64.to(dtype), atol=2e-3, rtol=2e-3)
    expected_op = "mma" if rows <= 16 and dtype != torch.float32 else "decode"
    assert calls == [expected_op] * 3
    assert layer.state_dict().keys() == before.keys()
    for name, actual in layer.state_dict().items():
        assert torch.equal(actual, before[name])
    assert sum(t.nbytes for t in layer.list_buffers()) == sum(t.nbytes for t in before.values())
    assert not list(layer.iter_runtime_weight_tensors())
    assert not any(isinstance(value, torch.Tensor) for value in vars(layer).values())


@pytest.mark.parametrize("output_dtype", (torch.float32, torch.float16, torch.bfloat16))
@pytest.mark.parametrize("input_dtype", (torch.float32, torch.float16, torch.bfloat16))
def test_native_decode_and_repair_round_to_output_dtype(cptc_gpu, input_dtype, output_dtype):
    device, ops = cptc_gpu
    spec = CPTCSpec(bits=4, trellis_depth=8, block_size=128)
    k, n, rows = 147, 5, 3
    packed, table, coeffs, scales = _operands(spec, k, n)
    packed, table, coeffs, scales = (t.to(device) for t in (packed, table, coeffs, scales))
    expected_weight = _decode_oracle(
        packed.cpu(), table.cpu(), coeffs.cpu(), scales.cpu(), spec, k,
    )
    decoded = ops.decode(
        packed, table, coeffs, scales, spec.bits, spec.trellis_depth, spec.shift, k,
    )
    torch.testing.assert_close(decoded.cpu(), expected_weight, atol=0, rtol=0)

    rng = torch.Generator().manual_seed(917)
    x = (torch.randn((rows, k), generator=rng) * 0.125).to(
        device=device, dtype=input_dtype,
    ).contiguous()
    bias = torch.randn(n, generator=rng).to(device).contiguous()
    output = torch.full((rows, n), float("inf"), dtype=output_dtype, device=device)
    repaired = ops.repair(
        output, x, packed, table, coeffs, scales, bias,
        spec.bits, spec.trellis_depth, spec.shift,
    )
    expected = (
        x.cpu().double() @ expected_weight.double().T + bias.cpu().double()
    ).to(output_dtype)
    assert repaired.dtype == output_dtype
    torch.testing.assert_close(repaired.cpu(), expected, atol=0, rtol=0)


def test_cptc_storage_device_resolution_is_explicit():
    cpu = torch.device("cpu")
    cuda0 = torch.device("cuda:0")
    cuda1 = torch.device("cuda:1")
    assert _resolve_storage_device(cpu, cuda0, None) == cpu
    assert _resolve_storage_device(cuda1, cuda1, None) == cuda1
    assert _resolve_storage_device(cuda1, cuda0, cuda0) == cuda0
    with pytest.raises(ValueError, match="storage_device"):
        _resolve_storage_device(cuda1, cuda0, None)


def test_quantize_weight_rejects_meta_storage_device():
    spec = CPTCSpec(bits=4, trellis_depth=4)
    weight = torch.ones((1, 128))
    with pytest.raises(ValueError, match=r"storage_device.*meta"):
        quantize_weight(weight, spec, device=weight.device, storage_device="meta")

    payload = quantize_weight(weight, spec, device=weight.device, storage_device="cpu")
    assert all(tensor.device == weight.device for tensor in payload)
    packed, table, coeffs, scales = payload
    decoded = _decode_oracle(packed, table, coeffs, scales, spec, weight.shape[1])
    torch.testing.assert_close(decoded, weight, rtol=0.1, atol=0)


@pytest.mark.parametrize("value", (1e38, 3e38))
def test_block_scale_does_not_saturate_extreme_weights(value, monkeypatch):
    """The RMS scale must not be clamped below the codebook range."""
    monkeypatch.setattr("gptqmodel.utils.cptc.encoder_ops", lambda *args, **kwargs: None)
    spec = CPTCSpec(bits=4, trellis_depth=16, block_size=128)
    weight = torch.full((16, 128), value, dtype=torch.float32)

    packed, table, coeffs, scales = quantize_weight(weight, spec, device=torch.device("cpu"))
    decoded = decode_weight(packed, table, coeffs, scales, spec, weight.shape[1])

    assert bool(torch.isfinite(decoded).all())
    assert (decoded - weight).abs().div(weight).max().item() < 0.1
    assert scales.max().item() > torch.finfo(torch.float32).max / 8


def test_block_scale_rejects_weights_that_overflow_fp32(monkeypatch):
    monkeypatch.setattr("gptqmodel.utils.cptc.encoder_ops", lambda *args, **kwargs: None)
    spec = CPTCSpec(bits=4, trellis_depth=16, block_size=128)
    weight = torch.zeros((1, 128), dtype=torch.float32)
    weight[0, 0] = torch.finfo(torch.float32).max

    with pytest.raises(ValueError, match="float32 range"):
        quantize_weight(weight, spec, device=torch.device("cpu"))


def test_block_scale_rejects_unrepresentable_codebook_range():
    spec = CPTCSpec(bits=1, trellis_depth=1, table_q=1)
    table = torch.tensor([1, 0], dtype=torch.uint8)
    weight = torch.full((1, 128), 3e38, dtype=torch.float32)

    with pytest.raises(ValueError, match="float32 range"):
        quantize_weight(weight, spec, device=torch.device("cpu"), table=table)


def test_quantize_weight_payload_survives_custom_table_reuse():
    spec = CPTCSpec(bits=4, trellis_depth=4)
    table = gaussian_table(spec, "cpu")
    weight = torch.ones(1, 128)
    payload = quantize_weight(weight, spec, device=weight.device, storage_device="cpu", table=table)
    expected = _decode_oracle(*payload, spec, weight.shape[1])
    torch.testing.assert_close(expected, weight, rtol=0.1, atol=0)

    table.zero_()
    actual = _decode_oracle(*payload, spec, weight.shape[1])
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_quantize_weight_requires_storage_device_between_accelerators(cptc_two_accelerators):
    source, compute = cptc_two_accelerators
    spec = CPTCSpec(bits=4, trellis_depth=8, block_size=128)
    weight = torch.randn((8, 128), generator=torch.Generator().manual_seed(17)).to(source)
    with pytest.raises(ValueError, match="storage_device"):
        quantize_weight(weight, spec, device=compute)


@pytest.mark.parametrize("storage", ("compute", "weight", "cpu"))
def test_quantize_weight_storage_device_owns_returned_payload(cptc_two_accelerators, storage):
    source, compute = cptc_two_accelerators
    spec = CPTCSpec(bits=4, trellis_depth=8, block_size=128)
    weight = torch.randn((8, 128), generator=torch.Generator().manual_seed(29)).to(source)
    target = {"compute": compute, "weight": source, "cpu": torch.device("cpu")}[storage]

    actual = quantize_weight(weight, spec, device=compute, storage_device=target)
    assert all(tensor.device == target for tensor in actual)

    reference = quantize_weight(weight.to(compute), spec, device=compute)
    for actual_tensor, expected_tensor in zip(actual, reference):
        assert torch.equal(actual_tensor.to(compute), expected_tensor)


def test_quantize_weight_keeps_cpu_storage_for_gpu_compute(cptc_gpu):
    device, _ = cptc_gpu
    spec = CPTCSpec(bits=4, trellis_depth=8, block_size=128)
    weight = torch.randn((8, 128), generator=torch.Generator().manual_seed(31))

    actual = quantize_weight(weight, spec, device=device)
    assert all(tensor.device.type == "cpu" for tensor in actual)

    reference = quantize_weight(weight, spec, device=device, storage_device=device)
    for actual_tensor, expected_tensor in zip(actual, reference):
        assert torch.equal(actual_tensor, expected_tensor.cpu())


def test_cptc_linear_pack_reuses_encoded_storage_under_inference_mode(monkeypatch):
    source = torch.nn.Linear(145, 3, bias=False)
    layer = CPTCLinear(4, 145, 3, trellis_depth=4)
    payload = None

    def record_payload(*args, **kwargs):
        nonlocal payload
        payload = quantize_weight(*args, **kwargs)
        return payload

    monkeypatch.setattr("gptqmodel.nn_modules.qlinear.cptc.quantize_weight", record_payload)
    with torch.inference_mode():
        layer.pack_original(source)

    for name, encoded in zip(layer.checkpoint_required_buffers(), payload, strict=True):
        stored = layer.state_dict()[name]
        assert not stored.is_inference()
        assert stored.data_ptr() == encoded.data_ptr(), name

    layer.post_init()
    inputs = torch.randn((2, 145), generator=torch.Generator().manual_seed(431))
    decoded = _decode_oracle(*payload, layer.spec, source.in_features)
    expected = (inputs.double() @ decoded.double().T).float()
    torch.testing.assert_close(layer(inputs), expected, rtol=1e-6, atol=1e-6)


def test_cptc_linear_pack_uses_its_storage_target(cptc_two_accelerators):
    source_device, compute_device = cptc_two_accelerators
    source = torch.nn.Linear(128, 8, bias=False, dtype=torch.float32, device=source_device)
    layer = CPTCLinear(4, 128, 8, trellis_depth=8).to(source_device)
    layer.pack_original(source, device=compute_device)

    assert all(
        getattr(layer, name).device == source_device
        for name in layer.CHECKPOINT_REQUIRED_BUFFERS
    )
    layer.post_init()
    inputs = torch.randn((2, 128), generator=torch.Generator().manual_seed(37)).to(source_device)
    with torch.inference_mode():
        output = layer(inputs)
    assert output.device == source_device
    assert torch.isfinite(output).all()


@pytest.mark.parametrize("dtype", (torch.float16, torch.bfloat16, torch.float32))
def test_cpu_linear_fp32_bias_and_empty_input(dtype):
    layer = CPTCLinear(4, 128, 4, True)
    layer.cptc_table.fill_(32)  # +1.0 in E2M5
    layer.cptc_scale_bits.fill_(torch.tensor(1.0).view(torch.int32).item())
    layer.bias.fill_(-65535)
    x = torch.full((2, 128), 512, dtype=dtype)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        output = layer(x)
    torch.testing.assert_close(output, torch.ones((2, 4), dtype=dtype), rtol=0, atol=0)
    assert layer(x[:0]).shape == (0, 4)
    assert layer.bias.dtype == torch.float32 and layer.bias[0] == -65535


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_yaqa_fp16_rotation_keeps_finite_projection(device, request, monkeypatch):
    mma_calls = []
    if device == "cuda":
        device, ops = request.getfixturevalue("cptc_gpu")
        mma = ops.mma

        def record(*args):
            mma_calls.append(1)
            return mma(*args)

        monkeypatch.setattr(ops, "mma", record)

    layer = CPTCLinear(4, 64, 32, yaqa=True, codebook_format=CPTC_CODEBOOK_E2M5).to(device)
    layer.cptc_table.fill_(32)
    layer.cptc_packed.zero_()
    layer.cptc_coeffs.copy_(torch.tensor(layer.spec.coefficients(), device=device))
    layer.cptc_scale_bits.fill_(torch.tensor(2.0**-19).view(torch.int32).item())
    layer.cptc_input_signs.fill_(1)
    layer.cptc_output_signs.fill_(1)
    layer.post_init()

    # A constant packed matrix has just one nonzero value after inverse rotation.
    scale = math.sqrt(32 * 64) * 2.0**-19
    with torch.inference_mode():
        for rows, magnitude in ((1, 4096.0), (1, 32768.0), (17, 32768.0)):
            x = torch.full((rows, 64), magnitude, dtype=torch.float16, device=device)
            expected = torch.zeros((rows, 32), dtype=torch.float16)
            expected[:, 0] = magnitude * scale
            torch.testing.assert_close(layer(x).cpu(), expected, rtol=2e-3, atol=2e-3)
    assert len(mma_calls) == int(torch.device(device).type == "cuda")
    if torch.device(device).type == "cuda":
        with torch.inference_mode(), torch.cuda.device(device):
            x = x[:1].clone()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                captured = layer(x)
            graph.replay()
            torch.testing.assert_close(captured.cpu(), expected[:1], rtol=2e-3, atol=2e-3)
        assert len(mma_calls) == 1


@pytest.mark.parametrize(("dtype", "value", "scale"), (
    (torch.float16, 2.0**-24, 2.0**22),
    (torch.bfloat16, 2.0**-132, 2.0**127),
))
@pytest.mark.parametrize("input_steps", (1, 5))
@pytest.mark.parametrize("rows", (1, 16, 17))
@pytest.mark.parametrize("device", ("cpu", "cuda"))
def test_yaqa_underflowing_rotation_uses_wide_path(device, rows, input_steps, dtype, value, scale, request, monkeypatch):
    mma_calls = []
    if device == "cuda":
        device, ops = request.getfixturevalue("cptc_gpu")
        mma = ops.mma

        def record(*args):
            mma_calls.append(1)
            return mma(*args)

        monkeypatch.setattr(ops, "mma", record)

    layer = CPTCLinear(4, 64, 32, yaqa=True, codebook_format=CPTC_CODEBOOK_E2M5).to(device)
    layer.cptc_table.fill_(32)
    layer.cptc_packed.zero_()
    layer.cptc_coeffs.copy_(torch.tensor(layer.spec.coefficients(), device=device))
    layer.cptc_scale_bits.fill_(torch.tensor(scale).view(torch.int32).item())
    layer.cptc_input_signs.fill_(1)
    layer.cptc_output_signs.fill_(1)
    layer.post_init()

    # A one-hot row rotates into 1/sqrt(64) of its value in every component.
    # One input step narrows to zero. Five steps round to a nonzero subnormal.
    # The block scale makes both rounding errors visible in the projection.
    value *= input_steps
    onehot = torch.zeros((rows, 64), dtype=dtype, device=device)
    onehot[:, 0] = value
    expected = torch.zeros((rows, 32), dtype=dtype)
    expected[:, 0] = math.sqrt(32 * 64) * scale * value
    with torch.inference_mode():
        actual = layer(onehot)
    torch.testing.assert_close(actual.cpu(), expected, rtol=2e-3, atol=2e-3)

    if torch.device(device).type != "cuda":
        return
    assert mma_calls == []
    if rows > 16:
        return
    # A constant row keeps its rotated component representable, so it still
    # takes the native matrix-unit path and produces the same projection.
    control = torch.full((rows, 64), value, dtype=dtype, device=device)
    with torch.inference_mode():
        control_output = layer(control)
    torch.testing.assert_close(control_output.cpu(), expected, rtol=2e-3, atol=2e-3)
    assert len(mma_calls) == 1


def test_effective_bits_matches_paper_design_point(cptc_gpu):
    device, ops = cptc_gpu
    spec = CPTCSpec(bits=4, block_size=256)
    table = gaussian_table(spec, device)
    values = decode_e2m5(table)
    full_table = torch.cat((values, -values[:-1].flip(0)))
    indices = state_indices(torch.arange(65536, device=device), spec.coefficients(), spec.shift)
    decoded = full_table[indices]
    weights = torch.randn((1024, 256), generator=torch.Generator().manual_seed(12345)).to(device)
    states = viterbi_encode(weights * 2, decoded, spec, native=ops)
    mse = (decoded[states.long()] / 2 - weights).square().mean().item()
    assert -0.5 * math.log2(mse) == pytest.approx(3.934, abs=0.025)


def test_bf16_native_unscaled_dot_overflow(cptc_gpu):
    device, ops = cptc_gpu
    spec = CPTCSpec()
    packed = torch.zeros((2, 1, 64), dtype=torch.uint8, device=device)
    table = torch.full((64,), 32, dtype=torch.uint8, device=device)
    coeffs = torch.tensor(spec.coefficients(), dtype=torch.int32, device=device)
    scales = torch.full((2, 1), 2.0**-126, device=device)
    x = torch.full((1, 128), 2.0**127, dtype=torch.bfloat16, device=device)
    y = ops.mma(x, packed, table, coeffs, scales, spec.bits, spec.trellis_depth, spec.shift)
    torch.testing.assert_close(y.cpu(), torch.full((1, 2), 256.0), rtol=0, atol=0)


@pytest.mark.parametrize("device", ("cpu", "cuda"))
@pytest.mark.parametrize("rows", (1, 16, 17))
@pytest.mark.parametrize("codebook_format", (CPTC_CODEBOOK_E2M5, CPTC_CODEBOOK_BF16))
def test_bf16_finite_bias_cancels_fp32_product_overflow(device, rows, codebook_format):
    if device == "cuda":
        if not torch.cuda.is_available():
            pytest.skip("CUDA unavailable")
        if not cptc.native_supported(torch.device("cuda", torch.cuda.current_device())):
            pytest.skip("CPTC native kernels require CUDA SM80+ or ROCm RDNA4")
    layer = CPTCLinear(4, 128, 4, bias=True, codebook_format=codebook_format).to(device)
    if codebook_format == CPTC_CODEBOOK_E2M5:
        layer.cptc_table.fill_(32)  # +1.0 in E2M5
        layer.cptc_scale_bits.fill_(torch.tensor(8.0).view(torch.int32).item())
    else:
        layer.cptc_table.fill_(torch.tensor(8.0, dtype=torch.bfloat16).view(torch.int16).item())
    layer.cptc_packed.zero_()
    layer.cptc_coeffs.copy_(torch.tensor(layer.spec.coefficients(), device=device))
    # Every row sums 128 * 8 * 2**118 = 2**128, which overflows FP32. The
    # stored bias brings the exact result back to 2**120, which fits BF16.
    layer.bias.fill_(-(2.0**128 - 2.0**120))
    layer.post_init()
    x = torch.full((rows, 128), 2.0**118, dtype=torch.bfloat16, device=device)
    expected = torch.full((rows, 4), 2.0**120, dtype=torch.bfloat16, device=device)
    with torch.inference_mode():
        actual = layer(x)
    assert actual.dtype == torch.bfloat16
    assert torch.isfinite(actual).all()
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_cptc_rejects_wide_bias_dtype():
    with pytest.raises(ValueError, match="bias dtype"):
        CPTCLinear(4, 128, 4, bias=True, bias_dtype=torch.float64)


def test_cptc_pack_rejects_fp64_bias_without_changing_buffers():
    source = torch.nn.Linear(128, 4, bias=True)
    source.bias = torch.nn.Parameter(
        torch.full((4,), -(2.0**127 - 2.0**100), dtype=torch.float64),
        requires_grad=False,
    )
    layer = CPTCLinear(4, 128, 4, bias=True)
    before = {name: tensor.clone() for name, tensor in layer.state_dict().items()}

    with pytest.raises(ValueError, match="bias dtype"):
        layer.pack_original(source)

    after = layer.state_dict()
    assert after.keys() == before.keys()
    for name, tensor in before.items():
        assert torch.equal(after[name], tensor)


def test_cptc_install_rejects_fp64_bias_without_changing_buffers():
    from gptqmodel.nn_modules.qlinear.cptc import encode_cptc_pack

    source = torch.nn.Linear(128, 4, bias=True)
    layer = CPTCLinear(4, 128, 4, bias=True)
    result = encode_cptc_pack(layer.pack_job(source.weight.detach(), device=torch.device("cpu")))
    bad_source = torch.nn.Linear(128, 4, bias=True)
    bad_source.bias = torch.nn.Parameter(
        torch.full((4,), 1.0 + 2.0**-30, dtype=torch.float64),
        requires_grad=False,
    )
    before = {name: tensor.clone() for name, tensor in layer.state_dict().items()}

    with pytest.raises(ValueError, match="bias dtype"):
        layer.install_pack_tensors(result, bad_source)

    after = layer.state_dict()
    assert after.keys() == before.keys()
    for name, tensor in before.items():
        assert torch.equal(after[name], tensor)


@pytest.mark.parametrize("device", ("cpu", "cuda"))
def test_cptc_fp64_bias_is_rejected_before_forward(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    layer = CPTCLinear(
        4, 128, 4, bias=True, codebook_format=CPTC_CODEBOOK_BF16, dtype=torch.bfloat16
    ).to(device)
    layer.cptc_packed.zero_()
    layer.cptc_table.fill_(torch.tensor(4.0, dtype=torch.bfloat16).view(torch.int16).item())
    layer.cptc_coeffs.copy_(torch.tensor(layer.spec.coefficients(), device=device))
    bias64 = torch.full(
        (4,), -(2.0**127 - 2.0**100), dtype=torch.float64, device=device
    )

    layer.bias = bias64
    with pytest.raises(ValueError, match="bias dtype"):
        layer.post_init()

    layer.bias = torch.zeros(4, dtype=torch.float32, device=device)
    layer.post_init()
    layer.bias = bias64
    x = torch.zeros((1, 128), dtype=torch.bfloat16, device=device)
    x[0, 0] = 2.0**125
    with pytest.raises(ValueError, match="bias dtype"):
        layer(x)


def test_cptc_load_state_dict_rejects_fp64_bias():
    source = CPTCLinear(4, 128, 4, bias=True)
    state = {name: tensor.clone() for name, tensor in source.state_dict().items()}
    state["bias"] = torch.full((4,), 1.0 + 2.0**-30, dtype=torch.float64)
    target = CPTCLinear(4, 128, 4, bias=True)

    with pytest.raises(ValueError, match="bias dtype"):
        target.load_state_dict(state, strict=True)


@pytest.mark.parametrize("rows", (1, 17))
def test_bf16_instream_scales_recover_cancelled_fp32_overflow(cptc_gpu, rows):
    device, ops = cptc_gpu
    bits, block_size, depth = 4, 128, 16
    spec = CPTCSpec(bits, depth, block_size=block_size)
    codes = torch.tensor([[128, 128]] * 4, dtype=torch.uint8, device=device)
    values = torch.ones(1 << depth, device=device)
    packed = pack_states(encode_parity(torch.zeros((4, block_size), device=device), values, spec, ops, codes), spec)
    layer = CPTCLinear(
        bits,
        block_size,
        4,
        bias=True,
        trellis_depth=depth,
        block_size=block_size,
        codebook_format=CPTC_CODEBOOK_INSTREAM,
    ).to(device)
    layer.cptc_packed.copy_(packed.reshape_as(layer.cptc_packed))
    layer.cptc_table.fill_(32)  # +1.0 in E2M5
    layer.cptc_coeffs.copy_(torch.tensor(spec.coefficients(), device=device))
    layer.cptc_scale_anchor_bits.view(torch.float32).fill_(1.0)
    layer.post_init()
    sum_codes = layer.dequantize_weight()[0].double().sum().item()
    x = torch.full((rows, block_size), 2.0**118, dtype=torch.bfloat16, device=device)
    target_dot = 2.0**128 + 2.0**118
    layer.cptc_scale_anchor_bits.view(torch.float32).fill_(target_dot / (2.0**118 * sum_codes))
    layer.bias.fill_(-(target_dot - 2.0**120))
    layer.post_init()
    with torch.inference_mode():
        actual = layer(x)
    weight = layer.dequantize_weight()
    expected = (x.double() @ weight.double().T + layer.bias.double()).to(torch.bfloat16)
    assert torch.isfinite(actual).all()
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_config_format_resolution_and_architecture(monkeypatch):
    raw = CPTCConfig(bits=4, trellis_depth=9, block_size=256, offload=OffloadConfig(enabled=False)).to_dict()
    assert raw["codebook"] == {"format": CPTC_CODEBOOK_BF16}
    assert "codebook_format" not in raw
    parsed = QuantizeConfig.from_quant_config(raw)
    assert (parsed.method, parsed.format) == (METHOD.CPTC, FORMAT.CPTC)
    assert parsed.quant_linear_init_kwargs()["block_size"] == 256
    assert isinstance(parsed.codebook, CodebookConfig)
    assert parsed.codebook == CPTCodebookConfig()
    assert parsed.quant_linear_init_kwargs()["codebook_format"] == CPTC_CODEBOOK_BF16
    raw.pop("codebook")
    assert QuantizeConfig.from_quant_config(raw).codebook == CPTCodebookConfig(format=CPTC_CODEBOOK_E2M5)
    raw["codebook_format"] = CPTC_CODEBOOK_BF16
    assert QuantizeConfig.from_quant_config(raw).codebook == CPTCodebookConfig()
    assert parsed.uses_weight_only_lifecycle()
    with pytest.raises(ValueError, match="codebook format"):
        CPTCConfig(codebook={"format": "fp16"}, offload=OffloadConfig(enabled=False))
    with pytest.raises(TypeError, match="CPTCodebookConfig"):
        CPTCConfig(codebook=CodebookConfig(format="generic"), offload=OffloadConfig(enabled=False))
    with pytest.raises(ValueError, match="trellis_depth"):
        CPTCConfig(bits=4, trellis_depth=3, offload=OffloadConfig(enabled=False))
    with pytest.raises(ValueError, match="group_size"):
        CPTCConfig(group_size=128, offload=OffloadConfig(enabled=False))
    kernel = select_quant_linear(bits=4, group_size=-1, desc_act=False, sym=True,
                                 backend=BACKEND.AUTO, format=FORMAT.CPTC, quant_method=METHOD.CPTC,
                                 pack=True, device=DEVICE.CPU, pack_dtype=torch.int32)
    assert kernel is CPTCLinear

    fake_arches = {0: "gfx942", 1: "gfx1201"}
    from gptqmodel.utils import native_support

    monkeypatch.setattr(native_support, "normalize_device", lambda _: DEVICE.ROCM)
    monkeypatch.setattr(cptc.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(native_support, "rocm_arch", lambda device: fake_arches[device.index])
    arch.clear_arch_cache()
    assert not cptc.native_supported(torch.device("cpu"))
    assert not cptc.native_supported(torch.device("cuda:0"))
    assert cptc.native_supported(torch.device("cuda:1"))


@pytest.mark.parametrize(("pack_on_gpu", "yaqa", "codebook"), (
    pytest.param(False, False, None, id="direct-cpu-encode"),
    pytest.param(True, False, None, id="direct-native-encode"),
    pytest.param(False, True, None, id="yaqa-cpu-encode"),
    pytest.param(True, True, None, id="yaqa-native-encode"),
    pytest.param(False, False, CPTC_CODEBOOK_E2M5, id="legacy-implicit-codebook"),
    pytest.param(False, False, CPTC_CODEBOOK_INSTREAM, id="instream-direct"),
    pytest.param(True, True, CPTC_CODEBOOK_INSTREAM, id="instream-yaqa-native"),
))
def test_gptqmodel_cptc_save_reload_and_resave(tmp_path, pack_on_gpu, yaqa, codebook, request, monkeypatch):
    dense, quantized = tmp_path / "dense", tmp_path / "quantized"
    config = LlamaConfig(vocab_size=32, hidden_size=128, intermediate_size=128, num_hidden_layers=1,
                         num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=32,
                         attention_bias=True)
    torch.manual_seed(415)
    original = LlamaForCausalLM(config)
    original.get_submodule("model.layers.0.self_attn.q_proj").bias.data.fill_(0.10003)
    name = "model.layers.0.self_attn.q"
    original.save_pretrained(dense)
    tokenizer = Tokenizer(models.WordLevel({"[UNK]": 0, "x": 1}, unk_token="[UNK]"))
    PreTrainedTokenizerFast(tokenizer_object=tokenizer, unk_token="[UNK]").save_pretrained(dense)
    pack_device = request.getfixturevalue("cptc_gpu")[0] if pack_on_gpu else torch.device("cpu")
    if not pack_on_gpu:
        # Keep the encoder spy in the process that runs the CPU encode.
        monkeypatch.setattr(
            "gptqmodel.utils.threadx.cpu_pack_workers",
            lambda total=None, *, workers=None: 1,
        )
    instream = codebook == CPTC_CODEBOOK_INSTREAM
    legacy = codebook == CPTC_CODEBOOK_E2M5
    depth = 16 if instream and pack_on_gpu else 8
    qcfg = CPTCConfig(bits=4, trellis_depth=depth, yaqa=yaqa, offload=OffloadConfig(enabled=False), placement=PlacementConfig(device=pack_device, compute_device_filter=lambda devices: [d for d in devices if d == pack_device]),
                      dynamic={r"+:.*\.self_attn\.q$": {"bits": 3}},
                      **({"codebook": CPTCodebookConfig(format=codebook)} if codebook else {}))
    model = GPTQModel.load(str(dense), quantization=qcfg, dtypes=DtypeConfig(compute=torch.float32))
    encoder_calls = []

    def encode(blocks, decoded, spec, *, native):
        encoder_calls.append((blocks.device, native is not None))
        return viterbi_encode(blocks, decoded, spec, native=native)

    monkeypatch.setattr("gptqmodel.quantization.cptc.viterbi_encode", encode)
    calibration = CalibrationConfig(dataset=[[1, 3, 5, 7, 9]], min_length=1) if yaqa else None
    if yaqa:
        with pytest.raises(ValueError, match="CalibrationConfig.dataset is required"):
            model.quantize()
        assert not encoder_calls
    model.quantize(calibration)
    expected_native = pack_on_gpu or (pack_device.type == "cpu" and cptc.cpu_ops() is not None)
    if not instream:
        assert encoder_calls and set(encoder_calls) == {(pack_device, expected_native)}
    model.save(str(quantized))

    checkpoint = quantized / "model.safetensors"
    payload = load_file(checkpoint)
    expected_format = codebook or CPTC_CODEBOOK_BF16
    assert payload[f"{name}.cptc_table"].dtype == (torch.int16 if codebook is None else torch.uint8)
    assert (f"{name}.cptc_scale_bits" in payload) == legacy
    assert (f"{name}.cptc_scale_anchor_bits" in payload) == instream
    if instream:
        assert payload[f"{name}.cptc_scale_anchor_bits"].shape == ()
        assert payload[f"{name}.cptc_packed"].numel() * 8 == 128 * 128 * 3
    with safe_open(checkpoint, framework="pt") as handle:
        metadata = handle.metadata()
    assert metadata["cptc_codebook_format"] == expected_format
    sidecar = quantized / "quantize_config.json"
    serialized = json.loads(sidecar.read_text())
    assert serialized["codebook"] == {"format": expected_format}
    assert "codebook_format" not in serialized
    if legacy:
        # Older checkpoints carry neither the sidecar nor header marker.
        del serialized["codebook"]
        sidecar.write_text(json.dumps(serialized))
        main_config = quantized / "config.json"
        serialized = json.loads(main_config.read_text())
        serialized["quantization_config"].pop("codebook", None)
        main_config.write_text(json.dumps(serialized))
        del metadata["cptc_codebook_format"]
        save_file(payload, checkpoint, metadata=metadata)

    load_options = {'placement': PlacementConfig(plan='cpu'), 'dtypes': DtypeConfig(compute=torch.bfloat16), 'hub': HubConfig(offline=True)}
    reloaded = GPTQModel.load(str(quantized), **load_options)
    resaved = tmp_path / "resaved"
    reloaded.save(str(resaved))
    restored = GPTQModel.load(str(resaved), **load_options)
    for loaded in (reloaded, restored):
        projection = loaded.model.get_submodule(name)
        assert type(projection) is CPTCLinear and projection.bits == 3
        assert projection.codebook_format == expected_format
        assert projection.yaqa == yaqa
        source = model.model.get_submodule(name)
        for key, tensor in source.state_dict().items():
            restored_tensor = projection.state_dict()[key]
            assert tensor.dtype == restored_tensor.dtype
            assert torch.equal(tensor, restored_tensor)

    ids = torch.tensor([[1, 3, 5, 7]])
    with torch.inference_mode():
        expected = reloaded.model(input_ids=ids, use_cache=False).logits
        actual = restored.model(input_ids=ids, use_cache=False).logits
    assert torch.isfinite(expected).all()
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    assert {key: metadata[key] for key in ("format", "quant_method", "cptc_depth", "cptc_block_size")} == {
        "format": "pt", "quant_method": "cptc", "cptc_depth": str(depth), "cptc_block_size": "128",
    }
    deleted = "cptc_scale_anchor_bits" if instream else ("cptc_input_signs" if yaqa else "cptc_packed")
    payload.pop(f"{name}.{deleted}")
    save_file(payload, checkpoint, metadata={"format": "pt"})
    with pytest.raises(ValueError, match=f"Missing required.*{deleted}"):
        GPTQModel.load(str(quantized), **load_options)


def test_gpu_only_cptc_quantization_leaves_cpu_workers_idle(tmp_path, cptc_gpu, monkeypatch):
    from gptqmodel.utils import threadx

    device, _ = cptc_gpu
    config = LlamaConfig(
        vocab_size=32, hidden_size=128, intermediate_size=128, num_hidden_layers=1,
        num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=32,
    )
    LlamaForCausalLM(config).save_pretrained(tmp_path)
    tokenizer = Tokenizer(models.WordLevel({"[UNK]": 0, "x": 1}, unk_token="[UNK]"))
    PreTrainedTokenizerFast(tokenizer_object=tokenizer, unk_token="[UNK]").save_pretrained(tmp_path)
    qcfg = CPTCConfig(
        placement=PlacementConfig(device=device, compute_device_filter=lambda devices: [candidate for candidate in devices if candidate == device]), trellis_depth=8, offload=OffloadConfig(enabled=False),
    )
    model = GPTQModel.load(str(tmp_path), quantization=qcfg, dtypes=DtypeConfig(compute=torch.float32))

    pack_calls = []
    pool_calls = []

    def encode(blocks, decoded, spec, *, native):
        pack_calls.append((blocks.device, native is not None))
        return viterbi_encode(blocks, decoded, spec, native=native)

    def observe_pool(action, original):
        def spy(*args, **kwargs):
            pool_calls.append(action)
            return original(*args, **kwargs)

        return spy

    monkeypatch.setattr("gptqmodel.quantization.cptc.viterbi_encode", encode)
    for action in ("prewarm_cpu_process_pool", "shutdown_cpu_process_pool"):
        monkeypatch.setattr(threadx, action, observe_pool(action, getattr(threadx, action)))
    model.quantize()

    assert pack_calls and set(pack_calls) == {(device, True)}
    assert isinstance(model.model.get_submodule("model.layers.0.self_attn.q"), CPTCLinear)
    assert pool_calls == []


@pytest.mark.parametrize(("bits", "block_size", "depth", "accelerated"), (
    (1, 128, 9, False), (3, 128, 8, False), (4, 256, 8, False), (3, 256, 16, True), (4, 128, 16, True),
))
def test_instream_scale_trellis_roundtrip_and_decode(bits, block_size, depth, accelerated, request):
    device, ops = request.getfixturevalue("cptc_gpu") if accelerated else (torch.device("cpu"), None)
    spec = CPTCSpec(bits, depth, block_size=block_size)
    rng = torch.Generator(device=device).manual_seed(894)
    targets = torch.randn((1, block_size), generator=rng, device=device)
    values = torch.linspace(-4, 4, 1 << depth, device=device)
    if accelerated:
        values = values.half()
    codes = torch.tensor([[95, 173, 0, 128][:block_size // 64]], dtype=torch.uint8, device=device)
    paths = encode_parity(targets, values, spec, ops, codes)
    packed = pack_states(paths, spec)
    torch.testing.assert_close(paths.long(), unpack_states(packed, spec).long(), rtol=0, atol=0)
    stream = packed[0].cpu().tolist()
    parity = [sum(byte.bit_count() for byte in stream[i:i + bits]) % 2 for i in range(0, len(stream), bits)]
    observed = [sum(parity[i + j] << j for j in range(8)) for i in range(0, len(parity), 8)]
    assert observed == codes[0].tolist()
    assert torch.equal(packed_scale_codes(packed, bits), codes)
    if accelerated:
        exact = ops.encode_parity(targets, values, bits, codes, True)
        prepared = ops.prepare_encode_table(values, bits)
        assert torch.equal(ops.encode(targets, prepared, bits), ops.encode(targets, values, bits))
        assert torch.equal(encode_parity(targets, values, spec, ops, codes, prepared), paths)
        assert torch.equal(ops.encode_parity(targets, prepared, bits, codes, True), exact)
        torch.testing.assert_close(exact.long(), unpack_states(pack_states(exact, spec), spec).long())
        assert torch.equal(packed_scale_codes(pack_states(exact, spec), bits), codes)

    layer = CPTCLinear(
        bits, block_size - 11, 1, block_size=block_size, trellis_depth=depth, codebook_format=CPTC_CODEBOOK_INSTREAM,
    ).to(device)
    layer.cptc_packed.copy_(packed.reshape_as(layer.cptc_packed))
    layer.cptc_table.copy_(gaussian_table(spec, device))
    layer.cptc_coeffs.copy_(torch.tensor(spec.coefficients(), device=device))
    layer.cptc_scale_anchor_bits.view(torch.float32).fill_(0.25)
    layer.post_init()
    ref = _decode_oracle(
        layer.cptc_packed, layer.cptc_table, layer.cptc_coeffs, torch.ones((1, 1), device=device),
        spec, layer.in_features,
    )
    weight_scales = torch.tensor([0 if code == 0 else 0.25 * 2 ** ((code - 128) / 32) for code in observed])
    expected = ref * weight_scales.repeat_interleave(64)[:layer.in_features]
    torch.testing.assert_close(layer.dequantize_weight().cpu(), expected.float(), atol=3e-7, rtol=2e-7)
    if accelerated:
        torch.testing.assert_close(layer._decode_rows(0, 1, device, None), layer.dequantize_weight(), atol=0, rtol=0)


@pytest.mark.parametrize("rows", (4, 17))
def test_cptc_absolute_bf16_table_cuda_forward(cptc_gpu, rows):
    device, ops = cptc_gpu
    linear = CPTCLinear(4, 145, 8, codebook_format=CPTC_CODEBOOK_BF16, dtype=torch.bfloat16).to(device)
    rng = torch.Generator(device=device).manual_seed(138)
    linear.cptc_packed.random_(256, generator=rng)
    values = torch.randn(linear.spec.table_size, generator=rng, device=device).bfloat16() / 32
    linear.cptc_table.copy_(values.view(torch.int16))
    linear.cptc_coeffs.copy_(torch.tensor(linear.spec.coefficients(), device=device))
    linear.post_init()

    packed = linear.cptc_packed.cpu().tolist()
    a0, a1 = linear.spec.coefficients()
    levels = values.float().cpu().tolist()
    weight = []
    for row in packed:
        decoded = []
        for block in row:
            stream = int.from_bytes(bytes(block) * 2, "little")
            for position in range(linear.spec.block_size):
                state = (stream >> (position * 4)) & 65535
                index = ((state * a0 & 65535) >> 10) + ((state * a1 & 65535) >> 10)
                decoded.append(levels[index] if index < 64 else -levels[126 - index])
        weight.append(decoded[:linear.in_features])
    expected_weight = torch.tensor(weight, device=device)
    actual_weight = linear.dequantize_weight()
    torch.testing.assert_close(actual_weight, expected_weight, rtol=0, atol=0)
    with pytest.raises(RuntimeError, match="BF16 has no scales"):
        ops.decode(linear.cptc_packed, linear.cptc_table, linear.cptc_coeffs,
                   torch.ones(linear.cptc_packed.shape[:2], device=device), 4, 16, 10, linear.in_features)
    x = torch.randn((rows, linear.in_features), generator=rng, device=device, dtype=torch.bfloat16)
    expected = (x.double() @ expected_weight.double().T).bfloat16()
    torch.testing.assert_close(linear(x), expected, atol=0.004, rtol=0.008)


def test_cptc_fp16_forward_preserves_small_bf16_table_entries(cptc_gpu):
    device, _ = cptc_gpu
    linear = CPTCLinear(4, 128, 4, codebook_format=CPTC_CODEBOOK_BF16, dtype=torch.float16).to(device)
    values = torch.full((linear.spec.table_size,), 2**-26, device=device, dtype=torch.bfloat16)
    linear.cptc_table.copy_(values.view(torch.int16))
    linear.cptc_coeffs.copy_(torch.tensor(linear.spec.coefficients(), device=device))
    linear.post_init()
    x = torch.ones((1, 128), device=device, dtype=torch.float16)
    expected = torch.full((1, 4), 2**-19, device=device, dtype=torch.float16)
    torch.testing.assert_close(linear(x), expected, rtol=0, atol=0)


@pytest.mark.parametrize("out_features", [4096, 11008])
def test_cptc_ada_seventeen_rows_use_native_mma(cptc_gpu, monkeypatch, out_features):
    device, ops = cptc_gpu
    if arch.cuda_capability(device) != (8, 9):
        pytest.skip("CPTC 17-row crossover is qualified on NVIDIA Ada")
    linear = CPTCLinear(
        4, 4096, out_features, codebook_format=CPTC_CODEBOOK_BF16, dtype=torch.bfloat16, bias=True
    ).to(device)
    linear.cptc_packed.zero_()
    linear.cptc_table.fill_(torch.tensor(0.5, dtype=torch.bfloat16).view(torch.int16).item())
    linear.cptc_coeffs.copy_(torch.tensor(linear.spec.coefficients(), device=device))
    linear.bias.fill_(-4.0)
    linear.post_init()
    # All-zero states select the first positive codebook entry, so every
    # decoded weight is independently known to be 0.5.
    x = torch.zeros((17, 4096), device=device, dtype=torch.bfloat16)
    x[:, :2] = torch.arange(1, 18, device=device, dtype=torch.bfloat16)[:, None]
    expected = (x.double().sum(dim=1, keepdim=True) * 0.5 - 4).bfloat16().expand(-1, out_features)
    native_calls = []
    native_mma = ops.mma

    def record_mma(activations, *args):
        native_calls.append(activations.shape[0])
        return native_mma(activations, *args)

    monkeypatch.setattr(ops, "mma", record_mma)
    with torch.inference_mode():
        torch.testing.assert_close(linear(x), expected, atol=0, rtol=0)
        torch.testing.assert_close(linear(torch.cat((x, x[:1]))), torch.cat((expected, expected[:1])), atol=0, rtol=0)
    assert native_calls == [17]


@pytest.mark.parametrize("fail", [False, True])
def test_yaqa_hessian_collection_restores_mixed_training_modes(fail):
    class Teacher(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.embedding = torch.nn.Embedding(8, 4)
            self.dropout = torch.nn.Dropout(1.0)
            self.proj = torch.nn.Linear(4, 8)

        def get_input_embeddings(self):
            return self.embedding

        def forward(self, input_ids, use_cache=False):
            logits = self.proj(self.dropout(self.embedding(input_ids)))
            return SimpleNamespace(logits=logits)

    model = Teacher().train()
    model.dropout.eval()
    model.proj.bias.requires_grad_(False)
    ids = torch.tensor([[1, 2, 3]])
    before = model(ids).logits.detach()
    modes = [m.training for m in model.modules()]
    gradients = [p.requires_grad for p in model.parameters()]

    def batches():
        assert not any(m.training for m in model.modules())
        yield {"input_ids": ids}
        if fail:
            raise RuntimeError("calibration interrupted")

    def collect():
        return collect_hessian_sketches(model, {"proj": model.proj}, batches(), device="cpu", seed=1)

    if fail:
        with pytest.raises(RuntimeError, match="calibration interrupted"):
            collect()
    else:
        assert collect()["proj"].input.trace() > 0
    assert [m.training for m in model.modules()] == modes
    assert [p.requires_grad for p in model.parameters()] == gradients
    assert torch.equal(model(ids).logits, before)


@pytest.mark.parametrize("device", ("cpu", "cuda"))
@pytest.mark.parametrize("tokens", (11, 64))
def test_yaqa_hessian_accumulates_in_fp32_under_autocast(device, tokens):
    if device == "cuda" and (not torch.cuda.is_available() or not torch.cuda.is_bf16_supported()):
        pytest.skip("BF16 accelerator autocast is unavailable")
    rng = torch.Generator().manual_seed(519)
    x = torch.randn((2, tokens, 48), generator=rng).to(device=device, dtype=torch.bfloat16)
    dy = torch.randn((2, tokens, 32), generator=rng).to(device=device, dtype=torch.bfloat16)
    reference_grad = dy.double().mT @ x.double()
    expected_input = (reference_grad.mT @ reference_grad).sum(dim=0)
    expected_output = (reference_grad @ reference_grad.mT).sum(dim=0)
    sketch = HessianSketch.empty(48, 32, x.device)

    with torch.autocast(device, dtype=torch.bfloat16):
        sketch.add(x, dy)
        assert torch.is_autocast_enabled(device)

    for observed, expected in ((sketch.input, expected_input), (sketch.output, expected_output)):
        assert observed.dtype == torch.float32
        error = torch.linalg.norm(observed.double() - expected) / torch.linalg.norm(expected)
        assert error < 1e-6


@pytest.mark.parametrize("device", ("cpu", "cuda"))
def test_yaqa_packed_payload_is_independent_of_autocast(device):
    if device == "cuda" and (not torch.cuda.is_available() or not torch.cuda.is_bf16_supported()):
        pytest.skip("BF16 accelerator autocast is unavailable")
    rng = torch.Generator().manual_seed(3)
    weight = torch.randn((64, 64), generator=rng).to(device)
    left = torch.randn((48, 64), generator=rng).to(device=device, dtype=torch.float64)
    right = torch.randn((48, 64), generator=rng).to(device=device, dtype=torch.float64)
    sketch = HessianSketch((left.T @ left).float(), (right.T @ right).float())
    spec = CPTCSpec(4, 8, 6, 128)
    options = {"device": device, "seed": 8, "name": "autocast"}
    expected = quantize_calibrated_weight(weight, spec, sketch, **options)

    with torch.autocast(device, dtype=torch.bfloat16):
        actual = quantize_calibrated_weight(weight, spec, sketch, **options)
        assert torch.is_autocast_enabled(device)

    for result, reference in zip(actual, expected, strict=True):
        torch.testing.assert_close(result, reference, rtol=0.0, atol=0.0)


@pytest.mark.parametrize("device", ("cpu", "cuda"))
def test_yaqa_feedback_reuses_the_validated_e2m5_block(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA or ROCm")
    device = torch.device(device)
    rng = torch.Generator().manual_seed(8761)
    weight = torch.randn((256, 256), generator=rng).bfloat16().to(device)
    sketch = HessianSketch(torch.eye(256, device=device), torch.eye(256, device=device))
    spec = CPTCSpec(bits=4, trellis_depth=4)
    options = {"device": device, "seed": 42, "name": "replay"}
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU], record_shapes=True) as profile:
        packed, table, coeffs, scales, input_signs, output_signs = quantize_calibrated_weight(
            weight, spec, sketch, **options,
        )

    tile_rows = spec.block_size // 16
    n, k = weight.shape
    tiles = _decode_oracle(packed.cpu(), table.cpu(), coeffs.cpu(), scales.cpu(), spec, k * tile_rows)
    rotated = tiles.view(n // tile_rows, k // 16, tile_rows, 16).transpose(1, 2).reshape(n, k)
    u = _walsh(k) * input_signs.cpu()
    v = _walsh(n) * output_signs.cpu()
    reconstructed = v.T @ rotated.double() @ u
    source = weight.cpu().double()
    assert ((source - reconstructed).square().mean() / source.square().mean()).item() < 0.05
    gathers = sum(
        event.count for event in profile.key_averages(group_by_input_shape=True)
        if event.key == "aten::index" and event.input_shapes[0] == [1 << spec.trellis_depth]
    )
    assert gathers == 47


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_encoded_block_peak_avoids_a_full_magnitude_buffer(device):
    from gptqmodel.quantization import cptc as codec

    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA or ROCm")
    device = torch.device(device)
    spec = CPTCSpec(bits=4, trellis_depth=16 if device.type == "cuda" else 4)
    weight = torch.randn((64, 64), generator=torch.Generator().manual_seed(9215)).to(device)
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU], record_shapes=True) as profile:
        packed, table, coeffs, scales = codec.quantize_weight(weight, spec, device=device)

    width = weight.shape[1]
    restored = _decode_oracle(packed.cpu(), table.cpu(), coeffs.cpu(), scales.cpu(), spec, width)
    source = weight.cpu().reshape_as(restored)
    assert torch.isfinite(restored).all()
    assert (restored.square().mean() / source.square().mean()).item() == pytest.approx(1.0, abs=0.15)
    assert not any(
        event.key == "aten::abs" and len(event.input_shapes[0]) == 2
        and event.input_shapes[0][1] == spec.block_size
        for event in profile.key_averages(group_by_input_shape=True)
    )


def test_yaqa_reuses_native_l16_search_table_layout(cptc_gpu):
    device, _ = cptc_gpu
    rng = torch.Generator().manual_seed(8907)
    weight = torch.randn((256, 256), generator=rng).bfloat16().to(device)
    sketch = HessianSketch(torch.eye(256, device=device), torch.eye(256, device=device))
    spec = CPTCSpec(bits=4, trellis_depth=16)
    options = {"device": device, "seed": 7, "name": "layout", "codebook_format": CPTC_CODEBOOK_E2M5}
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU], record_shapes=True) as profile:
        packed, table, coeffs, scales, input_signs, output_signs = quantize_calibrated_weight(
            weight, spec, sketch, **options
        )

    tiles = _decode_oracle(packed.cpu(), table.cpu(), coeffs.cpu(), scales.cpu(), spec, 256 * 8)
    rotated = tiles.view(32, 16, 8, 16).transpose(1, 2).reshape(256, 256)
    u = _walsh(256) * input_signs.cpu()
    v = _walsh(256) * output_signs.cpu()
    error = v.T @ rotated.double() @ u - weight.cpu().double()
    assert error.square().mean() / weight.double().cpu().square().mean() < 0.05
    copies = sum(
        event.count for event in profile.key_averages(group_by_input_shape=True)
        if event.key == "aten::copy_" and event.input_shapes[:2] == [[8, 4096, 2], [8, 4096, 2]]
    )
    assert copies == 1


def test_yaqa_partial_trace_and_tile_feedback():
    rng = torch.Generator().manual_seed(519)
    x = torch.randn((2, 11, 48), generator=rng)
    dy = torch.randn((2, 11, 32), generator=rng)
    sketch = HessianSketch.empty(48, 32, x.device)
    sketch.add(x, dy)
    weight_grads = dy.double().mT @ x.double()
    for observed, expected in (
        (sketch.input, (weight_grads.mT @ weight_grads).sum(dim=0)),
        (sketch.output, (weight_grads @ weight_grads.mT).sum(dim=0)),
    ):
        assert torch.linalg.norm(observed.double() - expected) / torch.linalg.norm(expected) < 1e-6

    # Use power-of-two matrices so the explicit normalized Walsh transform is
    # an independent oracle for the factorization and congruence.
    factors = []
    for size, tile, value in ((32, 16, sketch.input[:32, :32]), (32, 8, sketch.output)):
        signs = torch.tensor([-1, 1] * (size // 2), dtype=torch.int8)
        factor = block_feedback(value, signs, tile, 0.01).double()
        h = _walsh(size) * signs
        hessian = h @ value.double() @ h.T
        hessian = hessian / hessian.diag().mean() + 0.01 * torch.eye(size, dtype=torch.float64)
        chol = torch.linalg.cholesky(hessian)
        d = torch.block_diag(*(chol[i:i + tile, i:i + tile] for i in range(0, size, tile)))
        unit = factor + torch.eye(size, dtype=torch.float64)
        assert torch.linalg.norm(unit @ d @ d.T @ unit.T - hessian) / torch.linalg.norm(hessian) < 1e-6
        assert factor.abs().sum() > 0
        factors.append(unit)

    input_factor, output_factor = factors
    weight = torch.randn((32, 32), generator=rng, dtype=torch.float64)
    residuals = torch.zeros_like(weight)
    visited = set()

    def encode(target, row_tiles, col_tiles):
        for block, row, col in zip(target, row_tiles.tolist(), col_tiles.tolist(), strict=True):
            y, x = slice(row * 8, (row + 1) * 8), slice(col * 16, (col + 1) * 16)
            projected = output_factor.T @ residuals @ input_factor
            torch.testing.assert_close(block, weight[y, x] + projected[y, x], atol=1e-10, rtol=1e-10)
            # Apply a coarse deterministic quantizer so previous tiles have
            # nonzero, off-diagonal contributions in the remaining targets.
            residuals[y, x] = weight[y, x] - (block * 2).round() / 2
            visited.add((row, col))
        return (target * 2).round() / 2

    _wavefront_tiles(weight, input_factor - torch.eye(32), output_factor - torch.eye(32), 8, encode)
    assert len(visited) == 8


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("exponent", [14, 30])
def test_yaqa_short_partial_trace_preserves_cancellation_direction(device, exponent, request):
    if device == "cuda":
        device, _ = request.getfixturevalue("cptc_gpu")
    inputs = torch.zeros((1, 2, 64), dtype=torch.bfloat16)
    grads = torch.zeros((1, 2, 32), dtype=torch.bfloat16)
    inputs[0, 0, [0, 17]] = 1
    inputs[0, 1, [0, 17]] = -1
    grads[0, :, 0] = 1
    grads[0, 1, 1] = 2.0**-exponent
    grad_weight = grads.double().mT @ inputs.double()
    expected = (grad_weight.mT @ grad_weight).sum(0)
    expected_output = (grad_weight @ grad_weight.mT).sum(0)
    sketch = HessianSketch.empty(64, 32, device)
    sketch.add(inputs.to(device), grads.to(device))

    torch.testing.assert_close(sketch.input.cpu().double(), expected, rtol=1e-6, atol=0)
    output_error = torch.linalg.norm(sketch.output.cpu().double() - expected_output)
    assert output_error / torch.linalg.norm(expected_output) < 1e-6
    signs = torch.ones(64, device=device, dtype=torch.int8)
    observed_feedback = block_feedback(sketch.input, signs, 16, 0.01)
    expected_feedback = block_feedback(expected.to(device), signs, 16, 0.01)
    assert expected_feedback.abs().sum() > 0
    torch.testing.assert_close(observed_feedback, expected_feedback, rtol=1e-6, atol=1e-8)

    generator = torch.Generator().manual_seed(784)
    source = torch.nn.Linear(64, 32, bias=False)
    with torch.no_grad():
        source.weight.copy_(torch.randn(source.weight.shape, generator=generator))

    def pack(value):
        layer = CPTCLinear(4, 64, 32, yaqa=True, trellis_depth=8).to(device)
        layer.pack_original(source, sketch=value, device=device)
        return layer.cptc_packed

    reference = HessianSketch(expected.float().to(device), expected_output.float().to(device))
    assert torch.equal(pack(sketch), pack(reference))


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("transpose", [False, True])
def test_yaqa_short_partial_trace_preserves_underflowing_token_norm(device, transpose):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    inputs = torch.zeros(1, 2, 32, dtype=torch.bfloat16, device=device)
    grads = torch.zeros_like(inputs)
    # The first row has a zero FP32 squared norm but a representable contribution.
    # The second row is genuinely zero.
    inputs[0, 0, 0] = 2.0**-80
    grads[0, 0, 0] = 2.0**40
    if transpose:
        inputs, grads = grads, inputs
    gradient = grads[0].double().T @ inputs[0].double()
    sketch = HessianSketch.empty(32, 32, device)
    sketch.add(inputs, grads)
    torch.testing.assert_close(sketch.input.double(), gradient.T @ gradient, rtol=0, atol=0)
    torch.testing.assert_close(sketch.output.double(), gradient @ gradient.T, rtol=0, atol=0)


@pytest.mark.parametrize("transpose", [False, True])
def test_yaqa_short_partial_trace_detects_local_cancellation_with_nonzero_remainder(transpose):
    inputs = torch.zeros((1, 3, 32))
    grads = torch.zeros((1, 3, 32))
    inputs[0, 0, [0, 17]] = 1
    inputs[0, 1, [0, 17]] = -1
    grads[0, 0, 0] = 1
    grads[0, 1, 0] = 1 + 5 * 2.0**-14
    grads[0, 1, 1] = 2.0**-14
    # An independent token dominates the total energy and masks the
    # near-cancellation if the guard only checks a single global trace.
    inputs[0, 2, 8] = 1
    grads[0, 2, 8] = 1
    if transpose:
        inputs, grads = grads, inputs
    grad_weight = grads.double().mT @ inputs.double()
    expected_input = (grad_weight.mT @ grad_weight).sum(0)
    expected_output = (grad_weight @ grad_weight.mT).sum(0)
    reassociated = (inputs.mT @ (grads @ grads.mT) @ inputs).sum(0)
    if not transpose:
        assert 0 < reassociated[0, 17] != expected_input[0, 17]
    sketch = HessianSketch.empty(32, 32, "cpu")
    sketch.add(inputs, grads)
    torch.testing.assert_close(sketch.input.double(), expected_input, rtol=1e-6, atol=0)
    torch.testing.assert_close(sketch.output.double(), expected_output, rtol=1e-6, atol=0)


@pytest.mark.parametrize("device_type", ["cpu", "cuda"])
def test_yaqa_long_weight_gradient_keeps_a_cancelled_residual(device_type):
    if device_type == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    device = torch.device(device_type)
    width = 32
    inputs = torch.zeros(1, width, width, device=device, dtype=torch.bfloat16)
    gradients = torch.zeros_like(inputs)
    inputs[0, :3, 0] = torch.tensor([2**20, 1, 2**20], device=device)
    gradients[0, :3, 0] = torch.tensor([2**20, 1, -(2**20)], device=device)
    # The only nonzero gradient entry is fsum(2**40, 1, -(2**40)) == 1.
    expected = torch.zeros(width, width, device=device)
    expected[0, 0] = math.fsum((2**40, 1, -(2**40))) ** 2
    reference = HessianSketch(expected.clone(), expected)
    actual = HessianSketch.empty(width, width, device)
    actual.add(inputs, gradients)

    torch.testing.assert_close(actual.input, reference.input, rtol=0, atol=0)
    torch.testing.assert_close(actual.output, reference.output, rtol=0, atol=0)
    weight = torch.randn(width, width, generator=torch.Generator().manual_seed(8590))
    weight = weight.to(device=device, dtype=torch.bfloat16)
    spec = CPTCSpec(bits=4, trellis_depth=4)
    kwargs = {"device": device, "seed": 42, "name": "sensitivity"}
    payload = quantize_calibrated_weight(weight, spec, actual, **kwargs)
    expected_payload = quantize_calibrated_weight(weight, spec, reference, **kwargs)
    for observed, canonical in zip(payload, expected_payload, strict=True):
        torch.testing.assert_close(observed, canonical, rtol=0, atol=0)


class _LiveTensorProbe(TorchDispatchMode):
    """Peak live tensor storage produced by Torch ops during one call."""

    def __init__(self, ignore=()):
        super().__init__()
        self._refs = {}
        self.peak = 0
        self._ignore = {
            tensor.untyped_storage().data_ptr()
            for tensor in ignore
            if isinstance(tensor, torch.Tensor) and tensor.numel() > 0
        }

    def _clean(self):
        for ptr in [ptr for ptr, (ref, _) in self._refs.items() if ref() is None]:
            del self._refs[ptr]

    def _track(self, result):
        if isinstance(result, torch.Tensor):
            items = [result]
        elif isinstance(result, (tuple, list)):
            items = [item for item in result if isinstance(item, torch.Tensor)]
        else:
            items = []
        self._clean()
        for tensor in items:
            if tensor.numel() == 0:
                continue
            storage = tensor.untyped_storage()
            ptr = storage.data_ptr()
            if ptr in self._refs or ptr in self._ignore:
                continue
            self._refs[ptr] = (weakref.ref(storage), storage.nbytes())
        self.peak = max(self.peak, self._live_bytes())

    def _live_bytes(self):
        self._clean()
        return sum(size for _, size in self._refs.values())

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        result = func(*args, **(kwargs or {}))
        self._track(result)
        return result


@pytest.mark.parametrize(("tokens", "k", "n"), ((2, 64, 32), (96, 32, 48)))
def test_yaqa_hessian_add_preserves_fp32_inputs(tokens, k, n):
    rng = torch.Generator().manual_seed(411)
    x = torch.randn((1, tokens, k), generator=rng)
    dy = torch.randn((1, tokens, n), generator=rng)
    x_before, dy_before = x.clone(), dy.clone()
    HessianSketch.empty(k, n, "cpu").add(x, dy)
    assert torch.equal(x, x_before)
    assert torch.equal(dy, dy_before)


def test_yaqa_hessian_empty_tokens_are_a_noop():
    sketch = HessianSketch.empty(16, 24, "cpu")
    sketch.add(torch.empty(1, 0, 16), torch.empty(1, 0, 24))
    assert torch.equal(sketch.input, torch.zeros(16, 16))
    assert torch.equal(sketch.output, torch.zeros(24, 24))


@pytest.mark.parametrize("device_type", ["cpu", "cuda"])
@pytest.mark.parametrize(
    ("tokens", "k", "n"),
    (
        (4096, 2048, 2048),
        (1024, 2048, 4096),
        (31, 32, 48),
        (32, 32, 48),
        (33, 32, 48),
    ),
)
def test_yaqa_hessian_chunked_contraction_matches_fp64_oracle(device_type, tokens, k, n):
    if device_type == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    device = torch.device(device_type)
    rng = torch.Generator().manual_seed(20261231)
    x = torch.randn((tokens, k), generator=rng).to(device)
    dy = torch.randn((tokens, n), generator=rng).to(device)
    sketch = HessianSketch.empty(k, n, device)
    sketch.add(x[None], dy[None])

    grad = dy.double().T @ x.double()
    expected_input = grad.T @ grad
    expected_output = grad @ grad.T
    for observed, expected in ((sketch.input, expected_input), (sketch.output, expected_output)):
        assert observed.dtype is torch.float32
        assert torch.isfinite(observed).all()
        error = torch.linalg.norm(observed.double() - expected) / torch.linalg.norm(expected)
        assert error.item() < 1e-6


@pytest.mark.parametrize("device_type", ["cpu", "cuda"])
def test_yaqa_hessian_chunked_cancellation_matches_fp64_oracle(device_type):
    if device_type == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    device = torch.device(device_type)

    # Direct branch: cancelling rows straddle the token chunk boundary, leaving
    # only a 1e-6 residual weight gradient in entry [0, 0].
    tokens, k, n = 4096, 2048, 2048
    x = torch.zeros((tokens, k), device=device)
    dy = torch.zeros((tokens, n), device=device)
    half = tokens // 2
    for index in range(half):
        x[index, 0] = 1.0
        dy[index, 0] = 1.0
        x[half + index, 0] = 1.0
        dy[half + index, 0] = -1.0
    x[0, 0] = 0.0
    dy[0, 0] = 0.0
    x[-1, 0] = 1e-3
    dy[-1, 0] = 1e-3
    sketch = HessianSketch.empty(k, n, device)
    sketch.add(x[None], dy[None])
    grad = dy.double().T @ x.double()
    expected = (grad.T @ grad)[0, 0]
    torch.testing.assert_close(sketch.input[0, 0], expected.float(), rtol=1e-5, atol=0)
    torch.testing.assert_close(sketch.output[0, 0], (grad @ grad.T)[0, 0].float(), rtol=1e-5, atol=0)

    # Short branch: a cancelling token pair and a tiny residual direction in
    # the same feature columns, with chunking active on both projections.
    tokens, k, n = 1536, 2048, 2048
    x = torch.zeros((tokens, k), device=device)
    dy = torch.zeros((tokens, n), device=device)
    x[0, 0], dy[0, 0] = 1.0, 1.0
    x[1, 0], dy[1, 0] = -1.0, 1.0
    x[1, 1], dy[1, 1] = 1e-6, 1.0
    x[2, 2], dy[2, 2] = 1.0, 1.0
    sketch = HessianSketch.empty(k, n, device)
    sketch.add(x[None], dy[None])
    grad = dy.double().T @ x.double()
    for observed, expected in (
        (sketch.input, grad.T @ grad),
        (sketch.output, grad @ grad.T),
    ):
        error = torch.linalg.norm(observed.double() - expected) / torch.linalg.norm(expected)
        assert error.item() < 1e-6
    torch.testing.assert_close(sketch.input[1, 1], (grad.T @ grad)[1, 1].float(), rtol=1e-5, atol=0)


@pytest.mark.parametrize(
    ("tokens", "k", "n", "budget_mib"),
    ((1024, 2048, 4096, 74), (4096, 2048, 2048, 72)),
)
def test_yaqa_hessian_transient_scratch_is_bounded_cpu(tokens, k, n, budget_mib):
    rng = torch.Generator().manual_seed(20261231)
    x = torch.randn((tokens, k), generator=rng, dtype=torch.bfloat16)
    dy = torch.randn((tokens, n), generator=rng, dtype=torch.bfloat16)
    sketch = HessianSketch.empty(k, n, "cpu")
    probe = _LiveTensorProbe(ignore=(x, dy, sketch.input, sketch.output))
    with probe:
        sketch.add(x[None], dy[None])
    assert probe.peak < budget_mib * 1024 * 1024
    assert torch.isfinite(sketch.input).all()
    assert torch.isfinite(sketch.output).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize(
    ("tokens", "k", "n", "budget_mib"),
    (
        (2048, 4096, 11008, 340),
        (2048, 11008, 4096, 340),
        (4096, 4096, 11008, 320),
        (4096, 11008, 4096, 340),
        (4095, 4096, 11008, 700),
    ),
)
def test_yaqa_hessian_transient_scratch_is_bounded_cuda(tokens, k, n, budget_mib):
    device = torch.device("cuda", torch.cuda.current_device())
    rng = torch.Generator().manual_seed(20261231)
    x = torch.randn((tokens, k), generator=rng).to(device=device, dtype=torch.bfloat16)
    dy = torch.randn((tokens, n), generator=rng).to(device=device, dtype=torch.bfloat16)
    sketch = HessianSketch.empty(k, n, device)
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    baseline = torch.cuda.memory_allocated()
    sketch.add(x[None], dy[None])
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated() - baseline
    assert peak < budget_mib * 1024 * 1024
    assert torch.isfinite(sketch.input).all()
    assert torch.isfinite(sketch.output).all()


@pytest.mark.parametrize("shape", ((32, 64), (64, 32), (64, 64)))
def test_yaqa_pow2_rotation_matches_portable_reference(shape):
    """The fused CPU butterfly must reproduce ``matmul_hadU`` bit for bit.

    Packing feeds the rotated weights straight into the Viterbi encoder, so a
    last-bit drift in the rotation would change a saved checkpoint even though
    the transform stays numerically equivalent.
    """
    from gptqmodel.quantization.rotation.hadamard_utils import matmul_hadU

    rows, cols = shape
    rng = torch.Generator().manual_seed(811)
    matrix = torch.randn(shape, generator=rng, dtype=torch.float64)
    input_signs = torch.tensor([-1, 1] * (cols // 2), dtype=torch.int8)
    output_signs = torch.tensor([1, -1] * (rows // 2), dtype=torch.int8)

    def reference(value, inverse):
        if inverse:
            rotated = matmul_hadU(value.contiguous(), transpose=True) * input_signs
            return (matmul_hadU(rotated.T.contiguous(), transpose=True).T * output_signs[:, None]).contiguous()
        rotated = matmul_hadU((value * input_signs).contiguous())
        return matmul_hadU((rotated.T * output_signs).contiguous()).T.contiguous()

    original = matrix.clone()
    for inverse in (False, True):
        actual = rotate_matrix(matrix, input_signs, output_signs, inverse=inverse)
        assert torch.equal(actual, reference(matrix, inverse))
    # The fast path works on a private copy, never on the caller's tensor.
    assert torch.equal(matrix, original)


def test_yaqa_block_feedback_does_not_mutate_the_sketch():
    rng = torch.Generator().manual_seed(1277)
    sketch = torch.randn((64, 64), generator=rng, dtype=torch.float32)
    sketch = (sketch @ sketch.T).double()
    signs = torch.tensor([-1, 1] * 32, dtype=torch.int8)
    original = sketch.clone()

    block_feedback(sketch, signs, 16, 0.01)

    assert torch.equal(sketch, original)


@pytest.mark.parametrize("bits", (3, 4))
@pytest.mark.parametrize("block_size", (128, 256))
@pytest.mark.parametrize("dtype", (torch.float16, torch.bfloat16))
def test_yaqa_tile_mma_matches_dense_oracle(cptc_gpu, bits, block_size, dtype):
    device, ops = cptc_gpu
    n, k = 32, 64
    rng = torch.Generator().manual_seed(739)
    source = torch.nn.Linear(k, n, bias=True, dtype=torch.float32)
    sketch = HessianSketch.empty(k, n, "cpu")
    sketch.add(torch.randn((2, 23, k), generator=rng), torch.randn((2, 23, n), generator=rng))
    layer = CPTCLinear(bits, k, n, True, block_size=block_size, yaqa=True).to(device)
    layer.pack_original(source, sketch=sketch, device=device)
    layer.post_init()
    payload = tuple(getattr(layer, name).cpu() for name in CPTCLinear.CHECKPOINT_REQUIRED_BUFFERS)
    expected = _decode_oracle(*payload[:3], payload[3].view(torch.float32), layer.spec,
                              k * layer.tile_rows)
    expected = expected.view(n // layer.tile_rows, k // 16, layer.tile_rows, 16)
    expected = expected.transpose(1, 2).reshape(n, k).double()
    actual = layer._decode_rows(0, n, device, ops)
    torch.testing.assert_close(actual.cpu().double(), expected, atol=0, rtol=0)
    torch.testing.assert_close(layer._decode_rows(0, n, torch.device("cpu"), None).double(), expected, atol=0, rtol=0)
    u = _walsh(k) * layer.cptc_input_signs.cpu()
    v = _walsh(n) * layer.cptc_output_signs.cpu()
    torch.testing.assert_close(layer.dequantize_weight().cpu().double(), v.T @ expected @ u, atol=1e-6, rtol=1e-6)
    inputs = torch.randn((17, k), generator=rng).to(dtype)
    rotated = inputs.double() @ u.T
    with torch.inference_mode():
        for rows in (1, 16, 17):
            activations = rotated[:rows].to(dtype).double() if rows <= 16 else rotated[:rows]
            target = ((activations @ expected.T) @ v + source.bias.double()).to(dtype)
            actual = layer(inputs[:rows].to(device)).cpu()
            torch.testing.assert_close(actual, target, atol=2e-3, rtol=2e-3)


@pytest.mark.parametrize("bits", range(1, 7))
@pytest.mark.parametrize("block_size", (128, 256))
def test_cpu_native_encoder_matches_torch_reference(bits, block_size):
    assert hasattr(cptc, "cpu_ops"), "CPTC CPU encoder dispatch is missing"
    ops = cptc.cpu_ops()
    if ops is None:
        pytest.skip("CPTC CPU encoder could not be built on this host")
    assert ops.isa() in (0, 1, 2, 3)

    spec = CPTCSpec(bits=bits, block_size=block_size)
    table = gaussian_table(spec, "cpu")
    indices = state_indices(
        torch.arange(1 << spec.trellis_depth), torch.tensor(spec.coefficients(), dtype=torch.int32), spec.shift
    )
    values = torch.tensor([_e2m5_oracle(code) for code in table.tolist()])
    decoded = torch.cat((values, -values[:-1].flip(0)))[indices]
    targets = torch.randn((4, block_size), generator=torch.Generator().manual_seed(900 + bits * 10 + block_size))

    torch_path = viterbi_encode(targets, decoded, spec)
    assert torch.equal(viterbi_encode(targets, decoded, spec, native=ops), torch_path)
    # Every ISA computes the same discrete path; requesting one the host does
    # not provide falls back to its best available path.
    for isa in (0, 1, 2, 3):
        assert torch.equal(ops.encode(targets.contiguous(), decoded.contiguous(), bits, isa), torch_path)


def test_cpu_scalar_quantization_skips_native_encoder(monkeypatch):
    calls = []

    def record_cpu_ops():
        calls.append(True)
        return None

    monkeypatch.setattr(cptc, "cpu_ops", record_cpu_ops)
    spec = CPTCSpec(bits=1, trellis_depth=1, table_q=1)
    weight = torch.tensor([[-1.0, 1.0]]).repeat(1, spec.block_size // 2)
    codebook = torch.tensor([0xA0, 0x20], dtype=torch.uint8)
    packed, table, coeffs, scales = quantize_weight(weight, spec, device=torch.device("cpu"), table=codebook)

    assert torch.equal(packed, torch.full((1, 1, spec.block_bytes), 0xAA, dtype=torch.uint8))
    assert torch.equal(decode_weight(packed, table, coeffs, scales, spec, spec.block_size), weight)
    assert not calls, "CPTC loaded a native encoder for independent symbols"


def test_cpu_native_encoder_is_selected_for_quantize_weight(monkeypatch):
    assert hasattr(cptc, "cpu_ops"), "CPTC CPU encoder dispatch is missing"
    ops = cptc.cpu_ops()
    if ops is None:
        pytest.skip("CPTC CPU encoder could not be built on this host")

    spec = CPTCSpec(bits=4, trellis_depth=8, block_size=128)
    table = gaussian_table(spec, "cpu")
    weight = torch.randn((6, 257), generator=torch.Generator().manual_seed(811))
    calls = []

    class CountingOps:
        def encode(self, *args):
            calls.append(1)
            return ops.encode(*args)

    monkeypatch.setattr(cptc, "cpu_ops", lambda: CountingOps())
    native = quantize_weight(weight, spec, device=torch.device("cpu"), table=table)
    assert calls, "quantize_weight did not use the CPTC CPU encoder"

    with monkeypatch.context() as fallback:
        fallback.setattr(cptc, "cpu_ops", lambda: None)
        reference = quantize_weight(weight, spec, device=torch.device("cpu"), table=table)
    for actual, expected in zip(native, reference, strict=True):
        assert torch.equal(actual, expected)


def _valid_cptc_layer(*, bits=4, in_features=16, out_features=4, yaqa=False):
    layer = CPTCLinear(bits, in_features, out_features, yaqa=yaqa)
    layer.cptc_table.copy_(gaussian_table(layer.spec, "cpu"))
    layer.cptc_coeffs.copy_(torch.tensor(layer.spec.coefficients(), dtype=torch.int32))
    if yaqa:
        layer.cptc_input_signs.fill_(1)
        layer.cptc_output_signs.fill_(1)
    return layer


@pytest.mark.parametrize("bad", (float("nan"), float("inf"), float("-inf")))
def test_post_init_rejects_non_finite_scale(bad):
    layer = _valid_cptc_layer()
    layer.post_init()

    layer.cptc_scale_bits.view(torch.float32)[0, 0] = bad
    with pytest.raises(ValueError, match="buffer `cptc_scale_bits`"):
        layer.post_init()


def test_post_init_rejects_negative_scale():
    layer = _valid_cptc_layer()
    layer.cptc_scale_bits.view(torch.float32)[0, 0] = -1.0
    with pytest.raises(ValueError, match="buffer `cptc_scale_bits`"):
        layer.post_init()


@pytest.mark.parametrize("code", (127, 255))
def test_post_init_rejects_reserved_table_code(code):
    layer = _valid_cptc_layer()
    layer.cptc_table[0] = code
    with pytest.raises(ValueError, match="buffer `cptc_table`"):
        layer.post_init()


def test_post_init_rejects_non_canonical_coefficients():
    layer = _valid_cptc_layer()
    layer.cptc_coeffs[0] = int(layer.cptc_coeffs[0]) ^ 1
    with pytest.raises(ValueError, match="buffer `cptc_coeffs`"):
        layer.post_init()


@pytest.mark.parametrize("name", CPTCLinear.YAQA_BUFFERS)
@pytest.mark.parametrize("bad", (0, 2))
def test_post_init_rejects_non_pm1_yaqa_signs(name, bad):
    layer = _valid_cptc_layer(in_features=32, out_features=32, yaqa=True)
    getattr(layer, name)[0] = bad
    with pytest.raises(ValueError, match=rf"buffer `{name}`"):
        layer.post_init()


def test_post_init_accepts_valid_zero_scale_payload():
    layer = _valid_cptc_layer()
    assert torch.count_nonzero(layer.cptc_scale_bits) == 0
    layer.post_init()
    assert bool(torch.isfinite(layer(torch.ones(1, 16))).all())


def test_cptc_checkpoint_load_rejects_non_finite_scale():
    source = _valid_cptc_layer()
    state = {key: value.clone() for key, value in source.state_dict().items()}
    state["cptc_scale_bits"].view(torch.float32)[0, 0] = float("nan")

    restored = _valid_cptc_layer()
    restored.load_state_dict(state)
    with pytest.raises(ValueError, match="buffer `cptc_scale_bits`"):
        restored.post_init()


def test_cptc_calibration_failure_cancels_inflight_pool_prewarm(tmp_path, monkeypatch):
    import threading

    from gptqmodel.utils import cptc_cpu, threadx

    folder = tmp_path / "dense"
    config = LlamaConfig(
        vocab_size=8, hidden_size=32, intermediate_size=64, num_hidden_layers=1,
        num_attention_heads=2, num_key_value_heads=2, max_position_embeddings=32,
    )
    LlamaForCausalLM(config).save_pretrained(folder)
    tokenizer = Tokenizer(models.WordLevel({"[UNK]": 0, "x": 1}, unk_token="[UNK]"))
    PreTrainedTokenizerFast(tokenizer_object=tokenizer, unk_token="[UNK]").save_pretrained(folder)
    qcfg = CPTCConfig(yaqa=True, trellis_depth=8, offload=OffloadConfig(enabled=False), placement=PlacementConfig(device="cpu"))
    model = GPTQModel.load(str(folder), quantization=qcfg, dtypes=DtypeConfig(compute=torch.float32))
    threadx.shutdown_cpu_process_pool()
    monkeypatch.setattr(threadx, "cpu_pack_workers", lambda total=None, *, workers=None: 2)
    entered, resume = threading.Event(), threading.Event()
    running = []
    original = cptc_cpu.cpu_ops

    def paused_cpu_ops():
        if threading.current_thread() is not threading.main_thread():
            running.append(threading.current_thread())
            entered.set()
            if not resume.wait(timeout=30):
                raise RuntimeError("prewarm test timed out")
        return original()

    monkeypatch.setattr(cptc_cpu, "cpu_ops", paused_cpu_ops)
    try:
        with pytest.raises(ValueError, match="empty after"):
            model.quantize(CalibrationConfig(dataset=[[1, 2]], min_length=10))
        assert entered.wait(timeout=10)
        resume.set()
        running[0].join(timeout=30)
        assert not running[0].is_alive()
        assert threadx._CPU_PROCESS_POOL is None

        monkeypatch.setattr(cptc_cpu, "cpu_ops", original)
        model.quantize(CalibrationConfig(dataset=[[1, 2, 1, 2]], min_length=1))
        assert model.quantized
        assert threadx._CPU_PROCESS_POOL is None
    finally:
        resume.set()
        threadx.shutdown_cpu_process_pool()


def test_cptc_legacy_dynamic_rules_survive_canonical_reload_and_resave(tmp_path, monkeypatch):
    monkeypatch.setattr(
        "gptqmodel.utils.threadx.cpu_pack_workers",
        lambda total=None, *, workers=None: 1,
    )
    dense, quantized, resaved = (tmp_path / name for name in ("dense", "quantized", "resaved"))
    config = LlamaConfig(
        vocab_size=32, hidden_size=128, intermediate_size=128, num_hidden_layers=1,
        num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=32,
    )
    torch.manual_seed(50)
    LlamaForCausalLM(config).save_pretrained(dense)
    tokenizer = Tokenizer(models.WordLevel({"[UNK]": 0, "x": 1}, unk_token="[UNK]"))
    PreTrainedTokenizerFast(tokenizer_object=tokenizer, unk_token="[UNK]").save_pretrained(dense)

    def dynamic(q, k):
        return {f"-:.*\\.{k}$": {}, f"+:.*\\.{q}$": {"bits": 3}, "+:.*": {"bits": 4}}

    options = {'placement': PlacementConfig(plan='cpu'), 'dtypes': DtypeConfig(compute=torch.float32), 'hub': HubConfig(offline=True)}
    qcfg = CPTCConfig(bits=4, trellis_depth=8, offload=OffloadConfig(enabled=False), placement=PlacementConfig(device="cpu"), dynamic=dynamic("q", "k"))
    source = GPTQModel.load(str(dense), quantization=qcfg, dtypes=DtypeConfig(compute=torch.float32), hub=HubConfig(offline=True))
    source.quantize()
    source.save(str(quantized))
    expected = GPTQModel.load(str(quantized), **options)

    archive = quantized / "model.safetensors"
    canonical = load_file(archive)
    with safe_open(archive, framework="pt") as handle:
        metadata = handle.metadata()
    legacy = {
        name.replace(".self_attn.q.", ".self_attn.q_proj.").replace(".self_attn.k.", ".self_attn.k_proj."): tensor
        for name, tensor in canonical.items()
    }
    save_file(legacy, archive, metadata=metadata)
    config_path = quantized / "config.json"
    payload = json.loads(config_path.read_text())
    legacy_dynamic = dynamic("q_proj", "k_proj")
    payload["quantization_config"]["dynamic"] = legacy_dynamic
    config_path.write_text(json.dumps(payload))
    sidecar = quantized / "quantize_config.json"
    payload = json.loads(sidecar.read_text())
    payload["dynamic"] = legacy_dynamic
    sidecar.write_text(json.dumps(payload))

    restored = GPTQModel.load(str(quantized), **options)
    restored.save(str(resaved))
    final = GPTQModel.load(str(resaved), **options)
    ids = torch.tensor([[1, 3, 5]])
    with torch.inference_mode():
        expected_logits = expected.model(ids, use_cache=False).logits
        assert expected_logits.isfinite().all()
        for loaded in (restored, final):
            attn = loaded.model.model.layers[0].self_attn
            assert attn.q.bits == 3
            assert isinstance(attn.k, torch.nn.Linear)
            assert attn.v.bits == 4
            state = loaded.model.state_dict()
            for name, tensor in canonical.items():
                assert torch.equal(state[name], tensor), name
            assert torch.equal(loaded.model(ids, use_cache=False).logits, expected_logits)


@pytest.mark.parametrize("masked", [False, True])
def test_yaqa_flat_sequence_preserves_context(masked):
    class Teacher(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.embedding = torch.nn.Embedding(8, 4)
            self.proj = torch.nn.Linear(4, 8)

        def get_input_embeddings(self):
            return self.embedding

        def forward(self, input_ids, use_cache=False):
            return SimpleNamespace(logits=self.proj(self.embedding(input_ids).cumsum(1)))

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        model = Teacher()

    def collect(batch):
        return collect_hessian_sketches(model, {"proj": model.proj}, [batch], device="cpu", seed=1)["proj"]

    expected = collect({"input_ids": torch.tensor([[1, 2, 3]])})
    batch = {"input_ids": torch.tensor([1, 2, 3])}
    if masked:
        batch = {"input_ids": torch.tensor([0, 1, 2, 3]), "attention_mask": torch.tensor([0, 1, 1, 1])}
    actual = collect(batch)
    torch.testing.assert_close(actual.input, expected.input, rtol=0, atol=0)
    torch.testing.assert_close(actual.output, expected.output, rtol=0, atol=0)


def test_yaqa_token_exclusion_iterator_survives_multiple_sequences():
    class Teacher(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.embedding = torch.nn.Embedding(8, 4)
            self.proj = torch.nn.Linear(4, 8)

        def get_input_embeddings(self):
            return self.embedding

        def forward(self, input_ids, use_cache=False):
            return SimpleNamespace(logits=self.proj(self.embedding(input_ids)))

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(1)
        model = Teacher()
    batch = {"input_ids": torch.ones((2, 3), dtype=torch.long)}
    sketch = collect_hessian_sketches(
        model, {"proj": model.proj}, [batch], device="cpu", seed=1, exclude_token_ids=iter([1]),
    )["proj"]
    assert not sketch.input.count_nonzero()
    assert not sketch.output.count_nonzero()


@pytest.mark.parametrize("factor", [-1, 1])
def test_yaqa_shared_projection_matches_single_weight_gradient(factor):
    class Teacher(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.embedding = torch.nn.Embedding(8, 4)
            self.proj = torch.nn.Linear(4, 8)
            self.shared = False

        def get_input_embeddings(self):
            return self.embedding

        def forward(self, input_ids, use_cache=False):
            x = self.embedding(input_ids)
            logits = self.proj(x)
            other = self.proj(x) if self.shared else logits
            return SimpleNamespace(logits=logits + factor * other)

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        model = Teacher()
    batches = [{"input_ids": torch.tensor([[1, 2, 3], [4, 5, 6]])}]

    def collect():
        return collect_hessian_sketches(model, {"proj": model.proj}, batches, device="cpu", seed=1)["proj"]

    expected = collect()
    model.shared = True
    actual = collect()
    torch.testing.assert_close(actual.input, expected.input)
    torch.testing.assert_close(actual.output, expected.output)
