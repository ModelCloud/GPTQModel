# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""Bounded-scratch regressions for AAAC quantization and inference.

The memory cases track live Torch storage with ``_LiveBytesProbe``.  They fail
on the full-plane implementation (the solver keeps full FP64 weight, code and
objective planes, and the linear forward keeps an FP32 output beside the cast)
and pass once every stage writes bounded tiles into its owned output.
"""

from __future__ import annotations

import threading

import pytest
import torch
import torch.nn as nn

from gptqmodel.looper import aaac_processor as processor_module
from gptqmodel.looper.aaac_processor import AAACProcessor
from gptqmodel.looper.named_module import NamedModule
from gptqmodel.nn_modules.qlinear.aaac import AAACLinear
from gptqmodel.quantization import FORMAT
from gptqmodel.quantization import aaac as aaac_module
from gptqmodel.quantization import aaac_codec as codec
from gptqmodel.quantization.aaac import AAAC, AAACQuantResult, aaac_solve
from gptqmodel.utils.backend import BACKEND
from gptqmodel_torch.conv1d import Conv1D
from tests.test_torch_helpers_scratch_memory import _measure_peak_mib


DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
MIB = 1024 * 1024


def _bitwise_equal(actual: torch.Tensor, expected: torch.Tensor) -> bool:
    if actual.shape != expected.shape or actual.dtype != expected.dtype:
        return False
    if actual.numel() == 0:
        return True
    return torch.equal(
        actual.detach().cpu().contiguous().reshape(-1).view(torch.uint8),
        expected.detach().cpu().contiguous().reshape(-1).view(torch.uint8),
    )


def _payload_tensors(result):
    return (
        result.indices,
        result.scales,
        result.tables,
        result.selection,
        result.quantized_weight,
    )


def _synthetic_linear(device: torch.device, n: int = 1024, k: int = 1024):
    group_size, selection_group_size = 128, 16
    padded = codec.padded_in_features(k, group_size)
    torch.manual_seed(5)
    indices = torch.randint(0, 256, (n, padded // 2), dtype=torch.uint8, device=device)
    scales = torch.zeros((n, padded // group_size, 2), dtype=torch.uint8, device=device)
    scales[..., 0] = 0x00
    scales[..., 1] = 0x3C  # FP16 1.0, sign clear for bitmap selection.
    tables = codec.encode_tables(torch.randn(2, codec.AAAC_TABLE_SIZE, dtype=torch.float32, device=device))
    selection = codec.pack_selection(
        torch.randint(0, 2, (n, padded // selection_group_size), dtype=torch.bool, device=device)
    )
    result = AAACQuantResult(
        indices=indices,
        scales=scales,
        tables=tables,
        selection=selection,
        quantized_weight=None,
        in_features=k,
        out_features=n,
        bits=4,
        group_size=group_size,
        selection_group_size=selection_group_size,
        scale_type=codec.scale_type_for_group_size(group_size),
        layout_version=codec.AAAC_LAYOUT_VERSION,
    )
    module = AAACLinear(
        bits=4,
        in_features=k,
        out_features=n,
        bias=True,
        group_size=group_size,
        selection_group_size=selection_group_size,
        format=FORMAT.AAAC,
        backend=BACKEND.AAAC_TORCH,
        dtype=torch.float16,
    ).to(device)
    linear = nn.Linear(k, n, bias=True).to(device=device, dtype=torch.float16)
    module.pack(linear=linear, aaac_result=result)
    module.post_init()
    return module


@pytest.mark.parametrize("device", DEVICES)
def test_aaac_add_batch_peak_scratch_bounded(device):
    target = torch.device(device)
    layer = nn.Linear(4096, 4, bias=False).to(target)
    task = AAAC(layer)
    generator = torch.Generator().manual_seed(17)
    inputs = torch.randn(1024, 4096, dtype=torch.float32, generator=generator).to(target)
    row_weights = (torch.rand(1024, dtype=torch.float32, generator=generator) + 0.1).to(target)

    def run():
        task.add_batch(inputs, row_weights=row_weights)

    peak = _measure_peak_mib(target, run, ignore=(inputs, row_weights))
    assert peak < 45.0
    verify_task = AAAC(layer)
    verify_task.add_batch(inputs, row_weights=row_weights)
    expected = ((inputs.double() ** 2) * row_weights.double().unsqueeze(1)).sum(dim=0)
    torch.testing.assert_close(verify_task.importance, expected, rtol=1e-12, atol=1e-10)


@pytest.mark.parametrize("device", DEVICES)
def test_aaac_add_batch_chunk_boundaries(monkeypatch, device):
    target = torch.device(device)
    layer = nn.Linear(256, 4, bias=False).to(target)
    task = AAAC(layer)
    generator = torch.Generator().manual_seed(19)
    inputs = torch.randn(128, 256, dtype=torch.float64, generator=generator).to(target)
    row_weights = (torch.rand(128, dtype=torch.float64, generator=generator) + 0.1).to(target)

    monkeypatch.setattr(aaac_module, "_IMPORTANCE_CHUNK_ELEMENTS", 1024, raising=False)
    task.add_batch(inputs, row_weights=row_weights)
    expected = ((inputs**2) * row_weights.unsqueeze(1)).sum(dim=0)
    torch.testing.assert_close(task.importance, expected, rtol=1e-12, atol=1e-10)


@pytest.mark.parametrize("device", DEVICES)
def test_aaac_solver_peak_scratch_bounded(device):
    target = torch.device(device)
    generator = torch.Generator().manual_seed(11)
    weight = torch.randn(640, 640, dtype=torch.float32, generator=generator).to(target)
    importance = (torch.rand(640, dtype=torch.float64, generator=generator) + 0.1).to(target)

    def run():
        return aaac_solve(
            weight,
            importance,
            group_size=128,
            selection_group_size=16,
            outer_iters=1,
            inner_iters=1,
        )

    peak = _measure_peak_mib(target, run, ignore=(weight, importance))
    assert peak < 18.0


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("rows,limit", [(1, 14.0), (512, 18.0)])
def test_aaac_linear_forward_peak_scratch_bounded(device, rows, limit):
    target = torch.device(device)
    module = _synthetic_linear(target)
    x = torch.randn(rows, module.in_features, dtype=torch.float16, device=target)

    def run():
        with torch.inference_mode():
            return module(x)

    peak = _measure_peak_mib(target, run, ignore=(x,))
    assert peak < limit

    # Independent reference: decode the payload explicitly, then multiply.
    weight = module.dequantize_weight(torch.float32)
    bias = module.bias if module.bias is not None else None
    expected = x.to(torch.float32) @ weight.T
    if bias is not None:
        expected = expected + bias
    with torch.inference_mode():
        actual = module(x)
    assert actual.dtype == x.dtype
    torch.testing.assert_close(actual, expected.to(x.dtype), rtol=2e-3, atol=2e-3)


@pytest.mark.parametrize(
    "group_size,selection_group_size,sign_selection",
    [(128, 16, False), (128, 128, True), (16, 4, False), (16, 16, True)],
)
def test_aaac_encode_scales_chunked_bitwise(monkeypatch, group_size, selection_group_size, sign_selection):
    generator = torch.Generator().manual_seed(23)
    out_features, in_features = 37, 131
    weight = torch.randn(out_features, in_features, dtype=torch.float64, generator=generator)
    weight[0, :group_size] = 0.0  # exercise the zero-group scale path
    padded = codec.padded_in_features(in_features, group_size)
    groups = padded // group_size
    selection = None
    if sign_selection:
        selection = torch.randint(0, 2, (out_features, groups), generator=generator) != 0

    monkeypatch.setattr(codec, "_SCALE_CHUNK_ELEMENTS", 4_096, raising=False)
    chunked_raw, chunked_values = codec.encode_scales(weight, group_size, selection_group_size, selection=selection)
    monkeypatch.setattr(codec, "_SCALE_CHUNK_ELEMENTS", 1 << 60, raising=False)
    full_raw, full_values = codec.encode_scales(weight, group_size, selection_group_size, selection=selection)
    assert _bitwise_equal(chunked_raw, full_raw)
    assert _bitwise_equal(chunked_values, full_values)

    # A scale error in a later row chunk must still be raised.
    bad = weight.clone()
    bad[-1, 0] = 7.0 * 70000.0 if group_size == 128 else 6.0 * 500.0
    monkeypatch.setattr(codec, "_SCALE_CHUNK_ELEMENTS", 4_096, raising=False)
    with pytest.raises(ValueError, match="representable range"):
        codec.encode_scales(bad, group_size, selection_group_size)


@pytest.mark.parametrize(
    "distribution",
    ["normal", "duplicates", "signed_zero", "uniform_bin", "fallback"],
)
def test_aaac_initial_tables_histogram_matches_direct(monkeypatch, distribution):
    direct = getattr(aaac_module, "_initial_tables_direct")
    monkeypatch.setattr(aaac_module, "_SORT_CHUNK_ELEMENTS", 32, raising=False)
    monkeypatch.setattr(aaac_module, "_HISTOGRAM_BINS", 64, raising=False)
    monkeypatch.setattr(aaac_module, "_HISTOGRAM_COLLECT_LIMIT", 1_000_000, raising=False)
    generator = torch.Generator().manual_seed(31)
    rows, cols, width = 11, 19, 17
    if distribution == "normal":
        values = torch.randn(rows, cols, dtype=torch.float64, generator=generator)
    elif distribution == "duplicates":
        levels = torch.tensor([-2.0, -0.5, 0.0, 1.0], dtype=torch.float64)
        values = levels[torch.randint(0, len(levels), (rows, cols), generator=generator)]
    elif distribution == "signed_zero":
        values = torch.zeros(rows, cols, dtype=torch.float64)
        values[0, :4] = torch.tensor([0.0, -0.0, 1.0, -1.0], dtype=torch.float64)
    elif distribution == "uniform_bin":
        values = torch.zeros(rows, cols, dtype=torch.float64)
        values[0, 0] = 3.0
        values[1, 0] = -2.0
    else:
        values = torch.randn(rows, cols, dtype=torch.float64, generator=generator)
        monkeypatch.setattr(aaac_module, "_HISTOGRAM_COLLECT_LIMIT", 1, raising=False)
    # Tail columns are outside the logical width and must not influence quantiles.
    values[:, width:] = 1e9
    actual = aaac_module._initial_tables(values, width)
    expected = direct(values, width)
    assert _bitwise_equal(actual, expected)


def test_aaac_solver_chunk_boundaries_bitwise(monkeypatch):
    generator = torch.Generator().manual_seed(41)
    weight = torch.randn(9, 17, dtype=torch.float64, generator=generator)
    importance = torch.rand(17, dtype=torch.float64, generator=generator) + 0.1

    def run(chunk_elements, objective_elements):
        monkeypatch.setattr(aaac_module, "_ROW_CHUNK_ELEMENTS", chunk_elements, raising=False)
        monkeypatch.setattr(
            aaac_module,
            "_OBJECTIVE_CHUNK_ELEMENTS",
            objective_elements,
            raising=False,
        )
        return aaac_solve(
            weight,
            importance,
            group_size=16,
            selection_group_size=4,
            outer_iters=2,
            inner_iters=2,
        )

    whole = run(1 << 60, 1 << 60)
    chunked = run(64, 48)
    for actual, expected in zip(_payload_tensors(chunked), _payload_tensors(whole)):
        assert _bitwise_equal(actual, expected)
    # Padded tail columns are zero in the packed nibbles.
    padded = codec.padded_in_features(17, 16)
    codes = codec.unpack_indices(chunked.indices, out_features=9, padded_in_features=padded)
    assert torch.all(codes[:, 17:] == 0)
    assert chunked.stats["objective"] == pytest.approx(whole.stats["objective"], rel=1e-9, abs=1e-9)


@pytest.mark.parametrize(
    "group_size,selection_group_size",
    [(16, 4), (16, 16), (128, 16), (128, 128)],
)
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_aaac_decode_weight_tile_matches_full(group_size, selection_group_size, dtype):
    generator = torch.Generator().manual_seed(group_size + selection_group_size)
    in_features = 131 if group_size == 128 else 17
    out_features = 5
    weight = torch.randn(out_features, in_features, dtype=torch.float64, generator=generator)
    importance = (
        torch.rand(
            in_features,
            dtype=torch.float64,
            generator=torch.Generator().manual_seed(7),
        )
        + 0.2
    )
    result = aaac_solve(
        weight,
        importance,
        group_size=group_size,
        selection_group_size=selection_group_size,
        outer_iters=1,
        inner_iters=1,
    )
    selection = result.selection if selection_group_size < group_size else None
    full = codec.decode_weight_tile(
        result.indices,
        result.scales,
        result.tables,
        selection,
        out_features=out_features,
        in_features=in_features,
        group_size=group_size,
        selection_group_size=selection_group_size,
        row_start=0,
        row_end=out_features,
        dtype=dtype,
    )
    tiles = []
    for start, stop in ((0, 1), (1, 4), (4, 5)):
        tiles.append(
            codec.decode_weight_tile(
                result.indices,
                result.scales,
                result.tables,
                selection,
                out_features=out_features,
                in_features=in_features,
                group_size=group_size,
                selection_group_size=selection_group_size,
                row_start=start,
                row_end=stop,
                dtype=dtype,
            )
        )
    stitched = torch.cat(tiles, dim=0)
    assert _bitwise_equal(stitched, full)


@pytest.mark.parametrize("device", DEVICES)
def test_aaac_solver_normalized_chunks_bounded(monkeypatch, device):
    target = torch.device(device)
    monkeypatch.setattr(aaac_module, "_ROW_CHUNK_ELEMENTS", 4_096, raising=False)
    monkeypatch.setattr(aaac_module, "_SORT_CHUNK_ELEMENTS", 4_096, raising=False)
    monkeypatch.setattr(aaac_module, "_OBJECTIVE_CHUNK_ELEMENTS", 4_096, raising=False)
    monkeypatch.setattr(codec, "_SCALE_CHUNK_ELEMENTS", 4_096, raising=False)
    generator = torch.Generator().manual_seed(41)
    weight = torch.randn(128, 128, dtype=torch.float64, generator=generator).to(target)
    importance = (torch.rand(128, dtype=torch.float64, generator=generator) + 0.1).to(target)

    def run():
        return aaac_solve(
            weight,
            importance,
            group_size=128,
            selection_group_size=16,
            outer_iters=1,
            inner_iters=1,
        )

    peak = _measure_peak_mib(target, run, ignore=(weight, importance))
    assert peak < 0.50


def _processor_run(device, *, calculate, out_features=128, in_features=256, dtype=torch.float32):
    target = torch.device(device)
    torch.manual_seed(7)
    linear = nn.Linear(in_features, out_features, bias=True).to(device=target, dtype=dtype)
    named = NamedModule(linear, "projection", "projection", 0)
    task = AAAC(named)
    task.return_quantized_weight = bool(calculate)
    generator = torch.Generator().manual_seed(9)
    inputs = torch.randn(4, in_features, dtype=torch.float64, generator=generator).to(target)
    task.add_batch(inputs)
    processor = AAACProcessor.__new__(AAACProcessor)
    processor.tasks = {"projection": task}
    processor.calculate_w_wq_diff = calculate
    processor.lock = threading.RLock()
    processor.draw_progress = lambda *args, **kwargs: None
    processor.record_stat_row = lambda *args, **kwargs: None
    processor.process(named)
    return named, processor


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("calculate", [False, True])
def test_aaac_processor_peak_scratch_bounded(monkeypatch, device, calculate):
    monkeypatch.setattr(aaac_module, "_ROW_CHUNK_ELEMENTS", 4_096, raising=False)
    monkeypatch.setattr(aaac_module, "_SORT_CHUNK_ELEMENTS", 4_096, raising=False)
    monkeypatch.setattr(aaac_module, "_OBJECTIVE_CHUNK_ELEMENTS", 4_096, raising=False)
    monkeypatch.setattr(codec, "_SCALE_CHUNK_ELEMENTS", 4_096, raising=False)
    monkeypatch.setattr(processor_module, "_COPY_TILE_ELEMENTS", 4_096, raising=False)

    def run():
        return _processor_run(device, calculate=calculate)

    peak = _measure_peak_mib(torch.device(device), run)
    assert peak < 0.70


def test_aaac_solver_omits_quantized_weight_but_matches():
    generator = torch.Generator().manual_seed(53)
    weight = torch.randn(19, 67, dtype=torch.float64, generator=generator)
    importance = torch.rand(67, dtype=torch.float64, generator=generator) + 0.1
    full = aaac_solve(
        weight,
        importance,
        group_size=16,
        selection_group_size=4,
        outer_iters=1,
        inner_iters=2,
    )
    lean = aaac_solve(
        weight,
        importance,
        group_size=16,
        selection_group_size=4,
        outer_iters=1,
        inner_iters=2,
        return_quantized_weight=False,
    )
    assert lean.quantized_weight is None
    for name in ("indices", "scales", "tables", "selection"):
        assert _bitwise_equal(getattr(lean, name), getattr(full, name))
    assert lean.stats["objective"] == full.stats["objective"]
    assert lean.stats["objective_history"] == full.stats["objective_history"]

    skipped = aaac_solve(
        weight,
        torch.zeros_like(importance),
        group_size=16,
        selection_group_size=4,
        return_quantized_weight=False,
    )
    assert skipped.skipped
    assert skipped.quantized_weight is None


@pytest.mark.parametrize("layout", ["linear", "conv1d"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize("return_weight", [True, False])
def test_aaac_processor_decoded_copies_match_full_decode(monkeypatch, layout, dtype, return_weight):
    monkeypatch.setattr(processor_module, "_COPY_TILE_ELEMENTS", 256, raising=False)
    torch.manual_seed(61)
    out_features, in_features = 9, 33
    if layout == "linear":
        linear = nn.Linear(in_features, out_features, bias=False)
    else:
        linear = Conv1D(out_features, in_features)
    with torch.no_grad():
        linear.weight.normal_(0, 0.5)
    linear = linear.to(dtype=dtype)
    named = NamedModule(linear, "projection", "projection", 0)
    weight = linear.weight.detach()
    solve_weight = weight.t() if layout == "conv1d" else weight
    generator = torch.Generator().manual_seed(63)
    importance = torch.rand(in_features, dtype=torch.float64, generator=generator) + 0.1
    result = aaac_solve(
        solve_weight.to(torch.float32),
        importance,
        group_size=16,
        selection_group_size=4,
        outer_iters=1,
        inner_iters=1,
        return_quantized_weight=return_weight,
    )
    selection = result.selection if result.selection_group_size < result.group_size else None
    full = codec.decode_weight_tile(
        result.indices,
        result.scales,
        result.tables,
        selection,
        out_features=result.out_features,
        in_features=result.in_features,
        group_size=result.group_size,
        selection_group_size=result.selection_group_size,
        dtype=torch.float32,
    )
    expected_diff = solve_weight.to(torch.float32) - full
    expected_wq = full.to(dtype)
    if layout == "conv1d":
        expected_diff = expected_diff.t()
        expected_wq = expected_wq.t()
    diff, wq = AAACProcessor._decoded_copies(named, result)
    assert wq.device.type == "cpu"
    assert _bitwise_equal(diff, expected_diff)
    assert _bitwise_equal(wq, expected_wq)


@pytest.mark.parametrize("device", DEVICES)
def test_aaac_processor_eora_copies_match_full_decode(device):
    named, processor = _processor_run(device, calculate=True, out_features=9, in_features=33, dtype=torch.float32)
    try:
        result = named.state["aaac_result"]
        selection = result.selection if result.selection_group_size < result.group_size else None
        full = codec.decode_weight_tile(
            result.indices,
            result.scales,
            result.tables,
            selection,
            out_features=result.out_features,
            in_features=result.in_features,
            group_size=result.group_size,
            selection_group_size=result.selection_group_size,
            dtype=torch.float32,
        )
        expected_diff = named.module.weight.data.cpu().to(torch.float32) - full
        expected_wq = full.to(dtype=torch.float32)
        assert named.state["wq"].device.type == "cpu"
        assert _bitwise_equal(named.state["w_wq_diff"], expected_diff)
        assert _bitwise_equal(named.state["wq"], expected_wq)
        assert result.quantized_weight is None
    finally:
        processor._remove_packed_replay(named)
