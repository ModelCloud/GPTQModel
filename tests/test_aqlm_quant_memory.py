# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""AQLM quantization-time transient memory, parity and boundary regressions."""

from __future__ import annotations

import weakref
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
from torch.utils._python_dispatch import TorchDispatchMode

from gptqmodel.looper.aqlm_processor import AQLMProcessor
from gptqmodel.looper.named_module import NamedModule
from gptqmodel.quantization import aqlm as aqlm_module
from gptqmodel.quantization.aqlm import AQLM
from gptqmodel.quantization.aqlm_codec import (
    code_container_dtype,
    decode_aqlm_weight,
    pack_codebook_indices,
    unpack_codebook_indices,
)
from gptqmodel.quantization.config import AQLMConfig, CalibrationConfig


MIB = 1024 * 1024
DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


class _LiveBytesProbe(TorchDispatchMode):
    """Peak live bytes of tensors produced by Torch ops during one call."""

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
        self.peak = max(self.peak, sum(size for _, size in self._refs.values()))

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        result = func(*args, **(kwargs or {}))
        self._track(result)
        return result


def _bit_equal(actual: torch.Tensor, expected: torch.Tensor) -> bool:
    if actual.shape != expected.shape or actual.dtype != expected.dtype:
        return False
    if actual.numel() == 0:
        return True
    return torch.equal(
        actual.detach().cpu().contiguous().reshape(-1).view(torch.uint8),
        expected.detach().cpu().contiguous().reshape(-1).view(torch.uint8),
    )


def _config(**overrides):
    kwargs = {
        "num_codebooks": 1,
        "nbits_per_codebook": 8,
        "in_group_size": 8,
        "epochs": 0,
        "steps_per_epoch": 0,
        "kmeans_iters": 2,
        "kmeans_sample_limit": 256,
        "kmeans_seed": 11,
        "beam_size": 1,
    }
    kwargs.update(overrides)
    return AQLMConfig(**kwargs)


def _layer(rows, cols, device, seed=123):
    layer = nn.Linear(cols, rows, bias=False, device=device)
    generator = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        layer.weight.copy_(torch.randn((rows, cols), generator=generator).to(device))
    return layer


def _measure_peak(device: str, run, ignore=()) -> float:
    if device == "cuda":
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        baseline = torch.cuda.memory_allocated()
        result = run()
        torch.cuda.synchronize()
        peak = (torch.cuda.max_memory_allocated() - baseline) / MIB
        del result
        return peak
    probe = _LiveBytesProbe(ignore)
    with probe:
        result = run()
    del result
    return probe.peak / MIB


def _quantize_peak(rows: int, cols: int, device: str) -> float:
    layer = _layer(rows, cols, device)
    inputs = torch.randn(rows, cols, generator=torch.Generator().manual_seed(7)).to(device)
    config = _config(epochs=0, steps_per_epoch=0)

    def run():
        task = AQLM(layer, config)
        task.fallback = None
        task.add_batch(inputs)
        return task.quantize()

    # Warm up lazy Torch kernels/workspaces before the measured call.
    run()
    return _measure_peak(
        device,
        run,
        ignore=(layer.weight, inputs),
    )


@pytest.mark.parametrize("device", DEVICES)
def test_aqlm_quantize_peak_transient_memory_is_bounded(device):
    rows = cols = 512 if device == "cpu" else 2048
    peak = _quantize_peak(rows, cols, device)
    # Unmodified base: 31.5 MiB CPU / 272.0 MiB CUDA at these shapes.
    limit = 26.0 if device == "cpu" else 140.0
    assert peak < limit, f"{device} AQLM quantize peak {peak:.2f} MiB"


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("tile_rows", [64, None])
def test_aqlm_decode_peak_scratch_is_bounded(device, tile_rows):
    if device == "cpu":
        rows, cols = (512, 1024) if tile_rows is not None else (2048, 2048)
    else:
        rows, cols = (2048, 2048)
    generator = torch.Generator().manual_seed(17)
    codebooks = torch.randn((2, 256, 1, 8), generator=generator).to(device)
    codes = pack_codebook_indices(
        torch.randint(0, 256, (rows, cols // 8, 2), generator=generator),
        8,
    ).to(device)
    scales = (torch.rand((rows, 1, 1, 1), generator=generator) + 0.5).to(device)

    def run():
        return decode_aqlm_weight(
            codebooks,
            codes,
            scales,
            out_dtype=torch.float32,
            device=device,
            tile_rows=tile_rows,
        )

    run()  # warm allocator/workspaces
    peak = _measure_peak(device, run, ignore=(codebooks, codes, scales))
    # Unmodified base: tiled 5.25 CPU / 40.5 CUDA MiB, full 56.0 MiB.
    if tile_rows is None:
        limit = 40.0
    else:
        limit = 4.0 if device == "cpu" else 25.0
    assert peak < limit, f"{device} AQLM decode tile={tile_rows} peak {peak:.2f} MiB"


@pytest.mark.parametrize("device", DEVICES)
def test_symmetrize_hessian_inplace_matches_full_expression(device):
    helper = getattr(aqlm_module, "_symmetrize_hessian_inplace", None)
    if helper is None:
        pytest.skip("in-place Hessian symmetrization is introduced by this change")
    size = aqlm_module._HESSIAN_TILE_ROWS + 1
    generator = torch.Generator().manual_seed(29)
    raw = torch.randn((size, size), generator=generator, dtype=torch.float64).to(device)
    raw[0, 0] = 0.0
    raw[1, 1] = -0.0
    expected = 0.5 * (raw + raw.t())
    actual = raw.clone()
    helper(actual)
    assert _bit_equal(actual, expected)


@pytest.mark.parametrize("device", DEVICES)
def test_owned_hessian_path_preserves_bitwise_results_and_caller_contract(device):
    generator = torch.Generator().manual_seed(31)
    weight = torch.randn((8, 16), generator=generator).to(device)
    inputs = torch.randn((32, 16), generator=generator).to(device)
    hessian = inputs.to(torch.float64).t() @ inputs.to(torch.float64) / 32.0
    # Non-symmetric input exercises the 0.5 * (H + H.T) normalization path.
    asymmetric = (
        hessian
        + torch.triu(
            torch.randn((16, 16), generator=generator, dtype=torch.float64).to(device),
            diagonal=1,
        )
        * 1e-3
    )
    config = _config(epochs=1, steps_per_epoch=2, beam_size=2)

    def task():
        layer = nn.Linear(16, 8, bias=False, device=device)
        layer.weight.data.copy_(weight)
        solver = AQLM(layer, config)
        solver.fallback = None
        solver.nsamples = 16
        return solver

    caller_hessian = asymmetric.clone()
    unowned, loss_a = task().quantize_weight(weight, caller_hessian, target_dtype=torch.float32)
    assert _bit_equal(caller_hessian, asymmetric)

    owned_hessian = asymmetric.clone()
    owned, loss_b = task().quantize_weight(weight, owned_hessian, target_dtype=torch.float32, owns_hessian=True)
    assert loss_a == loss_b
    for name in ("codebooks", "codes", "scales", "quantized_weight"):
        assert _bit_equal(getattr(unowned, name), getattr(owned, name)), name


@pytest.mark.parametrize("device", DEVICES)
def test_incremental_hessian_materialization_matches_batched_reference(device):
    layer = nn.Linear(8, 4, bias=False, device=device)
    solver = AQLM(layer, _config())
    batches = [
        torch.randn((rows, 8), generator=torch.Generator().manual_seed(100 + rows)).to(device) for rows in (7, 5, 3)
    ]
    reference = torch.zeros((8, 8), dtype=torch.float64, device=device)
    total = 0
    for batch in batches:
        solver.add_batch(batch)
        flat = batch.to(torch.float64)
        partial = torch.zeros_like(reference)
        partial.addmm_(flat.t(), flat)
        if total:
            reference.mul_(float(total))
        reference.add_(partial)
        total += flat.shape[0]
        reference.div_(float(total))
        assert _bit_equal(solver.materialize_hessian(device), reference)
        # Re-materializing without a new batch returns the same cached values.
        assert _bit_equal(solver.materialize_hessian(device), reference)


def _manual_decode(codebooks, codes, scales):
    num_codebooks, _, _, in_group_size = codebooks.shape
    out_features, num_groups, _ = codes.shape
    unsigned = unpack_codebook_indices(codes, 8)
    result = torch.zeros(
        (out_features, num_groups * in_group_size),
        dtype=torch.float64,
        device=codes.device,
    )
    for out_index in range(out_features):
        for group_index in range(num_groups):
            vector = torch.zeros(in_group_size, dtype=torch.float64, device=codes.device)
            for codebook_index in range(num_codebooks):
                code = int(unsigned[out_index, group_index, codebook_index])
                vector += codebooks[codebook_index, code].reshape(-1).to(torch.float64)
            start = group_index * in_group_size
            stop = start + in_group_size
            result[out_index, start:stop] = vector * float(scales[out_index, 0, 0, 0])
    return result


def test_aqlm_quantize_loss_matches_independent_fp64_scalar_oracle():
    generator = torch.Generator().manual_seed(37)
    weight = torch.randn((4, 8), generator=generator)
    inputs = torch.randn((32, 8), generator=generator)
    hessian = inputs.to(torch.float64).t() @ inputs.to(torch.float64) / 32.0
    layer = nn.Linear(8, 4, bias=False)
    layer.weight.data.copy_(weight)
    solver = AQLM(layer, _config(epochs=1, steps_per_epoch=2, beam_size=2))
    solver.fallback = None
    solver.nsamples = 16
    result, loss = solver.quantize_weight(weight, hessian, target_dtype=torch.float32)

    decoded = _manual_decode(result.codebooks, result.codes, result.scales)
    error = decoded - weight.to(torch.float64)
    oracle = float((error * (error @ hessian)).sum() / weight.shape[0])
    assert loss == pytest.approx(oracle, rel=1e-6, abs=1e-8)
    assert result.stats["loss"] == loss


@pytest.mark.parametrize("bits", (8, 12, 16))
def test_pack_unpack_boundaries_and_empty_shapes(bits):
    size = 1 << bits
    half = size >> 1
    empty = torch.empty((0, 2), dtype=torch.int64)
    packed_empty = pack_codebook_indices(empty, bits)
    assert packed_empty.shape == (0, 2)
    assert packed_empty.dtype == code_container_dtype(bits)
    unpacked_empty = unpack_codebook_indices(packed_empty, bits)
    assert unpacked_empty.shape == (0, 2)
    assert unpacked_empty.dtype == torch.int64

    indices = torch.tensor([[0, 1, half - 1, half, size - 2, size - 1]], dtype=torch.int64)
    packed = pack_codebook_indices(indices, bits)
    expected = torch.tensor([[0, 1, half - 1, -half, -2, -1]], dtype=code_container_dtype(bits))
    assert torch.equal(packed, expected)
    assert torch.equal(unpack_codebook_indices(packed, bits), indices)


@pytest.mark.parametrize("device", DEVICES)
def test_decode_single_row_and_empty_boundaries_match_scalar_oracle(device):
    codebooks = torch.randn((1, 256, 1, 1), generator=torch.Generator().manual_seed(41), dtype=torch.float64).to(
        device
    )
    codes = pack_codebook_indices(torch.tensor([[[255]]], dtype=torch.int64, device=device), 8)
    scales = torch.tensor([[[[0.5]]]], dtype=torch.float64, device=device)
    actual = decode_aqlm_weight(codebooks, codes, scales, out_dtype=torch.float64, device=device)
    expected = codebooks[0, 255].reshape(1, 1) * 0.5
    assert _bit_equal(actual, expected)

    empty_codes = torch.empty((0, 1, 1), dtype=torch.int8, device=device)
    empty_scales = torch.empty((0, 1, 1, 1), dtype=torch.float64, device=device)
    empty = decode_aqlm_weight(
        codebooks, empty_codes, empty_scales, out_dtype=torch.float64, device=device, tile_rows=1
    )
    assert tuple(empty.shape) == (0, 1)
    assert empty.dtype == torch.float64


@pytest.mark.parametrize("device", DEVICES)
def test_add_batch_bounds_activation_widen_and_matches_fp64_oracle(device):
    columns, tokens = 1024, 2048
    generator = torch.Generator().manual_seed(61)
    inputs = torch.randn(
        (tokens, columns),
        generator=generator,
        dtype=torch.float16,
    ).to(device)
    layer = nn.Linear(columns, 4, bias=False, device=device)
    config = _config()

    def run():
        task = AQLM(layer, config)
        task.fallback = None
        task.add_batch(inputs)
        return task

    peak = _measure_peak(device, run, ignore=(inputs, layer.weight))
    # The old full-batch FP64 widening materializes 16 MiB beside the
    # 8 MiB Gram (24 MiB CPU / 32.12 MiB CUDA including the GEMM workspace).
    # Bounded 8 MiB chunks stay below 16 MiB CPU / 24.12 MiB CUDA.
    limit = 20.0 if device == "cpu" else 28.0
    assert peak < limit, f"{device} add_batch peak {peak:.2f} MiB"

    task = AQLM(layer, config)
    task.fallback = None
    task.add_batch(inputs)
    actual = task.materialize_hessian(device)
    flat = inputs.to(torch.float64)
    expected = flat.t() @ flat / float(tokens)
    if device == "cpu":
        # CPU BLAS accumulates each element in row order; chunking the rows
        # preserves that order and therefore the exact bits.
        assert _bit_equal(actual, expected)
    else:
        error = (actual - expected).abs()
        assert float(error.max()) <= 1e-9
        assert float(error.sum() / expected.abs().sum()) <= 1e-12
    assert bool(torch.isfinite(actual).all())


@pytest.mark.parametrize("device", DEVICES)
def test_all_finite_chunks_internal_isinf_plane(device):
    tensor = torch.randn(
        (4096, 4096),
        generator=torch.Generator().manual_seed(67),
        dtype=torch.float32,
    ).to(device)
    peak = _measure_peak(device, lambda: aqlm_module._all_finite(tensor), ignore=(tensor,))
    limit = 8.0 if device == "cpu" else 24.0
    assert peak < limit, f"{device} _all_finite peak {peak:.2f} MiB"
    assert aqlm_module._all_finite(tensor)

    tensor[-1, -1] = float("nan")
    assert not aqlm_module._all_finite(tensor)
    tensor[-1, -1] = float("inf")
    assert not aqlm_module._all_finite(tensor)
    tensor[-1, -1] = float("-inf")
    assert not aqlm_module._all_finite(tensor)


@pytest.mark.parametrize("device", DEVICES)
def test_solver_epoch_scratch_is_bounded(device):
    rows = 1024 if device == "cpu" else 4096
    layer = _layer(rows, rows, device)
    generator = torch.Generator().manual_seed(71)
    inputs = torch.randn((rows, rows), generator=generator).to(device)
    config = _config(epochs=1, steps_per_epoch=0, beam_size=1)

    def run():
        task = AQLM(layer, config)
        task.fallback = None
        task.add_batch(inputs)
        return task.quantize()

    peak = _measure_peak(device, run, ignore=(layer.weight, inputs))
    limit = 34.0 if device == "cpu" else 310.0
    # Unmodified base: 36.02 MiB CPU at 1024 and 344.21 MiB CUDA at 4096;
    # the bounded solver measures 32.02 CPU and 304.64 CUDA.
    assert peak < limit, f"{device} AQLM epoch solver peak {peak:.2f} MiB"


@pytest.mark.parametrize("device", DEVICES)
def test_processor_diff_and_replay_staging_scratch_is_bounded(device):
    rows = 2048
    generator = torch.Generator(device=device).manual_seed(73)
    weight = torch.randn((rows, rows), generator=generator, dtype=torch.float16, device=device)
    replay = torch.randn((rows, rows), generator=generator, dtype=torch.float16, device=device)
    linear = nn.Linear(rows, rows, bias=False, dtype=torch.float16, device=device)
    with torch.no_grad():
        linear.weight.copy_(weight)
    source = linear.weight.data.clone()
    named = NamedModule(linear, name="proj", full_name="proj", layer_index=0)

    codebooks = torch.zeros((1, 256, 1, 8), dtype=torch.float16)
    codes = torch.zeros((rows, rows // 8, 1), dtype=torch.int8)
    scales = torch.ones((rows, 1, 1, 1), dtype=torch.float16)
    class _Task:
        nsamples = 1

        def quantize(self):
            return (
                SimpleNamespace(
                    codebooks=codebooks,
                    codes=codes,
                    scales=scales,
                    quantized_weight=replay,
                    stats={},
                ),
                0.0,
                0.0,
            )

        def free(self):
            pass

    qcfg = AQLMConfig(
        num_codebooks=1,
        nbits_per_codebook=8,
        in_group_size=8,
        epochs=0,
        steps_per_epoch=0,
    )
    processor = AQLMProcessor(
        tokenizer=None,
        qcfg=qcfg,
        calibration=CalibrationConfig(),
        calculate_w_wq_diff=True,
    )
    processor.draw_progress = lambda *args, **kwargs: None
    processor.record_stat_row = lambda *args, **kwargs: None
    processor.tasks["proj"] = _Task()

    def run():
        named.weight.data.copy_(source)
        processor.process(named)

    peak = _measure_peak(
        device,
        run,
        ignore=(source, linear.weight.data, replay, codebooks, codes, scales),
    )
    # Base: 48 MiB CPU / 48 MiB CUDA from two widening copies beside the
    # difference.  The candidate owns one 16 MiB FP32 plane and no CPU copy.
    assert peak < 40.0, f"{device} AQLM processor diff peak {peak:.2f} MiB"

    expected_diff = source.to(torch.float32) - replay.to(torch.float32)
    assert _bit_equal(named.state["w_wq_diff"], expected_diff)
    # The replay weight is retained for the forward pass; EoRA consumes the
    # same storage before moving its final copy to CPU.
    staged_wq = named.state["wq"]
    assert staged_wq.device == named.weight.device
    assert staged_wq.untyped_storage().data_ptr() == named.weight.data.untyped_storage().data_ptr()


@pytest.mark.parametrize("device", DEVICES)
def test_processor_fp32_diff_owns_copy_and_does_not_mutate_source(device):
    rows, cols = 16, 16
    generator = torch.Generator(device=device).manual_seed(79)
    source = torch.randn((rows, cols), generator=generator, dtype=torch.float32, device=device)
    replay = torch.randn((rows, cols), generator=generator, dtype=torch.float32, device=device)
    source_bits = source.clone()
    replay_bits = replay.clone()
    expected = source_bits - replay_bits

    linear = nn.Linear(cols, rows, bias=False, dtype=torch.float32, device=device)
    with torch.no_grad():
        linear.weight.copy_(source_bits)
    original_weight = linear.weight.data
    original_bits = linear.weight.data.clone()
    named = NamedModule(linear, name="proj", full_name="proj", layer_index=0)
    codebooks = torch.zeros((1, 256, 1, 8), dtype=torch.float32)
    codes = torch.zeros((rows, cols // 8, 1), dtype=torch.int8)
    scales = torch.ones((rows, 1, 1, 1), dtype=torch.float32)

    class _Task:
        nsamples = 1

        def quantize(self):
            return (
                SimpleNamespace(
                    codebooks=codebooks,
                    codes=codes,
                    scales=scales,
                    quantized_weight=replay,
                    stats={},
                ),
                0.0,
                0.0,
            )

        def free(self):
            pass

    qcfg = AQLMConfig(
        num_codebooks=1,
        nbits_per_codebook=8,
        in_group_size=8,
        epochs=0,
        steps_per_epoch=0,
    )
    processor = AQLMProcessor(
        tokenizer=None,
        qcfg=qcfg,
        calibration=CalibrationConfig(),
        calculate_w_wq_diff=True,
    )
    processor.draw_progress = lambda *args, **kwargs: None
    processor.record_stat_row = lambda *args, **kwargs: None
    processor.tasks["proj"] = _Task()

    processor.process(named)
    assert _bit_equal(original_weight, original_bits), "process mutated the FP32 source storage"
    assert _bit_equal(named.state["w_wq_diff"], expected)
    assert _bit_equal(replay, replay_bits), "process mutated the replay weight"
    assert named.weight.data.untyped_storage().data_ptr() == replay.untyped_storage().data_ptr()

    diff = AQLMProcessor._w_wq_diff(source, replay)
    assert _bit_equal(source, source_bits), "source weight was mutated by _w_wq_diff"
    assert _bit_equal(replay, replay_bits), "replay weight was mutated by _w_wq_diff"
    assert _bit_equal(diff, expected)
    assert diff.untyped_storage().data_ptr() != source.untyped_storage().data_ptr()


@pytest.mark.parametrize("device", DEVICES)
def test_initialize_codes_releases_assignment_before_next_fit(monkeypatch, device):
    weight = torch.arange(512, device=device, dtype=torch.float32).reshape(16, 32)
    scales = torch.ones(16, device=device)
    options = {
        "num_codebooks": 3,
        "codebook_size": 8,
        "in_group_size": 8,
        "kmeans_iters": 1,
        "kmeans_seed": 42,
        "kmeans_sample_limit": 32,
    }
    expected = AQLM._initialize_codes(None, weight, scales, **options)
    fit = aqlm_module._fit_kmeans
    assign = aqlm_module._assign_centers
    assignments = []
    destinations = []

    def record_assignment(vectors, centers, **kwargs):
        result = assign(vectors, centers, **kwargs)
        if vectors.shape[0] == 64:
            assignments.append(weakref.ref(result))
            destinations.append((result.data_ptr(), result.stride(0)))
        return result

    def check_fit(*args, **kwargs):
        assert all(ref() is None for ref in assignments)
        return fit(*args, **kwargs)

    monkeypatch.setattr(aqlm_module, "_assign_centers", record_assignment)
    monkeypatch.setattr(aqlm_module, "_fit_kmeans", check_fit)
    actual = AQLM._initialize_codes(None, weight, scales, **options)
    assert len(assignments) == 3
    codes = actual[1]
    assert destinations == [(codes[:, :, i].data_ptr(), codes.stride(1)) for i in range(3)]
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)


@pytest.mark.parametrize("device", DEVICES)
def test_assign_centers_reuses_difference_scratch(device):
    vectors = torch.randn(129, 8, device=device)
    centers = torch.randn(256, 8, device=device)
    centers[1].copy_(centers[0])
    vectors[-1].copy_(centers[0])
    expected = (vectors[:, None] - centers).square().sum(-1).argmin(-1)
    probe = _LiveBytesProbe(ignore=(vectors, centers))
    with probe:
        actual = aqlm_module._assign_centers(vectors, centers, chunk_rows=64)
    assert torch.equal(actual, expected)
    # One difference tile plus distances and small output buffers.
    assert probe.peak < 64 * 256 * 8 * 4 * 1.5


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("with_hessian", [False, True])
def test_gradient_chunks_release_dense_scratch(device, with_hessian):
    rows, cols = 512, 1024
    task = AQLM(_layer(rows, cols, device), _config())
    weight = torch.zeros(rows, cols, device=device)
    hessian = torch.eye(cols, device=device) if with_hessian else None
    books = torch.ones(2, 16, 8, device=device)
    scales = torch.ones(rows, device=device)
    codes = torch.zeros(rows, cols // 8, 2, device=device, dtype=torch.long)
    inputs = (weight, hessian, books, scales, codes)
    probe = _LiveBytesProbe(ignore=inputs)
    with probe:
        grad_books, grad_scales = task._gradients(*inputs)
    peak = probe.peak / MIB
    # Each component has error 2 and gradient 4 / rows. Only entry zero contributes.
    expected = torch.zeros_like(books)
    expected[:, 0] = 4 * (cols // 8)
    assert torch.equal(grad_books, expected)
    assert torch.equal(grad_scales, torch.full_like(scales, 8 * cols / rows))
    # Each 256-row FP32 tile is 1 MiB. Include grouping and sorting workspace.
    assert peak < 7, f"{device} gradient peak {peak:.2f} MiB"


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("with_hessian", [False, True])
def test_objective_releases_dense_tiles(device, with_hessian):
    rows, cols = 513, 512
    task = AQLM(_layer(rows, cols, device), _config())
    weight = torch.ones(rows, cols, device=device)
    hessian = 2 * torch.eye(cols, dtype=torch.float64, device=device) if with_hessian else None
    books = torch.ones(2, 16, 8, device=device)
    scales = torch.full((rows,), 2.0, device=device)
    scales[-1] = 0
    codes = torch.zeros(rows, cols // 8, 2, device=device, dtype=torch.long)
    inputs = (weight, hessian, books, scales, codes)
    probe = _LiveBytesProbe(ignore=inputs)
    with probe:
        loss = task._objective_loss(*inputs)
    # Error is three on the two full chunks and minus one on the last row.
    expected = ((rows - 1) * 9 + 1) * cols * (2 if with_hessian else 1) / rows
    assert loss == expected
    # At most three 1 MiB FP64 tiles plus small codebooks and indices.
    assert probe.peak < 4 * MIB
