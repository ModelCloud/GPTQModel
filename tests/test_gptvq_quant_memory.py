# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""GPTVQ quantization-time transient scratch bounds and oracle parity."""

from __future__ import annotations

import weakref
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
from torch.utils._python_dispatch import TorchDispatchMode

from gptqmodel.looper.gptvq_processor import GPTVQProcessor
from gptqmodel.looper.named_module import NamedModule
from gptqmodel.quantization import gptvq_codec as codec
from gptqmodel.quantization.config import CalibrationConfig, GPTVQConfig
from gptqmodel.quantization.gptvq import (
    GPTVQ,
    GPTVQQuantResult,
    select_gptvq_indices,
    solve_gptvq_weight,
)


DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
_MIB = 1 << 20


class _LiveBytesProbe(TorchDispatchMode):
    """Peak live storage bytes of tensors produced by Torch ops in one call."""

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


def _measure(fn, inputs=()):
    probe = _LiveBytesProbe(ignore=inputs)
    with probe:
        out = fn()
    return out, probe.peak


def _qcfg(**overrides):
    values = {
        "bits": 2,
        "damp_percent": 0.01,
        "damp_auto_increment": 0.0,
        "group_size": 2048,
        "group_rows": 8,
        "group_columns": 256,
        "vector_size": 2,
        "index_bits": 4,
        "kmeans_iters": 1,
        "block_size": 128,
        "layout_version": codec.GPTVQ_LAYOUT_VERSION,
        "fallback": None,
    }
    values.update(overrides)
    return SimpleNamespace(**values)


def _bit_equal(actual: torch.Tensor, expected: torch.Tensor) -> bool:
    if actual.shape != expected.shape or actual.dtype != expected.dtype:
        return False
    if actual.numel() == 0:
        return True
    return torch.equal(
        actual.detach().cpu().contiguous().reshape(-1).view(torch.uint8),
        expected.detach().cpu().contiguous().reshape(-1).view(torch.uint8),
    )


def _oracle_decode(packed, table, scale, out_features, in_features, dtype):
    """Independent ``gptvq-d2-v1`` decode without the chunked path."""

    groups = packed.shape[0]
    low = (packed & 0x0F).to(torch.int64)
    high = ((packed >> 4) & 0x0F).to(torch.int64)
    indices = torch.stack((low, high), dim=-1).reshape(groups, 8, 128)
    centroids = table.to(dtype) * scale.to(dtype)[:, None, None]
    gather_index = indices.reshape(groups, 1024, 1).expand(-1, -1, 2)
    values = torch.gather(centroids, 1, gather_index).reshape(groups, 8, 256)
    row_blocks = out_features // 8
    col_blocks = in_features // 256
    blocks = values.reshape(row_blocks, col_blocks, 8, 256)
    return blocks.permute(0, 2, 1, 3).reshape(out_features, in_features).contiguous()


@pytest.mark.parametrize("device", DEVICES)
def test_select_gptvq_indices_bounded_scratch_and_oracle(device):
    generator = torch.Generator(device="cpu").manual_seed(17)
    batch, vectors_count, centroids_count, dims = 64, 1024, 16, 2
    vectors = torch.randn((batch, vectors_count, dims), generator=generator).to(device)
    centroids = torch.randn((batch, centroids_count, dims), generator=generator).to(device)
    weights = (torch.rand((vectors_count, dims), generator=generator) + 0.25).to(device)

    (indices, distances), peak = _measure(
        lambda: select_gptvq_indices(vectors, centroids, weights),
        (vectors, centroids, weights),
    )
    assert peak <= 24 * _MIB

    v64 = vectors.to(torch.float64)
    c64 = centroids.to(torch.float64)
    w64 = weights.to(torch.float64)
    diff = v64.unsqueeze(-2) - c64.unsqueeze(-3)
    oracle_distances = (diff * diff * w64.unsqueeze(-2)).sum(dim=-1)
    oracle_indices = oracle_distances.argmin(dim=-1)
    oracle_min = oracle_distances.amin(dim=-1)
    assert indices.dtype == torch.int64
    assert torch.equal(indices, oracle_indices)
    torch.testing.assert_close(distances, oracle_min, rtol=1e-5, atol=1e-5, check_dtype=False)


@pytest.mark.parametrize("device", DEVICES)
def test_select_gptvq_indices_empty_and_tie_boundaries(device):
    vectors = torch.empty((2, 0, 2), device=device)
    centroids = torch.zeros((2, 3, 2), device=device)
    weights = torch.ones((2,), device=device)
    indices, distances = select_gptvq_indices(vectors, centroids, weights)
    assert indices.shape == (2, 0)
    assert distances.shape == (2, 0)
    assert indices.dtype == torch.int64

    tie_vectors = torch.tensor([[1.0, 0.0]], dtype=torch.float64, device=device)
    tie_centroids = torch.tensor(
        [[0.0, 0.0], [2.0, 0.0], [2.0, 0.0]],
        dtype=torch.float64,
        device=device,
    )
    tie_weights = torch.tensor([[1.0, 1.0]], dtype=torch.float64, device=device)
    tie_indices, tie_distances = select_gptvq_indices(tie_vectors, tie_centroids, tie_weights)
    assert int(tie_indices.item()) == 0
    assert float(tie_distances.item()) == 1.0


@pytest.mark.parametrize("device", DEVICES)
def test_pack_gptvq_indices_bounded_scratch_and_boundaries(device):
    generator = torch.Generator(device="cpu").manual_seed(41)
    indices = torch.randint(0, 16, (4096, 8, 128), generator=generator).to(device)
    packed, peak = _measure(lambda: codec.pack_gptvq_indices(indices), (indices,))
    assert peak <= 8 * _MIB
    assert packed.shape == (4096, 512)
    assert packed.dtype == torch.uint8

    boundary = torch.zeros((1, 8, 128), dtype=torch.uint8, device=device)
    boundary[0, 0, 0] = 0
    boundary[0, 0, 1] = 15
    boundary[0, 0, 2] = 15
    boundary[0, 0, 3] = 0
    boundary[0, 7, 127] = 15
    packed_boundary = codec.pack_gptvq_indices(boundary)
    assert int(packed_boundary[0, 0].item()) == 0xF0
    assert int(packed_boundary[0, 1].item()) == 0x0F
    assert int(packed_boundary[0, 511].item()) == 0xF0

    bad = boundary.clone()
    bad[0, 0, 0] = 16
    with pytest.raises(ValueError):
        codec.pack_gptvq_indices(bad)
    negative = torch.zeros((1, 8, 128), dtype=torch.int8, device=device)
    negative[0, 0, 0] = -1
    with pytest.raises(ValueError):
        codec.pack_gptvq_indices(negative)
    with pytest.raises(ValueError):
        codec.pack_gptvq_indices(torch.zeros((0, 8, 128), dtype=torch.uint8))


@pytest.mark.parametrize("device", DEVICES)
def test_decode_gptvq_weight_bounded_scratch_and_oracle(device):
    generator = torch.Generator(device="cpu").manual_seed(53)
    out_features, in_features = 2048, 2048
    groups = codec.validate_gptvq_dims(out_features, in_features)
    packed = torch.randint(0, 256, (groups, 512), dtype=torch.uint8, generator=generator).to(device)
    table = torch.randint(-127, 128, (groups, 16, 2), dtype=torch.int8, generator=generator).to(device)
    scale = (torch.rand(groups, generator=generator) * 0.05 + 0.01).to(device)
    decoded, peak = _measure(
        lambda: codec.decode_gptvq_weight(
            packed,
            table,
            scale,
            out_features=out_features,
            in_features=in_features,
            dtype=torch.float32,
        ),
        (packed, table, scale),
    )
    assert peak <= 28 * _MIB
    assert decoded.shape == (out_features, in_features)
    assert decoded.dtype == torch.float32

    # Minimal one-group geometry, multi-chunk geometry and FP64 replay.
    for rows, columns, dtype in (
        (8, 256, torch.float32),
        (136, 8192, torch.float64),
    ):
        group_count = codec.validate_gptvq_dims(rows, columns)
        small_packed = torch.randint(0, 256, (group_count, 512), dtype=torch.uint8, generator=generator).to(device)
        small_table = torch.randint(-127, 128, (group_count, 16, 2), dtype=torch.int8, generator=generator).to(device)
        small_scale = (torch.rand(group_count, generator=generator) * 0.05 + 0.01).to(device)
        actual = codec.decode_gptvq_weight(
            small_packed,
            small_table,
            small_scale,
            out_features=rows,
            in_features=columns,
            dtype=dtype,
        )
        expected = _oracle_decode(small_packed, small_table, small_scale, rows, columns, dtype)
        assert torch.equal(actual, expected)


@pytest.mark.parametrize("device", DEVICES)
def test_solve_gptvq_weight_bounded_scratch_and_loss_oracle(device):
    generator = torch.Generator(device="cpu").manual_seed(23)
    rows, columns = 128, 512
    weight = torch.randn((rows, columns), generator=generator).to(device)
    x = torch.randn((columns, 32), generator=generator).to(device)
    hessian = (x @ x.transpose(0, 1)) / 32.0 + 0.05 * torch.eye(columns, device=device)
    result, peak = _measure(
        lambda: solve_gptvq_weight(weight, hessian, kmeans_iters=1, block_size=128),
        (weight, hessian),
    )
    assert peak <= 9 * _MIB

    replayed = codec.decode_gptvq_weight(
        result.indices,
        result.codebook,
        result.codebook_scale,
        out_features=rows,
        in_features=columns,
        dtype=torch.float32,
    )
    assert torch.equal(replayed, result.quantized_weight)
    residual = weight.to(torch.float64) - result.quantized_weight.to(torch.float64)
    hessian64 = hessian.to(torch.float64)
    oracle_loss = float(0.5 * (residual * (residual @ hessian64.transpose(0, 1))).sum().item())
    assert result.stats["loss"] == pytest.approx(oracle_loss, rel=1e-10, abs=1e-10)


@pytest.mark.parametrize("device", DEVICES)
def test_solve_gptvq_weight_zero_and_dead_column_boundaries(device):
    zeros = torch.zeros((8, 256), device=device)
    identity = torch.eye(256, device=device)
    zero_result = solve_gptvq_weight(zeros, identity, kmeans_iters=0)
    assert zero_result.stats["loss"] == 0.0
    assert torch.equal(zero_result.quantized_weight, zeros)

    weight = torch.randn((8, 256), device=device)
    dead_hessian = torch.eye(256, device=device)
    dead_hessian[:128, :128] = 0.0
    dead_result = solve_gptvq_weight(weight, dead_hessian, kmeans_iters=0)
    assert torch.equal(
        dead_result.quantized_weight[:, :128],
        torch.zeros((8, 128), device=device),
    )


@pytest.mark.parametrize("device", DEVICES)
def test_solve_gptvq_owned_hessian_restores_diagonal_and_matches(device):
    generator = torch.Generator(device="cpu").manual_seed(83)
    weight = torch.randn((8, 256), generator=generator).to(device)
    hessian = torch.eye(256, device=device)
    hessian[:128, :128] = 0.0
    hessian_before = hessian.clone()
    copied = solve_gptvq_weight(weight, hessian, kmeans_iters=0)
    owned = solve_gptvq_weight(weight, hessian, kmeans_iters=0, owns_hessian=True)
    assert torch.equal(hessian, hessian_before)
    assert torch.equal(copied.indices, owned.indices)
    assert torch.equal(copied.codebook, owned.codebook)
    assert torch.equal(copied.codebook_scale, owned.codebook_scale)
    assert torch.equal(copied.quantized_weight, owned.quantized_weight)


def test_tiled_loss_matches_fp64_oracle_and_boundaries():
    from gptqmodel.quantization.gptvq import _gptvq_loss

    generator = torch.Generator(device="cpu").manual_seed(61)
    weight = torch.randn((16, 32), generator=generator)
    decoded = weight + 0.25 * torch.randn((16, 32), generator=generator)
    hessian = torch.randn((32, 32), generator=generator)
    residual = weight.to(torch.float64) - decoded.to(torch.float64)
    hessian64 = hessian.to(torch.float64)
    expected = float(0.5 * (residual * (residual @ hessian64.transpose(0, 1))).sum().item())
    for chunk_elements in (1, 3, 7, 64, 1 << 20):
        actual = _gptvq_loss(weight, decoded, hessian, chunk_elements=chunk_elements)
        assert actual == pytest.approx(expected, rel=1e-12, abs=1e-12)
    assert _gptvq_loss(weight, weight, hessian, chunk_elements=1) == 0.0
    with pytest.raises(ValueError):
        _gptvq_loss(weight, decoded, hessian, chunk_elements=0)


@pytest.mark.parametrize("device", DEVICES)
def test_gptvq_task_hessian_merge_bounded_scratch(device):
    torch.manual_seed(11)
    columns = 1024
    qcfg = _qcfg(kmeans_iters=2)
    layer = nn.Linear(columns, 8, bias=False).to(device)
    task = GPTVQ(layer, qcfg)
    x = torch.randn((4, columns), device=device)
    task.add_batch(x)
    chunk = next(iter(task._hess_chunks.values()))
    hessian, peak = _measure(lambda: task.materialize_hessian(device), (chunk,))
    assert peak <= int(1.5 * _MIB)
    expected = 2.0 * (x.transpose(0, 1) @ x) / 4.0
    torch.testing.assert_close(hessian, expected, atol=1e-5, rtol=1e-5)

    x2 = torch.randn((3, columns), device=device)
    task.add_batch(x2)
    chunk2 = next(iter(task._hess_chunks.values()))
    merged, peak = _measure(lambda: task.materialize_hessian(device), (task.H, chunk2))
    assert peak <= int(5.5 * _MIB)
    expected2 = 2.0 * (x.transpose(0, 1) @ x + x2.transpose(0, 1) @ x2) / 7.0
    torch.testing.assert_close(merged, expected2, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize(
    "device",
    [pytest.param("cpu", marks=pytest.mark.cpu)] + [pytest.param("cuda", marks=pytest.mark.gpu)]
    if torch.cuda.is_available()
    else [pytest.param("cpu", marks=pytest.mark.cpu)],
)
def test_gptvq_task_quantize_bounded_scratch_and_replay(device):
    torch.manual_seed(21)
    rows, columns = 128, 1024
    qcfg = _qcfg(kmeans_iters=1)
    layer = nn.Linear(columns, rows, bias=False).to(device)
    task = GPTVQ(layer, qcfg)
    x = torch.randn((4, columns), device=device)
    task.add_batch(x)
    (result, _duration, _loss), peak = _measure(lambda: task.quantize(), (layer.weight,))
    assert peak <= 19 * _MIB
    assert result.quantized_weight.dtype == layer.weight.dtype
    assert result.quantized_weight.shape == (rows, columns)

    replayed = codec.decode_gptvq_weight(
        result.indices,
        result.codebook,
        result.codebook_scale,
        out_features=rows,
        in_features=columns,
        dtype=torch.float32,
    )
    assert torch.equal(replayed, result.quantized_weight)
    residual = layer.weight.detach().to(torch.float64) - (result.quantized_weight.to(torch.float64))
    expected_hessian = 2.0 * (x.transpose(0, 1) @ x) / 4.0
    oracle_loss = float(
        0.5 * (residual * (residual @ expected_hessian.to(torch.float64).transpose(0, 1))).sum().item()
    )
    assert result.stats["loss"] == pytest.approx(oracle_loss, rel=1e-10, abs=1e-10)


def _processor_task(replay, indices, codebook, scale):
    class _Task:
        nsamples = 1

        def quantize(self):
            result = GPTVQQuantResult(
                indices=indices,
                codebook=codebook,
                codebook_scale=scale,
                quantized_weight=replay,
                in_features=replay.shape[1],
                out_features=replay.shape[0],
                bits=2,
                group_size=2048,
                group_rows=8,
                group_columns=256,
                vector_size=2,
                index_bits=4,
                layout_version=codec.GPTVQ_LAYOUT_VERSION,
                stats={"damp": 0.01},
            )
            return result, 0.0, 0.0

        def free(self):
            pass

    return _Task()


@pytest.mark.parametrize("device", DEVICES)
def test_gptvq_processor_diff_and_replay_staging_scratch_is_bounded(device):
    rows = 2048
    generator = torch.Generator(device=device).manual_seed(73)
    weight = torch.randn((rows, rows), generator=generator, dtype=torch.float16, device=device)
    replay = torch.randn((rows, rows), generator=generator, dtype=torch.float16, device=device)
    linear = nn.Linear(rows, rows, bias=False, dtype=torch.float16, device=device)
    with torch.no_grad():
        linear.weight.copy_(weight)
    source = linear.weight.data.clone()
    named = NamedModule(linear, name="proj", full_name="proj", layer_index=0)

    groups = codec.gptvq_group_count(rows, rows)
    indices = torch.zeros((groups, codec.GPTVQ_GROUP_BYTES), dtype=torch.uint8)
    codebook = torch.zeros((groups, codec.GPTVQ_CODEBOOK_SIZE, 2), dtype=torch.int8)
    scale = torch.ones((groups,), dtype=torch.float32)
    processor = GPTVQProcessor(
        tokenizer=None,
        qcfg=GPTVQConfig(kmeans_iters=1),
        calibration=CalibrationConfig(),
        calculate_w_wq_diff=True,
    )
    processor.draw_progress = lambda *args, **kwargs: None
    processor.record_stat_row = lambda *args, **kwargs: None
    processor.tasks["proj"] = _processor_task(replay, indices, codebook, scale)

    def run():
        named.weight.data.copy_(source)
        processor.process(named)

    probe = _LiveBytesProbe(
        ignore=(source, linear.weight.data, replay, indices, codebook, scale)
    )
    with probe:
        run()
    peak_mib = probe.peak / _MIB
    # Base: 48 MiB from two widening copies beside the difference.  The
    # candidate owns one 16 MiB FP32 plane and no second CPU weight copy.
    assert peak_mib < 20.0, f"{device} GPTVQ processor diff peak {peak_mib:.2f} MiB"

    expected_diff = source.to(torch.float32) - replay.to(torch.float32)
    assert _bit_equal(named.state["w_wq_diff"], expected_diff)


@pytest.mark.parametrize("device", DEVICES)
def test_gptvq_processor_fp32_diff_does_not_mutate_source(device):
    rows, cols = 16, 256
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
    groups = codec.gptvq_group_count(rows, cols)
    indices = torch.zeros((groups, codec.GPTVQ_GROUP_BYTES), dtype=torch.uint8)
    codebook = torch.zeros((groups, codec.GPTVQ_CODEBOOK_SIZE, 2), dtype=torch.int8)
    scale = torch.ones((groups,), dtype=torch.float32)
    processor = GPTVQProcessor(
        tokenizer=None,
        qcfg=GPTVQConfig(kmeans_iters=1),
        calibration=CalibrationConfig(),
        calculate_w_wq_diff=True,
    )
    processor.draw_progress = lambda *args, **kwargs: None
    processor.record_stat_row = lambda *args, **kwargs: None
    processor.tasks["proj"] = _processor_task(replay, indices, codebook, scale)

    processor.process(named)
    assert _bit_equal(original_weight, original_bits), "process mutated the FP32 source storage"
    assert _bit_equal(source, source_bits), "process mutated the source weight"
    assert _bit_equal(replay, replay_bits), "process mutated the replay weight"
    assert _bit_equal(named.state["w_wq_diff"], expected)
    assert (
        named.weight.data.untyped_storage().data_ptr()
        == replay.untyped_storage().data_ptr()
    )


@pytest.mark.parametrize("device", DEVICES)
def test_gptvq_processor_stages_replay_weight_on_device(device):
    rows, cols = 16, 256
    generator = torch.Generator(device=device).manual_seed(83)
    weight = torch.randn((rows, cols), generator=generator, dtype=torch.float16, device=device)
    replay = torch.randn((rows, cols), generator=generator, dtype=torch.float16, device=device)
    linear = nn.Linear(cols, rows, bias=False, dtype=torch.float16, device=device)
    with torch.no_grad():
        linear.weight.copy_(weight)
    named = NamedModule(linear, name="proj", full_name="proj", layer_index=0)
    groups = codec.gptvq_group_count(rows, cols)
    indices = torch.zeros((groups, codec.GPTVQ_GROUP_BYTES), dtype=torch.uint8)
    codebook = torch.zeros((groups, codec.GPTVQ_CODEBOOK_SIZE, 2), dtype=torch.int8)
    scale = torch.ones((groups,), dtype=torch.float32)
    processor = GPTVQProcessor(
        tokenizer=None,
        qcfg=GPTVQConfig(kmeans_iters=1),
        calibration=CalibrationConfig(),
        calculate_w_wq_diff=True,
    )
    processor.draw_progress = lambda *args, **kwargs: None
    processor.record_stat_row = lambda *args, **kwargs: None
    processor.tasks["proj"] = _processor_task(replay, indices, codebook, scale)

    processor.process(named)
    staged_wq = named.state["wq"]
    # EoRA consumes the device replay tensor before submodule_finalize moves
    # the same storage to CPU, so no second full CPU weight is staged here.
    assert staged_wq.device == named.weight.device
    assert (
        staged_wq.untyped_storage().data_ptr()
        == named.weight.data.untyped_storage().data_ptr()
    )
