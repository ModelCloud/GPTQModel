# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""VPTQ forward must decode bounded tiles instead of a full dense weight (#10601).

``VPTQLinear.forward`` used to call ``dequantize()`` for the whole layer on
every token. A 4096x4096 BF16 projection materialized an FP32 copy of the
weight (64 MiB) plus the gathered codebook tiles, so every decode step paid
the full dense reconstruction cost and could OOM large layers. The forward now
decodes bounded output-row tiles and reduces each tile into its own output
columns, so the transient stays proportional to the tile instead of the layer.

The oracles below rebuild the expected dense weight from the stored codes
without calling ``VPTQLinear.dequantize`` or the tiled helper.
"""

from __future__ import annotations

import weakref

import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode

import gptqmodel.nn_modules.qlinear.vptq_torch as vptq_torch_module
from gptqmodel.nn_modules.qlinear.vptq_torch import VPTQLinear
from gptqmodel.utils.vptq import pack_vptq_indices
from tests.test_torch_weight_storage import state_tensors


DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
DTYPES = [torch.float16, torch.bfloat16]


@pytest.fixture
def small_tiles(monkeypatch):
    monkeypatch.setattr(vptq_torch_module, "_VPTQ_FORWARD_TILE_MAX_ROWS", 1024)


def _iter_tensors(value):
    if torch.is_tensor(value):
        yield value
    elif isinstance(value, (list, tuple)):
        for item in value:
            yield from _iter_tensors(item)


class PeakAllocationBytes(TorchDispatchMode):
    """Track the peak bytes of tensors freshly allocated inside the block."""

    def __init__(self):
        self._live = {}
        self.peak = 0

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        output = func(*args, **(kwargs or {}))
        for tensor in _iter_tensors(output):
            if tensor._base is not None or tensor.untyped_storage().nbytes() == 0:
                continue
            key = id(tensor)
            if key not in self._live:
                self._live[key] = (
                    weakref.ref(tensor),
                    tensor.untyped_storage().nbytes(),
                )
        for key, (ref, _) in list(self._live.items()):
            if ref() is None:
                del self._live[key]
        live = sum(size for _, size in self._live.values())
        self.peak = max(self.peak, live)
        return output


def _codes(shape, bound, generator):
    return torch.randint(0, bound, shape, generator=generator, dtype=torch.int64)


def _packed_module(
    *,
    in_features,
    out_features,
    dtype,
    vector_lens=(-1, 8),
    num_centroids=(-1, 16),
    num_res_centroids=(-1, -1),
    npercent=0.0,
    group_size=128,
    enable_perm=False,
    enable_norm=False,
    norm_dim=0,
    seed=10601,
):
    module = VPTQLinear(
        bits=4,
        in_features=in_features,
        out_features=out_features,
        bias=False,
        vector_lens=vector_lens,
        num_centroids=num_centroids,
        num_res_centroids=num_res_centroids,
        npercent=npercent,
        group_size=group_size,
        dtype=dtype,
        enable_perm=enable_perm,
        enable_norm=enable_norm,
        norm_dim=norm_dim,
    )
    generator = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        module.centroids.weight.copy_(
            (torch.randn(module.centroids.weight.shape, generator=generator) * 0.2).to(dtype)
        )
        if module.enable_residual:
            module.res_centroids.weight.copy_(
                (torch.randn(module.res_centroids.weight.shape, generator=generator) * 0.05).to(dtype)
            )
        if module.enable_outlier:
            module.outlier_centroids.weight.copy_(
                (torch.randn(module.outlier_centroids.weight.shape, generator=generator) * 0.2).to(dtype)
            )
        if module.enable_norm:
            module.weight_scale.fill_(1.0)
            module.weight_bias.fill_(0.05)
        if module.enable_perm:
            perm = torch.randperm(in_features, generator=generator, dtype=torch.int32)
            module.perm.copy_(perm)
            module.inverse_perm.copy_(torch.argsort(perm.to(torch.int64), stable=True).to(torch.int32))

        main_codes = _codes(
            (module.group_num, module.num_indices, module.group_size),
            module.num_centroids,
            generator,
        )
        res_codes = None
        if module.enable_residual:
            res_codes = _codes(
                (module.group_num, module.num_indices, module.group_size),
                module.num_res_centroids,
                generator,
            )
        packed = torch.stack(
            [
                pack_vptq_indices(
                    main_codes[g],
                    module.index_bits,
                    res_indices=None if res_codes is None else res_codes[g],
                    res_bits=module.res_index_bits,
                )
                for g in range(module.group_num)
            ]
        )
        module.indices.copy_(packed)
        outlier_codes = None
        if module.enable_outlier:
            outlier_codes = _codes(
                (1, module.outlier_num_indices, module.outlier_size),
                module.outlier_num_centroids,
                generator,
            )
            module.outlier_indices.copy_(outlier_codes)
    module._refresh_codebook_bound()
    module.optimized = True
    return module, main_codes, res_codes, outlier_codes


def _oracle_weight(
    module,
    main_codes,
    res_codes,
    outlier_codes,
    *,
    dtype,
):
    """Rebuild the dense weight from the known codes with an independent walk."""

    rows = module.num_indices * module.vector_len
    columns = module.group_num * module.group_size
    weight = torch.zeros((rows, columns), dtype=torch.float64)
    for group in range(module.group_num):
        centroids = module.centroids.weight[group].to(torch.float64).reshape(
            module.num_centroids, module.vector_len
        )
        selected = centroids[main_codes[group].to(centroids.device)]  # [I, G, V]
        if res_codes is not None:
            residual = module.res_centroids.weight[group].to(torch.float64).reshape(
                module.num_res_centroids, module.vector_len
            )
            selected = selected + residual[res_codes[group].to(residual.device)]
        selected = selected.permute(0, 2, 1).reshape(rows, module.group_size)
        weight[:, group * module.group_size : (group + 1) * module.group_size] = selected
    weight = weight[: module.out_features, : module.in_features]

    if module.enable_outlier:
        outlier = module.outlier_centroids.weight[0].to(torch.float64).reshape(
            module.outlier_num_centroids, module.outlier_vector_len
        )
        selected = outlier[outlier_codes.reshape(-1).to(outlier.device)]
        selected = selected.reshape(
            module.outlier_num_indices, module.outlier_size, module.outlier_vector_len
        )
        selected = selected.permute(0, 2, 1).reshape(-1, module.outlier_size)
        selected = selected[: module.out_features]
        weight = torch.cat([selected, weight], dim=1)

    weight = weight[:, : module.in_features]
    if module.enable_perm:
        weight = weight[:, module.inverse_perm.to(torch.int64)]
    if module.enable_norm:
        scale = module.weight_scale.to(torch.float64)
        offset = module.weight_bias.to(torch.float64)
        if module.norm_dim != 0:
            scale = scale.unsqueeze(1)
            offset = offset.unsqueeze(1)
        weight = weight * scale + offset
    return weight.to(dtype)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", DTYPES)
def test_vptq_tiled_decode_bounds_transient_allocation(device, dtype, small_tiles):
    """Each tile's decode scratch must stay below one dense weight."""

    in_features, out_features = 2048, 4096
    module, *_ = _packed_module(
        in_features=in_features,
        out_features=out_features,
        dtype=dtype,
        num_res_centroids=(-1, 4),
    )
    module = module.to(device).eval()
    bounds = module._forward_tile_bounds()
    assert bounds is not None and len(bounds) > 1

    dense_bytes = out_features * in_features * torch.tensor([], dtype=dtype).element_size()
    before = {tensor.untyped_storage().data_ptr() for tensor in state_tensors(module)}
    tracker = PeakAllocationBytes()
    with torch.inference_mode(), tracker:
        for index_start, index_end, _, _ in bounds:
            tile = module.dequantize(
                dtype=dtype, index_start=index_start, index_end=index_end
            )
            assert tile.shape[0] <= module._forward_tile_rows()
            assert tile.numel() <= dense_bytes // torch.tensor([], dtype=dtype).element_size()
            del tile
    # Decode scratch may hold a tile gather plus its contiguous transpose, but
    # must stay far below the multi-copy full-layer reconstruction (~6x dense).
    assert tracker.peak < 2 * dense_bytes, (
        f"transient allocation {tracker.peak} bytes reached twice the dense weight "
        f"size {2 * dense_bytes} bytes"
    )
    after = {tensor.untyped_storage().data_ptr() for tensor in state_tensors(module)}
    assert after <= before, "tiled decode retained a newly materialized tensor"


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dtype", DTYPES)
def test_vptq_tiled_forward_bounds_transient_allocation(device, dtype, monkeypatch, small_tiles):
    """The forward loop itself must not materialize the full dense weight."""

    in_features, out_features = 2048, 4096
    module, *_ = _packed_module(
        in_features=in_features,
        out_features=out_features,
        dtype=dtype,
        num_res_centroids=(-1, 4),
    )
    module = module.to(device).eval()
    x = torch.randn(1, in_features, generator=torch.Generator().manual_seed(7)).to(
        device=device, dtype=dtype
    )

    # Replace the GEMM backend's scratch-heavy call with a bounded stand-in so
    # the measured peak belongs to VPTQ's decode path, not hipBLAS workspace.
    tile_rows = []

    def bounded_linear(activations, weight, bias=None):
        tile_rows.append(weight.shape[0])
        assert weight.shape[0] <= module._forward_tile_rows()
        del weight, bias
        return activations.new_zeros(activations.shape[:-1] + (tile_rows[-1],))

    monkeypatch.setattr(vptq_torch_module, "linear_fp32_reduce", bounded_linear)
    before = {tensor.untyped_storage().data_ptr() for tensor in state_tensors(module)}
    tracker = PeakAllocationBytes()
    with torch.inference_mode(), tracker:
        actual = module(x)

    dense_bytes = out_features * in_features * x.element_size()
    assert len(tile_rows) > 1, "forward did not iterate bounded tiles"
    assert tracker.peak < 2 * dense_bytes, (
        f"transient allocation {tracker.peak} bytes reached twice the dense weight "
        f"size {2 * dense_bytes} bytes"
    )
    # The bounded stand-in only checks the decoded tile geometry; full values
    # are compared against the independent oracle in the other tests.
    assert actual.dtype is dtype
    assert actual.shape == (1, out_features)
    after = {tensor.untyped_storage().data_ptr() for tensor in state_tensors(module)}
    assert after <= before, "forward retained a newly materialized tensor"


@pytest.mark.parametrize("dtype", DTYPES)
def test_vptq_tiled_forward_dispatches_bounded_tiles(dtype, small_tiles):
    """The big layer must actually be decoded in bounded chunks."""

    module, *_ = _packed_module(
        in_features=2048,
        out_features=4096,
        dtype=dtype,
    )
    module = module.eval()
    x = torch.randn(1, 2048, dtype=dtype)
    calls = []
    original = module.dequantize

    def tracked(*args, **kwargs):
        calls.append(
            (
                kwargs.get("index_start"),
                kwargs.get("index_end"),
                kwargs.get("dtype"),
            )
        )
        return original(*args, **kwargs)

    module.dequantize = tracked
    with torch.inference_mode():
        module(x)

    assert len(calls) > 1, "the layer was decoded as one full dense weight"
    ranges = [(start, end) for start, end, _ in calls]
    assert ranges[0][0] == 0
    assert ranges[-1][1] == module.num_indices
    for (start, end), (next_start, _) in zip(ranges, ranges[1:]):
        assert next_start == end
        assert end - start <= module.num_indices
    # No tile may span the whole layer.
    assert all(end - start < module.num_indices for start, end in ranges)


@pytest.mark.parametrize("device", DEVICES)
def test_vptq_empty_decode_range_at_padded_end(device):
    """An empty index range stays empty even beyond the last unpadded row."""

    module, main_codes, res_codes, outlier_codes = _packed_module(
        in_features=64,
        out_features=17,
        dtype=torch.float16,
        vector_lens=(2, 8),
        num_centroids=(8, 16),
        npercent=25.0,
        group_size=16,
    )
    expected = _oracle_weight(
        module, main_codes, res_codes, outlier_codes, dtype=torch.float32
    )
    module = module.to(device)
    end = module.num_indices
    with torch.inference_mode():
        tail = module.dequantize(torch.float32, index_start=end - 1, index_end=end)
        empty = module.dequantize(torch.float32, index_start=end, index_end=end)

    torch.testing.assert_close(tail, expected[-1:].to(device), rtol=0, atol=0)
    assert empty.shape == (0, module.in_features)
    assert empty.dtype == tail.dtype
    assert empty.device == tail.device


@pytest.mark.parametrize("norm_dim", [0, 1])
@pytest.mark.parametrize("vector_lens", [(4, 8), (12, 8)])
def test_vptq_tiled_forward_matches_all_feature_branches(norm_dim, vector_lens, small_tiles):
    """Residual, outlier, permutation and both norm axes match the oracle."""

    in_features, out_features = 512, 2065
    module, main_codes, res_codes, outlier_codes = _packed_module(
        in_features=in_features,
        out_features=out_features,
        dtype=torch.float16,
        vector_lens=vector_lens,
        num_centroids=(8, 16),
        num_res_centroids=(-1, 4),
        npercent=25.0,
        group_size=128,
        enable_perm=True,
        enable_norm=True,
        norm_dim=norm_dim,
    )
    module = module.eval()
    x = torch.randn(3, in_features, generator=torch.Generator().manual_seed(11))
    x = x.to(torch.float16)
    oracle = (
        x.to(torch.float64)
        @ _oracle_weight(module, main_codes, res_codes, outlier_codes, dtype=torch.float16)
        .to(torch.float64)
        .t()
    ).to(torch.float16)

    with torch.inference_mode():
        actual = module(x)

    assert actual.dtype is torch.float16
    torch.testing.assert_close(actual, oracle, rtol=2e-3, atol=2e-3)


def test_vptq_tiled_forward_wide_codebook_sum_keeps_finite_output(monkeypatch):
    """Tiled layers must keep the wide FP64 fallback for overflowing sums."""

    monkeypatch.setattr(vptq_torch_module, "_VPTQ_FORWARD_TILE_MAX_ROWS", 128)
    in_features, out_features = 128, 257
    module = VPTQLinear(
        bits=4,
        in_features=in_features,
        out_features=out_features,
        bias=True,
        vector_lens=(-1, 4),
        num_centroids=(-1, 16),
        num_res_centroids=(-1, 2),
        group_size=128,
        dtype=torch.float16,
    )
    with torch.no_grad():
        module.indices.zero_()
        module.centroids.weight.fill_(32768.0)
        module.res_centroids.weight.fill_(32768.0)
        module.bias[128:256].fill_(-32768.0)
    module._refresh_codebook_bound()
    module.optimized = True
    module = module.eval()

    x = torch.zeros(2, in_features, dtype=torch.float16)
    x[0, 0] = 0.25
    x[1, 0] = -0.25
    with torch.inference_mode():
        actual = module(x)

    assert actual.dtype is torch.float16
    assert torch.isfinite(actual).all()
    expected = (x[:, :1].double() * 65536.0 + module.bias.double()).to(x.dtype)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize("device", DEVICES)
def test_vptq_prefill_uses_one_reduction(device, monkeypatch):
    """Cross the token threshold with identical rows and compare both paths."""

    monkeypatch.setattr(vptq_torch_module, "_VPTQ_FORWARD_TILE_MAX_ROWS", 32)
    layer, main_codes, res_codes, outlier_codes = _packed_module(
        in_features=64,
        out_features=65,
        dtype=torch.bfloat16,
        num_res_centroids=(-1, 4),
        group_size=16,
    )
    weight = _oracle_weight(
        layer, main_codes, res_codes, outlier_codes, dtype=torch.bfloat16
    )
    layer = layer.to(device)
    tile_rows = []
    real_reduce = vptq_torch_module.linear_fp32_reduce

    def record_reduce(x, weight, bias):
        tile_rows.append(weight.shape[0])
        return real_reduce(x, weight, bias)

    monkeypatch.setattr(vptq_torch_module, "linear_fp32_reduce", record_reduce)
    row = torch.zeros(1, 64, dtype=torch.bfloat16, device=device)
    row[0, 7] = 2.0
    expected = (2.0 * weight[:, 7]).to(device)
    with torch.inference_mode():
        short = layer(row.expand(16, -1))
        assert tile_rows == [32, 32, 1]
        tile_rows.clear()
        long = layer(row.expand(17, -1))
        assert tile_rows == [65]

    torch.testing.assert_close(short, expected.expand_as(short), rtol=0, atol=0)
    torch.testing.assert_close(long, expected.expand_as(long), rtol=0, atol=0)


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.hip is not None,
    reason="requires NVIDIA CUDA for the group-major dispatch",
)
def test_vptq_cuda_gather_only_keeps_single_reduction(monkeypatch):
    monkeypatch.setattr(vptq_torch_module, "_VPTQ_FORWARD_TILE_MAX_ROWS", 32)
    layer, main_codes, res_codes, outlier_codes = _packed_module(
        in_features=64,
        out_features=65,
        dtype=torch.bfloat16,
        group_size=16,
    )
    expected = _oracle_weight(
        layer, main_codes, res_codes, outlier_codes, dtype=torch.bfloat16
    ).cuda()
    layer = layer.cuda()
    tile_rows = []
    real_reduce = vptq_torch_module.linear_fp32_reduce

    def record_reduce(x, weight, bias):
        tile_rows.append(weight.shape[0])
        return real_reduce(x, weight, bias)

    monkeypatch.setattr(vptq_torch_module, "linear_fp32_reduce", record_reduce)
    x = torch.zeros(1, 64, dtype=torch.bfloat16, device="cuda")
    x[0, 7] = 2.0
    with torch.inference_mode():
        actual = layer(x)
        tail = layer.dequantize(index_start=layer.num_indices - 1)

    assert tile_rows == [65]
    torch.testing.assert_close(actual[0], 2.0 * expected[:, 7], rtol=0, atol=0)
    torch.testing.assert_close(tail, expected[-1:], rtol=0, atol=0)
