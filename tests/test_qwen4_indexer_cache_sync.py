# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""Qwen4 indexer decode must not synchronize once per batch row."""

from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
from torch.utils._python_dispatch import TorchDispatchMode

from gptqmodel_torch.qwen4 import _DenseCache
from gptqmodel_torch.qwen4_ops import Qwen4Indexer, apply_rotary_pos_emb


_DEVICES = [
    "cpu",
    pytest.param(
        "cuda",
        marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable"),
    ),
]


class _ScalarReadRecorder(TorchDispatchMode):
    def __init__(self):
        self.reads = 0

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        if str(func) == "aten._local_scalar_dense.default":
            self.reads += 1
        return func(*args, **(kwargs or {}))


def _reference_cache_forward(indexer, hidden_states, phases, compression_mask, cache):
    """Original per-row grouping, retained as the independent cache oracle."""

    projected = indexer.index_qk_proj(hidden_states).unflatten(-1, (-1, indexer.head_dim))
    query, key = projected[..., :-1, :], projected[..., -1, :]
    cos, sin = (phase.expand(hidden_states.shape[0], -1, -1) for phase in phases)
    queries = apply_rotary_pos_emb(indexer.q_norm(query), cos=cos, sin=sin, unsqueeze_dim=2)
    history = torch.cat((key, cos, sin), dim=-1)
    length = history.size(1)
    size = indexer.group_size
    counts = F.pad(compression_mask.long().cumsum(1), (1, 0))
    tail = cache.get_compression_tail(indexer.layer_idx)
    capacity = (length + size - 1) // size
    groups = history.new_zeros(history.size(0), capacity, size, history.size(-1))
    next_tail = history.new_zeros(history.size(0), size, history.size(-1))
    for row in range(history.size(0)):
        tokens = history[row, compression_mask[row, -length:]]
        if tail is not None:
            prefix = counts[row, -length - 1].item() % size
            tokens = torch.cat((tail[row, :prefix], tokens))
        complete, leftover = divmod(tokens.size(0), size)
        if complete:
            groups[row, :complete] = tokens[: complete * size].reshape(complete, size, -1)
        if leftover:
            next_tail[row, :leftover] = tokens[-leftover:]
            if complete < capacity:
                groups[row, complete] = next_tail[row]
    means = groups[..., : indexer.head_dim].float().mean(2).to(history.dtype)
    pooled_cos, pooled_sin = groups[:, :, 0, indexer.head_dim :].chunk(2, -1)
    centers = apply_rotary_pos_emb(
        indexer.k_norm(means)[:, None], cos=pooled_cos, sin=pooled_sin
    ).squeeze(1)
    centers = cache.update_compressed_states(
        centers, indexer.layer_idx, counts, length, group_size=size, tail=next_tail, groups=groups
    )
    return torch.stack(
        [
            indexer._row_mask(q, None, valid, None, k)
            for q, k, valid in zip(queries, centers, compression_mask)
        ]
    )[:, None]


def _make_indexer(device, ratio):
    config = SimpleNamespace(
        hidden_size=16,
        rms_norm_eps=1e-6,
        indexer=SimpleNamespace(head_dim=8, compress_ratio=ratio, group_budget=4, heads=2),
    )
    return Qwen4Indexer(config, 0).to(device).eval()


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("ratio", [2, 3, 4])
@pytest.mark.parametrize("batch", [2, 8])
@pytest.mark.parametrize("decode_length", [1, 3])
def test_qwen4_indexer_decode_avoids_row_scalar_reads(
    device, ratio, batch, decode_length
):
    torch.manual_seed(9352)
    indexer = _make_indexer(device, ratio)
    prefix_length = 7
    prefix_mask = torch.ones(batch, prefix_length, dtype=torch.bool, device=device)
    for row in range(batch):
        prefix_mask[row, : row % (ratio + 1)] = False

    hidden_prefix = torch.randn(batch, prefix_length, 16, device=device)
    cos_prefix = torch.randn(1, prefix_length, 2, device=device)
    sin_prefix = torch.randn(1, prefix_length, 2, device=device)
    actual_cache, reference_cache = _DenseCache(), _DenseCache()
    _reference_cache_forward(
        indexer,
        hidden_prefix,
        (cos_prefix, sin_prefix),
        prefix_mask,
        actual_cache,
    )
    _reference_cache_forward(
        indexer,
        hidden_prefix,
        (cos_prefix, sin_prefix),
        prefix_mask,
        reference_cache,
    )

    decode_mask = torch.ones(batch, decode_length, dtype=torch.bool, device=device)
    for row in range(batch):
        if row % 2:
            decode_mask[row, row % decode_length] = False
    full_mask = torch.cat((prefix_mask, decode_mask), dim=1)
    hidden_decode = torch.randn(batch, decode_length, 16, device=device)
    cos_decode = torch.randn(1, decode_length, 2, device=device)
    sin_decode = torch.randn(1, decode_length, 2, device=device)

    recorder = _ScalarReadRecorder()
    with recorder:
        actual = indexer(
            hidden_decode,
            (cos_decode, sin_decode),
            full_mask,
            actual_cache,
        )
    assert recorder.reads <= 1

    expected = _reference_cache_forward(
        indexer,
        hidden_decode,
        (cos_decode, sin_decode),
        full_mask,
        reference_cache,
    )
    assert torch.equal(actual, expected)
    torch.testing.assert_close(
        actual_cache.get_compression_tail(indexer.layer_idx),
        reference_cache.get_compression_tail(indexer.layer_idx),
        atol=0,
        rtol=0,
    )
    torch.testing.assert_close(
        actual_cache.centers[indexer.layer_idx],
        reference_cache.centers[indexer.layer_idx],
        atol=0,
        rtol=0,
    )


@pytest.mark.parametrize("device", _DEVICES)
@torch.inference_mode()
def test_qwen4_indexer_decode_reuses_tail_after_autocast_prefill(device):
    torch.manual_seed(9352)
    indexer = _make_indexer(device, ratio=4)
    actual_cache, reference_cache = _DenseCache(), _DenseCache()
    hidden_states = torch.randn(2, 5, 16, dtype=torch.float32, device=device)
    cos, sin = (torch.randn(1, 5, 2, dtype=torch.bfloat16, device=device) for _ in range(2))
    mask = torch.tensor([[1, 1, 1, 1, 1], [0, 1, 1, 1, 0]], dtype=torch.bool, device=device)

    prefill = (hidden_states[:, :3], (cos[:, :3], sin[:, :3]), mask[:, :3])
    with torch.autocast(device, dtype=torch.bfloat16):
        actual_prefill = indexer(*prefill, actual_cache)
        expected_prefill = _reference_cache_forward(indexer, *prefill, reference_cache)
    assert torch.equal(actual_prefill, expected_prefill)
    assert actual_cache.get_compression_tail(indexer.layer_idx).dtype == torch.bfloat16

    decode = (hidden_states[:, 3:], (cos[:, 3:], sin[:, 3:]), mask)
    expected = _reference_cache_forward(indexer, *decode, reference_cache)
    with _ScalarReadRecorder() as recorder:
        actual = indexer(*decode, actual_cache)
    assert recorder.reads == 0
    assert torch.equal(actual, expected)

    tail = actual_cache.get_compression_tail(indexer.layer_idx)
    assert tail.dtype == torch.float32
    torch.testing.assert_close(
        tail, reference_cache.get_compression_tail(indexer.layer_idx), atol=0, rtol=0,
    )
    torch.testing.assert_close(
        actual_cache.centers[indexer.layer_idx], reference_cache.centers[indexer.layer_idx], atol=0, rtol=0,
    )
