# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

from gptqmodel_torch.dispatch import _BatchCache, _Page, _Request
from gptqmodel_torch.paged_stream import append_stream, read_stream


def _reference_read_stream(cache, name):
    rows = []
    for request in cache.requests:
        pieces = [page.layers[name] for page in request.pages if name in page.layers]
        if not pieces:
            return None
        rows.append(torch.cat(pieces, dim=0))
    return torch.stack(rows)


def _stream_cache(device, batch, page_size, pages, dim, dtype=torch.bfloat16, *, seed=11):
    torch.manual_seed(seed)
    requests = []
    for _ in range(batch):
        request = _Request([], 1, frozenset(), pages=[_Page() for _ in range(pages)], position=pages * page_size)
        for page in request.pages:
            page.layers[("k",)] = torch.randn(page_size, dim, device=device, dtype=dtype)
        requests.append(request)
    return _BatchCache(requests, page_size, layer_count=1)


@pytest.mark.parametrize(
    "device",
    ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable"))],
)
@pytest.mark.parametrize("batch", [1, 2, 3, 4, 8, 9])
def test_read_stream_matches_stack_of_concatenated_pages(device, batch):
    cache = _stream_cache(device, batch, 3, 5, 7)
    got = read_stream(cache, ("k",))
    want = _reference_read_stream(cache, ("k",))
    assert got.shape == (batch, 15, 7)
    assert torch.equal(got, want)


@pytest.mark.parametrize(
    "device",
    ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable"))],
)
def test_read_stream_preserves_promotion_missing_and_errors(device):
    # Mixed row dtypes still promote like torch.stack.
    first = _Request([], 1, frozenset(), pages=[_Page()], position=2)
    first.pages[0].layers[("k",)] = torch.randn(2, 4, device=device, dtype=torch.bfloat16)
    second = _Request([], 1, frozenset(), pages=[_Page()], position=2)
    second.pages[0].layers[("k",)] = torch.randn(2, 4, device=device, dtype=torch.float32)
    cache = _BatchCache([first, second], 4, layer_count=1)
    got = read_stream(cache, ("k",))
    assert got.dtype == torch.float32
    assert torch.equal(got, _reference_read_stream(cache, ("k",)))

    # A request without the stream returns None, as before.
    missing = _BatchCache([_Request([], 1, frozenset(), pages=[_Page()], position=0)], 4, layer_count=1)
    assert read_stream(missing, ("k",)) is None

    # Unequal row lengths raise instead of reshaping a short row.
    short = _Request([], 1, frozenset(), pages=[_Page()], position=1)
    short.pages[0].layers[("k",)] = torch.randn(1, 4, device=device)
    unequal = _BatchCache([first, short], 4, layer_count=1)
    with pytest.raises(RuntimeError):
        read_stream(unequal, ("k",))


@pytest.mark.parametrize(
    "device",
    ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable"))],
)
def test_read_stream_keeps_gradients(device):
    first = torch.randn(4, 6, device=device, requires_grad=True)
    second = torch.randn(4, 6, device=device, requires_grad=True)
    requests = []
    for piece in (first, second):
        request = _Request([], 1, frozenset(), pages=[_Page()], position=4)
        request.pages[0].layers[("k",)] = piece
        requests.append(request)
    cache = _BatchCache(requests, 4, layer_count=1)
    got = read_stream(cache, ("k",))
    got.sum().backward()
    assert torch.equal(first.grad, torch.ones_like(first))
    assert torch.equal(second.grad, torch.ones_like(second))


def test_append_stream_round_trips():
    request = _Request([], 1, frozenset(), pages=[_Page()], position=2)
    cache = _BatchCache([request], 4, layer_count=1)
    values = torch.arange(12.0).reshape(1, 2, 2, 3)
    append_stream(cache, ("k",), values)
    append_stream(cache, ("k",), values + 10)
    got = read_stream(cache, ("k",))
    expected = torch.cat((values[0], values[0] + 10), dim=0).unsqueeze(0)
    assert torch.equal(got, expected)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_paged_stream_read_bounds_transient_scratch():
    device = torch.device("cuda")
    batch, page_size, pages, dim = 8, 16, 256, 512
    cache = _stream_cache(device, batch, page_size, pages, dim)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    baseline = torch.cuda.memory_allocated()

    result = read_stream(cache, ("k",))
    torch.cuda.synchronize()

    result_bytes = result.numel() * result.element_size()
    peak_delta = torch.cuda.max_memory_allocated() - baseline
    assert result_bytes == 32 * 1024 * 1024
    assert peak_delta <= result_bytes * 1.6, (
        f"paged read peaked at {peak_delta / 2**20:.1f} MiB for a "
        f"{result_bytes / 2**20:.1f} MiB result"
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_paged_stream_single_request_avoids_stack_copy():
    device = torch.device("cuda")
    cache = _stream_cache(device, 1, 16, 512, 1024)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    baseline = torch.cuda.memory_allocated()

    result = read_stream(cache, ("k",))
    torch.cuda.synchronize()

    result_bytes = result.numel() * result.element_size()
    peak_delta = torch.cuda.max_memory_allocated() - baseline
    assert result_bytes == 16 * 1024 * 1024
    assert peak_delta <= result_bytes * 1.2, (
        f"single-request read peaked at {peak_delta / 2**20:.1f} MiB for a "
        f"{result_bytes / 2**20:.1f} MiB result"
    )
