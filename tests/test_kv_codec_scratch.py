# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Bitwise parity and bounded scratch for the Torch KV codec and paged streams."""

import math
import weakref

import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode

from gptqmodel_torch.dispatch import _BatchCache, _Page, _Request
from gptqmodel_torch.kv_codec import (
    _encode,
    _pack_codes,
    replay_rows,
    seal_rows,
)
from gptqmodel_torch.paged_stream import read_stream


MIB = 1024 * 1024


def _iter_tensors(value):
    if torch.is_tensor(value):
        yield value
    elif isinstance(value, (list, tuple)):
        for item in value:
            yield from _iter_tensors(item)


class _LiveStorageBytes(TorchDispatchMode):
    def __init__(self):
        self.storages = {}
        self.peak = 0

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        output = func(*args, **(kwargs or {}))
        for tensor in _iter_tensors(output):
            try:
                storage = tensor.untyped_storage()
            except (AttributeError, RuntimeError):
                continue
            key = (storage.data_ptr(), storage.nbytes())
            self.storages.setdefault(key, []).append(weakref.ref(tensor))
        for key, refs in list(self.storages.items()):
            alive = [ref for ref in refs if ref() is not None]
            if alive:
                self.storages[key] = alive
            else:
                del self.storages[key]
        self.peak = max(self.peak, sum(size for _, size in self.storages))
        return output


def _reference_pack_codes(codes, bits):
    if codes.shape[-1] == 0:
        return torch.empty((*codes.shape[:-1], 0), dtype=torch.uint8, device=codes.device)
    groups = codes.shape[-1]
    pad = (-groups) % 8
    if pad:
        codes = torch.nn.functional.pad(codes, (0, pad), value=0)
    num_groups = (groups + pad) // 8
    grouped = codes.reshape(*codes.shape[:-1], num_groups, 8).to(torch.int64)
    shifts = torch.arange(8, dtype=torch.int64, device=codes.device) * bits
    packed = torch.bitwise_left_shift(grouped, shifts).sum(dim=-1)
    byte_shifts = torch.arange(bits, dtype=torch.int64, device=codes.device) * 8
    return torch.stack(
        [torch.bitwise_right_shift(packed, shift) & 0xFF for shift in byte_shifts],
        dim=-1,
    ).reshape(*codes.shape[:-1], num_groups * bits).to(torch.uint8)


def _reference_encode(rows, bits, book):
    if not rows.numel():
        return _reference_pack_codes(rows.long(), bits)
    states = 1 << (10 - bits)
    branches = 1 << bits
    paths = []
    for batch in rows.flatten(0, -2).split(64):
        batch = batch.flip((-1,))
        errors = batch.new_zeros(len(batch), states)
        for x in batch[:, -(10 // bits + 1) :].unbind(-1):
            costs = (book - x[:, None]).square_()
            costs.add_(errors.repeat_interleave(branches, dim=1))
            errors = costs.reshape(-1, branches, states).amin(1)
            del costs
        boundary = errors.argmin(1, keepdim=True)
        errors.fill_(float("inf")).scatter_(1, boundary, 0)
        back = []
        for x in batch.unbind(-1):
            costs = (book - x[:, None]).square_()
            costs.add_(errors.repeat_interleave(branches, dim=1))
            errors, choice = costs.reshape(-1, branches, states).min(1)
            del costs
            back.append(choice.byte())
        state = boundary
        symbols = []
        for choice in reversed(back):
            symbols.append(state & (branches - 1))
            transition = choice.gather(1, state).long() * states + state
            state = transition >> bits
        paths.append(torch.cat(symbols, dim=1))
    return _reference_pack_codes(torch.cat(paths).reshape_as(rows), bits)


def _reference_seal_rows(rows, mean, bits, book):
    amax = mean.abs().amax(-1, keepdim=True)
    step = (amax / 7).bfloat16()
    step = torch.where(
        (amax > 0) & (step.float() == 0),
        step.new_tensor(2.0**-133),
        step,
    )
    step_float = step.float()
    safe_step = torch.where(step_float == 0, torch.ones_like(step_float), step_float)
    levels = torch.where(
        step_float == 0,
        torch.zeros_like(mean, dtype=torch.long),
        (mean / safe_step).round().clamp(-8, 7).long(),
    )
    residual = rows - levels * step_float
    packed_mean = _reference_pack_codes(levels + 8, 4)
    peak = residual.abs().amax(-1, keepdim=True)
    gain = torch.where(peak > 2.0**48, peak.new_tensor(2.0**-80), 1.0)
    gain = torch.where(peak < 2.0**-32, 2.0**80, gain)
    conditioned = residual * gain
    rho = conditioned.std(-1, correction=0, keepdim=True)
    safe_rho = torch.where(rho == 0, torch.ones_like(rho), rho)
    normalized = 2 * conditioned / safe_rho
    scale = (rho * 0.5 / gain).bfloat16()
    return _reference_encode(normalized, bits, book), packed_mean, step, scale


def _peak_delta(fn):
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    baseline = torch.cuda.memory_allocated()
    result = fn()
    torch.cuda.synchronize()
    return (torch.cuda.max_memory_allocated() - baseline) / MIB, result


def _dense_hadamard(dim):
    matrix = torch.ones(1, 1, dtype=torch.float64)
    while matrix.shape[0] < dim:
        matrix = torch.cat(
            (torch.cat((matrix, matrix), dim=1), torch.cat((matrix, -matrix), dim=1)),
            dim=0,
        )
    return matrix


def _unpack_manual(packed, bits, width):
    """Independent little-endian unpack of the packed codec bytes."""
    out = torch.empty((*packed.shape[:-1], width), dtype=torch.int64, device=packed.device)
    values = packed.to(torch.int64)
    for index in range(width):
        code = torch.zeros_like(out[..., 0])
        for bit in range(bits):
            offset = index * bits + bit
            code |= ((values[..., offset // 8] >> (offset % 8)) & 1) << bit
        out[..., index] = code
    return out


def _reference_replay(codes, packed_mean, step, scale, bits, book, signs, dtype):
    width = signs.numel()
    symbols = _unpack_manual(codes, bits, width)
    windows = torch.zeros_like(symbols)
    for offset in range((10 + bits - 1) // bits):
        windows |= symbols.roll(-offset, -1) << (offset * bits)
    windows &= 1023
    levels = _unpack_manual(packed_mean, 4, width) - 8
    rotated = book[windows] * scale + levels * step.float()
    rotated = rotated.to(torch.float64)
    signs64 = signs.to(torch.float64)
    rotated = rotated * signs64
    rotated = rotated @ _dense_hadamard(width).to(rotated.device).t()
    return (rotated / math.sqrt(width)).to(dtype)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA required",
))])
@pytest.mark.parametrize("bits", [1, 2, 3, 4])
@pytest.mark.parametrize("dtype", [torch.int64, torch.int32, torch.uint8, torch.bool])
def test_pack_codes_matches_reference(device, bits, dtype):
    torch.manual_seed(17)
    if dtype is torch.bool:
        codes = torch.randint(2, (2, 3, 31), device=device).bool()
    else:
        codes = torch.randint(1 << bits, (2, 3, 31), device=device, dtype=dtype)
    original = codes.clone()
    expected = _reference_pack_codes(codes, bits)
    actual = _pack_codes(codes, bits)
    assert torch.equal(actual, expected)
    assert torch.equal(codes, original)


@pytest.mark.parametrize("bits", [1, 2, 3, 4])
def test_pack_codes_bounds_cpu_wide_scratch(bits):
    torch.manual_seed(19)
    codes = torch.randint(1 << bits, (256, 8, 128), dtype=torch.int64)
    tracker = _LiveStorageBytes()
    with tracker:
        actual = _pack_codes(codes, bits)
    assert torch.equal(actual, _reference_pack_codes(codes, bits))
    # Input storage plus one INT32 shifted plane; the old INT64 shift and
    # stacked byte plane exceeded this budget by more than 1 MiB.
    assert tracker.peak <= 3_600_000, tracker.peak


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA required",
))])
@pytest.mark.parametrize("bits", [2, 3, 4])
@pytest.mark.parametrize("shape", [(8, 11), (8, 64), (4, 8, 16, 64), (4, 8, 16, 128)])
def test_encode_matches_reference(device, bits, shape):
    torch.manual_seed(23)
    if device == "cpu" and len(shape) > 2:
        pytest.skip("large Viterbi parity is exercised on CUDA")
    rows = torch.randn(shape, device=device)
    book = torch.randn(1024, device=device)
    expected = _reference_encode(rows, bits, book)
    actual = _encode(rows, bits, book)
    assert torch.equal(actual, expected)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA required",
))])
@pytest.mark.parametrize(
    ("shape", "budget_mib"),
    [
        ((8, 16, 64), {2: 1.6, 3: 1.0, 4: 0.7}),
        ((4, 8, 16, 128), {2: 3.2, 3: 2.0, 4: 1.4}),
    ],
)
@pytest.mark.parametrize(
    ("bits", "budget_index"),
    [(2, 0), (3, 1), (4, 2)],
)
def test_seal_rows_matches_reference(device, shape, budget_mib, bits, budget_index):
    torch.manual_seed(29)
    rows = torch.randn(shape, device=device)
    mean = rows.mean(-2, keepdim=True)
    book = torch.randn(1024, device=device)
    expected = _reference_seal_rows(rows, mean, bits, book)
    actual = seal_rows(rows, mean, bits, book)
    for got, want in zip(actual, expected, strict=True):
        assert torch.equal(got, want)
    if device == "cuda":
        budget = budget_mib[bits]
        peak, _ = _peak_delta(lambda: seal_rows(rows, mean, bits, book))
        assert peak <= budget, f"seal_rows peaked at {peak:.2f} MiB against {budget:.2f} MiB"


@pytest.mark.parametrize(
    "device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
        not torch.cuda.is_available(), reason="CUDA required",
    ))],
)
def test_seal_rows_gradient_path_matches_reference(device):
    torch.manual_seed(31)
    rows = torch.randn(2, 3, 16, 8, device=device, requires_grad=True)
    book = torch.randn(1024, device=device)
    mean = rows.mean(-2, keepdim=True)
    expected = _reference_seal_rows(rows, mean, 3, book)
    actual = seal_rows(rows, mean, 3, book)
    for got, want in zip(actual, expected, strict=True):
        assert torch.equal(got, want)
    (expected[3].float().sum() + expected[2].float().sum()).backward()
    expected_grad = rows.grad.clone()
    rows.grad = None
    mean = rows.mean(-2, keepdim=True)
    actual = seal_rows(rows, mean, 3, book)
    (actual[3].float().sum() + actual[2].float().sum()).backward()
    assert torch.equal(rows.grad, expected_grad)


@pytest.mark.parametrize(
    "device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
        not torch.cuda.is_available(), reason="CUDA required",
    ))],
)
@pytest.mark.parametrize(("bits", "width"), [(2, 64), (3, 64), (4, 64), (3, 128)])
def test_seal_replay_matches_fp64_oracle(device, bits, width):
    torch.manual_seed(37)
    rows = torch.randn(2, 3, width, device=device)
    mean = rows.mean(-2, keepdim=True)
    book = torch.randn(1024, device=device)
    signs = torch.randn(width, device=device).sign()
    codes, packed_mean, step, scale = seal_rows(rows, mean, bits, book)
    actual = replay_rows(codes, packed_mean, step, scale, bits, book, signs, torch.float32)
    expected = _reference_replay(codes, packed_mean, step, scale, bits, book, signs, torch.float32)
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-5)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize(
    ("bits", "limit_mib"),
    [(2, 2.9), (3, 1.8), (4, 1.2)],
)
def test_encode_bounds_viterbi_staging(bits, limit_mib):
    torch.manual_seed(41)
    rows = torch.randn(4, 8, 16, 128, device="cuda")
    book = torch.randn(1024, device="cuda")
    expected = _reference_encode(rows, bits, book)
    peak, actual = _peak_delta(lambda: _encode(rows, bits, book))
    assert torch.equal(actual, expected)
    assert peak <= limit_mib, f"encode peaked at {peak:.2f} MiB against {limit_mib:.2f} MiB"


def _stream_cache(device, batch, page_size, pages, dim, dtype=torch.bfloat16):
    torch.manual_seed(43)
    requests = []
    for _ in range(batch):
        request = _Request([], 1, frozenset(), pages=[_Page() for _ in range(pages)], position=pages * page_size)
        for page in request.pages:
            page.layers[("k",)] = torch.randn(page_size, dim, device=device, dtype=dtype)
        requests.append(request)
    return _BatchCache(requests, page_size, layer_count=1)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_paged_stream_multi_request_bounds_row_staging():
    device = torch.device("cuda")
    cache = _stream_cache(device, 16, 16, 256, 512)
    expected = torch.stack([
        torch.cat([page.layers[("k",)] for page in request.pages], dim=0)
        for request in cache.requests
    ])
    peak, actual = _peak_delta(lambda: read_stream(cache, ("k",)))
    assert torch.equal(actual, expected)
    result_bytes = expected.numel() * expected.element_size()
    assert result_bytes == 64 * MIB
    assert peak <= result_bytes * 1.25 / MIB, (
        f"paged read peaked at {peak:.2f} MiB for a {result_bytes / MIB:.2f} MiB result"
    )
