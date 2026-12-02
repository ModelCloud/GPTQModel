# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""FITQ CPU encoder (torch.ops.gptqmodel_fitq_cpu). Skips when the op cannot be built."""

import pytest
import torch

from gptqmodel.quantization import fitq as fitq_quant
from gptqmodel.quantization import fitq_codec as codec
from gptqmodel.utils import fitq_cpu


@pytest.fixture(scope="module")
def ops():
    ops = fitq_cpu.cpu_ops()
    if ops is None:
        pytest.skip(f"FITQ CPU encoder unavailable: {fitq_cpu._EXTENSION.last_error_message()}")
    return ops


def _args(code, keep, per_parent=None, warmup=16):
    family = 0 if not code.split else (1 if code.is_q2 else 2)
    per_parent = max(1, min(16, 4096 // keep)) if per_parent is None else per_parent
    return (code.L, code.trellis_kS, family, code.sc, code.delta, code.f_bits, keep, per_parent, warmup)


def _rings(code, rings, n_values=256, seed=0):
    x = torch.randn(rings, n_values, generator=torch.Generator().manual_seed(seed))
    return x, codec.q_targets(x, code, code.default_unit)


def _mse(code, q, x):
    return ((q.float() - code.centre) * code.default_unit - x).square().mean().item()


@pytest.mark.parametrize("name", sorted(codec.CODES))
def test_streams_decode_to_returned_values(ops, name):
    code = codec.get_code(name)
    x, t = _rings(code, 6)
    words, q = ops.encode(t, *_args(code, 64))
    assert words.dtype == torch.int32 and q.dtype == torch.uint8
    assert words.shape == (6, code.words_per_ring(256)) and q.shape == (6, 256)
    assert torch.equal(codec.decode_rings(words, code, 256), q)
    assert bool(codec.check_pad_bits(code, words, 256).all())
    rand = torch.randint(0, 2**32, words.shape, dtype=torch.int64)
    assert _mse(code, q, x) < 0.25 * _mse(code, codec.decode_rings(rand, code, 256), x)


@pytest.mark.parametrize("name", sorted(codec.CODES))
def test_exact_beam_matches_reference(ops, name):
    # With per_parent >= keep the child cap never binds, so the op runs the
    # same exact beam as encode_rings_reference. Without warm-up the passes
    # are identical too (the reference does not restart pass-1 costs after
    # the warm-up; the native encoders do). SyAv costs then match bit for
    # bit. Split codes have many equal-cost branches (different coarse/fine
    # pairs store the same value), so ties may resolve differently, and one
    # such ring can move a small sample's MSE by tens of percent either way.
    code = codec.get_code(name)
    x, t = _rings(code, 8, seed=1)
    _, q = ops.encode(t, *_args(code, 32, per_parent=32, warmup=0))
    threads = torch.get_num_threads()
    try:
        torch.set_num_threads(min(threads, 4))  # small tensors: more threads only add overhead
        _, q_ref = codec.encode_rings_reference(t, code, keep=32, warmup_steps=0)
    finally:
        torch.set_num_threads(threads)
    if not code.split:
        assert torch.equal(q, q_ref)
    else:
        assert sum(bool(torch.equal(a, b)) for a, b in zip(q, q_ref)) >= 6
        assert _mse(code, q, x) <= 1.5 * _mse(code, q_ref, x)


@pytest.mark.parametrize("name", ("t2", "t3", "t3p5", "t5", "t6"))
def test_isa_paths_and_thread_counts_agree(ops, name):
    code = codec.get_code(name)
    _, t = _rings(code, 8, seed=2)
    words, q = ops.encode(t, *_args(code, 32), -1)
    for isa in (0, 1, 2):
        w_isa, q_isa = ops.encode(t, *_args(code, 32), isa)
        assert torch.equal(w_isa, words) and torch.equal(q_isa, q)
    threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        w1, q1 = ops.encode(t, *_args(code, 32))
    finally:
        torch.set_num_threads(threads)
    assert torch.equal(w1, words) and torch.equal(q1, q)
    assert fitq_cpu.ISA_NAMES[ops.isa()] in ("scalar", "avx2", "avx512")


@pytest.mark.parametrize("n_values", (32, 160))
def test_short_rings(ops, n_values):
    code = codec.get_code("t4")
    _, t = _rings(code, 3, n_values=n_values)
    words, q = ops.encode(t, *_args(code, 32, warmup=min(16, n_values // 4)))
    assert torch.equal(codec.decode_rings(words, code, n_values), q)
    assert bool(codec.check_pad_bits(code, words, n_values).all())


def test_rejects_bad_input(ops):
    code = codec.get_code("t3")
    t = torch.full((2, 256), 4.0)
    t[1, 7] = float("nan")
    with pytest.raises(RuntimeError):
        ops.encode(t, *_args(code, 32))
    with pytest.raises(RuntimeError):
        ops.encode(torch.zeros(2, 100), *_args(code, 32))
    words, q = ops.encode(torch.zeros(0, 256), *_args(code, 32))
    assert words.shape == (0, code.words_per_ring(256)) and q.shape == (0, 256)


def test_encode_tiles_uses_cpu_op(ops, monkeypatch):
    code = codec.get_code("t3")
    _, t = _rings(code, 4)

    def no_reference(*_args, **_kwargs):
        raise AssertionError("encode_tiles fell back to the Torch reference")

    expected = ops.encode(t, *_args(code, 32))
    monkeypatch.setattr(codec, "encode_rings_reference", no_reference)
    words, q = fitq_quant.encode_tiles(t, code, 32)
    assert torch.equal(words, expected[0]) and torch.equal(q, expected[1])


def test_encode_tiles_falls_back_without_cpu_op(monkeypatch):
    code = codec.get_code("t3p5")
    _, t = _rings(code, 2)
    monkeypatch.setattr(fitq_cpu, "cpu_ops", lambda: None)
    words, q = fitq_quant.encode_tiles(t, code, 16)
    assert words.dtype == torch.int32
    assert torch.equal(codec.decode_rings(words, code, 256), q)
