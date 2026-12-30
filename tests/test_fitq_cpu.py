# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""FITQ CPU encoder/decoder (torch.ops.gptqmodel_fitq_cpu). Skips when the op cannot be built."""

import gc
import weakref

import pytest
import torch

from gptqmodel.models._const import DEVICE
from gptqmodel.nn_modules.qlinear.fitq import FITQCpuLinear, FITQLinear
from gptqmodel.quantization import FORMAT, METHOD
from gptqmodel.quantization import fitq as fitq_quant
from gptqmodel.quantization import fitq_codec as codec
from gptqmodel.utils import fitq_cpu, importer
from gptqmodel.utils.backend import BACKEND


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


def test_retired_isa_env_does_not_select_path(ops, monkeypatch):
    detected = ops.isa()
    if detected == 0:
        pytest.skip("host CPU exposes only the scalar FITQ path")
    monkeypatch.setenv("GPTQMODEL_FITQ_CPU_ISA", "scalar")
    assert ops.isa() == detected


def test_encode_tiles_forwards_cpu_isa(ops, monkeypatch):
    code = codec.get_code("t3")
    _, t = _rings(code, 2)
    calls = []

    class _Recorder:
        def encode(self, *args):
            calls.append(args)
            return ops.encode(*args)

    monkeypatch.setattr(fitq_cpu, "cpu_ops", lambda: _Recorder())
    fitq_quant.encode_tiles(t, code, 16)
    assert calls[-1][-1] == -1
    fitq_quant.encode_tiles(t, code, 16, isa=0)
    assert calls[-1][-1] == 0


@pytest.mark.parametrize("isa", [True, 1.0, "1", -2, 3])
def test_encode_tiles_rejects_invalid_cpu_isa(monkeypatch, isa):
    monkeypatch.setattr(fitq_cpu, "cpu_ops", lambda: None)
    code = codec.get_code("t3")
    _, targets = _rings(code, 1)
    with pytest.raises(ValueError, match="isa"):
        fitq_quant.encode_tiles(targets, code, 16, isa=isa)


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


# ---------------------------------------------------------------------------
# Native decoder: torch.ops.gptqmodel_fitq_cpu.dequant_rows
# ---------------------------------------------------------------------------

CODE_ORDER = ("t2", "t2p5", "t3", "t3p5", "t4", "t5", "t6")


def _decode_fixture(code, rows=64, cols=96, seed=0):
    g = torch.Generator().manual_seed(seed)
    tiles = (rows // codec.TILE) * (cols // codec.TILE)
    streams = torch.randint(-(2**31), 2**31 - 1, (tiles, code.W), generator=g, dtype=torch.int32)
    s_row = (torch.rand(rows, generator=g) * 0.02 + 1e-3).to(torch.float16)
    return streams, s_row


def _dequant_rows(ops, code, streams, s_row, rows, cols, row_start, row_end, unit=None):
    family = 0 if not code.split else (1 if code.is_q2 else 2)
    return ops.dequant_rows(
        streams,
        s_row,
        code.L,
        code.trellis_kS,
        family,
        code.sc,
        code.delta,
        code.f_bits,
        code.centre,
        code.default_unit if unit is None else unit,
        rows,
        cols,
        row_start,
        row_end,
    )


@pytest.mark.parametrize("name", sorted(codec.CODES))
@pytest.mark.parametrize("row_range", [(0, 64), (16, 64), (0, 16), (32, 48)])
@pytest.mark.parametrize("unit_scale", [1.0, 0.5])
def test_dequant_rows_matches_torch(ops, name, row_range, unit_scale):
    code = codec.get_code(name)
    rows, cols = 64, 96
    streams, s_row = _decode_fixture(code)
    unit = code.default_unit * unit_scale
    start, end = row_range
    actual = _dequant_rows(ops, code, streams, s_row, rows, cols, start, end, unit=unit)
    expected = codec.dequantize_rotated_rows(streams, code, unit, s_row, rows, cols, start, end)
    assert actual.dtype == torch.float32
    assert actual.shape == (end - start, cols)
    assert torch.equal(actual, expected)


def test_dequant_rows_rejects_bad_input(ops):
    code = codec.get_code("t3")
    rows, cols = 64, 96
    streams, s_row = _decode_fixture(code)

    def decode(**overrides):
        args = {
            "streams": streams,
            "s_row": s_row,
            "rows": rows,
            "cols": cols,
            "row_start": 0,
            "row_end": 64,
            "unit": code.default_unit,
        }
        args.update(overrides)
        return _dequant_rows(
            ops, code, args["streams"], args["s_row"], args["rows"], args["cols"],
            args["row_start"], args["row_end"], unit=args["unit"],
        )

    with pytest.raises(RuntimeError):
        decode(streams=streams.float())
    with pytest.raises(RuntimeError):
        decode(s_row=s_row.float())
    with pytest.raises(RuntimeError):
        decode(streams=streams[:, :-1])
    with pytest.raises(RuntimeError):
        decode(streams=streams.repeat(1, 2)[:, ::2])
    with pytest.raises(RuntimeError):
        decode(s_row=s_row.repeat(2)[::2])
    with pytest.raises(RuntimeError):
        decode(row_start=8)
    with pytest.raises(RuntimeError):
        decode(row_start=32, row_end=32)
    with pytest.raises(RuntimeError):
        decode(row_end=80)
    with pytest.raises(RuntimeError):
        decode(unit=float("nan"))
    with pytest.raises(RuntimeError):
        ops.dequant_rows(
            streams, s_row, code.L, code.trellis_kS, 3, code.sc, code.delta, code.f_bits,
            code.centre, code.default_unit, rows, cols, 0, 64,
        )
    with pytest.raises(RuntimeError):
        ops.dequant_rows(
            streams, s_row, 0, code.trellis_kS, 0, code.sc, code.delta, code.f_bits,
            code.centre, code.default_unit, rows, cols, 0, 64,
        )
    with pytest.raises(RuntimeError):
        ops.dequant_rows(
            streams, s_row, code.L, code.trellis_kS, 0, code.sc, code.delta, 1,
            code.centre, code.default_unit, rows, cols, 0, 64,
        )


def _fill_fitq(module, code, seed=0):
    rows, cols = module.out_features, module.in_features
    g = torch.Generator().manual_seed(seed)
    tiles = (rows // codec.TILE) * (cols // codec.TILE)
    module.fitq_streams.copy_(
        torch.randint(-(2**31), 2**31 - 1, (tiles, code.W), generator=g, dtype=torch.int32)
    )
    module.fitq_s_row.copy_(
        (torch.rand(rows, generator=g) * 0.02 + 1e-3).to(torch.float16).view(torch.int16)
    )
    module.fitq_sign_in.copy_(codec.pack_signs(codec.random_signs(cols, seed=seed + 1)))
    module.fitq_sign_out.copy_(codec.pack_signs(codec.random_signs(rows, seed=seed + 2)))
    unit_bits = int(torch.tensor([code.default_unit], dtype=torch.float32).view(torch.int32).item())
    module.fitq_meta.copy_(
        torch.tensor([CODE_ORDER.index(code.name), 4, 2, unit_bits], dtype=torch.int32)
    )
    if module.bias is not None:
        module.bias.data.normal_(generator=torch.Generator().manual_seed(seed + 3))


class _CountingOps:
    def __init__(self, ops):
        self._ops = ops
        self.calls = []

    def dequant_rows(self, *args):
        self.calls.append((int(args[-2]), int(args[-1])))
        return self._ops.dequant_rows(*args)


def test_cpu_linear_decodes_with_native_op(ops, monkeypatch):
    code = codec.get_code("t3p5")
    module = FITQCpuLinear(bits=code.bits, in_features=128, out_features=64, bias=False)
    _fill_fitq(module, code)
    counting = _CountingOps(ops)
    monkeypatch.setattr(fitq_cpu, "cpu_ops", lambda: counting)
    expected = codec.dequantize_rotated_rows(
        module.fitq_streams, code, module.unit, module.s_row_f16(), 64, 128, 0, 64
    )
    actual = module._rotated_rows(0, 64)
    assert counting.calls == [(0, 64)]
    assert torch.equal(actual, expected)


def test_cpu_linear_falls_back_to_torch_decode(monkeypatch):
    code = codec.get_code("t4")
    module = FITQCpuLinear(bits=code.bits, in_features=128, out_features=64, bias=False)
    _fill_fitq(module, code)
    monkeypatch.setattr(fitq_cpu, "cpu_ops", lambda: None)
    actual = module._rotated_rows(0, 64)
    expected = codec.dequantize_rotated_rows(
        module.fitq_streams, code, module.unit, module.s_row_f16(), 64, 128, 0, 64
    )
    assert torch.equal(actual, expected)


@pytest.mark.parametrize("name", sorted(codec.CODES))
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
@pytest.mark.parametrize("tokens", [1, 5])
def test_cpu_linear_forward_matches_torch(name, dtype, tokens):
    code = codec.get_code(name)
    ref = FITQLinear(bits=code.bits, in_features=128, out_features=64, bias=True)
    cpu = FITQCpuLinear(bits=code.bits, in_features=128, out_features=64, bias=True)
    _fill_fitq(ref, code, seed=7)
    _fill_fitq(cpu, code, seed=7)
    x = torch.randn(tokens, 128, generator=torch.Generator().manual_seed(9)).to(dtype)
    y_ref = ref(x)
    y_cpu = cpu(x)
    assert y_cpu.dtype == dtype
    assert torch.equal(y_cpu, y_ref)


def test_cpu_linear_retains_no_dense_weight(monkeypatch):
    code = codec.get_code("t3")
    module = FITQCpuLinear(bits=code.bits, in_features=256, out_features=128, bias=False)
    _fill_fitq(module, code)
    captured = []
    linear = torch.nn.functional.linear

    def capture(x, weight, bias=None):
        captured.append((weakref.ref(weight), tuple(weight.shape), weight.numel()))
        return linear(x, weight, bias)

    monkeypatch.setattr(torch.nn.functional, "linear", capture)
    module(torch.randn(4, 256))
    keys_after_first = set(module.__dict__)
    module(torch.randn(4, 256))
    assert set(module.__dict__) == keys_after_first
    assert captured
    for _, shape, numel in captured:
        assert shape[0] <= module.out_features and shape[1] == module.in_features
        assert numel <= module.DECODE_TILE_VALUES
    gc.collect()
    assert all(ref() is None for ref, _, _ in captured)
    dense_bytes = module.out_features * module.in_features * 4
    for name, value in module.__dict__.items():
        if isinstance(value, torch.Tensor) and value.is_floating_point():
            assert value.numel() * value.element_size() < dense_bytes, name
    for name, value in module.named_buffers():
        if value.is_floating_point():
            assert value.numel() * value.element_size() < dense_bytes, name


@pytest.mark.parametrize("tile_rows", [None, 16])
def test_forward_with_input_grad_does_not_save_decoded_weight(tile_rows):
    code = codec.get_code("t3")
    module = FITQLinear(
        bits=code.bits, in_features=128, out_features=32, bias=True
    )
    _fill_fitq(module, code)
    module = module.eval()
    if tile_rows is not None:
        module.DECODE_TILE_VALUES = tile_rows * module.in_features
    x = torch.randn(2, 128, requires_grad=True)
    saved_shapes = []

    def record(tensor):
        saved_shapes.append(tuple(tensor.shape))
        return tensor

    with torch.autograd.graph.saved_tensors_hooks(record, lambda tensor: tensor):
        out = module(x)
    assert out.numel() > 0
    assert out.grad_fn is None
    assert not out.requires_grad
    assert not saved_shapes
    with torch.no_grad():
        expected = module(x.detach())
    torch.testing.assert_close(out, expected, rtol=0, atol=0)


def test_cpu_backend_selection():
    importer.clear_validation_cache()
    kwargs = {
        "bits": 3,
        "group_size": -1,
        "desc_act": False,
        "sym": True,
        "device": DEVICE.CPU,
        "format": FORMAT.FITQ,
        "quant_method": METHOD.FITQ,
        "pack_dtype": torch.int32,
    }
    assert importer.select_quant_linear(backend=BACKEND.AUTO, **kwargs) is FITQCpuLinear
    assert importer.select_quant_linear(backend=BACKEND.FITQ_CPU, **kwargs) is FITQCpuLinear
    assert importer.select_quant_linear(backend=BACKEND.FITQ_TORCH, **kwargs) is FITQLinear
    with pytest.raises(NotImplementedError):
        FITQCpuLinear.validate_device(torch.device("cuda:0"))
