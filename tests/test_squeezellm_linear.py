# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""SqueezeLLM linear kernel tests: direct pack, tile decode, dtype and validation."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode

from gptqmodel.models._const import DEVICE
from gptqmodel.nn_modules.qlinear._checkpoint_layout import squeezellm_tensor_rules
from gptqmodel.nn_modules.qlinear.squeezellm import SqueezeLLMLinear
from gptqmodel.quantization import FORMAT, METHOD
from gptqmodel.quantization.squeezellm_codec import (
    SQUEEZELLM_BITS,
    pack_codes,
    packed_words,
)
from gptqmodel.utils.backend import BACKEND


class _ScalarReadRecorder(TorchDispatchMode):
    def __init__(self):
        self.reads = 0

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        if str(func) == "aten._local_scalar_dense.default":
            self.reads += 1
        return func(*args, **(kwargs or {}))


def test_kernel_declarations_and_validation():
    SqueezeLLMLinear.verify_supports_params()
    assert SqueezeLLMLinear.CONSTRAINTS.bits == tuple(SQUEEZELLM_BITS)
    assert SqueezeLLMLinear.CONSTRAINTS.desc_act == (False,)
    assert SqueezeLLMLinear.CONSTRAINTS.sym == (False,)
    assert SqueezeLLMLinear.CONSTRAINTS.backends == (BACKEND.SQUEEZELLM_TORCH,)
    ok, err = SqueezeLLMLinear.validate(
        bits=4,
        group_size=-1,
        desc_act=False,
        sym=False,
        in_features=31,
        out_features=7,
        pack_dtype=torch.int32,
        dtype=torch.float32,
    )
    assert ok and err is None
    base = {
        "bits": 4,
        "group_size": -1,
        "desc_act": False,
        "sym": False,
        "in_features": 31,
        "out_features": 7,
        "pack_dtype": torch.int32,
        "dtype": torch.float32,
    }
    for override in (
        {"bits": 2},
        {"bits": 5},
        {"group_size": 0},
        {"group_size": 32},
        {"desc_act": True},
        {"sym": True},
        {"in_features": 0},
        {"out_features": -1},
        {"pack_dtype": torch.int16},
        {"dtype": torch.float64},
    ):
        ok, err = SqueezeLLMLinear.validate(**(base | override))
        assert not ok, override
        assert isinstance(err, (NotImplementedError, ValueError)), override


def _csr_from_residuals(residuals, out_features, in_features):
    cols = []
    vals = []
    counts = []
    for row in range(out_features):
        entries = sorted(residuals.get(row, {}).items())
        counts.append(len(entries))
        for col, value in entries:
            cols.append(int(col))
            vals.append(float(value))
    rows = [0]
    for count in counts:
        rows.append(rows[-1] + count)
    return (
        torch.tensor(rows, dtype=torch.int32),
        torch.tensor(cols, dtype=torch.int32),
        torch.tensor(vals, dtype=torch.float32),
    )


def _make_result(bits, in_features, out_features, *, sparse_rows=(), seed=0):
    generator = torch.Generator().manual_seed(seed)
    codebook = torch.randn(
        out_features, 1 << bits, generator=generator, dtype=torch.float32
    )
    codes = torch.randint(
        0, 1 << bits, (out_features, in_features), generator=generator, dtype=torch.int64
    )
    residuals = {}
    for row in sparse_rows:
        # Two sorted outliers per sparse row.
        candidates = sorted({0, in_features // 2, in_features - 1})
        for col in candidates:
            residuals.setdefault(row, {})[col] = float(
                torch.randn((), generator=generator) * 0.25 + 1.5
            )
    rows, cols, vals = _csr_from_residuals(residuals, out_features, in_features)
    qweight = pack_codes(codes, bits)
    result = SimpleNamespace(
        bits=bits,
        in_features=in_features,
        out_features=out_features,
        qweight=qweight,
        codebook=codebook,
        rows=rows,
        cols=cols,
        vals=vals,
    )
    return result, codes


def _expected_weight_fp64(result, codes):
    weight = result.codebook.to(torch.float64).gather(1, codes)
    rows = result.rows.tolist()
    cols = result.cols.tolist()
    vals = result.vals.to(torch.float64).tolist()
    for row in range(result.out_features):
        start, stop = rows[row], rows[row + 1]
        for index in range(start, stop):
            weight[row, cols[index]] += vals[index]
    return weight


def _expected_linear_fp64(x, weight, bias=None):
    flat = x.to(torch.float64).reshape(-1, x.shape[-1])
    out = flat @ weight.T
    if bias is not None:
        out = out + bias.to(torch.float64)
    return out.reshape(*x.shape[:-1], weight.shape[0])


def _packed_module(bits, in_features, out_features, *, sparse_rows=(), bias=True, seed=0):
    result, codes = _make_result(
        bits, in_features, out_features, sparse_rows=sparse_rows, seed=seed
    )
    linear = torch.nn.Linear(in_features, out_features, bias=bias)
    if bias:
        with torch.no_grad():
            linear.bias.copy_(torch.randn(out_features) * 0.5)
    module = SqueezeLLMLinear(
        bits=bits,
        in_features=in_features,
        out_features=out_features,
        bias=bias,
        format=FORMAT.SQUEEZELLM,
        backend=BACKEND.SQUEEZELLM_TORCH,
    )
    module.pack(linear=linear, squeezellm_result=result)
    module.post_init()
    return module, result, codes, linear


@pytest.mark.parametrize(
    "bits,in_features,out_features",
    [
        (3, 31, 5),
        (4, 33, 6),
        (3, 33, 7),
        (4, 31, 4),
    ],
)
def test_pack_forward_matches_fp64_oracle(bits, in_features, out_features):
    torch.manual_seed(bits * 100 + in_features)
    module, result, codes, linear = _packed_module(
        bits,
        in_features,
        out_features,
        sparse_rows=(0, 2),
        bias=True,
        seed=bits + in_features,
    )
    x = torch.randn(4, in_features)
    expected = _expected_linear_fp64(
        x, _expected_weight_fp64(result, codes), linear.bias
    )
    out = module(x)
    assert out.dtype == torch.float32
    torch.testing.assert_close(out.to(torch.float64), expected, rtol=1e-4, atol=1e-4)
    expected_weight = _expected_weight_fp64(result, codes)
    decoded = module.dequantize_weight(torch.float32)
    torch.testing.assert_close(
        decoded.to(torch.float64), expected_weight, rtol=1e-4, atol=1e-4
    )
    model_frame = module.model_frame_weight(dtype=torch.float32)
    torch.testing.assert_close(
        model_frame.to(torch.float64), expected_weight, rtol=1e-4, atol=1e-4
    )


def test_forward_uses_bounded_tiles_at_row_boundaries():
    torch.manual_seed(11)
    in_features, out_features = 33, 7
    module, result, codes, linear = _packed_module(
        4, in_features, out_features, sparse_rows=(0, 3, 6), bias=True, seed=17
    )
    module.DECODE_TILE_VALUES = 2 * in_features + 1  # 2 rows per tile, 4 tiles
    x = torch.randn(3, in_features)
    expected = _expected_linear_fp64(
        x, _expected_weight_fp64(result, codes), linear.bias
    )
    out = module(x)
    torch.testing.assert_close(out.to(torch.float64), expected, rtol=1e-4, atol=1e-4)

    module.DECODE_TILE_VALUES = 1  # still one row per tile when the tile budget is tiny
    out = module(x)
    torch.testing.assert_close(out.to(torch.float64), expected, rtol=1e-4, atol=1e-4)


def test_dense_rows_without_residuals_and_sparse_rows():
    torch.manual_seed(19)
    in_features, out_features = 31, 6
    result, codes = _make_result(
        3, in_features, out_features, sparse_rows=(0, 2, 5), seed=23
    )
    assert result.rows[-1].item() == result.cols.numel() > 0
    dense_rows = [row for row in range(out_features) if row not in (0, 2, 5)]
    rows = result.rows.tolist()
    for row in dense_rows:
        assert rows[row] == rows[row + 1]
    module, _, _, linear = _packed_module(
        3, in_features, out_features, sparse_rows=(0, 2, 5), bias=True, seed=23
    )
    x = torch.randn(2, in_features)
    expected = _expected_linear_fp64(
        x, _expected_weight_fp64(result, codes), linear.bias
    )
    torch.testing.assert_close(
        module(x).to(torch.float64), expected, rtol=1e-4, atol=1e-4
    )


@pytest.mark.parametrize("device", ["cpu"] + (["cuda"] if torch.cuda.is_available() else []))
@pytest.mark.parametrize(
    ("sparse_rows", "expected_has_residuals"),
    [((), False), ((0, 2, 5), True)],
)
def test_forward_tiles_without_scalar_reads(device, sparse_rows, expected_has_residuals):
    torch.manual_seed(61)
    in_features, out_features = 33, 7
    module, result, codes, linear = _packed_module(
        3,
        in_features,
        out_features,
        sparse_rows=sparse_rows,
        bias=True,
        seed=67,
    )
    assert (result.vals.numel() > 0) is expected_has_residuals
    module = module.to(device)
    module.DECODE_TILE_VALUES = 2 * in_features  # 2 rows per tile, 4 tiles
    x = torch.randn(4, in_features, device=device)
    expected = _expected_linear_fp64(
        x,
        _expected_weight_fp64(result, codes).to(device),
        linear.bias.to(device),
    )
    with torch.no_grad():
        module(x)
        recorder = _ScalarReadRecorder()
        with recorder:
            out = module(x)
    torch.testing.assert_close(out.to(torch.float64), expected, rtol=1e-4, atol=1e-4)
    assert recorder.reads == 0


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
def test_output_dtype_matches_input_dtype(dtype):
    torch.manual_seed(31)
    module, result, codes, linear = _packed_module(
        4, 33, 5, sparse_rows=(1,), bias=True, seed=29
    )
    x = torch.randn(3, 33, dtype=dtype) * 0.25
    out = module(x)
    assert out.dtype == dtype
    expected = _expected_linear_fp64(
        x, _expected_weight_fp64(result, codes), linear.bias
    )
    tolerance = {torch.float32: 1e-4, torch.bfloat16: 3e-2, torch.float16: 5e-3}[dtype]
    torch.testing.assert_close(
        out.to(torch.float64),
        expected,
        rtol=tolerance,
        atol=tolerance,
    )


def test_empty_input_rows_return_empty_output():
    torch.manual_seed(37)
    for dtype in (torch.float32, torch.bfloat16, torch.float16):
        module, _, _, _ = _packed_module(
            4, 33, 5, sparse_rows=(0,), bias=True, seed=41
        )
        x = torch.empty((0, 33), dtype=dtype)
        out = module(x)
        assert out.shape == (0, 5)
        assert out.dtype == dtype
    module, _, _, _ = _packed_module(4, 33, 5, sparse_rows=(0,), bias=True, seed=41)
    x = torch.empty((2, 0, 33), dtype=torch.float32)
    out = module(x)
    assert out.shape == (2, 0, 5)
    assert out.dtype == torch.float32



def test_loaded_payload_is_validated_once_across_decode_tiles(monkeypatch):
    from gptqmodel.nn_modules.qlinear import squeezellm as kernel
    from gptqmodel.quantization import squeezellm_codec as codec

    packed, result, codes, source = _packed_module(
        3, 33, 5, sparse_rows=(0, 4), bias=True, seed=43,
    )
    module = SqueezeLLMLinear(bits=3, in_features=33, out_features=5, bias=True)
    module.load_state_dict(packed.state_dict())
    monkeypatch.setattr(module, "DECODE_TILE_VALUES", 66)

    validate = codec.validate_squeezellm_tensors
    calls = []

    def record_validation(*args):
        validate(*args)
        calls.append(args[2].numel())

    monkeypatch.setattr(codec, "validate_squeezellm_tensors", record_validation)
    monkeypatch.setattr(kernel, "validate_squeezellm_tensors", record_validation)
    x = torch.arange(33, dtype=torch.float32).reshape(1, -1) / 33
    expected = _expected_linear_fp64(x, _expected_weight_fp64(result, codes), source.bias)
    for _ in range(2):
        torch.testing.assert_close(module(x).double(), expected, rtol=1e-5, atol=1e-5)

    assert calls == [6]


def test_repeated_forward_keeps_no_dense_weight_cache():
    torch.manual_seed(43)
    module, result, codes, linear = _packed_module(
        4, 31, 7, sparse_rows=(0, 4), bias=True, seed=47
    )
    x = torch.randn(3, 31)
    expected = _expected_linear_fp64(
        x, _expected_weight_fp64(result, codes), linear.bias
    )
    before_keys = set(module.state_dict())
    before_buffers = {
        name: (tuple(tensor.shape), tensor.dtype)
        for name, tensor in module.named_buffers()
    }
    for _ in range(3):
        out = module(x)
        torch.testing.assert_close(
            out.to(torch.float64), expected, rtol=1e-4, atol=1e-4
        )
    assert set(module.state_dict()) == before_keys
    assert {
        name: (tuple(tensor.shape), tensor.dtype)
        for name, tensor in module.named_buffers()
    } == before_buffers
    for value in module.__dict__.values():
        if isinstance(value, torch.Tensor):
            assert tuple(value.shape) != (7, 31)
    # The dense weight is only produced on explicit request and never installed.
    decoded = module.dequantize_weight(torch.float32)
    assert tuple(decoded.shape) == (7, 31)
    for value in module.__dict__.values():
        if isinstance(value, torch.Tensor):
            assert tuple(value.shape) != (7, 31)


def test_cross_dtype_second_forward_raises():
    torch.manual_seed(53)
    module, _, _, _ = _packed_module(4, 31, 4, bias=False, seed=59)
    module(torch.randn(2, 31, dtype=torch.float32))
    with pytest.raises(RuntimeError, match="forward received"):
        module(torch.randn(2, 31, dtype=torch.bfloat16))


def test_bias_is_added_once_in_fp32_before_cast():
    # 2048 + 1.0003 rounds to 2050 in FP16 when the FP32 bias is added first,
    # while casting the dot product to FP16 before the bias would tie at 2049
    # and round to 2048.  This distinguishes one wide epilogue add from a
    # post-cast add or a double add.
    module = SqueezeLLMLinear(
        bits=4,
        in_features=1,
        out_features=1,
        bias=True,
        format=FORMAT.SQUEEZELLM,
        backend=BACKEND.SQUEEZELLM_TORCH,
    )
    result, _ = _make_result(4, 1, 1, seed=3)
    result.codebook.fill_(1.0003)
    linear = torch.nn.Linear(1, 1, bias=True)
    with torch.no_grad():
        linear.bias.copy_(torch.tensor([2048.0], dtype=torch.float32))
    module.pack(linear=linear, squeezellm_result=result)
    module.post_init()
    x = torch.ones((1, 1), dtype=torch.float16)
    out = module(x)
    assert out.dtype == torch.float16
    assert out.item() == 2050.0


def test_grad_enabled_input_redecodes_tiles_in_backward():
    torch.manual_seed(61)
    in_features, out_features = 16, 5
    module, result, codes, linear = _packed_module(
        4, in_features, out_features, sparse_rows=(0, 3), bias=False, seed=67
    )
    module.DECODE_TILE_VALUES = 2 * in_features  # 2 rows per tile
    original = module._decoded_rows
    calls = []

    def record(start, stop):
        calls.append((start, stop))
        return original(start, stop)

    module._decoded_rows = record
    x = torch.randn(3, in_features, requires_grad=True)
    saved_shapes = []

    def save(tensor):
        saved_shapes.append(tuple(tensor.shape))
        return tensor

    with torch.autograd.graph.saved_tensors_hooks(save, lambda tensor: tensor):
        out = module(x)
    tiles = (out_features + 1) // 2
    assert len(calls) == tiles
    upstream = torch.randn_like(out)
    (grad,) = torch.autograd.grad(out, x, upstream)
    assert len(calls) == 2 * tiles
    weight = _expected_weight_fp64(result, codes)
    expected_grad = upstream.to(torch.float64) @ weight
    torch.testing.assert_close(
        grad.to(torch.float64), expected_grad, rtol=1e-4, atol=1e-4
    )
    assert (out_features, in_features) not in saved_shapes
    assert (2, in_features) not in saved_shapes


def test_pack_and_state_validation_rejects_invalid_payloads():
    result, _ = _make_result(4, 8, 3, sparse_rows=(0,), seed=71)
    linear = torch.nn.Linear(8, 3, bias=True)

    module = SqueezeLLMLinear(bits=4, in_features=8, out_features=3, bias=True)
    module.pack(linear=linear, squeezellm_result=result)
    module.post_init()

    # Wrong metadata.
    with pytest.raises(ValueError):
        module.pack(linear=linear, squeezellm_result=None)
    bad = SimpleNamespace(**vars(result))
    bad.bits = 3
    with pytest.raises(ValueError):
        module.pack(linear=linear, squeezellm_result=bad)
    bad = SimpleNamespace(**vars(result))
    bad.in_features = 7
    with pytest.raises(ValueError):
        module.pack(linear=linear, squeezellm_result=bad)

    # Invalid packed storage dtype/shape.
    bad = SimpleNamespace(**vars(result))
    bad.qweight = result.qweight.to(torch.float32)
    with pytest.raises((ValueError, TypeError)):
        module.pack(linear=linear, squeezellm_result=bad)
    bad = SimpleNamespace(**vars(result))
    bad.qweight = result.qweight[:-1]
    with pytest.raises(ValueError):
        module.pack(linear=linear, squeezellm_result=bad)

    # Invalid codebook shape and values.
    bad = SimpleNamespace(**vars(result))
    bad.codebook = result.codebook[:, :-1]
    with pytest.raises(ValueError):
        module.pack(linear=linear, squeezellm_result=bad)
    bad = SimpleNamespace(**vars(result))
    bad.codebook = result.codebook.clone()
    bad.codebook[0, 0] = float("nan")
    with pytest.raises(ValueError):
        module.pack(linear=linear, squeezellm_result=bad)

    # Invalid CSR metadata and payloads.
    bad = SimpleNamespace(**vars(result))
    bad.rows = result.rows.clone()
    bad.rows[-1] += 1
    with pytest.raises(ValueError):
        module.pack(linear=linear, squeezellm_result=bad)
    bad = SimpleNamespace(**vars(result))
    bad.rows = torch.tensor([0, 1, 0, 1], dtype=torch.int32)
    with pytest.raises(ValueError):
        module.pack(linear=linear, squeezellm_result=bad)
    bad = SimpleNamespace(**vars(result))
    bad.cols = result.cols.clone()
    bad.cols[0] = 8
    with pytest.raises(ValueError):
        module.pack(linear=linear, squeezellm_result=bad)
    bad = SimpleNamespace(**vars(result))
    bad.vals = result.vals.clone()
    bad.vals[0] = float("nan")
    with pytest.raises(ValueError):
        module.pack(linear=linear, squeezellm_result=bad)

    # Invalid biases: non-finite, wrong shape, or not exactly representable.
    linear_nan = torch.nn.Linear(8, 3, bias=True)
    with torch.no_grad():
        linear_nan.bias.fill_(float("nan"))
    with pytest.raises(ValueError):
        module.pack(linear=linear_nan, squeezellm_result=result)
    linear_wide = torch.nn.Linear(8, 3, bias=True)
    linear_wide.bias = torch.nn.Parameter(
        torch.tensor([1.0, 1e-50, 2.0], dtype=torch.float64)
    )
    with pytest.raises(ValueError):
        module.pack(linear=linear_wide, squeezellm_result=result)
    linear_short = torch.nn.Linear(8, 3, bias=True)
    linear_short.bias = torch.nn.Parameter(torch.zeros(2))
    with pytest.raises(ValueError):
        module.pack(linear=linear_short, squeezellm_result=result)


def test_mutated_loaded_state_is_rejected_on_post_init():
    torch.manual_seed(73)
    module, result, _, _ = _packed_module(
        4, 8, 3, sparse_rows=(0,), bias=True, seed=79
    )
    module.squeezellm_rows = torch.tensor([0, 1, 0, 1], dtype=torch.int32)
    with pytest.raises((ValueError, IndexError)):
        module.post_init()

    module, _, _, _ = _packed_module(4, 8, 3, sparse_rows=(0,), bias=True, seed=83)
    module.squeezellm_cols = module.squeezellm_cols.clone()
    module.squeezellm_cols[0] = 8
    with pytest.raises((ValueError, IndexError)):
        module.post_init()

    module, _, _, _ = _packed_module(4, 8, 3, sparse_rows=(0,), bias=True, seed=89)
    module.bias = torch.full((3,), float("inf"))
    with pytest.raises((ValueError, RuntimeError)):
        module.post_init()
    with pytest.raises(ValueError, match="bias must be finite"):
        module(torch.ones(1, 8))


def test_checkpoint_tensor_rules_declare_shapes_and_bounded_csr():
    config = {
        "in_features": 33,
        "out_features": 7,
        "bits": 3,
        "bias": True,
    }
    rules = squeezellm_tensor_rules(config)
    assert set(rules) == {
        "squeezellm_qweight",
        "squeezellm_codebook",
        "squeezellm_rows",
        "squeezellm_cols",
        "squeezellm_vals",
        "bias",
    }
    words = packed_words(33, 3)
    assert rules["squeezellm_qweight"].accepts((words, 7), torch.int32)
    assert not rules["squeezellm_qweight"].accepts((words + 1, 7), torch.int32)
    assert rules["squeezellm_codebook"].accepts((7, 8), torch.float32)
    assert not rules["squeezellm_codebook"].accepts((7, 16), torch.float32)
    assert rules["squeezellm_rows"].accepts((8,), torch.int32)
    assert rules["bias"].accepts((7,), torch.float32)
    assert not rules["bias"].accepts((7,), torch.float16)

    maximum = 7 * 33
    for name, dtype in (
        ("squeezellm_cols", torch.int32),
        ("squeezellm_vals", torch.float32),
    ):
        assert rules[name].accepts((0,), dtype)
        assert rules[name].accepts((maximum,), dtype)
        assert not rules[name].accepts((maximum + 1,), dtype)
        assert not rules[name].accepts((1,), torch.float16)
    no_bias = squeezellm_tensor_rules(
        {"in_features": 33, "out_features": 7, "bits": 4, "bias": False}
    )
    assert "bias" not in no_bias
    assert set(SqueezeLLMLinear.CONSTRAINTS.bits) == set(SQUEEZELLM_BITS)
    assert SqueezeLLMLinear.CONSTRAINTS.methods == (METHOD.SQUEEZELLM,)
    assert SqueezeLLMLinear.CONSTRAINTS.devices == (DEVICE.CPU, DEVICE.CUDA, DEVICE.ROCM)


def test_state_dict_roundtrip_resizes_variable_residual_buffers():
    torch.manual_seed(97)
    source, _, _, _ = _packed_module(
        4, 8, 3, sparse_rows=(0, 1, 2), bias=True, seed=101
    )
    state = source.state_dict()
    fresh = SqueezeLLMLinear(
        bits=4,
        in_features=8,
        out_features=3,
        bias=True,
        format=FORMAT.SQUEEZELLM,
        backend=BACKEND.SQUEEZELLM_TORCH,
    )
    assert fresh.squeezellm_cols.numel() == 0
    fresh.load_state_dict(state)
    assert tuple(fresh.squeezellm_cols.shape) == tuple(source.squeezellm_cols.shape)
    assert tuple(fresh.squeezellm_vals.shape) == tuple(source.squeezellm_vals.shape)
    fresh.post_init()
    x = torch.randn(3, 8)
    torch.testing.assert_close(fresh(x), source(x), rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("bits", [3, 4])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float64])
def test_dequantize_casts_after_residuals_per_tile(monkeypatch, bits, dtype):
    from gptqmodel.quantization import squeezellm_codec

    module, _, _, _ = _packed_module(bits, 33, 7, sparse_rows=(0, 2, 6))
    expected = module.dequantize_weight().to(dtype)
    monkeypatch.setattr(squeezellm_codec, "_DECODE_TILE_VALUES", 2 * 33)
    actual = module.dequantize_weight(dtype)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA device unavailable")
def test_dequantize_half_avoids_full_fp32_weight():
    layer = SqueezeLLMLinear(
        bits=4,
        in_features=4096,
        out_features=4096,
        bias=False,
        format=FORMAT.SQUEEZELLM,
        backend=BACKEND.SQUEEZELLM_TORCH,
    ).cuda()
    layer.squeezellm_codebook.uniform_(-1, 1)
    expected = layer.dequantize_weight().half()
    torch.cuda.reset_peak_memory_stats()
    baseline = torch.cuda.memory_allocated()
    actual = layer.dequantize_weight(torch.float16)
    peak = torch.cuda.max_memory_allocated() - baseline
    assert torch.equal(actual, expected)
    # The half output takes 32 MiB. A full FP32 weight alongside it needs 96 MiB.
    assert peak < 80 * 1024 * 1024
