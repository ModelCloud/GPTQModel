# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
# GPU=-1
"""#10639 / #10683: CPU fused-layout linears centralize empty-forward dispatch."""

from __future__ import annotations

import contextlib
from unittest import mock

import pytest
import torch

from gptqmodel.nn_modules.qlinear._fused_train_state import empty_fused_linear_output
from gptqmodel.nn_modules.qlinear.torch_aten_kernel import TorchAtenLinear
from gptqmodel.nn_modules.qlinear.torch_aten_kernel_awq import TorchAtenAwqLinear
from gptqmodel.nn_modules.qlinear.torch_cpu_avx512 import TorchCpuAvx512Linear
from gptqmodel.nn_modules.qlinear.torch_cpu_avx512_awq import TorchCpuAvx512AwqLinear
from gptqmodel.nn_modules.qlinear.torch_fused import TorchFusedLinear
from gptqmodel.nn_modules.qlinear.torch_fused_awq import TorchFusedAwqLinear
from gptqmodel.quantization import FORMAT


IN_FEATURES = 32
OUT_FEATURES = 32

CLASSES = [
    (TorchAtenLinear, {}),
    (TorchFusedLinear, {}),
    (TorchAtenAwqLinear, {"checkpoint_format": FORMAT.GEMM}),
    (TorchFusedAwqLinear, {"checkpoint_format": FORMAT.GEMM}),
    (TorchCpuAvx512AwqLinear, {"checkpoint_format": FORMAT.GEMM}),
    (TorchCpuAvx512Linear, {}),
]

DECODE_METHODS = (
    "_dense_weight_for_activation",
    "_runtime_dense_weight",
    "_fused_op_forward",
    "awq_weight_dequantize",
)

DENSE_DECODE_METHODS = (
    "_dense_weight_for_activation",
    "_runtime_dense_weight",
    "awq_weight_dequantize",
)


def _require_backend_available(cls) -> None:
    ok, error = cls.cached_validate_once()
    if not ok:
        pytest.skip(str(error))


def _make_layer(
    cls,
    extra,
    *,
    training: bool,
    in_features: int = IN_FEATURES,
    out_features: int = OUT_FEATURES,
) -> torch.nn.Module:
    _require_backend_available(cls)
    kwargs = {
        "bits": 4,
        "group_size": 32,
        "sym": True,
        "desc_act": False,
        "in_features": in_features,
        "out_features": out_features,
        "bias": True,
        "register_buffers": True,
    }
    kwargs.update(extra)
    layer = cls(**kwargs)
    layer.post_init()
    layer.train(training)
    return layer


@contextlib.contextmanager
def _forbid_methods(target, names, *, reason: str = "unexpected call"):
    patches = []
    for name in names:
        if hasattr(target, name):
            patches.append(
                mock.patch.object(
                    target,
                    name,
                    side_effect=AssertionError(f"{reason}: {name}"),
                )
            )
    with contextlib.ExitStack() as stack:
        for patch in patches:
            stack.enter_context(patch)
        yield


@contextlib.contextmanager
def _forbid_decode(cls):
    with _forbid_methods(cls, DECODE_METHODS, reason="decoded/dispatched an empty input through"):
        yield


def _layout_prepared(layer: torch.nn.Module) -> bool:
    mode = getattr(layer, "linear_mode", None)
    return getattr(mode, "value", mode) == "inference"


def _trainable_operand_names(layer: torch.nn.Module) -> tuple[str, ...]:
    return ("scales", "bias")


class _CountingAdapter:
    def __init__(self):
        self.calls = []

    def apply(self, *, x, out):
        self.calls.append((tuple(x.shape), tuple(out.shape)))
        return out


class _TrainableCountingAdapter:
    def __init__(self, in_features: int, out_features: int, dtype: torch.dtype):
        self.calls = []
        self.lora_A = torch.nn.Parameter(torch.full((in_features, 2), 0.1, dtype=dtype))
        self.lora_B = torch.nn.Parameter(torch.full((2, out_features), 0.1, dtype=dtype))

    def apply(self, *, x, out):
        self.calls.append((tuple(x.shape), tuple(out.shape)))
        return out + (x @ self.lora_A) @ self.lora_B


@pytest.mark.parametrize("cls,extra", CLASSES)
@pytest.mark.parametrize("training", [False, True])
@pytest.mark.parametrize(
    "shape",
    [
        (0, IN_FEATURES),
        (2, 0, IN_FEATURES),
        (0, 3, IN_FEATURES),
    ],
)
def test_zero_rows_skip_decode_and_fused_dispatch(cls, extra, training, shape):
    layer = _make_layer(cls, extra, training=training)
    x = torch.empty(shape, dtype=torch.bfloat16)

    with _forbid_decode(cls):
        out = layer(x)

    assert out.shape == (*shape[:-1], OUT_FEATURES)
    assert out.dtype == x.dtype
    assert out.device == x.device


@pytest.mark.parametrize("cls,extra", CLASSES)
@pytest.mark.parametrize("x_requires_grad", [False, True])
def test_zero_rows_apply_adapter_once_and_keep_gradients(cls, extra, x_requires_grad):
    layer = _make_layer(cls, extra, training=True)
    adapter = _CountingAdapter()
    layer.adapter = adapter
    operand_names = _trainable_operand_names(layer)
    for name in operand_names:
        getattr(layer, name).requires_grad_(True)
    x = torch.empty(
        (2, 0, IN_FEATURES),
        dtype=torch.bfloat16,
        requires_grad=x_requires_grad,
    )

    with _forbid_decode(cls):
        out = layer(x)

    assert adapter.calls == [((0, IN_FEATURES), (0, OUT_FEATURES))]
    assert out.shape == (2, 0, OUT_FEATURES)
    assert out.requires_grad
    out.float().sum().backward()

    for name in operand_names:
        operand = getattr(layer, name)
        assert operand.grad is not None
        assert operand.grad.shape == operand.shape
        assert operand.grad.dtype == operand.dtype
        assert torch.count_nonzero(operand.grad) == 0
    if x_requires_grad:
        assert x.grad is not None
        assert x.grad.shape == x.shape
        assert torch.count_nonzero(x.grad) == 0
    else:
        assert x.grad is None


@pytest.mark.parametrize("cls,extra", CLASSES)
@pytest.mark.parametrize("x_requires_grad", [False, True])
def test_training_empty_matches_nonempty_participating_leaves(cls, extra, x_requires_grad):
    dtype = torch.bfloat16
    empty_layer = _make_layer(cls, extra, training=True)
    nonempty_layer = _make_layer(cls, extra, training=True)

    empty_adapter = _TrainableCountingAdapter(IN_FEATURES, OUT_FEATURES, dtype)
    nonempty_adapter = _TrainableCountingAdapter(IN_FEATURES, OUT_FEATURES, dtype)
    empty_layer.adapter = empty_adapter
    nonempty_layer.adapter = nonempty_adapter

    operand_names = _trainable_operand_names(empty_layer)
    for layer in (empty_layer, nonempty_layer):
        layer.qweight.zero_()
        layer.qzeros.zero_()
        layer.scales.fill_(0.5)
        layer.bias.fill_(0.25)
        for name in operand_names:
            getattr(layer, name).requires_grad_(True)

    x_empty = torch.empty((2, 0, IN_FEATURES), dtype=dtype, requires_grad=x_requires_grad)
    x_nonempty = torch.ones((2, 1, IN_FEATURES), dtype=dtype, requires_grad=x_requires_grad)

    with _forbid_decode(cls):
        out_empty = empty_layer(x_empty)
    out_nonempty = nonempty_layer(x_nonempty)

    out_empty.float().sum().backward()
    out_nonempty.float().sum().backward()

    empty_leaves = {
        "x": x_empty,
        "lora_A": empty_adapter.lora_A,
        "lora_B": empty_adapter.lora_B,
        **{name: getattr(empty_layer, name) for name in operand_names},
    }
    nonempty_leaves = {
        "x": x_nonempty,
        "lora_A": nonempty_adapter.lora_A,
        "lora_B": nonempty_adapter.lora_B,
        **{name: getattr(nonempty_layer, name) for name in operand_names},
    }

    empty_participating = {k for k, t in empty_leaves.items() if t.grad is not None}
    nonempty_participating = {k for k, t in nonempty_leaves.items() if t.grad is not None}
    assert empty_participating == nonempty_participating
    assert empty_adapter.calls == [((0, IN_FEATURES), (0, OUT_FEATURES))]
    for name in empty_participating:
        leaf = empty_leaves[name]
        assert leaf.grad.shape == leaf.shape
        assert leaf.grad.dtype == leaf.dtype
        assert torch.count_nonzero(leaf.grad) == 0


@pytest.mark.parametrize("cls,extra", CLASSES)
@pytest.mark.parametrize(
    "shape",
    [
        (0, IN_FEATURES + 1),
        (2, 0),
        (0, 0),
        (2, 0, IN_FEATURES + 1),
    ],
)
def test_zero_rows_wrong_width_raise_before_decode(cls, extra, shape):
    layer = _make_layer(cls, extra, training=False)
    x = torch.empty(shape, dtype=torch.bfloat16)

    with _forbid_decode(cls):
        with pytest.raises(RuntimeError, match="expected input width"):
            layer(x)


@pytest.mark.parametrize("cls,extra", CLASSES)
def test_zero_width_with_rows_cannot_return_an_empty_output(cls, extra):
    layer = _make_layer(cls, extra, training=True, in_features=0)

    with _forbid_decode(cls):
        with pytest.raises(RuntimeError, match="positive input width"):
            layer(torch.empty((2, 0), dtype=torch.bfloat16))


@pytest.mark.parametrize("cls,extra", CLASSES)
@pytest.mark.parametrize("training", [False, True])
def test_zero_out_features_skips_decode_and_layout_prep(cls, extra, training):
    layer = _make_layer(cls, extra, training=training, out_features=0)
    adapter = _CountingAdapter()
    layer.adapter = adapter
    x = torch.ones((2, IN_FEATURES), dtype=torch.bfloat16)

    with (
        _forbid_decode(cls),
        _forbid_methods(
            layer,
            ("_prepare_fused_inference_layout", "transform", "_ensure_cpu_layout"),
            reason="prepared layout for zero output columns",
        ),
    ):
        out = layer(x)

    assert out.shape == (2, 0)
    assert out.dtype == x.dtype
    assert out.device == x.device
    assert adapter.calls == [((2, IN_FEATURES), (2, 0))]

    with _forbid_decode(cls):
        with pytest.raises(RuntimeError, match="expected input width"):
            layer(torch.ones((2, IN_FEATURES + 1), dtype=torch.bfloat16))


@pytest.mark.parametrize("rows", [0, 1])
def test_fused_awq_rejects_unsupported_dtype_before_dispatch(rows):
    layer = _make_layer(TorchFusedAwqLinear, {"checkpoint_format": FORMAT.GEMM}, training=True)

    with _forbid_decode(TorchFusedAwqLinear):
        with pytest.raises(TypeError, match="only supports input dtypes"):
            layer(torch.empty((rows, IN_FEATURES), dtype=torch.float64))


@pytest.mark.parametrize("cls,extra", CLASSES)
@torch.no_grad()
def test_empty_first_inference_forward_freezes_buffer_dtypes(cls, extra):
    layer = _make_layer(cls, extra, training=False)
    layer.qweight.zero_()
    layer.qzeros.zero_()
    layer.scales.fill_(1)
    layer.bias.fill_(0.5)

    with _forbid_decode(cls):
        out = layer(torch.empty((0, IN_FEATURES), dtype=torch.bfloat16))

    assert out.shape == (0, OUT_FEATURES)
    assert _layout_prepared(layer)
    buffer_dtypes = {name: buf.dtype for name, buf in layer.named_buffers()}

    # All packed codes and zero points are zero, so the nonempty output is bias.
    packed_method = "_fused_op_forward"

    with (
        _forbid_methods(cls, DENSE_DECODE_METHODS, reason="allocated dense weight on warm packed path"),
        mock.patch.object(layer, packed_method, wraps=getattr(layer, packed_method)) as packed,
    ):
        out = layer(torch.ones((1, IN_FEATURES), dtype=torch.bfloat16))
    packed.assert_called_once()
    torch.testing.assert_close(out, torch.full_like(out, 0.5), rtol=0, atol=0)
    assert {name: buf.dtype for name, buf in layer.named_buffers()} == buffer_dtypes


@pytest.mark.parametrize("cls,extra", CLASSES)
@torch.no_grad()
def test_warm_empty_call_skips_decode_gemm_and_repeated_preparation(cls, extra):
    layer = _make_layer(cls, extra, training=False)
    layer.qweight.zero_()
    layer.qzeros.zero_()
    layer.scales.fill_(1)
    layer.bias.fill_(0.5)

    # First call warms the packed layout.
    layer(torch.ones((1, IN_FEATURES), dtype=torch.bfloat16))
    assert _layout_prepared(layer)

    adapter = _CountingAdapter()
    layer.adapter = adapter
    x_empty = torch.empty((2, 0, IN_FEATURES), dtype=torch.bfloat16)

    with (
        _forbid_decode(cls),
        _forbid_methods(
            layer,
            ("_prepare_fused_inference_layout", "transform", "_ensure_cpu_layout"),
            reason="re-prepared layout on warm empty call",
        ),
    ):
        out = layer(x_empty)

    assert out.shape == (2, 0, OUT_FEATURES)
    assert out.dtype == x_empty.dtype
    assert adapter.calls == [((0, IN_FEATURES), (0, OUT_FEATURES))]


@pytest.mark.parametrize("cls,extra", CLASSES)
@torch.no_grad()
def test_normal_path_no_dense_alloc_no_repeated_prep_no_graph_breaks(cls, extra):
    layer = _make_layer(cls, extra, training=False)
    layer.qweight.zero_()
    layer.qzeros.zero_()
    layer.scales.fill_(1)
    layer.bias.fill_(0.5)

    prep_names = ("transform",)
    with contextlib.ExitStack() as stack:
        spies = [
            stack.enter_context(mock.patch.object(layer, name, wraps=getattr(layer, name)))
            for name in prep_names
        ]
        # 1. Cold empty eval prepares the packed layout once.
        with _forbid_decode(cls):
            empty_out = layer(torch.empty((0, IN_FEATURES), dtype=torch.bfloat16))
        assert empty_out.shape == (0, OUT_FEATURES)
        assert sum(spy.call_count for spy in spies) == 1

        # 2. Warm empty eval does not repeat preparation.
        with _forbid_decode(cls):
            layer(torch.empty((0, IN_FEATURES), dtype=torch.bfloat16))
        assert sum(spy.call_count for spy in spies) == 1

        # 3. Normal nonempty forwards neither repeat preparation nor decode dense weights.
        x = torch.ones((2, IN_FEATURES), dtype=torch.bfloat16)
        with _forbid_methods(
            cls, (*DENSE_DECODE_METHODS, "_prepare_fused_inference_layout"), reason="setup on warm normal path"
        ):
            eager_out = layer(x)
            eager_out_2 = layer(x)
        assert sum(spy.call_count for spy in spies) == 1
        torch.testing.assert_close(eager_out, eager_out_2, rtol=0, atol=0)

    # 4. Compiled normal path traces with zero graph breaks (fullgraph=True).
    compiled = torch.compile(layer, backend="eager", fullgraph=True)
    with _forbid_methods(cls, DENSE_DECODE_METHODS, reason="dense decode on compiled normal path"):
        compiled_out = compiled(x)
    torch.testing.assert_close(compiled_out, eager_out, rtol=0, atol=0)


@pytest.mark.parametrize("cls,extra", CLASSES)
@torch.no_grad()
def test_empty_first_forward_locks_dtype_against_later_mismatch(cls, extra):
    layer = _make_layer(cls, extra, training=False)
    with _forbid_decode(cls):
        out = layer(torch.empty((0, IN_FEATURES), dtype=torch.bfloat16))
    assert out.shape == (0, OUT_FEATURES)

    with _forbid_decode(cls):
        with pytest.raises(RuntimeError, match="first called with"):
            layer(torch.empty((0, IN_FEATURES), dtype=torch.float16))


@pytest.mark.parametrize(
    "cls,extra",
    [
        (TorchCpuAvx512AwqLinear, {"checkpoint_format": FORMAT.GEMM}),
        (TorchCpuAvx512Linear, {}),
    ],
)
@torch.no_grad()
def test_avx512_centralized_empty_forward_prepares_once_with_mock_kernel(cls, extra):
    def fake_pack(*args):
        qweight, qzeros = args[0], args[1]
        return qweight.to(torch.uint8), qzeros.to(torch.uint8)

    def fake_gemm(x_flat, qweight, qzeros, scales, group_size, bias):
        out = torch.zeros((x_flat.shape[0], OUT_FEATURES), dtype=x_flat.dtype, device=x_flat.device)
        if bias is not None:
            out = out + bias.to(x_flat.dtype)
        return out

    pack_attr = "pack_awq_int4_kernel" if cls is TorchCpuAvx512AwqLinear else "pack_gptq_int4_kernel"
    with (
        mock.patch.object(cls, "cached_validate_once", return_value=(True, None)),
        mock.patch.object(cls, "validate", return_value=(True, None)),
        mock.patch.object(cls, "gemm_int4_qzero_group_scaled_cpu_kernel", staticmethod(fake_gemm)),
        mock.patch.object(cls, pack_attr, staticmethod(fake_pack)),
    ):
        kwargs = {
            "bits": 4,
            "group_size": 32,
            "sym": True,
            "desc_act": False,
            "in_features": IN_FEATURES,
            "out_features": OUT_FEATURES,
            "bias": True,
            "register_buffers": True,
            **extra,
        }
        layer = cls(**kwargs)
        layer.post_init()
        layer.eval()
        layer.qweight.zero_()
        layer.qzeros.zero_()
        layer.scales.fill_(1)
        layer.bias.fill_(0.5)

        with (
            mock.patch.object(layer, "transform", wraps=layer.transform) as transform_spy,
            _forbid_decode(cls),
        ):
            out_empty = layer(torch.empty((0, IN_FEATURES), dtype=torch.bfloat16))
            assert out_empty.shape == (0, OUT_FEATURES)
            assert layer.linear_mode == "inference"
            assert transform_spy.call_count == 1
            buffer_dtypes = {name: buf.dtype for name, buf in layer.named_buffers()}

            # Warm empty call does not re-prepare.
            layer(torch.empty((0, IN_FEATURES), dtype=torch.bfloat16))
            assert transform_spy.call_count == 1

        with (
            _forbid_methods(cls, DENSE_DECODE_METHODS, reason="dense decode on warm AVX512 path"),
            mock.patch.object(layer, "_fused_op_forward", wraps=layer._fused_op_forward) as fused,
            mock.patch.object(layer, "transform", wraps=layer.transform) as transform_spy,
        ):
            out = layer(torch.ones((1, IN_FEATURES), dtype=torch.bfloat16))
        fused.assert_called_once()
        assert transform_spy.call_count == 0
        torch.testing.assert_close(out, torch.full_like(out, 0.5), rtol=0, atol=0)
        assert {name: buf.dtype for name, buf in layer.named_buffers()} == buffer_dtypes


def test_empty_fused_linear_output_custom_grad_operands_skip_cold_prep():
    layer = _make_layer(TorchAtenLinear, {}, training=False)
    custom_rot = torch.ones((IN_FEATURES,), dtype=torch.bfloat16, requires_grad=True)
    x = torch.empty((2, 0, IN_FEATURES), dtype=torch.bfloat16)

    with (
        _forbid_decode(TorchAtenLinear),
        _forbid_methods(
            layer,
            ("_prepare_fused_inference_layout", "transform"),
            reason="prepared fused layout while custom rotation operand requires grad",
        ),
    ):
        out = empty_fused_linear_output(
            layer,
            x,
            operands=(layer.scales, layer.bias, custom_rot),
            grad_operands=(custom_rot,),
        )

    assert out is not None
    assert out.shape == (2, 0, OUT_FEATURES)
    assert out.requires_grad
    assert layer.linear_mode is None

    out.float().sum().backward()
    assert custom_rot.grad is not None
    assert custom_rot.grad.shape == custom_rot.shape
    assert custom_rot.grad.dtype == custom_rot.dtype
    assert torch.count_nonzero(custom_rot.grad) == 0


@pytest.mark.parametrize("cls,extra", CLASSES)
def test_one_row_control_still_decodes(cls, extra):
    layer = _make_layer(cls, extra, training=True)
    x = torch.ones((1, IN_FEATURES), dtype=torch.bfloat16)

    decode_method = "_dense_weight_for_activation"
    with mock.patch.object(
        layer,
        decode_method,
        wraps=getattr(layer, decode_method),
    ) as decode:
        out = layer(x)

    assert decode.call_count >= 1
    assert out.shape == (1, OUT_FEATURES)
    assert out.dtype == x.dtype
