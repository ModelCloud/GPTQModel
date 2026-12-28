# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""Issue #10883: ``dequantize_model`` preserves aliases and fails atomically.

The shared dequantizer used to replace modules while walking ``named_modules``.
That missed aliases, mishandled a quantized root module, and left a partially
converted tree when a later layer was rejected or failed to decode.
"""

from __future__ import annotations

import types

import pytest
import torch
import torch.nn as nn

from gptqmodel.nn_modules.qlinear import torch_aten_kernel as aten_module
from gptqmodel.nn_modules.qlinear import torch_fused as fused_module
from gptqmodel.nn_modules.qlinear._dequantize_model import dequantize_quantized_model
from gptqmodel.nn_modules.qlinear.torch import TorchLinear, TorchQuantEmbeddings, dequantize_model
from gptqmodel.nn_modules.qlinear.torch_aten_kernel import TorchAtenLinear
from gptqmodel.nn_modules.qlinear.torch_fused import TorchFusedLinear
from gptqmodel.nn_modules.qlinear.torch_int8 import TorchInt8Linear
from tests.test_dequantize_model_compute_dtype_4370 import _aten_available, _make_layer


_BACKENDS = [
    pytest.param(TorchLinear, dequantize_model, id="torch"),
    pytest.param(TorchFusedLinear, fused_module.dequantize_model, id="torch_fused"),
    pytest.param(
        TorchAtenLinear,
        aten_module.dequantize_model,
        id="torch_aten",
        marks=pytest.mark.skipif(
            not _aten_available(), reason="ATen CPU int4pack ops are unavailable"
        ),
    ),
]


def _make_int8_layer():
    return TorchInt8Linear(
        bits=8,
        group_size=128,
        sym=True,
        desc_act=False,
        in_features=512,
        out_features=64,
        bias=False,
        pack_dtype=torch.int32,
        register_buffers=True,
        compile=False,
    )


@pytest.mark.cpu
@pytest.mark.parametrize(("kernel_cls", "dequantize"), _BACKENDS)
def test_dequantize_model_preserves_shared_module_aliases(kernel_cls, dequantize):
    layer = _make_layer(kernel_cls)
    first = nn.Sequential(layer)
    first.other = layer
    second = nn.Sequential(layer)
    model = nn.ModuleDict({"first": first, "second": second})
    model.config = types.SimpleNamespace(quantization_config={"quant_method": "gptq"})

    result = dequantize(model, dtype=torch.float16)

    assert result is model
    assert type(first[0]) is nn.Linear
    assert first.other is first[0]
    assert second[0] is first[0]
    assert not hasattr(model.config, "quantization_config")


@pytest.mark.cpu
@pytest.mark.parametrize(("kernel_cls", "dequantize"), _BACKENDS)
def test_dequantize_model_replaces_quantized_root(kernel_cls, dequantize):
    layer = _make_layer(kernel_cls)

    result = dequantize(layer, dtype=torch.float16)

    assert result is not layer
    assert type(result) is nn.Linear
    assert type(layer) is kernel_cls
    assert "" not in layer._modules
    assert result.in_features == layer.in_features
    assert result.out_features == layer.out_features
    assert result.weight.dtype is torch.float16
    out = result(torch.randn(2, layer.in_features, dtype=torch.float16))
    assert tuple(out.shape) == (2, layer.out_features)
    assert torch.isfinite(out).all()


@pytest.mark.cpu
@pytest.mark.parametrize(("kernel_cls", "dequantize"), _BACKENDS)
def test_dequantize_model_validates_tree_before_mutating(kernel_cls, dequantize):
    supported = _make_layer(kernel_cls)
    unsupported = _make_int8_layer()
    model = nn.Sequential(supported, unsupported)

    with pytest.raises(ValueError, match="Only models loaded using"):
        dequantize(model, dtype=torch.float16)

    assert model[0] is supported
    assert type(model[0]) is kernel_cls
    assert model[1] is unsupported
    assert type(model[1]) is TorchInt8Linear


@pytest.mark.cpu
def test_dequantize_model_aliases_decode_once_and_preserve_identity():
    layer = _make_layer(TorchLinear)
    model = nn.Sequential(layer)
    model.other = layer
    decoded = []

    def decode_weight(module, dtype):
        decoded.append(module)
        return module.effective_weight(dtype=dtype)

    result = dequantize_quantized_model(
        model,
        torch.float16,
        quantized_type=TorchLinear,
        unsupported_backend_message="unsupported backend",
        decode_weight=decode_weight,
    )

    assert result is model
    assert decoded == [layer]
    assert type(model[0]) is nn.Linear
    assert model[0] is model.other


@pytest.mark.cpu
def test_dequantize_model_expands_shared_module_owners_once():
    class CountedSlots(dict):
        scans = 0

        def items(self):
            self.scans += 1
            return super().items()

    layer = _make_layer(TorchLinear)
    owner = nn.ModuleDict({"first": layer, "second": layer})
    slots = owner._modules = CountedSlots(owner._modules)
    model = owner
    for _ in range(8):
        model = nn.ModuleDict({"left": model, "right": model})
    owner.back = model

    result = dequantize_model(model, dtype=torch.float16)

    assert result is model
    assert slots.scans == 1
    assert owner.back is model
    assert owner.first is owner.second
    assert type(owner.first) is nn.Linear


@pytest.mark.cpu
def test_dequantize_model_decode_failure_leaves_tree_unchanged():
    first = _make_layer(TorchLinear)
    second = _make_layer(TorchLinear)
    model = nn.Sequential(first, second)
    model.config = types.SimpleNamespace(quantization_config={"quant_method": "gptq"})
    calls = 0

    def decode_weight(module, dtype):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise RuntimeError("injected decode failure")
        return module.effective_weight(dtype=dtype)

    with pytest.raises(RuntimeError, match="injected decode failure"):
        dequantize_quantized_model(
            model,
            torch.float16,
            quantized_type=TorchLinear,
            unsupported_backend_message="unsupported backend",
            decode_weight=decode_weight,
        )

    assert model[0] is first
    assert model[1] is second
    assert all(isinstance(module, TorchLinear) for module in model)
    assert model.config.quantization_config == {"quant_method": "gptq"}


@pytest.mark.cpu
@pytest.mark.parametrize("failure", ["assignment", "config cleanup", "after deletion"])
def test_dequantize_model_commit_failure_restores_original_slots(failure):
    class Owner(nn.Module):
        def __setattr__(self, name, value):
            super().__setattr__(name, value)
            if failure == "assignment" and name == "second" and type(value) is nn.Linear:
                raise RuntimeError("injected assignment failure")

    class Config(types.SimpleNamespace):
        def __delattr__(self, name):
            if failure == "config cleanup" and name == "quantization_config":
                raise RuntimeError("injected config cleanup failure")
            super().__delattr__(name)
            if failure == "after deletion" and name == "quantization_config":
                raise RuntimeError("injected after deletion failure")

    first = _make_layer(TorchLinear)
    second = _make_layer(TorchLinear)
    model = Owner()
    model.first = first
    model.alias = first
    model.second = second
    original = {"quant_method": "gptq"}
    model.config = Config(quantization_config=original)

    with pytest.raises(RuntimeError, match=f"injected {failure} failure"):
        dequantize_model(model, dtype=torch.float16)

    assert model.first is model.alias is first
    assert model.second is second
    assert model.config.quantization_config is original
    assert model.config.quantization_config == {"quant_method": "gptq"}


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")
def test_dequantize_model_preserves_aliases_and_replaces_root_on_device():
    layer = _make_layer(TorchLinear).to("cuda:0")
    model = nn.Sequential(layer)
    model.other = layer

    dequantize_model(model, dtype=torch.float16)

    assert type(model[0]) is nn.Linear
    assert model[0] is model.other
    assert model[0].weight.device == torch.device("cuda:0")

    root = _make_layer(TorchLinear).to("cuda:0")
    replacement = dequantize_model(root, dtype=torch.float16)

    assert replacement is not root
    assert type(replacement) is nn.Linear
    assert replacement.weight.device == torch.device("cuda:0")


@pytest.mark.parametrize(
    "device",
    [
        pytest.param("cpu", marks=pytest.mark.cpu),
        pytest.param("cuda:0", marks=[
            pytest.mark.cuda,
            pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable"),
        ]),
    ],
)
@pytest.mark.parametrize("root", [True, False])
def test_dequantize_model_preserves_embedding_lookup(root, device):
    layer = _make_layer(TorchQuantEmbeddings).to(device)
    layer.qweight[0].fill_(0x12345678)
    ids = torch.tensor([[0, 1, 7, 511]], device=device)
    expected = layer(ids)
    model = layer if root else nn.ModuleList([layer, layer])

    result = dequantize_model(model, dtype=expected.dtype)

    if not root:
        assert result[0] is result[1]
        result = result[0]
    assert type(result) is nn.Embedding
    torch.testing.assert_close(result(ids), expected, rtol=0, atol=0)
