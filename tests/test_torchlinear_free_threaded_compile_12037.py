# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""TorchLinear per-layer compilation policy under free-threading.

One ``_decode_248_weight`` code object is shared by every TorchLinear layer.
Installing a separate ``torch.compile`` wrapper on each layer makes dynamo
manage that shared code object's cache from several module wrappers and
threads. On a free-threaded interpreter that path can crash while entering a
warm compiled call, so per-layer compilation is skipped while the GIL is
disabled. A GIL-enabled process keeps the compiled path.
"""

import torch

import gptqmodel.nn_modules.qlinear.torch as torch_linear_module
from gptqmodel.nn_modules.qlinear.torch import TorchLinear


def _module():
    return TorchLinear(
        bits=4,
        group_size=32,
        sym=True,
        desc_act=False,
        in_features=128,
        out_features=64,
        bias=False,
        pack_dtype=torch.int32,
        register_buffers=True,
        dtype=torch.float16,
    )


def test_torchlinear_per_layer_compile_is_skipped_when_gil_is_disabled(monkeypatch):
    calls = []

    def fake_compile(fn, **kwargs):
        calls.append(fn)
        return fn

    monkeypatch.setattr(torch_linear_module, "has_gil_disabled", lambda: True, raising=False)
    monkeypatch.setattr(torch_linear_module, "torch_compile", fake_compile)

    module = _module()
    module.optimize()

    assert module.optimized is True
    assert calls == []
    assert "dequantize_weight" not in module.__dict__
    assert module.dequantize_weight.__func__ is TorchLinear.dequantize_weight


def test_torchlinear_per_layer_compile_runs_when_gil_is_enabled(monkeypatch):
    calls = []

    def fake_compile(fn, **kwargs):
        calls.append(fn)
        return fn

    monkeypatch.setattr(torch_linear_module, "has_gil_disabled", lambda: False, raising=False)
    monkeypatch.setattr(torch_linear_module, "torch_compile", fake_compile)

    module = _module()
    module.optimize()

    assert module.optimized is True
    assert calls == [torch_linear_module._decode_248_weight]
    assert type(module.dequantize_weight).__name__ == "_CompiledDequantizeWeight"

