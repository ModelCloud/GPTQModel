# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""``get_compiled_call`` resolves a default config and caches by config."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from gptqmodel.models.ports.native.llama.configuration_llama import LlamaConfig
from gptqmodel.models.ports.native.llama.modeling_llama import LlamaForCausalLM
from gptqmodel.models.ports.native.llama4.modeling_llama4 import Llama4ForCausalLM, Llama4ForConditionalGeneration
from gptqmodel.models.ports.runtime import CompileConfig
from gptqmodel.models.ports.runtime.model_base import CompileTraits, ModelBase


pytestmark = [pytest.mark.cpu]


def _model() -> LlamaForCausalLM:
    return LlamaForCausalLM(
        LlamaConfig(
            vocab_size=16,
            hidden_size=8,
            intermediate_size=16,
            num_hidden_layers=1,
            num_attention_heads=2,
            num_key_value_heads=2,
            max_position_embeddings=16,
        )
    )


def test_get_compiled_call_resolves_default_and_caches_by_config(monkeypatch):
    model = _model()
    calls = []
    sentinels = []

    def fake_compile(fn, **kwargs):
        calls.append((fn, kwargs))
        sentinel = object()
        sentinels.append(sentinel)
        return sentinel

    monkeypatch.setattr(torch, "compile", fake_compile)

    assert model.generation_config.compile_config is None

    compiled = model.get_compiled_call(None)
    assert compiled is sentinels[0]
    assert len(calls) == 1
    assert calls[0][0].__self__ is model
    assert calls[0][1] == CompileConfig().to_dict()
    assert model._last_compile_config == CompileConfig()

    assert model.get_compiled_call(None) is compiled
    assert model.get_compiled_call(CompileConfig()) is compiled
    assert len(calls) == 1

    tuned = CompileConfig(mode="max-autotune", dynamic=True)
    other = model.get_compiled_call(tuned)
    assert other is sentinels[1]
    assert calls[1][1] == tuned.to_dict()
    assert model._last_compile_config == tuned
    assert model.get_compiled_call(tuned) is other
    assert len(calls) == 2


@pytest.mark.parametrize("device_type", ["cuda", "xpu", "mps", "cpu"])
def test_default_compile_config_uses_standard_defaults(device_type):
    config = ModelBase._default_compile_config(
        SimpleNamespace(device=SimpleNamespace(type=device_type))
    )
    assert config == CompileConfig()


@pytest.mark.parametrize("device_type", ["tpu", "neuron"])
def test_default_compile_config_routes_special_accelerators(device_type):
    config = ModelBase._default_compile_config(
        SimpleNamespace(device=SimpleNamespace(type=device_type))
    )
    assert config == CompileConfig(
        backend=device_type,
        dynamic=False,
        mode="default",
    )


@pytest.mark.parametrize("owner", [Llama4ForCausalLM, Llama4ForConditionalGeneration])
def test_llama4_stays_eager_with_renamed_config(owner, monkeypatch):
    model = _model()
    model.compile_traits = owner.compile_traits
    model._execution_policy = SimpleNamespace(compile_prefill=True)

    def fail_compile(*args, **kwargs):
        raise AssertionError("Both phases must stay eager")

    monkeypatch.setattr(model, "_compile_generation", fail_compile)
    assert model.get_compiled_call(None) == model.__call__
    assert model.prefill_call() == model.__call__


@pytest.mark.parametrize("prefill,decode", [(True, False), (False, True), (True, True)])
def test_compile_phases_ignore_checkpoint_name(prefill, decode, monkeypatch):
    model = _model()
    model.config.model_type = "llama4_text"
    model.compile_traits = CompileTraits(prefill=prefill, decode=decode)
    model._execution_policy = SimpleNamespace(
        compile_prefill=True, compile_decode=True, backend="inductor", mode="default", fullgraph=True,
    )
    compiled = object()
    monkeypatch.setattr(model, "_compile_generation", lambda config: compiled)
    assert model.get_compiled_call(None) == (compiled if decode else model.__call__)
    assert model.prefill_call() == (compiled if prefill else model.__call__)


def test_fullgraph_capability_is_local_to_each_model(monkeypatch):
    calls = []

    def compile_model(fn, **options):
        calls.append(options["fullgraph"])
        return fn

    monkeypatch.setattr(torch, "compile", compile_model)
    request = CompileConfig(fullgraph=True)
    model = _model()
    from gptqmodel_torch.execution_traits import CompileTraits

    model.compile_traits = CompileTraits(fullgraph=False)
    compiled = model.get_compiled_call(request)
    assert model.get_compiled_call(CompileConfig(fullgraph=False)) is compiled
    assert request.fullgraph
    other = _model()
    other.compile_traits = CompileTraits(fullgraph=True)
    other.get_compiled_call(request)
    assert calls == [False, True]


def test_cache_snapshots_nested_options_and_survives_failed_recompile(monkeypatch):
    model = _model()
    request = CompileConfig(options={"nested": {"size": 1}})
    monkeypatch.setattr(torch, "compile", lambda *a, **kw: object())
    first = model.get_compiled_call(request)
    request.options["nested"]["size"] = 2
    second = model.get_compiled_call(request)
    assert first is not second
    request.fullgraph = True

    def fail(*args, **kwargs):
        raise RuntimeError("backend failed")

    monkeypatch.setattr(torch, "compile", fail)
    with pytest.raises(RuntimeError, match="backend failed"):
        model.get_compiled_call(request)
    request.fullgraph = False
    assert model.get_compiled_call(request) is second
