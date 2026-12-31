# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""A compiled static-cache ``generate()`` must not run on graph-breaking kernels (#4669).

Transformers auto-compiles the forward pass of a static-cache generation
(``CompileConfig``, ``mode="reduce-overhead"``). Every GPT-QModel kernel but
the Torch-AWQ reference path calls a custom op without a fake implementation or
branches on host values (``data_ptr()``/``id()``/``._version``) inside
``forward``, so dynamo breaks the graph on every quantized linear and CUDA-graph
capture never covers a layer. The decode step then pays for the fragments and
guard checks: the static cache measured 2-4x slower than eager on Llama-1B.

``GPTQModel.generate()`` now turns that auto-compile off unless the selected
kernels declare ``KERNEL_FEATURE.COMPILE``. These tests pin the policy: the opt-out
reaches the model, every explicit caller choice wins, and a dense or
compile-clean model keeps compiling.
"""

from __future__ import annotations

import pytest
import torch
import torch.nn as nn

from gptqmodel import CompileConfig, KVCacheConfig
from gptqmodel.kernel_capabilities import KERNEL_FEATURE
from gptqmodel.models.base import BaseQModel
from gptqmodel.models.ports.runtime import GenerationConfig
from gptqmodel.nn_modules.qlinear import BaseQuantLinear
from gptqmodel.nn_modules.qlinear.bitsandbytes import BitsAndBytesLinear
from gptqmodel.nn_modules.qlinear.fp8 import TorchFP8Linear
from gptqmodel.nn_modules.qlinear.macaq import MacaqLinear, MacaqTritonLinear
from gptqmodel.nn_modules.qlinear.marlin import MarlinLinear
from gptqmodel.nn_modules.qlinear.paro import ParoLinear
from gptqmodel.nn_modules.qlinear.qqq import QQQLinear, QQQTorchLinear
from gptqmodel.nn_modules.qlinear.torch import TorchLinear
from gptqmodel.nn_modules.qlinear.torch_awq import AwqTorchLinear
from gptqmodel.nn_modules.qlinear.vptq_torch import VPTQLinear


pytestmark = [pytest.mark.cpu]


class _GraphBreakingLinear(BaseQuantLinear):
    """Stands in for a custom-op kernel: ``KERNEL_FEATURE.COMPILE`` stays default False."""

    def __init__(self):
        nn.Module.__init__(self)


class _CompileCleanLinear(BaseQuantLinear):
    TRAITS = frozenset([])
    SUPPORTS = frozenset([KERNEL_FEATURE.COMPILE])

    def __init__(self):
        nn.Module.__init__(self)


class _RecordingModel(nn.Module):
    """The inner HF model: records the generation kwargs it receives."""

    def __init__(self, projection: nn.Module):
        super().__init__()
        self.projection = projection
        self.device = torch.device("cpu")
        self.calls = []

    def generate(self, **kwargs):
        self.calls.append(kwargs)
        return torch.zeros(1, 1, dtype=torch.long)


class _Harness:
    """``BaseQModel``'s policy helpers and ``generate()`` on a fake model."""

    _kernels_support_compile = BaseQModel._kernels_support_compile
    _generation_compile_kwargs = BaseQModel._generation_compile_kwargs
    _prepare_kv_quant_cache = BaseQModel._prepare_kv_quant_cache
    generate = BaseQModel.generate

    def __init__(self, projection: nn.Module):
        self.model = _RecordingModel(projection)
        self.tokenizer = None


def test_graph_breaking_kernels_are_not_compile_clean():
    harness = _Harness(_GraphBreakingLinear())

    assert harness._kernels_support_compile() is False
    assert harness._generation_compile_kwargs({}) == {"disable_compile": True}


def test_dense_models_keep_the_callers_compile_policy():
    harness = _Harness(nn.Linear(4, 4))

    assert harness._kernels_support_compile() is True
    assert harness._generation_compile_kwargs({}) == {}


def test_compile_clean_kernel_keeps_auto_compile():
    harness = _Harness(_CompileCleanLinear())

    assert harness._kernels_support_compile() is True
    assert harness._generation_compile_kwargs({}) == {}


def test_native_exl3_linear_is_not_compile_clean():
    """The native EXL3 kernel breaks graphs but is not a ``BaseQuantLinear``.

    ``_ensure_inner`` holds an RLock and, in bf16, reads a host scalar, so the
    static-cache auto-compile was 2.4-14x slower than eager. Because the kernel
    lives outside ``qlinear/``, the policy search missed it and a native EXL3
    model looked dense, which kept the compile on (#4917).
    """

    from gptqmodel.nn_modules.exllamav3 import ExllamaV3Linear

    harness = _Harness(ExllamaV3Linear(in_features=8, out_features=8, name="proj"))

    assert harness._kernels_support_compile() is False
    assert harness._generation_compile_kwargs({}) == {"disable_compile": True}


def test_an_explicit_disable_compile_false_is_respected():
    """A caller who asks to compile keeps compiling, even on a breaking kernel."""

    harness = _Harness(_GraphBreakingLinear())

    assert harness._generation_compile_kwargs({"disable_compile": False}) == {"disable_compile": False}
    assert harness._generation_compile_kwargs({"disable_compile": True}) == {"disable_compile": True}


def test_an_explicit_compile_config_is_respected():
    harness = _Harness(_GraphBreakingLinear())
    compile_config = CompileConfig()
    config = GenerationConfig(compile_config=compile_config)

    passed = harness._generation_compile_kwargs({"compile_config": compile_config})
    assert passed["compile_config"] is compile_config
    assert "disable_compile" not in passed

    passed = harness._generation_compile_kwargs({"generation_config": config})
    assert passed["generation_config"] is config
    assert config.disable_compile is None


def test_a_separate_generation_config_does_not_drop_an_explicit_compile_config():
    """The two arguments are independent: the keyword still opts in (#7824).

    A plain ``generation_config`` used to short-circuit the top-level
    ``compile_config`` check because it was an ``elif``, so the policy injected
    ``disable_compile=True`` and overrode the documented opt-in.
    """

    harness = _Harness(_GraphBreakingLinear())
    compile_config = CompileConfig()
    config = GenerationConfig(max_new_tokens=4)
    inputs = {"input_ids": torch.zeros(1, 4, dtype=torch.long)}

    harness.generate(inputs, generation_config=config, compile=compile_config)

    passed = harness.model.calls[-1]
    assert passed["compile_config"] is compile_config
    assert passed["generation_config"] is config
    assert config.disable_compile is None


def test_an_explicit_generation_config_choice_is_respected():
    harness = _Harness(_GraphBreakingLinear())

    opted_in = GenerationConfig(disable_compile=False)
    passed = harness._generation_compile_kwargs({"generation_config": opted_in})

    assert passed["generation_config"] is opted_in
    assert opted_in.disable_compile is False


def test_the_opt_out_never_mutates_the_callers_generation_config():
    harness = _Harness(_GraphBreakingLinear())
    config = GenerationConfig()

    added = harness._generation_compile_kwargs({"generation_config": config})

    assert added["generation_config"] is not config
    assert added["generation_config"].disable_compile is True
    # The caller's object keeps its own default.
    assert config.disable_compile is None


def test_generate_passes_the_opt_out_to_the_model():
    harness = _Harness(_GraphBreakingLinear())
    inputs = {"input_ids": torch.zeros(1, 4, dtype=torch.long)}

    harness.generate(inputs, kv=KVCacheConfig(backend="static"))

    assert harness.model.calls[-1]["disable_compile"] is True
    assert harness.model.calls[-1]["cache_implementation"] == "static"


class _FakeBatch(dict):
    def to(self, device):
        return self


class _FakeTokenizer:
    pad_token_id = 0

    def __call__(self, prompts, **kwargs):
        return _FakeBatch(input_ids=torch.zeros(len(prompts), 3, dtype=torch.long))


def test_generate_keeps_the_callers_kwargs_on_the_tensor_branch():
    """The policy is additive: it must never drop the caller's options."""

    harness = _Harness(_GraphBreakingLinear())

    harness.generate(torch.zeros(1, 4, dtype=torch.long), max_new_tokens=7, kv=KVCacheConfig(backend="static"))

    call = harness.model.calls[-1]
    assert call["max_new_tokens"] == 7
    assert call["cache_implementation"] == "static"
    assert call["disable_compile"] is True


def test_generate_keeps_the_callers_kwargs_on_the_string_branch():
    harness = _Harness(_GraphBreakingLinear())
    harness.tokenizer = _FakeTokenizer()

    harness.generate(["a prompt", "another prompt"], max_new_tokens=5, kv=KVCacheConfig(backend="static"))

    call = harness.model.calls[-1]
    assert call["max_new_tokens"] == 5
    assert call["cache_implementation"] == "static"
    assert call["disable_compile"] is True
    assert call["input_ids"].shape == (2, 3)


def test_generate_leaves_a_dense_model_alone():
    harness = _Harness(nn.Linear(4, 4))
    inputs = {"input_ids": torch.zeros(1, 4, dtype=torch.long)}

    harness.generate(inputs, kv=KVCacheConfig(backend="static"))

    assert "disable_compile" not in harness.model.calls[-1]


def test_generate_keeps_an_explicit_opt_in():
    harness = _Harness(_GraphBreakingLinear())
    inputs = {"input_ids": torch.zeros(1, 4, dtype=torch.long)}

    harness.generate(inputs, kv=KVCacheConfig(backend="static"), compile=CompileConfig())

    assert harness.model.calls[-1]["disable_compile"] is False


def test_optimize_wrapper_is_unwrapped():
    """``optimize()`` wraps the model; the kernels live on ``_orig_mod``."""

    wrapper = type("OptimizedLike", (), {})()
    wrapper._orig_mod = _RecordingModel(_GraphBreakingLinear())
    harness = _Harness(nn.Linear(4, 4))
    harness.model = wrapper

    assert harness._kernels_support_compile() is False


def test_kernel_declarations():
    """Only a trace-clean, measured win opts in; subclasses do not inherit it."""

    assert (KERNEL_FEATURE.COMPILE in MarlinLinear.SUPPORTS) is False
    assert (KERNEL_FEATURE.COMPILE in TorchLinear.SUPPORTS) is False
    # AWQ is trace-clean (`CONSTRAINTS.compile_level = CUDAGRAPH`) and its compiled
    # static-cache decode beats eager, so it stays opted in (#4669, #4739).
    assert (KERNEL_FEATURE.COMPILE in AwqTorchLinear.SUPPORTS) is True
    assert (KERNEL_FEATURE.COMPILE in ParoLinear.SUPPORTS) is False
    # FP8 traces clean under `fullgraph=True` and its compiled static-cache
    # decode is 3x faster than eager here, so it must not stay opted out (#4739).
    assert (KERNEL_FEATURE.COMPILE in TorchFP8Linear.SUPPORTS) is True
    # BnB traces to one graph with zero breaks and its compiled static-cache
    # decode is 2.2-3.5x faster than eager on the reporter's hardware, and AUTO
    # picks it for every BitsAndBytes checkpoint on CUDA (#4984).
    assert (KERNEL_FEATURE.COMPILE in BitsAndBytesLinear.SUPPORTS) is True
    # `MACAQ_TORCH` is the same story (9x faster compiled, one graph, zero
    # breaks); the Triton sibling breaks the graph on `device_count()` and must
    # not inherit the opt-in (#4984).
    assert (KERNEL_FEATURE.COMPILE in MacaqLinear.SUPPORTS) is True
    assert (KERNEL_FEATURE.COMPILE in MacaqTritonLinear.SUPPORTS) is False
    # The portable QQQ/VPTQ forwards trace with zero breaks and their compiled
    # static-cache decode is several times faster than eager (#5102). The
    # non-compilable QQQ CUDA kernel and the fused VPTQ CUDA kernel stay out: their
    # own decode loops recompile and lose.
    assert (KERNEL_FEATURE.COMPILE in QQQTorchLinear.SUPPORTS) is True
    assert (KERNEL_FEATURE.COMPILE in QQQLinear.SUPPORTS) is False
    assert (KERNEL_FEATURE.COMPILE in VPTQLinear.SUPPORTS) is True


def test_a_compile_capable_kernel_keeps_the_auto_compile():
    """A real traceable kernel must not be forced eager by the policy (#4984).

    `MacaqLinear` declares `CONSTRAINTS.compile_level = CUDAGRAPH`; before #4984 it
    inherited `no KERNEL_FEATURE.COMPILE`, so `generate(cache_implementation=
    "static")` silently added `disable_compile=True` and ran 9x slower.
    """

    harness = _Harness(MacaqLinear(bits=4, group_size=32, in_features=32, out_features=32))

    assert harness._kernels_support_compile() is True
    assert harness._generation_compile_kwargs({"cache_implementation": "static"}) == {
        "cache_implementation": "static"
    }


def test_a_compile_capable_opt_out_must_record_its_reason():
    """The level and the policy flag cannot drift apart silently (#4984)."""

    from gptqmodel.nn_modules.qlinear._compile_support import (
        COMPILE_LEVEL,
        compile_policy_is_justified,
    )

    class _SilentOptOut(BaseQuantLinear):
        """Declares a traceable level but keeps the policy off with no reason."""

        TRAITS = frozenset([])
        SUPPORTS = frozenset([KERNEL_FEATURE.GRAPH_CAPTURE])
        from types import SimpleNamespace
        CONSTRAINTS = SimpleNamespace(compile_level=COMPILE_LEVEL.CUDAGRAPH)

        def __init__(self):
            nn.Module.__init__(self)

    class _DocumentedOptOut(_SilentOptOut):
        TRAITS = frozenset([])
        SUPPORTS = frozenset([])
        from types import SimpleNamespace
        CONSTRAINTS = SimpleNamespace(compile_eager_reason='measured 1.3-8x slower than eager under a static-cache generate')

    assert compile_policy_is_justified(_SilentOptOut) is False
    assert _Harness(_SilentOptOut())._kernels_support_compile() is False
    assert compile_policy_is_justified(_DocumentedOptOut) is True
    assert _Harness(_DocumentedOptOut())._kernels_support_compile() is False


def test_mapping_cannot_bypass_paged_policy():
    harness = _Harness(nn.Identity())
    with pytest.raises(TypeError, match="KVCacheConfig"):
        harness.generate({"input_ids": torch.ones(1, 2), "cache_implementation": "paged"})
    assert not harness.model.calls


@pytest.mark.parametrize("name,value", [
    ("cache_implementation", "static"), ("cache_config", {}), ("max_cache_len", 32),
    ("disable_compile", False), ("compile_config", CompileConfig()),
])
@pytest.mark.parametrize("source", ["keyword", "mapping", "generation_config"])
def test_generate_rejects_retired_generation_controls(name, value, source):
    harness = _Harness(nn.Identity())
    inputs = {"input_ids": torch.ones(1, 2)}
    options = {}
    if source == "generation_config":
        config = GenerationConfig()
        setattr(config, name, value)
        options["generation_config"] = config
    elif source == "keyword":
        options[name] = value
    else:
        inputs[name] = value
    with pytest.raises(TypeError, match=name):
        harness.generate(inputs, **options)
    assert not harness.model.calls


@pytest.mark.parametrize("enabled", [False, True])
def test_static_cache_and_compile_reach_runtime(enabled):
    harness = _Harness(_GraphBreakingLinear())
    config = CompileConfig(enabled=enabled, dynamic=True)
    harness.generate(torch.ones(1, 2), kv=KVCacheConfig(backend="static", max_cache_len=128), compile=config)
    call = harness.model.calls[-1]
    assert call["disable_compile"] is not enabled
    assert call.get("compile_config") is (config if enabled else None)
    assert call["max_cache_len"] == 128
    assert "enabled" not in config.to_dict()


@pytest.mark.parametrize("options", [
    {"max_cache_len": 1}, {"backend": "static", "max_cache_len": True},
    {"backend": "static", "max_cache_len": 0}, {"backend": "paged", "max_cache_len": 4},
])
def test_max_cache_len_requires_static_cache(options):
    with pytest.raises(ValueError, match="max_cache_len"):
        KVCacheConfig(**options)


def test_batch_rejects_legacy_selectors_before_dispatch():
    harness = _Harness(nn.Identity())
    with pytest.raises(TypeError, match="cache_config"):
        BaseQModel.generate_batch(harness, [[1]], generation_config={"cache_config": {}})
    with pytest.raises(TypeError, match="disable_compile"):
        BaseQModel.generate_batch(harness, [[1]], GenerationConfig(disable_compile=False))


def test_batched_compile_opt_out_suppresses_default_level():
    from gptqmodel.models.ports.runtime.continuous_batching.initialization import resolve_compile_configs
    from gptqmodel.models.ports.runtime.generation_config import ContinuousBatchingConfig

    config = ContinuousBatchingConfig(
        varlen_compile_config=CompileConfig(enabled=False),
        decode_compile_config=CompileConfig(enabled=False),
        default_compile_level=2,
    )
    resolve_compile_configs(config, None, is_flash_attn=False, decode_fast_path_available=True)
    assert config.varlen_compile_config is config.decode_compile_config is None
