# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Runtime behavior is selected by config, not ambient environment variables."""

from __future__ import annotations

import os
from types import SimpleNamespace

import pytest
import torch

import gptqmodel
from gptqmodel.models.ports.runtime import attention as runtime_attention
from gptqmodel.models.ports.runtime import flash_attention
from gptqmodel.models.ports.runtime.generation_config import (
    ContinuousBatchingConfig,
    GenerationConfig,
)
from gptqmodel.models.ports.runtime.generation_mixin import GenerationMixin
from gptqmodel.utils.kernel import KernelConfig, configure_kernel, reset_kernel_config


@pytest.fixture(autouse=True)
def _reset_kernel_policy():
    reset_kernel_config()
    yield
    reset_kernel_config()


def _gqa_inputs():
    attention_mask = torch.zeros(1, 1, 1, 4, dtype=torch.bool)
    key = torch.zeros(1, 2, 4, 8)
    value = torch.zeros(1, 2, 4, 8)
    return attention_mask, key, value


def test_sdpa_gqa_ignores_environment(monkeypatch):
    monkeypatch.setattr(runtime_attention, "_XPU_AVAILABLE", False)
    monkeypatch.setattr(runtime_attention, "_MPS_AVAILABLE", False)
    monkeypatch.setenv("TRANSFORMERS_SDPA_FORCE_GQA", "1")

    assert runtime_attention.use_gqa_in_sdpa(*_gqa_inputs()) is False


def test_sdpa_gqa_uses_kernel_config(monkeypatch):
    monkeypatch.setattr(runtime_attention, "_XPU_AVAILABLE", False)
    monkeypatch.setattr(runtime_attention, "_MPS_AVAILABLE", False)
    monkeypatch.delenv("TRANSFORMERS_SDPA_FORCE_GQA", raising=False)
    configure_kernel(KernelConfig(sdpa_force_gqa=True))

    assert runtime_attention.use_gqa_in_sdpa(*_gqa_inputs()) is True


def _fake_flash_kernel(q, k, v, deterministic=False):
    return q


def _flash_kwargs(**overrides):
    kwargs = {
        "query_length": 3,
        "key_length": 3,
        "is_causal": True,
        "dropout": 0.0,
        "scaling": None,
        "sliding_window": None,
        "softcap": None,
        "s_aux": None,
    }
    kwargs.update(overrides)
    return flash_attention._kernel_kwargs(_fake_flash_kernel, **kwargs)


def test_flash_attention_determinism_ignores_environment(monkeypatch):
    monkeypatch.setenv("FLASH_ATTENTION_DETERMINISTIC", "1")

    assert _flash_kwargs()["deterministic"] is False


def test_flash_attention_determinism_uses_kernel_config(monkeypatch):
    monkeypatch.delenv("FLASH_ATTENTION_DETERMINISTIC", raising=False)
    configure_kernel(KernelConfig(flash_attention_deterministic=True))

    assert _flash_kwargs()["deterministic"] is True
    assert _flash_kwargs(deterministic=False)["deterministic"] is False


@pytest.fixture
def tiny_llama(tmp_path):
    from gptqmodel.models.ports.native.llama.configuration_llama import LlamaConfig
    from gptqmodel.models.ports.native.llama.modeling_llama import LlamaForCausalLM
    from tests.tiny_tokenizer import write_tiny_tokenizer

    config = LlamaConfig(
        vocab_size=128,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
    )
    LlamaForCausalLM(config).save(dst=tmp_path)
    write_tiny_tokenizer(tmp_path, vocab_size=config.vocab_size)
    return tmp_path


@pytest.mark.parametrize("backend", ["sdpa", "flash_attention"])
def test_loaded_attention_keeps_its_policy(tiny_llama, monkeypatch, backend):
    from gptqmodel import GPTQModel
    from gptqmodel.backend import SDPAttn

    selected = []
    if backend == "sdpa":
        use_gqa = runtime_attention.use_gqa_in_sdpa

        def record_gqa(*args, **kwargs):
            result = use_gqa(*args, **kwargs)
            selected.append(result)
            return result

        monkeypatch.setattr(runtime_attention, "use_gqa_in_sdpa", record_gqa)
        monkeypatch.setattr(runtime_attention, "_XPU_AVAILABLE", False)
        monkeypatch.setattr(runtime_attention, "_MPS_AVAILABLE", False)
    else:
        def fake_flash(q, k, v, causal, softmax_scale, deterministic):
            selected.append(deterministic)
            return q

        monkeypatch.setattr(flash_attention, "_load_kernels", lambda implementation: (fake_flash, None, None))

    policy = KernelConfig(sdpa_force_gqa=True, flash_attention_deterministic=True)

    def load(kernel=None):
        return GPTQModel.load(tiny_llama, device="cpu", attn=SDPAttn(), kernel=kernel)

    def forward(loaded, **kwargs):
        module = loaded.model.get_submodule("model.layers.0.self_attn")
        q = torch.randn(1, 4, 2, 8)
        k = torch.randn(1, 2, 2, 8)
        v = torch.randn_like(k)
        if backend == "sdpa":
            mask = torch.ones(1, 1, 2, 2, dtype=torch.bool)
            runtime_attention.sdpa_attention_forward(module, q, k, v, mask, **kwargs)
        else:
            flash_attention.flash_attention_forward(module, q, k, v, None, **kwargs)

    first = load(policy)
    forward(first)
    second = load()
    forward(second)
    forward(first)
    configure_kernel(policy)
    forward(second)
    assert selected == [True, False, True, False]

    if backend == "flash_attention":
        forward(first, deterministic=False)
        assert selected[-1] is False


def test_auto_compile_does_not_write_tokenizers_parallelism(monkeypatch):
    class _CompilableCache:
        is_compileable = True

    model = SimpleNamespace(
        device=SimpleNamespace(type="cuda"),
        config=SimpleNamespace(_attn_implementation="sdpa"),
    )
    monkeypatch.delenv("TOKENIZERS_PARALLELISM", raising=False)

    assert GenerationMixin._valid_auto_compile_criteria(
        model, {"cache": _CompilableCache()}, GenerationConfig()
    ) is True
    assert "TOKENIZERS_PARALLELISM" not in os.environ


def test_continuous_batching_does_not_write_nccl_environment(monkeypatch):
    monkeypatch.setenv("WORLD_SIZE", "2")
    monkeypatch.delenv("NCCL_GRAPH_MIXING_SUPPORT", raising=False)

    ContinuousBatchingConfig(disable_nccl_graph_mixing=True)

    assert "NCCL_GRAPH_MIXING_SUPPORT" not in os.environ


def test_continuous_batching_preserves_explicit_nccl_environment(monkeypatch):
    monkeypatch.setenv("WORLD_SIZE", "2")
    monkeypatch.setenv("NCCL_GRAPH_MIXING_SUPPORT", "1")

    ContinuousBatchingConfig(disable_nccl_graph_mixing=True)

    assert os.environ["NCCL_GRAPH_MIXING_SUPPORT"] == "1"


def test_attention_policy_fields_are_validated_booleans():
    default = KernelConfig()
    assert default.sdpa_force_gqa is False
    assert default.flash_attention_deterministic is False
    assert KernelConfig(sdpa_force_gqa=True).sdpa_force_gqa is True
    assert KernelConfig(flash_attention_deterministic=True).flash_attention_deterministic is True

    with pytest.raises(TypeError):
        KernelConfig(sdpa_force_gqa=1)
    with pytest.raises(TypeError):
        KernelConfig(flash_attention_deterministic="yes")


def test_retired_attention_environment_variables_are_reported(monkeypatch):
    monkeypatch.setattr(gptqmodel, "_WARNED_RETIRED_KERNEL_ENV_VARS", set())
    monkeypatch.setenv("TRANSFORMERS_SDPA_FORCE_GQA", "1")
    monkeypatch.setenv("FLASH_ATTENTION_DETERMINISTIC", "1")

    warned = set(gptqmodel.warn_retired_kernel_env_vars())

    assert {"TRANSFORMERS_SDPA_FORCE_GQA", "FLASH_ATTENTION_DETERMINISTIC"} <= warned


def test_attention_options_preserve_kernel_config_positional_arguments():
    # The fifteenth positional argument selected FP8 row scaling before attention options existed.
    config = KernelConfig(True, 64, None, False, 2, False, 512, None, True, True, False, False, True, True, True)
    assert config.fp8_scaled_mm is True
    assert config.sdpa_force_gqa is False
    assert config.flash_attention_deterministic is False
