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
