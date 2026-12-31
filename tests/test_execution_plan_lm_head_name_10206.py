# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""The execution plan records the model's resolved output-head path.

BioGPT exposes its output projection as ``output_projection`` instead of the
default ``lm_head``. ``WeightOnlyLooper`` already schedules the resolved name,
while ``ModuleLooper`` hard-coded ``lm_head``. The plan feeds execution
metadata, observer output, logs, and the checkpoint identity, so a custom head
must be scheduled under its real module path.
"""

from __future__ import annotations

import pytest
import torch

from gptqmodel import GPTQModel, OffloadConfig
from gptqmodel.looper import module_looper
from gptqmodel.looper.module_looper import ModuleLooper
from gptqmodel.models.ports.biogpt import BioGptConfig, BioGptForCausalLM
from gptqmodel.models.ports.native.llama.modeling_llama import (
    LlamaConfig,
    LlamaForCausalLM,
)
from gptqmodel.quantization.config import EXL3Config
from gptqmodel.utils.load_policy import PlacementConfig
from tests.tiny_remote_models import build_wordlevel_tokenizer


pytestmark = [pytest.mark.cpu]


class _StopBeforeLayerStage(Exception):
    """Stop ``_loop_impl`` after the execution plan is built."""


def _save_tiny_model(path, model) -> str:
    torch.manual_seed(10206)
    model.eval().save(path)
    build_wordlevel_tokenizer().save(path)
    return str(path)


def _tiny_biogpt(path) -> str:
    config = BioGptConfig(
        vocab_size=64,
        hidden_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        intermediate_size=64,
        max_position_embeddings=32,
        layers_hidden=1,
        tie_word_embeddings=False,
    )
    return _save_tiny_model(path, BioGptForCausalLM(config))


def _tiny_llama(path) -> str:
    config = LlamaConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=2,
        max_position_embeddings=32,
        tie_word_embeddings=False,
    )
    return _save_tiny_model(path, LlamaForCausalLM(config))


def _capture_plan(monkeypatch, model_path: str):
    qcfg = EXL3Config(
        bits=4,
        head_bits=6,
        lm_head=True,
        placement=PlacementConfig(device="cpu"),
        offload=OffloadConfig(enabled=False),
    )
    loaded = GPTQModel.load(model_path, quantization=qcfg)
    captured = {}

    def stop_before_layers(looper, **kwargs):
        del looper
        captured["plan"] = kwargs["plan"]
        raise _StopBeforeLayerStage

    monkeypatch.setattr(module_looper, "run_layer_stage", stop_before_layers)
    looper = ModuleLooper(loaded, processors=[])
    with pytest.raises(_StopBeforeLayerStage):
        looper._loop_impl()
    return loaded, captured["plan"]


def test_plan_uses_custom_output_head_path(monkeypatch, tmp_path_factory):
    path = _tiny_biogpt(
        tmp_path_factory.mktemp("plan-lm-head-name-10206-biogpt") / "model"
    )

    loaded, plan = _capture_plan(monkeypatch, path)
    head_steps = [step for step in plan.steps if step.kind == "lm_head"]

    assert loaded.lm_head == "output_projection"
    assert [(step.kind, step.name) for step in head_steps] == [
        ("lm_head", "output_projection")
    ]


def test_plan_keeps_default_output_head_path(monkeypatch, tmp_path_factory):
    path = _tiny_llama(
        tmp_path_factory.mktemp("plan-lm-head-name-10206-llama") / "model"
    )

    loaded, plan = _capture_plan(monkeypatch, path)
    head_steps = [step for step in plan.steps if step.kind == "lm_head"]

    assert loaded.lm_head == "lm_head"
    assert [(step.kind, step.name) for step in head_steps] == [
        ("lm_head", "lm_head")
    ]
