# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""EXL3 ``head_bits`` must not crash a tied-embedding model (#6347).

#6224 made ``head_bits`` imply ``lm_head=True`` so the head rate is not
silently ignored. The implication lived in ``EXL3Config.__post_init__``, which
cannot know whether the loaded model ties its output head to the input
embedding. ``ModuleLooper`` then refused ``lm_head=True`` on a tied head after
the model was loaded and the calibration dataset had been prepared, so the
most common small-model shape failed late.

The contract pinned here:

* implied (default ``lm_head=None``) ``head_bits`` on a tied head: warn with
  the reason and the opt-in, keep the head tied, and record
  ``lm_head=False``;
* explicit ``lm_head=True`` on a tied head: still the hard error, now raised
  by ``quantize()`` before any calibration work;
* implied ``head_bits`` on an untied head: the head is scheduled and packed
  at ``head_bits`` (#6224);
* ``lm_head=False, head_bits=None``: no head request, unchanged.

EXL3's packer itself requires CUDA/HIP, so these tests drive the real
``ModuleLooper`` head-resolution/planning path on CPU and assert the rate that
would reach ``EXL3Processor._build_quant_args``; they never call the CUDA
quantizer.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
from transformers import LlamaConfig, LlamaForCausalLM

from gptqmodel import CalibrationConfig, GPTQModel, OffloadConfig
from gptqmodel.looper import module_looper
from gptqmodel.looper.exllamav3_processor import (
    EXL3Processor,
    clone_exllamav3_config_for_module,
)
from gptqmodel.looper.module_looper import ModuleLooper
from gptqmodel.nn_modules.hooked_linear import HookedLinear
from gptqmodel.quantization.config import EXL3Config
from gptqmodel.utils.load_policy import PlacementConfig
from tests.tiny_remote_models import build_wordlevel_tokenizer


VOCAB_SIZE = 256
HIDDEN_SIZE = 128
INTERMEDIATE_SIZE = 256
NUM_LAYERS = 2
HEAD_BITS = 6
BASE_BITS = 4


class _StopAfterHeadSetup(Exception):
    """Stop ``_loop_impl`` once the head decision and plan are observable."""


def _build_tiny_llama(path, *, tied: bool) -> str:
    config = LlamaConfig(
        vocab_size=VOCAB_SIZE,
        hidden_size=HIDDEN_SIZE,
        intermediate_size=INTERMEDIATE_SIZE,
        num_hidden_layers=NUM_LAYERS,
        num_attention_heads=4,
        num_key_value_heads=4,
        max_position_embeddings=64,
        pad_token_id=0,
        bos_token_id=1,
        eos_token_id=2,
        tie_word_embeddings=tied,
    )
    config._attn_implementation = "eager"
    torch.manual_seed(6347)
    LlamaForCausalLM(config).to(torch.bfloat16).eval().save_pretrained(path)
    build_wordlevel_tokenizer().save(path)
    return str(path)


@pytest.fixture(scope="module")
def tied_model_dir(tmp_path_factory) -> str:
    return _build_tiny_llama(
        tmp_path_factory.mktemp("exl3-head-bits-6347-tied") / "model",
        tied=True,
    )


@pytest.fixture(scope="module")
def untied_model_dir(tmp_path_factory) -> str:
    return _build_tiny_llama(
        tmp_path_factory.mktemp("exl3-head-bits-6347-untied") / "model",
        tied=False,
    )


def _capture_exl3_warnings(monkeypatch) -> list[str]:
    messages: list[str] = []

    def warn(message, *args, **kwargs):
        del kwargs
        messages.append(message % args if args else message)

    monkeypatch.setattr("gptqmodel.quantization.config.log.warn", warn)
    return messages


def _run_head_setup(monkeypatch, model, qcfg) -> "object":
    """Drive the real looper through head planning; stop before layer work."""

    captured = {}

    def stop_before_layers(looper, **kwargs):
        del looper
        captured["plan"] = kwargs["plan"]
        raise _StopAfterHeadSetup

    monkeypatch.setattr(module_looper, "run_layer_stage", stop_before_layers)
    looper = ModuleLooper(model, processors=[])
    with pytest.raises(_StopAfterHeadSetup):
        looper._loop_impl()
    return captured["plan"]


def _head_step_names(plan) -> list[str]:
    return [step.name for step in plan.steps if step.kind == "lm_head"]


def test_head_bits_on_tied_model_warns_and_keeps_the_head_tied(
    monkeypatch, tied_model_dir
):
    warnings = _capture_exl3_warnings(monkeypatch)
    qcfg = EXL3Config(
        bits=BASE_BITS,
        head_bits=HEAD_BITS,
        placement=PlacementConfig(device="cpu"),
        offload=OffloadConfig(enabled=False),
    )
    # #6224: the rate still implies a head request...
    assert qcfg.lm_head is True

    model = GPTQModel.load(tied_model_dir, quantization=qcfg)
    plan = _run_head_setup(monkeypatch, model, qcfg)

    # ...but the looper resolves it against the real tying and withdraws it.
    assert qcfg.lm_head is False
    assert _head_step_names(plan) == []
    assert not isinstance(model.model.lm_head, HookedLinear)

    # The saved config records what actually happened, so a reload does not
    # expect a packed head that was never written.
    payload = qcfg.to_dict()
    assert payload["lm_head"] is False
    assert payload["head_bits"] == HEAD_BITS

    assert len(warnings) == 1
    warning = warnings[0]
    assert f"head_bits={HEAD_BITS}" in warning
    assert "tied to the input embeddings" in warning
    assert "untie the model before `quantize()`" in warning


def test_explicit_lm_head_true_on_tied_model_raises_before_calibration(
    tied_model_dir,
):
    qcfg = EXL3Config(
        bits=BASE_BITS,
        head_bits=HEAD_BITS,
        lm_head=True,
        placement=PlacementConfig(device="cpu"),
        offload=OffloadConfig(enabled=False),
    )
    model = GPTQModel.load(tied_model_dir, quantization=qcfg)

    # On a CPU host the CUDA/HIP gate would fire if the tied-head check had
    # not run first. The explicit request keeps the hard error and is now
    # resolved before calibration is prepared.
    with pytest.raises(NotImplementedError, match="tied weights"):
        model.quantize(CalibrationConfig(dataset=[], batch_size=1))


def test_quantize_warns_before_the_cuda_gate_on_a_tied_model(
    monkeypatch, tied_model_dir
):
    warnings = _capture_exl3_warnings(monkeypatch)
    qcfg = EXL3Config(
        bits=BASE_BITS,
        head_bits=HEAD_BITS,
        placement=PlacementConfig(device="cpu"),
        offload=OffloadConfig(enabled=False),
    )
    model = GPTQModel.load(tied_model_dir, quantization=qcfg)

    # The CPU quantization device makes this host-independent: the run is
    # refused by the EXL3 device gate, but only after the tied-head preflight
    # has warned and withdrawn the implied request.
    with pytest.raises(ValueError, match="EXL3 quantization requires"):
        model.quantize(CalibrationConfig(dataset=[], batch_size=1))

    assert qcfg.lm_head is False
    assert len(warnings) == 1
    assert "tied to the input embeddings" in warnings[0]


def test_explicit_lm_head_false_is_not_overridden_by_head_bits(
    monkeypatch, tied_model_dir
):
    warnings = _capture_exl3_warnings(monkeypatch)
    qcfg = EXL3Config(
        bits=BASE_BITS,
        head_bits=HEAD_BITS,
        lm_head=False,
        placement=PlacementConfig(device="cpu"),
        offload=OffloadConfig(enabled=False),
    )
    # A tied checkpoint saved by the fixed run reloads with lm_head=False;
    # that explicit opt-out must survive the save/load round-trip.
    assert qcfg.lm_head is False

    model = GPTQModel.load(tied_model_dir, quantization=qcfg)
    plan = _run_head_setup(monkeypatch, model, qcfg)

    assert _head_step_names(plan) == []
    assert not isinstance(model.model.lm_head, HookedLinear)
    assert warnings == []


def test_head_bits_on_untied_model_packs_the_head(monkeypatch, untied_model_dir):
    qcfg = EXL3Config(
        bits=BASE_BITS,
        head_bits=HEAD_BITS,
        placement=PlacementConfig(device="cpu"),
        offload=OffloadConfig(enabled=False),
    )
    assert qcfg.lm_head is True

    model = GPTQModel.load(untied_model_dir, quantization=qcfg)
    plan = _run_head_setup(monkeypatch, model, qcfg)

    # The head is a planned quantization step and the looper hooked the real
    # module, not merely set a config flag.
    assert _head_step_names(plan) == ["lm_head"]
    assert qcfg.lm_head is True
    assert "lm_head" in qcfg.dynamic
    assert isinstance(model.model.lm_head, HookedLinear)

    # The rate that reaches the EXL3 packer is head_bits for the head and the
    # base rate for every projection.
    processor = object.__new__(EXL3Processor)
    processor.lm_head_name = "lm_head"
    head_cfg = clone_exllamav3_config_for_module(qcfg, "lm_head")
    head_args = processor._build_quant_args(
        SimpleNamespace(name="lm_head", full_name="lm_head"),
        head_cfg,
        torch.device("cpu"),
    )
    projection_name = "model.layers.0.self_attn.q_proj"
    projection_cfg = clone_exllamav3_config_for_module(qcfg, projection_name)
    projection_args = processor._build_quant_args(
        SimpleNamespace(name="q_proj", full_name=projection_name),
        projection_cfg,
        torch.device("cpu"),
    )
    assert head_args["K"] == HEAD_BITS
    assert projection_args["K"] == BASE_BITS


def test_lm_head_false_without_head_bits_is_unaffected(
    monkeypatch, untied_model_dir
):
    warnings = _capture_exl3_warnings(monkeypatch)
    qcfg = EXL3Config(
        bits=BASE_BITS,
        lm_head=False,
        placement=PlacementConfig(device="cpu"),
        offload=OffloadConfig(enabled=False),
    )
    assert qcfg.lm_head is False
    assert qcfg.head_bits is None

    model = GPTQModel.load(untied_model_dir, quantization=qcfg)
    plan = _run_head_setup(monkeypatch, model, qcfg)

    assert _head_step_names(plan) == []
    assert qcfg.dynamic is None
    assert not isinstance(model.model.lm_head, HookedLinear)
    assert warnings == []
    assert qcfg.to_dict()["lm_head"] is False
