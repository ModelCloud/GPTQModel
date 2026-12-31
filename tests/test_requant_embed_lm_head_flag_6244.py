# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""A requantized output head must be declared quantized in the saved config.

#6244: ``requantize(embed_quant_mode=OUTPUT/BOTH)`` packs ``lm_head`` as a
quantized module, but the module-replacement writer deep-copied the source
``quantize_config`` and kept ``"lm_head": false``. vLLM keys
``lm_head_quantized`` off that flag and builds a dense ``ParallelLMHead``,
then rejects the checkpoint's ``lm_head.qweight``. The ``hf_compat_warnings``
hazard is keyed on the same flag, so it never fired either.
"""

import json
from pathlib import Path

import pytest
import torch
from transformers import LlamaConfig, LlamaForCausalLM

from gptqmodel import CalibrationConfig, DtypeConfig, GPTQModel, PlacementConfig, QuantizeEmbed
from gptqmodel.nn_modules.qlinear import BaseQuantLinear
from gptqmodel.quantization import QuantizeConfig
from tests.tiny_remote_models import build_wordlevel_tokenizer


_CALIBRATION_TEXTS = [
    " ".join(["the quick brown fox jumps over the lazy dog"] * (1 + index % 3))
    for index in range(8)
]


def _build_untied_llama(destination: Path) -> None:
    config = LlamaConfig(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=96,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=128,
        tie_word_embeddings=False,
    )
    config._attn_implementation = "eager"
    torch.manual_seed(0)
    LlamaForCausalLM(config).save_pretrained(destination)
    build_wordlevel_tokenizer().save(destination)


def _load(path: str | Path, *, dtype: torch.dtype = torch.float32) -> GPTQModel:
    # CPU float32 keeps the regression test runnable without a GPU; the bug is
    # in the serialized config, not in any kernel.
    return GPTQModel.load(str(path), placement=PlacementConfig(device="cpu"), dtypes=DtypeConfig(compute=dtype))


@pytest.fixture(scope="module")
def quantized_checkpoint(tmp_path_factory) -> Path:
    source = tmp_path_factory.mktemp("tiny_llama_untied_6244")
    _build_untied_llama(source)

    output = tmp_path_factory.mktemp("tiny_llama_q4_6244") / "quantized"
    model = GPTQModel.load(
        str(source),
        quantization=QuantizeConfig(bits=4, group_size=32),
        placement=PlacementConfig(device="cpu"),
        dtypes=DtypeConfig(compute=torch.float32),
    )
    model.quantize(CalibrationConfig(dataset=_CALIBRATION_TEXTS, batch_size=2))
    model.save(str(output))

    saved = json.loads((output / "config.json").read_text(encoding="utf-8"))
    # The source checkpoint is the #6244 shape: an untied dense head.
    assert saved["quantization_config"]["lm_head"] is False
    return output


def _set_endpoint_dynamic(model: GPTQModel) -> None:
    dynamic = dict(model.quantize_config.dynamic or {})
    for name in (
        model.get_input_embeddings_name(),
        model.get_output_embeddings_name() or model.lm_head,
    ):
        dynamic[name] = {"bits": 4, "group_size": 32, "sym": True, "desc_act": False}
    model.quantize_config.dynamic = dynamic


def _saved_quantization_configs(output: Path) -> tuple[dict, dict]:
    model_config = json.loads((output / "config.json").read_text(encoding="utf-8"))
    quantize_config = json.loads((output / "quantize_config.json").read_text(encoding="utf-8"))
    return model_config["quantization_config"], quantize_config


@pytest.mark.parametrize(
    "mode",
    [QuantizeEmbed.OUTPUT, QuantizeEmbed.BOTH],
    ids=["output", "both"],
)
def test_requantized_output_head_is_declared_quantized(
    quantized_checkpoint, tmp_path, monkeypatch, mode
):
    from gptqmodel.models import writer as writer_module

    warnings = []
    monkeypatch.setattr(
        writer_module.log,
        "warn",
        lambda message, *args, **kwargs: warnings.append(message),
    )

    model = _load(quantized_checkpoint)
    output_name = model.get_output_embeddings_name() or model.lm_head
    _set_endpoint_dynamic(model)
    model.requantize(
        CalibrationConfig(dataset=_CALIBRATION_TEXTS, batch_size=2),
        embed=mode,
    )

    # The live endpoint really is packed, so the saved flag has to say so.
    assert isinstance(model.get_output_embeddings(), BaseQuantLinear)

    output = tmp_path / mode.value
    model.save(str(output))

    model_quantization_config, quantize_config = _saved_quantization_configs(output)
    for saved in (model_quantization_config, quantize_config):
        assert saved["lm_head"] is True
        assert saved["dynamic"][output_name]["bits"] == 4

    # The same flag gates the plain-HF hazard warning.
    assert any("`lm_head=True`" in warning for warning in warnings)

    # A packed input embedding (`BOTH`) only supports FP16/BF16 kernels.
    reload_dtype = torch.bfloat16 if mode is QuantizeEmbed.BOTH else torch.float32
    reloaded = _load(output, dtype=reload_dtype)
    assert isinstance(reloaded.get_output_embeddings(), BaseQuantLinear)
    with torch.inference_mode():
        logits = reloaded.model(input_ids=torch.tensor([[4, 5, 6, 7]])).logits
    assert logits.shape == (1, 4, 128)
    assert torch.isfinite(logits).all()


def test_input_only_requantize_keeps_a_dense_head_flag(quantized_checkpoint, tmp_path):
    """Only a packed output head may set the flag; an input-only run keeps it false."""

    model = _load(quantized_checkpoint)
    _set_endpoint_dynamic(model)
    model.requantize(
        CalibrationConfig(dataset=_CALIBRATION_TEXTS, batch_size=2),
        embed=QuantizeEmbed.INPUT,
    )

    assert isinstance(model.get_input_embeddings(), BaseQuantLinear)
    assert isinstance(model.get_output_embeddings(), torch.nn.Linear)
    assert not isinstance(model.get_output_embeddings(), BaseQuantLinear)

    output = tmp_path / "input_only"
    model.save(str(output))

    model_quantization_config, quantize_config = _saved_quantization_configs(output)
    for saved in (model_quantization_config, quantize_config):
        assert saved["lm_head"] is False
