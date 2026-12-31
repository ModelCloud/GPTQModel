# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""Whole-model end-to-end validation of the JointQ refinement.

Quantize a tiny Llama with ``jointq=JointQConfig()``, save it, and reload it
from disk. The checkpoint must keep the GPTQ layout and ``meta.jointq``, the
reloaded model must reproduce the in-memory quantized logits and greedy
generation, and the refinement must change at least one packed tensor relative
to a plain GPTQ run on the same fixture. A dynamic rule opts one projection
out of JointQ and preserves its plain GPTQ payload.
"""

import json
from pathlib import Path

import pytest
import torch

from gptqmodel.utils.load_policy import PlacementConfig


_CALIBRATION_TEXTS = [
    "tiny jointq calibration sample one with enough tokens to survive minimum length filtering",
    "tiny jointq calibration sample two exercising the joint scale and integer refinement",
    "another synthetic calibration example that is intentionally verbose so filtering keeps it",
] * 2


def _build_tiny_llama_fixture(model_dir: Path):
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    from tokenizers.trainers import WordLevelTrainer
    from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

    tokenizer = Tokenizer(WordLevel(unk_token="[UNK]"))
    tokenizer.pre_tokenizer = Whitespace()
    trainer = WordLevelTrainer(special_tokens=["[PAD]", "[UNK]", "[BOS]", "[EOS]"])
    tokenizer.train_from_iterator(_CALIBRATION_TEXTS, trainer=trainer)
    fast_tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=tokenizer,
        bos_token="[BOS]",
        eos_token="[EOS]",
        unk_token="[UNK]",
        pad_token="[PAD]",
    )
    fast_tokenizer.save_pretrained(model_dir)

    config = LlamaConfig(
        num_hidden_layers=1,
        hidden_size=64,
        intermediate_size=96,
        num_attention_heads=4,
        num_key_value_heads=4,
        vocab_size=128,
        max_position_embeddings=128,
        pad_token_id=0,
        bos_token_id=2,
        eos_token_id=3,
    )
    torch.manual_seed(0)
    model = LlamaForCausalLM(config)
    model.save_pretrained(model_dir)
    return fast_tokenizer


def _calibration(tokenizer):
    calibration = []
    for text in _CALIBRATION_TEXTS:
        encoded = tokenizer(text, return_tensors="pt")
        calibration.append(
            {"input_ids": encoded["input_ids"], "attention_mask": encoded["attention_mask"]}
        )
    return calibration


def _quantize(model_dir: Path, output_dir: Path, jointq, calibration, *, dynamic=None, group_size=32):
    from gptqmodel import BACKEND, CalibrationConfig, DtypeConfig, GPTQModel
    from gptqmodel.quantization.config import QuantizeConfig

    quantize_config = QuantizeConfig(
        bits=4,
        group_size=group_size,
        desc_act=False,
        jointq=jointq,
        dynamic=dynamic,
        placement=PlacementConfig(device="cpu"),
    )
    model = GPTQModel.load(
        str(model_dir),
        quantization=quantize_config,
        backend=BACKEND.TORCH,
        dtypes=DtypeConfig(compute=torch.bfloat16),
    )
    model.quantize(
        CalibrationConfig(dataset=calibration, batch_size=1, min_length=1),
        backend=BACKEND.TORCH,
    )
    model.save(output_dir)
    return model


def _packed_tensors(path: Path):
    from safetensors.torch import load_file

    return load_file(str(path / "model.safetensors"))


def test_jointq_paper_regularization_follows_real_llama_roles(tmp_path, monkeypatch):
    from gptqmodel.quantization import JointQConfig
    from gptqmodel.quantization.jointq import JointQ

    source = tmp_path / "source"
    source.mkdir()
    tokenizer = _build_tiny_llama_fixture(source)
    observed = {}
    resolve = JointQ._resolve_regularization

    def record(task):
        value = resolve(task)
        observed[task._named_module.full_name] = (value, task._retry_enabled(value))
        return value

    monkeypatch.setattr(JointQ, "_resolve_regularization", record)
    _quantize(
        source, tmp_path / "quantized", JointQConfig(regularization="paper"),
        _calibration(tokenizer), group_size=-1,
    )
    assert observed["model.layers.0.self_attn.v"] == (0.15, False)
    assert observed["model.layers.0.mlp.gate"] == (0.15, False)
    assert observed["model.layers.0.mlp.up"] == (0.15, False)
    assert observed["model.layers.0.mlp.down"] == (0.01, False)
    assert observed["model.layers.0.self_attn.q"] == (0.0, True)


def test_jointq_paper_regularization_keeps_untyped_and_fused_modules_untuned():
    from gptqmodel.quantization.jointq import paper_regularization

    assert paper_regularization(4, -1, 64, "self_attn.v_proj") == 0.15
    assert paper_regularization(4, -1, 64, "self_attn.v", roles=()) == 0.0
    assert paper_regularization(4, -1, 64, "mlp.fused", roles=("gate", "up")) == 0.0


@pytest.mark.slow
def test_jointq_model_quantize_save_reload_inference(tmp_path: Path):
    from gptqmodel import BACKEND, DtypeConfig, GPTQModel, PlacementConfig
    from gptqmodel.quantization import JointQConfig

    model_dir = tmp_path / "native"
    gptq_dir = tmp_path / "gptq"
    jointq_dir = tmp_path / "jointq"
    model_dir.mkdir()

    tokenizer = _build_tiny_llama_fixture(model_dir)
    calibration = _calibration(tokenizer)

    # Baseline on the same fixture: JointQ must change the packed result.
    _quantize(model_dir, gptq_dir, None, calibration)

    jointq_config = JointQConfig()
    gptq_projection = "model.layers.0.self_attn.q"
    dynamic = {gptq_projection: {"jointq": None}}
    model = _quantize(model_dir, jointq_dir, jointq_config, calibration, dynamic=dynamic)

    encoded = tokenizer("tiny jointq calibration sample", return_tensors="pt")
    input_ids = encoded["input_ids"]
    attention_mask = encoded["attention_mask"]

    model.model.eval()
    with torch.inference_mode():
        ref_logits = model.model(input_ids=input_ids, attention_mask=attention_mask).logits.float()
    ref_generate = model.generate(
        input_ids=input_ids,
        attention_mask=attention_mask,
        max_new_tokens=8,
        do_sample=False,
    )
    del model

    with open(jointq_dir / "config.json") as handle:
        saved = json.load(handle)
    quantization_config = saved["quantization_config"]
    assert quantization_config["quant_method"] == "gptq"
    assert quantization_config["meta"]["jointq"] == jointq_config.meta_payload()
    assert quantization_config["dynamic"] == dynamic

    gptq_tensors = _packed_tensors(gptq_dir)
    jointq_tensors = _packed_tensors(jointq_dir)
    assert set(gptq_tensors) == set(jointq_tensors)
    for field in ("qweight", "qzeros", "scales", "g_idx"):
        name = f"{gptq_projection}.{field}"
        assert torch.equal(jointq_tensors[name], gptq_tensors[name])
    assert any(
        not torch.equal(gptq_tensors[key], jointq_tensors[key])
        for key in gptq_tensors
        if gptq_tensors[key].shape == jointq_tensors[key].shape
    ), "JointQ produced the same packed weights as plain GPTQ on the same fixture"

    reloaded = GPTQModel.load(str(jointq_dir), backend=BACKEND.TORCH, placement=PlacementConfig(device="cpu"), dtypes=DtypeConfig(compute=torch.bfloat16))
    assert isinstance(reloaded.quantize_config.jointq, JointQConfig)
    assert reloaded.quantize_config.jointq == jointq_config
    assert reloaded.quantize_config.dynamic == dynamic

    reloaded.model.eval()
    with torch.inference_mode():
        reload_logits = reloaded.model(input_ids=input_ids, attention_mask=attention_mask).logits.float()
    assert torch.allclose(reload_logits, ref_logits, atol=2e-3, rtol=0), (
        "reloaded JointQ logits diverge from the in-memory quantized model "
        f"(max diff {(reload_logits - ref_logits).abs().max().item():.3e})"
    )

    reload_generate = reloaded.generate(
        input_ids=input_ids,
        attention_mask=attention_mask,
        max_new_tokens=8,
        do_sample=False,
    )
    assert torch.equal(reload_generate, ref_generate)
