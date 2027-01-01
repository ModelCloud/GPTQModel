# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import copy

import pytest
import torch
from tokenizers import Tokenizer, models, pre_tokenizers

from gptqmodel import (
    CalibrationConfig,
    DtypeConfig,
    GPTQModel,
    NormConfig,
    OffloadConfig,
    PlacementConfig,
    QuantizeConfig,
)
from gptqmodel.models.ports.native.llama.modeling_llama import LlamaConfig, LlamaForCausalLM
from gptqmodel.models.ports.runtime import TokenizersBackend
from gptqmodel.nn_modules.qlinear.torch import TorchQuantEmbeddings
from gptqmodel.quantization.config import FORMAT, QuantizeEmbed
from gptqmodel.utils.backend import BACKEND


def _packed_student(tmp_path):
    source, packed = (tmp_path / name for name in ("source", "packed"))
    config = LlamaConfig(
        vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=1,
        num_attention_heads=2, num_key_value_heads=1, max_position_embeddings=64,
        pad_token_id=0, bos_token_id=1, eos_token_id=2, tie_word_embeddings=False,
    )
    LlamaForCausalLM(config).half().eval().save(source)
    tokenize = Tokenizer(models.WordLevel(
        {"[PAD]": 0, "[BOS]": 1, "[EOS]": 2, "[UNK]": 3, "hello": 4, "world": 5},
        unk_token="[UNK]",
    ))
    tokenize.pre_tokenizer = pre_tokenizers.Whitespace()
    TokenizersBackend(
        tokenizer_object=tokenize, pad_token="[PAD]", bos_token="[BOS]", eos_token="[EOS]", unk_token="[UNK]",
    ).save(source)
    calibration = CalibrationConfig(
        dataset=[{"input_ids": [4, 7, 9, 12, 25, 6, 31, 11], "attention_mask": [1] * 8}], min_length=1,
    )
    qmodel = GPTQModel.load(str(source), quantization=QuantizeConfig(
        bits=4, group_size=16, desc_act=False, placement=PlacementConfig(device="cpu"), format=FORMAT.GPTQ_V2,
        offload=OffloadConfig(enabled=False), pack_impl="original",
    ), backend=BACKEND.TORCH, dtypes=DtypeConfig(compute=torch.float16))
    qmodel.quantize(calibration, backend=BACKEND.TORCH)
    qmodel.save(str(packed))
    student = GPTQModel.load(str(packed), backend=BACKEND.TORCH, placement=PlacementConfig(device="cpu"), dtypes=DtypeConfig(compute=torch.float16))
    return student, config, calibration


def test_teacher_weight_failure_preserves_embedding_requantize_retry(tmp_path):
    student, config, calibration = _packed_student(tmp_path)
    teacher = tmp_path / "teacher"
    original = student.get_input_embeddings()
    before = original.weight.detach().clone()
    original_replacements = set(getattr(student, "_module_replacement_prefixes", ()))
    config.save(dst=teacher)

    def requantize():
        return student.requantize(
            calibration, embed=QuantizeEmbed.INPUT,
            norm=NormConfig(teacher=str(teacher), steps=1), backend=BACKEND.TORCH,
        )

    with pytest.raises(OSError, match="model.safetensors"):
        requantize()
    assert student.get_input_embeddings() is original
    torch.testing.assert_close(original.weight, before, rtol=0, atol=0)
    assert set(getattr(student, "_module_replacement_prefixes", ())) == original_replacements

    LlamaForCausalLM(config).half().eval().save(teacher)
    report = requantize()
    assert isinstance(student.get_input_embeddings(), TorchQuantEmbeddings)
    assert report["norm"]["skipped_steps"] == 0


@pytest.mark.parametrize("teacher_source", ["module", "checkpoint"])
def test_incompatible_teacher_vocab_preserves_output_head_for_retry(tmp_path, teacher_source):
    student, config, calibration = _packed_student(tmp_path)
    original = student.get_output_embeddings()
    state = {name: value.clone() for name, value in student.model.state_dict().items()}
    replacements = set(getattr(student, "_module_replacement_prefixes", ()))
    wrong_config = copy.deepcopy(config)
    wrong_config.vocab_size = 72
    teacher = LlamaForCausalLM(wrong_config).half().eval()
    if teacher_source == "checkpoint":
        path = tmp_path / "wrong_teacher"
        teacher.save(path)
        teacher = str(path)

    def requantize(reference):
        return student.requantize(
            calibration, embed=QuantizeEmbed.OUTPUT,
            norm=NormConfig(teacher=reference, steps=1), backend=BACKEND.TORCH,
        )

    with pytest.raises(ValueError, match="teacher and student logits"):
        requantize(teacher)
    assert student.get_output_embeddings() is original
    current = student.model.state_dict()
    assert state.keys() == current.keys()
    assert all(torch.equal(value, current[name]) for name, value in state.items())
    assert set(getattr(student, "_module_replacement_prefixes", ())) == replacements

    report = requantize(LlamaForCausalLM(config).half().eval())
    assert student.get_output_embeddings() is not original
    assert report["norm"]["skipped_steps"] == 0
