# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
import pytest
import torch
from transformers import AutoConfig

from gptqmodel.models.auto import MODEL_MAP
from gptqmodel.models.ports.native.auto import NativeConfig, NativeForCausalLM


@pytest.mark.parametrize(("model_type", "architecture", "settings"), [
    ("bert", "BertForSequenceClassification", {"is_decoder": True}),
    ("roberta", "RobertaForMaskedLM", {"is_decoder": True}),
    ("mbart", "MBartForConditionalGeneration", {}),
    ("prophetnet", "ProphetNetForConditionalGeneration", {}),
    ("moshi", "MoshiForConditionalGeneration", {}),
    ("xlnet", "XLNetForQuestionAnswering", {"attn_type": "uni"}),
    ("xlm", "XLMForTokenClassification", {"causal": True}),
    ("gpt2", "GPT2ForSequenceClassification", {}),
])
def test_reject_wrong_checkpoint_task_before_reading_weights(tmp_path, model_type, architecture, settings):
    config = AutoConfig.for_model(model_type, architectures=[architecture], **settings)
    config.save_pretrained(tmp_path)
    native_config = NativeConfig.from_pretrained(tmp_path)
    for entry in (MODEL_MAP[model_type].loader.load, NativeForCausalLM.from_pretrained):
        for kwargs in ({}, {"config": native_config}):
            with pytest.raises(ValueError, match="checkpoint|Checkpoint"):
                entry(tmp_path, **kwargs)


def test_standalone_decoder_loads_trained_head_through_both_factories(tmp_path):
    from transformers import BertConfig, BertLMHeadModel

    reference = BertLMHeadModel(BertConfig(is_decoder=True, vocab_size=25, hidden_size=16,
                                           intermediate_size=32, num_hidden_layers=1, num_attention_heads=2)).eval()
    reference.save_pretrained(tmp_path)
    ids = torch.tensor([[2, 3, 4]])
    with torch.inference_mode():
        expected = reference(ids).logits
        for entry in (MODEL_MAP["bert"].loader.load, NativeForCausalLM.from_pretrained):
            local, info = entry(tmp_path, output_loading_info=True)
            assert not info["missing_keys"] and not info["unexpected_keys"]
            torch.testing.assert_close(local(ids).logits, expected, rtol=1e-5, atol=1e-6)
