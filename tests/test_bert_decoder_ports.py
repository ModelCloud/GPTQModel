# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
import pytest
import torch
from transformers import AutoConfig, AutoModelForCausalLM

from gptqmodel.models.ports.bert_decoders import modeling


@pytest.mark.parametrize(
    "name",
    [
        "BigBirdForCausalLM",
        "RoFormerForCausalLM",
        "BertLMHeadModel",
        "CamembertForCausalLM",
        "XLMRobertaForCausalLM",
        "RobertaForCausalLM",
        "ElectraForCausalLM",
        "BertGenerationDecoder",
        "ErnieForCausalLM",
        "Data2VecTextForCausalLM",
    ],
)
def test_decoder_schema_and_cached_logits(name):
    model_type = getattr(modeling, name)
    values = {
        "hidden_size": 32,
        "intermediate_size": 64,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "vocab_size": 48,
        "max_position_embeddings": 32,
        "is_decoder": True,
        "attn_implementation": "eager",
    }
    if name.startswith("BigBird"):
        values["attention_type"] = "original_full"
    if name.startswith("Electra"):
        values["embedding_size"] = 16
    config = model_type.config_class(**values)
    reference = AutoModelForCausalLM.from_config(AutoConfig.for_model(config.model_type, **values)).eval()
    model = model_type(config).eval()
    model.load_state_dict(reference.state_dict(), strict=True)
    tokens = torch.tensor([[3, 4, 5, 6], [7, 11, 3, 8]])
    with torch.inference_mode():
        oracle = reference(input_ids=tokens).logits
        local = model(input_ids=tokens).logits
        prefix = model(input_ids=tokens[:, :-1], use_cache=True)
        decoded = model(input_ids=tokens[:, -1:], cache=prefix.cache).logits
        torch.testing.assert_close(oracle, local, rtol=1e-5, atol=1e-6)
        torch.testing.assert_close(oracle[:, -1:], decoded, rtol=1e-5, atol=1e-6)
    values["is_decoder"] = False
    with pytest.raises(ValueError, match="is_decoder"):
        model_type(model_type.config_class(**values))
