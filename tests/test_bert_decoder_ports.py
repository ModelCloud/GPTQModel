# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
import pytest
import torch
from transformers import AutoConfig, AutoModelForCausalLM

from gptqmodel.models.ports.bert_decoders import modeling


def _canonical_state(state):
    from gptqmodel_torch.attention_keys import canonicalize_attn_key
    from gptqmodel_torch.checkpoint_keys import canonicalize_checkpoint_leaf

    return {canonicalize_checkpoint_leaf(canonicalize_attn_key(name.replace(".crossattention.", ".cross_attn."))): value for name, value in state.items()}


@pytest.mark.parametrize(
    "name",
    [
        "MegatronBertForCausalLM",
        "RemBertForCausalLM",
        "RobertaPreLayerNormForCausalLM",
        "XLMRobertaXLForCausalLM",
        "RoCBertForCausalLM",
        "XmodForCausalLM",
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
    torch.manual_seed(27)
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
    if name.startswith("Xmod"):
        values["default_language"] = "en_XX"
    if name.startswith("BigBird"):
        values["attention_type"] = "original_full"
    if name.startswith("RemBert"):
        values.update(input_embedding_size=16, output_embedding_size=48)
    if name.startswith("Electra"):
        values["embedding_size"] = 16
    config = model_type.config_class(**values)
    reference = AutoModelForCausalLM.from_config(AutoConfig.for_model(config.model_type, **values)).eval()
    # All variants must preserve their own execution plan under the same checkpoint alias.
    config.model_type = "decoder_alias"
    model = model_type(config).eval()
    model.load_state_dict(_canonical_state(reference.state_dict()), strict=True)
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


@pytest.mark.parametrize(
    "family",
    [
        "bert",
        "ernie",
        "electra",
        "camembert",
        "roberta-prelayernorm",
        "megatron-bert",
        "xlm-roberta-xl",
        "roformer",
        "roc_bert",
        "xmod",
    ],
)
def test_conditioned_decoder_cross_attention(family):
    options = {
        "is_decoder": True,
        "add_cross_attention": True,
        "vocab_size": 49,
        "hidden_size": 16,
        "num_attention_heads": 2,
        "num_hidden_layers": 1,
        "intermediate_size": 32,
        "attn_implementation": "eager",
    }
    if family == "xmod":
        options.update(languages=["en_XX", "fr_XX"], pre_norm=True, ln_before_adapter=False, adapter_layer_norm=True)
    elif family == "electra":
        options.update(hidden_act="relu", embedding_size=8)
    elif family == "ernie":
        options["use_task_id"] = True
    elif family == "roformer":
        options["rotary_value"] = True
    ref = AutoModelForCausalLM.from_config(AutoConfig.for_model(family, **options)).eval()
    cls = getattr(modeling, type(ref).__name__)
    local = cls(cls.config_class(**options)).eval()
    local.load_state_dict(_canonical_state(ref.state_dict()))
    tokens = torch.tensor([[3, 14, 6], [7, 2, 10]])
    values = {
        "input_ids": tokens,
        "attention_mask": torch.ones_like(tokens),
        "encoder_hidden_states": torch.randn(2, 5, 16),
        "encoder_attention_mask": torch.ones(2, 5),
    }
    if family == "megatron-bert":
        # The 5.25.1 reference reshapes encoder keys with the decoder sequence length.
        values["encoder_hidden_states"] = values["encoder_hidden_states"][:, :3]
        values["encoder_attention_mask"] = values["encoder_attention_mask"][:, :3]
    if family == "xmod":
        values["lang_ids"] = torch.tensor([0, 1])
    elif family == "ernie":
        values["task_type_ids"] = tokens % 3
    elif family == "roc_bert":
        values.update(input_shape_ids=tokens + 5, input_pronunciation_ids=tokens + 2)
    with torch.inference_mode():
        expected = ref(**values).logits
        torch.testing.assert_close(local(**values).logits, expected, atol=1e-6, rtol=1e-5)


def test_default_decoder_vocabularies_agree_with_transformers():
    for cls in (modeling.XmodConfig, modeling.MegatronBertConfig, modeling.RoCBertConfig, modeling.XLMRobertaXLConfig):
        assert cls().vocab_size == AutoConfig.for_model(cls.model_type).vocab_size
