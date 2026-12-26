# SPDX-License-Identifier: Apache-2.0
# GPU=-1

"""Text calibration remains causal under Gemma 4's vision attention policy."""

import pytest
import torch

from gptqmodel import BACKEND, CalibrationConfig, GPTQModel, QuantizeConfig
from gptqmodel.models.definitions.gemma3 import Gemma3QModel
from gptqmodel.models.ports.native.gemma3.configuration_gemma3 import Gemma3TextConfig
from gptqmodel.models.ports.runtime import ALL_ATTENTION_FUNCTIONS
from gptqmodel.nn_modules.qlinear import BaseQuantLinear
from gptqmodel_torch.attention import softcapped_eager_attention
from tests.tiny_tokenizer import write_tiny_tokenizer


def _text_model(unified, policy):
    if unified:
        from gptqmodel.models.ports.native.gemma4_unified.configuration_gemma4_unified import (
            Gemma4UnifiedConfig as Config,
        )
        from gptqmodel.models.ports.native.gemma4_unified.modeling_gemma4_unified import (
            Gemma4UnifiedForConditionalGeneration as Model,
        )
    else:
        from gptqmodel.models.ports.native.gemma4.configuration_gemma4 import Gemma4Config as Config
        from gptqmodel.models.ports.native.gemma4.modeling_gemma4 import Gemma4ForConditionalGeneration as Model

    text_config = {
        "vocab_size": 64, "hidden_size": 32, "intermediate_size": 32, "num_hidden_layers": 2,
        "num_attention_heads": 2, "num_key_value_heads": 1, "head_dim": 16,
        "max_position_embeddings": 64, "sliding_window": 4,
        "layer_types": ["sliding_attention", "full_attention"],
        "pad_token_id": 0, "bos_token_id": 1, "eos_token_id": 2, "use_bidirectional_attention": policy,
    }
    if not unified:
        text_config["hidden_size_per_layer_input"] = 0
    torch.manual_seed(0)
    return Model(Config(text_config=text_config, vision_config=None, audio_config=None)).eval()


@pytest.mark.parametrize("unified,implementation", [(False, "eager"), (True, "sdpa")], ids=["gemma4", "gemma4_unified"])
def test_quantize_preserves_text_attention_visibility(tmp_path, unified, implementation):
    source = tmp_path / "source"
    _text_model(unified, "vision").save_pretrained(source)
    write_tiny_tokenizer(source, vocab_size=64)
    qmodel = GPTQModel.load(
        str(source),
        quantize_config=QuantizeConfig(
            bits=4, group_size=16, desc_act=False, device="cpu", offload_to_disk=False,
        ),
        dtype=torch.float32,
    )
    qmodel.model.set_attn_implementation(implementation)
    layers = qmodel.model.model.language_model.layers
    visible = {layer.self_attn.layer_idx: [] for layer in layers}

    def record_attention(module, args):
        length = args[0].shape[1]
        # Uniform scores and identity values expose every visible token, without
        # confusing underflow in the model's logits with masked attention.
        query = torch.zeros(1, 2, length, length)
        key = torch.zeros(1, 1, length, length)
        value = torch.eye(length)[None, None]
        attend = ALL_ATTENTION_FUNCTIONS.get_interface(implementation, softcapped_eager_attention)
        output, _ = attend(module, query, key, value, args[2], scaling=1.0, dropout=0.0)
        visible[module.layer_idx].append((output > 0).transpose(1, 2).detach().cpu())

    handles = [layer.self_attn.register_forward_pre_hook(record_attention) for layer in layers]
    ids = torch.arange(3, 15).unsqueeze(0)
    try:
        with torch.no_grad():
            qmodel.model(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False)
        native = {index: records.pop() for index, records in visible.items()}
        qmodel.quantize(
            CalibrationConfig(
                dataset=[{"input_ids": ids[0].tolist(), "attention_mask": [1] * ids.shape[1]}],
                batch_size=1, min_length=1,
            ),
            backend=BACKEND.GPTQ_TORCH,
        )
    finally:
        for handle in handles:
            handle.remove()

    assert qmodel.quantized
    assert any(isinstance(module, BaseQuantLinear) for module in qmodel.model.modules())
    query = torch.arange(ids.shape[1])[:, None]
    key = torch.arange(ids.shape[1])[None, :]
    for index, layer_type in enumerate(qmodel.model.config.text_config.layer_types):
        assert visible[index], f"No calibration attention observed for layer {index}"
        expected = key <= query
        if layer_type == "sliding_attention":
            expected = expected & (query - key < 4)
        # Check every query, including late tokens whose window excludes early keys.
        assert torch.equal(native[index], expected.expand_as(native[index]))
        for actual in visible[index]:
            assert torch.equal(actual, expected.expand_as(actual)), (index, layer_type)


@pytest.mark.parametrize("policy,padded", [
    (False, False), (True, False), (None, False), ("absent", False), ("all", False), (True, True),
])
def test_all_boolean_and_disabled_replay_policies_are_unchanged(policy, padded):
    config = _text_model(False, "all").config.text_config if policy == "all" else Gemma3TextConfig(hidden_size=16)
    config.sliding_window = 2
    config._attn_implementation = "eager"
    if policy == "absent":
        del config.use_bidirectional_attention
    else:
        config.use_bidirectional_attention = policy
    padding = torch.ones(1, 6, dtype=torch.long)
    if padded:
        padding[0, :2] = 0
    positions = torch.arange(6)
    query, key = positions[:, None], positions[None, :]
    qmodel = object.__new__(Gemma3QModel)
    for layer_type in ("sliding_attention", "full_attention"):
        mask = qmodel._build_layer_type_attention_mask(
            config, layer_type, torch.zeros(1, 6, 16), padding, positions.unsqueeze(0)
        )
        bidirectional = policy is True or policy == "all"
        expected = torch.ones(6, 6, dtype=torch.bool) if bidirectional else key <= query
        if layer_type == "sliding_attention":
            expected = expected & ((query - key).abs() <= 2 if bidirectional else query - key < 2)
        expected = expected & padding.bool()
        allowed = mask if mask.dtype == torch.bool else mask == 0
        assert torch.equal(allowed, expected[None, None])
