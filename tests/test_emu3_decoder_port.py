# SPDX-License-Identifier: Apache-2.0
import pytest
import torch
import transformers

from gptqmodel.models.ports.emu3 import Emu3ForCausalLM, Emu3TextConfig


@pytest.mark.parametrize("training", [False, True])
def test_reference_decoder_with_padding_cache_and_residual_dropout(training):
    params = {"hidden_size": 32, "num_hidden_layers": 2, "num_attention_heads": 4, "num_key_value_heads": 2,
                  "intermediate_size": 64, "vocab_size": 64, "bos_token_id": 1, "eos_token_id": 2, "pad_token_id": 0,
                  "attention_dropout": 0.15, "attn_implementation": "eager"}
    reference = transformers.Emu3ForCausalLM(transformers.Emu3TextConfig(**params)).train(training)
    local = Emu3ForCausalLM(Emu3TextConfig(**params)).train(training)
    local.load_state_dict(reference.state_dict(), strict=True)
    tokens = torch.tensor([[1, 7, 8, 2], [0, 1, 3, 4]])
    results = []
    for model in (local, reference):
        torch.manual_seed(217)
        result = model(tokens, attention_mask=tokens.ne(0), use_cache=True)
        tail = model(tokens[:, :1], cache=result.cache, use_cache=True)
        results.append((result.logits, tail.logits))
    for actual, expected in zip(*results):
        torch.testing.assert_close(actual, expected)


@pytest.mark.parametrize("payload", [
    {"model_type": "emu3"},
    {"architectures": ["Emu3ForConditionalGeneration"]},
    {"text_config": {}, "vq_config": {}},
])
def test_composite_emu3_checkpoint_never_selects_standalone_decoder(tmp_path, payload):
    import json

    (tmp_path / "config.json").write_text(json.dumps(payload))
    with pytest.raises(ValueError, match="standalone"):
        Emu3TextConfig.from_pretrained(tmp_path)
