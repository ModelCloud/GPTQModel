# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
import pytest
import torch
from transformers import XLMConfig as OracleConfig
from transformers import XLMWithLMHeadModel as Oracle

from gptqmodel.models.ports.xlm_causal import XLMConfig, XLMWithLMHeadModel


@pytest.mark.parametrize("sinusoidal", [False, True])
def test_multilingual_causal_checkpoint(tmp_path, sinusoidal):
    spec = {
        "vocab_size": 64,
        "emb_dim": 32,
        "n_layers": 2,
        "n_heads": 4,
        "n_langs": 3,
        "causal": True,
        "max_position_embeddings": 48,
        "sinusoidal_embeddings": sinusoidal,
    }
    torch.manual_seed(178)
    ref = Oracle(OracleConfig(**spec)).eval()
    ref.save_pretrained(tmp_path)
    model, loading = XLMWithLMHeadModel.from_pretrained(tmp_path, output_loading_info=True)
    assert not loading["missing_keys"] and not loading["unexpected_keys"]
    inputs = torch.tensor([[3, 5, 7, 2], [2, 6, 9, 4]])
    langs = torch.tensor([[0, 1, 2, 1], [1, 2, 1, 2]])
    mask = inputs.ne(2).long()
    tokens = torch.full_like(langs, 1)
    with torch.inference_mode():
        a = ref(
            inputs,
            langs=langs,
            token_type_ids=tokens,
            attention_mask=mask,
            labels=inputs,
            output_hidden_states=True,
            output_attentions=True,
        )
        b = model(
            inputs,
            langs=langs,
            token_type_ids=tokens,
            attention_mask=mask,
            labels=inputs,
            output_hidden_states=True,
            output_attentions=True,
        )
        torch.testing.assert_close(b.logits, a.logits)
        torch.testing.assert_close(b.loss, a.loss)
        for name in ("hidden_states", "attentions"):
            for u, v in zip(b[name], a[name], strict=True):
                torch.testing.assert_close(u, v)
        altered = inputs.clone()
        altered[:, 2:] = 19
        c = model(altered, langs=langs, token_type_ids=tokens, attention_mask=mask)
        torch.testing.assert_close(c.logits[:, :2], b.logits[:, :2], rtol=0, atol=0)
        a = ref.generate(inputs[:, :2], max_new_tokens=3, do_sample=False)
        b = model.generate(inputs[:, :2], max_new_tokens=3, do_sample=False)
        assert torch.equal(a, b)


def test_bidirectional_checkpoint_rejected():
    with pytest.raises(ValueError, match="causal=true"):
        XLMWithLMHeadModel(XLMConfig(causal=False))


def test_adaptive_head_and_incremental_cache(tmp_path):
    from transformers.cache_utils import DynamicCache

    spec = {
        "vocab_size": 64,
        "emb_dim": 32,
        "n_layers": 2,
        "n_heads": 4,
        "causal": True,
        "asm": True,
        "asm_cutoffs": [8, 32],
        "asm_div_value": 2,
        "tie_word_embeddings": False,
    }
    ref = Oracle(OracleConfig(**spec)).eval()
    ref.save_pretrained(tmp_path)
    model = XLMWithLMHeadModel.from_pretrained(tmp_path)
    ids = torch.tensor([[3, 4, 5, 6], [7, 9, 11, 15]])
    left, right = DynamicCache(config=ref.config), DynamicCache(config=model.config)
    with torch.inference_mode():
        for t in (3, 4):
            source = ref.transformer(ids[:, :t], cache=left).last_hidden_state
            logits = ref.pred_layer.proj.log_prob(source.flatten(0, 1)).unflatten(0, source.shape[:2])
            actual = model(ids[:, :t], cache=right)
            torch.testing.assert_close(actual.logits, logits)
