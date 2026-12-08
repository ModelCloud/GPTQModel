# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
import pytest
import torch
from transformers import ProphetNetConfig as OracleConfig
from transformers import ProphetNetForCausalLM as Oracle

from gptqmodel.models.ports.prophetnet import ProphetNetConfig, ProphetNetForCausalLM


@pytest.mark.parametrize("cross", [False, True])
@pytest.mark.parametrize("ngram", [1, 2, 3])
def test_content_and_future_streams(cross, ngram):
    spec = {"vocab_size": 64, "hidden_size": 32, "num_decoder_layers": 2, "num_decoder_attention_heads": 4,
            "decoder_ffn_dim": 64, "num_encoder_attention_heads": 4, "tie_word_embeddings": ngram != 1, "ngram": ngram, "add_cross_attention": cross}
    torch.manual_seed(401)
    ref = Oracle(OracleConfig(**spec)).eval()
    model = ProphetNetForCausalLM(ProphetNetConfig(**spec)).eval()
    model.load_state_dict(ref.state_dict(), strict=True)
    ids = torch.tensor([[3, 4, 7, 0], [9, 3, 8, 1]])
    extra = {"encoder_hidden_states": torch.randn(2, 3, 32),
             "encoder_attention_mask": torch.tensor([[1, 0, 0], [1, 1, 0]])} if cross else {}
    with torch.inference_mode():
        a = ref(ids, attention_mask=ids.ne(0).long(), output_attentions=True, output_hidden_states=True, labels=ids, use_cache=True, **extra)
        b = model(ids, attention_mask=ids.ne(0).long(), output_attentions=True, output_hidden_states=True, labels=ids, use_cache=True, **extra)
        torch.testing.assert_close(b.loss, a.loss)
        if ngram > 1:
            torch.testing.assert_close(b.logits_ngram, a.logits_ngram)
        for key in ("hidden_states", "hidden_states_ngram", "attentions", "ngram_attentions"):
            for v, w in zip(a[key], b[key], strict=True):
                torch.testing.assert_close(w, v, msg=lambda s: key+" "+s)
        torch.testing.assert_close(b.logits, a.logits)
        a = ref(ids[:, :1], cache=a.cache, use_cache=True, **extra)
        b = model(ids[:, :1], cache=b.cache, use_cache=True, **extra)
        torch.testing.assert_close(b.logits, a.logits)
