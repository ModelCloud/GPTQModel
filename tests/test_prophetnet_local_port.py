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
    if ngram == 3:
        spec.update(num_buckets=5, relative_max_distance=4)
    torch.manual_seed(401)
    ref = Oracle(OracleConfig(**spec)).eval()
    model = ProphetNetForCausalLM(ProphetNetConfig(**spec)).eval()
    from gptqmodel_torch.checkpoint_keys import canonicalize_checkpoint_key

    model.load_state_dict(
        {canonicalize_checkpoint_key(key): value for key, value in ref.state_dict().items()},
        strict=True,
    )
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


def test_relative_position_config_round_trip():
    from gptqmodel_torch.dimensions import checkpoint_dimensions, model_dimensions
    from gptqmodel_torch.prophetnet_config import RelativePositionConfig

    group = RelativePositionConfig(buckets=15, max_distance=96)
    wire = {"model_type": "prophetnet", "num_buckets": 15, "relative_max_distance": 96}
    runtime = {"model_type": "prophetnet", "relative_position": group}
    assert model_dimensions(wire) == runtime
    assert model_dimensions({**runtime, "buckets": 15}) == runtime
    assert checkpoint_dimensions(runtime, source=wire) == wire
    typed = ProphetNetConfig(relative_position=group)
    assert typed.relative_position == group
    assert {key: typed.to_dict()[key] for key in wire} == wire
    typed.num_buckets = 21
    assert typed.relative_position.buckets == 21


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16], ids=["fp32", "fp16", "bf16"])
@pytest.mark.parametrize("eps", [0.0, 0.1])
@pytest.mark.parametrize("disable_ngram_loss", [False, True])
def test_loss_matches_reference_in_float32(dtype, eps, disable_ngram_loss):
    spec = {
        "vocab_size": 64,
        "hidden_size": 32,
        "num_decoder_layers": 2,
        "num_decoder_attention_heads": 4,
        "decoder_ffn_dim": 64,
        "num_encoder_attention_heads": 4,
        "tie_word_embeddings": False,
        "ngram": 2,
        "num_buckets": 5,
        "relative_max_distance": 4,
        "eps": eps,
        "disable_ngram_loss": disable_ngram_loss,
        "dropout": 0.0,
        "attention_dropout": 0.0,
        "activation_dropout": 0.0,
    }
    torch.manual_seed(401)
    ref = Oracle(OracleConfig(**spec)).to(dtype).eval()
    model = ProphetNetForCausalLM(ProphetNetConfig(**spec)).to(dtype).eval()
    from gptqmodel_torch.checkpoint_keys import canonicalize_checkpoint_key

    model.load_state_dict(
        {canonicalize_checkpoint_key(key): value for key, value in ref.state_dict().items()},
        strict=True,
    )
    ids = torch.tensor([[3, 4, 7, 0], [9, 3, 8, 1]])
    labels = ids.clone()
    labels[0, 3] = -100
    with torch.inference_mode():
        expected = ref(ids, attention_mask=ids.ne(0).long(), labels=labels)
        actual = model(ids, attention_mask=ids.ne(0).long(), labels=labels)
    assert expected.loss.dtype == torch.float32
    assert actual.loss.dtype == torch.float32
    torch.testing.assert_close(actual.loss, expected.loss, atol=0, rtol=0)
