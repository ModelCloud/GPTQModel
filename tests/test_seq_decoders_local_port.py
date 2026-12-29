# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
import pytest
import torch
from transformers import AutoConfig, AutoModelForCausalLM

from gptqmodel.models.ports import seq_decoders


FAMILIES = ("bigbird_pegasus", "blenderbot", "blenderbot-small", "marian", "mbart", "mvp", "pegasus", "plbart", "trocr")


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("cross", [False, True])
def test_standalone_decoder_matches_weights_logits_and_cache(family, cross):
    spec = {"d_model": 32, "decoder_layers": 2, "decoder_attention_heads": 4, "encoder_attention_heads": 4,
                "vocab_size": 64, "decoder_ffn_dim": 64, "decoder_start_token_id": 2, "pad_token_id": 1, "max_position_embeddings": 32,
                "attn_implementation": "eager"}
    if family == "trocr" and cross:
        spec.update(use_learned_position_embeddings=False, cross_attention_hidden_size=24)
    source = AutoConfig.for_model(family, **spec)
    torch.manual_seed(22)
    ref = AutoModelForCausalLM.from_config(source).eval()
    config = getattr(seq_decoders, type(source).__name__)(**spec)
    actual = getattr(seq_decoders, type(ref).__name__)(config).eval()
    from gptqmodel_torch.checkpoint_keys import canonicalize_checkpoint_key

    actual.load_state_dict(
        {canonicalize_checkpoint_key(name): value for name, value in ref.state_dict().items()},
        strict=True,
    )
    ids = torch.tensor([[1, 3, 4, 6], [7, 6, 2, 9]])
    mask = ids.ne(1)
    extra = {"encoder_hidden_states": torch.randn(2, 4, spec.get("cross_attention_hidden_size", 32)),
             "encoder_attention_mask": torch.tensor([[0, 1, 1, 1], [1, 1, 1, 1]])} if cross else {}
    with torch.no_grad():
        a = ref(ids, attention_mask=mask, labels=ids, output_hidden_states=True, output_attentions=True, use_cache=True, **extra)
        b = actual(ids, attention_mask=mask, labels=ids, output_hidden_states=True, output_attentions=True, use_cache=True, **extra)
        torch.testing.assert_close(b.logits, a.logits)
        torch.testing.assert_close(b.loss, a.loss)
        for left, right in zip(b.hidden_states, a.hidden_states, strict=True):
            torch.testing.assert_close(left, right)
        selected = actual(ids, attention_mask=mask, labels=ids[mask], logits_to_keep=mask, use_cache=False, **extra)
        torch.testing.assert_close(selected.logits, a.logits[mask])
        torch.testing.assert_close(selected.loss, torch.nn.functional.cross_entropy(a.logits[mask], ids[mask]))
        mask = torch.cat([mask, mask[:, -1:]], dim=1)
        a = ref(ids[:, -1:], attention_mask=mask, cache=a.cache, use_cache=True, **extra)
        b = actual(ids[:, -1:], attention_mask=mask, cache=b.cache, use_cache=True, **extra)
        torch.testing.assert_close(b.logits, a.logits)


@pytest.mark.parametrize("family", FAMILIES + ("bart", "whisper"))
def test_encoder_decoder_checkpoint_rejected(family, tmp_path):
    from gptqmodel.models.definitions import seq_decoders as defs

    config = AutoConfig.for_model(family)
    name = type(config).__name__.removesuffix("Config")
    owner = getattr(defs, "WhisperDecoderQModel" if family == "whisper" else name + "QModel")
    config.architectures = [name + "ForConditionalGeneration"]
    config.save_pretrained(tmp_path)
    with pytest.raises(ValueError, match="standalone"):
        owner.loader.load_config(tmp_path)


@pytest.mark.parametrize("family", ("bigbird_pegasus", "blenderbot", "mbart", "pegasus", "mvp"))
@pytest.mark.parametrize("dtype", (torch.float32, torch.float16, torch.bfloat16))
@pytest.mark.parametrize("cross", [False, True])
def test_decoder_attention_scaling_order_matches_reference(family, dtype, cross):
    spec = {
        "d_model": 32,
        "decoder_layers": 2,
        "decoder_attention_heads": 4,
        "encoder_attention_heads": 4,
        "vocab_size": 64,
        "decoder_ffn_dim": 64,
        "decoder_start_token_id": 2,
        "pad_token_id": 1,
        "max_position_embeddings": 32,
        "attn_implementation": "eager",
    }
    source = AutoConfig.for_model(family, **spec)
    torch.manual_seed(22)
    ref = AutoModelForCausalLM.from_config(source).to(dtype=dtype).eval()
    config = getattr(seq_decoders, type(source).__name__)(**spec)
    actual = getattr(seq_decoders, type(ref).__name__)(config).to(dtype=dtype).eval()
    from gptqmodel_torch.checkpoint_keys import canonicalize_checkpoint_key

    actual.load_state_dict(
        {canonicalize_checkpoint_key(name): value for name, value in ref.state_dict().items()},
        strict=True,
    )
    ids = torch.tensor([[1, 3, 4, 6, 8, 5, 2, 7], [7, 6, 2, 9, 3, 4, 5, 8]])
    extra = (
        {
            "encoder_hidden_states": torch.randn(2, 4, 32, dtype=dtype),
            "encoder_attention_mask": torch.tensor([[0, 1, 1, 1], [1, 1, 1, 1]]),
        }
        if cross
        else {}
    )
    with torch.no_grad():
        a = ref(ids, use_cache=False, **extra).logits
        b = actual(ids, use_cache=False, **extra).logits
        if dtype in (torch.float16, torch.bfloat16):
            torch.testing.assert_close(b, a, atol=0, rtol=0)
        else:
            torch.testing.assert_close(b, a, atol=1e-6, rtol=1e-5)
