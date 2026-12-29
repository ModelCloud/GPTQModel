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


@pytest.mark.parametrize("family", ["bigbird_pegasus", "blenderbot", "mbart", "pegasus", "mvp"])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@torch.no_grad()
def test_half_precision_attention_scaling_matches_reference(family, dtype):
    spec = {"d_model": 32, "decoder_layers": 2, "decoder_attention_heads": 4, "encoder_attention_heads": 4,
            "vocab_size": 64, "decoder_ffn_dim": 64, "decoder_start_token_id": 2, "pad_token_id": 1,
            "max_position_embeddings": 64, "attn_implementation": "eager"}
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
    ids = torch.tensor([[1, 3, 4, 6] * 4, [7, 6, 2, 9] * 4])
    torch.testing.assert_close(actual(ids).logits, ref(ids).logits, atol=1e-6, rtol=1e-6)


@pytest.mark.parametrize("family", ["marian", "pegasus"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@torch.no_grad()
def test_sinusoidal_position_table_matches_reference(family, dtype):
    spec = {"d_model": 32, "decoder_layers": 1, "decoder_attention_heads": 4, "encoder_attention_heads": 4,
            "vocab_size": 64, "decoder_ffn_dim": 64, "decoder_start_token_id": 2, "pad_token_id": 1,
            "max_position_embeddings": 512, "attn_implementation": "eager"}
    source = AutoConfig.for_model(family, **spec)
    ref = AutoModelForCausalLM.from_config(source).to(dtype=dtype).eval()
    config = getattr(seq_decoders, type(source).__name__)(**spec)
    actual = getattr(seq_decoders, type(ref).__name__)(config).to(dtype=dtype).eval()

    torch.testing.assert_close(
        actual.model.decoder.embed_positions.weight,
        ref.model.decoder.embed_positions.weight,
        atol=0,
        rtol=0,
    )


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@torch.no_grad()
def test_trocr_attention_scaling_matches_reference(dtype):
    from transformers.models.trocr.modeling_trocr import TrOCRAttention as ReferenceAttention

    spec = {"d_model": 32, "decoder_layers": 1, "decoder_attention_heads": 4, "encoder_attention_heads": 4,
            "vocab_size": 64, "decoder_ffn_dim": 64, "decoder_start_token_id": 2, "pad_token_id": 1,
            "max_position_embeddings": 64, "attn_implementation": "eager",
            "use_learned_position_embeddings": False, "cross_attention_hidden_size": 24}
    source = AutoConfig.for_model("trocr", **spec)
    torch.manual_seed(11)
    reference = ReferenceAttention(source, embed_dim=32, num_heads=4, is_decoder=True, layer_idx=0)
    reference = reference.to(dtype=dtype).eval()
    config = seq_decoders.TrOCRConfig(**spec)
    local = seq_decoders.TrOCRForCausalLM(config).to(dtype=dtype).eval()
    attention = local.model.decoder.layers[0].self_attn
    attention.load_state_dict(
        {
            "q.weight": reference.q_proj.weight,
            "q.bias": reference.q_proj.bias,
            "k.weight": reference.k_proj.weight,
            "k.bias": reference.k_proj.bias,
            "v.weight": reference.v_proj.weight,
            "v.bias": reference.v_proj.bias,
            "out.weight": reference.out_proj.weight,
            "out.bias": reference.out_proj.bias,
        },
        strict=True,
    )

    hidden = torch.randn(2, 8, 32, dtype=dtype)
    expected, _ = reference(hidden)
    actual, _ = attention(hidden)
    torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-6)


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
