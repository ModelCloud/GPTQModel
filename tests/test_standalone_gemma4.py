# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Shared-KV Gemma 4 production comparison with a live late-joining request."""


import pytest
import torch

from tests.test_standalone_llama import _worker, compare_decoding


@pytest.fixture(scope="module", params=["gemma4_text", "gemma4_unified_text"])
def checkpoint(request, tmp_path_factory):
    from transformers import Gemma4ForCausalLM, Gemma4TextConfig, Gemma4UnifiedForCausalLM, Gemma4UnifiedTextConfig

    from tests.test_llama_local_port import save_tokenizer

    root = tmp_path_factory.mktemp(request.param)
    unified = request.param == "gemma4_unified_text"
    cls, cfg = (
        (Gemma4UnifiedForCausalLM, Gemma4UnifiedTextConfig) if unified else (Gemma4ForCausalLM, Gemma4TextConfig)
    )
    config = cfg(
        hidden_size=64,
        vocab_size=96,
        intermediate_size=96,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        global_head_dim=32,
        num_global_key_value_heads=1,
        attention_k_eq_v=True,
        layer_types=["sliding_attention", "full_attention"] * 2,
        num_kv_shared_layers=2,
        use_double_wide_mlp=True,
        sliding_window=5,
        tie_word_embeddings=False,
        final_logit_softcapping=1.5,
        **({} if unified else {"hidden_size_per_layer_input": 32, "vocab_size_per_layer_input": 96}),
    )
    torch.manual_seed(248)
    # Keep stored scales in FP16 to match the FP16 activation dtype. Mixed
    # precision decode selection is covered separately.
    model = cls(config).half().eval()
    with torch.no_grad():
        for i, layer in enumerate(model.model.layers):
            layer.layer_scalar.fill_(0.97 + i / 100)
    model.save_pretrained(root / "source", max_shard_size="128KB")
    save_tokenizer(root / "source")
    _worker("convert" if not unified else "convert_gptq_v2", root / "source", "cpu", root / "packed")
    return root


@pytest.mark.parametrize(
    "device",
    ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA"))],
)
def test_production_and_interleaved_paged_decode(checkpoint, tmp_path, device):
    compare_decoding(checkpoint / "packed", tmp_path, device, atol=0.0025, rtol=0.004)


def load_packed_projections_into_reference(reference, model):
    attention_names = {"q": "q_proj", "k": "k_proj", "v": "v_proj", "out": "o_proj"}
    mlp_names = {"gate": "gate_proj", "up": "up_proj", "down": "down_proj"}
    for name, projection in model.named_modules():
        if not hasattr(projection, "qweight"):
            continue
        parent, _, leaf = name.rpartition(".")
        if parent.endswith(".self_attn"):
            leaf = attention_names.get(leaf, leaf)
        elif parent.endswith(".mlp"):
            leaf = mlp_names.get(leaf, leaf)
        reference.get_submodule(f"{parent}.{leaf}" if parent else leaf).weight.copy_(
            projection(torch.eye(projection.in_features)).T
        )


@torch.inference_mode()
def test_dense_oracle_and_shared_cache_ownership(checkpoint):
    from transformers import AutoModelForCausalLM

    from gptqmodel_torch import load_checkpoint

    reference = AutoModelForCausalLM.from_pretrained(
        checkpoint / "source", dtype=torch.float32, attn_implementation="eager"
    ).eval()
    model = load_checkpoint(checkpoint / "packed", dtype=torch.float32)
    load_packed_projections_into_reference(reference, model)
    ids = torch.tensor([[4, 7, 3, 1, 6, 1, 8]])
    ref = reference(ids, use_cache=False).logits
    out = model(ids, use_cache=True)
    torch.testing.assert_close(out.logits, ref, atol=6e-6, rtol=3e-5)
    assert set(out.cache.layers) == {0, 1}
    torch.testing.assert_close(model(inputs_embeds=model.embed(ids)).logits, ref, atol=6e-6, rtol=3e-5)
    if model.ple_width:
        from gptqmodel.models.ports.native.gemma4.modeling_gemma4 import Gemma4ForCausalLM

        native = Gemma4ForCausalLM.load(checkpoint / "source", dtype=torch.float32).eval()
        native_embeds = native.get_input_embeddings()(ids)
        torch.testing.assert_close(
            native(inputs_embeds=native_embeds).logits, native(input_ids=ids).logits, atol=0, rtol=0
        )
        embeds = model.embed(ids)
        terms = reference.model.get_per_layer_inputs(ids)
        replacement = embeds + 0.125
        expected = reference(inputs_embeds=replacement, per_layer_inputs=terms, use_cache=False).logits
        actual = model(inputs_embeds=replacement, per_layer_inputs=terms).logits
        torch.testing.assert_close(actual, expected, atol=6e-6, rtol=3e-5)
