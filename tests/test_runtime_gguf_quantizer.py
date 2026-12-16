# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Package-owned dense GGUF loading.

A dense GGUF checkpoint is read through ``internal_gguf`` and mapped onto the
port's canonical parameter names. The framework quantizer must not be needed
for the architectures the package name map covers (llama, qwen2, qwen3).
"""

from __future__ import annotations

import pytest
import torch

from gptqmodel import GPTQModel
from gptqmodel.models.ports.native.llama import configuration_llama, modeling_llama
from gptqmodel.models.ports.runtime.gguf_quantizer import (
    GgufConfig,
    GgufQuantizer,
    get_gguf_quantizer,
)


_LLAMA_GGUF_TENSORS = (
    ("token_embd.weight", "model.token_embedding.weight"),
    ("output_norm.weight", "model.norm.weight"),
    ("output.weight", "lm_head.weight"),
    ("blk.0.attn_norm.weight", "model.layers.0.input_layernorm.weight"),
    ("blk.0.ffn_norm.weight", "model.layers.0.post_attention_layernorm.weight"),
    ("blk.0.attn_q.weight", "model.layers.0.self_attn.q.weight"),
    ("blk.0.attn_k.weight", "model.layers.0.self_attn.k.weight"),
    ("blk.0.attn_v.weight", "model.layers.0.self_attn.v.weight"),
    ("blk.0.attn_output.weight", "model.layers.0.self_attn.out.weight"),
    ("blk.0.ffn_gate.weight", "model.layers.0.mlp.gate.weight"),
    ("blk.0.ffn_up.weight", "model.layers.0.mlp.up.weight"),
    ("blk.0.ffn_down.weight", "model.layers.0.mlp.down.weight"),
)


def _tiny_llama():
    torch.manual_seed(0)
    config = configuration_llama.LlamaConfig(
        vocab_size=32,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=2,
        head_dim=8,
        max_position_embeddings=64,
        rms_norm_eps=1e-5,
        tie_word_embeddings=False,
    )
    return config, modeling_llama.LlamaForCausalLM(config).eval()


def _write_tiny_llama_gguf(path, model):
    gguf = pytest.importorskip("gguf")
    writer = gguf.GGUFWriter(str(path), "llama")
    writer.add_context_length(64)
    writer.add_embedding_length(16)
    writer.add_block_count(1)
    writer.add_feed_forward_length(32)
    writer.add_head_count(2)
    writer.add_head_count_kv(2)
    writer.add_rope_dimension_count(8)
    writer.add_layer_norm_rms_eps(1e-5)
    writer.add_vocab_size(32)
    tokens = [chr(33 + index) for index in range(32)]
    writer.add_tokenizer_model("gpt2")
    writer.add_token_list(tokens)
    writer.add_token_merges([])
    writer.add_token_scores([0.0] * 32)
    writer.add_bos_token_id(0)
    writer.add_eos_token_id(1)

    state_dict = model.state_dict()
    for gguf_name, parameter_name in _LLAMA_GGUF_TENSORS:
        writer.add_tensor(gguf_name, state_dict[parameter_name].detach().numpy())
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    return path


def test_dense_gguf_load_matches_source_model(tmp_path):
    _, model = _tiny_llama()
    source_state = {key: value.detach().clone() for key, value in model.state_dict().items()}
    path = _write_tiny_llama_gguf(tmp_path / "tiny.gguf", model)

    loaded = GPTQModel.load(str(path), device="cpu", dtype=torch.float32)

    loaded_state = loaded.model.state_dict()
    assert set(loaded_state) == set(source_state)
    for name, expected in source_state.items():
        torch.testing.assert_close(loaded_state[name], expected, rtol=0.0, atol=0.0)

    ids = torch.tensor([[1, 2, 3]])
    with torch.inference_mode():
        expected_logits = model(ids).logits
        actual_logits = loaded.model(ids).logits
    torch.testing.assert_close(actual_logits, expected_logits, rtol=0.0, atol=0.0)

    quantization_config = loaded.model.config.quantization_config
    assert isinstance(quantization_config, GgufConfig)
    assert quantization_config.quant_method == "gguf"
    assert loaded.model.is_quantized is True


def test_gguf_auto_dtype_resolves_to_float32(tmp_path):
    config, model = _tiny_llama()
    path = _write_tiny_llama_gguf(tmp_path / "tiny.gguf", model)

    loaded = modeling_llama.LlamaForCausalLM.from_pretrained(
        str(path.parent), config=config, gguf_file="tiny.gguf", dtype="auto"
    )

    assert loaded.dtype == torch.float32


def test_get_gguf_quantizer_selects_package_quantizer(tmp_path):
    config, model = _tiny_llama()
    path = _write_tiny_llama_gguf(tmp_path / "tiny.gguf", model)

    quantizer, updated_config = get_gguf_quantizer(config, "tiny.gguf", str(path), weights_only=True)

    assert isinstance(quantizer, GgufQuantizer)
    assert quantizer.pre_quantized is True
    assert quantizer.supported is False
    assert isinstance(updated_config.quantization_config, GgufConfig)
    assert updated_config.quantization_config.gguf_file == "tiny.gguf"


def test_get_gguf_quantizer_rejects_conflicting_quantization_config(tmp_path):
    config, model = _tiny_llama()
    path = _write_tiny_llama_gguf(tmp_path / "tiny.gguf", model)
    config.quantization_config = {"quant_method": "gptq"}

    with pytest.raises(ValueError, match="cannot combine Quantization"):
        get_gguf_quantizer(config, "tiny.gguf", str(path), weights_only=True)
