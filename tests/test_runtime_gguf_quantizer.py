# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Package-owned dense GGUF loading.

A dense GGUF checkpoint is read through ``internal_gguf`` and mapped onto the
port's canonical parameter names. The framework quantizer must not be needed
for the architectures the package name map covers (bloom, falcon, gemma2,
gemma3, gpt2, llama, mistral, phi3, qwen2, qwen3, stablelm, starcoder2).
"""

from __future__ import annotations

import pytest
import torch

from gptqmodel import GPTQModel
from gptqmodel.models.ports.native.bloom import configuration_bloom, modeling_bloom
from gptqmodel.models.ports.native.falcon import configuration_falcon, modeling_falcon
from gptqmodel.models.ports.native.gemma2 import configuration_gemma2, modeling_gemma2
from gptqmodel.models.ports.native.gemma3 import configuration_gemma3, modeling_gemma3
from gptqmodel.models.ports.native.gpt2 import configuration_gpt2, modeling_gpt2
from gptqmodel.models.ports.native.llama import configuration_llama, modeling_llama
from gptqmodel.models.ports.native.mistral import configuration_mistral, modeling_mistral
from gptqmodel.models.ports.native.phi3 import configuration_phi3, modeling_phi3
from gptqmodel.models.ports.native.stablelm import configuration_stablelm, modeling_stablelm
from gptqmodel.models.ports.native.starcoder2 import configuration_starcoder2, modeling_starcoder2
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

_GEMMA2_GGUF_TENSORS = (
    ("token_embd.weight", "model.token_embedding.weight"),
    ("output_norm.weight", "model.norm.weight"),
    ("output.weight", "lm_head.weight"),
    ("blk.0.attn_norm.weight", "model.layers.0.input_layernorm.weight"),
    ("blk.0.post_attention_norm.weight", "model.layers.0.post_attention_layernorm.weight"),
    ("blk.0.ffn_norm.weight", "model.layers.0.pre_feedforward_layernorm.weight"),
    ("blk.0.post_ffw_norm.weight", "model.layers.0.post_feedforward_layernorm.weight"),
    ("blk.0.attn_q.weight", "model.layers.0.self_attn.q.weight"),
    ("blk.0.attn_k.weight", "model.layers.0.self_attn.k.weight"),
    ("blk.0.attn_v.weight", "model.layers.0.self_attn.v.weight"),
    ("blk.0.attn_output.weight", "model.layers.0.self_attn.out.weight"),
    ("blk.0.ffn_gate.weight", "model.layers.0.mlp.gate.weight"),
    ("blk.0.ffn_up.weight", "model.layers.0.mlp.up.weight"),
    ("blk.0.ffn_down.weight", "model.layers.0.mlp.down.weight"),
)


def _layer_tensors(prefix, layer, components):
    return tuple(
        (f"blk.{layer}.{gguf_name}", f"{prefix}.{layer}.{canonical_name}")
        for gguf_name, canonical_name in components
    )


_GEMMA3_GGUF_TENSORS = (
    ("token_embd.weight", "model.token_embedding.weight"),
    ("output_norm.weight", "model.norm.weight"),
    ("output.weight", "lm_head.weight"),
    *_layer_tensors(
        "model.layers",
        0,
        (
            ("attn_norm.weight", "input_layernorm.weight"),
            ("post_attention_norm.weight", "post_attention_layernorm.weight"),
            ("ffn_norm.weight", "pre_feedforward_layernorm.weight"),
            ("post_ffw_norm.weight", "post_feedforward_layernorm.weight"),
            ("attn_q.weight", "self_attn.q.weight"),
            ("attn_k.weight", "self_attn.k.weight"),
            ("attn_v.weight", "self_attn.v.weight"),
            ("attn_output.weight", "self_attn.out.weight"),
            ("attn_q_norm.weight", "self_attn.q_norm.weight"),
            ("attn_k_norm.weight", "self_attn.k_norm.weight"),
            ("ffn_gate.weight", "mlp.gate.weight"),
            ("ffn_up.weight", "mlp.up.weight"),
            ("ffn_down.weight", "mlp.down.weight"),
        ),
    ),
)

_PHI3_GGUF_TENSORS = (
    ("token_embd.weight", "model.token_embedding.weight"),
    ("output_norm.weight", "model.norm.weight"),
    ("output.weight", "lm_head.weight"),
    *_layer_tensors(
        "model.layers",
        0,
        (
            ("attn_norm.weight", "input_layernorm.weight"),
            ("ffn_norm.weight", "post_attention_layernorm.weight"),
            ("attn_qkv.weight", "self_attn.fused_qkv.weight"),
            ("attn_output.weight", "self_attn.out.weight"),
            ("ffn_up.weight", "mlp.gate_up_proj.weight"),
            ("ffn_down.weight", "mlp.down.weight"),
        ),
    ),
)

_GPT2_GGUF_TENSORS = (
    ("token_embd.weight", "transformer.token_embedding.weight"),
    ("position_embd.weight", "transformer.wpe.weight"),
    ("output_norm.weight", "transformer.final_layernorm.weight"),
    ("output_norm.bias", "transformer.final_layernorm.bias"),
    ("output.weight", "lm_head.weight"),
    *_layer_tensors(
        "transformer.h",
        0,
        (
            ("attn_norm.weight", "input_layernorm.weight"),
            ("attn_norm.bias", "input_layernorm.bias"),
            ("attn_qkv.weight", "self_attn.fused_qkv.weight"),
            ("attn_qkv.bias", "self_attn.fused_qkv.bias"),
            ("attn_output.weight", "self_attn.out.weight"),
            ("attn_output.bias", "self_attn.out.bias"),
            ("ffn_norm.weight", "post_attention_layernorm.weight"),
            ("ffn_norm.bias", "post_attention_layernorm.bias"),
            ("ffn_up.weight", "mlp.up.weight"),
            ("ffn_up.bias", "mlp.up.bias"),
            ("ffn_down.weight", "mlp.down.weight"),
            ("ffn_down.bias", "mlp.down.bias"),
        ),
    ),
)


def _gguf_tensor_names(state_dict, direct, layer_prefix, layer_out_prefix, suffixes):
    names = {}
    for name in state_dict:
        base, extension = name.rsplit(".", 1)
        if base in direct:
            names[f"{direct[base]}.{extension}"] = name
        elif base.startswith(layer_prefix):
            mapped = suffixes.get(base[len(layer_prefix):])
            if mapped is not None:
                names[f"{layer_out_prefix}{mapped}.{extension}"] = name
    return names


def _tiny_bloom():
    torch.manual_seed(0)
    config = configuration_bloom.BloomConfig(
        vocab_size=32,
        hidden_size=16,
        n_layer=1,
        n_head=2,
        layer_norm_epsilon=1e-5,
        bos_token_id=0,
        eos_token_id=1,
        tie_word_embeddings=False,
    )
    return config, modeling_bloom.BloomForCausalLM(config).eval()


def _tiny_falcon():
    torch.manual_seed(0)
    config = configuration_falcon.FalconConfig(
        vocab_size=32,
        hidden_size=16,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_kv_heads=1,
        ffn_hidden_size=32,
        layer_norm_epsilon=1e-5,
        bos_token_id=0,
        eos_token_id=1,
        tie_word_embeddings=False,
    )
    return config, modeling_falcon.FalconForCausalLM(config).eval()


def _tiny_falcon_new_decoder():
    torch.manual_seed(0)
    config = configuration_falcon.FalconConfig(
        vocab_size=32,
        hidden_size=16,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_kv_heads=2,
        ffn_hidden_size=32,
        new_decoder_architecture=True,
        layer_norm_epsilon=1e-5,
        bos_token_id=0,
        eos_token_id=1,
        tie_word_embeddings=False,
    )
    return config, modeling_falcon.FalconForCausalLM(config).eval()


def _tiny_stablelm():
    torch.manual_seed(0)
    config = configuration_stablelm.StableLmConfig(
        vocab_size=32,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=2,
        layer_norm_eps=1e-5,
        bos_token_id=0,
        eos_token_id=1,
        tie_word_embeddings=False,
    )
    return config, modeling_stablelm.StableLmForCausalLM(config).eval()


def _tiny_stablelm_parallel():
    torch.manual_seed(0)
    config = configuration_stablelm.StableLmConfig(
        vocab_size=32,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=2,
        layer_norm_eps=1e-5,
        use_qkv_bias=True,
        use_parallel_residual=True,
        bos_token_id=0,
        eos_token_id=1,
        tie_word_embeddings=False,
    )
    return config, modeling_stablelm.StableLmForCausalLM(config).eval()


def _tiny_starcoder2():
    torch.manual_seed(0)
    config = configuration_starcoder2.Starcoder2Config(
        vocab_size=32,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=2,
        head_dim=8,
        norm_epsilon=1e-5,
        bos_token_id=0,
        eos_token_id=1,
        tie_word_embeddings=False,
    )
    return config, modeling_starcoder2.Starcoder2ForCausalLM(config).eval()


def _tiny_starcoder2_no_bias():
    torch.manual_seed(0)
    config = configuration_starcoder2.Starcoder2Config(
        vocab_size=32,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=2,
        head_dim=8,
        norm_epsilon=1e-5,
        use_bias=False,
        bos_token_id=0,
        eos_token_id=1,
        tie_word_embeddings=False,
    )
    return config, modeling_starcoder2.Starcoder2ForCausalLM(config).eval()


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


def _tiny_mistral():
    torch.manual_seed(0)
    config = configuration_mistral.MistralConfig(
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
    return config, modeling_mistral.MistralForCausalLM(config).eval()


def _tiny_gemma2():
    torch.manual_seed(0)
    config = configuration_gemma2.Gemma2Config(
        vocab_size=32,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=2,
        head_dim=8,
        max_position_embeddings=64,
        rms_norm_eps=1e-5,
        sliding_window=32,
        tie_word_embeddings=False,
    )
    model = modeling_gemma2.Gemma2ForCausalLM(config).eval()
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            if name.endswith("norm.weight"):
                parameter.normal_(mean=0.0, std=0.1)
    return config, model


def _tiny_phi3():
    torch.manual_seed(0)
    config = configuration_phi3.Phi3Config(
        vocab_size=32,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=2,
        head_dim=8,
        max_position_embeddings=64,
        rms_norm_eps=1e-5,
        bos_token_id=0,
        eos_token_id=1,
        pad_token_id=0,
        tie_word_embeddings=False,
    )
    return config, modeling_phi3.Phi3ForCausalLM(config).eval()


def _tiny_gpt2():
    torch.manual_seed(0)
    config = configuration_gpt2.GPT2Config(
        vocab_size=32,
        n_positions=64,
        n_embd=16,
        n_layer=1,
        n_head=2,
        n_inner=32,
        layer_norm_epsilon=1e-5,
        bos_token_id=0,
        eos_token_id=1,
        tie_word_embeddings=False,
    )
    return config, modeling_gpt2.GPT2LMHeadModel(config).eval()


def _tiny_gemma3():
    torch.manual_seed(0)
    config = configuration_gemma3.Gemma3TextConfig(
        vocab_size=32,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=2,
        head_dim=8,
        max_position_embeddings=64,
        rms_norm_eps=1e-5,
        sliding_window=32,
        bos_token_id=0,
        eos_token_id=1,
        pad_token_id=0,
        tie_word_embeddings=False,
    )
    model = modeling_gemma3.Gemma3ForCausalLM(config).eval()
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            if name.endswith("norm.weight"):
                parameter.normal_(mean=0.0, std=0.1)
    return config, model


def _forward_permute_qk(weight: torch.Tensor, num_heads: int) -> torch.Tensor:
    dim = weight.shape[0] // num_heads // 2
    return weight.reshape(num_heads, 2, dim, *weight.shape[1:]).transpose(1, 2).reshape(weight.shape).contiguous()


def _add_tokenizer_metadata(writer):
    tokens = [chr(33 + index) for index in range(32)]
    writer.add_tokenizer_model("gpt2")
    writer.add_token_list(tokens)
    writer.add_token_merges([])
    writer.add_token_scores([0.0] * 32)
    writer.add_bos_token_id(0)
    writer.add_eos_token_id(1)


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
    _add_tokenizer_metadata(writer)

    state_dict = model.state_dict()
    for gguf_name, parameter_name in _LLAMA_GGUF_TENSORS:
        tensor = state_dict[parameter_name].detach()
        if gguf_name in {"blk.0.attn_q.weight", "blk.0.attn_k.weight"}:
            tensor = _forward_permute_qk(tensor, num_heads=2)
        writer.add_tensor(gguf_name, tensor.numpy())
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    return path


def _write_tiny_mistral_gguf(path, model, *, architecture="mistral", name=None):
    gguf = pytest.importorskip("gguf")
    writer = gguf.GGUFWriter(str(path), architecture)
    if name is not None:
        writer.add_name(name)
    writer.add_context_length(64)
    writer.add_embedding_length(16)
    writer.add_block_count(1)
    writer.add_feed_forward_length(32)
    writer.add_head_count(2)
    writer.add_head_count_kv(2)
    writer.add_rope_dimension_count(8)
    writer.add_layer_norm_rms_eps(1e-5)
    writer.add_vocab_size(32)
    _add_tokenizer_metadata(writer)

    state_dict = model.state_dict()
    for gguf_name, parameter_name in _LLAMA_GGUF_TENSORS:
        tensor = state_dict[parameter_name].detach()
        if gguf_name in {"blk.0.attn_q.weight", "blk.0.attn_k.weight"}:
            tensor = _forward_permute_qk(tensor, num_heads=2)
        writer.add_tensor(gguf_name, tensor.numpy())
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    return path


def _write_tiny_gemma2_gguf(path, model):
    gguf = pytest.importorskip("gguf")
    writer = gguf.GGUFWriter(str(path), "gemma2")
    writer.add_context_length(64)
    writer.add_embedding_length(16)
    writer.add_block_count(1)
    writer.add_feed_forward_length(32)
    writer.add_head_count(2)
    writer.add_head_count_kv(2)
    writer.add_key_length(8)
    writer.add_layer_norm_rms_eps(1e-5)
    writer.add_sliding_window(32)
    writer.add_vocab_size(32)
    _add_tokenizer_metadata(writer)

    state_dict = model.state_dict()
    for gguf_name, parameter_name in _GEMMA2_GGUF_TENSORS:
        tensor = state_dict[parameter_name].detach()
        if "norm.weight" in gguf_name:
            tensor = tensor + 1.0
        writer.add_tensor(gguf_name, tensor.numpy())
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    return path


def _write_tiny_phi3_gguf(path, model):
    gguf = pytest.importorskip("gguf")
    writer = gguf.GGUFWriter(str(path), "phi3")
    writer.add_context_length(64)
    writer.add_embedding_length(16)
    writer.add_block_count(1)
    writer.add_feed_forward_length(32)
    writer.add_head_count(2)
    writer.add_head_count_kv(2)
    writer.add_layer_norm_rms_eps(1e-5)
    writer.add_vocab_size(32)
    _add_tokenizer_metadata(writer)
    writer.add_uint32("tokenizer.ggml.padding_token_id", 0)

    state_dict = model.state_dict()
    for gguf_name, parameter_name in _PHI3_GGUF_TENSORS:
        writer.add_tensor(gguf_name, state_dict[parameter_name].detach().numpy())
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    return path


def _write_tiny_gpt2_gguf(path, model):
    gguf = pytest.importorskip("gguf")
    writer = gguf.GGUFWriter(str(path), "gpt2")
    writer.add_context_length(64)
    writer.add_embedding_length(16)
    writer.add_block_count(1)
    writer.add_feed_forward_length(32)
    writer.add_head_count(2)
    writer.add_layer_norm_eps(1e-5)
    writer.add_vocab_size(32)
    _add_tokenizer_metadata(writer)

    state_dict = model.state_dict()
    for gguf_name, parameter_name in _GPT2_GGUF_TENSORS:
        tensor = state_dict[parameter_name].detach()
        if gguf_name.endswith(
            (".attn_qkv.weight", ".attn_output.weight", ".ffn_up.weight", ".ffn_down.weight")
        ):
            tensor = tensor.t().contiguous()
        writer.add_tensor(gguf_name, tensor.numpy())
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    return path


def _write_tiny_gemma3_gguf(path, model):
    gguf = pytest.importorskip("gguf")
    writer = gguf.GGUFWriter(str(path), "gemma3")
    writer.add_context_length(64)
    writer.add_embedding_length(16)
    writer.add_block_count(1)
    writer.add_feed_forward_length(32)
    writer.add_head_count(2)
    writer.add_head_count_kv(2)
    writer.add_key_length(8)
    writer.add_layer_norm_rms_eps(1e-5)
    writer.add_sliding_window(32)
    writer.add_vocab_size(32)
    _add_tokenizer_metadata(writer)
    writer.add_uint32("tokenizer.ggml.padding_token_id", 0)

    state_dict = model.state_dict()
    for gguf_name, parameter_name in _GEMMA3_GGUF_TENSORS:
        tensor = state_dict[parameter_name].detach()
        if "norm.weight" in gguf_name:
            tensor = tensor + 1.0
        writer.add_tensor(gguf_name, tensor.numpy())
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    return path


def _forward_bloom_qkv(tensor, num_heads, hidden):
    if tensor.ndim == 2:
        reshaped = tensor.reshape(num_heads, 3, hidden // num_heads, hidden)
        return torch.cat((reshaped[:, 0], reshaped[:, 1], reshaped[:, 2]), dim=0).reshape(tensor.shape)
    reshaped = tensor.reshape(num_heads, 3, hidden // num_heads)
    return torch.cat((reshaped[:, 0], reshaped[:, 1], reshaped[:, 2]), dim=0).reshape(tensor.shape)


def _write_gguf_tensors(writer, model, names, transform=None):
    state_dict = model.state_dict()
    for gguf_name, parameter_name in names.items():
        tensor = state_dict[parameter_name].detach()
        if transform is not None:
            tensor = transform(gguf_name, tensor)
        writer.add_tensor(gguf_name, tensor.numpy())
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()


def _write_tiny_bloom_gguf(path, model):
    gguf = pytest.importorskip("gguf")
    writer = gguf.GGUFWriter(str(path), "bloom")
    writer.add_embedding_length(16)
    writer.add_block_count(1)
    writer.add_head_count(2)
    writer.add_layer_norm_eps(1e-5)
    writer.add_vocab_size(32)
    _add_tokenizer_metadata(writer)
    names = _gguf_tensor_names(
        model.state_dict(),
        direct={
            "transformer.token_embedding": "token_embd",
            "transformer.token_embedding_layernorm": "token_embd_norm",
            "transformer.final_layernorm": "output_norm",
            "lm_head": "output",
        },
        layer_prefix="transformer.h.0.",
        layer_out_prefix="blk.0.",
        suffixes={
            "input_layernorm": "attn_norm",
            "self_attn.fused_qkv": "attn_qkv",
            "self_attn.out": "attn_output",
            "post_attention_layernorm": "ffn_norm",
            "mlp.up": "ffn_up",
            "mlp.down": "ffn_down",
        },
    )
    _write_gguf_tensors(
        writer,
        model,
        names,
        lambda name, tensor: (
            _forward_bloom_qkv(tensor, num_heads=2, hidden=16) if ".attn_qkv." in name else tensor
        ),
    )
    return path


def _write_tiny_falcon_gguf(path, model):
    gguf = pytest.importorskip("gguf")
    config = model.config
    writer = gguf.GGUFWriter(str(path), "falcon")
    writer.add_context_length(64)
    writer.add_embedding_length(16)
    writer.add_block_count(1)
    writer.add_feed_forward_length(config.ffn_hidden_size)
    writer.add_head_count(config.num_attention_heads)
    writer.add_head_count_kv(config.num_kv_heads)
    writer.add_layer_norm_rms_eps(config.layer_norm_epsilon)
    writer.add_rope_freq_base(config.rope_parameters.get("rope_theta", 10000.0))
    writer.add_vocab_size(32)
    _add_tokenizer_metadata(writer)
    names = _gguf_tensor_names(
        model.state_dict(),
        direct={
            "transformer.token_embedding": "token_embd",
            "transformer.final_layernorm": "output_norm",
            "lm_head": "output",
        },
        layer_prefix="transformer.h.0.",
        layer_out_prefix="blk.0.",
        suffixes={
            "input_layernorm": "attn_norm",
            "ln_attn": "attn_norm_2",
            "ln_mlp": "attn_norm",
            "self_attn.fused_qkv": "attn_qkv",
            "self_attn.out": "attn_output",
            "mlp.up": "ffn_up",
            "mlp.down": "ffn_down",
        },
    )
    _write_gguf_tensors(writer, model, names)
    return path


def _write_tiny_stablelm_gguf(path, model):
    gguf = pytest.importorskip("gguf")
    writer = gguf.GGUFWriter(str(path), "stablelm")
    writer.add_context_length(64)
    writer.add_embedding_length(16)
    writer.add_block_count(1)
    writer.add_feed_forward_length(32)
    writer.add_head_count(2)
    writer.add_head_count_kv(2)
    writer.add_layer_norm_eps(1e-5)
    writer.add_vocab_size(32)
    _add_tokenizer_metadata(writer)
    names = _gguf_tensor_names(
        model.state_dict(),
        direct={
            "model.token_embedding": "token_embd",
            "model.norm": "output_norm",
            "lm_head": "output",
        },
        layer_prefix="model.layers.0.",
        layer_out_prefix="blk.0.",
        suffixes={
            "input_layernorm": "attn_norm",
            "post_attention_layernorm": "ffn_norm",
            "self_attn.q": "attn_q",
            "self_attn.k": "attn_k",
            "self_attn.v": "attn_v",
            "self_attn.out": "attn_output",
            "mlp.gate": "ffn_gate",
            "mlp.up": "ffn_up",
            "mlp.down": "ffn_down",
        },
    )
    _write_gguf_tensors(writer, model, names)
    return path


def _write_tiny_starcoder2_gguf(path, model):
    gguf = pytest.importorskip("gguf")
    writer = gguf.GGUFWriter(str(path), "starcoder2")
    writer.add_context_length(64)
    writer.add_embedding_length(16)
    writer.add_block_count(1)
    writer.add_feed_forward_length(32)
    writer.add_head_count(2)
    writer.add_head_count_kv(2)
    writer.add_layer_norm_eps(1e-5)
    writer.add_vocab_size(32)
    _add_tokenizer_metadata(writer)
    names = _gguf_tensor_names(
        model.state_dict(),
        direct={
            "model.token_embedding": "token_embd",
            "model.norm": "output_norm",
            "lm_head": "output",
        },
        layer_prefix="model.layers.0.",
        layer_out_prefix="blk.0.",
        suffixes={
            "input_layernorm": "attn_norm",
            "post_attention_layernorm": "ffn_norm",
            "self_attn.q": "attn_q",
            "self_attn.k": "attn_k",
            "self_attn.v": "attn_v",
            "self_attn.out": "attn_output",
            "mlp.up": "ffn_up",
            "mlp.down": "ffn_down",
        },
    )
    _write_gguf_tensors(writer, model, names)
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


def _assert_dense_gguf_matches_source(model, path, *, rtol=0.0, atol=0.0):
    source_state = {key: value.detach().clone() for key, value in model.state_dict().items()}
    loaded = GPTQModel.load(str(path), device="cpu", dtype=torch.float32)

    loaded_state = loaded.model.state_dict()
    assert set(loaded_state) == set(source_state)
    for name, expected in source_state.items():
        torch.testing.assert_close(loaded_state[name], expected, rtol=rtol, atol=atol)

    ids = torch.tensor([[1, 2, 3]])
    with torch.inference_mode():
        expected_logits = model(ids).logits
        actual_logits = loaded.model(ids).logits
    torch.testing.assert_close(actual_logits, expected_logits, rtol=rtol, atol=atol)
    return loaded


def test_dense_gguf_mistral_round_trip(tmp_path):
    config, model = _tiny_mistral()
    path = _write_tiny_mistral_gguf(tmp_path / "mistral.gguf", model)

    quantizer, _ = get_gguf_quantizer(config, "mistral.gguf", str(path), weights_only=True)
    assert isinstance(quantizer, GgufQuantizer)
    loaded = _assert_dense_gguf_matches_source(model, path)
    assert isinstance(loaded.model.config.quantization_config, GgufConfig)


def test_dense_gguf_llama_architecture_named_mistral_uses_mistral_config(tmp_path):
    _, model = _tiny_mistral()
    path = _write_tiny_mistral_gguf(
        tmp_path / "llama-named-mistral.gguf",
        model,
        architecture="llama",
        name="Tiny Mistral",
    )

    loaded = _assert_dense_gguf_matches_source(model, path)
    assert loaded.model.config.model_type == "mistral"


def test_dense_gguf_gemma2_round_trip(tmp_path):
    config, model = _tiny_gemma2()
    path = _write_tiny_gemma2_gguf(tmp_path / "gemma2.gguf", model)

    quantizer, _ = get_gguf_quantizer(config, "gemma2.gguf", str(path), weights_only=True)
    assert isinstance(quantizer, GgufQuantizer)
    loaded = _assert_dense_gguf_matches_source(model, path, rtol=1e-6, atol=1e-6)
    assert isinstance(loaded.model.config.quantization_config, GgufConfig)


def test_dense_gguf_phi3_round_trip(tmp_path):
    config, model = _tiny_phi3()
    path = _write_tiny_phi3_gguf(tmp_path / "phi3.gguf", model)

    quantizer, _ = get_gguf_quantizer(config, "phi3.gguf", str(path), weights_only=True)
    assert isinstance(quantizer, GgufQuantizer)
    loaded = _assert_dense_gguf_matches_source(model, path)
    assert loaded.model.config.model_type == "phi3"
    assert loaded.model.config.num_key_value_heads == 2
    assert isinstance(loaded.model.config.quantization_config, GgufConfig)


def test_dense_gguf_gpt2_round_trip(tmp_path):
    config, model = _tiny_gpt2()
    path = _write_tiny_gpt2_gguf(tmp_path / "gpt2.gguf", model)

    quantizer, _ = get_gguf_quantizer(config, "gpt2.gguf", str(path), weights_only=True)
    assert isinstance(quantizer, GgufQuantizer)
    loaded = _assert_dense_gguf_matches_source(model, path)
    assert loaded.model.config.model_type == "gpt2"
    assert loaded.model.config.n_inner == 32
    assert loaded.model.config.n_positions == 64
    assert isinstance(loaded.model.config.quantization_config, GgufConfig)


def test_dense_gguf_gemma3_round_trip(tmp_path):
    config, model = _tiny_gemma3()
    path = _write_tiny_gemma3_gguf(tmp_path / "gemma3.gguf", model)

    quantizer, _ = get_gguf_quantizer(config, "gemma3.gguf", str(path), weights_only=True)
    assert isinstance(quantizer, GgufQuantizer)
    loaded = _assert_dense_gguf_matches_source(model, path, rtol=1e-6, atol=1e-6)
    assert loaded.model.config.model_type == "gemma3_text"
    assert loaded.model.config.head_dim == 8
    assert loaded.model.config.sliding_window == 32
    assert isinstance(loaded.model.config.quantization_config, GgufConfig)


def test_dense_gguf_bloom_round_trip(tmp_path):
    config, model = _tiny_bloom()
    path = _write_tiny_bloom_gguf(tmp_path / "bloom.gguf", model)

    quantizer, _ = get_gguf_quantizer(config, "bloom.gguf", str(path), weights_only=True)
    assert isinstance(quantizer, GgufQuantizer)
    loaded = _assert_dense_gguf_matches_source(model, path)
    assert loaded.model.config.model_type == "bloom"
    assert loaded.model.config.n_layer == 1
    assert loaded.model.config.n_head == 2
    assert isinstance(loaded.model.config.quantization_config, GgufConfig)


def test_dense_gguf_falcon_round_trip(tmp_path):
    config, model = _tiny_falcon()
    path = _write_tiny_falcon_gguf(tmp_path / "falcon.gguf", model)

    quantizer, _ = get_gguf_quantizer(config, "falcon.gguf", str(path), weights_only=True)
    assert isinstance(quantizer, GgufQuantizer)
    loaded = _assert_dense_gguf_matches_source(model, path)
    assert loaded.model.config.model_type == "falcon"
    assert loaded.model.config.ffn_hidden_size == 32
    assert loaded.model.config.num_kv_heads == 1
    assert loaded.model.config.rope_parameters["rope_theta"] == 10000.0
    assert isinstance(loaded.model.config.quantization_config, GgufConfig)


def test_dense_gguf_falcon_new_decoder_architecture(tmp_path):
    config, model = _tiny_falcon_new_decoder()
    path = _write_tiny_falcon_gguf(tmp_path / "falcon-new.gguf", model)

    quantizer, _ = get_gguf_quantizer(config, "falcon-new.gguf", str(path), weights_only=True)
    assert isinstance(quantizer, GgufQuantizer)
    loaded = _assert_dense_gguf_matches_source(model, path)
    assert loaded.model.config.new_decoder_architecture is True
    assert loaded.model.config.num_key_value_heads == 2


def test_dense_gguf_stablelm_round_trip(tmp_path):
    config, model = _tiny_stablelm()
    path = _write_tiny_stablelm_gguf(tmp_path / "stablelm.gguf", model)

    quantizer, _ = get_gguf_quantizer(config, "stablelm.gguf", str(path), weights_only=True)
    assert isinstance(quantizer, GgufQuantizer)
    loaded = _assert_dense_gguf_matches_source(model, path)
    assert loaded.model.config.model_type == "stablelm"
    assert loaded.model.config.use_qkv_bias is False
    assert loaded.model.config.use_parallel_residual is False
    assert loaded.model.config.layer_norm_eps == pytest.approx(1e-5)
    assert isinstance(loaded.model.config.quantization_config, GgufConfig)


def test_dense_gguf_stablelm_parallel_qkv_bias(tmp_path):
    config, model = _tiny_stablelm_parallel()
    path = _write_tiny_stablelm_gguf(tmp_path / "stablelm-parallel.gguf", model)

    loaded = _assert_dense_gguf_matches_source(model, path)
    assert loaded.model.config.use_qkv_bias is True
    assert loaded.model.config.use_parallel_residual is True


def test_dense_gguf_starcoder2_round_trip(tmp_path):
    config, model = _tiny_starcoder2()
    path = _write_tiny_starcoder2_gguf(tmp_path / "starcoder2.gguf", model)

    quantizer, _ = get_gguf_quantizer(config, "starcoder2.gguf", str(path), weights_only=True)
    assert isinstance(quantizer, GgufQuantizer)
    loaded = _assert_dense_gguf_matches_source(model, path)
    assert loaded.model.config.model_type == "starcoder2"
    assert loaded.model.config.norm_epsilon == pytest.approx(1e-5)
    assert loaded.model.config.use_bias is True
    assert isinstance(loaded.model.config.quantization_config, GgufConfig)


def test_dense_gguf_starcoder2_without_bias(tmp_path):
    config, model = _tiny_starcoder2_no_bias()
    path = _write_tiny_starcoder2_gguf(tmp_path / "starcoder2-no-bias.gguf", model)

    loaded = _assert_dense_gguf_matches_source(model, path)
    assert loaded.model.config.use_bias is False


@pytest.mark.parametrize(
    ("builder", "writer"),
    (
        (_tiny_bloom, _write_tiny_bloom_gguf),
        (_tiny_falcon, _write_tiny_falcon_gguf),
        (_tiny_stablelm, _write_tiny_stablelm_gguf),
        (_tiny_starcoder2, _write_tiny_starcoder2_gguf),
    ),
)
def test_dense_gguf_load_uses_package_config_reader(tmp_path, monkeypatch, builder, writer):
    import transformers.modeling_gguf_pytorch_utils as framework_gguf

    def reject_framework_reader(*_args, **_kwargs):
        raise AssertionError("dense GGUF config must be read by the package reader")

    monkeypatch.setattr(framework_gguf, "load_gguf_checkpoint", reject_framework_reader)
    _, model = builder()
    path = writer(tmp_path / "tiny.gguf", model)
    GPTQModel.load(str(path), device="cpu", dtype=torch.float32)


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
