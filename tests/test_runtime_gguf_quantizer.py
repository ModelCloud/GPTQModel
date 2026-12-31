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

from gptqmodel import DtypeConfig, GPTQModel, PlacementConfig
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
    load_gguf_state_dict,
)


_LLAMA_GGUF_TENSORS = (
    ("token_embd.weight", "model.token_embedding.weight"),
    ("output_norm.weight", "model.norm.weight"),
    ("output.weight", "lm_head.weight"),
    ("blk.0.attn_norm.weight", "model.layers.0.input_layernorm.weight"),
    ("blk.0.ffn_norm.weight", "model.layers.0.post_attn_layernorm.weight"),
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
    ("blk.0.post_attention_norm.weight", "model.layers.0.post_attn_layernorm.weight"),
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
            ("post_attention_norm.weight", "post_attn_layernorm.weight"),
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
            ("ffn_norm.weight", "post_attn_layernorm.weight"),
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
            ("ffn_norm.weight", "post_attn_layernorm.weight"),
            ("ffn_norm.bias", "post_attn_layernorm.bias"),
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


def _forward_permute_qk(weight: torch.Tensor, attn_heads: int) -> torch.Tensor:
    dim = weight.shape[0] // attn_heads // 2
    return weight.reshape(attn_heads, 2, dim, *weight.shape[1:]).transpose(1, 2).reshape(weight.shape).contiguous()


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
            tensor = _forward_permute_qk(tensor, attn_heads=2)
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
            tensor = _forward_permute_qk(tensor, attn_heads=2)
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


def _forward_bloom_qkv(tensor, attn_heads, hidden):
    if tensor.ndim == 2:
        reshaped = tensor.reshape(attn_heads, 3, hidden // attn_heads, hidden)
        return torch.cat((reshaped[:, 0], reshaped[:, 1], reshaped[:, 2]), dim=0).reshape(tensor.shape)
    reshaped = tensor.reshape(attn_heads, 3, hidden // attn_heads)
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
            "post_attn_layernorm": "ffn_norm",
            "mlp.up": "ffn_up",
            "mlp.down": "ffn_down",
        },
    )
    _write_gguf_tensors(
        writer,
        model,
        names,
        lambda name, tensor: (
            _forward_bloom_qkv(tensor, attn_heads=2, hidden=16) if ".attn_qkv." in name else tensor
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
            "post_attn_layernorm": "ffn_norm",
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
            "post_attn_layernorm": "ffn_norm",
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

    loaded = GPTQModel.load(str(path), placement=PlacementConfig(device="cpu"), dtypes=DtypeConfig(compute=torch.float32))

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
    loaded = GPTQModel.load(str(path), placement=PlacementConfig(device="cpu"), dtypes=DtypeConfig(compute=torch.float32))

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
    GPTQModel.load(str(path), placement=PlacementConfig(device="cpu"), dtypes=DtypeConfig(compute=torch.float32))


def test_gguf_auto_dtype_resolves_to_float32(tmp_path):
    config, model = _tiny_llama()
    path = _write_tiny_llama_gguf(tmp_path / "tiny.gguf", model)

    loaded = modeling_llama.LlamaForCausalLM.load(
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





# --- Package-owned GGUF coverage for MoE, hybrid and state-space families ---


def _write_gguf_state_file(path, architecture, tensors):
    gguf = pytest.importorskip("gguf")
    writer = gguf.GGUFWriter(str(path), architecture)
    for name, tensor in tensors.items():
        writer.add_tensor(name, tensor.detach().contiguous().numpy())
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    return path


def _assert_gguf_state_matches(model, architecture, tensors, tmp_path):
    path = _write_gguf_state_file(tmp_path / f"{architecture}.gguf", architecture, tensors)
    loaded = load_gguf_state_dict(str(path), model, architecture)
    expected = model.state_dict()
    assert set(loaded) == set(expected)
    for name, value in expected.items():
        assert loaded[name].shape == value.shape, name
        torch.testing.assert_close(loaded[name], value, rtol=0.0, atol=0.0)


def _to_tiled(tensor, key_heads, heads_per_key, head_dim=1, *, dim=0, offset=0):
    index = torch.arange(key_heads * heads_per_key * head_dim).reshape(
        key_heads, heads_per_key, head_dim
    ).transpose(0, 1).reshape(-1)
    inverse = torch.argsort(index)
    if dim == 0:
        if offset:
            return torch.cat((tensor[:offset], tensor[offset:].index_select(0, inverse)), dim=0)
        return tensor.index_select(0, inverse)
    return tensor.index_select(1, inverse)


def test_gguf_quantizer_has_no_framework_quantizer_fallback():
    import inspect

    from gptqmodel.models.ports.runtime import gguf_quantizer

    source = inspect.getsource(gguf_quantizer)
    assert "transformers.quantizers" not in source
    assert "_framework_gguf_quantizer" not in source


def test_get_gguf_quantizer_rejects_unsupported_architecture(tmp_path):
    from types import SimpleNamespace

    path = _write_gguf_state_file(tmp_path / "t5.gguf", "t5", {"token_embd.weight": torch.zeros(4, 4)})
    with pytest.raises(NotImplementedError, match="not supported by the package GGUF loader"):
        get_gguf_quantizer(SimpleNamespace(quantization_config=None), "t5.gguf", str(path), True)


def test_gguf_state_round_trips_qwen2_moe(tmp_path):
    torch.manual_seed(0)
    # --- qwen2_moe ---
    from gptqmodel.models.ports.native.qwen2_moe.configuration_qwen2_moe import Qwen2MoeConfig
    from gptqmodel.models.ports.native.qwen2_moe.modeling_qwen2_moe import Qwen2MoeForCausalLM
    cfg = Qwen2MoeConfig(vocab_size=32, hidden_size=16, intermediate_size=32, num_hidden_layers=1,
        num_attention_heads=2, num_key_value_heads=2, head_dim=8, moe_intermediate_size=8,
        shared_expert_intermediate_size=8, num_experts=2, num_experts_per_tok=1,
        max_position_embeddings=64, rms_norm_eps=1e-5, tie_word_embeddings=False)
    m = Qwen2MoeForCausalLM(cfg)
    sd = m.state_dict()
    L = "model.layers.0."
    half = sd[L+"mlp.experts.gate_up_proj"].shape[1] // 2
    t = {
        "token_embd.weight": sd["model.token_embedding.weight"],
        "output_norm.weight": sd["model.norm.weight"],
        "output.weight": sd["lm_head.weight"],
        "blk.0.attn_norm.weight": sd[L+"input_layernorm.weight"],
        "blk.0.ffn_norm.weight": sd[L+"post_attn_layernorm.weight"],
        "blk.0.attn_q.weight": sd[L+"self_attn.q.weight"], "blk.0.attn_q.bias": sd[L+"self_attn.q.bias"],
        "blk.0.attn_k.weight": sd[L+"self_attn.k.weight"], "blk.0.attn_k.bias": sd[L+"self_attn.k.bias"],
        "blk.0.attn_v.weight": sd[L+"self_attn.v.weight"], "blk.0.attn_v.bias": sd[L+"self_attn.v.bias"],
        "blk.0.attns_output.weight": sd[L+"self_attn.out.weight"],
    }
    # fix name
    t["blk.0.attn_output.weight"] = t.pop("blk.0.attns_output.weight")
    t["blk.0.ffn_gate_inp.weight"] = sd[L+"mlp.router.weight"]
    t["blk.0.ffn_gate_exps.weight"] = sd[L+"mlp.experts.gate_up_proj"][:, :half]
    t["blk.0.ffn_up_exps.weight"] = sd[L+"mlp.experts.gate_up_proj"][:, half:]
    t["blk.0.ffn_down_exps.weight"] = sd[L+"mlp.experts.down"]
    t["blk.0.ffn_gate_shexp.weight"] = sd[L+"mlp.shared_expert.gate.weight"]
    t["blk.0.ffn_up_shexp.weight"] = sd[L+"mlp.shared_expert.up.weight"]
    t["blk.0.ffn_down_shexp.weight"] = sd[L+"mlp.shared_expert.down.weight"]
    t["blk.0.ffn_gate_inp_shexp.weight"] = sd[L+"mlp.shared_expert_gate.weight"].squeeze(0)
    _assert_gguf_state_matches(m, "qwen2moe", t, tmp_path)


def test_gguf_state_round_trips_gpt_oss(tmp_path):
    torch.manual_seed(0)
    # --- gpt_oss ---
    from gptqmodel.models.ports.native.gpt_oss.configuration_gpt_oss import GptOssConfig
    from gptqmodel.models.ports.native.gpt_oss.modeling_gpt_oss import GptOssForCausalLM
    cfg = GptOssConfig(vocab_size=32, hidden_size=16, intermediate_size=8, num_hidden_layers=1,
        num_attention_heads=2, num_key_value_heads=2, head_dim=8, num_local_experts=2,
        num_experts_per_tok=1, max_position_embeddings=64, rms_norm_eps=1e-5, tie_word_embeddings=False)
    m = GptOssForCausalLM(cfg)
    sd = m.state_dict()
    t = {
        "token_embd.weight": sd["model.token_embedding.weight"],
        "output_norm.weight": sd["model.norm.weight"],
        "output.weight": sd["lm_head.weight"],
    }
    for k, v in sd.items():
        if not k.startswith("model.layers."):
            continue
        idx, _, tail = k[len("model.layers."):].partition(".")
        if tail in ("input_layernorm.weight",):
            t[f"blk.{idx}.attn_norm.weight"] = v
        elif tail == "post_attn_layernorm.weight":
            t[f"blk.{idx}.post_attention_norm.weight"] = v
        elif tail.startswith("self_attn."):
            leaf = tail[len("self_attn."):]
            if leaf == "sinks":
                t[f"blk.{idx}.attn_sinks.weight"] = v
            else:
                leaf2 = leaf.replace("out.", "output.")
                t[f"blk.{idx}.attn_{leaf2}"] = v
        elif tail.startswith("mlp.router."):
            t[f"blk.{idx}.ffn_gate_inp.{tail.split('.')[-1]}"] = v
        elif tail == "mlp.experts.gate_up_proj":
            t[f"blk.{idx}.ffn_gate_exps.weight"] = v[:, :, 0::2].transpose(-1, -2).contiguous()
            t[f"blk.{idx}.ffn_up_exps.weight"] = v[:, :, 1::2].transpose(-1, -2).contiguous()
        elif tail == "mlp.experts.gate_up_proj_bias":
            t[f"blk.{idx}_bad"] = v  # placeholder to be overwritten
            t[f"blk.{idx}_bad"] = v
        elif tail == "mlp.experts.down":
            t[f"blk.{0}.ffn_down_exps.weight"] = v.transpose(-1, -2).contiguous()
        elif tail == "mlp.experts.down_proj_bias":
            t[f"blk.{0}.ffn_down_exps.bias"] = v
    t.pop("blk.0_bad", None)
    # gate/up biases need separate GGUF tensors; fix explicitly from sd
    t["blk.0.ffn_gate_exps.bias"] = sd["model.layers.0.mlp.experts.gate_up_proj_bias"][:, 0::2].contiguous()
    t["blk.0.ffn_up_exps.bias"] = sd["model.layers.0.mlp.experts.gate_up_proj_bias"][:, 1::2].contiguous()
    _assert_gguf_state_matches(m, "gpt-oss", t, tmp_path)


def test_gguf_state_round_trips_lfm2(tmp_path):
    torch.manual_seed(0)
    # ---------------- LFM2 ----------------
    from gptqmodel.models.ports.native.lfm2.configuration_lfm2 import Lfm2Config
    from gptqmodel.models.ports.native.lfm2.modeling_lfm2 import Lfm2ForCausalLM
    cfg = Lfm2Config(vocab_size=32, hidden_size=16, intermediate_size=32, num_hidden_layers=2,
        num_attention_heads=2, num_key_value_heads=2, head_dim=8, layer_types=["conv", "full_attention"],
        max_position_embeddings=64, norm_eps=1e-5, conv_L_cache=3, tie_word_embeddings=False)
    m = Lfm2ForCausalLM(cfg)
    sd = m.state_dict()
    t = {"token_embd.weight": sd["model.token_embedding.weight"],
         "token_embd_norm.weight": sd["model.embedding_norm.weight"],
         "output.weight": sd["lm_head.weight"]}
    for k, v in sd.items():
        if not k.startswith("model.layers."): continue
        idx, _, tail = k[len("model.layers."):].partition(".")
        if tail == "operator_norm.weight": t[f"blk.{idx}.attn_norm.weight"] = v
        elif tail == "ffn_norm.weight": t[f"blk.{idx}.ffn_norm.weight"] = v
        elif tail.startswith("self_attn."):
            leaf = tail[len("self_attn."):].replace("out.", "output.")
            t[f"blk.{idx}.attn_{leaf}"] = v
        elif tail.startswith("conv."):
            leaf = tail[len("conv."):]
            if leaf == "conv.weight":
                t[f"blk.{idx}.shortconv.conv.weight"] = v.squeeze(1)
            elif leaf in ("in_proj.weight", "out_proj.weight"):
                t[f"blk.{idx}.shortconv.{leaf}"] = v
        elif tail.startswith("mlp."):
            t[f"blk.{idx}.{tail.replace('mlp.gate','ffn_gate').replace('mlp.up','ffn_up').replace('mlp.down','ffn_down')}"] = v
    _assert_gguf_state_matches(m, "lfm2", t, tmp_path)


def test_gguf_state_round_trips_mamba(tmp_path):
    torch.manual_seed(0)
    # ---------------- Mamba ----------------
    from gptqmodel.models.ports.mamba_ssm import MambaConfig, MambaForCausalLM
    cfg = MambaConfig(vocab_size=32, hidden_size=16, num_hidden_layers=1, state_size=4, expand=2,
        conv_kernel=4, layer_norm_epsilon=1e-5, time_step_rank=2, intermediate_size=32,
        max_position_embeddings=64, tie_word_embeddings=False)
    m = MambaForCausalLM(cfg)
    sd = m.state_dict()
    t = {"token_embd.weight": sd["backbone.embeddings.weight"],
         "output_norm.weight": sd["backbone.final_layernorm.weight"],
         "output.weight": sd["lm_head.weight"]}
    for k, v in sd.items():
        if not k.startswith("backbone.layers."): continue
        idx, _, tail = k[len("backbone.layers."):].partition(".")
        if tail == "norm.weight": t[f"blk.{idx}.attn_norm.weight"] = v
        elif tail == "mixer.D": t[f"blk.{idx}.ssm_d"] = v
        elif tail == "mixer.A_log": t[f"blk.{idx}.ssm_a"] = -torch.exp(v)
        elif tail == "mixer.in_proj.weight": t[f"blk.{idx}.ssm_in.weight"] = v
        elif tail == "mixer.out_proj.weight": t[f"blk.{idx}.ssm_out.weight"] = v
        elif tail == "mixer.x_proj.weight": t[f"blk.{idx}.ssm_x.weight"] = v
        elif tail == "mixer.dt_proj.weight": t[f"blk.{idx}.ssm_dt.weight"] = v
        elif tail == "mixer.dt_proj.bias": t[f"blk.{0}.ssm_dt.bias"] = v
        elif tail == "mixer.conv1d.weight": t["blk.0.ssm_conv1d.weight"] = v.squeeze(1)
        elif tail == "mixer.conv1d.bias": t["blk.0.ssm_conv1d.bias"] = v
    _assert_gguf_state_matches(m, "mamba", t, tmp_path)


def test_gguf_state_round_trips_nemotron(tmp_path):
    torch.manual_seed(0)
    # ---------------- Nemotron ----------------
    from gptqmodel.models.ports.decoder_variants.configuration import NemotronConfig
    from gptqmodel.models.ports.decoder_variants.modeling import NemotronForCausalLM
    cfg = NemotronConfig(vocab_size=32, hidden_size=16, intermediate_size=32, num_hidden_layers=1,
        num_attention_heads=2, num_key_value_heads=2, head_dim=8, max_position_embeddings=64,
        norm_eps=1e-5, tie_word_embeddings=False)
    m = NemotronForCausalLM(cfg)
    sd = m.state_dict()
    t = {"token_embd.weight": sd["model.token_embedding.weight"],
         "output_norm.weight": sd["model.norm.weight"] + 1,
         "output_norm.bias": sd["model.norm.bias"],
         "output.weight": sd["lm_head.weight"]}
    for k, v in sd.items():
        if not k.startswith("model.layers."): continue
        idx, _, tail = k[len("model.layers."):].partition(".")
        if tail == "input_layernorm.weight": t[f"blk.{0}.attn_norm.weight"] = v + 1
        elif tail == "input_layernorm.bias": t[f"blk.{0}.attn_norm.bias"] = v
        elif tail in ("post_attn_layernorm.weight",): t["blk.0.ffn_norm.weight"] = v + 1
        elif tail == "post_attn_layernorm.bias": t["blk.0.ffn_norm.bias"] = v
        elif tail.startswith("self_attn."):
            leaf = tail[len("self_attn."):].replace("out.", "output.")
            t[f"blk.0.attn_{leaf}"] = v
        elif tail.startswith("mlp."):
            t[f"blk.0.{tail.replace('mlp.up','ffn_up').replace('mlp.down','ffn_down')}"] = v
    _assert_gguf_state_matches(m, "nemotron", t, tmp_path)


def test_gguf_state_round_trips_deci(tmp_path):
    torch.manual_seed(0)
    # ---------------- Deci ----------------
    from gptqmodel.models.ports.decilm.configuration_decilm import DeciLMConfig
    from gptqmodel.models.ports.decilm.modeling_decilm import DeciLMForCausalLM
    cfg = DeciLMConfig(vocab_size=32, hidden_size=16, intermediate_size=32, num_hidden_layers=2,
        num_attention_heads=2, num_key_value_heads=2, num_key_value_heads_per_layer=[2, 1],
        max_position_embeddings=64, rms_norm_eps=1e-5, tie_word_embeddings=False)
    m = DeciLMForCausalLM(cfg)
    sd = m.state_dict()
    def qk_fwd(w, head_count):
        dim = w.shape[0] // head_count // 2
        return w.reshape(head_count, 2, dim, *w.shape[1:]).swapaxes(1, 2).reshape(w.shape).contiguous()
    t = {"token_embd.weight": sd["model.token_embedding.weight"],
         "output_norm.weight": sd["model.norm.weight"],
         "output.weight": sd["lm_head.weight"]}
    for k, v in sd.items():
        if not k.startswith("model.layers."): continue
        idx, _, tail = k[len("model.layers."):].partition(".")
        if tail == "input_layernorm.weight": t[f"blk.{0}.attn_norm.weight"] = v
        elif tail in ("post_attn_layernorm.weight",): t["blk.0.ffn_norm.weight"] = v
        elif tail.startswith("self_attn."):
            leaf = tail[len("self_attn."):].replace("out.", "output.")
            if leaf in ("q.weight", "q.bias"):
                v = qk_fwd(v, 2)
            elif leaf in ("k.weight", "k.bias"):
                n_kv = [2, 1][int(idx)]
                v = qk_fwd(v, n_kv)
            t[f"blk.{idx}_attn_{leaf}"] = v
        elif tail.startswith("mlp."):
            t[f"blk.{idx}_{tail}"] = v
    # rebuild with layer prefixes properly
    t2 = {}
    for k, v in sd.items():
        if k == "model.token_embedding.weight": t2["token_embd.weight"] = v
        elif k == "model.norm.weight": t2["output_norm.weight"] = v
        elif k == "lm_head.weight": t2["output.weight"] = v
        elif k.startswith("model.layers."):
            idx, _, tail = k[len("model.layers."):].partition(".")
            if tail == "input_layernorm.weight": t2[f"blk.{idx}.attn_norm.weight"] = v
            elif tail == "post_attn_layernorm.weight": t2[f"blk.{idx}.ffn_norm.weight"] = v
            elif tail.startswith("self_attn."):
                leaf = tail[len("self_attn."):].replace("out.", "output.")
                if leaf in ("q.weight", "q.bias"): v = qk_fwd(v, 2)
                elif leaf in ("k.weight", "k.bias"): v = qk_fwd(v, [2, 1][int(idx)])
                t2[f"blk.{idx}.attn_{leaf}"] = v
            elif tail.startswith("mlp."):
                t2[f"blk.{idx}.{tail.replace('mlp.gate','ffn_gate').replace('mlp.up','ffn_up').replace('mlp.down','ffn_down')}"] = v
    _assert_gguf_state_matches(model=m, architecture="deci", tensors=t2, tmp_path=tmp_path)


def test_gguf_state_round_trips_qwen3_5(tmp_path):
    torch.manual_seed(0)
    from gptqmodel.models.ports.native.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig
    from gptqmodel.models.ports.native.qwen3_5.modeling_qwen3_5 import Qwen3_5ForCausalLM
    cfg = Qwen3_5TextConfig(vocab_size=32, hidden_size=16, intermediate_size=32, num_hidden_layers=2,
        num_attention_heads=2, num_key_value_heads=2, head_dim=8, linear_conv_kernel_dim=4,
        linear_key_head_dim=8, linear_value_head_dim=8, linear_num_key_heads=2, linear_num_value_heads=4,
        layer_types=["linear_attention", "full_attention"], max_position_embeddings=64,
        rms_norm_eps=1e-5, tie_word_embeddings=False)
    m = Qwen3_5ForCausalLM(cfg)
    sd = m.state_dict()
    K = cfg.linear_num_key_heads
    V = cfg.linear_num_value_heads
    H = V // K
    KD = cfg.linear_key_head_dim
    VD = cfg.linear_value_head_dim
    qk_rows = 2 * KD * K
    t = {"token_embd.weight": sd["model.token_embedding.weight"],
         "output_norm.weight": sd["model.norm.weight"] + 1,
         "output.weight": sd["lm_head.weight"]}
    for k, v in sd.items():
        if not k.startswith("model.layers."): continue
        idx, _, tail = k[len("model.layers."):].partition(".")
        p = f"blk.{idx}."
        if tail == "input_layernorm.weight": t[p+"attn_norm.weight"] = v + 1
        elif tail == "post_attn_layernorm.weight": t[p+"post_attention_norm.weight"] = v + 1
        elif tail == "self_attn.q_norm.weight": t[p+"attn_q_norm.weight"] = v + 1
        elif tail == "self_attn.k_norm.weight": t[p+"attn_k_norm.weight"] = v + 1
        elif tail.startswith("self_attn."):
            leaf = tail[len("self_attn."):].replace("out.", "output.")
            t[p+f"attn_{leaf}"] = v
        elif k.endswith("linear_attn.A_log"):
            t[p+"ssm_a"] = _to_tiled(-torch.exp(v), K, H, 1)
        elif k.endswith("linear_attn.dt_bias"):
            t[p+"ssm_dt.bias"] = _to_tiled(v, K, H, 1)
        elif k.endswith("linear_attn.in_proj_a.weight"):
            t[p+"ssm_alpha.weight"] = _to_tiled(v, 2, H, 1)
        elif k.endswith("linear_attn.in_proj_b.weight"):
            t[p+"ssm_beta.weight"] = _to_tiled(v, 2, H, 1)
        elif k.endswith("linear_attn.in_proj_z.weight"):
            t[p+"attn_gate.weight"] = _to_tiled(v[:, :], K, H, VD)
        elif k.endswith("linear_attn.in_proj_qkv.weight"):
            t[p+"attn_qkv.weight"] = _to_tiled(v[:, :], K, H, VD, offset=qk_rows)
        elif k.endswith("linear_attn.conv1d.weight"):
            t[p+"ssm_conv1d.weight"] = _to_tiled(v.squeeze(1), K, H, VD, offset=qk_rows)
        elif k.endswith(".norm.weight") and "linear_attn" in k:
            t[p+"ssm_norm.weight"] = v
        elif k.endswith(".out_proj.weight") and "linear_attn" in k:
            t[p+"ssm_out.weight"] = _to_tiled(v[:, :], K, H, VD, dim=1)
        elif tail.startswith("mlp."):
            rest = tail[len("mlp."):]
            t[p+f"ffn_{rest}"] = v
    _assert_gguf_state_matches(model=m, architecture="qwen3_5", tensors=t, tmp_path=tmp_path)


def test_gguf_state_round_trips_qwen3_5_moe(tmp_path):
    torch.manual_seed(0)
    from gptqmodel.models.ports.native.qwen3_5_moe.configuration_qwen3_5_moe import Qwen3_5MoeTextConfig
    from gptqmodel.models.ports.native.qwen3_5_moe.modeling_qwen3_5_moe import Qwen3_5MoeForCausalLM
    cfg = Qwen3_5MoeTextConfig(vocab_size=32, hidden_size=16, intermediate_size=32, num_hidden_layers=2,
        num_attention_heads=2, num_key_value_heads=2, head_dim=8, linear_conv_kernel_dim=4,
        linear_key_head_dim=8, linear_value_head_dim=8, linear_num_key_heads=2, linear_num_value_heads=4,
        moe_intermediate_size=8, shared_expert_intermediate_size=8, num_experts=2, num_experts_per_tok=1,
        layer_types=["linear_attention", "full_attention"], max_position_embeddings=64,
        rms_norm_eps=1e-5, tie_word_embeddings=False)
    m = Qwen3_5MoeForCausalLM(cfg)
    sd = m.state_dict()
    K = cfg.linear_num_key_heads
    V = cfg.linear_num_value_heads
    H = V // K
    KD = cfg.linear_key_head_dim
    VD = cfg.linear_value_head_dim
    qk_rows = 2 * KD * K
    t = {"token_embd.weight": sd["model.token_embedding.weight"],
         "output_norm.weight": sd["model.norm.weight"] + 1,
         "output.weight": sd["lm_head.weight"]}
    for k, v in sd.items():
        if not k.startswith("model.layers."): continue
        idx, _, tail = k[len("model.layers."):].partition(".")
        p = f"blk.{idx}."
        if tail == "input_layernorm.weight": t[p+"attn_norm.weight"] = v + 1
        elif tail == "post_attn_layernorm.weight": t[p+"post_attention_norm.weight"] = v + 1
        elif tail == "self_attn.q_norm.weight": t[p+"attn_q_norm.weight"] = v + 1
        elif tail == "self_attn.k_norm.weight": t[p+"attn_k_norm.weight"] = v + 1
        elif tail.startswith("self_attn."):
            leaf = tail[len("self_attn."):].replace("out.", "output.")
            t[p+f"attn_{leaf}"] = v
        elif tail == "linear_attn.A_log": t[p+"ssm_a"] = _to_tiled(-torch.exp(v), K, H, 1)
        elif tail == "linear_attn.dt_bias": t[p+"ssm_dt.bias"] = _to_tiled(v, K, H, 1)
        elif tail == "linear_attn.in_proj_a.weight": t[p+"ssm_alpha.weight"] = _to_tiled(v, K, H, 1)
        elif tail == "linear_attn.in_proj_b.weight": t[p+"ssm_beta.weight"] = _to_tiled(v, K, H, 1)
        elif tail == "linear_attn.in_proj_z.weight": t[p+"attn_gate.weight"] = _to_tiled(v, K, H, VD)
        elif tail == "linear_attn.in_proj_qkv.weight": t[p+"attn_qkv.weight"] = _to_tiled(v, K, H, VD, offset=qk_rows)
        elif tail == "linear_attn.conv1d.weight": t[p+"ssm_conv1d.weight"] = _to_tiled(v.squeeze(1), K, H, VD, offset=qk_rows)
        elif tail == "linear_attn.norm.weight": t[p+"ssm_norm.weight"] = v
        elif tail == "linear_attn.out_proj.weight": t[p+"ssm_out.weight"] = _to_tiled(v, K, H, VD, dim=1)
        elif tail == "mlp.router.weight": t[p+"ffn_gate_inp.weight"] = v
        elif tail == "mlp.experts.gate_up_proj":
            half = v.shape[1] // 2
            t[p+"ffn_gate_exps.weight"] = v[:, :half]
            t[p+"ffn_up_exps.weight"] = v[:, half:]
        elif tail == "mlp.experts.down": t[p+"ffn_down_exps.weight"] = v
        elif tail == "mlp.shared_expert.gate.weight": t[p+"ffn_gate_shexp.weight"] = v
        elif tail == "mlp.shared_expert.up.weight": t[p+"ffn_up_shexp.weight"] = v
        elif tail == "mlp.shared_expert.down.weight": t[p+"ffn_down_shexp.weight"] = v
        elif tail == "mlp.shared_expert_gate.weight": t[p+"ffn_gate_inp_shexp.weight"] = v.squeeze(0)
    _assert_gguf_state_matches(model=m, architecture="qwen3_5_moe", tensors=t, tmp_path=tmp_path)
