# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Qwen4 dense and routed text decoders with compressed indexed attention."""

from types import SimpleNamespace

import torch
from torch import nn

from .compressed_cache import update_dense_compressed_states
from .llama import _MLP, packed_group_size, packed_linear
from .mixtral import normalize_expert_index
from .outputs import DecoderOutput
from .qwen2_moe import _SharedExpertMLP
from .qwen4_metadata import _MOE_ARCHITECTURES, normalize_qwen4_text_config
from .qwen4_ops import Qwen4ExpTextGatedDeltaNet, Qwen4ExpTextGatedResidual, Qwen4Indexer
from .qwen4_ple import TorchPLELayer, normalize_ple_index, recover_embedding_ids
from .qwen_hybrid import _Attention, _HybridCache, _QwenHybridDecoder


class _DenseCache(_HybridCache):
    def __init__(self):
        super().__init__()
        self.tails = {}
        self.centers = {}

    def get_compression_tail(self, layer_idx):
        return self.tails.get(layer_idx)

    def update_compressed_states(self, states, layer_idx, counts, length, *, group_size, tail, groups):
        self.tails[layer_idx] = tail
        history = update_dense_compressed_states(self.centers.get(layer_idx), states, counts, length, group_size)
        self.centers[layer_idx] = history
        return history


class _Layer(nn.Module):
    def __init__(self, config, options, index, group):
        super().__init__()
        self.attn_hyper_connection = Qwen4ExpTextGatedResidual(options)
        self.mlp_hyper_connection = Qwen4ExpTextGatedResidual(options)
        if config["model_type"] in _MOE_ARCHITECTURES:
            expert = dict(
                config, intermediate_size=options.moe_intermediate_size, num_local_experts=options.num_experts
            )
            self.mlp = _SharedExpertMLP(
                expert, group, renormalize=config["norm_topk_prob"], stable_routing=False
            )
        else:
            self.mlp = _MLP(config, group)
        ple = config["ple_layer_ids"]
        self.ple = TorchPLELayer(options, index, ple.index(index + 1)) if index + 1 in ple else None
        self.linear = options.layer_types[index] == "linear_attention"
        if self.linear:

            def projection(name, inputs, outputs):
                if name in {"in_proj_b", "in_proj_a"}:
                    return nn.Linear(inputs, outputs, bias=False)
                return packed_linear(config, inputs, outputs, group, False)

            self.linear_attn = Qwen4ExpTextGatedDeltaNet(options, index, projection_factory=projection)
        else:
            self.self_attn = _Attention(config, index, group)
            self.self_attn.indexer = Qwen4Indexer(options, index)

    def forward(self, x, phases, valid, recurrent_mask, cache, input_ids):
        if self.ple is not None:
            x = x + self.ple(x, input_ids, cache, conv_mask=recurrent_mask)
        normalized, streams, gains = self.attn_hyper_connection(x)
        if self.linear:
            update = self.linear_attn(normalized, attention_mask=recurrent_mask, cache=cache)
        else:
            mask = self.self_attn.indexer(normalized, (phases[0][:, 0], phases[1][:, 0]), valid, cache)
            update = self.self_attn(normalized, phases, mask, cache)
        x = streams + (gains.unsqueeze(-1) * update.unsqueeze(-2)).flatten(-2)
        normalized, streams, gains = self.mlp_hyper_connection(x)
        return streams + (gains.unsqueeze(-1) * self.mlp(normalized).unsqueeze(-2)).flatten(-2)


class StandaloneQwen4(_QwenHybridDecoder):
    def __init__(self, config):
        super().__init__()
        config, self.rotary_dim, self.sections, theta = normalize_qwen4_text_config(config)
        self.rotary = {"type": "default", "theta": theta}
        self.config = config
        options = SimpleNamespace(**config)
        self.model = nn.Module()
        self.model.embed_tokens = nn.Embedding(options.vocab_size, options.hidden_size)
        group = packed_group_size(config)
        self.model.layers = nn.ModuleList(_Layer(config, options, i, group) for i in range(options.num_hidden_layers))
        self.model.hyper_connection_mixer = Qwen4ExpTextGatedResidual(options, use_combine=False)
        self.lm_head = nn.Linear(options.hidden_size, options.vocab_size, bias=False)
        if config["tie_word_embeddings"]:
            self.lm_head.weight = self.model.embed_tokens.weight
        self.eval()

    def normalize_checkpoint_index(self, index):
        if self.config["model_type"] not in _MOE_ARCHITECTURES:
            return index
        index = normalize_expert_index(
            index,
            self.config["num_experts"],
            self.config["hidden_size"],
            self.config["moe_intermediate_size"],
            self.config["model_type"],
        )

        return normalize_ple_index(
            index, self.config["ple_layer_ids"], self, split_parts=self.config.get("split_ngram_parts")
        )

    def forward(
        self,
        input_ids=None,
        position_ids=None,
        attention_mask=None,
        cache=None,
        use_cache=False,
        *,
        inputs_embeds=None,
        ple_input_ids=None,
    ):
        if (input_ids is None) == (inputs_embeds is None):
            raise ValueError("Supply exactly one of input_ids and inputs_embeds")
        x = self.get_input_embeddings()(input_ids) if inputs_embeds is None else inputs_embeds
        if x.ndim != 3 or not x.size(1) or x.size(-1) != self.config["hidden_size"]:
            raise ValueError("Expected nonempty [batch, sequence, hidden] embeddings")
        if use_cache and cache is None:
            cache = _DenseCache()
        seen = cache.get_seq_length() if cache is not None else 0
        batch, length = x.shape[:2]
        end = seen + length
        if position_ids is None:
            position_ids = torch.arange(seen, end, device=x.device)[None]
        elif position_ids.ndim == 3 and position_ids.size(0) == 1:
            position_ids = position_ids[0]
        elif position_ids.ndim == 3 and position_ids.size(0) in (3, 4):
            position_ids = position_ids[-3:]
        elif position_ids.ndim != 2:
            raise ValueError("Expected text positions or three Qwen4 spatial axes")
        if position_ids.size(-1) != length or position_ids.size(-2) not in (1, batch):
            raise ValueError("Qwen4 positions must match the current tokens")
        phases = self.rotary_embeddings(position_ids, x.dtype)
        valid = (
            torch.ones((batch, end), dtype=torch.bool, device=x.device)
            if attention_mask is None
            else attention_mask.bool()
        )
        if valid.shape != (batch, end):
            raise ValueError("Qwen4 attention mask must cover the cached prefix and query")
        recurrent_mask = attention_mask if not seen else None
        if self.config.get("ple_layer_ids"):
            ple_input_ids = input_ids if ple_input_ids is None else ple_input_ids
            if ple_input_ids is None:
                ple_input_ids = recover_embedding_ids(self.get_input_embeddings(), x)
            if recurrent_mask is not None:
                eos = self.config.get("eos_token_id")
                ple_input_ids = ple_input_ids.masked_fill(~valid, eos[0] if isinstance(eos, list) else eos or 0)
        x = x.repeat(1, 1, self.config["hc_count"])
        for layer in self.model.layers:
            x = layer(x, phases, valid, recurrent_mask, cache, ple_input_ids)
        if isinstance(cache, _DenseCache):
            cache.length = end
        return DecoderOutput(self.lm_head(self.model.hyper_connection_mixer(x)), cache)
