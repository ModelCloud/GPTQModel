# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Released dense Qwen4 text decoder with compressed indexed attention."""

from types import SimpleNamespace

import torch
from torch import nn

from .llama import _MLP, _positive_float, _positive_int, packed_group_size, packed_linear
from .outputs import DecoderOutput
from .qwen4_ops import Qwen4ExpTextGatedDeltaNet, Qwen4ExpTextGatedResidual, Qwen4Indexer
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
        history = states.new_zeros(states.size(0), (counts.size(1) - 2 + group_size) // group_size, states.size(-1))
        previous = self.centers.get(layer_idx)
        if previous is not None:
            history[:, : previous.size(1)] = previous
        first = counts[:, -length - 1] // group_size
        for row, offset, values in zip(history, first.tolist(), states):
            width = min(values.size(0), row.size(0) - offset)
            row[offset : offset + width] = values[:width]
        self.centers[layer_idx] = history
        return history


class _Layer(nn.Module):
    def __init__(self, config, options, index, group):
        super().__init__()
        self.attn_hyper_connection = Qwen4ExpTextGatedResidual(options)
        self.mlp_hyper_connection = Qwen4ExpTextGatedResidual(options)
        self.mlp = _MLP(config, group)
        if options.layer_types[index] == "linear_attention":

            def projection(name, inputs, outputs):
                if name in {"in_proj_b", "in_proj_a"}:
                    return nn.Linear(inputs, outputs, bias=False)
                return packed_linear(config, inputs, outputs, group, False)

            self.linear_attn = Qwen4ExpTextGatedDeltaNet(options, index, projection_factory=projection)
        else:
            self.self_attn = _Attention(config, index, group)
            self.self_attn.indexer = Qwen4Indexer(options, index)

    def forward(self, x, phases, valid, recurrent_mask, cache):
        normalized, streams, gains = self.attn_hyper_connection(x)
        if hasattr(self, "linear_attn"):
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
        config = dict(config)
        if config.get("model_type") not in {"qwen4_text", "qwen4_dense_text"} or config.get("architectures") not in (
            None,
            [],
            ["Qwen4ForCausalLM"],
        ):
            raise ValueError("Expected a released dense Qwen4 text checkpoint")
        if config.get("num_experts") or config.get("ple_layer_ids"):
            raise ValueError("Qwen4 dense text requires a dense feed-forward network without PLE")
        config.setdefault("hidden_act", "silu")
        if config["hidden_act"] != "silu" or config.get("output_gate_type") not in (None, "sigmoid", "silu"):
            raise ValueError("Unsupported Qwen4 activation")
        defaults = {
            "head_dim": 256,
            "linear_key_head_dim": 128,
            "linear_value_head_dim": 128,
            "linear_num_key_heads": 16,
            "linear_num_value_heads": 32,
            "linear_conv_kernel_dim": 4,
            "indexer_n_heads": 16,
            "indexer_head_dim": 256,
            "indexer_budget": 2048,
            "indexer_compress_ratio": 4,
            "hc_count": 4,
            "hc_lowrank": 320,
        }
        for name, default in defaults.items():
            _positive_int(config.setdefault(name, default), name)
        for name in (
            "vocab_size",
            "hidden_size",
            "num_hidden_layers",
            "num_attention_heads",
            "num_key_value_heads",
            "intermediate_size",
        ):
            _positive_int(config.get(name), name)
        _positive_float(config.setdefault("rms_norm_eps", 1e-6), "rms_norm_eps")
        if (
            config.get("indexer_kv_heads", 1) != 1
            or config["num_attention_heads"] % config["num_key_value_heads"]
            or config["linear_num_value_heads"] % config["linear_num_key_heads"]
        ):
            raise ValueError("Invalid Qwen4 attention head counts")
        if config["hc_count"] < 2:
            raise ValueError("Qwen4 requires at least two residual streams")
        if config["indexer_budget"] % config["indexer_compress_ratio"]:
            raise ValueError("Qwen4 indexer budget must contain whole compression groups")
        count = config["num_hidden_layers"]
        if config.get("layer_types") is None:
            interval = _positive_int(config.get("full_attention_interval", 4), "full_attention_interval")
            config["layer_types"] = [
                "indexed_attention" if (i + 1) % interval == 0 else "linear_attention" for i in range(count)
            ]
        if len(config["layer_types"]) != count or set(config["layer_types"]) - {
            "indexed_attention",
            "full_attention",
            "linear_attention",
        }:
            raise ValueError("Expected one indexed or linear attention type per layer")
        rope = config.get("rope_parameters") or {}
        if rope.get("rope_type", "default") != "default":
            raise ValueError("Expected default Qwen4 rotary embedding")
        self.rotary_dim = int(
            config["head_dim"] * rope.get("partial_rotary_factor", config.get("partial_rotary_factor", 0.25))
        )
        if self.rotary_dim % 2 or not 0 < self.rotary_dim <= min(config["head_dim"], config["indexer_head_dim"]):
            raise ValueError("Invalid Qwen4 indexed rotary dimension")
        self.sections = rope.get("mrope_section", [24, 20, 20])
        self.theta = _positive_float(rope.get("rope_theta", config.get("rope_theta", 10000)), "rope_theta")
        self.config = config
        options = SimpleNamespace(**config)
        self.model = nn.Module()
        self.model.embed_tokens = nn.Embedding(options.vocab_size, options.hidden_size)
        group = packed_group_size(config)
        self.model.layers = nn.ModuleList(_Layer(config, options, i, group) for i in range(count))
        self.model.hyper_connection_mixer = Qwen4ExpTextGatedResidual(options, use_combine=False)
        self.lm_head = nn.Linear(options.hidden_size, options.vocab_size, bias=False)
        if config.get("tie_word_embeddings"):
            self.lm_head.weight = self.model.embed_tokens.weight
        self.eval()

    def forward(
        self,
        input_ids=None,
        position_ids=None,
        attention_mask=None,
        cache=None,
        use_cache=False,
        *,
        inputs_embeds=None,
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
        phases = self._rotary(position_ids, x.dtype)
        valid = (
            torch.ones((batch, end), dtype=torch.bool, device=x.device)
            if attention_mask is None
            else attention_mask.bool()
        )
        if valid.shape != (batch, end):
            raise ValueError("Qwen4 attention mask must cover the cached prefix and query")
        x = x.repeat(1, 1, self.config["hc_count"])
        for layer in self.model.layers:
            x = layer(x, phases, valid, attention_mask if not seen else None, cache)
        if isinstance(cache, _DenseCache):
            cache.length = end
        return DecoderOutput(self.lm_head(self.model.hyper_connection_mixer(x)), cache)
