# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Qwen hybrid text decoders with checkpoint-native attention and gated-delta projections."""

from types import SimpleNamespace

import torch
from torch import nn
from torch.nn import functional as F

from .attention import repeat_kv
from .llama import _MLP, _positive_float, _positive_int, packed_group_size, packed_linear
from .mixtral import normalize_expert_index
from .nn import apply_rotary_prefix, rotary_cos_sin
from .outputs import DecoderOutput
from .qwen2_moe import _SharedExpertMLP
from .qwen_delta import GatedDeltaNet, OffsetRMSNorm
from .recurrent import RecurrentDecoder, _RecurrentCache


class _HybridCache(_RecurrentCache):
    def __init__(self):
        super().__init__()
        self.kv = {}
        self.convolution = {}

    def has_previous_state(self, index, state_idx=0):
        return (index, state_idx) in self.layers

    def get_conv_state(self, index, state_idx=0):
        return self.convolution.get((index, state_idx))

    def update_conv_state(self, x, index, state_idx=0, *, conv_kernel_size):
        previous = self.get_conv_state(index, state_idx)
        joined = (
            F.pad(x, (max(0, conv_kernel_size - x.size(-1)), 0)) if previous is None else torch.cat((previous, x), -1)
        )
        self.convolution[index, state_idx] = joined[..., -conv_kernel_size:].clone()
        return joined

    def update(self, key, value, index):
        if index in self.kv:
            old_k, old_v = self.kv[index]
            key, value = torch.cat((old_k, key), dim=2), torch.cat((old_v, value), dim=2)
        self.kv[index] = key, value
        return key, value


class _Attention(nn.Module):
    def __init__(self, config, index, group):
        super().__init__()
        self.index = index
        width, self.dim = config["hidden_size"], config["head_dim"]
        heads, kv_heads = config["num_attention_heads"], config["num_key_value_heads"]
        self.repeats = heads // kv_heads
        query, kv = heads * self.dim, kv_heads * self.dim
        bias = config.get("attention_bias", False)
        self.q_proj = packed_linear(config, width, query * 2, group, bias)
        self.k_proj = packed_linear(config, width, kv, group, bias)
        self.v_proj = packed_linear(config, width, kv, group, bias)
        self.o_proj = packed_linear(config, query, width, group, bias)
        self.q_norm = OffsetRMSNorm(self.dim, config["rms_norm_eps"])
        self.k_norm = OffsetRMSNorm(self.dim, config["rms_norm_eps"])

    def forward(self, x, rotary, mask, cache):
        q, gate = self.q_proj(x).view(*x.shape[:2], -1, 2 * self.dim).chunk(2, -1)
        q = self.q_norm(q).transpose(1, 2)
        k = self.k_norm(self.k_proj(x).reshape(*x.shape[:2], -1, self.dim)).transpose(1, 2)
        v = self.v_proj(x).reshape(*x.shape[:2], -1, self.dim).transpose(1, 2)
        cos, sin = rotary
        q, k = apply_rotary_prefix(q, cos, sin), apply_rotary_prefix(k, cos, sin)
        if cache is not None:
            k, v = cache.update(k, v, self.index)
        k, v = repeat_kv(k, self.repeats), repeat_kv(v, self.repeats)
        scores = (q @ k.transpose(-1, -2)) * self.dim**-0.5
        if mask.dtype == torch.bool:
            scores = scores.masked_fill(~mask, torch.finfo(scores.dtype).min)
        else:
            scores = scores + mask
        y = scores.softmax(-1, dtype=torch.float32).to(v.dtype) @ v
        return self.o_proj(y.transpose(1, 2).reshape(*x.shape[:2], -1) * gate.reshape(*x.shape[:2], -1).sigmoid())


class _CombinedDelta(GatedDeltaNet):
    combined_projections = True


class _Layer(nn.Module):
    def __init__(self, config, index, group):
        super().__init__()
        width, eps = config["hidden_size"], config["rms_norm_eps"]
        self.input_layernorm = OffsetRMSNorm(width, eps)
        self.post_attention_layernorm = OffsetRMSNorm(width, eps)
        self.linear = config["layer_types"][index] == "linear_attention"
        if self.linear:
            delta = _CombinedDelta if config["model_type"] == "qwen3_next" else GatedDeltaNet

            def projection(name, inputs, outputs):
                if name in ("in_proj_b", "in_proj_a", "in_proj_ba"):
                    return nn.Linear(inputs, outputs, bias=False)
                return packed_linear(config, inputs, outputs, group, False)

            self.linear_attn = delta(SimpleNamespace(**config), index, projection_factory=projection)
        else:
            self.self_attn = _Attention(config, index, group)
        if (
            config["num_experts"]
            and index not in config.get("mlp_only_layers", [])
            and (index + 1) % config.get("decoder_sparse_step", 1) == 0
        ):
            expert = dict(
                config, intermediate_size=config["moe_intermediate_size"], num_local_experts=config["num_experts"]
            )
            self.mlp = _SharedExpertMLP(expert, group, renormalize=config.get("norm_topk_prob", True))
        else:
            self.mlp = _MLP(config, group)

    def forward(self, x, rotary, mask, recurrent_mask, cache):
        normalized = self.input_layernorm(x)
        if self.linear:
            update = self.linear_attn(normalized, cache=cache, attention_mask=recurrent_mask)
        else:
            update = self.self_attn(normalized, rotary, mask, cache)
        x = x + update
        return x + self.mlp(self.post_attention_layernorm(x))


class _QwenHybridDecoder(RecurrentDecoder):
    def get_input_embeddings(self):
        return self.model.embed_tokens

    def get_blocks(self):
        return self.model.layers

    def _rotary(self, positions, dtype):
        exponent = torch.arange(0, self.rotary_dim, 2, device=positions.device, dtype=torch.float32) / self.rotary_dim
        frequency = 1 / self.theta**exponent
        cos, sin = rotary_cos_sin(positions, frequency, dtype)
        if positions.ndim == 3:
            axis = torch.zeros_like(exponent, dtype=torch.long)
            for i in (1, 2):
                axis[i : 3 * self.sections[i] : 3] = i
            channel = torch.arange(self.rotary_dim, device=positions.device)
            cos, sin = (v.permute(1, 2, 0, 3)[..., axis.repeat(2), channel] for v in (cos, sin))
        return cos.unsqueeze(1), sin.unsqueeze(1)


class StandaloneQwenHybrid(_QwenHybridDecoder):
    architectures = {
        "qwen3_next": "Qwen3NextForCausalLM",
        "qwen3_5_text": "Qwen3_5ForCausalLM",
        "qwen3_5_moe_text": "Qwen3_5MoeForCausalLM",
    }

    def __init__(self, config):
        super().__init__()
        config = config.copy()
        family = config.get("model_type")
        if family not in self.architectures or config.get("architectures") not in (
            None,
            [],
            [self.architectures[family]],
        ):
            raise ValueError("Expected a Qwen3-Next or Qwen3.5 text causal LM")
        if config.get("hidden_act", "silu") != "silu" or config.get("mlp_bias"):
            raise ValueError("Qwen hybrid requires a bias-free SiLU feed-forward network")
        _positive_float(config.setdefault("rms_norm_eps", 1e-6), "rms_norm_eps")
        for name in ("vocab_size", "hidden_size", "num_attention_heads", "num_key_value_heads"):
            _positive_int(config.get(name), name)
        defaults = {
            "head_dim": 256,
            "linear_key_head_dim": 128,
            "linear_value_head_dim": 128,
            "linear_num_key_heads": 16,
            "linear_num_value_heads": 32,
            "linear_conv_kernel_dim": 4,
        }
        for name, default in defaults.items():
            _positive_int(config.setdefault(name, default), name)
        if (
            config["linear_num_value_heads"] % config["linear_num_key_heads"]
            or config["num_attention_heads"] % config["num_key_value_heads"]
        ):
            raise ValueError("Qwen hybrid requires integral grouped query and delta head ratios")
        count = _positive_int(config["num_hidden_layers"], "num_hidden_layers")
        if config.get("layer_types") is None:
            interval = _positive_int(config.get("full_attention_interval", 4), "full_attention_interval")
            config["layer_types"] = [
                "full_attention" if (i + 1) % interval == 0 else "linear_attention" for i in range(count)
            ]
        if len(config["layer_types"]) != count or set(config["layer_types"]) - {"full_attention", "linear_attention"}:
            raise ValueError("Expected a full/linear attention type for every Qwen hybrid layer")
        config.setdefault("num_experts", {"qwen3_next": 512, "qwen3_5_text": 0, "qwen3_5_moe_text": 256}[family])
        if type(config["num_experts"]) is not int or config["num_experts"] < 0:
            raise ValueError("num_experts must be a nonnegative integer")
        if family == "qwen3_5_text" and config["num_experts"]:
            raise ValueError("Expected a dense Qwen3.5 text config")
        if config["num_experts"]:
            config.setdefault("moe_intermediate_size", 512)
            config.setdefault("shared_expert_intermediate_size", 512)
            k = _positive_int(
                config.setdefault("num_experts_per_tok", 10 if family == "qwen3_next" else 8), "num_experts_per_tok"
            )
            if k > config["num_experts"]:
                raise ValueError("num_experts_per_tok exceeds num_experts")
        if type(config.get("norm_topk_prob", True)) is not bool:
            raise ValueError("norm_topk_prob must be a boolean")
        if config.get("mlp_only_layers") is None:
            config["mlp_only_layers"] = []
        if not isinstance(config["mlp_only_layers"], list) or any(
            type(i) is not int or not 0 <= i < count for i in config["mlp_only_layers"]
        ):
            raise ValueError("mlp_only_layers must contain valid layer indices")
        _positive_int(config.get("decoder_sparse_step", 1), "decoder_sparse_step")
        rope = config.get("rope_parameters") or config.get("rope_scaling") or {}
        if rope.get("rope_type", rope.get("type", "default")) != "default":
            raise ValueError("Qwen hybrid supports default partial rotary embeddings")
        self.rotary_dim = int(
            config["head_dim"] * rope.get("partial_rotary_factor", config.get("partial_rotary_factor", 0.25))
        )
        if not 0 < self.rotary_dim <= config["head_dim"] or self.rotary_dim % 2:
            raise ValueError("Expected a positive even partial rotary width")
        self.theta = _positive_float(rope.get("rope_theta", config.get("rope_theta", 10000)), "rope_theta")
        self.sections = rope.get("mrope_section", [24, 20, 20])
        if (
            not isinstance(self.sections, (list, tuple))
            or len(self.sections) != 3
            or any(type(n) is not int or n < 0 for n in self.sections)
        ):
            raise ValueError("mrope_section must contain three nonnegative integer widths")
        self.config = config
        group = packed_group_size(config)
        self.model = nn.Module()
        self.model.embed_tokens = nn.Embedding(config["vocab_size"], config["hidden_size"])
        self.model.layers = nn.ModuleList(_Layer(config, i, group) for i in range(count))
        self.model.norm = OffsetRMSNorm(config["hidden_size"], config["rms_norm_eps"])
        self.lm_head = nn.Linear(config["hidden_size"], config["vocab_size"], bias=False)
        if config.get("tie_word_embeddings", False):
            self.lm_head.weight = self.model.embed_tokens.weight
        self.eval()

    @classmethod
    def from_packed_index(cls, config, index):
        model = cls(config)
        # Qwen3-Next production AWQ exporters can quantize the router.
        # Other exports keep its probability calculation on the dense map.
        if config["model_type"] == "qwen3_next":
            group = packed_group_size(config)
            for i, layer in enumerate(model.model.layers):
                if f"model.layers.{i}.mlp.gate.qweight" in index.refs and isinstance(layer.mlp, _SharedExpertMLP):
                    router = layer.mlp.gate
                    layer.mlp.gate = packed_linear(config, router.in_features, router.out_features, group, False)
        return model

    def normalize_checkpoint_index(self, index):
        if not self.config["num_experts"]:
            return index
        return normalize_expert_index(
            index,
            self.config["num_experts"],
            self.config["hidden_size"],
            self.config["moe_intermediate_size"],
            self.config["model_type"],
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
    ):
        if (input_ids is None) == (inputs_embeds is None):
            raise ValueError("Supply exactly one of input_ids or inputs_embeds")
        x = self.get_input_embeddings()(input_ids) if input_ids is not None else inputs_embeds
        if x.ndim != 3 or not x.size(1) or x.size(-1) != self.config["hidden_size"]:
            raise ValueError("Expected nonempty [batch, sequence, hidden] embeddings")
        if cache is None and use_cache:
            cache = _HybridCache()
        past = cache.get_seq_length() if cache is not None else 0
        batch, length = x.shape[:2]
        end = past + length
        queries = torch.arange(past, end, device=x.device)
        if position_ids is None:
            position_ids = queries[None, :]
        if position_ids.ndim == 3 and self.config["model_type"] != "qwen3_next" and position_ids.size(0) in (3, 4):
            position_ids = position_ids[-3:]
        elif position_ids.ndim != 2:
            raise ValueError("Expected text positions or three Qwen3.5 spatial axes")
        if position_ids.shape[-1] != length or position_ids.shape[-2] not in (1, batch):
            raise ValueError("Position IDs must match the current tokens")
        rotary = self._rotary(position_ids, x.dtype)
        mask = torch.arange(end, device=x.device) <= queries[:, None]
        recurrent_mask = None
        if attention_mask is not None:
            if attention_mask.shape != (batch, end):
                raise ValueError("Padding mask must cover the entire cached prefix and current tokens")
            mask = mask & attention_mask[:, None, None, :].bool()
            if not past:
                recurrent_mask = attention_mask
        for layer in self.model.layers:
            x = layer(x, rotary, mask, recurrent_mask, cache)
        if isinstance(cache, _HybridCache):
            cache.length = end
        return DecoderOutput(self.lm_head(self.model.norm(x)), cache)
