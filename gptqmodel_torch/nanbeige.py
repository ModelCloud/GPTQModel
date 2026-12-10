# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Packed Nanbeige decoder with independent KV slots for every loop."""

from .llama import _Attention, _Layer, _positive_int, _RMSNorm, _ScaledRotaryDecoder


class _NanbeigeAttention(_Attention):
    def __init__(self, config, index, heads, kv_heads, head_dim, group):
        super().__init__(config, index, heads, kv_heads, head_dim, group)
        self.q_layernorm = self.k_layernorm = None
        if config.get("qk_layernorm", False):
            eps = config.get("rms_norm_eps", 1e-6)
            self.q_layernorm = _RMSNorm(head_dim, eps)
            self.k_layernorm = _RMSNorm(head_dim, eps)

    def position_qk(self, q, k, rotations):
        if self.q_layernorm is not None:
            q, k = self.q_layernorm(q), self.k_layernorm(k)
        return super().position_qk(q, k, rotations)


class _NanbeigeLayer(_Layer):
    attention_class = _NanbeigeAttention


class StandaloneNanbeige(_ScaledRotaryDecoder):
    family = "nanbeige"
    layer_class = _NanbeigeLayer

    def __init__(self, config):
        options = {
            "vocab": 32000, "hidden_size": 4096, "intermediate_size": 11008,
            "layers_hidden": 32, "attention_heads": 32, **config,
        }
        for name in ("qk_layernorm", "skip_loop_final_norm"):
            if type(options.get(name, False)) is not bool:
                raise ValueError(f"Nanbeige {name} must be a boolean")
        for name in (
            "enable_depth_attention", "enable_hyper_connection", "enable_double_loop_split", "loop_share_kv",
        ):
            if options.get(name):
                raise ValueError(f"Standalone Nanbeige does not support {name}")
        ngram = options["ngram_embedding"]
        if ngram.enabled or ngram.all_layers or ngram.layer_ids:
            raise ValueError("Standalone Nanbeige does not support n-gram embedding or layer fusion")
        self.loops = _positive_int(options.get("loops", 1), "loops")
        layers = _positive_int(options["layers_hidden"], "layers_hidden")
        physical = _positive_int(options.get("physical_layers", layers), "physical_layers")
        if layers not in (physical, physical * self.loops):
            raise ValueError("Nanbeige num_physical_layers does not match the checkpoint depth")
        options["layers_hidden"] = physical
        super().__init__(options)
        if self.rope["type"] not in ("default", "linear", "dynamic"):
            raise ValueError("Unsupported Nanbeige rotary scaling")
        self.layer_windows *= self.loops

    def run_layers(self, x, input_ids, rotations, masks, cache):
        layers = self.model.layers
        for loop in range(self.loops):
            if loop and not self.config.get("skip_loop_final_norm", False):
                x = self.model.norm(x)
            for index, layer in enumerate(layers):
                x = layer(x, rotations, masks[None], cache, cache_slot=loop * len(layers) + index)
        return x

    def project_logits(self, hidden):
        return super().project_logits(hidden).float()
