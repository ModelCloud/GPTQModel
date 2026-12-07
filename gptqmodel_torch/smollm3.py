# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""SmolLM3 with per-layer rotary and attention-window schedules."""

from .llama import StandaloneLlama, _Layer, _positive_int


class _SmolLayer(_Layer):
    def __init__(self, config, index, heads, kv_heads, head_dim, group):
        super().__init__(config, index, heads, kv_heads, head_dim, group)
        self.use_rope = bool(config["no_rope_layers"][index])

    def forward(self, x, rotations, mask, cache):
        return super().forward(x, rotations if self.use_rope else None, mask, cache)


class StandaloneSmolLM3(StandaloneLlama):
    layer_class = _SmolLayer

    def __init__(self, config):
        if config.get("model_type") != "smollm3" or (
            config.get("architectures") and config["architectures"] != ["SmolLM3ForCausalLM"]
        ):
            raise ValueError("Expected a SmolLM3ForCausalLM checkpoint")
        settings = {
            "vocab_size": 128256,
            "hidden_size": 2048,
            "intermediate_size": 11008,
            "num_hidden_layers": 36,
            "num_attention_heads": 16,
            "num_key_value_heads": 4,
            "rope_theta": 2_000_000,
            "max_position_embeddings": 32768,
            "tie_word_embeddings": True,
        }
        settings.update(config)
        count = _positive_int(settings["num_hidden_layers"], "num_hidden_layers")
        use_rope = settings.get("no_rope_layers")
        if use_rope is None:
            interval = _positive_int(settings.get("no_rope_layer_interval", 4), "no_rope_layer_interval")
            use_rope = [int((i + 1) % interval != 0) for i in range(count)]
        if (
            not isinstance(use_rope, list)
            or len(use_rope) != count
            or any(type(x) not in (int, bool) or x not in (0, 1) for x in use_rope)
        ):
            raise ValueError("no_rope_layers must provide one rotary flag per layer")
        window = settings.get("sliding_window")
        if window is not None:
            window = _positive_int(window, "sliding_window")
        enabled = settings.get("use_sliding_window", False)
        if type(enabled) is not bool:
            raise ValueError("use_sliding_window must be a boolean")
        kinds = settings.get("layer_types")
        if kinds is None:
            kinds = [
                "sliding_attention" if enabled and window and not rotary else "full_attention" for rotary in use_rope
            ]
        if (
            not isinstance(kinds, list)
            or len(kinds) != count
            or any(kind not in ("full_attention", "sliding_attention") for kind in kinds)
        ):
            raise ValueError("Invalid SmolLM3 layer_types")
        if "sliding_attention" in kinds and window is None:
            raise ValueError("SmolLM3 sliding attention requires sliding_window")
        super().__init__(
            {
                **settings,
                "model_type": "llama",
                "architectures": ["LlamaForCausalLM"],
                "layer_types": None,
                "sliding_window": None,
                "no_rope_layers": use_rope,
            }
        )
        self.config.update(settings)
        self.layer_windows = tuple(window if kind == "sliding_attention" else None for kind in kinds)
        self.mixed_windows = len(set(self.layer_windows)) > 1
        self.window = None if self.mixed_windows else self.layer_windows[0]
