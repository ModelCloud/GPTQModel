# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Original-format Yi decoder and layer normalization checkpoint names."""

import re

from .checkpoint import rename_checkpoint_keys
from .llama import StandaloneLlama
from .llama_variant_config import _llama_config


class StandaloneYi(StandaloneLlama):
    def __init__(self, config):
        if config.get("model_type") not in ("yi", "Yi"):
            raise ValueError("Expected a Yi checkpoint")
        settings = _llama_config(
            {**config, "model_type": "yi"},
            "yi",
            "YiForCausalLM",
            {
                "vocab_size": 64000,
                "hidden_size": 4096,
                "intermediate_size": 11008,
                "num_hidden_layers": 32,
                "num_attention_heads": 32,
                "num_key_value_heads": 4,
                "rope_theta": 5_000_000,
                "max_position_embeddings": 4096,
                "rms_norm_eps": 1e-5,
            },
        )
        super().__init__(settings)
        self.config.update(model_type=config["model_type"], architectures=config.get("architectures"))

    @staticmethod
    def normalize_checkpoint_index(index):
        def rename(key):
            match = re.fullmatch(r"(model\.layers\.\d+\.)ln([12])\.weight", key)
            if match:
                norm = "input_layernorm" if match[2] == "1" else "post_attention_layernorm"
                return match[1] + norm + ".weight"
            return key

        return rename_checkpoint_keys(index, rename, "Yi")
