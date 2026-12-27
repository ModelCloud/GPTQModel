# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Original-format Yi decoder and layer normalization checkpoint names."""

import pcre

from .checkpoint import rename_checkpoint_keys
from .llama_variant_config import yi_config
from .llama_variants import _LlamaCheckpointDecoder


class StandaloneYi(_LlamaCheckpointDecoder):
    normalize_config = staticmethod(yi_config)

    @staticmethod
    def normalize_checkpoint_index(index):
        def rename(key):
            match = pcre.fullmatch(r"(model\.layers\.\d+\.)ln([12])\.weight", key)
            if match:
                norm = "input_layernorm" if match[2] == "1" else "post_attention_layernorm"
                return match[1] + norm + ".weight"
            return key

        return rename_checkpoint_keys(index, rename, "Yi")
