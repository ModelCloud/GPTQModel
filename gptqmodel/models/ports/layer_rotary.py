# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Rebuild nonpersistent, pattern-specific rotary frequencies after meta loading."""
from transformers import initialization as init
from transformers.modeling_rope_utils import ROPE_INIT_FUNCTIONS

from .native.gemma3.modeling_gemma3 import Gemma3RotaryEmbedding


class LayerRotaryEmbedding(Gemma3RotaryEmbedding):
    def reset_frequencies(self):
        for kind, rope_type in self.rope_type.items():
            builder = self.compute_default_rope_parameters if rope_type == "default" else ROPE_INIT_FUNCTIONS[rope_type]
            frequencies, _ = builder(self.config, layer_type=kind)
            init.copy_(getattr(self, f"{kind}_inv_freq"), frequencies)
            init.copy_(getattr(self, f"{kind}_original_inv_freq"), frequencies)
