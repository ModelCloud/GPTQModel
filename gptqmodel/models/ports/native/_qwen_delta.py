# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Native gated-delta mixers with optional LeapQuant recurrent state."""

from gptqmodel_torch.qwen_delta import (
    GatedDeltaNet as TorchGatedDeltaNet,
)
from gptqmodel_torch.qwen_delta import (
    GatedRMSNorm,
    OffsetRMSNorm,
    apply_mask_to_padding_states,
    l2norm,
    torch_chunk_gated_delta_rule,
    torch_recurrent_gated_delta_rule,
)


__all__ = [
    "GatedDeltaNet", "GatedRMSNorm", "OffsetRMSNorm", "apply_mask_to_padding_states", "l2norm",
    "torch_chunk_gated_delta_rule", "torch_recurrent_gated_delta_rule",
]


class GatedDeltaNet(TorchGatedDeltaNet):
    def __init__(self, config, layer_idx, *, projection_factory=None):
        super().__init__(config, layer_idx, projection_factory=projection_factory)
        self.layer_type = config.layer_types[layer_idx]

    def _quantized_history(self, cache, attention_mask, kwargs):
        enabled = cache is not None and getattr(cache.layers[self.layer_idx], "state_quant", None) is not None
        if enabled:
            from gptqmodel.utils.leapquant import validate_leapquant_inputs

            validate_leapquant_inputs(attention_mask, kwargs)
        return enabled
