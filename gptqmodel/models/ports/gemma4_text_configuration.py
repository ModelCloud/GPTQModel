# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""Text configuration normalization shared by the Gemma 4 ports."""

from .runtime import logging


logger = logging.get_logger(__name__)


class Gemma4TextConfigMixin:
    """Normalize the shared schedule, RoPE defaults, and full-attention geometry."""

    _requires_tied_kv_for_global_heads = True

    def __post_init__(self, **kwargs):
        if self.use_bidirectional_attention == "all":
            self.is_causal = False
            # The bidirectional kernels use an exclusive window on each side.
            # Preserve the discarded bit to recover the checkpoint's full width.
            self.sliding_window, self._sliding_window_remainder = divmod(self.sliding_window, 2)
            self.sliding_window += 1

        if self.layer_types is None:
            self.layer_types = [
                "full_attention" if layer_number % 6 == 0 else "sliding_attention"
                for layer_number in range(1, self.num_hidden_layers + 1)
            ]
        else:
            self.layer_types = list(self.layer_types)

        if self.layer_types and (last_layer_type := self.layer_types[-1]) != "full_attention":
            logger.warning(
                f"Last layer must use `full_attention`, but got `{last_layer_type}`. Forcing last layer to `full_attention`."
            )
            self.layer_types[-1] = "full_attention"

        if self.rope_parameters is None:
            self.rope_parameters = {
                "sliding_attention": {"rope_type": "default", "rope_theta": 10_000.0},
                "full_attention": {"rope_type": "proportional", "partial_rotary_factor": 0.25, "rope_theta": 1_000_000.0},
            }

        global_head_dim = kwargs.pop("global_head_dim", 512)
        num_global_key_value_heads = kwargs.pop("num_global_key_value_heads", None)
        if "per_layer_config" not in kwargs:
            layer_overrides = {"head_dim": global_head_dim}
            if num_global_key_value_heads is not None and (
                not self._requires_tied_kv_for_global_heads or self.attention_k_eq_v
            ):
                layer_overrides["num_key_value_heads"] = num_global_key_value_heads
            kwargs["per_layer_config"] = {
                layer_idx: layer_overrides
                for layer_idx, layer_type in enumerate(self.layer_types)
                if layer_type == "full_attention"
            }

        super().__post_init__(**kwargs)

    def to_dict(self):
        output = super().to_dict()
        remainder = output.pop("_sliding_window_remainder", 0)
        if self.use_bidirectional_attention == "all":
            output["sliding_window"] = (self.sliding_window - 1) * 2 + remainder
        return output

    def convert_rope_params_to_dict(self, **kwargs):
        return kwargs
