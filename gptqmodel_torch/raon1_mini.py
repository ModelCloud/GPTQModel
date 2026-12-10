# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Standalone Raon1-Mini using the native hybrid KV and recurrent cache."""

from functools import partial

import torch

from .dispatch import ContinuousDispatch
from .hybrid_decoder import HybridDecoder
from .llama import packed_linear
from .raon1_mini_config import raon_layout, reasoning_effort_alpha, reasoning_effort_fields
from .raon1_mini_ops import Raon1MiniLayer, Raon1MiniRMSNorm, Raon1MiniStreamReadout, register_steering


class StandaloneRaon1Mini(HybridDecoder):
    family = "raon1_mini"
    norm_class = Raon1MiniRMSNorm
    final_norm_name = "norm"
    mask_single_recurrent_token = True
    keep_in_fp32 = {"A_log", "dt_bias", "e_score_correction_bias", "eta", "reasoning_effort_steering"}

    def __init__(self, config):
        layout = raon_layout(config)
        layers, self._efforts, self._default_effort = reasoning_effort_fields(
            config.get("reasoning_effort_steering"), config["num_hidden_layers"], layout.is_moe_layer,
        )

        def build(backbone, settings, heads, kv_heads, head_dim, group):
            linear = partial(packed_linear, settings, group_size=group)
            backbone.layers = torch.nn.ModuleList(
                Raon1MiniLayer(layout, index, linear=linear) for index in range(settings["num_hidden_layers"])
            )
            for index in layers:
                register_steering(backbone.layers[index], layout.hidden_size)
            backbone.norm = self.norm_class(layout.hidden_size, layout.rms_norm_eps)

        super().__init__(config, layer_builder=build)
        self.num_streams = layout.raon_mhc_streams
        self.readout = Raon1MiniStreamReadout()

    def rotary_embeddings(self, position_ids, dtype):
        return None

    @property
    def default_effort_alpha(self):
        return reasoning_effort_alpha(self._efforts, self._default_effort, None)

    def prepare_embeddings(self, hidden):
        return hidden.unsqueeze(2).expand(-1, -1, self.num_streams, -1)

    def finish_layers(self, x, context):
        return self.readout(x)

    def layer_context(self, x, rotations, *, effort_alpha):
        return effort_alpha

    def run_layer(self, layer, x, context, mask, recurrent_mask, cache):
        return layer(
            x, attention_mask=mask, token_mask=None if recurrent_mask is None else recurrent_mask.squeeze(-1),
            cache=cache, effort_alpha=context,
        )

    def forward(
        self, input_ids=None, position_ids=None, attention_mask=None, cache=None, use_cache=False, *,
        inputs_embeds=None, reasoning_effort=None,
    ):
        alpha = reasoning_effort_alpha(self._efforts, self._default_effort, reasoning_effort)
        if cache is None and use_cache:
            cache = self.cache_class(self.layer_windows)
        if isinstance(cache, self.cache_class):
            if cache.get_seq_length() and cache.effort_alpha != alpha:
                raise ValueError("Raon reasoning effort cannot change while extending a cached sequence")
            cache.effort_alpha = alpha
        return super().forward(
            input_ids, position_ids, attention_mask, cache, use_cache, inputs_embeds=inputs_embeds, effort_alpha=alpha,
        )

    def continuous_dispatch(self, *, reasoning_effort=None, **settings):
        reasoning_effort_alpha(self._efforts, self._default_effort, reasoning_effort)
        forward = partial(self.forward, reasoning_effort=reasoning_effort)
        return ContinuousDispatch(forward, **self._dispatch_settings(**settings))
