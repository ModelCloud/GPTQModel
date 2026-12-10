# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Agnes hybrid language decoding for text and prepared image or video patches."""

import torch

from .llama import _MLP
from .model_config import _positive_int
from .qwen2_vl import _cached_media_delta, _store_media_delta
from .qwen3_vl import StandaloneQwen35VL
from .qwen_delta import GatedDeltaNet, l2norm
from .qwen_hybrid import StandaloneQwenHybrid, _HybridCache, _Layer


_LAYOUT = {"agnes_delta_attention": "linear_attention", "agnes_global_attention": "full_attention"}


class _AgnesDelta(GatedDeltaNet):
    @staticmethod
    def _prepare_delta_inputs(q, k):
        # The released reference rounds normalized Q/K in activation precision
        # before accumulating the recurrence in FP32.
        return l2norm(q), l2norm(k), False


class _ParallelFFN(_MLP):
    def __init__(self, config, group):
        super().__init__(config, group)
        width = config["parallel_ffn_intermediate_size"]
        self.parallel_ffn = _MLP({**config, "intermediate_size": width}, group) if width else None

    def forward(self, x):
        main = super().forward(x)
        return main if self.parallel_ffn is None else main + self.parallel_ffn(x)


class _AgnesLayer(_Layer):
    recurrent_attention_name = "delta_attn"
    global_attention_name = "global_attn"
    delta_class = _AgnesDelta

    @staticmethod
    def create_mlp(config, index, group):
        return _ParallelFFN(config, group)


class _AgnesText(StandaloneQwenHybrid):
    layer_class = _AgnesLayer

    def __init__(self, config):
        text = dict(config)
        count = _positive_int(text["num_hidden_layers"], "num_hidden_layers")
        plan = text.get("layer_types")
        if plan is None:
            period = _positive_int(text.get("global_attention_interval", 4), "global_attention_interval")
            plan = ["agnes_global_attention" if (i + 1) % period == 0 else "agnes_delta_attention" for i in range(count)]
        if (
            not isinstance(plan, (tuple, list)) or len(plan) != count
            or any(not isinstance(kind, str) or kind not in _LAYOUT for kind in plan)
        ):
            raise ValueError("Expected an Agnes delta/global attention type for each decoder layer")
        parallel = text.setdefault("parallel_ffn_intermediate_size", 0)
        if type(parallel) is not int or parallel < 0:
            raise ValueError("parallel_ffn_intermediate_size must be a nonnegative integer")
        if text.get("output_gate_type", "swish") != "swish" or text.get("mamba_ssm_dtype", "float32") != "float32":
            raise ValueError("Agnes requires SiLU gating and FP32 recurrent states")
        text["layer_types"] = [_LAYOUT[kind] for kind in plan]
        super().__init__(text)

    @staticmethod
    def _recurrent_padding_mask(attention_mask, length, past):
        return attention_mask[:, -length:] if length > 1 else None


class StandaloneAgnes(StandaloneQwen35VL):
    family = "agnes"
    architecture = "AgnesForConditionalGeneration"
    text_class = _AgnesText
    default_theta = 10000000.0
    text_defaults = {
        **StandaloneQwen35VL.text_defaults, "hidden_size": 5120, "intermediate_size": 17408,
        "num_hidden_layers": 72, "num_attention_heads": 24, "linear_num_value_heads": 48,
    }
    vision_defaults = {"out_hidden_size": 5120}
    processor_options = StandaloneQwen35VL.processor_options - {"second_per_grid_ts"}

    def forward(self, input_ids, position_ids=None, attention_mask=None, cache=None, use_cache=False, **media):
        batch, length = input_ids.shape
        past = 0 if cache is None else cache.get_seq_length()
        if attention_mask is not None and attention_mask.shape not in ((batch, length), (batch, past + length)):
            raise ValueError("Agnes attention_mask must cover the current chunk or its entire prefix")
        if attention_mask is None or attention_mask.size(1) == length:
            current = torch.ones_like(input_ids) if attention_mask is None else attention_mask
            history = getattr(cache, "attention_mask", None)
            if history is None:
                history = current.new_ones((batch, past))
            attention_mask = torch.cat((history, current), dim=-1)
        current = attention_mask[:, -length:].bool()
        total_valid = attention_mask.long().sum(-1, keepdim=True)
        text_positions = (attention_mask.long().cumsum(-1)[:, -length:] - 1).masked_fill(~current, 0)
        delta = _cached_media_delta(cache)
        if position_ids is None:
            image, video = (media.get(name) for name in ("image_grid_thw", "video_grid_thw"))
            if image is not None or video is not None:
                types = media.get("mm_token_type_ids")
                if types is not None:
                    types = types[:, -length:]
                positions, shift = self._positions(input_ids, types, current, image, video, None)
                offset = total_valid - current.sum(-1, keepdim=True)
                if delta is not None:
                    offset = offset + delta
                position_ids = (positions + offset).masked_fill(~current, 0)
                delta = shift if delta is None else delta + shift
            else:
                position_ids = text_positions if delta is None else text_positions + delta
        else:
            axes = position_ids[-3:] if position_ids.ndim == 3 else position_ids.unsqueeze(0)
            delta = axes.amax(dim=(0, 2)).unsqueeze(1) + 1 - total_valid
        result = super().forward(input_ids, position_ids, attention_mask, cache, use_cache, **media)
        if isinstance(result.cache, _HybridCache):
            result.cache.attention_mask = attention_mask.clone()
        if result.cache is not None and delta is not None:
            _store_media_delta(result.cache, delta)
        return result
