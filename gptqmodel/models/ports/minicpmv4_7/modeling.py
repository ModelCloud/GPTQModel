# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from collections import deque

import torch

from gptqmodel_torch.execution_traits import ForwardTraits
from gptqmodel_torch.text_traits import PAGED_TEXT

from ..native.minicpmv4_6.modeling_minicpmv4_6 import MiniCPMV4_6ForConditionalGeneration, MiniCPMV4_6Model
from ..runtime import can_return_tuple
from ..runtime.cache import cache_multimodal_rope_delta
from .canvas import place_canvas
from .configuration import MiniCPMV4_7Config


def _canvas_delta(positions, attention_mask):
    if attention_mask is None:
        sequence_lengths = positions.size(-1)
    elif isinstance(attention_mask, torch.Tensor) and attention_mask.ndim == 2:
        sequence_lengths = attention_mask.sum(-1, keepdim=True)
    elif positions.size(0) == 4:
        # Static-cache generation supplies layer masks and keeps the ordinary positions on the first axis.
        sequence_lengths = positions[0].amax(-1, keepdim=True) + 1
    else:
        raise ValueError("MiniCPM-V 4.7 needs text positions with prepared attention masks")
    return positions[-3:].amax(dim=(0, 2)).unsqueeze(-1) + 1 - sequence_lengths


class MiniCPMV4_7Model(MiniCPMV4_6Model):
    config_class = MiniCPMV4_7Config

    def get_rope_index(self, input_ids, mm_token_type_ids=None, target_sizes=None, target_sizes_videos=None,
                       downsample_mode=None, attention_mask=None):
        mode = downsample_mode or self.config.downsample_mode
        if mode not in ("4x", "16x"):
            raise ValueError(f"Unsupported MiniCPM-V 4.7 downsampling mode {mode!r}")
        merge = 2 if mode == "4x" else 4
        grids = {
            modality: deque((height // merge, width // merge) for height, width in sizes.tolist())
            for modality, sizes in ((1, target_sizes), (2, target_sizes_videos)) if sizes is not None
        }
        if mm_token_type_ids is None:
            mm_token_type_ids = (input_ids == self.config.image_token_id).long()
            mm_token_type_ids.masked_fill_(input_ids == self.config.video_token_id, 2)
        if mm_token_type_ids.shape != input_ids.shape:
            raise ValueError("MiniCPM-V 4.7 token ids and modality labels must have matching shapes")
        keep = attention_mask.bool() if attention_mask is not None else torch.ones_like(input_ids, dtype=torch.bool)
        positions = input_ids.new_zeros((3, *input_ids.shape))
        for row, valid in enumerate(keep):
            positions[:, row, valid] = place_canvas(
                input_ids[row, valid].tolist(), mm_token_type_ids[row, valid].tolist(), grids, self.config,
                input_ids.device,
            )
        if any(grids.values()):
            raise ValueError("MiniCPM-V 4.7 received patch grids without matching visual tokens")
        return positions, _canvas_delta(positions, attention_mask)

    @can_return_tuple
    def forward(
        self,
        input_ids=None,
        pixel_values=None,
        target_sizes=None,
        pixel_values_videos=None,
        target_sizes_videos=None,
        attention_mask=None,
        position_ids=None,
        cache=None,
        inputs_embeds=None,
        use_cache=None,
        downsample_mode=None,
        mm_encoder_outputs=None,
        mm_token_type_ids=None,
        **kwargs,
    ):
        cache_length = cache.get_seq_length() if cache is not None else 0
        delta = None
        if cache_length == 0:
            if position_ids is None and (target_sizes is not None or target_sizes_videos is not None):
                if input_ids is None:
                    raise ValueError("Supply input_ids or explicit position_ids for MiniCPM-V 4.7 canvas placement")
                position_ids, delta = self.get_rope_index(
                    input_ids, mm_token_type_ids, target_sizes, target_sizes_videos, downsample_mode, attention_mask,
                )
            elif position_ids is not None and position_ids.ndim == 3:
                delta = _canvas_delta(position_ids, attention_mask)
        elif position_ids is None and (delta := getattr(cache, "multimodal_rope_delta", None)) is not None:
            source = input_ids if input_ids is not None else inputs_embeds
            length = source.size(1)
            if attention_mask is None:
                text = torch.arange(cache_length, cache_length + length, device=source.device).unsqueeze(0)
            else:
                text = attention_mask.long().cumsum(-1)[:, -length:] - 1
            rope = (text + delta.to(text.device)).unsqueeze(0).expand(3, -1, -1)
            position_ids = torch.cat((text.expand_as(rope[0]).unsqueeze(0), rope))
        result = super().forward(
            input_ids, pixel_values, target_sizes, pixel_values_videos, target_sizes_videos, attention_mask,
            position_ids, cache, inputs_embeds, use_cache, downsample_mode, mm_encoder_outputs,
            return_dict=True, **kwargs,
        )
        if cache_length == 0 and result.cache is not None:
            result.cache.multimodal_rope_delta = delta
        return result


class MiniCPMV4_7ForConditionalGeneration(MiniCPMV4_6ForConditionalGeneration):
    forward_traits = ForwardTraits(attention_mask=True, position_ids=True, logits_to_keep=True, mm_encoder_outputs=True)
    text_traits = PAGED_TEXT
    config_class = MiniCPMV4_7Config
    decoder_type = MiniCPMV4_7Model

    def _prepare_position_ids_for_generation(self, inputs_tensor, model_kwargs):
        positions = super()._prepare_position_ids_for_generation(inputs_tensor, model_kwargs)
        if model_kwargs.get("target_sizes") is not None or model_kwargs.get("target_sizes_videos") is not None:
            input_ids = model_kwargs.get("input_ids", inputs_tensor)
            rope, delta = self.model.get_rope_index(
                input_ids,
                **{name: model_kwargs.get(name) for name in (
                    "mm_token_type_ids", "target_sizes", "target_sizes_videos", "downsample_mode", "attention_mask",
                )},
            )
        else:
            delta = cache_multimodal_rope_delta(model_kwargs.get("cache"))
            if delta is None:
                return positions
            rope = (positions + delta.to(positions.device)).unsqueeze(0).expand(3, -1, -1)
        model_kwargs["canvas_next_position"] = positions[:, -1:] + delta + 1
        return torch.cat((positions.expand_as(rope[0]).unsqueeze(0), rope))

    def _update_model_kwargs_for_generation(self, outputs, model_kwargs, is_encoder_decoder=False, num_new_tokens=1):
        model_kwargs = super()._update_model_kwargs_for_generation(
            outputs, model_kwargs, is_encoder_decoder, num_new_tokens,
        )
        if (next_position := model_kwargs.get("canvas_next_position")) is not None:
            positions = model_kwargs["position_ids"]
            positions[-3:, :, -num_new_tokens:] = next_position + torch.arange(num_new_tokens, device=positions.device)
            model_kwargs["canvas_next_position"] = next_position + num_new_tokens
        return model_kwargs

    def prepare_inputs_for_generation(
        self, *args, mm_token_type_ids=None, canvas_next_position=None, is_first_iteration=False, **kwargs,
    ):
        return super().prepare_inputs_for_generation(*args, is_first_iteration=is_first_iteration, **kwargs)
