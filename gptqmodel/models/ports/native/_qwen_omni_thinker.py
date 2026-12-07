# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Shared audio, image and video conditioning in Qwen Omni thinkers."""

import torch
from torch import nn
from transformers.utils.generic import can_return_tuple

from ._qwen2_multimodal import CompositeModel, ConditionalGeneration
from .qwen2.modeling_qwen2 import Qwen2PreTrainedModel


class OmniThinkerModel(CompositeModel):
    input_modalities = ("audio", "image", "video", "text")
    newer = False

    def __init__(self, config):
        Qwen2PreTrainedModel.__init__(self, config)
        self.audio_tower = self.audio_class._from_config(config.audio_config)
        self.visual = self.vision_class._from_config(config.vision_config)
        self.language_model = self.text_class._from_config(config.text_config)
        self.rope_deltas = None
        self.post_init()

    @can_return_tuple
    def get_audio_features(self, input_features, feature_attention_mask=None, audio_feature_lengths=None, **kwargs):
        if feature_attention_mask is None:
            if audio_feature_lengths is None:
                audio_feature_lengths = input_features.new_full(
                    (len(input_features),), input_features.size(-1), dtype=torch.long
                )
            feature_attention_mask = (
                torch.arange(input_features.size(-1), device=input_features.device) < audio_feature_lengths[:, None]
            )
        else:
            audio_feature_lengths = feature_attention_mask.sum(1)
        packed = input_features.transpose(1, 2)[feature_attention_mask.bool()].T
        return self.audio_tower(packed, feature_lens=audio_feature_lengths, return_dict=True, **kwargs)

    def get_rope_index(
        self,
        input_ids,
        image_grid_thw=None,
        video_grid_thw=None,
        attention_mask=None,
        use_audio_in_video=False,
        audio_seqlens=None,
        second_per_grids=None,
    ):
        image_grids = iter(image_grid_thw if image_grid_thw is not None else ())
        video_grids = iter(video_grid_thw if video_grid_thw is not None else ())
        intervals = iter(second_per_grids if second_per_grids is not None else ())
        positions = input_ids.new_full((3, *input_ids.shape), 0 if self.newer else 1)
        deltas = []
        for b, ids in enumerate(input_ids):
            indices = torch.arange(ids.numel(), device=ids.device)
            if attention_mask is not None:
                indices = indices[attention_mask[b].bool()]
            valid_ids = ids[indices]
            col = current = 0
            while col < indices.numel():
                start = col > 0 and valid_ids[col - 1] == self.config.vision_start_token_id
                if start and valid_ids[col] in (self.config.image_token_id, self.config.video_token_id):
                    video = bool(valid_ids[col] == self.config.video_token_id)
                    shape = next(video_grids if video else image_grids)
                    coords = self.get_vision_position_ids(
                        current,
                        shape,
                        spatial_merge_size=self.visual.spatial_merge_size,
                        time_interval=next(intervals, 1.0) * self.config.position_id_per_seconds if video else 1,
                        device=ids.device,
                    )
                    positions[:, b, indices[col : col + coords.size(1)]] = coords
                    current, col = int(coords.max()) + 1, col + coords.size(1)
                else:
                    positions[:, b, indices[col]] = current
                    col += 1
                    current += 1
            deltas.append(current - indices.numel())
        return positions.float() if self.newer else positions, input_ids.new_tensor(deltas)[:, None]

    @can_return_tuple
    def forward(
        self,
        input_ids=None,
        input_features=None,
        pixel_values=None,
        pixel_values_videos=None,
        image_grid_thw=None,
        video_grid_thw=None,
        attention_mask=None,
        feature_attention_mask=None,
        audio_feature_lengths=None,
        position_ids=None,
        cache=None,
        inputs_embeds=None,
        use_cache=None,
        use_audio_in_video=False,
        video_second_per_grid=None,
        mm_encoder_outputs=None,
        **kwargs,
    ):
        x = self.get_input_embeddings()(input_ids) if inputs_embeds is None else inputs_embeds
        encoded = dict(mm_encoder_outputs or {})
        audio = encoded.pop("audio", None)
        if input_features is not None:
            audio = self.get_audio_features(input_features, feature_attention_mask, audio_feature_lengths, **kwargs)
        if audio is not None:
            slots = (
                input_ids == self.config.audio_token_id
                if input_ids is not None
                else (x == self.get_input_embeddings().weight[self.config.audio_token_id]).all(dim=-1)
            )
            x = x.masked_scatter(slots[..., None], audio.pooler_output.to(x))
        if position_ids is None and input_ids is not None:
            if cache is None or not cache.get_seq_length() or self.rope_deltas is None:
                position_ids, self.rope_deltas = self.get_rope_index(
                    input_ids,
                    image_grid_thw,
                    video_grid_thw,
                    attention_mask,
                    use_audio_in_video,
                    audio_feature_lengths,
                    video_second_per_grid,
                )
            else:
                pos = torch.arange(x.size(1), device=x.device) + cache.get_seq_length()
                position_ids = (pos + self.rope_deltas).unsqueeze(0).expand(3, -1, -1)
        return super().forward(
            input_ids=input_ids,
            inputs_embeds=x,
            position_ids=position_ids,
            cache=cache,
            use_cache=use_cache,
            attention_mask=attention_mask,
            pixel_values=pixel_values,
            pixel_values_videos=pixel_values_videos,
            image_grid_thw=image_grid_thw,
            video_grid_thw=video_grid_thw,
            mm_encoder_outputs=encoded,
            return_dict=True,
            **kwargs,
        )


class OmniThinkerHead(ConditionalGeneration):
    input_modalities = OmniThinkerModel.input_modalities

    def get_audio_features(self, *args, **kwargs):
        return self.model.get_audio_features(*args, **kwargs)

    @can_return_tuple
    def forward(
        self,
        input_ids=None,
        input_features=None,
        pixel_values=None,
        pixel_values_videos=None,
        image_grid_thw=None,
        video_grid_thw=None,
        attention_mask=None,
        feature_attention_mask=None,
        audio_feature_lengths=None,
        position_ids=None,
        cache=None,
        inputs_embeds=None,
        labels=None,
        use_cache=None,
        use_audio_in_video=False,
        video_second_per_grid=None,
        logits_to_keep=0,
        **kwargs,
    ):
        return super().forward(
            input_ids=input_ids,
            input_features=input_features,
            pixel_values=pixel_values,
            pixel_values_videos=pixel_values_videos,
            image_grid_thw=image_grid_thw,
            video_grid_thw=video_grid_thw,
            attention_mask=attention_mask,
            feature_attention_mask=feature_attention_mask,
            audio_feature_lengths=audio_feature_lengths,
            position_ids=position_ids,
            cache=cache,
            inputs_embeds=inputs_embeds,
            labels=labels,
            use_cache=use_cache,
            use_audio_in_video=use_audio_in_video,
            logits_to_keep=logits_to_keep,
            video_second_per_grid=video_second_per_grid,
            **kwargs,
        )
