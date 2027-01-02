# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Shared audio, image and video conditioning in Qwen Omni thinkers."""

import torch

from gptqmodel_torch.execution_traits import TOKEN_FORWARD

from ..runtime import GenerationMixin, can_return_tuple
from ._qwen2_multimodal import CompositeModel, ConditionalGeneration
from .configuration_omni_geometry import generation_spatial_merge_size
from .qwen2.modeling_qwen2 import Qwen2ModelBase


class OmniVisionRotaryAlias:
    @property
    def rotary_pos_emb(self):
        return self.rotary_emb

    def __setattr__(self, name, value):
        super().__setattr__("rotary_emb" if name == "rotary_pos_emb" else name, value)


class OmniRotaryPositions:
    newer = False

    def __init__(self, config):
        size = generation_spatial_merge_size(config)
        super().__init__(config)
        self.spatial_merge_size = size

    def get_llm_pos_ids_for_vision(self, start_idx, vision_idx, spatial_merge_size, t_index, grid_hs, grid_ws):
        ticks = torch.as_tensor(t_index)
        height = int(grid_hs[vision_idx]) // spatial_merge_size
        width = int(grid_ws[vision_idx]) // spatial_merge_size
        ticks = ticks.float() if self.newer else ticks.long()
        coordinates = torch.meshgrid(
            ticks,
            torch.arange(height, device=ticks.device, dtype=ticks.dtype),
            torch.arange(width, device=ticks.device, dtype=ticks.dtype),
            indexing="ij",
        )
        return torch.stack(coordinates).flatten(1) + start_idx

    @staticmethod
    def get_chunked_index(token_indices, tokens_per_chunk, remove_index):
        boundaries = [0]
        limit = remove_index + tokens_per_chunk
        for index, tick in enumerate(token_indices.tolist()):
            if tick >= limit:
                boundaries.append(index)
                limit += tokens_per_chunk
        return list(zip(boundaries, [*boundaries[1:], len(token_indices)]))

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
        recordings = iter(audio_seqlens if audio_seqlens is not None else ())
        dtype = torch.float32 if self.newer else input_ids.dtype
        positions = input_ids.new_full((3, *input_ids.shape), 0 if self.newer else 1, dtype=dtype)
        deltas = []
        cfg = self.config
        for batch, ids in enumerate(input_ids):
            valid = (
                attention_mask[batch].bool() if attention_mask is not None else torch.ones_like(ids, dtype=torch.bool)
            )
            tokens = ids[valid].tolist()
            parts = []
            col = current = 0
            while col < len(tokens):
                token = tokens[col]
                combined = use_audio_in_video and tokens[col : col + 2] == [
                    cfg.vision_start_token_id,
                    cfg.audio_start_token_id,
                ]
                visual = (
                    token == cfg.vision_start_token_id
                    and col + 1 < len(tokens)
                    and tokens[col + 1] in (cfg.image_token_id, cfg.video_token_id)
                )
                if not (combined or visual):
                    if token == cfg.audio_start_token_id:
                        next(recordings, None)
                    parts.append(positions.new_full((3, 1), current))
                    current += 1
                    col += 1
                    continue

                start_count = 2 if combined else 1
                prefix = torch.arange(start_count, device=ids.device, dtype=dtype)
                if combined and not self.newer:
                    prefix.zero_()
                parts.append((prefix + current).expand(3, -1))
                current += prefix[-1].item() + 1
                video = combined or tokens[col + 1] == cfg.video_token_id
                shape = next(video_grids if video else image_grids)
                temporal, height, width = (int(dim) for dim in shape)
                interval = next(intervals, 1.0) if video else 1.0
                ticks = torch.arange(temporal, device=ids.device) * (interval * cfg.position_id_per_seconds)
                coordinates = self.get_llm_pos_ids_for_vision(0, 0, self.spatial_merge_size, ticks, [height], [width])
                if combined:
                    length = next(recordings, None)
                    if length is None:
                        end = tokens.index(cfg.audio_end_token_id, col + 2)
                        audio_count = tokens[col + 2 : end].count(cfg.audio_token_id)
                    else:
                        audio_count = (int(length) + 7) // 8 if self.newer else ((int(length) + 1) // 2) // 2
                    audio = torch.arange(audio_count, device=ids.device, dtype=dtype).expand(3, -1)
                    coordinates = torch.cat((coordinates, audio), dim=1)
                    ordering = coordinates[0]
                    if not self.newer:
                        ordering = ordering.div(
                            cfg.seconds_per_chunk * cfg.position_id_per_seconds, rounding_mode="floor"
                        )
                    coordinates = coordinates[:, ordering.argsort(stable=True)]
                parts.append(coordinates + current)
                col += start_count + coordinates.size(1)
                if combined and not self.newer:
                    current += coordinates[:, -1].max().item() + 1
                    parts.append(positions.new_full((3, 2), current))
                    col += 2
                    current += 1
                else:
                    current += coordinates.max().item() + 1
            if parts:
                row = torch.cat(parts, dim=1)
                positions[:, batch, valid] = row
                deltas.append(row.max().item() + 1 - len(tokens))
            else:
                deltas.append(0)
        return positions, positions.new_tensor(deltas)[:, None]


class OmniThinkerModel(OmniRotaryPositions, CompositeModel):
    input_modalities = ("audio", "image", "video", "text")
    newer = False

    def __init__(self, config):
        Qwen2ModelBase.__init__(self, config)
        self.audio_tower = self.audio_class.build(config.audio_config)
        self.visual = self.vision_class.build(config.vision_config)
        self.language_model = self.text_class.build(config.text_config)
        self.spatial_merge_size = config.vision_config.spatial_merge_size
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
        if audio_feature_lengths is None and feature_attention_mask is not None:
            audio_feature_lengths = feature_attention_mask.sum(-1)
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
    forward_traits = TOKEN_FORWARD
    input_modalities = OmniThinkerModel.input_modalities

    def get_input_embeddings(self):
        return self.model.get_input_embeddings()

    def set_input_embeddings(self, value):
        self.model.set_input_embeddings(value)

    def _prepare_position_ids_for_generation(self, inputs_tensor, model_kwargs):
        text = GenerationMixin._prepare_position_ids_for_generation(self, inputs_tensor, model_kwargs)
        ids = model_kwargs.get("input_ids", inputs_tensor)
        if ids.ndim != 2:
            return text
        lengths = model_kwargs.get("audio_feature_lengths")
        if lengths is None and model_kwargs.get("feature_attention_mask") is not None:
            lengths = model_kwargs["feature_attention_mask"].sum(-1)
        pos, self.model.rope_deltas = self.model.get_rope_index(
            ids,
            model_kwargs.get("image_grid_thw"),
            model_kwargs.get("video_grid_thw"),
            model_kwargs.get("attention_mask"),
            model_kwargs.get("use_audio_in_video", False),
            lengths,
            model_kwargs.get("video_second_per_grid"),
        )
        return torch.cat((text[None], pos), dim=0)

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
