# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Compose RADIO vision and Parakeet audio features with a Nemotron-H text decoder."""

import torch
from torch import nn

from gptqmodel.capabilities import FLASH, SDPA
from gptqmodel_torch.activations import ACT2FN
from gptqmodel_torch.encoder_traits import EncoderInputTraits
from gptqmodel_torch.execution_traits import ForwardTraits
from gptqmodel_torch.text_traits import PAGED_TEXT

from ...runtime import (
    BaseModelOutputWithPooling,
    GenerationMixin,
    MultimodalCausalLMOutputWithPast,
    can_return_tuple,
    torch_compilable_check,
)
from ..auto import NativeForCausalLM, NativeModel, NativeModelBase
from ..nemotron_h.modeling_nemotron_h import NemotronHRMSNorm
from .configuration_nemotron_h_omni import NemotronH_Omni_Reasoning_V3_Config


class NemotronH_Omni_RMSNorm(NemotronHRMSNorm):
    pass


class NemotronH_Omni_Reasoning_V3MultiModalProjector(nn.Module):
    def __init__(self, width, config, projection_width=None):
        super().__init__()
        projection_width = projection_width or config.projector_hidden_size
        self.layer_norm = NemotronH_Omni_RMSNorm(width, 1e-5)
        self.linear_1 = nn.Linear(width, projection_width, bias=False)
        self.act = ACT2FN["relu2"]
        self.linear_2 = nn.Linear(projection_width, config.text_config.hidden_size, bias=False)

    def forward(self, image_features):
        return self.linear_2(self.act(self.linear_1(self.layer_norm(image_features))))


class NemotronH_Omni_Reasoning_V3(NativeModelBase, GenerationMixin):
    image_inputs = EncoderInputTraits("pixel_values", ("image_grid_hw",))
    video_inputs = EncoderInputTraits("pixel_values_videos")

    forward_traits = ForwardTraits(attention_mask=True, position_ids=True, mm_encoder_outputs=True, inputs_embeds=True)
    text_traits = PAGED_TEXT
    config_class = NemotronH_Omni_Reasoning_V3_Config
    attn_features = SDPA | FLASH
    supports_gradient_checkpointing = True
    input_modalities = ("image", "video", "audio", "text")
    # The processor normalizes images and extracts mel features, so the
    # checkpoint's in-tower conditioner and featurizer buffers are unused.
    _keys_to_ignore_on_load_unexpected = [
        r"audio_tower\.feature_extractor\.",
        r"vision_model\.input_conditioner\.",
    ]
    # `summary_idxs` is derived from the vision config; released checkpoints
    # do not carry it, and RadioModelBase re-initializes it from config.
    _keys_to_ignore_on_load_missing = [r"vision_model\.summary_idxs"]

    def __init__(self, config):
        super().__init__(config)
        self.language_model = NativeForCausalLM.build(config.text_config)
        self.vision_model = NativeModel.build(config.vision_config)
        self.vision_model.input_conditioner = nn.Identity()
        self.downsample_ratio = config.downsample_ratio
        self.image_token_id = config.image_token_id
        self.audio_token_id = config.audio_token_id
        self.video_token_id = config.video_token_id
        self.video_pruning_rate = config.video_pruning_rate
        self.multi_modal_projector = NemotronH_Omni_Reasoning_V3MultiModalProjector(
            int(config.vision_hidden_size / config.downsample_ratio**2), config
        )
        self.audio_tower = self.embed_audio = None
        if config.audio_config is not None:
            self.audio_tower = NativeModel.build(config.audio_config)
            self.embed_audio = NemotronH_Omni_Reasoning_V3MultiModalProjector(
                config.audio_config.hidden_size, config, config.audio_config.projection_hidden_size
            )
        self.post_init()

    def get_input_embeddings(self):
        return self.language_model.get_input_embeddings()

    def set_input_embeddings(self, value):
        self.language_model.set_input_embeddings(value)

    def get_output_embeddings(self):
        return self.language_model.get_output_embeddings()

    def pixel_shuffle(self, vision_features, scale_factor=0.5):
        batch, height, width, channels = vision_features.shape
        block = int(1 / scale_factor)
        rows = vision_features.reshape(batch, height, width // block, channels * block).transpose(1, 2)
        return rows.reshape(batch, width // block, height // block, channels * block**2).transpose(1, 2).contiguous()

    def project_vision_features(self, vision_features, height, width):
        grid = vision_features.reshape(-1, height, width, vision_features.shape[-1])
        merged = self.pixel_shuffle(grid, self.downsample_ratio).flatten(1, 2)
        return self.multi_modal_projector(merged)

    @can_return_tuple
    def get_image_features(self, pixel_values, image_grid_hw, **kwargs):
        result = self.vision_model(pixel_values, image_grid_hw=image_grid_hw, return_dict=True, **kwargs)
        pieces = result.features.reshape(-1, result.features.shape[-1]).split(image_grid_hw.prod(-1).tolist())
        pooled = tuple(
            self.project_vision_features(piece, h, w).squeeze(0)
            for piece, (h, w) in zip(pieces, image_grid_hw.tolist())
        )
        return BaseModelOutputWithPooling(
            last_hidden_state=result.last_hidden_state,
            pooler_output=pooled,
            hidden_states=result.hidden_states,
            attentions=result.attentions,
        )

    @can_return_tuple
    def get_video_features(self, pixel_values_videos, **kwargs):
        count, channels, height, width = pixel_values_videos.shape
        temporal = self.config.video_temporal_patch_size
        frames = pixel_values_videos
        if count % temporal:
            frames = torch.cat((frames, frames[-1:].expand(temporal - count % temporal, -1, -1, -1)))
        result = self.vision_model(frames.reshape(-1, channels * temporal, height, width), return_dict=True, **kwargs)
        patch = self.vision_model.patch_size
        pooled = self.project_vision_features(result.features, height // patch, width // patch)
        return BaseModelOutputWithPooling(
            last_hidden_state=result.last_hidden_state,
            pooler_output=pooled,
            hidden_states=result.hidden_states,
            attentions=result.attentions,
        )

    @can_return_tuple
    def get_audio_features(self, input_features, input_features_mask=None, **kwargs):
        result = self.audio_tower(input_features, attention_mask=input_features_mask, return_dict=True, **kwargs)
        features = self.embed_audio(result.last_hidden_state)
        if input_features_mask is None:
            pooled = features.flatten(0, 1)
        else:
            lengths = self.audio_tower._get_subsampling_output_length(input_features_mask.sum(-1) + 1)
            pooled = features[torch.arange(features.size(1), device=features.device) < lengths[:, None]]
        return BaseModelOutputWithPooling(
            last_hidden_state=result.last_hidden_state,
            pooler_output=pooled,
            hidden_states=result.hidden_states,
            attentions=result.attentions,
        )

    def get_placeholder_mask(self, input_ids, inputs_embeds, features, token_id):
        if input_ids is None:
            marker = self.get_input_embeddings().weight[token_id]
            mask = (inputs_embeds == marker).all(-1)
        else:
            mask = input_ids == token_id
        torch_compilable_check(
            mask.sum() * inputs_embeds.shape[-1] == features.numel(),
            "Placeholder count must match the number of projected media features",
        )
        return mask.unsqueeze(-1)

    @can_return_tuple
    def forward(
        self,
        input_ids=None,
        pixel_values=None,
        image_grid_hw=None,
        pixel_values_videos=None,
        input_features=None,
        input_features_mask=None,
        attention_mask=None,
        position_ids=None,
        cache=None,
        labels=None,
        inputs_embeds=None,
        use_cache=None,
        mm_encoder_outputs=None,
        **kwargs,
    ):
        if inputs_embeds is None:
            inputs_embeds = self.get_input_embeddings()(input_ids)
        encoded = dict(mm_encoder_outputs or {})
        if pixel_values is not None and "image" not in encoded:
            encoded["image"] = self.get_image_features(pixel_values, image_grid_hw)
        if pixel_values_videos is not None and "video" not in encoded:
            encoded["video"] = self.get_video_features(pixel_values_videos)
        if input_features is not None and "audio" not in encoded:
            encoded["audio"] = self.get_audio_features(input_features, input_features_mask)
        for modality, output in encoded.items():
            pooled = output.pooler_output
            features = torch.cat(pooled) if isinstance(pooled, (tuple, list)) else pooled
            token_id = self.audio_token_id if modality == "audio" else self.image_token_id
            if modality == "video" and self.video_token_id is not None:
                token_id = self.video_token_id
            mask = self.get_placeholder_mask(input_ids, inputs_embeds, features, token_id)
            inputs_embeds = inputs_embeds.masked_scatter(mask, features.to(inputs_embeds))
        text = self.language_model(
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            position_ids=position_ids,
            cache=cache,
            labels=labels,
            use_cache=use_cache,
            **kwargs,
        )
        return MultimodalCausalLMOutputWithPast(
            loss=text.loss,
            logits=text.logits,
            hidden_states=text.hidden_states,
            attentions=text.attentions,
            cache=text.cache,
        )

    def prepare_inputs_for_generation(self, input_ids, inputs_embeds=None, **kwargs):
        values = super().prepare_inputs_for_generation(input_ids, inputs_embeds=inputs_embeds, **kwargs)
        cache = values.get("cache")
        if cache is not None and cache.get_seq_length():
            for name in (
                "pixel_values",
                "image_grid_hw",
                "pixel_values_videos",
                "input_features",
                "input_features_mask",
                "mm_encoder_outputs",
            ):
                values.pop(name, None)
        return values
