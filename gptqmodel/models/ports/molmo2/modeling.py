# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from dataclasses import dataclass, replace

import torch
from torch import nn

from gptqmodel.capabilities import SDPA
from gptqmodel_torch.encoder_traits import EncoderInputTraits
from gptqmodel_torch.execution_traits import ForwardTraits
from gptqmodel_torch.text_traits import PAGED_TEXT

from ..model_entry import TypedModelBase
from ..molmo3.modeling_molmo3 import Molmo3TextModel, Molmo3VisionModel, VisionAttn, VisionProjection
from ..runtime import (
    BaseModelOutputWithPast,
    BaseModelOutputWithPooling,
    CausalLMOutputWithPast,
    GenerationMixin,
    can_return_tuple,
    create_bidirectional_mask,
    create_causal_mask,
    resolve_hidden_states_indices,
    score_causal_loss,
    selected_hidden_states,
    slice_logits_to_keep,
    torch_compilable_check,
)
from .checkpoint import checkpoint_mapping
from .configuration import Molmo2Config, Molmo2TextConfig, Molmo2VisionConfig


def _visual_blocks(modalities, device):
    return torch.where(modalities.to(device) == 1, 0, -1)


class Molmo2TextModel(Molmo3TextModel):
    config_class = Molmo2TextConfig
    accepts_loss_kwargs = False

    def embedding_vocab_size(self, config):
        return config.vocab + config.additional_vocab_size


class Molmo2VisionModel(Molmo3VisionModel):
    config_class = Molmo2VisionConfig
    accepts_loss_kwargs = False


class Molmo2Adapter(nn.Module):
    def __init__(self, config, feature_width):
        super().__init__()
        self.config = config
        self.image_pooling_2d = VisionAttn(config, feature_width, output_projection=True)
        self.image_projector = VisionProjection(config)

    def forward(self, features, groups):
        valid = groups >= 0
        patches = features.flatten(0, 1)[groups.clamp_min(0)].masked_fill(~valid[..., None], 0)
        mean = patches.sum(dim=-2, keepdim=True) / valid.sum(dim=-1).clamp_min(1).to(patches)[:, None, None]
        mask = create_bidirectional_mask(
            self.config, mean, attention_mask=valid, encoder_hidden_states=patches,
        )
        pooled, _ = self.image_pooling_2d(mean, patches, attention_mask=mask)
        return self.image_projector(pooled.squeeze(-2))[valid.any(-1)]


@dataclass
class Molmo2ModelOutput(BaseModelOutputWithPast):
    image_outputs: BaseModelOutputWithPooling | None = None


@dataclass
class Molmo2GenerationOutput(CausalLMOutputWithPast):
    image_outputs: BaseModelOutputWithPooling | None = None


class Molmo2ModelBase(TypedModelBase):
    config_class = Molmo2Config
    base_model_prefix = "model"
    input_modalities = ("text", "image", "video")
    attn_features = SDPA
    supports_gradient_checkpointing = True
    no_split_modules = ["Qwen3DecoderLayer", "MolmoVisionBlock"]
    accepts_loss_kwargs = False
    _checkpoint_conversion_mapping = checkpoint_mapping()

    def _load_checkpoint_weights(self, state_dict, checkpoint_files, load_config):
        return super()._load_checkpoint_weights(
            state_dict, checkpoint_files, replace(load_config, weight_mapping=checkpoint_mapping()),
        )


class Molmo2Model(Molmo2ModelBase):
    image_inputs = EncoderInputTraits("pixel_values", ("image_token_pooling", "image_grids", "image_num_crops"))
    video_inputs = EncoderInputTraits("pixel_values_videos", ("video_token_pooling", "video_grids"))

    def __init__(self, config):
        super().__init__(config)
        feature_width = config.vision_config.hidden_size * len(config.adapter_config.vision_feature_layer)
        self.vision_tower = Molmo2VisionModel.build(config.vision_config)
        self.multi_modal_projector = Molmo2Adapter(config.adapter_config, feature_width)
        self.language_model = Molmo2TextModel.build(config.text_config)
        self.post_init()

    def get_input_embeddings(self):
        return self.language_model.token_embedding

    @can_return_tuple
    def get_image_features(self, pixel_values, image_token_pooling, image_grids, image_num_crops=None, **kwargs):
        request = kwargs.pop("output_hidden_states", self.config.output_hidden_states)
        needed = [layer + 1 if layer >= 0 else layer for layer in self.config.adapter_config.vision_feature_layer]
        selected = selected_hidden_states(request)
        capture = True if request is True else [*needed, *(selected or ())]
        pixels = pixel_values.reshape(-1, *pixel_values.shape[-2:])
        encoded = self.vision_tower(pixels, output_hidden_states=capture, **kwargs)
        patches = torch.cat([encoded.hidden_states[layer] for layer in needed], dim=-1)
        counts = image_grids[:, :2].prod(dim=-1) + image_grids[:, 2:].prod(dim=-1)
        groups = image_token_pooling
        if counts.numel() > 1:
            if image_num_crops is None:
                raise ValueError("Molmo2 needs the individual crop counts for multiple images")
            patch_starts = (image_num_crops.cumsum(0) - image_num_crops) * pixels.shape[-2]
            offsets = patch_starts.repeat_interleave(counts, output_size=groups.shape[0])
            groups = torch.where(groups >= 0, groups + offsets[:, None], groups)
        features = self.multi_modal_projector(patches, groups)
        states = encoded.hidden_states if request else None
        if selected is not None:
            keep = resolve_hidden_states_indices(self.vision_tower, selected, len(encoded.hidden_states))
            states = tuple(state if i in keep else None for i, state in enumerate(encoded.hidden_states))
        return BaseModelOutputWithPooling(
            last_hidden_state=encoded.last_hidden_state, pooler_output=features.split(counts.tolist()),
            hidden_states=states, attentions=encoded.attentions,
        )

    @can_return_tuple
    def get_video_features(self, pixel_values_videos, video_token_pooling, video_grids, **kwargs):
        frames, height, width = video_grids.unbind(dim=-1)
        empty = torch.zeros_like(width)
        grids = torch.stack((frames * height, width, empty, empty), dim=-1)
        return self.get_image_features(pixel_values_videos, video_token_pooling, grids, frames, **kwargs)

    @can_return_tuple
    def forward(
        self, input_ids=None, inputs_embeds=None, attention_mask=None, position_ids=None, cache=None, use_cache=None,
        pixel_values=None, image_token_pooling=None, image_grids=None, image_num_crops=None, pixel_values_videos=None,
        video_token_pooling=None, video_grids=None, mm_token_type_ids=None, mm_encoder_outputs=None, **kwargs,
    ):
        if (input_ids is None) == (inputs_embeds is None):
            raise ValueError("Supply exactly one of input_ids and inputs_embeds")
        encoded = mm_encoder_outputs or {}
        image = encoded.get("image")
        video = encoded.get("video")
        if sum(item is not None for item in (image, video, pixel_values, pixel_values_videos)) > 1:
            raise ValueError("Supply either one modality's pixels or its encoded features")
        embedding = self.get_input_embeddings()
        if inputs_embeds is None:
            inputs_embeds = embedding(input_ids)
        if pixel_values is not None:
            image = self.get_image_features(pixel_values, image_token_pooling, image_grids, image_num_crops)
        if pixel_values_videos is not None:
            video = self.get_video_features(pixel_values_videos, video_token_pooling, video_grids)
        vision = image if image is not None else video
        if vision is not None:
            features = torch.cat(vision.pooler_output).to(inputs_embeds)
            if input_ids is None:
                patch = embedding(torch.tensor(self.config.image_patch_id, device=inputs_embeds.device))
                selected = inputs_embeds.eq(patch).all(dim=-1)
            else:
                selected = input_ids.eq(self.config.image_patch_id)
            torch_compilable_check(selected.sum() == features.shape[0], "Molmo2 visual placeholders and features differ")
            inputs_embeds = inputs_embeds.clone()
            inputs_embeds[selected] += features

        block_ids = None
        if mm_token_type_ids is not None and (vision is not None or cache is None or not cache.get_seq_length()):
            block_ids = _visual_blocks(mm_token_type_ids, inputs_embeds.device)
        result = self.language_model(
            inputs_embeds=inputs_embeds, attention_mask=attention_mask, position_ids=position_ids,
            cache=cache, use_cache=use_cache, block_sequence_ids=block_ids, **kwargs,
        )
        return Molmo2ModelOutput(
            last_hidden_state=result.last_hidden_state, cache=result.cache,
            hidden_states=result.hidden_states, attentions=result.attentions, image_outputs=image,
        )


class Molmo2ForConditionalGeneration(Molmo2ModelBase, GenerationMixin):
    image_inputs = EncoderInputTraits("pixel_values", ("image_token_pooling", "image_grids", "image_num_crops"))
    video_inputs = EncoderInputTraits("pixel_values_videos", ("video_token_pooling", "video_grids"))

    forward_traits = ForwardTraits(attention_mask=True, position_ids=True, logits_to_keep=True, mm_encoder_outputs=True)
    text_traits = PAGED_TEXT
    accepts_loss_kwargs = True

    def __init__(self, config):
        super().__init__(config)
        self.model = Molmo2Model(config)
        self.vocab = config.text_config.vocab
        self.lm_head = nn.Linear(config.text_config.hidden_size, self.vocab, bias=False)
        self.post_init()

    def get_input_embeddings(self):
        return self.model.get_input_embeddings()

    def get_image_features(self, pixel_values, image_token_pooling, image_grids, image_num_crops=None, **kwargs):
        return self.model.get_image_features(pixel_values, image_token_pooling, image_grids, image_num_crops, **kwargs)

    def get_video_features(self, pixel_values_videos, video_token_pooling, video_grids, **kwargs):
        return self.model.get_video_features(pixel_values_videos, video_token_pooling, video_grids, **kwargs)

    @can_return_tuple
    def forward(
        self, input_ids=None, attention_mask=None, position_ids=None, inputs_embeds=None, cache=None, use_cache=None,
        pixel_values=None, image_token_pooling=None, image_grids=None, image_num_crops=None, pixel_values_videos=None,
        video_token_pooling=None, video_grids=None, mm_token_type_ids=None, mm_encoder_outputs=None,
        labels=None, logits_to_keep=0, **kwargs,
    ):
        result = self.model(
            input_ids=input_ids, attention_mask=attention_mask, position_ids=position_ids, inputs_embeds=inputs_embeds,
            cache=cache, use_cache=use_cache, pixel_values=pixel_values, image_token_pooling=image_token_pooling,
            image_grids=image_grids, image_num_crops=image_num_crops, pixel_values_videos=pixel_values_videos,
            video_token_pooling=video_token_pooling, video_grids=video_grids, mm_token_type_ids=mm_token_type_ids,
            mm_encoder_outputs=mm_encoder_outputs, **kwargs,
        )
        logits = self.lm_head(slice_logits_to_keep(result.last_hidden_state, logits_to_keep))
        loss = score_causal_loss(self.loss_function, logits, labels, self.vocab, loss_kwargs=kwargs)
        return Molmo2GenerationOutput(
            loss=loss, logits=logits, cache=result.cache, hidden_states=result.hidden_states,
            attentions=result.attentions, image_outputs=result.image_outputs,
        )

    @staticmethod
    def create_masks_for_generate(
        config, inputs_embeds, attention_mask, cache, position_ids=None, mm_token_type_ids=None, **kwargs,
    ):
        blocks = None
        if mm_token_type_ids is not None and inputs_embeds.shape[1] > 1:
            blocks = _visual_blocks(mm_token_type_ids, inputs_embeds.device)
        return create_causal_mask(
            config.get_text_config(), inputs_embeds, attention_mask, cache, position_ids=position_ids,
            block_sequence_ids=blocks,
        )

    def prepare_inputs_for_generation(self, input_ids, cache=None, is_first_iteration=False, **kwargs):
        inputs = super().prepare_inputs_for_generation(
            input_ids, cache=cache, is_first_iteration=is_first_iteration, **kwargs,
        )
        if cache is not None and cache.get_seq_length() and not is_first_iteration:
            for name in (
                "pixel_values", "image_token_pooling", "image_grids", "image_num_crops", "pixel_values_videos",
                "video_token_pooling", "video_grids", "mm_encoder_outputs", "mm_token_type_ids",
            ):
                inputs.pop(name, None)
        return inputs
