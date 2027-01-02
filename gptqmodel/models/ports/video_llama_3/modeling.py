# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""VideoLLaMA3 visual prefill with the package-owned Qwen2 decoder."""

import torch
from torch import nn

from gptqmodel.capabilities import SDPA
from gptqmodel_torch.encoder_traits import EncoderInputTraits
from gptqmodel_torch.execution_traits import MEDIA_FORWARD
from gptqmodel_torch.text_traits import PAGED_TEXT

from ..model_entry import TypedModelBase
from ..native.deepseek_vl.modeling_deepseek_vl import ImageTokenGeneration
from ..native.qwen2.modeling_qwen2 import Qwen2Model
from ..runtime import (
    GenerationMixin,
    MultimodalBaseModelOutputWithPast,
    MultimodalCausalLMOutputWithPast,
    can_return_tuple,
    slice_logits_to_keep,
)
from .checkpoint import normalized_state
from .configuration import VideoLlama3Config
from .vision import VideoLlama3VisionModel


class VideoLlama3ModelBase(TypedModelBase):
    config_class = VideoLlama3Config
    base_model_prefix = "model"
    input_modalities = ("image", "video", "text")
    supports_gradient_checkpointing = True
    attn_features = SDPA
    _normalize_checkpoint_state_dict = staticmethod(normalized_state)


class VideoLlama3Model(VideoLlama3ModelBase):
    image_inputs = EncoderInputTraits("pixel_values", ("image_grid_thw", "image_merge_sizes"))
    video_inputs = EncoderInputTraits("pixel_values_videos", ("video_grid_thw", "video_merge_sizes", "video_compression_mask"))

    output_type = MultimodalBaseModelOutputWithPast

    def __init__(self, config):
        super().__init__(config)
        width = config.text_config.hidden_size
        self.vision_tower = VideoLlama3VisionModel(config.vision_config)
        self.modality_projector = nn.Sequential(nn.Linear(config.vision_config.hidden_size, width),
                                                nn.GELU(), nn.Linear(width, width))
        self.language_model = Qwen2Model(config.text_config)
        self.post_init()

    @can_return_tuple
    def get_image_features(self, pixel_values, image_grid_thw, image_merge_sizes, **kwargs):
        output = self.vision_tower(pixel_values, image_grid_thw, image_merge_sizes, return_dict=True, **kwargs)
        token_counts = (image_grid_thw.prod(dim=-1) // image_merge_sizes.square()).tolist()
        output.pooler_output = self.modality_projector(output.last_hidden_state).split(token_counts)
        return output

    def _compress_video(self, video, mask):
        if mask is None:
            return video
        chunks = video.pooler_output
        if mask.dtype != torch.bool or mask.shape != (sum(map(len, chunks)),):
            raise ValueError("Video compression requires one boolean per pooled video token")
        kept = [
            features[keep.to(device=features.device)]
            for features, keep in zip(chunks, mask.split([len(features) for features in chunks]))
        ]
        return type(video)(**dict(video, pooler_output=tuple(kept)))

    @can_return_tuple
    def get_video_features(
        self, pixel_values_videos, video_grid_thw, video_merge_sizes, video_compression_mask=None, **kwargs,
    ):
        output = self.get_image_features(
            pixel_values_videos, video_grid_thw, video_merge_sizes, return_dict=True, **kwargs,
        )
        return self._compress_video(output, video_compression_mask)

    def _insert_visual(self, prompt, input_ids, output, token_id, modality):
        if input_ids is None:
            mask = prompt.eq(self.get_input_embeddings().weight[token_id]).all(dim=-1)
        else:
            mask = input_ids.eq(token_id)
        features = torch.cat(output.pooler_output).to(prompt)
        if mask.sum() != features.size(0):
            raise ValueError(f"{modality} feature count does not match the number of {modality.lower()} tokens")
        return prompt.masked_scatter(mask.unsqueeze(-1), features)

    @can_return_tuple
    def forward(
        self, input_ids=None, attention_mask=None, position_ids=None, cache=None, inputs_embeds=None,
        pixel_values=None, image_grid_thw=None, image_merge_sizes=None, pixel_values_videos=None,
        video_grid_thw=None, video_merge_sizes=None, video_compression_mask=None, mm_encoder_outputs=None,
        use_cache=None, **kwargs,
    ):
        if (input_ids is None) == (inputs_embeds is None):
            raise ValueError("Supply exactly one of input_ids and inputs_embeds")
        if mm_encoder_outputs is not None and (pixel_values is not None or pixel_values_videos is not None):
            raise ValueError("Supply raw pixels or precomputed visual features")
        media = mm_encoder_outputs or {}
        image = media.get("image")
        video = media.get("video")
        if pixel_values is not None:
            image = self.get_image_features(pixel_values, image_grid_thw, image_merge_sizes)
        if pixel_values_videos is not None:
            video = self.get_video_features(pixel_values_videos, video_grid_thw, video_merge_sizes)
        prompt = self.get_input_embeddings()(input_ids) if inputs_embeds is None else inputs_embeds
        if image is not None:
            prompt = self._insert_visual(prompt, input_ids, image, self.config.image_token_id, "Image")
        if video is not None:
            compressed = self._compress_video(video, video_compression_mask)
            prompt = self._insert_visual(prompt, input_ids, compressed, self.config.video_token_id, "Video")
        output = self.language_model(
            inputs_embeds=prompt, attention_mask=attention_mask, position_ids=position_ids, cache=cache,
            use_cache=use_cache, return_dict=True, **kwargs,
        )
        return self.output_type(**output, image_outputs=image, video_outputs=video)


class VideoLlama3ForConditionalGeneration(ImageTokenGeneration, VideoLlama3ModelBase, GenerationMixin):
    image_inputs = EncoderInputTraits("pixel_values", ("image_grid_thw", "image_merge_sizes"))
    video_inputs = EncoderInputTraits("pixel_values_videos", ("video_grid_thw", "video_merge_sizes"))

    forward_traits = MEDIA_FORWARD
    text_traits = PAGED_TEXT
    decoder_type = VideoLlama3Model
    output_type = MultimodalCausalLMOutputWithPast

    def get_image_features(self, pixel_values, image_grid_thw, image_merge_sizes, **kwargs):
        return self.model.get_image_features(pixel_values, image_grid_thw, image_merge_sizes, **kwargs)

    def get_video_features(self, pixel_values_videos, video_grid_thw, video_merge_sizes, **kwargs):
        return self.model.get_video_features(pixel_values_videos, video_grid_thw, video_merge_sizes, **kwargs)

    @can_return_tuple
    def forward(
        self, input_ids=None, attention_mask=None, position_ids=None, cache=None, inputs_embeds=None,
        pixel_values=None, image_grid_thw=None, image_merge_sizes=None, pixel_values_videos=None,
        video_grid_thw=None, video_merge_sizes=None, video_compression_mask=None, mm_encoder_outputs=None,
        labels=None, use_cache=None, logits_to_keep=0, **kwargs,
    ):
        result = self.model(
            input_ids=input_ids, attention_mask=attention_mask, position_ids=position_ids, cache=cache,
            inputs_embeds=inputs_embeds, pixel_values=pixel_values, image_grid_thw=image_grid_thw,
            image_merge_sizes=image_merge_sizes, pixel_values_videos=pixel_values_videos, video_grid_thw=video_grid_thw,
            video_merge_sizes=video_merge_sizes, video_compression_mask=video_compression_mask,
            mm_encoder_outputs=mm_encoder_outputs, use_cache=use_cache, return_dict=True, **kwargs,
        )
        logits = self.lm_head(slice_logits_to_keep(result.last_hidden_state, logits_to_keep))
        loss = None if labels is None else self.loss_function(logits=logits, labels=labels, vocab_size=logits.shape[-1], **kwargs)
        return self.output_type(loss=loss, logits=logits, cache=result.cache, hidden_states=result.hidden_states,
                                attentions=result.attentions, image_outputs=result.image_outputs,
                                video_outputs=result.video_outputs)
