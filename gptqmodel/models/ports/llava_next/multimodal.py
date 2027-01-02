# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Shared image and video prefill for LLaVA-based decoders."""

from gptqmodel_torch.encoder_traits import EncoderInputTraits
from gptqmodel_torch.execution_traits import MEDIA_FORWARD
from gptqmodel_torch.text_traits import PAGED_TEXT

from ..native.llava.modeling_llava import LlavaForConditionalGeneration
from ..runtime import can_return_tuple, slice_logits_to_keep


class LlavaImageVideoModel:
    input_modalities = ("image", "video", "text")

    @can_return_tuple
    def forward(self, input_ids=None, pixel_values=None, pixel_values_videos=None, image_sizes=None,
                batch_num_images=None, inputs_embeds=None, vision_feature_layer=None, vision_feature_select_strategy=None,
                mm_encoder_outputs=None, **kwargs):
        image = (mm_encoder_outputs or {}).get("image")
        video = (mm_encoder_outputs or {}).get("video")
        if pixel_values is not None:
            if image is not None:
                raise ValueError("Supply one image representation")
            image = self.get_image_features(
                pixel_values, image_sizes=image_sizes, batch_num_images=batch_num_images,
                vision_feature_layer=vision_feature_layer, vision_feature_select_strategy=vision_feature_select_strategy,
            )
        if pixel_values_videos is not None:
            if video is not None:
                raise ValueError("Supply one video representation")
            video = self.get_video_features(pixel_values_videos, vision_feature_layer, vision_feature_select_strategy)
        if video is not None:
            if inputs_embeds is None:
                inputs_embeds = self.get_input_embeddings()(input_ids)
            token = self.config.video_token_id
            if input_ids is None:
                mask = inputs_embeds.eq(self.get_input_embeddings().weight[token]).all(-1)
            else:
                mask = input_ids.eq(token)
            features = video.pooler_output
            if mask.sum() * inputs_embeds.size(-1) != features.numel():
                raise ValueError("Video feature count does not match the number of video tokens")
            inputs_embeds = inputs_embeds.masked_scatter(mask[..., None], features.to(inputs_embeds))
            input_ids = None
        result = self.decode_images(input_ids, inputs_embeds, image, **kwargs)
        if video is not None:
            result["video_outputs"] = video
        return result


class LlavaImageVideoForConditionalGeneration(LlavaForConditionalGeneration):
    image_inputs = EncoderInputTraits("pixel_values", ("image_sizes", "batch_num_images"))
    video_inputs = EncoderInputTraits("pixel_values_videos")

    forward_traits = MEDIA_FORWARD
    text_traits = PAGED_TEXT
    input_modalities = ("image", "video", "text")

    def get_image_features(self, pixel_values, image_sizes, batch_num_images=None, **kwargs):
        return self.model.get_image_features(pixel_values, image_sizes=image_sizes, batch_num_images=batch_num_images, **kwargs)

    def get_video_features(self, pixel_values_videos, **kwargs):
        return self.model.get_video_features(pixel_values_videos, **kwargs)

    @can_return_tuple
    def forward(self, input_ids=None, pixel_values=None, pixel_values_videos=None, image_sizes=None,
                batch_num_images=None, attention_mask=None, position_ids=None, cache=None, inputs_embeds=None,
                labels=None, use_cache=None, logits_to_keep=0, mm_encoder_outputs=None, **kwargs):
        result = self.model(
            input_ids=input_ids, pixel_values=pixel_values, pixel_values_videos=pixel_values_videos,
            image_sizes=image_sizes, batch_num_images=batch_num_images, attention_mask=attention_mask,
            position_ids=position_ids, cache=cache, inputs_embeds=inputs_embeds, use_cache=use_cache,
            mm_encoder_outputs=mm_encoder_outputs, return_dict=True, **kwargs,
        )
        logits = self.lm_head(slice_logits_to_keep(result.last_hidden_state, logits_to_keep))
        loss = None if labels is None else self.loss_function(
            logits=logits, labels=labels, vocab_size=logits.shape[-1], **kwargs,
        )
        return self.output_type(loss=loss, logits=logits, cache=result.cache, hidden_states=result.hidden_states,
                                attentions=result.attentions, image_outputs=result.image_outputs, video_outputs=result.video_outputs)
