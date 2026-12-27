# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""OneVision image and video conditioning over the local LLaVA decoder."""

import torch
from torch.nn import functional as F

from ..llava_next.geometry import tile_grid
from ..llava_next.modeling import LlavaNextConfig, LlavaNextModel, checkpoint_key
from ..native.llava.modeling_llava import LlavaForConditionalGeneration
from ..runtime import BaseModelOutputWithPooling, SubConfigSpec, can_return_tuple, slice_logits_to_keep
from .geometry import image_layout


__all__ = ["LlavaOnevisionConfig", "LlavaOnevisionForConditionalGeneration", "checkpoint_key"]


class LlavaOnevisionConfig(LlavaNextConfig):
    model_type = "llava_onevision"
    attribute_map = {"image_token_id": "image_token_index", "video_token_id": "video_token_index"}
    sub_configs_defaults = {
        "vision_config": SubConfigSpec(
            config_class=LlavaNextConfig.sub_configs_defaults["vision_config"].config_class,
            model_type="siglip_vision_model",
            init_kwargs={"image_size": 384, "patch_size": 14, "hidden_size": 1152, "intermediate_size": 4304,
                         "num_attention_heads": 16, "num_hidden_layers": 26, "vision_use_head": False},
        ),
        "text_config": SubConfigSpec(
            config_class=LlavaNextConfig.sub_configs_defaults["text_config"].config_class, model_type="qwen2",
        ),
    }
    image_token_index: int = 151646
    video_token_index: int = 151647
    vision_feature_layer: int | list[int] = -1
    vision_feature_select_strategy: str = "full"
    vision_aspect_ratio: str = "anyres_max_9"

    def __post_init__(self, **kwargs):
        default_grid = self.image_grid_pinpoints is None
        super().__post_init__(**kwargs)
        if default_grid:
            tile = self.vision_config.image_size
            self.image_grid_pinpoints = [[h * tile, w * tile] for h in range(1, 7) for w in range(1, 7)]
        value = self.vision_aspect_ratio.removeprefix("anyres_max_")
        self.max_image_tiles = int(value) if value.isdecimal() else None


class LlavaOnevisionModel(LlavaNextModel):
    config_class = LlavaOnevisionConfig
    input_modalities = ("image", "video", "text")

    def _newline(self, features):
        if self.image_newline is None:
            return features
        line = self.image_newline.to(features).expand(*features.shape[:-2], 1, -1)
        return torch.cat((features, line), dim=-2)

    def get_image_features(self, pixel_values, image_sizes, batch_num_images=None, vision_feature_layer=None,
                           vision_feature_select_strategy=None, **kwargs):
        sizes = torch.as_tensor(image_sizes).tolist()
        tiles = self.config.vision_config.image_size
        patches = tiles // self.config.vision_config.patch_size
        grouped = [1] * len(sizes) if batch_num_images is None else torch.as_tensor(batch_num_images).reshape(-1).tolist()
        if sum(grouped) != len(sizes):
            raise ValueError("Image group counts do not match image sizes")
        singles = [count == 1 for count in grouped for _ in range(count)]
        grids = [tile_grid(size, self.config.image_grid_pinpoints, tiles) if single else None
                 for size, single in zip(sizes, singles, strict=True)]
        counts = [1 if grid is None else 1 + grid[0] * grid[1] for grid in grids]
        if pixel_values.ndim != 5 or not counts or pixel_values.size(0) != len(counts) or pixel_values.size(1) < max(counts):
            raise ValueError("Image sizes do not match the OneVision tile tensor")
        tiles = torch.cat([pixels[:n] for pixels, n in zip(pixel_values, counts, strict=True)])
        strategy = vision_feature_select_strategy or self.config.vision_feature_select_strategy
        features = self._project_tiles(tiles, vision_feature_layer, strategy)
        packed = []
        for group, size, grid in zip(features.split(counts), sizes, grids, strict=True):
            base = group[0]
            if grid is None:
                packed.append(self._newline(base))
                continue
            rows, cols = grid
            spatial = group[1:].reshape(rows, cols, patches, patches, -1)
            spatial = spatial.permute(0, 2, 1, 3, 4).flatten(0, 1).flatten(1, 2)
            y, x, dims = image_layout(size, grid, patches, self.config.max_image_tiles)
            spatial = spatial[y, x]
            if spatial.shape[:2] != dims:
                spatial = F.interpolate(spatial.permute(2, 0, 1)[None], size=dims, mode="bilinear",
                                        align_corners=False)[0].permute(1, 2, 0)
            packed.append(torch.cat((base, self._newline(spatial).flatten(0, 1)), dim=0))
        return BaseModelOutputWithPooling(pooler_output=packed)

    def get_video_features(self, pixel_values_videos, vision_feature_layer=None,
                           vision_feature_select_strategy=None, **kwargs):
        batch, frames, *shape = pixel_values_videos.shape
        strategy = vision_feature_select_strategy or self.config.vision_feature_select_strategy
        features = self._project_tiles(pixel_values_videos.reshape(batch * frames, *shape), vision_feature_layer, strategy)
        patches = self.config.vision_config.image_size // self.config.vision_config.patch_size
        side = (patches + 1) // 2
        state = features.reshape(batch * frames, patches, patches, -1).permute(0, 3, 1, 2)
        state = F.interpolate(state, size=(side, side), mode="bilinear", align_corners=False)
        pooled = state.permute(0, 2, 3, 1).reshape(batch, frames * side ** 2, -1)
        return BaseModelOutputWithPooling(pooler_output=self._newline(pooled))

    @can_return_tuple
    def forward(self, input_ids=None, pixel_values=None, pixel_values_videos=None, image_sizes=None,
                batch_num_images=None, inputs_embeds=None, vision_feature_layer=None, vision_feature_select_strategy=None,
                mm_encoder_outputs=None, **kwargs):
        image = (mm_encoder_outputs or {}).get("image")
        video = (mm_encoder_outputs or {}).get("video")
        if pixel_values is not None:
            if image is not None:
                raise ValueError("Supply one image representation")
            image = self.get_image_features(pixel_values, image_sizes, batch_num_images, vision_feature_layer,
                                            vision_feature_select_strategy)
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


class LlavaOnevisionForConditionalGeneration(LlavaForConditionalGeneration):
    config_class = LlavaOnevisionConfig
    decoder_type = LlavaOnevisionModel
    input_modalities = ("image", "video", "text")

    def get_image_features(self, pixel_values, image_sizes, batch_num_images=None, **kwargs):
        return self.model.get_image_features(pixel_values, image_sizes, batch_num_images, **kwargs)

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
        loss = None if labels is None else self.loss_function(logits=logits, labels=labels, vocab_size=logits.shape[-1])
        return self.output_type(loss=loss, logits=logits, cache=result.cache, hidden_states=result.hidden_states,
                                attentions=result.attentions, image_outputs=result.image_outputs, video_outputs=result.video_outputs)
