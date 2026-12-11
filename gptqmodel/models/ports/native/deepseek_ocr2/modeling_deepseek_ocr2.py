# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""DeepSeek OCR2 patch encoder, visual queries and expert decoder."""

from dataclasses import dataclass
import torch
from torch import nn
from transformers import initialization as init
from transformers.generation import GenerationMixin
from transformers.modeling_outputs import (
    BaseModelOutputWithPooling,
    BaseModelOutput,
    MultimodalMoeBaseModelOutputWithPast,
    MultimodalMoeCausalLMOutputWithPast,
)
from transformers.utils.generic import can_return_tuple, merge_with_config_defaults
from transformers.utils.output_capturing import capture_outputs, OutputRecorder
from transformers.modeling_utils import slice_logits_to_keep
from ..auto import NativePreTrainedModel
from ..deepseek_v2.modeling_deepseek_v2 import DeepseekV2Moe, DeepseekV2TopkRouter
from ..deepseek_v3.modeling_deepseek_v3 import DeepseekV3DecoderLayer, DeepseekV3Model, DeepseekV3PreTrainedModel
from ..deepseek_vl.modeling_deepseek_vl import ImageTokenDecoder, ImageTokenGeneration
from ..got_ocr2.modeling_got_ocr2 import GotOcr2VisionEncoder
from ..llama.modeling_llama import LlamaAttention, LlamaMLP, LlamaRMSNorm, LlamaRotaryEmbedding
from ..qwen2.modeling_qwen2 import Qwen2DecoderLayer, Qwen2RotaryEmbedding, Qwen2RMSNorm, Qwen2Attention
from .configuration_deepseek_ocr2 import (
    DeepseekOcr2Config,
    DeepseekOcr2TextConfig,
    DeepseekOcr2VisionConfig,
    DeepseekOcr2VisionEncoderConfig,
    DeepseekOcr2SamVisionConfig,
)


@dataclass
class DeepseekOcr2ModelOutputWithPooling(BaseModelOutputWithPooling):
    local_last_hidden_state: torch.Tensor | None = None
    local_hidden_states: tuple | None = None
    local_attentions: tuple | None = None


class DeepseekOcr2ModelOutputWithPast(MultimodalMoeBaseModelOutputWithPast):
    pass


class DeepseekOcr2CausalLMOutputWithPast(MultimodalMoeCausalLMOutputWithPast):
    pass


class DeepseekOcr2SamVisionProj(nn.Module):
    def __init__(self, config):
        super().__init__()
        c1, c2 = config.downsample_channels
        self.conv1 = nn.Conv2d(config.output_channels, c1, 3, stride=2, padding=1, bias=False)
        self.conv2 = nn.Conv2d(c1, c2, 3, stride=2, padding=1, bias=False)

    def forward(self, x):
        return self.conv2(self.conv1(x))


class DeepseekOcr2SamVisionEncoder(GotOcr2VisionEncoder):
    @classmethod
    def _can_set_experts_implementation(cls):
        return True

    @classmethod
    def _can_set_attn_implementation(cls):
        return True

    config_class = DeepseekOcr2SamVisionConfig

    def __init__(self, config):
        super().__init__(config)
        for layer in self.layers:
            layer.self_attn.dispatch_sdpa = config._attn_implementation == "sdpa"
        self.proj = DeepseekOcr2SamVisionProj(config)
        self.post_init()

    @merge_with_config_defaults
    @capture_outputs(tie_last_hidden_states=False)
    def forward(self, pixel_values, **kwargs):
        return BaseModelOutput(last_hidden_state=self.proj(self.encode(pixel_values)))


class DeepseekOcr2VisionEncoder(NativePreTrainedModel):
    @classmethod
    def _can_set_experts_implementation(cls):
        return True

    config_class = DeepseekOcr2VisionEncoderConfig
    _supports_sdpa = True
    _can_record_outputs = {"hidden_states": Qwen2DecoderLayer, "attentions": Qwen2Attention}

    def __init__(self, config):
        super().__init__(config)
        self.layers = nn.ModuleList(Qwen2DecoderLayer(config, i) for i in range(config.layers_hidden))
        self.norm = Qwen2RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.rotary_emb = Qwen2RotaryEmbedding(config)
        self.post_init()

    @merge_with_config_defaults
    @capture_outputs
    def forward(self, inputs_embeds, num_patches, position_ids=None, **kwargs):
        length = inputs_embeds.size(1)
        sequence = torch.arange(length, device=inputs_embeds.device)
        visible = (sequence[None, :] < num_patches) | (sequence[None, :] <= sequence[:, None])
        mask = visible[None, None].expand(inputs_embeds.size(0), -1, -1, -1)
        if self.config._attn_implementation == "eager":
            mask = (~mask).to(inputs_embeds.dtype) * torch.finfo(inputs_embeds.dtype).min
        if position_ids is None:
            position_ids = sequence[None]
        rotary = self.rotary_emb(inputs_embeds, position_ids)
        hidden = inputs_embeds
        for layer in self.layers:
            hidden = layer(
                hidden, attention_mask=mask, position_ids=position_ids, position_embeddings=rotary, **kwargs
            )
        return BaseModelOutput(last_hidden_state=self.norm(hidden))


class DeepseekOcr2VisionModel(NativePreTrainedModel):
    @classmethod
    def _can_set_experts_implementation(cls):
        return True

    config_class = DeepseekOcr2VisionConfig
    _supports_sdpa = True

    def __init__(self, config):
        super().__init__(config)
        self.sam_encoder = DeepseekOcr2SamVisionEncoder(config.sam_config)
        self.vision_encoder = DeepseekOcr2VisionEncoder(config.encoder_config)
        d = config.encoder_config.hidden_size
        self.query_768_resolution = nn.Embedding(144, d)
        self.query_1024_resolution = nn.Embedding(256, d)
        self.post_init()

    @can_return_tuple
    def forward(self, pixel_values, **kwargs):
        x = self.sam_encoder(pixel_values).last_hidden_state.flatten(2).transpose(1, 2)
        queries = self.query_1024_resolution if x.size(1) == 256 else self.query_768_resolution
        query = queries.weight.expand(x.size(0), -1, -1)
        features = self.vision_encoder(inputs_embeds=torch.cat((x, query), dim=1), num_patches=x.size(1), **kwargs)
        return BaseModelOutputWithPooling(
            last_hidden_state=features.last_hidden_state[:, x.size(1) :],
            hidden_states=features.hidden_states,
            attentions=features.attentions,
        )


class DeepseekOcr2TextDecoderLayer(DeepseekV3DecoderLayer):
    attention_class = LlamaAttention
    norm_class = LlamaRMSNorm
    mlp_class = LlamaMLP
    moe_class = DeepseekV2Moe


class DeepseekOcr2TextPreTrainedModel(DeepseekV3PreTrainedModel):
    _keep_in_fp32_modules_strict = ["router.weight"]

    config_class = DeepseekOcr2TextConfig
    _no_split_modules = ["DeepseekOcr2TextDecoderLayer"]
    _can_record_outputs = {
        "hidden_states": DeepseekOcr2TextDecoderLayer,
        "attentions": LlamaAttention,
        "router_logits": OutputRecorder(DeepseekV2TopkRouter, index=0),
    }


class DeepseekOcr2TextModel(DeepseekOcr2TextPreTrainedModel, DeepseekV3Model):
    layer_class = DeepseekOcr2TextDecoderLayer
    rotary_class = LlamaRotaryEmbedding
    norm_class = LlamaRMSNorm


class DeepseekOcr2PreTrainedModel(NativePreTrainedModel):
    @classmethod
    def _can_set_experts_implementation(cls):
        return True

    config_class = DeepseekOcr2Config
    input_modalities = ("image", "text")
    base_model_prefix = "model"
    supports_gradient_checkpointing = True
    _supports_sdpa = True


class DeepseekOcr2Model(ImageTokenDecoder, DeepseekOcr2PreTrainedModel):
    output_type = DeepseekOcr2ModelOutputWithPast
    image_type = DeepseekOcr2ModelOutputWithPooling
    vision_type = DeepseekOcr2VisionModel
    text_type = DeepseekOcr2TextModel

    def __init__(self, config):
        super().__init__(config)
        self.vision_tower = self.vision_type(config.vision_config)
        d = config.text_config.hidden_size
        self.multi_modal_projector = nn.Linear(self.projection_width(config), d)
        self.view_separator = nn.Parameter(torch.randn(d) * d**-0.5)
        self.language_model = self.text_type(config.text_config)
        self.post_init()

    def projection_width(self, config):
        return config.vision_config.encoder_config.hidden_size

    def combine_views(self, global_view, local_views, grid):
        return torch.cat((*local_views, global_view, self.view_separator[None]), dim=0)

    def encode_views(self, pixel_values, pixel_values_local, num_local_patches, patches_grid, **kwargs):
        global_out = self.vision_tower(pixel_values, **kwargs)
        projected = self.multi_modal_projector(global_out.last_hidden_state)
        local = None
        tiles = [()] * len(projected)
        if pixel_values_local is not None and pixel_values_local.size(0):
            local = self.vision_tower(pixel_values_local, **kwargs)
            counts = num_local_patches.tolist() if torch.is_tensor(num_local_patches) else num_local_patches
            tiles = self.multi_modal_projector(local.last_hidden_state).split(counts)
        grids = patches_grid if patches_grid is not None else [None] * len(projected)
        groups = [
            self.combine_views(global_view, local_views, grid)
            for global_view, local_views, grid in zip(projected, tiles, grids)
        ]
        return self.image_type(
            last_hidden_state=global_out.last_hidden_state,
            pooler_output=groups,
            hidden_states=global_out.hidden_states,
            attentions=global_out.attentions,
            local_last_hidden_state=None if local is None else local.last_hidden_state,
            local_hidden_states=None if local is None else local.hidden_states,
            local_attentions=None if local is None else local.attentions,
        )

    def get_image_features(self, pixel_values, pixel_values_local=None, num_local_patches=None, **kwargs):
        return self.encode_views(pixel_values, pixel_values_local, num_local_patches, None, **kwargs)

    @can_return_tuple
    def forward(
        self,
        input_ids=None,
        pixel_values=None,
        pixel_values_local=None,
        num_local_patches=None,
        attention_mask=None,
        position_ids=None,
        cache=None,
        inputs_embeds=None,
        use_cache=None,
        mm_encoder_outputs=None,
        **kwargs,
    ):
        image = (mm_encoder_outputs or {}).get("image")
        if pixel_values is not None:
            if image is not None:
                raise ValueError("Supply one image representation")
            image = self.get_image_features(pixel_values, pixel_values_local, num_local_patches)
        return self.decode_images(
            input_ids,
            inputs_embeds,
            image,
            attention_mask=attention_mask,
            position_ids=position_ids,
            cache=cache,
            use_cache=use_cache,
            **kwargs,
        )


class DeepseekOcr2ForConditionalGeneration(ImageTokenGeneration, DeepseekOcr2PreTrainedModel, GenerationMixin):
    decoder_type = DeepseekOcr2Model
    output_type = DeepseekOcr2CausalLMOutputWithPast

    def get_image_features(self, pixel_values, pixel_values_local=None, num_local_patches=None, **kwargs):
        return self.model.get_image_features(pixel_values, pixel_values_local, num_local_patches, **kwargs)

    @can_return_tuple
    def forward(
        self,
        input_ids=None,
        pixel_values=None,
        pixel_values_local=None,
        num_local_patches=None,
        attention_mask=None,
        position_ids=None,
        cache=None,
        inputs_embeds=None,
        labels=None,
        use_cache=None,
        logits_to_keep=0,
        mm_encoder_outputs=None,
        **kwargs,
    ):
        out = self.model(
            input_ids=input_ids,
            pixel_values=pixel_values,
            pixel_values_local=pixel_values_local,
            num_local_patches=num_local_patches,
            attention_mask=attention_mask,
            position_ids=position_ids,
            cache=cache,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            mm_encoder_outputs=mm_encoder_outputs,
            return_dict=True,
            **kwargs,
        )
        logits = self.lm_head(slice_logits_to_keep(out.last_hidden_state, logits_to_keep))
        loss = (
            None
            if labels is None
            else self.loss_function(logits=logits, labels=labels, vocab_size=logits.size(-1), **kwargs)
        )
        return self.output_type(
            loss=loss,
            logits=logits,
            cache=out.cache,
            hidden_states=out.hidden_states,
            attentions=out.attentions,
            router_logits=out.router_logits,
            image_outputs=out.image_outputs,
        )


__all__ = [
    "DeepseekOcr2ForConditionalGeneration",
    "DeepseekOcr2Model",
    "DeepseekOcr2PreTrainedModel",
    "DeepseekOcr2TextModel",
    "DeepseekOcr2TextPreTrainedModel",
    "DeepseekOcr2VisionModel",
]
