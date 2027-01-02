# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
import torch
from torch import nn

from gptqmodel.capabilities import SDPA
from gptqmodel_torch.encoder_traits import EncoderInputTraits
from gptqmodel_torch.execution_traits import MEDIA_FORWARD
from gptqmodel_torch.text_traits import PAGED_TEXT
from gptqmodel_torch.visual_tokens import validate_media_groups

from ..native.auto import NativeModelBase
from ..native.qwen3.modeling_qwen3 import Qwen3Model
from ..native.qwen3_vl.modeling_qwen3_vl import (
    Qwen3VLVisionAttn,
    Qwen3VLVisionPatchMerger,
    Qwen3VLVisionRotaryEmbedding,
)
from ..native.siglip.modeling_siglip import SiglipMLP
from ..runtime import (
    BaseModelOutputWithPooling,
    GenerationMixin,
    MultimodalBaseModelOutputWithPast,
    MultimodalCausalLMOutputWithPast,
    can_return_tuple,
    get_vision_position_ids,
)
from .configuration import LlavaOnevision15Config, LlavaOnevision15VisionConfig


class VisionBlock(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.input_layernorm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.post_attn_layernorm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.self_attn = Qwen3VLVisionAttn(config)
        self.mlp = SiglipMLP(config)

    def forward(self, x, boundaries, embeddings):
        x = x + self.self_attn(self.input_layernorm(x), boundaries, position_embeddings=embeddings)
        return x + self.mlp(self.post_attn_layernorm(x))


class LlavaOnevision15VisionModel(NativeModelBase):
    config_class = LlavaOnevision15VisionConfig
    attn_features = SDPA

    def __init__(self, config):
        super().__init__(config)
        self.patch_embed = nn.Module()
        self.patch_embed.proj = nn.Conv2d(
            config.in_channels, config.hidden_size, config.patch_size, stride=config.patch_size, bias=False
        )
        self.cls_embeddings = nn.Module()
        self.cls_embeddings.class_embedding = nn.Parameter(torch.empty(config.hidden_size))
        self.cls_embeddings.class_pos_emb = nn.Parameter(torch.empty(1, config.hidden_size // config.attn_heads // 2))
        self.rotary_pos_emb = Qwen3VLVisionRotaryEmbedding(config)
        self.pre_layernorm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.blocks = nn.ModuleList(VisionBlock(config) for _ in range(config.layers_hidden))
        self.merger = Qwen3VLVisionPatchMerger(config)
        self.merger.norm.eps = config.layer_norm_eps
        nn.init.normal_(self.cls_embeddings.class_embedding, std=config.hidden_size**-0.5)
        nn.init.normal_(self.cls_embeddings.class_pos_emb, std=config.hidden_size**-0.5)
        self.post_init()

    def forward(self, pixel_values, grid_thw, **kwargs):
        c = self.config
        patches = pixel_values.reshape(-1, c.in_channels, c.patch_size, c.patch_size)
        x = self.patch_embed.proj(patches.to(self.dtype)).flatten(1)
        positions = get_vision_position_ids(grid_thw, c.spatial_merge_size, kwargs=kwargs)
        cos, sin = self.rotary_pos_emb(x, positions)
        lengths = grid_thw[:, 1:].prod(-1).repeat_interleave(grid_thw[:, 0]).tolist()
        token = self.cls_embeddings.class_embedding.to(x)
        angle = self.cls_embeddings.class_pos_emb.repeat(1, 2).to(cos)

        def prepend(t, cls):
            return torch.cat([torch.cat((cls.reshape(1, -1), frame)) for frame in t.split(lengths)])

        x = self.pre_layernorm(prepend(x, token))
        embeddings = (prepend(cos, angle.cos()), prepend(sin, angle.sin()))
        boundaries = torch.tensor([0] + [n + 1 for n in lengths], device=x.device).cumsum(0, dtype=torch.int32)
        for block in self.blocks:
            x = block(x, boundaries, embeddings)
        x = torch.cat([frame[1:] for frame in x.split([n + 1 for n in lengths])])
        return BaseModelOutputWithPooling(last_hidden_state=x, pooler_output=self.merger(x))


class LlavaOnevision15Model(NativeModelBase):
    image_inputs = EncoderInputTraits("pixel_values", ("image_grid_thw",))
    video_inputs = EncoderInputTraits("pixel_values_videos", ("video_grid_thw",))

    config_class = LlavaOnevision15Config
    attn_features = SDPA

    def __init__(self, config):
        super().__init__(config)
        self.visual = LlavaOnevision15VisionModel(config.vision_config)
        self.language_model = Qwen3Model(config.text_config)
        self.post_init()

    def get_input_embeddings(self):
        return self.language_model.token_embedding

    def get_image_features(self, pixel_values, image_grid_thw, **kwargs):
        output = self.visual(pixel_values, image_grid_thw, **kwargs)
        sizes = image_grid_thw.prod(-1) // self.config.vision_config.spatial_merge_size**2
        output.pooler_output = output.pooler_output.split(sizes.tolist())
        return output

    def get_video_features(self, pixel_values_videos, video_grid_thw, **kwargs):
        return self.get_image_features(pixel_values_videos, video_grid_thw, **kwargs)

    def forward(
        self,
        input_ids=None,
        inputs_embeds=None,
        pixel_values=None,
        image_grid_thw=None,
        pixel_values_videos=None,
        video_grid_thw=None,
        mm_encoder_outputs=None,
        mm_token_type_ids=None,
        second_per_grid_ts=None,
        **kwargs,
    ):
        if inputs_embeds is None:
            inputs_embeds = self.get_input_embeddings()(input_ids)
        media = {} if mm_encoder_outputs is None else dict(mm_encoder_outputs)
        if pixel_values is not None and "image" not in media:
            media["image"] = self.get_image_features(pixel_values, image_grid_thw)
        if pixel_values_videos is not None and "video" not in media:
            media["video"] = self.get_video_features(pixel_values_videos, video_grid_thw)
        tokens = {"image": self.config.image_token_id, "video": self.config.video_token_id}
        for kind, output in media.items():
            token = tokens[kind]
            feats = torch.cat(output.pooler_output).to(inputs_embeds)
            if input_ids is None:
                embedding = self.get_input_embeddings().weight[token]
                mask = inputs_embeds.eq(embedding).all(-1)
            else:
                mask = input_ids.eq(token)
            validate_media_groups(
                mask, (part.size(0) for part in output.pooler_output),
                f"{kind} feature count does not match placeholder count",
            )
            inputs_embeds = inputs_embeds.masked_scatter(mask.unsqueeze(-1), feats)
        out = self.language_model(inputs_embeds=inputs_embeds, **kwargs)
        return MultimodalBaseModelOutputWithPast(
            **out, image_outputs=media.get("image"), video_outputs=media.get("video")
        )


class LlavaOnevision15ForConditionalGeneration(NativeModelBase, GenerationMixin):
    image_inputs = EncoderInputTraits("pixel_values", ("image_grid_thw",))
    video_inputs = EncoderInputTraits("pixel_values_videos", ("video_grid_thw",))

    forward_traits = MEDIA_FORWARD
    text_traits = PAGED_TEXT
    config_class = LlavaOnevision15Config
    attn_features = SDPA
    input_modalities = ("image", "video", "text")
    _tied_weights_keys = {"lm_head.weight": "model.language_model.token_embedding.weight"}

    def __init__(self, config):
        super().__init__(config)
        self.model = LlavaOnevision15Model(config)
        self.lm_head = nn.Linear(config.text_config.hidden_size, config.text_config.vocab, bias=False)
        self.post_init()

    def get_input_embeddings(self):
        return self.model.get_input_embeddings()

    def get_image_features(self, pixel_values, image_grid_thw=None, **kwargs):
        return self.model.get_image_features(pixel_values, image_grid_thw, **kwargs)

    def get_video_features(self, pixel_values_videos, video_grid_thw=None, **kwargs):
        return self.model.get_video_features(pixel_values_videos, video_grid_thw, **kwargs)

    @can_return_tuple
    def forward(
        self,
        input_ids=None,
        attention_mask=None,
        position_ids=None,
        cache=None,
        inputs_embeds=None,
        labels=None,
        use_cache=None,
        pixel_values=None,
        image_grid_thw=None,
        pixel_values_videos=None,
        video_grid_thw=None,
        mm_token_type_ids=None,
        mm_encoder_outputs=None,
        logits_to_keep=0,
        **kwargs,
    ):
        out = self.model(
            input_ids=input_ids,
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            position_ids=position_ids,
            cache=cache,
            use_cache=use_cache,
            pixel_values=pixel_values,
            image_grid_thw=image_grid_thw,
            pixel_values_videos=pixel_values_videos,
            video_grid_thw=video_grid_thw,
            mm_token_type_ids=mm_token_type_ids,
            mm_encoder_outputs=mm_encoder_outputs,
            **kwargs,
        )
        keep = slice(-logits_to_keep, None) if isinstance(logits_to_keep, int) else logits_to_keep
        logits = self.lm_head(out.last_hidden_state[:, keep])
        loss = (
            self.loss_function(logits=logits, labels=labels, vocab_size=logits.size(-1), **kwargs)
            if labels is not None
            else None
        )
        return MultimodalCausalLMOutputWithPast(
            logits=logits,
            loss=loss,
            cache=out.cache,
            hidden_states=out.hidden_states,
            attentions=out.attentions,
            image_outputs=out.image_outputs,
            video_outputs=out.video_outputs,
        )
