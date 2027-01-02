# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Packed vision patches, spatial short convolutions, and a Liquid language decoder."""

import math

import torch
from torch import nn

from gptqmodel.capabilities import FLASH, SDPA_FLEX
from gptqmodel_torch.activations import ACT2FN
from gptqmodel_torch.encoder_traits import EncoderInputTraits
from gptqmodel_torch.execution_traits import MEDIA_FORWARD
from gptqmodel_torch.text_traits import PAGED_TEXT

from ...runtime import (
    BaseModelOutputWithPooling,
    GenerationMixin,
    MultimodalBaseModelOutputWithPast,
    MultimodalCausalLMOutputWithPast,
    can_return_tuple,
    capture_outputs,
    slice_logits_to_keep,
)
from ...runtime import initialization as init
from ..auto import NativeModelBase
from ..gemma3.modeling_gemma3 import apply_rotary_pos_emb, eager_attn_forward
from ..lfm2.modeling_lfm2 import Lfm2MLP, Lfm2RMSNorm
from ..lfm3.modeling_lfm3 import Lfm3Model
from .configuration_lfm3_vl import Lfm3VlConfig, Lfm3VlVisionConfig


def patch_coordinates(grid, merge, device):
    frames = []
    for t, h, w in grid:
        coords = torch.cartesian_prod(torch.arange(h, device=device), torch.arange(w, device=device))
        coords = coords.view(h // merge, merge, w // merge, merge, 2).transpose(1, 2).reshape(-1, 2)
        frames.append(coords.repeat(t, 1))
    return torch.cat(frames)


class AxialRotaryEmbedding(nn.Module):
    def __init__(self, head_dim, theta):
        super().__init__()
        self.width = head_dim // 2
        self.theta = theta
        freq = self.frequencies(torch.device("cpu"))
        self.register_buffer("inv_freq", freq, persistent=False)
        self.register_buffer("original_inv_freq", freq.clone(), persistent=False)

    def rebuild_non_persistent_buffers(self):
        freq = self.frequencies(torch.device("cpu"))
        return {"inv_freq": freq, "original_inv_freq": freq.clone()}

    def frequencies(self, device=None):
        return (self.theta ** (torch.arange(0, self.width, 2, device=device).float() / self.width)).reciprocal()

    def forward(self, x, position_ids):
        if self.inv_freq.is_meta:
            self.inv_freq = self.frequencies(x.device)
            self.original_inv_freq = self.inv_freq.clone()
        angles = (position_ids.unsqueeze(-1) * self.inv_freq).flatten(-2)
        angles = torch.cat((angles, angles), dim=-1)
        return angles.cos().to(x.dtype), angles.sin().to(x.dtype)


class Lfm3VlVisionShortConv(nn.Module):
    def __init__(self, c):
        super().__init__()
        h = c.hidden_size
        self.merge = c.spatial_merge_size
        self.in_proj = nn.Linear(h, 3 * h, bias=False)
        self.spatial_conv = nn.Conv2d(h, h, c.conv_kernel_size, groups=h, padding=c.conv_kernel_size // 2, bias=False)
        self.out_proj = nn.Linear(h, h, bias=False)

    def forward(self, x, grid):
        b, g, v = self.in_proj(x).chunk(3, -1)
        outputs = []
        m = self.merge
        for part, (t, h, w) in zip((b * v).split([math.prod(s) for s in grid]), grid):
            d = part.size(-1)
            raster = part.view(t, h // m, w // m, m, m, d).transpose(2, 3).reshape(t, h, w, d)
            convolved = self.spatial_conv(raster.permute(0, 3, 1, 2)).permute(0, 2, 3, 1)
            outputs.append(convolved.reshape(t, h // m, m, w // m, m, d).transpose(2, 3).reshape(-1, d))
        return self.out_proj(g * torch.cat(outputs))


class Lfm3VlVisionAttn(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.config = c
        self.head_dim = c.hidden_size // c.attn_heads
        self.kv_groups = c.attn_heads // c.kv_heads
        self.scaling = self.head_dim**-0.5
        self.is_causal = False
        self.q = nn.Linear(c.hidden_size, c.hidden_size, bias=False)
        width = c.kv_heads * self.head_dim
        self.k = nn.Linear(c.hidden_size, width, bias=False)
        self.v = nn.Linear(c.hidden_size, width, bias=False)
        self.out = nn.Linear(c.hidden_size, c.hidden_size, bias=False)
        self.q_norm = Lfm2RMSNorm(self.head_dim, eps=c.norm_eps)
        self.k_norm = Lfm2RMSNorm(self.head_dim, eps=c.norm_eps)

    def forward(self, x, sizes, position_embeddings, **kwargs):
        def project(proj):
            return proj(x).reshape(len(x), -1, self.head_dim)

        q, k = apply_rotary_pos_emb(
            self.q_norm(project(self.q)), self.k_norm(project(self.k)), *position_embeddings, unsqueeze_dim=1
        )
        q, k, v = (z.transpose(0, 1).unsqueeze(0).split(sizes, dim=2) for z in (q, k, project(self.v)))
        fn = self.config.attention_plan.kernel or eager_attn_forward
        values, weights = zip(
            *(fn(self, a, b, c, None, scaling=self.scaling, is_causal=False, **kwargs) for a, b, c in zip(q, k, v))
        )
        return self.out(torch.cat(values, dim=1).reshape(len(x), -1)), weights


class Lfm3VlVisionLayer(nn.Module):
    def __init__(self, c, index):
        super().__init__()
        self.is_conv = c.layer_types[index] == "conv"
        if self.is_conv:
            self.conv = Lfm3VlVisionShortConv(c)
        else:
            self.self_attn = Lfm3VlVisionAttn(c)
        self.mlp = Lfm2MLP(c)
        self.operator_norm = Lfm2RMSNorm(c.hidden_size, eps=c.norm_eps)
        self.ffn_norm = Lfm2RMSNorm(c.hidden_size, eps=c.norm_eps)

    def forward(self, x, grid, sizes, positions, **kwargs):
        y = self.operator_norm(x)
        x = x + (self.conv(y, grid) if self.is_conv else self.self_attn(y, sizes, positions, **kwargs)[0])
        return x + self.mlp(self.ffn_norm(x))


class Lfm3VlModelBase(NativeModelBase):
    config_class = Lfm3VlConfig
    base_model_prefix = "model"
    attn_features = SDPA_FLEX | FLASH
    input_modalities = ("text", "image", "video")

    def _init_weights(self, module):
        if isinstance(module, AxialRotaryEmbedding):
            freq = module.frequencies(module.inv_freq.device)
            init.copy_(module.inv_freq, freq)
            init.copy_(module.original_inv_freq, freq)
        else:
            super()._init_weights(module)


class Lfm3VlVisionModel(Lfm3VlModelBase):
    config_class = Lfm3VlVisionConfig
    input_modalities = ("image", "video")
    _can_record_outputs = {"hidden_states": Lfm3VlVisionLayer, "attentions": Lfm3VlVisionAttn}

    def __init__(self, config):
        super().__init__(config)
        c = config
        self.patch_embed = nn.Linear(
            c.in_channels * c.patch_size**2 * c.temporal_patch_size, c.hidden_size, bias=False
        )
        self.rotary_emb = AxialRotaryEmbedding(c.hidden_size // c.attn_heads, c.rope_parameters["rope_theta"])
        self.embedding_norm = Lfm2RMSNorm(c.hidden_size, eps=c.norm_eps)
        self.layers = nn.ModuleList(Lfm3VlVisionLayer(c, i) for i in range(c.layers_hidden))
        self.post_init()

    @capture_outputs
    def forward(self, pixel_values, grid_thw, **kwargs):
        x = self.embedding_norm(self.patch_embed(pixel_values.to(self.patch_embed.weight.dtype)))
        grid = grid_thw.tolist()
        coords = patch_coordinates(grid, self.config.spatial_merge_size, x.device)
        positions = self.rotary_emb(x, coords)
        sizes = [h * w for t, h, w in grid for _ in range(t)]
        for layer in self.layers:
            x = layer(x, grid, sizes, positions, **kwargs)
        return BaseModelOutputWithPooling(last_hidden_state=x)


class Lfm3VlMultiModalProjector(nn.Module):
    def __init__(self, c):
        super().__init__()
        width = c.vision_config.hidden_size
        self.layer_norm = nn.LayerNorm(width, eps=1e-6)
        self.linear_1 = nn.Linear(
            width * c.vision_config.spatial_merge_size**2, c.projector_hidden_size, bias=c.projector_bias
        )
        self.act = ACT2FN[c.projector_hidden_act]
        self.linear_2 = nn.Linear(c.projector_hidden_size, c.text_config.hidden_size, bias=c.projector_bias)

    def forward(self, x):
        return self.linear_2(self.act(self.linear_1(self.layer_norm(x).reshape(-1, self.linear_1.in_features))))


class Lfm3VlModelOutputWithPast(MultimodalBaseModelOutputWithPast):
    @property
    def image_hidden_states(self):
        return self.image_outputs.pooler_output if self.image_outputs is not None else None

    @property
    def video_hidden_states(self):
        return self.video_outputs.pooler_output if self.video_outputs is not None else None


class Lfm3VlCausalLMOutputWithPast(MultimodalCausalLMOutputWithPast):
    image_hidden_states = Lfm3VlModelOutputWithPast.image_hidden_states
    video_hidden_states = Lfm3VlModelOutputWithPast.video_hidden_states


class Lfm3VlModel(Lfm3VlModelBase):
    image_inputs = EncoderInputTraits("pixel_values", ("image_grid_thw",))
    video_inputs = EncoderInputTraits("pixel_values_videos", ("video_grid_thw",))

    output_class = Lfm3VlModelOutputWithPast

    def __init__(self, config):
        super().__init__(config)
        self.language_model = Lfm3Model(config.text_config)
        self.vision_tower = Lfm3VlVisionModel(config.vision_config)
        self.multi_modal_projector = Lfm3VlMultiModalProjector(config)
        self.post_init()

    def get_input_embeddings(self):
        return self.language_model.token_embedding

    def set_input_embeddings(self, value):
        self.language_model.token_embedding = value

    def embed_input_ids(self, input_ids):
        return self.get_input_embeddings()(input_ids)

    def project(self, x):
        return self.multi_modal_projector(x)

    @can_return_tuple
    def get_image_features(self, pixel_values, image_grid_thw, **kwargs):
        out = self.vision_tower(pixel_values, grid_thw=image_grid_thw, return_dict=True, **kwargs)
        sizes = image_grid_thw.prod(-1) // self.config.vision_config.spatial_merge_size**2
        out.pooler_output = self.project(out.last_hidden_state).split(sizes.tolist())
        return out

    @can_return_tuple
    def get_video_features(self, pixel_values_videos, video_grid_thw, **kwargs):
        return self.get_image_features(pixel_values_videos, video_grid_thw, **kwargs)

    def get_placeholder_mask(self, input_ids, inputs_embeds, image_features=None, video_features=None):
        masks = []
        for token, features in (
            (self.config.image_token_id, image_features),
            (self.config.video_token_id, video_features),
        ):
            if input_ids is None:
                embedding = self.get_input_embeddings()(torch.tensor(token, device=inputs_embeds.device))
                mask = (inputs_embeds == embedding).all(-1)
            else:
                mask = input_ids == token
            mask = mask.unsqueeze(-1)
            if features is not None and mask.sum() * inputs_embeds.shape[-1] != features.numel():
                raise ValueError("Visual token count and encoded feature count differ")
            masks.append(mask)
        return tuple(masks)

    @can_return_tuple
    def forward(
        self,
        input_ids=None,
        attention_mask=None,
        position_ids=None,
        cache=None,
        inputs_embeds=None,
        pixel_values=None,
        image_grid_thw=None,
        pixel_values_videos=None,
        video_grid_thw=None,
        use_cache=None,
        mm_encoder_outputs=None,
        **kwargs,
    ):
        if (input_ids is None) == (inputs_embeds is None):
            raise ValueError("Specify exactly one of input_ids and inputs_embeds")
        x = self.embed_input_ids(input_ids) if inputs_embeds is None else inputs_embeds
        outputs = dict(mm_encoder_outputs or {})
        for modality, pixels, grid, fn in (
            ("image", pixel_values, image_grid_thw, self.get_image_features),
            ("video", pixel_values_videos, video_grid_thw, self.get_video_features),
        ):
            if pixels is not None and modality not in outputs:
                outputs[modality] = fn(pixels, grid, return_dict=True, **kwargs)
            if modality in outputs:
                features = torch.cat(outputs[modality].pooler_output).to(x)
                masks = self.get_placeholder_mask(input_ids, x, **{modality + "_features": features})
                x = x.masked_scatter(masks[modality == "video"], features)
        text = self.language_model(
            inputs_embeds=x,
            attention_mask=attention_mask,
            position_ids=position_ids,
            cache=cache,
            use_cache=use_cache,
            return_dict=True,
            **kwargs,
        )
        return self.output_class(**text, image_outputs=outputs.get("image"), video_outputs=outputs.get("video"))


class Lfm3VlForConditionalGeneration(Lfm3VlModelBase, GenerationMixin):
    image_inputs = EncoderInputTraits("pixel_values", ("image_grid_thw",))
    video_inputs = EncoderInputTraits("pixel_values_videos", ("video_grid_thw",))

    forward_traits = MEDIA_FORWARD
    text_traits = PAGED_TEXT
    model_class = Lfm3VlModel
    output_class = Lfm3VlCausalLMOutputWithPast
    _tied_weights_keys = {"lm_head.weight": "model.language_model.token_embedding.weight"}

    def __init__(self, config):
        super().__init__(config)
        self.model = self.model_class(config)
        self.lm_head = nn.Linear(config.text_config.hidden_size, config.text_config.vocab, bias=False)
        self.post_init()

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
        pixel_values=None,
        image_grid_thw=None,
        pixel_values_videos=None,
        video_grid_thw=None,
        labels=None,
        use_cache=None,
        logits_to_keep=0,
        mm_encoder_outputs=None,
        **kwargs,
    ):
        out = self.model(
            input_ids=input_ids,
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            position_ids=position_ids,
            cache=cache,
            pixel_values=pixel_values,
            image_grid_thw=image_grid_thw,
            pixel_values_videos=pixel_values_videos,
            video_grid_thw=video_grid_thw,
            use_cache=use_cache,
            mm_encoder_outputs=mm_encoder_outputs,
            return_dict=True,
            **kwargs,
        )
        logits = self.lm_head(slice_logits_to_keep(out.last_hidden_state, logits_to_keep))
        cap = self.config.text_config.final_logit_softcapping
        if cap:
            logits = (logits * self.config.text_config.output_multiplier / cap).tanh() * cap
        loss = (
            self.loss_function(logits=logits, labels=labels, vocab_size=self.config.text_config.vocab, **kwargs)
            if labels is not None
            else None
        )
        return self.output_class(
            loss=loss,
            logits=logits,
            cache=out.cache,
            hidden_states=out.hidden_states,
            attentions=out.attentions,
            image_outputs=out.image_outputs,
            video_outputs=out.video_outputs,
        )


__all__ = ["Lfm3VlForConditionalGeneration", "Lfm3VlModel", "Lfm3VlModelBase", "Lfm3VlVisionModel"]
