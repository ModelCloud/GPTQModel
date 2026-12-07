# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import torch
from torch import nn
from transformers import initialization as init
from gptqmodel_torch.activations import ACT2FN
from transformers.generation import GenerationMixin
from transformers.masking_utils import create_bidirectional_mask
from transformers.modeling_layers import GradientCheckpointingLayer
from transformers.modeling_outputs import (
    BaseModelOutputWithPooling,
    MultimodalBaseModelOutputWithPast,
    MultimodalCausalLMOutputWithPast,
)
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
from transformers.utils.generic import can_return_tuple, merge_with_config_defaults
from transformers.utils.output_capturing import capture_outputs

from ..auto import AutoModel, NativePreTrainedModel
from ..clip.modeling_clip import CLIPAttention, CLIPEncoder, CLIPEncoderLayer
from ..deepseek_vl.modeling_deepseek_vl import ImageTokenGeneration
from ..llama.modeling_llama import LlamaRMSNorm, eager_attention_forward
from .configuration_idefics2 import Idefics2Config, Idefics2PerceiverConfig, Idefics2VisionConfig


class Idefics2BaseModelOutputWithPast(MultimodalBaseModelOutputWithPast):
    pass


class Idefics2CausalLMOutputWithPast(MultimodalCausalLMOutputWithPast):
    pass


class Idefics2VisionEmbeddings(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.patch_size = config.patch_size
        self.side = config.image_size // self.patch_size
        self.patch_embedding = nn.Conv2d(
            config.num_channels, config.hidden_size, self.patch_size, stride=self.patch_size
        )
        self.position_embedding = nn.Embedding(self.side**2, config.hidden_size)

    def forward(self, pixel_values, patch_attention_mask):
        patches = self.patch_embedding(pixel_values).flatten(2).transpose(1, 2)
        heights = patch_attention_mask[:, :, 0].sum(-1).clamp_min(1)
        widths = patch_attention_mask[:, 0, :].sum(-1).clamp_min(1)
        rows = torch.arange(patch_attention_mask.size(1), device=patches.device)
        cols = torch.arange(patch_attention_mask.size(2), device=patches.device)
        buckets = torch.arange(1, self.side, device=patches.device).float() / self.side
        y = torch.bucketize(rows[None] / heights[:, None], buckets, right=True)
        x = torch.bucketize(cols[None] / widths[:, None], buckets, right=True)
        positions = (y[:, :, None] * self.side + x[:, None]).masked_fill(~patch_attention_mask.bool(), 0)
        return patches + self.position_embedding(positions.flatten(1))


class Idefics2EncoderLayer(CLIPEncoderLayer):
    def __init__(self, config):
        super().__init__(config)
        self.self_attn.is_causal = False


class Idefics2Encoder(CLIPEncoder):
    def __init__(self, config):
        nn.Module.__init__(self)
        self.layers = nn.ModuleList(Idefics2EncoderLayer(config) for _ in range(config.num_hidden_layers))


class Idefics2PreTrainedModel(NativePreTrainedModel):
    config_class = Idefics2Config
    base_model_prefix = "model"
    input_modalities = ("image", "text")
    _supports_flex_attn = True
    _supports_attention_backend = True
    _supports_flash_attn = True
    _supports_sdpa = True
    supports_gradient_checkpointing = True


class Idefics2VisionTransformer(Idefics2PreTrainedModel):
    config_class = Idefics2VisionConfig
    input_modalities = ("image",)
    _input_embed_layer = "patch_embedding"
    _can_record_outputs = {"hidden_states": Idefics2EncoderLayer, "attentions": CLIPAttention}
    embeddings_type = Idefics2VisionEmbeddings
    encoder_type = Idefics2Encoder
    _no_split_modules = ["Idefics2EncoderLayer"]

    def __init__(self, config):
        super().__init__(config)
        self.embeddings = self.embeddings_type(config)
        self.encoder = self.encoder_type(config)
        self.post_layernorm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.post_init()

    def get_input_embeddings(self):
        return self.embeddings

    def set_input_embeddings(self, value):
        self.embeddings = value

    @merge_with_config_defaults
    @capture_outputs(tie_last_hidden_states=False)
    def forward(self, pixel_values, patch_attention_mask=None, **kwargs):
        if patch_attention_mask is None:
            b, _, h, w = pixel_values.shape
            p = self.config.patch_size
            patch_attention_mask = torch.ones((b, h // p, w // p), device=pixel_values.device, dtype=torch.bool)
        embeds = self.embeddings(pixel_values, patch_attention_mask)
        mask = create_bidirectional_mask(self.config, embeds, patch_attention_mask.flatten(1))
        features = self.encoder(embeds, mask, **kwargs)
        return BaseModelOutputWithPooling(last_hidden_state=self.post_layernorm(features.last_hidden_state))


class Idefics2MLP(nn.Module):
    def __init__(self, hidden_size, intermediate_size, output_size, hidden_act):
        super().__init__()
        self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, output_size, bias=False)
        self.act_fn = ACT2FN[hidden_act]

    def forward(self, x):
        return self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))


class Idefics2PerceiverAttention(nn.Module):
    def __init__(self, config, layer_idx):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.head_dim = config.resampler_head_dim
        self.num_key_value_groups = config.resampler_n_heads // config.num_key_value_heads
        self.is_causal = False
        qwidth = self.head_dim * config.resampler_n_heads
        kvwidth = self.head_dim * config.num_key_value_heads
        self.q_proj = nn.Linear(config.hidden_size, qwidth, bias=False)
        self.k_proj = nn.Linear(config.hidden_size, kvwidth, bias=False)
        self.v_proj = nn.Linear(config.hidden_size, kvwidth, bias=False)
        self.o_proj = nn.Linear(qwidth, config.hidden_size, bias=False)

    def forward(self, latents, context, attention_mask=None, position_ids=None, cache=None, **kwargs):
        memory = torch.cat((context, latents), 1)

        def heads(x):
            return x.unflatten(-1, (-1, self.head_dim)).transpose(1, 2)

        q, k, v = heads(self.q_proj(latents)), heads(self.k_proj(memory)), heads(self.v_proj(memory))
        if cache is not None:
            k, v = cache.update(k, v, self.layer_idx)
        fn = ALL_ATTENTION_FUNCTIONS.get_interface(self.config._attn_implementation, eager_attention_forward)
        values, weights = fn(
            self,
            q,
            k,
            v,
            attention_mask,
            scaling=self.head_dim**-0.5,
            dropout=self.config.attention_dropout if self.training else 0.0,
            **kwargs,
        )
        return self.o_proj(values.flatten(2)), weights


class Idefics2PerceiverLayer(GradientCheckpointingLayer):
    def __init__(self, config, layer_idx):
        super().__init__()
        d = config.hidden_size
        self.input_latents_norm = LlamaRMSNorm(d, config.rms_norm_eps)
        self.input_context_norm = LlamaRMSNorm(d, config.rms_norm_eps)
        self.self_attn = Idefics2PerceiverAttention(config, layer_idx)
        self.post_attention_layernorm = LlamaRMSNorm(d, config.rms_norm_eps)
        self.mlp = Idefics2MLP(d, 4 * d, d, config.hidden_act)

    def forward(self, latents, context, attention_mask=None, **kwargs):
        update, _ = self.self_attn(
            self.input_latents_norm(latents), self.input_context_norm(context), attention_mask, **kwargs
        )
        latents = latents + update
        return latents + self.mlp(self.post_attention_layernorm(latents))


class Idefics2PerceiverResampler(Idefics2PreTrainedModel):
    config_class = Idefics2PerceiverConfig

    def __init__(self, config):
        super().__init__(config)
        self.latents = nn.Parameter(torch.ones(config.resampler_n_latents, config.hidden_size))
        self.layers = nn.ModuleList(Idefics2PerceiverLayer(config, i) for i in range(config.resampler_depth))
        self.norm = LlamaRMSNorm(config.hidden_size, config.rms_norm_eps)
        self.post_init()

    def _init_weights(self, module):
        super()._init_weights(module)
        if isinstance(module, Idefics2PerceiverResampler):
            init.ones_(module.latents)

    def forward(self, context, attention_mask, **kwargs):
        x = self.latents.expand(context.size(0), -1, -1)
        keep = nn.functional.pad(attention_mask, (0, x.size(1)), value=True)
        mask = create_bidirectional_mask(self.config, x, keep, encoder_hidden_states=torch.cat((context, x), dim=1))
        for layer in self.layers:
            x = layer(x, context, mask, **kwargs)
        return self.norm(x)


class Idefics2Connector(nn.Module):
    def __init__(self, config):
        super().__init__()
        t = config.text_config
        self.modality_projection = Idefics2MLP(
            config.vision_config.hidden_size, t.intermediate_size, t.hidden_size, t.hidden_act
        )
        self.perceiver_resampler = Idefics2PerceiverResampler(config.perceiver_config)

    def forward(self, image_hidden_states, attention_mask):
        return self.perceiver_resampler(self.modality_projection(image_hidden_states), attention_mask)


class Idefics2Model(Idefics2PreTrainedModel):
    vision_type = Idefics2VisionTransformer
    connector_type = Idefics2Connector
    output_type = Idefics2BaseModelOutputWithPast
    keep_empty_image = False

    def __init__(self, config):
        super().__init__(config)
        self.vision_model = self.vision_type(config.vision_config)
        self.connector = self.connector_type(config)
        self.text_model = AutoModel.from_config(config.text_config)
        self.image_seq_len = self.image_sequence_length(config)
        self.image_token_id = config.image_token_id
        self.vocab_size = config.text_config.vocab_size
        self.padding_idx = config.text_config.pad_token_id
        self.post_init()

    @staticmethod
    def image_sequence_length(config):
        return config.perceiver_config.resampler_n_latents

    def get_input_embeddings(self):
        return self.text_model.get_input_embeddings()

    def set_input_embeddings(self, value):
        self.text_model.set_input_embeddings(value)

    def inputs_merger(self, input_ids, inputs_embeds, image_hidden_states):
        if input_ids is None:
            token = self.get_input_embeddings().weight[self.image_token_id]
            mask = (inputs_embeds == token).all(-1)
        else:
            mask = input_ids == self.image_token_id
        if isinstance(image_hidden_states, (list, tuple)):
            image_hidden_states = torch.cat(image_hidden_states)
        return inputs_embeds.masked_scatter(mask.unsqueeze(-1), image_hidden_states.to(inputs_embeds))

    def project_patches(self, hidden, patch_mask):
        return self.connector(hidden, attention_mask=patch_mask.flatten(1))

    @can_return_tuple
    def get_image_features(self, pixel_values, pixel_attention_mask=None, **kwargs):
        b, n, _, h, w = pixel_values.shape
        flat = pixel_values.flatten(0, 1)
        keep = flat.ne(0).flatten(1).any(1)
        if self.keep_empty_image and not keep.any():
            keep[0] = True
        counts = keep.view(b, n).sum(-1)
        pixels = flat[keep].to(self.vision_model.dtype)
        mask = (
            torch.ones((len(pixels), h, w), dtype=torch.bool, device=pixels.device)
            if pixel_attention_mask is None
            else pixel_attention_mask.flatten(0, 1)[keep].bool()
        )
        p = self.config.vision_config.patch_size
        patch_mask = mask.unfold(1, p, p).unfold(2, p, p).any(-1).any(-1)
        vision = self.vision_model(pixel_values=pixels, patch_attention_mask=patch_mask, return_dict=True, **kwargs)
        projected = self.project_patches(vision.last_hidden_state, patch_mask)
        vision.pooler_output = [group.flatten(0, 1) for group in projected.split(counts.tolist())]
        return vision

    @can_return_tuple
    def forward(
        self,
        input_ids=None,
        attention_mask=None,
        position_ids=None,
        cache=None,
        inputs_embeds=None,
        pixel_values=None,
        pixel_attention_mask=None,
        mm_encoder_outputs=None,
        use_cache=None,
        **kwargs,
    ):
        if (input_ids is None) == (inputs_embeds is None):
            raise ValueError("Supply exactly one text input")
        if inputs_embeds is None:
            inputs_embeds = self.get_input_embeddings()(input_ids)
        image = (mm_encoder_outputs or {}).get("image")
        if pixel_values is not None:
            if image is not None:
                raise ValueError("Supply one image representation")
            image = self.get_image_features(pixel_values, pixel_attention_mask)
        if image is not None:
            inputs_embeds = self.inputs_merger(input_ids, inputs_embeds, image.pooler_output)
        use_cache = self.config.use_cache if use_cache is None else use_cache
        out = self.text_model(
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            position_ids=position_ids,
            cache=cache,
            use_cache=use_cache,
            return_dict=True,
            **kwargs,
        )
        return self.output_type(**out, image_outputs=image)


class Idefics2ForConditionalGeneration(ImageTokenGeneration, Idefics2PreTrainedModel, GenerationMixin):
    _tied_weights_keys = {"lm_head.weight": "model.text_model.embed_tokens.weight"}
    decoder_type = Idefics2Model
    output_type = Idefics2CausalLMOutputWithPast

    def get_image_features(self, pixel_values, pixel_attention_mask=None, **kwargs):
        return self.model.get_image_features(pixel_values, pixel_attention_mask, **kwargs)

    def forward(
        self,
        input_ids=None,
        attention_mask=None,
        position_ids=None,
        cache=None,
        inputs_embeds=None,
        pixel_values=None,
        pixel_attention_mask=None,
        mm_encoder_outputs=None,
        labels=None,
        use_cache=None,
        logits_to_keep=0,
        **kwargs,
    ):
        return super().forward(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            cache=cache,
            inputs_embeds=inputs_embeds,
            pixel_values=pixel_values,
            pixel_attention_mask=pixel_attention_mask,
            mm_encoder_outputs=mm_encoder_outputs,
            labels=labels,
            use_cache=use_cache,
            logits_to_keep=logits_to_keep,
            **kwargs,
        )


__all__ = ["Idefics2Model", "Idefics2ForConditionalGeneration", "Idefics2PreTrainedModel"]
