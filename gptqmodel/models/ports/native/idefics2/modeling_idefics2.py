# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import torch
from torch import nn

from gptqmodel.capabilities import FLASH, SDPA_FLEX
from gptqmodel_torch.activations import ACT2FN
from gptqmodel_torch.encoder_traits import EncoderInputTraits
from gptqmodel_torch.execution_traits import MEDIA_FORWARD
from gptqmodel_torch.text_traits import PAGED_TEXT
from gptqmodel_torch.vision_patches import patch_position_ids

from ...runtime import (
    BaseModelOutputWithPooling,
    GenerationMixin,
    GradientCheckpointingLayer,
    MultimodalBaseModelOutputWithPast,
    MultimodalCausalLMOutputWithPast,
    can_return_tuple,
    capture_outputs,
    create_bidirectional_mask,
    merge_with_config_defaults,
)
from ...runtime import initialization as init
from ..auto import NativeModel, NativeModelBase
from ..clip.modeling_clip import CLIPAttn, CLIPEncoder, CLIPEncoderLayer
from ..deepseek_vl.modeling_deepseek_vl import ImageTokenGeneration
from ..llama.modeling_llama import LlamaRMSNorm, eager_attn_forward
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
            config.channels, config.hidden_size, self.patch_size, stride=self.patch_size
        )
        self.position_embedding = nn.Embedding(self.side**2, config.hidden_size)

    def forward(self, pixel_values, patch_attention_mask):
        patches = self.patch_embedding(pixel_values).flatten(2).transpose(1, 2)
        positions = patch_position_ids(patch_attention_mask, self.side, reciprocal_step=True)
        return patches + self.position_embedding(positions)


class Idefics2EncoderLayer(CLIPEncoderLayer):
    def __init__(self, config):
        super().__init__(config)
        self.self_attn.is_causal = False


class Idefics2Encoder(CLIPEncoder):
    def __init__(self, config):
        nn.Module.__init__(self)
        self.layers = nn.ModuleList(Idefics2EncoderLayer(config) for _ in range(config.layers_hidden))


class Idefics2ModelBase(NativeModelBase):
    config_class = Idefics2Config
    base_model_prefix = "model"
    input_modalities = ("image", "text")
    attn_features = SDPA_FLEX | FLASH
    supports_gradient_checkpointing = True


class Idefics2VisionTransformer(Idefics2ModelBase):
    config_class = Idefics2VisionConfig
    input_modalities = ("image",)
    _input_embed_layer = "patch_embedding"
    _can_record_outputs = {"hidden_states": Idefics2EncoderLayer, "attentions": CLIPAttn}
    embeddings_type = Idefics2VisionEmbeddings
    encoder_type = Idefics2Encoder
    no_split_modules = ["Idefics2EncoderLayer"]

    def __init__(self, config):
        super().__init__(config)
        self.embeddings = self.embeddings_type(config)
        self.encoder = self.encoder_type(config)
        self.final_layernorm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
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
        return BaseModelOutputWithPooling(last_hidden_state=self.final_layernorm(features.last_hidden_state))


class Idefics2MLP(nn.Module):
    def __init__(self, hidden_size, intermediate_size, output_size, hidden_act):
        super().__init__()
        self.gate = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.up = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.down = nn.Linear(intermediate_size, output_size, bias=False)
        self.act_fn = ACT2FN[hidden_act]

    def forward(self, x):
        return self.down(self.act_fn(self.gate(x)) * self.up(x))


class Idefics2PerceiverAttn(nn.Module):
    def __init__(self, config, layer_idx):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.head_dim = config.resampler_head_dim
        self.kv_groups = config.resampler_n_heads // config.kv_heads
        self.is_causal = False
        qwidth = self.head_dim * config.resampler_n_heads
        kvwidth = self.head_dim * config.kv_heads
        self.q = nn.Linear(config.hidden_size, qwidth, bias=False)
        self.k = nn.Linear(config.hidden_size, kvwidth, bias=False)
        self.v = nn.Linear(config.hidden_size, kvwidth, bias=False)
        self.out = nn.Linear(qwidth, config.hidden_size, bias=False)

    def forward(self, latents, context, attention_mask=None, position_ids=None, cache=None, **kwargs):
        memory = torch.cat((context, latents), 1)

        def heads(x):
            return x.unflatten(-1, (-1, self.head_dim)).transpose(1, 2)

        q, k, v = heads(self.q(latents)), heads(self.k(memory)), heads(self.v(memory))
        if cache is not None:
            k, v = cache.update(k, v, self.layer_idx)
        fn = self.config.attention_plan.kernel or eager_attn_forward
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
        return self.out(values.flatten(2)), weights


class Idefics2PerceiverLayer(GradientCheckpointingLayer):
    def __init__(self, config, layer_idx):
        super().__init__()
        d = config.hidden_size
        self.input_latents_norm = LlamaRMSNorm(d, config.rms_norm_eps)
        self.input_context_norm = LlamaRMSNorm(d, config.rms_norm_eps)
        self.self_attn = Idefics2PerceiverAttn(config, layer_idx)
        self.post_attn_layernorm = LlamaRMSNorm(d, config.rms_norm_eps)
        self.mlp = Idefics2MLP(d, 4 * d, d, config.hidden_act)

    def forward(self, latents, context, attention_mask=None, **kwargs):
        update, _ = self.self_attn(
            self.input_latents_norm(latents), self.input_context_norm(context), attention_mask, **kwargs
        )
        latents = latents + update
        return latents + self.mlp(self.post_attn_layernorm(latents))


class Idefics2PerceiverResampler(Idefics2ModelBase):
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


class Idefics2Model(Idefics2ModelBase):
    image_inputs = EncoderInputTraits("pixel_values", ("pixel_attention_mask",))

    vision_type = Idefics2VisionTransformer
    connector_type = Idefics2Connector
    output_type = Idefics2BaseModelOutputWithPast
    keep_empty_image = False

    def __init__(self, config):
        super().__init__(config)
        self.vision_model = self.vision_type(config.vision_config)
        self.connector = self.connector_type(config)
        self.text_model = NativeModel.build(config.text_config)
        self.image_seq_len = self.image_sequence_length(config)
        self.image_token_id = config.image_token_id
        self.vocab = config.text_config.vocab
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
        batch, _, width = inputs_embeds.shape
        if isinstance(image_hidden_states, torch.Tensor):
            if image_hidden_states.numel() % (batch * width):
                raise ValueError("Image features must match placeholder tokens in each batch row.")
            image_hidden_states = image_hidden_states.reshape(batch, -1, width).unbind(0)
        if len(image_hidden_states) != batch or any(item.shape[-1] != width for item in image_hidden_states):
            raise ValueError("Image features must match placeholder tokens in each batch row.")
        counts = mask.new_tensor([item.numel() // width for item in image_hidden_states], dtype=torch.long)
        if not torch.equal(mask.sum(-1), counts):
            raise ValueError("Image features must match placeholder tokens in each batch row.")
        features = torch.cat(image_hidden_states).to(inputs_embeds)
        return inputs_embeds.masked_scatter(mask.unsqueeze(-1), features)

    def project_patches(self, hidden, patch_mask):
        return self.connector(hidden, attention_mask=patch_mask.flatten(1))

    @can_return_tuple
    def get_image_features(self, pixel_values, pixel_attention_mask=None, **kwargs):
        b, n, _, h, w = pixel_values.shape
        flat = pixel_values.flatten(0, 1)
        pixel_masks = None if pixel_attention_mask is None else pixel_attention_mask.flatten(0, 1).bool()
        keep = flat.ne(0).flatten(1).any(1) if pixel_masks is None else pixel_masks.flatten(1).any(1)
        counts = keep.view(b, n).sum(-1).tolist()
        total = sum(counts)
        if total == 0:
            if self.keep_empty_image and len(flat):
                keep[0] = True
            else:
                width = self.config.text_config.hidden_size
                return BaseModelOutputWithPooling(pooler_output=[flat.new_empty((0, width)) for _ in range(b)])
        pixels = flat[keep].to(self.vision_model.dtype)
        mask = (
            torch.ones((len(pixels), h, w), dtype=torch.bool, device=pixels.device)
            if pixel_masks is None
            else pixel_masks[keep]
        )
        p = self.config.vision_config.patch_size
        patch_mask = mask.unfold(1, p, p).unfold(2, p, p).any(-1).any(-1)
        vision = self.vision_model(pixel_values=pixels, patch_attention_mask=patch_mask, return_dict=True, **kwargs)
        projected = self.project_patches(vision.last_hidden_state, patch_mask)
        vision.pooler_output = [group.flatten(0, 1) for group in projected[:total].split(counts)]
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


class Idefics2ForConditionalGeneration(ImageTokenGeneration, Idefics2ModelBase, GenerationMixin):
    image_inputs = EncoderInputTraits("pixel_values", ("pixel_attention_mask",))

    forward_traits = MEDIA_FORWARD
    text_traits = PAGED_TEXT
    _tied_weights_keys = {"lm_head.weight": "model.text_model.token_embedding.weight"}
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


__all__ = ["Idefics2Model", "Idefics2ForConditionalGeneration", "Idefics2ModelBase"]
