# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""A DaViT image tower with a native BART encoder and decoder."""

import math

import torch
from torch import nn

from gptqmodel.capabilities import SDPA
from gptqmodel_torch.activations import ACT2FN
from gptqmodel_torch.attention import encoder_eager_attn
from gptqmodel_torch.encoder_traits import EncoderInputTraits
from gptqmodel_torch.execution_traits import ForwardTraits
from gptqmodel_torch.llama_layers import TwoProjectionMLP
from gptqmodel_torch.text_traits import PAGED_TEXT
from gptqmodel_torch.vision_windows import partition_vision_windows, restore_vision_windows

from ..internvl_chat.modeling_intern_vit import DropPath
from ..model_entry import TypedModelBase
from ..native.bart.modeling_bart import BartModel, shift_tokens_right
from ..runtime import (
    BaseModelOutputWithPooling,
    GenerationMixin,
    GradientCheckpointingLayer,
    Seq2SeqLMOutput,
    can_return_tuple,
    merge_with_config_defaults,
)
from ..runtime import initialization as init
from ..runtime.loss import seq2seq_logits_and_loss
from .configuration import Florence2Config


class Florence2PatchProjection(nn.Module):
    def __init__(self, config, stage, channels, width):
        super().__init__()
        self.prenorm = config.patch_prenorm[stage]
        self.proj = nn.Conv2d(channels, width, config.patch_size[stage],
                              stride=config.patch_stride[stage], padding=config.patch_padding[stage])
        self.norm = nn.LayerNorm(channels if self.prenorm else width)

    def forward(self, image):
        if self.prenorm:
            image = self.norm(image.movedim(1, -1)).movedim(-1, 1)
        image = self.proj(image)
        if not self.prenorm:
            image = self.norm(image.movedim(1, -1)).movedim(-1, 1)
        return image


class Florence2VisionAttn(nn.Module):
    def __init__(self, width, groups, *, window, bias):
        super().__init__()
        self.groups = groups
        self.window = window
        self.fused_qkv = nn.Linear(width, 3 * width, bias=bias)
        self.out = nn.Linear(width, width)

    def _attend(self, tokens, channel_attention):
        query, key, value = self.fused_qkv(tokens).unflatten(-1, (3, self.groups, -1)).permute(2, 0, 3, 1, 4)
        if channel_attention:
            query, key, value = (tensor.transpose(-1, -2) for tensor in (query, key, value))
        mixed, _ = encoder_eager_attn(self, query, key, value, scaling=query.size(-1) ** -0.5)
        if channel_attention:
            mixed = mixed.permute(0, 3, 2, 1)
        return self.out(mixed.reshape_as(tokens))

    def forward(self, grid):
        if self.window is None:
            return self._attend(grid.flatten(1, 2), True).reshape_as(grid)
        windows, padded = partition_vision_windows(grid, self.window)
        mixed = self._attend(windows.flatten(1, 2), False).reshape_as(windows)
        return restore_vision_windows(mixed, self.window, padded, grid.shape[1:3])


class Florence2VisionLayer(GradientCheckpointingLayer):
    def __init__(self, config, width, groups, window, drop_path):
        super().__init__()
        self.attn_conv = nn.Conv2d(width, width, 3, padding=1, groups=width)
        self.input_layernorm = nn.LayerNorm(width)
        self.self_attn = Florence2VisionAttn(width, groups, window=window, bias=config.qkv_bias)
        self.mlp_conv = nn.Conv2d(width, width, 3, padding=1, groups=width)
        self.pre_mlp_layernorm = nn.LayerNorm(width)
        self.mlp = TwoProjectionMLP(width, int(width * config.mlp_ratio), bias=True, linear=nn.Linear)
        self.mlp.act_fn = ACT2FN[config.activation_function]
        self.drop_path = DropPath(drop_path)

    def forward(self, image):
        image = image + self.attn_conv(image)
        grid = image.movedim(1, -1)
        grid = grid + self.drop_path(self.self_attn(self.input_layernorm(grid)))
        image = grid.movedim(-1, 1)
        image = image + self.mlp_conv(image)
        grid = image.movedim(1, -1)
        grid = grid + self.drop_path(self.mlp(self.pre_mlp_layernorm(grid)))
        return grid.movedim(-1, 1).contiguous()


class Florence2VisionTower(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.patch_projections = nn.ModuleList()
        self.stages = nn.ModuleList()
        rates = iter(torch.linspace(0, config.drop_path_rate, 2 * sum(config.depths), device="cpu").tolist())
        previous_width = config.in_channels
        for stage, width in enumerate(config.stage_widths):
            self.patch_projections.append(Florence2PatchProjection(config, stage, previous_width, width))
            blocks = nn.ModuleList()
            for _ in range(config.depths[stage]):
                blocks.append(nn.Sequential(
                    Florence2VisionLayer(config, width, config.stage_heads[stage], config.window_size, next(rates)),
                    Florence2VisionLayer(config, width, config.stage_groups[stage], None, next(rates)),
                ))
            self.stages.append(blocks)
            previous_width = width

    def forward(self, pixels):
        image = pixels.to(dtype=self.patch_projections[0].proj.weight.dtype)
        for projection, stage in zip(self.patch_projections, self.stages, strict=True):
            image = projection(image)
            for block in stage:
                image = block(image)
        return image


class Florence2VisualProjection(nn.Module):
    def __init__(self, config):
        super().__init__()
        width = config.stage_widths[-1]
        self.row_embedding = nn.Embedding(config.max_position_embeddings, width // 2)
        self.column_embedding = nn.Embedding(config.max_position_embeddings, width - width // 2)
        self.proj = nn.Linear(width, config.projection_dim, bias=False)
        self.norm = nn.LayerNorm(config.projection_dim)
        self.temporal_positions = config.max_temporal_embeddings
        self.register_buffer("temporal_embedding", self.build_temporal_embedding(width))

    def build_temporal_embedding(self, width, *, device=None):
        scale = torch.arange(width // 2, dtype=torch.float32, device=device) * (-math.log(10000) / (width // 2))
        phase = torch.arange(self.temporal_positions, dtype=torch.float32, device=device)[:, None] * scale.exp()
        return torch.stack((phase.sin(), phase.cos()), dim=-1).flatten(1)

    def forward(self, features):
        height, width = features.shape[-2:]
        rows = self.row_embedding(torch.arange(height, device=features.device))
        columns = self.column_embedding(torch.arange(width, device=features.device))
        positions = torch.cat((columns[None].expand(height, -1, -1), rows[:, None].expand(-1, width, -1)), dim=-1)
        patches = (features.movedim(1, -1) + positions).flatten(1, 2)
        patches = patches + self.temporal_embedding[:1].to(patches)
        return self.norm(self.proj(torch.cat((patches.mean(dim=1, keepdim=True), patches), dim=1)))


class Florence2Body(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.vision_tower = Florence2VisionTower(config.vision_config)
        self.multi_modal_projector = Florence2VisualProjection(config.vision_config)
        self.language_model = BartModel(config.text_config)


class Florence2Model(TypedModelBase):
    image_inputs = EncoderInputTraits("pixel_values")

    config_class = Florence2Config
    input_modalities = ("image", "text")
    supports_gradient_checkpointing = True
    attn_features = SDPA
    no_split_modules = ["Florence2VisionLayer", "BartEncoderLayer", "BartDecoderLayer"]
    _tied_weights_keys = {
        "model.language_model.encoder.token_embedding.weight": "model.language_model.shared.weight",
        "model.language_model.decoder.token_embedding.weight": "model.language_model.shared.weight",
    }

    def __init__(self, config):
        super().__init__(config)
        self._build_model(config)
        self.post_init()

    def _build_model(self, config):
        self.model = Florence2Body(config)

    def _init_weights(self, module):
        super()._init_weights(module)
        if isinstance(module, Florence2VisualProjection):
            init.copy_(module.temporal_embedding, module.build_temporal_embedding(
                module.proj.in_features, device=module.temporal_embedding.device,
            ))

    def get_encoder(self, modality=None):
        if modality == "image":
            return self.model.vision_tower
        return self.model.language_model.encoder

    def get_decoder(self):
        return self.model.language_model.decoder

    def get_input_embeddings(self):
        return self.model.language_model.get_input_embeddings()

    def set_input_embeddings(self, embeddings):
        self.model.language_model.set_input_embeddings(embeddings)

    def get_image_features(self, pixel_values):
        image = self.get_encoder("image")(pixel_values)
        features = self.model.multi_modal_projector(image)
        return BaseModelOutputWithPooling(last_hidden_state=image, pooler_output=features)

    def _condition_on_image(self, input_ids, inputs_embeds, attention_mask, pixel_values):
        if (input_ids is None) == (inputs_embeds is None):
            raise ValueError("Supply either Florence-2 source token IDs or encoder embeddings")
        if inputs_embeds is None:
            inputs_embeds = self.get_input_embeddings()(input_ids)
        if pixel_values is None:
            return inputs_embeds, attention_mask

        features = self.get_image_features(pixel_values).pooler_output.to(inputs_embeds)
        if features.size(0) != inputs_embeds.size(0):
            raise ValueError("Supply one Florence-2 image per source prompt")
        if input_ids is None:
            image_token = torch.tensor(self.config.image_token_id, device=inputs_embeds.device)
            slots = inputs_embeds.eq(self.get_input_embeddings()(image_token)).all(dim=-1)
        else:
            slots = input_ids.eq(self.config.image_token_id)
        if not torch.all(slots.sum(dim=1) == features.size(1)):
            raise ValueError("Florence-2 image placeholders must match the image feature count in each prompt")
        return inputs_embeds.masked_scatter(slots.unsqueeze(-1), features), attention_mask

    @can_return_tuple
    @merge_with_config_defaults
    def forward(self, input_ids=None, pixel_values=None, attention_mask=None, decoder_input_ids=None,
                decoder_attention_mask=None, encoder_outputs=None, cache=None, inputs_embeds=None,
                decoder_inputs_embeds=None, use_cache=None, **kwargs):
        if encoder_outputs is None:
            inputs_embeds, attention_mask = self._condition_on_image(
                input_ids, inputs_embeds, attention_mask, pixel_values,
            )
        if decoder_input_ids is None and decoder_inputs_embeds is None:
            memory = inputs_embeds if encoder_outputs is None else encoder_outputs[0]
            decoder_input_ids = torch.full((memory.size(0), 1), self.config.decoder_start_token_id,
                                           dtype=torch.long, device=memory.device)
        return self.model.language_model(
            inputs_embeds=inputs_embeds, attention_mask=attention_mask, decoder_input_ids=decoder_input_ids,
            decoder_attention_mask=decoder_attention_mask, encoder_outputs=encoder_outputs, cache=cache,
            decoder_inputs_embeds=decoder_inputs_embeds, use_cache=use_cache, **kwargs,
        )


class Florence2ForConditionalGeneration(Florence2Model, GenerationMixin):
    forward_traits = ForwardTraits(attention_mask=True, logits_to_keep=True, inputs_embeds=True)
    text_traits = PAGED_TEXT
    _tied_weights_keys = {
        **Florence2Model._tied_weights_keys,
        "lm_head.weight": "model.language_model.shared.weight",
    }

    def _build_model(self, config):
        super()._build_model(config)
        self.lm_head = nn.Linear(config.text_config.hidden_size, config.text_config.vocab, bias=False)

    def prepare_decoder_input_ids_from_labels(self, labels):
        return shift_tokens_right(labels, self.config.pad_token_id, self.config.decoder_start_token_id)

    def _maybe_prepare_encoder_kwargs_for_generation(self, inputs_tensor, model_kwargs, model_input_name,
                                                     generation_config):
        if model_kwargs.get("encoder_outputs") is not None:
            return model_kwargs
        embeddings = model_kwargs.pop("inputs_embeds", None)
        embeddings, mask = self._condition_on_image(
            inputs_tensor if embeddings is None else None, embeddings, model_kwargs.get("attention_mask"),
            model_kwargs.pop("pixel_values", None),
        )
        model_kwargs["attention_mask"] = mask
        model_kwargs["encoder_outputs"] = self.get_encoder()(
            attention_mask=mask, inputs_embeds=embeddings, output_attentions=generation_config.output_attentions,
            output_hidden_states=generation_config.output_hidden_states,
        )
        return model_kwargs

    @can_return_tuple
    @merge_with_config_defaults
    def forward(self, input_ids=None, pixel_values=None, attention_mask=None, decoder_input_ids=None,
                decoder_attention_mask=None, encoder_outputs=None, cache=None, inputs_embeds=None,
                decoder_inputs_embeds=None, labels=None, use_cache=None, logits_to_keep=0, **kwargs):
        if labels is not None and decoder_input_ids is None and decoder_inputs_embeds is None:
            decoder_input_ids = self.prepare_decoder_input_ids_from_labels(labels)
        outputs = super().forward(
            input_ids=input_ids, pixel_values=pixel_values, attention_mask=attention_mask,
            decoder_input_ids=decoder_input_ids, decoder_attention_mask=decoder_attention_mask,
            encoder_outputs=encoder_outputs, cache=cache, inputs_embeds=inputs_embeds,
            decoder_inputs_embeds=decoder_inputs_embeds, use_cache=use_cache if labels is None else False,
            return_dict=True, **kwargs,
        )
        logits, loss = seq2seq_logits_and_loss(self.lm_head, outputs.last_hidden_state, labels, logits_to_keep)
        return Seq2SeqLMOutput(
            loss=loss, logits=logits, **{name: value for name, value in outputs.items() if name != "last_hidden_state"},
        )
