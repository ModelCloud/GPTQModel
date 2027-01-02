# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-FileCopyrightText: 2026 qubitium@modelcloud.ai
# SPDX-License-Identifier: Apache-2.0
# Contact: qubitium@modelcloud.ai, x.com/qubitium
"""Inkling 2 Mini language model.

Architecture notes (all of them are visible in the checkpoint's tensor shapes):

* the decoder is 24 layers; every sixth layer attends over the full context and
  the others are limited to a 1024-token sliding window;
* layers 6..17 form a *loop core*: the same weights are visited three times and
  every pass after the first receives four learned messages (q/k/v/mlp) that are
  retrieved from the block states of the previous pass;
* before each attention and each MLP the layer retrieves its input from a bank of
  block-boundary states with one learned query (three for the full-attention
  layers, which build separate q/k/v inputs);
* keys and values pass through a short causal convolution (static taps in the
  sliding layers, hidden-state-conditioned taps in the full layers), attention
  has one learned sink logit per head and a hidden-state-conditioned relative
  position bias, and the output projection is gated by the layer input.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, replace
from typing import Any, Optional

import torch
from torch import nn

from gptqmodel.capabilities import EAGER
from gptqmodel_torch.encoder_traits import EncoderInputTraits
from gptqmodel_torch.execution_traits import TOKEN_FORWARD, CompileTraits
from gptqmodel_torch.inkling2_layers import (
    Inkling2DecoderLayer,
    Inkling2LoopBlockAttnResidual,
    Inkling2LoopDynamicShortConvolution,
    Inkling2LoopLogScaledL2Clip,
    Inkling2LoopMessageAttnResidual,
    Inkling2LoopNormedEmbedding,
    Inkling2LoopRelativePositionBias,
    Inkling2LoopRMSNorm,
    Inkling2LoopScaledL2Clip,
    Inkling2LoopShortConvolution,
    Inkling2LoopSoftcap,
    Inkling2LoopTopKRouter,
    run_inkling2_layers,
)
from gptqmodel_torch.text_traits import PAGED_TEXT

from ..model_entry import TypedModelBase
from ..native.auto.checkpoint import canonical_checkpoint_load_config
from ..runtime import (
    BaseModelOutputWithPooling,
    Cache,
    DynamicCache,
    GenerationMixin,
    GradientCheckpointingLayer,
    ModelBase,
    ModelOutput,
    MoeModelOutputWithPast,
    create_causal_mask,
    create_recurrent_attn_mask,
    create_sliding_window_causal_mask,
    find_first_full_attn_index,
    slice_logits_to_keep,
)
from ..runtime import initialization as init
from .configuration import Inkling2LoopConfig, Inkling2LoopTextConfig
from .conversion import build_checkpoint_mapping, dense_expert_conversions
from .experts import Inkling2LoopExperts, build_experts
from .vision import Inkling2LoopVisionModel


class _Inkling2LoopDecoderLayer(Inkling2DecoderLayer, GradientCheckpointingLayer):
    def __init__(self, config, layer_idx):
        super().__init__(config, layer_idx, build_experts(config, layer_idx))


class Inkling2LoopSlidingDecoderLayer(_Inkling2LoopDecoderLayer):
    """Sliding-window layer outside the loop core."""


class Inkling2LoopSlidingLoopDecoderLayer(_Inkling2LoopDecoderLayer):
    """Sliding-window layer inside the loop core: adds the four message gates."""

    has_messages = True


class Inkling2LoopFullDecoderLayer(_Inkling2LoopDecoderLayer):
    """Full-context layer outside the loop core."""

    is_full_attention = True


class Inkling2LoopFullLoopDecoderLayer(_Inkling2LoopDecoderLayer):
    """Full-context layer inside the loop core: adds the four message gates."""

    is_full_attention = True
    has_messages = True


def get_relative_distance(
    inputs_embeds: torch.Tensor, cache: Optional[Cache], is_sliding: bool
) -> torch.Tensor:
    """Distance from every query position to every key position, shaped ``(q_len, kv_len)``."""

    q_length = inputs_embeds.shape[1]
    if cache is None:
        kv_length, kv_offset, q_offset = q_length, 0, 0
    else:
        if not is_sliding:
            layer_idx = find_first_full_attn_index(cache)
        elif True in cache.is_sliding:
            layer_idx = cache.is_sliding.index(True)
        else:
            layer_idx = 0
        kv_length, kv_offset = cache.get_mask_sizes(q_length, layer_idx)
        q_offset = cache.get_query_offset(layer_idx)
    q_positions = torch.arange(q_length, device=inputs_embeds.device) + q_offset
    kv_positions = torch.arange(kv_length, device=inputs_embeds.device) + kv_offset
    return q_positions[:, None] - kv_positions[None, :]


class Inkling2LoopModelBase(TypedModelBase):
    base_model_prefix = "model"
    supports_gradient_checkpointing = True
    # The routed-expert container is decorated in experts.py; match the
    # Transformers module-level experts-interface heuristic.
    supports_experts = True
    no_split_modules = [
        "Inkling2LoopSlidingDecoderLayer",
        "Inkling2LoopFullDecoderLayer",
        "Inkling2LoopSlidingLoopDecoderLayer",
        "Inkling2LoopFullLoopDecoderLayer",
    ]
    # per-token attention sinks and per-layer cache offsets are not supported by
    # the fused attention backends
    attn_features = EAGER
    compile_traits = CompileTraits(fullgraph=False)
    _checkpoint_conversion_mapping = build_checkpoint_mapping()
    strict_fp32_patterns = [
        "e_score_correction_bias",
        "mlp.router.weight",
        "post_attn_convolution",
        "post_mlp_convolution",
        "sconv.conv1d",
        "attn_input",
        "mlp_input",
        "final_input",
        "message_input",
        "message_gate_proj",
        "forget_gate_proj",
    ]

    def _load_checkpoint_weights(self, state_dict, checkpoint_files, load_config):
        # Indexed renames require conversion rules in the load config.
        mapping = build_checkpoint_mapping()
        text_config = self.config.get_text_config()
        mapping.extend(dense_expert_conversions(text_config))
        load_config = replace(
            load_config,
            weight_mapping=[*mapping, *(load_config.weight_mapping or ())],
        )
        # The root mapping already carries the text-decoder renames, so adding
        # the scoped submodule copy would apply them twice.
        load_config = canonical_checkpoint_load_config(
            self,
            state_dict,
            checkpoint_files,
            load_config,
            include_scoped_submodules=False,
        )
        return ModelBase._load_checkpoint_weights(
            self, state_dict, checkpoint_files, load_config,
        )

    def _init_weights(self, module):
        super()._init_weights(module)
        std = self.config.get_text_config().initializer_range
        if isinstance(module, Inkling2LoopRelativePositionBias):
            init.normal_(module.proj, mean=0.0, std=std)
        elif isinstance(module, Inkling2LoopExperts):
            init.normal_(module.fused_gate_up, mean=0.0, std=std)
            init.normal_(module.down, mean=0.0, std=std)
        elif isinstance(module, Inkling2LoopTopKRouter):
            init.normal_(module.weight, mean=0.0, std=std)
            init.zeros_(module.e_score_correction_bias)
        elif isinstance(module, (Inkling2LoopScaledL2Clip, Inkling2LoopLogScaledL2Clip)):
            init.ones_(module.scale)
        elif isinstance(module, Inkling2LoopDynamicShortConvolution):
            init.zeros_(module.static_weight)
        elif isinstance(
            module, (Inkling2LoopBlockAttnResidual, Inkling2LoopMessageAttnResidual)
        ):
            init.zeros_(module.query)
            # `kv_query` exists only when the checkpoint stores split message queries.
            if isinstance(module, Inkling2LoopMessageAttnResidual) and "kv_query" in module._parameters:
                init.zeros_(module._parameters["kv_query"])


class Inkling2LoopTextModel(Inkling2LoopModelBase):
    """The 24-layer looped decoder, without the language modeling head."""

    config_class = Inkling2LoopTextConfig
    config: Inkling2LoopTextConfig

    def __init__(self, config: Inkling2LoopTextConfig):
        super().__init__(config)
        self.padding_idx = config.pad_token_id
        self.vocab_size = config.vocabulary.embedding_rows
        self.token_embedding = Inkling2LoopNormedEmbedding(
            config.vocabulary.embedding_rows, config.hidden_size, self.padding_idx, config.rms_norm_eps
        )
        layer_classes = {
            (False, False): Inkling2LoopSlidingDecoderLayer,
            (True, False): Inkling2LoopSlidingLoopDecoderLayer,
            (False, True): Inkling2LoopFullDecoderLayer,
            (True, True): Inkling2LoopFullLoopDecoderLayer,
        }
        self.layers = nn.ModuleList()
        for layer_idx in range(config.layers_hidden):
            layer_class = layer_classes[
                (config.is_loop_layer(layer_idx), not config.is_sliding_layer(layer_idx))
            ]
            self.layers.append(layer_class(config, layer_idx))
        self.norm = Inkling2LoopRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.gradient_checkpointing = False
        self.final_input = Inkling2LoopBlockAttnResidual(config)
        if config.loop.end > config.loop.start:
            self.message_input = Inkling2LoopMessageAttnResidual(config)
        self.post_init()

    def get_input_embeddings(self):
        return self.token_embedding

    def set_input_embeddings(self, value):
        self.token_embedding = value

    def forward(
        self,
        input_ids: Optional[torch.LongTensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        cache: Optional[Cache] = None,
        inputs_embeds: Optional[torch.Tensor] = None,
        use_cache: Optional[bool] = None,
        **kwargs,
    ) -> MoeModelOutputWithPast:
        if (input_ids is None) ^ (inputs_embeds is not None):
            raise ValueError("You must specify exactly one of input_ids or inputs_embeds")
        if inputs_embeds is None:
            inputs_embeds = self.token_embedding(input_ids)

        if use_cache and cache is None:
            cache = DynamicCache(config=self.config)

        if position_ids is None:
            seen = cache.get_seq_length() if cache is not None else 0
            position_ids = torch.arange(inputs_embeds.shape[1], device=inputs_embeds.device) + seen
            position_ids = position_ids.unsqueeze(0)

        if not isinstance(attention_mask, dict):
            mask_kwargs = {
                "config": self.config,
                "inputs_embeds": inputs_embeds,
                "attention_mask": attention_mask,
                "cache": cache,
                "position_ids": position_ids,
            }
            attention_mask = {
                "full_attention": create_causal_mask(**mask_kwargs),
                "sliding_attention": create_sliding_window_causal_mask(**mask_kwargs),
                "linear_attention": create_recurrent_attn_mask(**mask_kwargs),
            }
        relative_distance = {
            "full_attention": get_relative_distance(inputs_embeds, cache, False),
            "sliding_attention": get_relative_distance(inputs_embeds, cache, True),
        }

        loop_start = self.config.loop.start
        loop_end = self.config.loop.end
        num_passes = self.config.loop.passes

        if cache is not None and len(cache.layers) == self.config.layers_hidden:
            # every extra pass over the loop core needs its own cache layers
            extra = [
                copy.deepcopy(layer)
                for layer in cache.layers[loop_start:loop_end] * (num_passes - 1)
            ]
            cache.layers += extra

        def run(layer, hidden_states, block_states, messages=None, cache_offset=0):
            block_residual = hidden_states
            hidden_states = layer(
                hidden_states,
                block_states,
                messages,
                attention_mask=attention_mask[layer.attention_type],
                relative_distance=relative_distance[layer.attention_type],
                conv_mask=attention_mask["linear_attention"],
                cache=cache,
                cache_offset=cache_offset,
                position_ids=position_ids,
                **kwargs,
            )
            if layer.is_block_boundary:
                block_states = torch.cat(
                    [block_states.to(hidden_states.device), block_residual.unsqueeze(-2)], dim=-2
                )
            return hidden_states, block_states

        hidden_states = run_inkling2_layers(self, self.config, inputs_embeds, run)
        return MoeModelOutputWithPast(
            last_hidden_state=hidden_states, cache=cache
        )


@dataclass
class Inkling2LoopCausalLMOutputWithPast(ModelOutput):
    loss: Optional[torch.FloatTensor] = None
    logits: Optional[torch.FloatTensor] = None
    cache: Optional[Any] = None
    hidden_states: Optional[Any] = None
    attentions: Optional[Any] = None
    router_logits: Optional[Any] = None
    image_outputs: Optional[Any] = None


class Inkling2LoopForCausalLM(Inkling2LoopModelBase, GenerationMixin):
    """Text-only head: ``embed`` and ``unembed`` are separate checkpoint tensors."""
    forward_traits = TOKEN_FORWARD
    text_traits = PAGED_TEXT

    config_class = Inkling2LoopTextConfig
    config: Inkling2LoopTextConfig
    _tied_weights_keys = {}

    def __init__(self, config: Inkling2LoopTextConfig):
        super().__init__(config)
        self.model = Inkling2LoopTextModel(config)
        self.vocab_size = config.vocabulary.embedding_rows
        self.lm_head = nn.Linear(config.hidden_size, config.vocabulary.output_rows, bias=False)
        self.logit_softcap = Inkling2LoopSoftcap(config.final_logit_softcapping)
        self.post_init()

    def forward(
        self,
        input_ids: Optional[torch.LongTensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        cache: Optional[Cache] = None,
        inputs_embeds: Optional[torch.Tensor] = None,
        labels: Optional[torch.LongTensor] = None,
        use_cache: Optional[bool] = None,
        logits_to_keep: int = 0,
        **kwargs,
    ) -> Inkling2LoopCausalLMOutputWithPast:
        outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            cache=cache,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            **kwargs,
        )
        hidden_states = slice_logits_to_keep(outputs.last_hidden_state, logits_to_keep)
        logits = self.lm_head(hidden_states)[..., : self.config.vocabulary.visible_tokens]
        logits = self.logit_softcap(logits.float())
        loss = None
        if labels is not None:
            loss = self.loss_function(
                logits=logits, labels=labels, vocab_size=logits.shape[-1], **kwargs
            )
        return Inkling2LoopCausalLMOutputWithPast(
            loss=loss,
            logits=logits,
            cache=outputs.cache,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
            router_logits=outputs.router_logits,
        )


@dataclass
class Inkling2LoopModelOutputWithPast(ModelOutput):
    last_hidden_state: Optional[torch.FloatTensor] = None
    cache: Optional[Any] = None
    hidden_states: Optional[Any] = None
    attentions: Optional[Any] = None
    router_logits: Optional[Any] = None
    image_outputs: Optional[BaseModelOutputWithPooling] = None


class Inkling2LoopModel(Inkling2LoopModelBase):
    """Vision backbone plus language model, without the language modeling head."""

    image_inputs = EncoderInputTraits("pixel_values", ("image_grid_thw",))

    config_class = Inkling2LoopConfig
    config: Inkling2LoopConfig
    base_model_prefix = "model"
    input_modalities = ("image", "text")

    def __init__(self, config: Inkling2LoopConfig):
        super().__init__(config)
        self.language_model = Inkling2LoopTextModel(config.text_config)
        self.vision_tower = Inkling2LoopVisionModel(config.vision_config)
        self.post_init()

    def get_image_features(
        self, pixel_values: torch.Tensor, image_grid_thw: torch.LongTensor, **kwargs
    ) -> BaseModelOutputWithPooling:
        image_grid_thw = image_grid_thw.cpu()
        outputs = self.vision_tower(
            pixel_values=pixel_values, image_grid_thw=image_grid_thw, **kwargs
        )
        outputs.pooler_output = outputs.pooler_output.split(image_grid_thw.prod(-1).tolist())
        return outputs

    def get_placeholder_mask(
        self,
        input_ids: Optional[torch.LongTensor],
        inputs_embeds: torch.Tensor,
        features: torch.Tensor,
        token_id: int,
    ) -> torch.Tensor:
        if input_ids is None:
            token = torch.tensor(token_id, dtype=torch.long, device=inputs_embeds.device)
            mask = (inputs_embeds == self.get_input_embeddings()(token)).all(-1)
        else:
            mask = input_ids == token_id
        count = mask.sum()
        mask = mask.unsqueeze(-1).expand_as(inputs_embeds).to(inputs_embeds.device)
        if inputs_embeds[mask].numel() != features.numel():
            raise ValueError(
                "Image features and image placeholder tokens do not match: "
                f"{count} placeholders, {features.shape[0]} features"
            )
        return mask

    def forward(
        self,
        input_ids: Optional[torch.LongTensor] = None,
        pixel_values: Optional[torch.Tensor] = None,
        image_grid_thw: Optional[torch.LongTensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        cache: Optional[Cache] = None,
        inputs_embeds: Optional[torch.Tensor] = None,
        use_cache: Optional[bool] = None,
        **kwargs,
    ) -> Inkling2LoopModelOutputWithPast:
        if (input_ids is None) ^ (inputs_embeds is not None):
            raise ValueError("You must specify exactly one of input_ids or inputs_embeds")
        if inputs_embeds is None:
            inputs_embeds = self.get_input_embeddings()(input_ids)

        image_outputs = None
        if pixel_values is not None:
            image_outputs = self.get_image_features(pixel_values, image_grid_thw, return_dict=True)
            image_embeds = torch.cat(image_outputs.pooler_output).to(
                inputs_embeds.device, inputs_embeds.dtype
            )
            mask = self.get_placeholder_mask(
                input_ids, inputs_embeds, image_embeds, self.config.image_token_id
            )
            if mask.size(0) > 1:
                # The packed batch may contain several complete images per prompt.
                ends = mask[..., 0].sum(1).cumsum(0)[:-1]
                image_ends = image_grid_thw.prod(-1).to(ends.device).cumsum(0)
                if not ((ends == 0) | torch.isin(ends, image_ends)).all():
                    raise ValueError("Inkling2 Loop cannot split an image across prompts")
            inputs_embeds = inputs_embeds.masked_scatter(mask, image_embeds)

        outputs = self.language_model(
            attention_mask=attention_mask,
            position_ids=position_ids,
            cache=cache,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            **kwargs,
        )
        return Inkling2LoopModelOutputWithPast(
            last_hidden_state=outputs.last_hidden_state,
            cache=outputs.cache,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
            router_logits=outputs.router_logits,
            image_outputs=image_outputs,
        )


class Inkling2LoopForConditionalGeneration(Inkling2LoopModelBase, GenerationMixin):
    """Image-text model with a language modeling head."""
    image_inputs = EncoderInputTraits("pixel_values", ("image_grid_thw",))

    forward_traits = TOKEN_FORWARD
    text_traits = PAGED_TEXT

    config_class = Inkling2LoopConfig
    config: Inkling2LoopConfig
    _tied_weights_keys = {}
    input_modalities = ("image", "text")

    def __init__(self, config: Inkling2LoopConfig):
        super().__init__(config)
        self.model = Inkling2LoopModel(config)
        self.lm_head = nn.Linear(
            config.text_config.hidden_size, config.text_config.vocabulary.output_rows, bias=False
        )
        self.logit_softcap = Inkling2LoopSoftcap(config.text_config.final_logit_softcapping)
        self.post_init()

    def get_image_features(
        self, pixel_values: torch.Tensor, image_grid_thw: torch.LongTensor, **kwargs
    ):
        return self.model.get_image_features(pixel_values, image_grid_thw, **kwargs)

    def forward(
        self,
        input_ids: Optional[torch.LongTensor] = None,
        pixel_values: Optional[torch.Tensor] = None,
        image_grid_thw: Optional[torch.LongTensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        cache: Optional[Cache] = None,
        inputs_embeds: Optional[torch.Tensor] = None,
        labels: Optional[torch.LongTensor] = None,
        use_cache: Optional[bool] = None,
        logits_to_keep: int = 0,
        **kwargs,
    ) -> Inkling2LoopCausalLMOutputWithPast:
        outputs = self.model(
            input_ids=input_ids,
            pixel_values=pixel_values,
            image_grid_thw=image_grid_thw,
            attention_mask=attention_mask,
            position_ids=position_ids,
            cache=cache,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            **kwargs,
        )
        hidden_states = slice_logits_to_keep(outputs.last_hidden_state, logits_to_keep)
        logits = self.lm_head(hidden_states)[..., : self.config.text_config.vocabulary.visible_tokens]
        logits = self.logit_softcap(logits.float())
        loss = None
        if labels is not None:
            loss = self.loss_function(
                logits=logits, labels=labels, vocab_size=logits.shape[-1], **kwargs
            )
        return Inkling2LoopCausalLMOutputWithPast(
            loss=loss,
            logits=logits,
            cache=outputs.cache,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
            router_logits=outputs.router_logits,
            image_outputs=outputs.image_outputs,
        )


__all__ = [
    "Inkling2LoopCausalLMOutputWithPast",
    "Inkling2LoopForCausalLM",
    "Inkling2LoopForConditionalGeneration",
    "Inkling2LoopModel",
    "Inkling2LoopModelOutputWithPast",
    "Inkling2LoopModelBase",
    "Inkling2LoopShortConvolution",
    "Inkling2LoopTextModel",
    "get_relative_distance",
]
