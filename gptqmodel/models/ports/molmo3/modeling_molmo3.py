# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from dataclasses import dataclass, replace

import torch
from torch import nn
from transformers.cache_utils import DynamicCache
from transformers.generation import GenerationMixin, LogitsProcessorList
from transformers.masking_utils import create_bidirectional_mask, create_causal_mask
from transformers.modeling_layers import GradientCheckpointingLayer
from transformers.modeling_outputs import BaseModelOutputWithPast, BaseModelOutputWithPooling, CausalLMOutputWithPast
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS, slice_logits_to_keep
from transformers.utils import ModelOutput
from transformers.utils.generic import can_return_tuple, merge_with_config_defaults
from transformers.utils.output_capturing import capture_outputs

from gptqmodel_torch.activations import ACT2FN

from ..native.auto import NativePreTrainedModel
from ..native.llama.modeling_llama import eager_attention_forward
from ..native.qwen3.modeling_qwen3 import Qwen3Attention, Qwen3DecoderLayer, Qwen3RMSNorm, Qwen3RotaryEmbedding
from ..native.siglip.modeling_siglip import SiglipMLP
from .checkpoint import checkpoint_mapping
from .configuration_molmo3 import Molmo3Config, Molmo3TextConfig, Molmo3VisionConfig
from .grounding import (
    GroundingFeedback,
    GroundingState,
    GroundingTokenProcessor,
    MolmoGrounding,
    PatchPositions,
    SubpatchProjector,
    collect_grounding,
    decode_mask,
    decode_point,
)


class Molmo3PreTrainedModel(NativePreTrainedModel):
    base_model_prefix = "model"
    supports_gradient_checkpointing = True
    _supports_sdpa = True
    _no_split_modules = ["Qwen3DecoderLayer", "MolmoVisionBlock"]
    input_modalities = ("image", "video", "text")
    accepts_loss_kwargs = False


@dataclass
class MolmoTextOutput(BaseModelOutputWithPast):
    pre_norm: torch.Tensor | None = None


class Molmo3TextModel(Molmo3PreTrainedModel):
    config_class = Molmo3TextConfig
    _can_record_outputs = {"hidden_states": Qwen3DecoderLayer, "attentions": Qwen3Attention}

    def __init__(self, config):
        super().__init__(config)
        if config.qk_norm_type != "qwen3":
            raise ValueError("The released Molmo3 decoder uses per-head Q/K normalization")
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.layers = nn.ModuleList(Qwen3DecoderLayer(config, i) for i in range(config.num_hidden_layers))
        self.rotary_emb = Qwen3RotaryEmbedding(config)
        self.norm = Qwen3RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.gradient_checkpointing = False
        self.post_init()

    @merge_with_config_defaults
    @capture_outputs
    def forward(
        self, input_ids=None, attention_mask=None, position_ids=None, cache=None, inputs_embeds=None,
        use_cache=None, block_sequence_ids=None, **kwargs,
    ):
        if (input_ids is None) == (inputs_embeds is None):
            raise ValueError("Supply exactly one of input_ids and inputs_embeds")
        hidden = self.embed_tokens(input_ids) if inputs_embeds is None else inputs_embeds
        if cache is None and use_cache:
            cache = DynamicCache(config=self.config)
        if position_ids is None:
            prefix = cache.get_seq_length() if cache is not None else 0
            position_ids = torch.arange(prefix, prefix + hidden.shape[1], device=hidden.device)[None]
        mask = create_causal_mask(
            self.config, hidden, attention_mask, cache, position_ids=position_ids, block_sequence_ids=block_sequence_ids,
        )
        phases = self.rotary_emb(hidden, position_ids)
        for layer in self.layers:
            hidden = layer(hidden, position_embeddings=phases, attention_mask=mask, cache=cache, **kwargs)
        return MolmoTextOutput(last_hidden_state=self.norm(hidden), cache=cache, pre_norm=hidden)


class VisionAttention(nn.Module):
    def __init__(self, config, input_width, output_projection):
        super().__init__()
        self.config = config
        self.head_dim = config.head_dim
        self.num_key_value_groups = config.num_attention_heads // config.num_key_value_heads
        self.is_causal = False
        self.q_proj = nn.Linear(input_width, config.num_attention_heads * self.head_dim, bias=config.attention_bias)
        kv_width = config.num_key_value_heads * self.head_dim
        self.k_proj = nn.Linear(input_width, kv_width, bias=config.attention_bias)
        self.v_proj = nn.Linear(input_width, kv_width, bias=config.attention_bias)
        self.o_proj = (
            nn.Linear(config.num_attention_heads * self.head_dim, config.hidden_size, bias=config.attention_bias)
            if output_projection else nn.Identity()
        )

    def forward(self, query, key_value, attention_mask=None, **kwargs):
        q = self.q_proj(query).unflatten(-1, (-1, self.head_dim)).transpose(1, 2)
        k = self.k_proj(key_value).unflatten(-1, (-1, self.head_dim)).transpose(1, 2)
        v = self.v_proj(key_value).unflatten(-1, (-1, self.head_dim)).transpose(1, 2)
        attention = ALL_ATTENTION_FUNCTIONS.get_interface(self.config._attn_implementation, eager_attention_forward)
        hidden, weights = attention(
            self, q, k, v, attention_mask, scaling=self.head_dim**-0.5,
            dropout=self.config.attention_dropout if self.training else 0.0, **kwargs,
        )
        return self.o_proj(hidden.flatten(-2)), weights


class MolmoVisionBlock(GradientCheckpointingLayer):
    def __init__(self, config):
        super().__init__()
        self.layer_norm1 = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.layer_norm2 = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.self_attn = VisionAttention(config, config.hidden_size, output_projection=True)
        self.mlp = SiglipMLP(config)

    def forward(self, hidden_states, **kwargs):
        normalized = self.layer_norm1(hidden_states)
        attention, _ = self.self_attn(normalized, normalized, **kwargs)
        residual = hidden_states + attention
        return residual + self.mlp(self.layer_norm2(residual))


class Molmo3VisionModel(Molmo3PreTrainedModel):
    config_class = Molmo3VisionConfig
    _can_record_outputs = {"hidden_states": MolmoVisionBlock, "attentions": VisionAttention}

    def __init__(self, config):
        super().__init__(config)
        self.positional_embedding = nn.Parameter(torch.zeros(config.num_position_embeddings, config.hidden_size))
        self.patch_embedding = nn.Linear(config.patch_size**2 * config.num_channels, config.hidden_size)
        self.layers = nn.ModuleList(MolmoVisionBlock(config) for _ in range(config.num_hidden_layers))
        self.post_init()

    @merge_with_config_defaults
    @capture_outputs(tie_last_hidden_states=False)
    def forward(self, pixel_values, **kwargs):
        hidden = self.patch_embedding(pixel_values.to(self.dtype))
        hidden = hidden + self.positional_embedding.to(hidden)
        for block in self.layers:
            hidden = block(hidden, **kwargs)
        return BaseModelOutputWithPooling(last_hidden_state=hidden, pooler_output=hidden.mean(dim=1))


class VisionProjection(nn.Module):
    def __init__(self, config):
        super().__init__()
        width = config.num_attention_heads * config.head_dim
        self.gate_proj = nn.Linear(width, config.intermediate_size, bias=config.mlp_bias)
        self.up_proj = nn.Linear(width, config.intermediate_size, bias=config.mlp_bias)
        self.down_proj = nn.Linear(config.intermediate_size, config.text_hidden_size, bias=config.mlp_bias)
        self.activation = ACT2FN[config.hidden_act]

    def forward(self, patches):
        return self.down_proj(self.activation(self.gate_proj(patches)) * self.up_proj(patches))


class PoolingPositions(nn.Module):
    def __init__(self, slots, width):
        super().__init__()
        self.bias = nn.Parameter(torch.zeros(slots, width))

    def forward(self, patches):
        return patches + self.bias[:patches.shape[-2]].to(patches)


class MolmoAdapter(nn.Module):
    def __init__(self, config, feature_width):
        super().__init__()
        self.config = config
        self.image_pooling_2d = VisionAttention(config, feature_width, output_projection=False)
        self.positional_embeddings = PoolingPositions(config.num_pooling_positions, feature_width)
        self.image_projector = VisionProjection(config)

    def forward(self, features, tile_groups):
        valid = tile_groups >= 0
        gathered = features.flatten(0, 1)[tile_groups.clamp_min(0)].masked_fill(~valid[..., None], 0)
        gathered = self.positional_embeddings(gathered)
        query = gathered.sum(dim=1, keepdim=True) / valid.sum(-1).clamp_min(1).to(gathered)[:, None, None]
        mask = create_bidirectional_mask(
            config=self.config, inputs_embeds=query, attention_mask=valid, encoder_hidden_states=gathered,
        )
        decoded, _ = self.image_pooling_2d(query, gathered, attention_mask=mask)
        return self.image_projector(decoded.squeeze(1))[valid.any(-1)]


@dataclass
class MolmoImageFeatures(ModelOutput):
    pooler_output: tuple | None = None
    patch_features: torch.Tensor | None = None
    token_pooling: torch.Tensor | None = None


@dataclass
class MolmoModelOutput(BaseModelOutputWithPast):
    image_outputs: MolmoImageFeatures | None = None
    grounding_ids: torch.Tensor | None = None
    grounding_queries: tuple | None = None


def vision_blocks(types):
    previous = nn.functional.pad(types[:, :-1], (1, 0))
    begins = (types != 0) & ((previous == 0) | ((types == 2) & (previous != 2)))
    return begins.long().cumsum(-1).masked_fill(types == 0, -1)


class Molmo3Model(Molmo3PreTrainedModel):
    config_class = Molmo3Config

    def __init__(self, config):
        super().__init__(config)
        width = config.vision_config.hidden_size * len(config.adapter_config.vision_feature_layer)
        self.vision_tower = Molmo3VisionModel._from_config(config.vision_config)
        self.patch_position_embedding = PatchPositions(config, width)
        self.multi_modal_projector = MolmoAdapter(config.adapter_config, width)
        self.language_model = Molmo3TextModel._from_config(config.text_config)
        self.grounding_subpatch_proj = SubpatchProjector(width, config.subpatch_hidden_size)
        self.grounding_embed = GroundingFeedback(config)
        self.grounding = MolmoGrounding(config, width)
        self.post_init()

    def get_input_embeddings(self):
        return self.language_model.embed_tokens

    def get_image_features(
        self, pixel_values, image_token_pooling, image_grids, image_position_ids, image_num_crops=None, **kwargs,
    ):
        outputs = self.vision_tower(pixel_values, output_hidden_states=True)
        layers = self.config.adapter_config.vision_feature_layer
        patches = torch.cat([outputs.hidden_states[depth + 1 if depth >= 0 else depth] for depth in layers], dim=-1)
        patches = patches + self.patch_position_embedding(image_position_ids).to(patches)
        counts = image_grids[:, :2].prod(-1) + image_grids[:, 2:].prod(-1)
        groups = image_token_pooling
        if len(counts) > 1:
            if image_num_crops is None:
                raise ValueError("Multiple images require their individual crop counts")
            crop_offsets = image_num_crops.cumsum(0) - image_num_crops
            patch_offsets = (crop_offsets * pixel_values.shape[-2]).repeat_interleave(counts)
            groups = torch.where(groups >= 0, groups + patch_offsets[:, None], groups)
        features = self.multi_modal_projector(patches, groups)
        return MolmoImageFeatures(pooler_output=tuple(features.split(counts.tolist())), patch_features=patches, token_pooling=groups)

    def forward(
        self, input_ids=None, inputs_embeds=None, pixel_values=None, image_token_pooling=None, image_grids=None,
        image_position_ids=None, image_num_crops=None, mm_token_type_ids=None, grounding_indices=None,
        grounding_state=None, mm_encoder_outputs=None, attention_mask=None, position_ids=None, cache=None, **kwargs,
    ):
        if inputs_embeds is None:
            inputs_embeds = self.get_input_embeddings()(input_ids)
        vision = (mm_encoder_outputs or {}).get("image")
        if pixel_values is not None:
            if vision is not None:
                raise ValueError("Supply either pixels or encoded image features")
            vision = self.get_image_features(pixel_values, image_token_pooling, image_grids, image_position_ids, image_num_crops)
        if vision is not None:
            if input_ids is None:
                raise ValueError("Image features require token IDs to locate the visual placeholders")
            pooled = torch.cat(vision.pooler_output).to(inputs_embeds)
            is_image = (input_ids == self.config.image_patch_id) | (input_ids == self.config.image_low_res_id)
            if pooled.shape[0] != int(is_image.sum()):
                raise ValueError("Molmo3 visual token count differs from the number of pooled patches")
            inputs_embeds = inputs_embeds.clone()
            inputs_embeds[is_image] = pooled
            if grounding_indices is not None or grounding_state is not None:
                groups, parts, offsets = self.grounding_subpatch_proj(
                    vision.patch_features, vision.token_pooling, is_image,
                )
                if grounding_indices is not None:
                    inputs_embeds = self.grounding_embed(inputs_embeds, grounding_indices, pooled, parts, offsets)
        elif grounding_state is not None and grounding_state.next_feedback is not None:
            image = grounding_state.image
            inputs_embeds = self.grounding_embed(
                inputs_embeds, grounding_state.next_feedback[:, None], image.pooled_features, image.subpatch_features,
                image.offsets,
            )
        block_ids = vision_blocks(mm_token_type_ids) if vision is not None and mm_token_type_ids is not None else None
        decoded = self.language_model(
            inputs_embeds=inputs_embeds, attention_mask=attention_mask, position_ids=position_ids,
            cache=cache, block_sequence_ids=block_ids, **kwargs,
        )
        queries = None
        if grounding_state is not None:
            hidden = self.grounding.norm(decoded.pre_norm)
            if vision is not None and grounding_state.image is None:
                grounding_state.image = self.grounding.image_encoder(
                    input_ids, hidden, pooled, vision.patch_features, groups, parts, offsets,
                )
            if grounding_state.image is not None:
                queries = self.grounding.head(hidden[:, -1])
        return MolmoModelOutput(
            last_hidden_state=decoded.last_hidden_state, cache=decoded.cache, attentions=decoded.attentions,
            hidden_states=decoded.hidden_states, image_outputs=vision,
            grounding_queries=queries, grounding_ids=None if input_ids is None else input_ids[:, -1],
        )


@dataclass
class MolmoGenerationOutput(CausalLMOutputWithPast):
    image_outputs: MolmoImageFeatures | None = None
    grounding_queries: tuple | None = None
    grounding_ids: torch.Tensor | None = None


class Molmo3ForConditionalGeneration(Molmo3PreTrainedModel, GenerationMixin):
    config_class = Molmo3Config
    _tied_weights_keys = {"lm_head.weight": "model.language_model.embed_tokens.weight"}
    _checkpoint_conversion_mapping = checkpoint_mapping()

    def __init__(self, config):
        super().__init__(config)
        self.model = Molmo3Model(config)
        self.lm_head = nn.Linear(config.text_config.hidden_size, config.text_config.vocab_size, bias=False)
        self.post_init()

    @classmethod
    def _load_pretrained_model(cls, model, state_dict, checkpoint_files, load_config, expected_keys=None):
        selected = replace(load_config, weight_mapping=[*checkpoint_mapping(), *(load_config.weight_mapping or ())])
        return super()._load_pretrained_model(model, state_dict, checkpoint_files, selected, expected_keys)

    def get_input_embeddings(self):
        return self.model.get_input_embeddings()

    def get_image_features(self, *args, **kwargs):
        return self.model.get_image_features(*args, **kwargs)

    @can_return_tuple
    def forward(
        self, input_ids=None, attention_mask=None, position_ids=None, labels=None, logits_to_keep=0,
        pixel_values=None, image_token_pooling=None, image_grids=None, image_position_ids=None, image_num_crops=None,
        mm_token_type_ids=None, grounding_indices=None, grounding_state=None, mm_encoder_outputs=None, **kwargs,
    ):
        result = self.model(
            input_ids=input_ids, attention_mask=attention_mask, position_ids=position_ids,
            pixel_values=pixel_values, image_token_pooling=image_token_pooling, image_grids=image_grids,
            image_position_ids=image_position_ids, image_num_crops=image_num_crops, mm_token_type_ids=mm_token_type_ids,
            grounding_indices=grounding_indices, grounding_state=grounding_state, mm_encoder_outputs=mm_encoder_outputs,
            **kwargs,
        )
        logits = self.lm_head(slice_logits_to_keep(result.last_hidden_state, logits_to_keep))
        loss = None if labels is None else self.loss_function(logits, labels, self.config.text_config.vocab_size)
        return MolmoGenerationOutput(
            loss=loss, logits=logits, cache=result.cache, attentions=result.attentions, hidden_states=result.hidden_states,
            image_outputs=result.image_outputs, grounding_queries=result.grounding_queries, grounding_ids=result.grounding_ids,
        )

    def prepare_inputs_for_generation(self, input_ids, cache=None, is_first_iteration=False, **kwargs):
        prepared = super().prepare_inputs_for_generation(input_ids, cache=cache, is_first_iteration=is_first_iteration, **kwargs)
        if is_first_iteration and prepared.get("inputs_embeds") is not None and input_ids.shape[-1]:
            prepared["input_ids"] = input_ids[:, -prepared["inputs_embeds"].shape[1]:]
        if cache is not None and cache.get_seq_length() and not is_first_iteration:
            for name in (
                "pixel_values", "image_token_pooling", "image_grids", "image_position_ids", "image_num_crops",
                "mm_token_type_ids", "grounding_indices", "mm_encoder_outputs",
            ):
                prepared.pop(name, None)
        return prepared

    def _update_model_kwargs_for_generation(self, outputs, model_kwargs, is_encoder_decoder=False, num_new_tokens=1):
        state = model_kwargs.get("grounding_state")
        if state is not None and outputs.grounding_queries is not None:
            ids = outputs.grounding_ids
            first = state.selected_patch is None
            if first:
                state.selected_patch = torch.full_like(ids, -1)
                state.selected_subpatch = torch.full_like(ids, -1)
                state.last_patch_ids = torch.full_like(ids, -1)
                state.point_list_started = torch.zeros_like(ids, dtype=torch.bool)
            point, end_prob = decode_point(self.config, state, ids, outputs.grounding_queries)
            state.last_ids, state.next_feedback = ids, point
            if not first:
                state.results.append(point)
                state.end_probabilities.append(end_prob)
                segmentation = ids == self.config.seg_mask_id
                anchors = state.selected_patch.masked_fill(~segmentation, -1)
                masks = None
                if segmentation.any():
                    masks = decode_mask(self.config, state, outputs.grounding_queries[-1])
                state.masks.append((anchors, masks))
        return super()._update_model_kwargs_for_generation(outputs, model_kwargs, is_encoder_decoder, num_new_tokens)

    def generate(self, inputs=None, **kwargs):
        state = GroundingState(results=[], masks=[], end_probabilities=[])
        if kwargs.get("pixel_values") is not None or kwargs.get("mm_encoder_outputs") is not None:
            generation_config = kwargs.get("generation_config") or self.generation_config
            beams = kwargs.get("num_beams", generation_config.num_beams) or 1
            outputs = kwargs.get("num_return_sequences", generation_config.num_return_sequences) or 1
            use_cache = kwargs.get("use_cache", generation_config.use_cache)
            if beams > 1 or outputs > 1 or use_cache is False or kwargs.get("assistant_model") is not None:
                raise ValueError("Molmo3 visual grounding requires one sequence per prompt and cached, unassisted decoding")
            if kwargs.get("inputs_embeds") is not None and inputs is None and kwargs.get("input_ids") is None:
                raise ValueError("Molmo3 needs input_ids to locate visual tokens when inputs_embeds are supplied")
            processors = LogitsProcessorList(kwargs.pop("logits_processor", None) or ())
            processors.insert(0, GroundingTokenProcessor(self.config, state))
            kwargs.update(grounding_state=state, logits_processor=processors)
        output = super().generate(inputs, **kwargs)
        if isinstance(output, ModelOutput):
            output["grounding"] = collect_grounding(state, output.sequences.shape[0])
        return output
