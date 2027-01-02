# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Deeply condition a Granite decoder with projected any-resolution SigLIP features."""

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from gptqmodel.capabilities import SDPA
from gptqmodel_torch.activations import ACT2FN
from gptqmodel_torch.encoder_traits import EncoderInputTraits
from gptqmodel_torch.execution_traits import ForwardTraits
from gptqmodel_torch.nn import apply_rotary_pos_emb
from gptqmodel_torch.text_traits import PAGED_TEXT

from ..blip2.modeling import Blip2QFormerModel
from ..llava_next.geometry import content_slices, tile_grid
from ..model_entry import TypedModelBase
from ..native.granite.modeling_granite import GraniteAttn, GraniteDecoderLayer, GraniteModel
from ..native.siglip.modeling_siglip import SiglipVisionModel
from ..runtime import (
    BaseModelOutputWithPooling,
    CausalLMOutputWithPast,
    DynamicCache,
    GenerationMixin,
    can_return_tuple,
    merge_with_config_defaults,
)
from .configuration import Granite4VisionConfig


@dataclass
class Granite4VisionImageFeatures(BaseModelOutputWithPooling):
    deepstack_features: list[list[torch.Tensor]] | None = None


class Granite4VisionCache(DynamicCache):
    """Keep the request's modality selection aligned with the cached batch."""
    supports_beam_reorder = True


    _granite_vision_rows = None

    def reorder_cache(self, beam_idx):
        super().reorder_cache(beam_idx)
        if self._granite_vision_rows is not None:
            self._granite_vision_rows = self._granite_vision_rows.index_select(
                0, beam_idx.to(self._granite_vision_rows.device)
            )

    def batch_select_indices(self, indices):
        super().batch_select_indices(indices)
        if self._granite_vision_rows is not None:
            self._granite_vision_rows = self._granite_vision_rows[indices.to(self._granite_vision_rows.device)]

    def batch_repeat_interleave(self, repeats):
        super().batch_repeat_interleave(repeats)
        if self._granite_vision_rows is not None:
            self._granite_vision_rows = self._granite_vision_rows.repeat_interleave(repeats, dim=0)

    def crop(self, tokens_to_remove):
        super().crop(tokens_to_remove)
        if not self.get_seq_length():
            self._granite_vision_rows = None

    def reset(self):
        super().reset()
        self._granite_vision_rows = None


def _window_partition(raster, window):
    batch, height, width, channels = raster.shape
    return (
        raster.reshape(batch, height // window, window, width // window, window, channels)
        .transpose(2, 3)
        .reshape(-1, window * window, channels)
    )


class Granite4VisionQFormer(Blip2QFormerModel):
    def __init__(self, config):
        super().__init__(config, num_query_tokens=0)
        del self.query_tokens

    def _init_weights(self, module):
        if module is not self:
            super()._init_weights(module)

    def forward(self, query_embeds, encoder_hidden_states):
        queries = self.dropout(self.layernorm(query_embeds.to(self.layernorm.weight.dtype)))
        return self._encode(queries, encoder_hidden_states, None, None).last_hidden_state


class Granite4VisionProjector(nn.Module):
    def __init__(self, config, offset=None):
        super().__init__()
        vision = config.vision_config
        self.side = vision.image_size // vision.patch_size
        self.window = config.window_side
        self.query_side = config.query_side
        self.offset = offset
        self.stride = config.spatial_stride
        self.dropout = nn.Dropout(config.projector_dropout)
        self.norm = nn.LayerNorm(vision.hidden_size, eps=1e-6)
        self.query = nn.Parameter(torch.zeros(1, self.query_side**2, vision.hidden_size))
        self.image_positions = nn.Parameter(torch.zeros(1, self.window**2, vision.hidden_size))
        self.qformer = Granite4VisionQFormer(config.qformer_config)
        self.out = nn.Linear(vision.hidden_size, config.text_config.hidden_size)

    def forward(self, features):
        batch, _, channels = features.shape
        grid = self.norm(features).reshape(batch, self.side, self.side, channels)
        windows_per_side = self.side // self.window
        reduced_side = windows_per_side * self.query_side
        if self.offset is None:
            reduced = F.interpolate(grid.permute(0, 3, 1, 2), size=(reduced_side, reduced_side), mode="area")
            reduced = reduced.permute(0, 2, 3, 1)
        else:
            row, column = divmod(self.offset, self.stride)
            reduced = grid[:, row :: self.stride, column :: self.stride]
        windows = self.dropout(_window_partition(grid, self.window) + self.image_positions)
        queries = _window_partition(reduced, self.query_side) + self.query
        projected = self.qformer(queries, windows)
        raster = (
            projected.reshape(batch, windows_per_side, windows_per_side, self.query_side, self.query_side, channels)
            .transpose(2, 3)
            .reshape(batch, reduced_side**2, channels)
        )
        return self.out(self.dropout(raster))


class Granite4VisionLowRank(nn.Module):
    """Released modality-specific delta kept outside the quantized base projection."""

    def __init__(self):
        super().__init__()
        self.register_buffer("a", None, persistent=False)
        self.register_buffer("b", None, persistent=False)
        self.scale = 1.0

    def forward(self, inputs, base, vision_rows):
        if self.a is None or vision_rows is None:
            return base
        delta = F.linear(F.linear(inputs.to(self.a.dtype), self.a), self.b)
        return base + (self.scale * delta).to(base.dtype).masked_fill(~vision_rows, 0)


class Granite4VisionAttn(GraniteAttn):
    def __init__(self, config, layer_idx):
        super().__init__(config, layer_idx)
        self.vision_adapter = nn.ModuleDict({name: Granite4VisionLowRank() for name in ("q", "k", "v", "out")})

    def forward(
        self, hidden_states, position_embeddings=None, attention_mask=None, cache=None, vision_rows=None, **kwargs
    ):
        batch, length, _ = hidden_states.shape

        def heads(name):
            projected = getattr(self, name)(hidden_states)
            return (
                self.vision_adapter[name](hidden_states, projected, vision_rows)
                .reshape(batch, length, -1, self.head_dim)
                .transpose(1, 2)
            )

        query, key = heads("q"), heads("k")
        if position_embeddings is not None:
            query, key = apply_rotary_pos_emb(query, key, *position_embeddings)
        value = heads("v")
        if cache is not None:
            key, value = cache.update(key, value, self.layer_idx)
        attn = self.config.attention_plan.kernel or self.eager_attn
        result, weights = attn(
            self,
            query,
            key,
            value,
            attention_mask,
            scaling=self.scaling,
            dropout=self.attention_dropout if self.training else 0.0,
            **kwargs,
        )
        result = result.reshape(batch, length, -1)
        return self.vision_adapter["out"](result, self.out(result), vision_rows), weights


class Granite4VisionMLP(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.act_fn = ACT2FN[config.hidden_act]
        self.fused_gate_up = nn.Linear(config.hidden_size, 2 * config.intermediate_size, bias=config.mlp_bias)
        self.down = nn.Linear(config.intermediate_size, config.hidden_size, bias=config.mlp_bias)
        self.vision_adapter = nn.ModuleDict({name: Granite4VisionLowRank() for name in ("fused_gate_up", "down")})

    def forward(self, hidden, vision_rows=None):
        fused = self.vision_adapter["fused_gate_up"](hidden, self.fused_gate_up(hidden), vision_rows)
        gate, up = fused.chunk(2, dim=-1)
        intermediate = self.act_fn(gate) * up
        return self.vision_adapter["down"](intermediate, self.down(intermediate), vision_rows)


class Granite4VisionDecoderLayer(GraniteDecoderLayer):
    attn_class = Granite4VisionAttn
    mlp_class = Granite4VisionMLP

    def forward(
        self,
        hidden_states,
        attention_mask=None,
        position_ids=None,
        cache=None,
        use_cache=False,
        position_embeddings=None,
        vision_rows=None,
        vision_mask=None,
        deepstack_features=None,
        **kwargs,
    ):
        index = self.self_attn.layer_idx
        if deepstack_features is not None and index in deepstack_features:
            hidden_states = hidden_states.masked_scatter(
                vision_mask.unsqueeze(-1), hidden_states[vision_mask] + deepstack_features[index].to(hidden_states)
            )
        delta, _ = self.self_attn(
            self.input_layernorm(hidden_states),
            position_embeddings=position_embeddings,
            position_ids=position_ids,
            attention_mask=attention_mask,
            cache=cache,
            vision_rows=vision_rows,
            **kwargs,
        )
        hidden_states = hidden_states + self.residual_multiplier * delta
        delta = self.mlp(self.post_attn_layernorm(hidden_states), vision_rows=vision_rows)
        return hidden_states + self.residual_multiplier * delta


class Granite4VisionTextModel(GraniteModel):
    decoder_class = Granite4VisionDecoderLayer
    _can_record_outputs = {"hidden_states": Granite4VisionDecoderLayer, "attentions": Granite4VisionAttn}


class Granite4VisionModel(TypedModelBase):
    image_inputs = EncoderInputTraits("pixel_values", ("image_sizes",))

    config_class = Granite4VisionConfig
    attn_features = SDPA

    def __init__(self, config):
        super().__init__(config)
        self.language_model = Granite4VisionTextModel(config.text_config)
        self.vision_tower = SiglipVisionModel(config.vision_config)
        self.layerwise_projectors = nn.ModuleList(Granite4VisionProjector(config) for _ in config.deepstack_layer_map)
        self.spatial_projectors = nn.ModuleList(
            Granite4VisionProjector(config, offset) for offset in range(len(config.spatial_target_layers))
        )
        self.image_newline = (
            nn.Parameter(torch.zeros(config.text_config.hidden_size)) if config.use_image_newline_parameter else None
        )
        self.post_init()

    def _pack(self, projected, counts, sizes, grids):
        pieces = []
        for group, size, (rows, columns) in zip(projected.split(counts), sizes, grids, strict=True):
            patches = self.config.vision_config.image_size // self.config.vision_config.patch_size
            patches = patches // self.config.window_side * self.config.query_side
            raster = group[1:].reshape(rows, columns, patches, patches, -1)
            raster = raster.permute(0, 2, 1, 3, 4).flatten(0, 1).flatten(1, 2)
            y, x = content_slices(size, raster.shape[0], raster.shape[1])
            raster = raster[y, x]
            if self.image_newline is not None:
                newline = self.image_newline.to(raster).expand(raster.shape[0], 1, -1)
                raster = torch.cat((raster, newline), dim=1)
            pieces.append(torch.cat((group[0], raster.flatten(0, 1))))
        return pieces

    def get_image_features(self, pixel_values, image_sizes, output_hidden_states=False, **kwargs):
        if image_sizes is None or pixel_values.ndim not in (4, 5):
            raise ValueError("Supply image sizes and a flat or padded tensor of Granite 4.0 Vision tiles")
        image_sizes = torch.as_tensor(image_sizes)
        if image_sizes.ndim != 2 or image_sizes.shape[-1] != 2 or (image_sizes <= 0).any():
            raise ValueError("Granite 4.0 Vision needs a positive height and width for each image")
        sizes = image_sizes.tolist()
        config = self.config
        tile_size = config.vision_config.image_size
        grids = [tile_grid(size, config.image_grid_pinpoints, tile_size) for size in sizes]
        counts = [1 + rows * columns for rows, columns in grids]
        if not counts:
            raise ValueError("Supply at least one image")
        if pixel_values.ndim == 5:
            if len(pixel_values) != len(counts) or pixel_values.shape[1] < max(counts):
                raise ValueError("Image sizes do not match the padded tile tensor")
            pixel_values = torch.cat([pixels[:count] for pixels, count in zip(pixel_values, counts, strict=True)])
        elif pixel_values.shape[0] != sum(counts):
            raise ValueError("Image sizes do not match the flat tile tensor")
        vision = self.vision_tower(pixel_values, output_hidden_states=True, **kwargs)
        sources = [source for source, _ in config.deepstack_layer_map] + (
            [config.spatial_vision_layer] * len(self.spatial_projectors)
        )
        projectors = [*self.layerwise_projectors, *self.spatial_projectors]
        features = [
            self._pack(projector(vision.hidden_states[source]), counts, sizes, grids)
            for source, projector in zip(sources, projectors, strict=True)
        ]
        return Granite4VisionImageFeatures(
            pooler_output=features[0],
            deepstack_features=features,
            hidden_states=vision.hidden_states if output_hidden_states else None,
        )

    def forward(
        self,
        input_ids=None,
        pixel_values=None,
        image_sizes=None,
        inputs_embeds=None,
        cache=None,
        mm_encoder_outputs=None,
        use_cache=None,
        **kwargs,
    ):
        if (input_ids is None) == (inputs_embeds is None):
            raise ValueError("Provide exactly one of input_ids and inputs_embeds")
        vision_mask = None
        features = None
        has_cached_prefix = cache is not None and cache.get_seq_length() > 0
        vision_rows = getattr(cache, "_granite_vision_rows", None) if has_cached_prefix else None
        image_features = (mm_encoder_outputs or {}).get("image")
        if pixel_values is not None:
            if image_features is not None:
                raise ValueError("Pass either raw tiles or precomputed Granite 4.0 Vision features")
            image_features = self.get_image_features(pixel_values, image_sizes)
        if image_features is not None:
            if input_ids is not None:
                vision_mask = input_ids == self.config.image_token_id
            else:
                token_id = torch.tensor(self.config.image_token_id, device=inputs_embeds.device)
                token = self.language_model.token_embedding(token_id)
                vision_mask = inputs_embeds.eq(token.to(inputs_embeds)).all(dim=-1)
            targets = [target for _, target in self.config.deepstack_layer_map] + self.config.spatial_target_layers
            features = {
                target: torch.cat(images)
                for target, images in zip(targets, image_features.deepstack_features, strict=True)
            }
            count = vision_mask.sum().item()
            if any(values.shape[0] != count for values in features.values()):
                raise ValueError("Image feature count does not match the number of image placeholders")
            image_rows = vision_mask.any(dim=1).view(-1, 1, 1)
            if has_cached_prefix and self.config.has_vision_adapter:
                if vision_rows is None or (image_rows & ~vision_rows.to(image_rows.device)).any():
                    raise ValueError("A cached text prefix needs full prefill before adding Granite vision inputs")
            else:
                vision_rows = image_rows
            if inputs_embeds is None:
                inputs_embeds = self.language_model.token_embedding(input_ids)
            inputs_embeds = inputs_embeds.masked_fill(vision_mask.unsqueeze(-1), 0)
            input_ids = None
            if cache is None and use_cache:
                cache = Granite4VisionCache(config=self.config.text_config)
        outputs = self.language_model(
            input_ids=input_ids,
            inputs_embeds=inputs_embeds,
            cache=cache,
            use_cache=use_cache,
            vision_rows=vision_rows,
            vision_mask=vision_mask,
            deepstack_features=features,
            return_dict=True,
            **kwargs,
        )
        if outputs.cache is not None:
            outputs.cache._granite_vision_rows = vision_rows
        return outputs


class Granite4VisionForConditionalGeneration(TypedModelBase, GenerationMixin):
    image_inputs = EncoderInputTraits("pixel_values", ("image_sizes",))

    forward_traits = ForwardTraits(attention_mask=True, position_ids=True, logits_to_keep=True, mm_encoder_outputs=True)
    text_traits = PAGED_TEXT
    config_class = Granite4VisionConfig
    base_model_prefix = "model"
    input_modalities = ("text", "image")
    attn_features = SDPA
    no_split_modules = ["Granite4VisionDecoderLayer"]
    _tied_weights_keys = {"lm_head.weight": "model.language_model.token_embedding.weight"}

    def __init__(self, config):
        super().__init__(config)
        self.model = Granite4VisionModel(config)
        self.vocab = config.text_config.vocab
        self.lm_head = nn.Linear(config.text_config.hidden_size, self.vocab, bias=False)
        self.post_init()

    @staticmethod
    def _normalize_checkpoint_state_dict(state_dict):
        translated = {}
        for key, value in state_dict.items():
            name = checkpoint_key(key)
            if name in translated:
                raise ValueError(f"Duplicate Granite 4.0 Vision checkpoint owner {name!r}")
            translated[name] = value
        return translated

    def _load_checkpoint_weights(self, state_dict, checkpoint_files, load_config):
        report = super()._load_checkpoint_weights(state_dict, checkpoint_files, load_config)
        if self.config.has_vision_adapter and load_config.src is not None:
            from ..runtime.checkpoint_io import _cached_file
            from .adapter import ADAPTER_FILES, load_adapter

            paths = [_cached_file(load_config.src, name, load_config.download_kwargs) for name in ADAPTER_FILES]
            if any(path is None for path in paths):
                raise OSError(f"Granite 4.0 Vision requires both adapter files: {', '.join(ADAPTER_FILES)}")
            load_adapter(self, *paths)
        return report

    def get_input_embeddings(self):
        return self.model.language_model.token_embedding

    def set_input_embeddings(self, value):
        self.model.language_model.token_embedding = value

    def get_image_features(self, pixel_values, image_sizes, **kwargs):
        return self.model.get_image_features(pixel_values, image_sizes, **kwargs)

    @merge_with_config_defaults
    @can_return_tuple
    def forward(
        self,
        input_ids=None,
        pixel_values=None,
        image_sizes=None,
        inputs_embeds=None,
        attention_mask=None,
        position_ids=None,
        cache=None,
        use_cache=None,
        labels=None,
        logits_to_keep=0,
        mm_encoder_outputs=None,
        **kwargs,
    ):
        result = self.model(
            input_ids=input_ids,
            pixel_values=pixel_values,
            image_sizes=image_sizes,
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            position_ids=position_ids,
            cache=cache,
            use_cache=use_cache,
            mm_encoder_outputs=mm_encoder_outputs,
            **kwargs,
        )
        selected = slice(-logits_to_keep, None) if isinstance(logits_to_keep, int) else logits_to_keep
        logits = self.lm_head(result.last_hidden_state[:, selected]) / self.config.text_config.logits_scaling
        loss = (
            self.loss_function(logits=logits, labels=labels, vocab_size=self.vocab, **kwargs)
            if labels is not None
            else None
        )
        return CausalLMOutputWithPast(
            loss=loss,
            logits=logits,
            cache=result.cache,
            hidden_states=result.hidden_states,
            attentions=result.attentions,
        )

    def prepare_inputs_for_generation(
        self,
        input_ids,
        cache=None,
        pixel_values=None,
        image_sizes=None,
        mm_encoder_outputs=None,
        is_first_iteration=False,
        **kwargs,
    ):
        inputs = super().prepare_inputs_for_generation(
            input_ids,
            cache=cache,
            is_first_iteration=is_first_iteration,
            **kwargs,
        )
        if is_first_iteration or cache is None or not cache.get_seq_length():
            inputs.update(pixel_values=pixel_values, image_sizes=image_sizes, mm_encoder_outputs=mm_encoder_outputs)
        return inputs

    def _prepare_cache_for_generation(
        self, generation_config, model_kwargs, generation_mode, batch_size, max_cache_length
    ):
        implementation = generation_config.cache_implementation
        if (
            generation_config.use_cache
            and model_kwargs.get("cache") is None
            and implementation in (None, "dynamic", "offloaded")
        ):
            cache = Granite4VisionCache(config=self.config.text_config, offloading=implementation == "offloaded")
            if generation_config.is_assistant:
                cache.activate_past_recording(recurrent_states_to_keep=generation_config.num_assistant_tokens)
            model_kwargs["cache"] = cache
            return
        return super()._prepare_cache_for_generation(
            generation_config, model_kwargs, generation_mode, batch_size, max_cache_length
        )


def checkpoint_key(key):
    if key.startswith(("vision_tower.", "model.vision_tower.vision_model.")):
        key = "model.vision_tower." + key.split("vision_tower.", 1)[1].removeprefix("vision_model.")
    if key.startswith("model.vision_tower.head.attention."):
        return key.replace(".head.attention.", ".head.self_attn.")
    if ".qformer." in key:
        for source, target in (
            (".encoder.layer.", ".layers."),
            (".crossattention.attention.", ".cross_attn.self."),
            (".crossattention.output.", ".cross_attn.output."),
            (".attention.attention.", ".self_attn.self."),
            (".attention.output.", ".self_attn.output."),
            (".intermediate_query.dense.", ".mlp.up."),
            (".output_query.dense.", ".mlp.down."),
            (".output_query.LayerNorm.", ".final_layernorm."),
            (".output.dense.", ".output.out."),
            (".self.query.", ".self.q."),
            (".self.key.", ".self.k."),
            (".self.value.", ".self.v."),
        ):
            key = key.replace(source, target)
        return key
    aliases = {
        "embed_tokens": "token_embedding",
        "post_layernorm": "final_layernorm",
        "q_proj": "q",
        "k_proj": "k",
        "v_proj": "v",
        "o_proj": "out",
        "out_proj": "out",
        "layer_norm1": "input_layernorm",
        "layer_norm2": "post_attn_layernorm",
        "fc1": "up",
        "fc2": "down",
        "shared_mlp": "mlp",
        "input_linear": "fused_gate_up",
        "output_linear": "down",
        "out_linear": "out",
    }
    return ".".join(aliases.get(part, part) for part in key.split("."))
