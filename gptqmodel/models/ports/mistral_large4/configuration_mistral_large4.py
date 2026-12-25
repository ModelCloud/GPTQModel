# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Configuration boundary for the Mistral Large 4 text and vision towers."""

from __future__ import annotations

import math
from typing import Any

from ..configuration import ModelingConfig
from ..runtime import PreTrainedConfig


_ROPE_DEFAULTS = {
    "rope_type": "yarn",
    "rope_theta": 10000.0,
    "factor": 2048.0,
    "original_max_position_embeddings": 512,
    "beta_fast": 32.0,
    "beta_slow": 1.0,
    "attention_factor": 1.0,
}


def _integer(name: str, value: Any, *, minimum: int = 1) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}, got {value!r}")
    return value


def _boolean(name: str, value: Any) -> bool:
    if not isinstance(value, bool):
        raise ValueError(f"{name} must be a boolean, got {value!r}")
    return value


def _finite(name: str, value: Any, *, positive: bool = False, allow_zero: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number, got {value!r}")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{name} must be finite, got {value!r}")
    if positive and (number < 0 or (number == 0 and not allow_zero)):
        raise ValueError(f"{name} must be positive, got {value!r}")
    return number


def _sequence(name: str, value: Any, count: int) -> list[Any]:
    if not isinstance(value, (list, tuple)):
        raise ValueError(f"{name} must be a list with {count} entries")
    if len(value) != count:
        raise ValueError(f"{name} must have {count} entries, got {len(value)}")
    return list(value)


def _layer_types(value: Any, count: int) -> list[str]:
    if value is None:
        return ["indexed_attention"] * count
    items = _sequence("layer_types", value, count)
    normalized = []
    for item in items:
        if item == "deepseek_sparse_attention":
            item = "indexed_attention"
        if item != "indexed_attention":
            raise ValueError(f"Unsupported layer type {item!r}")
        normalized.append(item)
    return normalized


def _rotary_mask(value: Any, count: int, interval: Any) -> list[int]:
    if value is None:
        interval = _integer("no_rope_layer_interval", interval, minimum=1)
        return [int((index + 1) % interval != 0) for index in range(count)]
    items = _sequence("no_rope_layers", value, count)
    normalized = []
    for item in items:
        if type(item) is bool or item not in (0, 1):
            raise ValueError("no_rope_layers entries must be 0 or 1")
        normalized.append(int(item))
    return normalized


def _kv_sources(value: Any, count: int, rotary: list[int]) -> list[int]:
    if value is None:
        return list(range(count))
    items = _sequence("kv_source_layers", value, count)
    sources = []
    for reader, source in enumerate(items):
        source = _integer(f"kv_source_layers[{reader}]", source, minimum=0)
        if source > reader:
            raise ValueError("kv_source_layers source must not follow its reader")
        if source >= count or items[source] != source:
            raise ValueError("kv_source_layers source must own its cache state")
        if source < reader and rotary[source] != rotary[reader]:
            raise ValueError("kv_source_layers source and reader must share rotary placement")
        sources.append(source)
    return sources


def _indexer_types(
    explicit: Any,
    pattern: Any,
    frequency: Any,
    offset: Any,
    count: int,
) -> list[str]:
    if explicit is not None:
        items = _sequence("indexer_types", explicit, count)
        kinds = []
        for item in items:
            if item not in {"full", "shared"}:
                raise ValueError(f"Unsupported indexer type {item!r}")
            kinds.append(item)
        if kinds[0] != "full":
            raise ValueError("The first layer must use a full indexer")
        return kinds
    if pattern is not None:
        if isinstance(pattern, str):
            tokens = list(pattern)
        elif isinstance(pattern, (list, tuple)):
            tokens = list(pattern)
        else:
            raise ValueError("index_topk_pattern must be a string or a list")
        if len(tokens) != count:
            raise ValueError(f"index_topk_pattern must have {count} entries, got {len(tokens)}")
        kinds = []
        for item in tokens:
            if item in {"F", "full"}:
                kinds.append("full")
            elif item in {"S", "shared"}:
                kinds.append("shared")
            else:
                raise ValueError(f"Unsupported index_topk_pattern entry {item!r}")
        if kinds[0] != "full":
            raise ValueError("The first layer must use a full indexer")
        return kinds
    frequency = _integer("index_topk_freq", frequency, minimum=1)
    offset = _integer("index_skip_topk_offset", offset, minimum=0)
    kinds = [
        "full" if max(index - offset + 1, 0) % frequency == 0 else "shared"
        for index in range(count)
    ]
    if kinds[0] != "full":
        raise ValueError("The first layer must use a full indexer")
    return kinds


def _mlp_types(value: Any, count: int, dense_prefix: Any) -> list[str]:
    dense_prefix = _integer("first_k_dense_replace", dense_prefix, minimum=0)
    if dense_prefix > count:
        raise ValueError("first_k_dense_replace cannot exceed the layer count")
    if value is None:
        return ["dense" if index < dense_prefix else "sparse" for index in range(count)]
    items = _sequence("mlp_layer_types", value, count)
    kinds = []
    for item in items:
        if item not in {"dense", "sparse"}:
            raise ValueError(f"Unsupported mlp_layer_type {item!r}")
        kinds.append(item)
    return kinds


def _normalize_rope(
    rope_parameters: Any,
    rope_scaling: Any,
    rope_theta: Any,
    max_position_embeddings: int,
) -> dict[str, Any]:
    params = dict(_ROPE_DEFAULTS)
    if rope_theta is not None:
        params["rope_theta"] = rope_theta
    for legacy in (rope_scaling, rope_parameters):
        if legacy is None:
            continue
        if not isinstance(legacy, dict):
            raise ValueError("rope_parameters must be a mapping")
        values = dict(legacy)
        if "type" in values:
            values["rope_type"] = values.pop("type")
        params.update(values)
    rope_type = params.get("rope_type")
    if rope_type != "yarn":
        raise ValueError(f"Unsupported rope type {rope_type!r}; Mistral Large 4 uses YaRN")
    for key in (
        "rope_theta",
        "factor",
        "original_max_position_embeddings",
        "beta_fast",
        "beta_slow",
        "attention_factor",
    ):
        value = params.get(key)
        if key == "original_max_position_embeddings":
            params[key] = _integer(f"rope_parameters.{key}", value, minimum=1)
        else:
            params[key] = _finite(f"rope_parameters.{key}", value, positive=True)
    if params["factor"] < 1.0:
        raise ValueError("rope factor must be at least one")
    return params


class MistralLarge4TextConfig(ModelingConfig):
    """Normalized text-tower configuration for Mistral Large 4."""

    model_type = "mistral_large4_text"
    base_config_key = "text_config"
    keys_to_ignore_at_inference = ["cache"]

    def __init__(
        self,
        vocab_size: int = 204800,
        hidden_size: int = 6144,
        intermediate_size: int = 24576,
        moe_intermediate_size: int = 6144,
        num_hidden_layers: int = 72,
        num_attention_heads: int = 64,
        num_key_value_heads: int = 64,
        head_dim: int | None = None,
        qk_nope_head_dim: int = 64,
        qk_rope_head_dim: int = 64,
        qk_head_dim: int | None = None,
        kv_lora_rank: int = 512,
        v_head_dim: int = 128,
        hidden_act: str = "silu",
        rms_norm_eps: float = 1e-5,
        initializer_range: float = 0.02,
        tie_word_embeddings: bool = False,
        bos_token_id: int | None = 1,
        eos_token_id: int | None = 2,
        pad_token_id: int | None = None,
        use_cache: bool = True,
        output_router_logits: bool = False,
        attention_bias: bool = False,
        attention_dropout: float = 0.0,
        max_position_embeddings: int = 1048576,
        final_logit_softcapping: float | None = 30.0,
        index_n_heads: int = 32,
        index_head_dim: int = 128,
        index_topk: int = 2048,
        n_routed_experts: int = 128,
        n_shared_experts: int = 1,
        num_experts_per_tok: int = 4,
        routed_scaling_factor: float = 1.0,
        n_group: int = 1,
        topk_group: int = 1,
        first_k_dense_replace: int = 1,
        no_rope_layers: list[int] | tuple[int, ...] | None = None,
        no_rope_layer_interval: int = 4,
        kv_source_layers: list[int] | tuple[int, ...] | None = None,
        indexer_types: list[str] | tuple[str, ...] | None = None,
        index_topk_pattern: str | list[str] | tuple[str, ...] | None = None,
        index_topk_freq: int = 1,
        index_skip_topk_offset: int = 2,
        mlp_layer_types: list[str] | tuple[str, ...] | None = None,
        layer_types: list[str] | tuple[str, ...] | None = None,
        rope_parameters: dict[str, Any] | None = None,
        rope_scaling: dict[str, Any] | None = None,
        rope_theta: float | None = None,
        **kwargs,
    ):
        self.vocab = _integer("vocab_size", vocab_size)
        self.hidden_size = _integer("hidden_size", hidden_size)
        self.intermediate_size = _integer("intermediate_size", intermediate_size)
        self.moe_intermediate_size = _integer("moe_intermediate_size", moe_intermediate_size)
        self.layers_hidden = _integer("num_hidden_layers", num_hidden_layers)
        self.attention_heads = _integer("num_attention_heads", num_attention_heads)
        self.key_value_heads = _integer("num_key_value_heads", num_key_value_heads)
        if self.attention_heads != self.key_value_heads:
            raise ValueError("Mistral Large 4 requires equal attention and key/value head counts")
        self.kv_lora_rank = _integer("kv_lora_rank", kv_lora_rank)
        self.v_head_dim = _integer("v_head_dim", v_head_dim)
        self.qk_nope_head_dim = _integer("qk_nope_head_dim", qk_nope_head_dim)
        self.qk_rope_head_dim = _integer("qk_rope_head_dim", qk_rope_head_dim)
        if self.qk_rope_head_dim % 2:
            raise ValueError("qk_rope_head_dim must be even")
        if self.qk_rope_head_dim > 128:
            raise ValueError("qk_rope_head_dim must not exceed 128")
        derived_head_dim = self.qk_rope_head_dim
        if head_dim is not None and _integer("head_dim", head_dim) != derived_head_dim:
            raise ValueError("head_dim must equal qk_rope_head_dim")
        self.head_dim = derived_head_dim
        derived_qk = self.qk_nope_head_dim + self.qk_rope_head_dim
        if qk_head_dim is not None and _integer("qk_head_dim", qk_head_dim) != derived_qk:
            raise ValueError("qk_head_dim must equal qk_nope_head_dim + qk_rope_head_dim")
        self.qk_head_dim = derived_qk
        self.index_n_heads = _integer("index_n_heads", index_n_heads)
        self.index_head_dim = _integer("index_head_dim", index_head_dim)
        if self.qk_rope_head_dim > self.index_head_dim:
            raise ValueError("qk_rope_head_dim must not exceed index_head_dim")
        self.index_topk = _integer("index_topk", index_topk)
        self.n_routed_experts = _integer("n_routed_experts", n_routed_experts, minimum=2)
        self.n_shared_experts = _integer("n_shared_experts", n_shared_experts, minimum=0)
        self.experts_per_token = _integer("num_experts_per_tok", num_experts_per_tok)
        if self.experts_per_token > self.n_routed_experts:
            raise ValueError("num_experts_per_tok must not exceed n_routed_experts")
        if _integer("n_group", n_group) != 1 or _integer("topk_group", topk_group) != 1:
            raise ValueError("Mistral Large 4 requires one routing group and topk_group=1")
        self.n_group = 1
        self.topk_group = 1
        self.routed_scaling_factor = _finite(
            "routed_scaling_factor", routed_scaling_factor, positive=True
        )
        self.first_k_dense_replace = _integer(
            "first_k_dense_replace", first_k_dense_replace, minimum=0
        )
        if self.first_k_dense_replace > self.layers_hidden:
            raise ValueError("first_k_dense_replace cannot exceed the layer count")
        self.hidden_act = hidden_act
        if not isinstance(self.hidden_act, str) or not self.hidden_act:
            raise ValueError("hidden_act must be a non-empty string")
        self.rms_norm_eps = _finite("rms_norm_eps", rms_norm_eps, positive=True)
        self.initializer_range = _finite("initializer_range", initializer_range, positive=True)
        self.tie_word_embeddings = _boolean("tie_word_embeddings", tie_word_embeddings)
        if self.tie_word_embeddings:
            raise ValueError("Mistral Large 4 uses untied token embeddings and output head")
        self.use_cache = _boolean("use_cache", use_cache)
        self.output_router_logits = _boolean("output_router_logits", output_router_logits)
        self.attention_bias = _boolean("attention_bias", attention_bias)
        self.attention_dropout = _finite("attention_dropout", attention_dropout, positive=True, allow_zero=True)
        self.max_position_embeddings = _integer(
            "max_position_embeddings", max_position_embeddings
        )
        if final_logit_softcapping is not None:
            final_logit_softcapping = _finite(
                "final_logit_softcapping", final_logit_softcapping, positive=True, allow_zero=True
            )
        self.final_logit_softcapping = final_logit_softcapping
        self.layer_types = _layer_types(layer_types, self.layers_hidden)
        self.no_rope_layers = _rotary_mask(
            no_rope_layers, self.layers_hidden, no_rope_layer_interval
        )
        self.no_rope_layer_interval = _integer(
            "no_rope_layer_interval", no_rope_layer_interval
        )
        self.kv_source_layers = _kv_sources(
            kv_source_layers, self.layers_hidden, self.no_rope_layers
        )
        self.indexer_types = _indexer_types(
            indexer_types,
            index_topk_pattern,
            index_topk_freq,
            index_skip_topk_offset,
            self.layers_hidden,
        )
        self.index_topk_freq = _integer("index_topk_freq", index_topk_freq)
        self.index_skip_topk_offset = _integer(
            "index_skip_topk_offset", index_skip_topk_offset, minimum=0
        )
        self.mlp_layer_types = _mlp_types(
            mlp_layer_types, self.layers_hidden, self.first_k_dense_replace
        )
        self.rope_parameters = _normalize_rope(
            rope_parameters, rope_scaling, rope_theta, self.max_position_embeddings
        )
        self.rope_theta = self.rope_parameters["rope_theta"]
        self.bos_token_id = bos_token_id
        self.eos_token_id = eos_token_id
        self.pad_token_id = pad_token_id
        super().__init__(tie_word_embeddings=False, **kwargs)


class MistralLarge4VisionConfig(ModelingConfig):
    """Pixtral vision tower configuration with Mistral Large 4 defaults."""

    model_type = "pixtral"

    def __init__(
        self,
        hidden_size: int = 2048,
        intermediate_size: int = 6144,
        num_hidden_layers: int = 30,
        num_attention_heads: int = 16,
        num_channels: int = 3,
        image_size: int | list[int] | tuple[int, int] = 1540,
        patch_size: int | list[int] | tuple[int, int] = 14,
        hidden_act: str = "silu",
        attention_dropout: float = 0.0,
        initializer_range: float = 0.02,
        head_dim: int | None = None,
        rope_parameters: dict[str, Any] | None = None,
        rope_theta: float = 10000.0,
        **kwargs,
    ):
        self.hidden_size = _integer("hidden_size", hidden_size)
        self.intermediate_size = _integer("intermediate_size", intermediate_size)
        self.layers_hidden = _integer("num_hidden_layers", num_hidden_layers)
        self.attention_heads = _integer("num_attention_heads", num_attention_heads)
        self.channels = _integer("num_channels", num_channels)
        if self.hidden_size % self.attention_heads:
            raise ValueError("vision hidden_size must be divisible by attention heads")
        derived_head_dim = self.hidden_size // self.attention_heads
        if head_dim is not None and _integer("head_dim", head_dim) != derived_head_dim:
            raise ValueError("vision head_dim must equal hidden_size // attention_heads")
        self.head_dim = derived_head_dim
        self.image_size = _image_extent("image_size", image_size)
        self.patch_size = _image_extent("patch_size", patch_size)
        self.hidden_act = hidden_act
        if not isinstance(self.hidden_act, str) or not self.hidden_act:
            raise ValueError("hidden_act must be a non-empty string")
        self.attention_dropout = _finite(
            "attention_dropout", attention_dropout, positive=True, allow_zero=True
        )
        self.initializer_range = _finite("initializer_range", initializer_range, positive=True)
        params = {"rope_type": "axial", "rope_theta": rope_theta}
        if rope_parameters is not None:
            if not isinstance(rope_parameters, dict):
                raise ValueError("rope_parameters must be a mapping")
            params.update(dict(rope_parameters))
        if params.get("rope_type") != "axial":
            raise ValueError("Pixtral vision uses axial rotary positions")
        params["rope_theta"] = _finite("rope_theta", params.get("rope_theta"), positive=True)
        self.rope_parameters = params
        super().__init__(**kwargs)

    def to_dict(self) -> dict[str, Any]:
        data = super().to_dict()
        data.pop("layers_hidden", None)
        data.pop("attention_heads", None)
        data.pop("channels", None)
        data["num_hidden_layers"] = self.layers_hidden
        data["num_attention_heads"] = self.attention_heads
        data["num_channels"] = self.channels
        return data


def _image_extent(name: str, value: Any) -> int | list[int]:
    if isinstance(value, int) and not isinstance(value, bool):
        return _integer(name, value)
    if isinstance(value, (list, tuple)):
        if len(value) == 2:
            return [_integer(f"{name}[0]", value[0]), _integer(f"{name}[1]", value[1])]
        raise ValueError(f"{name}" if len(value) else f"{name} must not be empty")
    raise ValueError(f"{name} must be a positive integer or a pair of positive integers")


class MistralLarge4Config(ModelingConfig):
    """Composite configuration for the Mistral Large 4 multimodal model."""

    model_type = "mistral_large4"
    attribute_map = {"image_token_id": "image_token_index"}
    sub_configs = {
        "text_config": MistralLarge4TextConfig,
        "vision_config": MistralLarge4VisionConfig,
    }
    keys_to_ignore_at_inference = ["cache"]

    def __init__(
        self,
        text_config: Any = None,
        vision_config: Any = None,
        image_token_index: int = 10,
        vision_feature_layer: int | list[int] = -1,
        spatial_merge_size: int = 2,
        projector_hidden_act: str = "gelu",
        multimodal_projector_bias: bool = False,
        tie_word_embeddings: bool = False,
        **kwargs,
    ):
        if "image_token_id" in kwargs:
            alias = kwargs.pop("image_token_id")
            if image_token_index != 10 and alias != image_token_index:
                raise ValueError("image_token_id and image_token_index disagree")
            image_token_index = alias
        self.text_config = self._component("text_config", text_config)
        self.vision_config = self._component("vision_config", vision_config)
        self.image_token_index = _integer("image_token_index", image_token_index, minimum=0)
        self.vision_feature_layer = _feature_layers(vision_feature_layer)
        self.spatial_merge_size = _integer("spatial_merge_size", spatial_merge_size)
        if not isinstance(projector_hidden_act, str) or not projector_hidden_act:
            raise ValueError("projector_hidden_act must be a non-empty string")
        self.projector_hidden_act = projector_hidden_act
        self.multimodal_projector_bias = _boolean(
            "multimodal_projector_bias", multimodal_projector_bias
        )
        self.tie_word_embeddings = _boolean("tie_word_embeddings", tie_word_embeddings)
        if self.tie_word_embeddings:
            raise ValueError("Mistral Large 4 uses untied token embeddings and output head")
        super().__init__(tie_word_embeddings=False, **kwargs)

    def _component(self, field: str, value: Any):
        config_class = self.sub_configs[field]
        if isinstance(value, config_class):
            return value
        if isinstance(value, PreTrainedConfig):
            value = value.to_dict()
        if value is None:
            value = {}
        if not isinstance(value, dict):
            raise ValueError(f"{field} must be a mapping or a typed config")
        values = dict(value)
        values.pop("transformers_version", None)
        if "model_type" in values and field == "vision_config":
            values.pop("model_type", None)
        return config_class(**values)

    def to_dict(self) -> dict[str, Any]:
        data = super().to_dict()
        data["text_config"] = self.text_config.to_dict()
        data["vision_config"] = self.vision_config.to_dict()
        return data

    @classmethod
    def from_pretrained(cls, model_id_or_path, **kwargs):
        loaded = super().from_pretrained(model_id_or_path, **kwargs)
        from .checkpoint import annotate_config_fp8

        config = loaded[0] if kwargs.get("return_unused_kwargs", False) else loaded
        annotate_config_fp8(
            config,
            model_id_or_path,
            subfolder=kwargs.get("subfolder"),
        )
        return loaded


def _feature_layers(value: Any) -> int | list[int]:
    if isinstance(value, bool):
        raise ValueError("vision_feature_layer must be an integer or a non-empty list of integers")
    if isinstance(value, int):
        return value
    if isinstance(value, (list, tuple)):
        if not value:
            raise ValueError("vision_feature_layer list must not be empty")
        layers = []
        for item in value:
            if isinstance(item, bool) or not isinstance(item, int):
                raise ValueError("vision_feature_layer entries must be integers")
            layers.append(item)
        return layers
    raise ValueError("vision_feature_layer must be an integer or a non-empty list of integers")


__all__ = [
    "MistralLarge4Config",
    "MistralLarge4TextConfig",
    "MistralLarge4VisionConfig",
]
