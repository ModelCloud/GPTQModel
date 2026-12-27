# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Architecture-specific GGUF metadata and row-safe weight transforms.

The packed payload of a GPT-QModel GGUF checkpoint is a matrix of whole ggml
blocks: one block spans a contiguous run of ``in_features`` values inside a
single output row. A transform is therefore only byte-safe when it moves or
splits **output rows**. Anything that reorders input columns, or that changes a
block's scale/min/code, crosses a block boundary and needs a
dequantize/requantize pass that packaging does not perform; those layouts are
refused instead of written incorrectly.

An architecture with no registered spec has no known transform set. Packaging
refuses it by default and only falls back to the generic name map and metadata
when the caller explicitly accepts that no weight transform is applied.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from typing import Any, Iterable, Mapping

import numpy as np
import pcre

from .errors import (
    CheckpointFormatError,
    PackageError,
    UnsafeTransformError,
    UnsupportedArchitectureError,
    UnsupportedTensorError,
)


#: Leaf requirements in one target graph declaration.
REQUIRED = "required"
OPTIONAL = "optional"
FORBIDDEN = "forbidden"

#: Source tensors that are derived state, not weights a GGUF file can store.
DERIVED_BUFFER_SUFFIXES = (
    ".rotary_emb.inv_freq",
    ".attention.masked_bias",
    ".attention.bias",
)


def head_dim(config: Mapping[str, Any]) -> int:
    explicit = config.get("head_dim")
    if explicit:
        return int(explicit)
    return int(config["hidden_size"]) // int(config["num_attention_heads"])


def query_dim(config: Mapping[str, Any]) -> int:
    return int(config["num_attention_heads"]) * head_dim(config)


def key_value_dim(config: Mapping[str, Any]) -> int:
    heads = config.get("num_key_value_heads")
    return int(heads if heads is not None else config["num_attention_heads"]) * head_dim(config)


def dense_decoder_shape(gguf_name: str, config: Mapping[str, Any]) -> tuple[int, ...] | None:
    """Return the logical HF ``[out, in]`` shape a dense decoder tensor must have."""

    hidden = int(config["hidden_size"])
    vocab = int(config["vocab_size"])
    query = query_dim(config)
    kv = key_value_dim(config)
    dim = head_dim(config)

    direct: dict[str, tuple[int, ...]] = {
        "token_embd.weight": (vocab, hidden),
        "output_norm.weight": (hidden,),
        "output.weight": (vocab, hidden),
        "rope_freqs.weight": (dim // 2,),
    }
    if gguf_name in direct:
        return direct[gguf_name]

    match = pcre.fullmatch(r"blk\.\d+\.(.+)", gguf_name)
    if match is None:
        return None

    block: dict[str, tuple[int, ...]] = {
        "attn_norm.weight": (hidden,),
        "attn_q.weight": (query, hidden),
        "attn_k.weight": (kv, hidden),
        "attn_v.weight": (kv, hidden),
        "attn_output.weight": (hidden, query),
        "attn_q.bias": (query,),
        "attn_k.bias": (kv,),
        "attn_v.bias": (kv,),
        "attn_output.bias": (hidden,),
        "attn_q_norm.weight": (dim,),
        "attn_k_norm.weight": (dim,),
        "ffn_norm.weight": (hidden,),
    }
    intermediate = config.get("intermediate_size")
    if intermediate:
        size = int(intermediate)
        block["ffn_gate.weight"] = (size, hidden)
        block["ffn_up.weight"] = (size, hidden)
        block["ffn_down.weight"] = (hidden, size)
        block["ffn_gate.bias"] = (size,)
        block["ffn_up.bias"] = (size,)
        block["ffn_down.bias"] = (hidden,)
    return block.get(match.group(1))


def llama_row_permutation(rows: int, n_head: int) -> np.ndarray:
    """Row order llama.cpp applies to ``q_proj``/``k_proj`` weights and biases.

    Mirrors ``convert_hf_to_gguf.LlamaModel.permute``: the per-head rotary
    halves are interleaved. The permutation moves whole rows, so a packed
    ``qweight`` keeps every block intact.
    """

    if n_head < 1 or rows % (2 * n_head) != 0:
        raise UnsafeTransformError(
            f"llama.cpp's q/k permutation needs `rows` divisible by 2*heads, got rows={rows}, heads={n_head}."
        )
    dim = rows // n_head // 2
    return np.arange(rows).reshape(n_head, 2, dim).swapaxes(1, 2).reshape(-1)


def _rope_parameters(config: Mapping[str, Any]) -> dict[str, Any]:
    parameters = config.get("rope_parameters")
    if parameters is None:
        parameters = config.get("rope_scaling")
    if parameters is None:
        parameters = {}
    if not isinstance(parameters, Mapping):
        raise CheckpointFormatError("package(): RoPE parameters must be a JSON object.")
    if "full_attention" in parameters or "sliding_attention" in parameters:
        raise UnsafeTransformError("package(): layer-specific RoPE parameters are unsupported.")

    rope = dict(parameters)
    rope["rope_type"] = str(rope.get("rope_type") or rope.get("type") or "default").lower()
    rope.setdefault("rope_theta", config.get("rope_theta", 10000.0))
    return rope


def _positive_rope_value(rope: Mapping[str, Any], key: str, default: float | None = None) -> float:
    value = rope.get(key, default)
    if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
        raise CheckpointFormatError(f"package(): RoPE {key} must be a positive finite number, got {value!r}.")
    return float(value)


def llama3_rope_freqs(config: Mapping[str, Any]) -> np.ndarray:
    """Build the ``rope_freqs.weight`` table llama.cpp's Llama-3 scaling expects."""

    rope = _rope_parameters(config)
    base = _positive_rope_value(rope, "rope_theta")
    dim = head_dim(config)
    freqs = 1.0 / (base ** (np.arange(0, dim, 2, dtype=np.float32) / dim))

    factor = _positive_rope_value(rope, "factor", 8.0)
    low_factor = _positive_rope_value(rope, "low_freq_factor", 1.0)
    high_factor = _positive_rope_value(rope, "high_freq_factor", 4.0)
    old_context = _positive_rope_value(rope, "original_max_position_embeddings", 8192)
    if high_factor <= low_factor:
        raise CheckpointFormatError("package(): Llama-3 RoPE requires high_freq_factor > low_freq_factor.")
    low_wavelen = old_context / low_factor
    high_wavelen = old_context / high_factor

    values = []
    for freq in freqs:
        wavelen = 2 * math.pi / float(freq)
        if wavelen < high_wavelen:
            values.append(1.0)
        elif wavelen > low_wavelen:
            values.append(factor)
        else:
            smooth = (old_context / wavelen - low_factor) / (high_factor - low_factor)
            values.append(1.0 / ((1.0 - smooth) / factor + smooth))
    return np.asarray(values, dtype=np.float32)


def _config_int(config: Mapping[str, Any], key: str) -> int:
    value = config.get(key)
    if type(value) is not int or value < 1:
        raise CheckpointFormatError(
            f"package(): `config.json` must declare an integer `{key}`, got {value!r}."
        )
    return value


def _config_float(config: Mapping[str, Any], key: str) -> float:
    value = config.get(key)
    if (
        not isinstance(value, (int, float))
        or isinstance(value, bool)
        or not math.isfinite(value)
        or value <= 0
    ):
        raise CheckpointFormatError(
            f"package(): `config.json` must declare a positive `{key}`, got {value!r}."
        )
    return float(value)


@dataclass(frozen=True)
class TensorLeaf:
    """One logical tensor in a target graph, with the shape the graph loads."""

    name: str
    shape: tuple[int, ...]
    requirement: str = REQUIRED
    reason: str = ""

    def __post_init__(self) -> None:
        if self.requirement not in (REQUIRED, OPTIONAL, FORBIDDEN):
            raise ValueError(f"unknown target-graph leaf requirement {self.requirement!r}")
        object.__setattr__(self, "shape", tuple(int(value) for value in self.shape))


@dataclass(frozen=True)
class ResolvedDims:
    """Dimensions resolved once from the source config and used for every shape."""

    vocab_size: int
    hidden_size: int
    intermediate_size: int
    num_hidden_layers: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    query_dim: int
    key_value_dim: int
    max_position_embeddings: int
    rms_norm_eps: float
    rope_type: str


@dataclass(frozen=True)
class TargetGraph:
    """The llama.cpp graph a verified architecture will load, declared up front.

    ``global_leaves`` and ``block_leaves`` are the single source of truth for
    missing leaves, supplied leaves, forbidden leaves and their logical shapes.
    ``metadata`` holds the family metadata those shapes depend on, resolved
    from the same dimensions.
    """

    arch: str
    dims: ResolvedDims
    metadata: Mapping[str, Any]
    global_leaves: Mapping[str, TensorLeaf]
    block_leaves: Mapping[str, TensorLeaf]
    derived_buffers: tuple[str, ...] = DERIVED_BUFFER_SUFFIXES

    @property
    def requires_output_projection(self) -> bool:
        return self.global_leaves["output.weight"].requirement == REQUIRED

    def leaf(self, gguf_name: str) -> TensorLeaf | None:
        leaf = self.global_leaves.get(gguf_name)
        if leaf is not None:
            return leaf
        match = pcre.fullmatch(r"blk\.(\d+)\.(.+)", gguf_name)
        if match is None:
            return None
        block = int(match.group(1))
        if block >= self.dims.num_hidden_layers:
            return None
        return self.block_leaves.get(match.group(2))

    def expanded(self) -> dict[str, TensorLeaf]:
        leaves = dict(self.global_leaves)
        for block in range(self.dims.num_hidden_layers):
            for name, leaf in self.block_leaves.items():
                leaves[f"blk.{block}.{name}"] = leaf
        return leaves

    def by_requirement(self, requirement: str) -> dict[str, TensorLeaf]:
        return {name: leaf for name, leaf in self.expanded().items() if leaf.requirement == requirement}

    def missing(self, present: Iterable[str]) -> list[str]:
        present = set(present)
        return sorted(
            name
            for name, leaf in self.expanded().items()
            if leaf.requirement == REQUIRED and name not in present
        )

    def is_derived_buffer(self, source_name: str) -> bool:
        return ("." + source_name).endswith(self.derived_buffers)

    def check(self, gguf_name: str, shape: tuple[int, ...]) -> None:
        """Validate one supplied tensor against the same declaration used for missing leaves."""

        leaf = self.leaf(gguf_name)
        if leaf is None:
            raise UnsupportedTensorError(
                f"package(): `{gguf_name}` is not part of the `{self.arch}` target graph; refusing to emit a "
                "tensor the graph does not declare."
            )
        if leaf.requirement == FORBIDDEN:
            detail = f": {leaf.reason}" if leaf.reason else "."
            raise UnsafeTransformError(
                f"package(): `{gguf_name}` (leaf `{leaf.name}`) is forbidden by the `{self.arch}` target "
                f"graph{detail}"
            )
        expected = tuple(int(value) for value in leaf.shape)
        actual = tuple(int(value) for value in shape)
        if actual != expected:
            raise UnsafeTransformError(
                f"package(): `{gguf_name}` has logical shape {actual}, but the `{self.arch}` target graph "
                f"declares leaf `{leaf.name}` with shape {expected}. Packed rows are byte-exact only when the "
                "declared shape matches; padding, a column-wise permutation, or a fused layout would need a "
                "dequantize/requantize pass, which packaging does not perform."
            )

    def verify_file(self, written: Mapping[str, tuple[int, ...]]) -> None:
        """Check the file read back from disk against the contract, not the plan."""

        problems: list[str] = []
        for name, shape in written.items():
            leaf = self.leaf(name)
            if leaf is None:
                problems.append(f"{name} is not declared")
            elif leaf.requirement == FORBIDDEN:
                problems.append(f"{name} is forbidden")
            elif tuple(int(value) for value in shape) != tuple(int(value) for value in leaf.shape):
                problems.append(f"{name} has shape {tuple(shape)}, expected {leaf.shape}")
        missing = self.missing(written)
        if problems or missing:
            raise PackageError(
                f"package(): the written file does not match the `{self.arch}` target graph "
                f"(problems={problems[:5]}, missing={missing[:5]})."
            )


@dataclass(frozen=True)
class ArchSpec:
    """Declared layout knowledge for one GGUF architecture string."""

    arch: str = ""
    tokenizer_pre_by_model: Mapping[str, str] = field(default_factory=dict)
    verified: bool = False
    rope_types: tuple[str, ...] = ("default", "linear")
    derived_buffers: tuple[str, ...] = DERIVED_BUFFER_SUFFIXES

    def tokenizer_pre(self, model_kind: str) -> str | None:
        return self.tokenizer_pre_by_model.get(model_kind)

    def row_permutation(self, gguf_name: str, config: Mapping[str, Any]) -> np.ndarray | None:
        """Row order for a packed or dense tensor, or ``None`` to keep it as stored."""

        return None

    def extra_tensors(self, config: Mapping[str, Any]) -> Mapping[str, np.ndarray]:
        return {}

    def extra_metadata(self, config: Mapping[str, Any]) -> Mapping[str, Any]:
        rope = _rope_parameters(config)
        rope_type = rope["rope_type"]
        if self.verified and rope_type not in self.rope_types:
            raise UnsafeTransformError(f"package(): the {self.arch} layout cannot export RoPE type {rope_type!r}.")
        rotary_factor = rope.get("partial_rotary_factor", config.get("partial_rotary_factor", 1.0))
        if self.verified and rotary_factor not in (None, 1.0):
            raise UnsafeTransformError(f"package(): the {self.arch} layout requires full rotary dimensions.")

        metadata: dict[str, Any] = {f"{self.arch}.rope.freq_base": _positive_rope_value(rope, "rope_theta")}
        if rope_type == "linear":
            metadata[f"{self.arch}.rope.scaling.type"] = "linear"
            metadata[f"{self.arch}.rope.scaling.factor"] = _positive_rope_value(rope, "factor")
        return metadata

    def with_config_defaults(self, config: Mapping[str, Any]) -> Mapping[str, Any]:
        """Resolve omitted layout fields from the same config class as the source model.

        This is the one config resolution for a verified architecture: the
        target graph, its shapes and its metadata are all built from the result.
        """

        if not self.verified:
            return config
        from ..models.ports.native.auto import CONFIG_MAPPING

        config_class = CONFIG_MAPPING[self.arch]
        fields = (
            "vocab_size", "hidden_size", "intermediate_size", "num_hidden_layers",
            "num_attention_heads", "num_key_value_heads", "head_dim",
            "max_position_embeddings", "rms_norm_eps", "hidden_act",
            "attention_bias", "mlp_bias", "tie_word_embeddings",
            "use_sliding_window", "sliding_window", "max_window_layers", "layer_types",
            "rope_theta", "partial_rotary_factor",
        )
        # Only inject attributes the family config class actually declares.
        # A missing class attribute means "no class-level default" (for
        # example transformers 5 moved `rope_theta` into `rope_parameters`),
        # and injecting `None` would shadow the documented fallback.
        defaults = {key: getattr(config_class, key) for key in fields if hasattr(config_class, key)}
        # `rope_theta` is the one field whose documented default is not a
        # class attribute: transformers resolves it from `default_theta`
        # (10000.0 for qwen2/qwen3/llama) when `rope_parameters` omits it.
        if defaults.get("rope_theta") is None:
            defaults["rope_theta"] = getattr(config_class, "default_theta", 10000.0)
        return {**defaults, **config}

    def target_graph(self, config: Mapping[str, Any], n_blocks: int) -> TargetGraph:
        """Resolve and validate the whole target graph before any tensor is planned."""

        if not self.verified:
            raise UnsupportedArchitectureError(
                f"package(): architecture `{self.arch}` has no verified target graph; "
                "only the explicit unverified path may package it."
            )
        dims = self._dims(config, n_blocks)
        self._validate(config, dims, n_blocks)
        return TargetGraph(
            arch=self.arch,
            dims=dims,
            metadata=self._metadata(config, dims),
            global_leaves=self._global_leaves(config, dims),
            block_leaves=self._block_leaves(config, dims),
            derived_buffers=self.derived_buffers,
        )

    def _dims(self, config: Mapping[str, Any], n_blocks: int) -> ResolvedDims:
        heads = _config_int(config, "num_attention_heads")
        kv_heads_value = config.get("num_key_value_heads")
        kv_heads = heads if kv_heads_value is None else _config_int(config, "num_key_value_heads")
        dim = head_dim(config)
        return ResolvedDims(
            vocab_size=_config_int(config, "vocab_size"),
            hidden_size=_config_int(config, "hidden_size"),
            intermediate_size=_config_int(config, "intermediate_size"),
            num_hidden_layers=int(n_blocks),
            num_attention_heads=heads,
            num_key_value_heads=kv_heads,
            head_dim=dim,
            query_dim=heads * dim,
            key_value_dim=kv_heads * dim,
            max_position_embeddings=_config_int(config, "max_position_embeddings"),
            rms_norm_eps=_config_float(config, "rms_norm_eps"),
            rope_type=_rope_parameters(config)["rope_type"],
        )

    def _validate(self, config: Mapping[str, Any], dims: ResolvedDims, n_blocks: int) -> None:
        activation = config.get("hidden_act", "silu")
        if activation not in ("silu", "swish"):
            raise UnsafeTransformError(
                f"package(): the {self.arch} layout uses SiLU and cannot export hidden_act={activation!r}."
            )
        rope = _rope_parameters(config)
        rope_type = rope["rope_type"]
        if rope_type not in self.rope_types:
            raise UnsafeTransformError(
                f"package(): the {self.arch} layout cannot export RoPE type {rope_type!r}."
            )
        rotary_factor = rope.get("partial_rotary_factor", config.get("partial_rotary_factor", 1.0))
        if rotary_factor not in (None, 1.0):
            raise UnsafeTransformError(
                f"package(): the {self.arch} layout requires full rotary dimensions."
            )
        layer_types = config.get("layer_types")
        if layer_types is not None:
            sliding = "sliding_attention" in layer_types
        else:
            sliding = (
                config.get("use_sliding_window")
                and config.get("sliding_window", 4096)
                and n_blocks > config.get("max_window_layers", 28)
            )
        if sliding:
            raise UnsafeTransformError(
                f"package(): the {self.arch} layout cannot export sliding-window attention."
            )

    def _metadata(self, config: Mapping[str, Any], dims: ResolvedDims) -> Mapping[str, Any]:
        metadata: dict[str, Any] = {
            f"{self.arch}.context_length": dims.max_position_embeddings,
            f"{self.arch}.embedding_length": dims.hidden_size,
            f"{self.arch}.feed_forward_length": dims.intermediate_size,
            f"{self.arch}.attention.head_count": dims.num_attention_heads,
            f"{self.arch}.attention.head_count_kv": dims.num_key_value_heads,
            f"{self.arch}.rope.dimension_count": dims.head_dim,
            f"{self.arch}.attention.key_length": dims.head_dim,
            f"{self.arch}.attention.value_length": dims.head_dim,
            f"{self.arch}.attention.layer_norm_rms_epsilon": dims.rms_norm_eps,
            f"{self.arch}.vocab_size": dims.vocab_size,
        }
        metadata.update(self.extra_metadata(config))
        return metadata

    def _global_leaves(self, config: Mapping[str, Any], dims: ResolvedDims) -> Mapping[str, TensorLeaf]:
        tied = bool(config.get("tie_word_embeddings"))
        output_requirement = OPTIONAL if tied else REQUIRED
        rope_requirement = REQUIRED if dims.rope_type == "llama3" else FORBIDDEN
        return {
            "token_embd.weight": TensorLeaf("token_embd.weight", (dims.vocab_size, dims.hidden_size)),
            "output_norm.weight": TensorLeaf("output_norm.weight", (dims.hidden_size,)),
            "output.weight": TensorLeaf(
                "output.weight",
                (dims.vocab_size, dims.hidden_size),
                output_requirement,
                reason="tied embeddings reuse token_embd",
            ),
            "rope_freqs.weight": TensorLeaf(
                "rope_freqs.weight",
                (dims.head_dim // 2,),
                rope_requirement,
                reason="only the llama3 RoPE layout writes rope_freqs",
            ),
        }

    def _block_leaves(self, config: Mapping[str, Any], dims: ResolvedDims) -> Mapping[str, TensorLeaf]:
        attention_bias = bool(config.get("attention_bias"))
        mlp_bias = bool(config.get("mlp_bias"))
        attention_reason = "the resolved config does not declare an attention bias"
        mlp_reason = "the resolved config does not declare an MLP bias"
        attention_requirement = REQUIRED if attention_bias else FORBIDDEN
        mlp_requirement = REQUIRED if mlp_bias else FORBIDDEN
        hidden = dims.hidden_size
        query = dims.query_dim
        kv = dims.key_value_dim
        dim = dims.head_dim
        intermediate = dims.intermediate_size
        return {
            "attn_norm.weight": TensorLeaf("attn_norm.weight", (hidden,)),
            "attn_q.weight": TensorLeaf("attn_q.weight", (query, hidden)),
            "attn_q.bias": TensorLeaf(
                "attn_q.bias", (query,), attention_requirement, reason=attention_reason
            ),
            "attn_k.weight": TensorLeaf("attn_k.weight", (kv, hidden)),
            "attn_k.bias": TensorLeaf(
                "attn_k.bias", (kv,), attention_requirement, reason=attention_reason
            ),
            "attn_v.weight": TensorLeaf("attn_v.weight", (kv, hidden)),
            "attn_v.bias": TensorLeaf(
                "attn_v.bias", (kv,), attention_requirement, reason=attention_reason
            ),
            "attn_q_norm.weight": TensorLeaf(
                "attn_q_norm.weight", (dim,), FORBIDDEN, reason="the target graph has no q norm"
            ),
            "attn_k_norm.weight": TensorLeaf(
                "attn_k_norm.weight", (dim,), FORBIDDEN, reason="the target graph has no k norm"
            ),
            "attn_output.weight": TensorLeaf("attn_output.weight", (hidden, query)),
            "attn_output.bias": TensorLeaf(
                "attn_output.bias", (hidden,), attention_requirement, reason=attention_reason
            ),
            "ffn_norm.weight": TensorLeaf("ffn_norm.weight", (hidden,)),
            "ffn_gate.weight": TensorLeaf("ffn_gate.weight", (intermediate, hidden)),
            "ffn_gate.bias": TensorLeaf(
                "ffn_gate.bias", (intermediate,), mlp_requirement, reason=mlp_reason
            ),
            "ffn_up.weight": TensorLeaf("ffn_up.weight", (intermediate, hidden)),
            "ffn_up.bias": TensorLeaf(
                "ffn_up.bias", (intermediate,), mlp_requirement, reason=mlp_reason
            ),
            "ffn_down.weight": TensorLeaf("ffn_down.weight", (hidden, intermediate)),
            "ffn_down.bias": TensorLeaf(
                "ffn_down.bias", (hidden,), mlp_requirement, reason=mlp_reason
            ),
        }


@dataclass(frozen=True)
class Qwen2Spec(ArchSpec):
    """Qwen2 layout: q/k/v biases always, no output or MLP bias, q width == hidden."""

    arch: str = "qwen2"
    tokenizer_pre_by_model: Mapping[str, str] = field(default_factory=lambda: {"gpt2": "qwen2"})
    verified: bool = True

    def _validate(self, config: Mapping[str, Any], dims: ResolvedDims, n_blocks: int) -> None:
        super()._validate(config, dims, n_blocks)
        if dims.query_dim != dims.hidden_size:
            raise UnsafeTransformError(
                "package(): the qwen2 layout requires query width to equal hidden_size."
            )

    def _block_leaves(self, config: Mapping[str, Any], dims: ResolvedDims) -> Mapping[str, TensorLeaf]:
        leaves = dict(super()._block_leaves(config, dims))
        for name in ("attn_q.bias", "attn_k.bias", "attn_v.bias"):
            leaves[name] = replace(leaves[name], requirement=REQUIRED, reason="")
        leaves["attn_output.bias"] = replace(
            leaves["attn_output.bias"],
            requirement=FORBIDDEN,
            reason="the qwen2 graph has no output projection bias",
        )
        for name in ("ffn_gate.bias", "ffn_up.bias", "ffn_down.bias"):
            leaves[name] = replace(
                leaves[name], requirement=FORBIDDEN, reason="the qwen2 graph has no MLP bias"
            )
        return leaves


@dataclass(frozen=True)
class Qwen3Spec(ArchSpec):
    """Qwen3 layout: q/k norms, no attention bias, no MLP bias."""

    arch: str = "qwen3"
    tokenizer_pre_by_model: Mapping[str, str] = field(default_factory=lambda: {"gpt2": "qwen2"})
    verified: bool = True

    def _validate(self, config: Mapping[str, Any], dims: ResolvedDims, n_blocks: int) -> None:
        super()._validate(config, dims, n_blocks)
        if config.get("attention_bias"):
            raise UnsafeTransformError(
                "package(): the qwen3 layout cannot represent the output projection bias."
            )

    def _block_leaves(self, config: Mapping[str, Any], dims: ResolvedDims) -> Mapping[str, TensorLeaf]:
        leaves = dict(super()._block_leaves(config, dims))
        for name in ("attn_q.bias", "attn_k.bias", "attn_v.bias"):
            leaves[name] = replace(
                leaves[name], requirement=FORBIDDEN, reason="the qwen3 graph has no attention bias"
            )
        leaves["attn_output.bias"] = replace(
            leaves["attn_output.bias"],
            requirement=FORBIDDEN,
            reason="the qwen3 graph has no output projection bias",
        )
        for name in ("ffn_gate.bias", "ffn_up.bias", "ffn_down.bias"):
            leaves[name] = replace(
                leaves[name], requirement=FORBIDDEN, reason="the qwen3 graph has no MLP bias"
            )
        leaves["attn_q_norm.weight"] = TensorLeaf("attn_q_norm.weight", (dims.head_dim,), REQUIRED)
        leaves["attn_k_norm.weight"] = TensorLeaf("attn_k_norm.weight", (dims.head_dim,), REQUIRED)
        return leaves


@dataclass(frozen=True)
class LlamaSpec(ArchSpec):
    """Llama layout: rotary-interleaved q/k rows and optional Llama-3 rope table."""

    arch: str = "llama"
    tokenizer_pre_by_model: Mapping[str, str] = field(default_factory=lambda: {"gpt2": "llama-bpe"})
    verified: bool = True
    rope_types: tuple[str, ...] = ("default", "linear", "llama3")

    def row_permutation(self, gguf_name: str, config: Mapping[str, Any]) -> np.ndarray | None:
        heads = int(config["num_attention_heads"])
        if gguf_name.endswith(".attn_q.weight") or gguf_name.endswith(".attn_q.bias"):
            return llama_row_permutation(heads * head_dim(config), heads)
        if gguf_name.endswith(".attn_k.weight") or gguf_name.endswith(".attn_k.bias"):
            kv_heads = int(config.get("num_key_value_heads") or heads)
            return llama_row_permutation(kv_heads * head_dim(config), kv_heads)
        return None

    def extra_tensors(self, config: Mapping[str, Any]) -> Mapping[str, np.ndarray]:
        if _rope_parameters(config)["rope_type"] != "llama3":
            return {}
        return {"rope_freqs.weight": llama3_rope_freqs(config)}


#: Architectures whose packed layout and metadata this writer has verified.
ARCH_SPECS: Mapping[str, ArchSpec] = {
    "qwen2": Qwen2Spec(),
    "qwen3": Qwen3Spec(),
    "llama": LlamaSpec(),
}


def resolve_spec(arch: str, allow_unverified: bool) -> ArchSpec:
    spec = ARCH_SPECS.get(arch)
    if spec is not None:
        return spec
    if not allow_unverified:
        raise UnsupportedArchitectureError(
            f"package(): no verified GGUF layout is registered for architecture `{arch}`. "
            f"Registered: {sorted(ARCH_SPECS)}. Pass `allow_unverified_arch=True` to use the generic "
            "name map and metadata; that applies no weight transform, so an architecture that needs a "
            "column-wise or fused-layout transform will be written incorrectly."
        )
    return ArchSpec(arch=arch, verified=False)


__all__ = [
    "ARCH_SPECS",
    "ArchSpec",
    "DERIVED_BUFFER_SUFFIXES",
    "FORBIDDEN",
    "LlamaSpec",
    "OPTIONAL",
    "Qwen2Spec",
    "Qwen3Spec",
    "REQUIRED",
    "ResolvedDims",
    "TargetGraph",
    "TensorLeaf",
    "dense_decoder_shape",
    "head_dim",
    "key_value_dim",
    "llama3_rope_freqs",
    "llama_row_permutation",
    "query_dim",
    "resolve_spec",
]
