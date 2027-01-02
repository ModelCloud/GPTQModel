# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Checkpoint spellings for canonical embedding, feed-forward, and norm leaves."""

from dataclasses import dataclass
from typing import Optional


# GLM2/3/4 store gate and up rows in one matrix. The generic FFN alias
# dense_h_to_4h -> up identifies a different layout in other families.
CHATGLM_FUSED_GATE_UP = ".mlp.fused_gate_up."
CHATGLM_FUSED_GATE_UP_ALIASES = (".mlp.dense_h_to_4h.", ".mlp.up.")


def chatglm_checkpoint_key_for_load(name):
    name = name.replace("transformer.embedding.word_embeddings.", "transformer.embedding.token_embedding.")
    name = name.replace(".post_attention_layernorm.", ".post_attn_layernorm.")
    for source in CHATGLM_FUSED_GATE_UP_ALIASES:
        name = name.replace(source, CHATGLM_FUSED_GATE_UP)
    return name


def chatglm_checkpoint_key_for_save(name):
    name = name.replace(".post_attn_layernorm.", ".post_attention_layernorm.")
    return name.replace(
        "transformer.embedding.token_embedding.", "transformer.embedding.word_embeddings."
    ).replace(CHATGLM_FUSED_GATE_UP, CHATGLM_FUSED_GATE_UP_ALIASES[0])


# Tied BART-family exports may retain either stack's token table.
BART_SHARED_EMBEDDING_ALIASES = tuple(
    (r"^model\.shared(?=\.|$)", f"model.{side}.{leaf}")
    for side in ("decoder", "encoder")
    for leaf in ("embed_tokens", "token_embedding")
)


TOKEN_EMBEDDING_ALIASES = (
    "embed_tokens",
    "word_embeddings",
    "wte",
    "tok_embeddings",
    "embed_in",
)

FFN_PROJECTION_ALIASES = {
    "gate_proj": "gate",
    "w1": "gate",
    "up_proj": "up",
    "w3": "up",
    "down_proj": "down",
    "w2": "down",
    "gate_up": "fused_gate_up",
    "gate_up_proj": "fused_gate_up",
    "dense_h_to_4h": "up",
    "dense_4h_to_h": "down",
    "intermediate_dense": "up",
    "output_dense": "down",
    "lin1": "up",
    "lin2": "down",
    "c_fc": "up",
    "c_proj": "down",
    "c_fc_0": "gate",
    "c_fc_1": "up",
    # BART/OPT-family feed-forward pair sits directly on the decoder layer.
    "fc1": "up",
    "fc2": "down",
    "layer_1": "up",
    "layer_2": "down",
    # ModernBERT publishes its fused gate/up as ``Wi`` and its down as ``Wo``.
    "Wi": "fused_gate_up",
    "Wo": "down",
    # CodeGen names the pair ``fc_in``/``fc_out``.
    "fc_in": "up",
    "fc_out": "down",
}

NORM_PROJECTION_ALIASES = {
    "attention_norm": "input_layernorm",
    "attention_layernorm": "input_layernorm",
    "post_attention_layernorm": "post_attn_layernorm",
    "pre_attention_layernorm": "pre_attn_layernorm",
    "post_attention_layernorm_2": "post_attn_layernorm_2",
    "ln_1": "input_layernorm",
    "ln_2": "post_attn_layernorm",
    "norm1": "input_layernorm",
    "layer_norm1": "input_layernorm",
    "post_layernorm": "final_layernorm",
    "norm2": "post_attn_layernorm",
    "layer_norm2": "post_attn_layernorm",
    "rms_norm1": "input_layernorm",
    "rms_norm2": "post_attn_layernorm",
    "ln_f": "final_layernorm",
    "norm_f": "final_layernorm",
    "final_layer_norm": "final_layernorm",
    "word_embeddings_layernorm": "token_embedding_layernorm",
    "dense_bias": "out_bias",
    "feed_forward_layer_norm": "mlp_layer_norm",
}

DEFAULT_CHECKPOINT_LEAVES = {
    "speaker_objective": "objective",
    "attn_input": "attention_input",
    "relative_attn_bias": "relative_attention_bias",
    "global_relative_attn_bias": "global_relative_attention_bias",
    "relative_attn_bias_layer": "relative_attention_bias_layer",
    "attn_sink_bias": "attention_sink_bias",
    "layernorm_before_attn": "layernorm_before_attention",
    "attn_residual_gate": "attention_residual_gate",
    "post_attn_residual": "post_attention_residual",
    "post_attn_residual_scale": "post_attention_residual_scale",
    "token_embedding": "embed_tokens",
    "gate": "gate_proj",
    "up": "up_proj",
    "down": "down_proj",
    "fused_gate_up": "gate_up_proj",
    "input_layernorm": "input_layernorm",
    "post_attn_layernorm": "post_attention_layernorm",
    "pre_attn_layernorm": "pre_attention_layernorm",
    "post_attn_layernorm_2": "post_attention_layernorm_2",
    "final_layernorm": "final_layernorm",
    "token_embedding_layernorm": "word_embeddings_layernorm",
    "mlp_layer_norm": "feed_forward_layer_norm",
    "out_bias": "dense_bias",
}


@dataclass(frozen=True)
class DenseExportFusion:
    """One tensor that dense export must reconstruct from split source weights.

    Each inner source group is concatenated along ``concat_dim``. When
    ``stack_dim`` is set, the concatenated groups are stacked along that
    dimension in order, which turns per-expert projections into one bank.
    """

    target: str
    source_groups: tuple[tuple[str, ...], ...]
    concat_dim: int = 0
    stack_dim: Optional[int] = None

    @property
    def source_keys(self) -> tuple[str, ...]:
        return tuple(key for group in self.source_groups for key in group)


_ALIAS_TO_CANONICAL = {
    "objective": "speaker_objective",
    "attention_input": "attn_input",
    "relative_attention_bias": "relative_attn_bias",
    "global_relative_attention_bias": "global_relative_attn_bias",
    "relative_attention_bias_layer": "relative_attn_bias_layer",
    "attention_sink_bias": "attn_sink_bias",
    "layernorm_before_attention": "layernorm_before_attn",
    "attention_residual_gate": "attn_residual_gate",
    "post_attention_residual": "post_attn_residual",
    "post_attention_residual_scale": "post_attn_residual_scale",
    **dict.fromkeys(TOKEN_EMBEDDING_ALIASES, "token_embedding"),
    **FFN_PROJECTION_ALIASES,
    **NORM_PROJECTION_ALIASES,
}

_CANONICAL_TO_ALIASES = {}
for _alias, _canonical in _ALIAS_TO_CANONICAL.items():
    _CANONICAL_TO_ALIASES.setdefault(_canonical, []).append(_alias)
_CANONICAL_TO_ALIASES = {canonical: tuple(aliases) for canonical, aliases in _CANONICAL_TO_ALIASES.items()}

# Expert banks publish their bias under the checkpoint's projection spelling.
# Keep the aliases explicit so a generic suffix match cannot capture an
# unrelated key such as ``qkv_bias`` or ``o_proj_bias``.
EXPERT_BIAS_ALIASES = {
    "gate": ("gate_proj_bias",),
    "up": ("up_proj_bias",),
    "down": ("down_proj_bias",),
    "fused_gate_up": ("gate_up_proj_bias",),
}


def expert_projection_bias_candidates(projection: str) -> tuple[str, ...]:
    """Return checkpoint bias leaves for one canonical expert projection.

    The runtime spelling is tried first, followed by the explicit aliases.
    """

    primary = f"{projection}_bias"
    aliases = EXPERT_BIAS_ALIASES.get(projection, ())
    return (primary, *(alias for alias in aliases if alias != primary))


_FFN_CONTAINERS = {
    "block_sparse_moe",
    "experts",
    "feed_forward",
    "ff",
    "ffn",
    "ffns",
    # Inkling-2 loop layers wrap an FFN in per-branch message gates.
    "k_message_gate",
    "mlp_message_gate",
    "modality_projection",
    "q_message_gate",
    "v_message_gate",
    # Vision encoders stack their patch merger as a gated MLP.
    "merger",
    # Nemotron-H keeps its gated MLP beside the Mamba mixer.
    "mixer",
    "mlp",
    "mlps",
    "shared_experts",
    # DiffusionGemma conditions the decoder on a gated MLP.
    "self_conditioning",
    # Phi-4-multimodal's audio encoder has an in/out feed-forward pair.
    "feed_forward_in",
    "feed_forward_out",
}
_FFN_PROJECTIONS = frozenset({"gate", "up", "down", "fused_gate_up"})


def _leaf_location(name):
    parts = name.split(".")
    # AXK2 gated norms own their internal MLP. Its fc1/fc2 are not block FFN leaves.
    if ".mlp.fc" in name:
        for index, part in enumerate(parts):
            if part in {"post_attention_layernorm", "post_attn_layernorm", "input_layernorm"} and (
                parts[index + 1:index + 3] in (["mlp", "fc1"], ["mlp", "fc2"])
            ):
                return parts, index
    dense_index = None
    for index in range(len(parts) - 1, -1, -1):
        if parts[index] in _ALIAS_TO_CANONICAL or parts[index] in DEFAULT_CHECKPOINT_LEAVES:
            return parts, index
        if parts[index] == "dense" and dense_index is None:
            dense_index = index
    if dense_index is not None:
        return parts, dense_index
    return None


def _has_ffn_context(parts, leaf_index):
    return any(part in _FFN_CONTAINERS for part in parts[:leaf_index])


def _replace_leaf(parts, leaf_index, leaf):
    updated = list(parts)
    updated[leaf_index] = leaf
    return ".".join(updated)


def canonicalize_checkpoint_leaf(name):
    """Map one recognized external module leaf to its canonical runtime name."""
    located = _leaf_location(name)
    if located is None:
        return name
    parts, leaf_index = located
    leaf = parts[leaf_index]
    if leaf == "dense":
        parent = parts[leaf_index - 1] if leaf_index else ""
        if parent == "intermediate":
            return _replace_leaf(parts, leaf_index, "up")
        # Container canonicalization may already have renamed ``feed_forward``
        # to ``mlp``; keep recognizing the nested Reformer FFN layout either way.
        if parent == "dense" and any(part in {"feed_forward", "mlp"} for part in parts[:leaf_index]):
            return _replace_leaf(parts, leaf_index, "up")
        if parent == "output" and "attention" not in parts[:leaf_index]:
            return _replace_leaf(parts, leaf_index, "down")
        return name
    # Doge stores a bare parameter. Ergo owns a distinct residual.scale path.
    if leaf == "post_attention_residual" and leaf_index != len(parts) - 1:
        return name
    canonical = _ALIAS_TO_CANONICAL.get(leaf)
    if canonical is None:
        return name
    if leaf not in {"fc1", "fc2"} and canonical in _FFN_PROJECTIONS and not _has_ffn_context(parts, leaf_index):
        return name
    return _replace_leaf(parts, leaf_index, canonical)


_MOE_ROUTER_PARENTS = frozenset({
    "block_sparse_moe",
    "feed_forward",
    "mixer",
    "mlp",
    "moe",
    "sparse_moe",
    "text_moe",
    "vision_moe",
})


CONTAINER_ALIASES = {
    "post_attention_convolution": ("post_attn_convolution", "post_attn_convolution"),
    "post_attention_dropout": ("post_attn_dropout", "post_attn_dropout"),
    # Self-attention: queries, keys, and values come from the same sequence.
    "self_attn": ("self", "self_attn"),
    "attention": ("self", "self_attn"),
    "attn": ("self", "self_attn"),
    "self_att": ("self", "self_attn"),
    "self_attention": ("self", "self_attn"),
    "multi_head_attention": ("self", "self_attn"),
    # Cross-attention: queries come from the decoder, keys/values from another
    # sequence (encoder states or a multimodal tower).
    "cross_attn": ("cross", "cross_attn"),
    "cross_attention": ("cross", "cross_attn"),
    "crossattention": ("cross", "cross_attn"),
    "encoder_attn": ("cross", "cross_attn"),
    "encoder_attention": ("cross", "cross_attn"),
    "cross_attn_layer_norm": ("cross_norm", "cross_attn_layer_norm"),
    "encoder_attn_layer_norm": ("cross_norm", "cross_attn_layer_norm"),
    # Dense feed-forward block.
    "mlp": ("ffn", "mlp"),
    "ffn": ("ffn", "mlp"),
    "feed_forward": ("ffn", "mlp"),
    "feedforward": ("ffn", "mlp"),
    "mlp_block": ("ffn", "mlp"),
    "ff": ("ffn", "mlp"),
    "shared_mlp": ("shared", "shared_experts"),
}

# Family-specific container spellings that differ from the shared canonical
# names only when the primary target is absent from the runtime tree.
_CONTAINER_FALLBACK_ALIASES = {
    # RWKV publishes its time-mixing block as ``attention`` but registers it as
    # ``mixer``.
    "attention": ("mixer",),
}

# Released inner wrapper spellings that follow an already-renamed attention
# container. Reformer publishes ``attention.self_attention`` for runtime
# ``self_attn.attn``.
_NESTED_CONTAINER_ALIASES = {
    "self_attention": "attn",
    "attention": "attn",
}

# Released MoE container spellings that map to ``mlp`` only when the runtime
# tree does not register the released container itself.
_AMBIGUOUS_FFN_CONTAINERS = {
    "block_sparse_moe": "mlp",
}


_CONTAINER_CANONICAL_TO_ALIASES: dict[str, list[str]] = {}
for _alias, (_role, _canonical) in CONTAINER_ALIASES.items():
    _CONTAINER_CANONICAL_TO_ALIASES.setdefault(_canonical, []).append(_alias)
for _alias, _fallbacks in _CONTAINER_FALLBACK_ALIASES.items():
    for _fallback in _fallbacks:
        _CONTAINER_CANONICAL_TO_ALIASES.setdefault(_fallback, []).append(_alias)
_CONTAINER_CANONICAL_TO_ALIASES = {
    canonical: tuple(aliases) for canonical, aliases in _CONTAINER_CANONICAL_TO_ALIASES.items()
}


def checkpoint_container_candidates(name):
    """External container spellings for one canonical runtime module path.

    The lazy loader resolves a runtime name to a checkpoint key directly, so a
    container renamed to ``mlp``/``self_attn`` must also be tried with every
    published spelling (``feed_forward``/``ffn``/``attention``...).
    """

    parts = name.split(".")
    candidates: list[str] = []
    for index, part in enumerate(parts):
        if part == "self_attn" and parts[index + 1:index + 2] == ["attn"]:
            for wrapper in ("self_attn.attention", "attn.attention", "attention.self_attention", "self_att.self_attention"):
                candidates.append(".".join((*parts[:index], wrapper, *parts[index + 2:])))
        aliases = _CONTAINER_CANONICAL_TO_ALIASES.get(part)
        if not aliases:
            continue
        for alias in aliases:
            if alias == part:
                continue
            replaced = list(parts)
            replaced[index] = alias
            candidate = ".".join(replaced)
            if candidate not in candidates:
                candidates.append(candidate)
    return tuple(candidates)


def canonicalize_container_key(name, exists=None):
    """Map external attention/FFN container segments onto ``self_attn``/``mlp``.

    The first container of each role is the block-level module and becomes
    canonical. An inner attention module uses the short name, so
    ``attn.attention.q`` becomes ``self_attn.attn.q``. The loader
    passes ``exists`` to validate each rename against the runtime tree, so a
    container that is a different concept keeps its name.
    """

    parts = name.split(".")
    result = []
    seen = set()
    for part in parts:
        alias = CONTAINER_ALIASES.get(part)
        if alias is not None:
            role, target = alias
            if role not in seen:
                if exists is None or exists(".".join((*result, target))):
                    result.append(target)
                    seen.add(role)
                    continue
                for fallback in _CONTAINER_FALLBACK_ALIASES.get(part, ()):
                    if exists(".".join((*result, fallback))):
                        result.append(fallback)
                        seen.add(role)
                        break
                else:
                    result.append(part)
                continue
            nested = _NESTED_CONTAINER_ALIASES.get(part)
            if nested is not None and (exists is None or exists(".".join((*result, nested)))):
                result.append(nested)
                continue
        result.append(part)
    return ".".join(result)


def canonicalize_moe_router(name):
    """Map a published ``<moe-root>.gate`` router path onto the canonical ``.router``.

    Every caller validates the renamed module against the runtime tree, so a
    dense ``mlp.gate`` feed-forward projection keeps its name.
    """

    parts = name.split(".")
    for index in range(1, len(parts)):
        if parts[index] != "gate" or parts[index - 1] not in _MOE_ROUTER_PARENTS:
            continue
        updated = list(parts)
        updated[index] = "router"
        return ".".join(updated)
    return name


def canonicalize_checkpoint_key(name):
    """Map one published checkpoint key onto the canonical runtime key.

    Composes the container, attention, MoE-router, and embedding/FFN/norm leaf
    tables in the order the loader applies them. The container rename runs
    first so a released ``attn.attention`` maps to ``self_attn.attn``. The
    router rename runs before the leaf table so a released ``mlp.gate_proj``
    FFN projection is not mistaken for a router ``mlp.gate``.
    """

    from .attention_keys import canonicalize_attn_key

    return canonicalize_checkpoint_leaf(
        canonicalize_moe_router(canonicalize_attn_key(canonicalize_container_key(name)))
    )


def iquestloopcoder_checkpoint_key_for_load(name):
    """Resolve the released gate bank and the usual dense projection spellings."""
    from .attention_keys import canonicalize_attn_key

    prefix = "model.gate_projections."
    if name.startswith(prefix):
        layer, _, leaf = name[len(prefix):].partition(".")
        return f"model.layers.{layer}.self_attn.query_gate.{leaf}"
    return canonicalize_checkpoint_leaf(canonicalize_attn_key(name))


def moe_router_checkpoint_candidates(name):
    """Return the published ``gate`` spelling for a canonical ``router`` leaf."""

    parts = name.split(".")
    for index in range(len(parts) - 1, -1, -1):
        if parts[index] != "router":
            continue
        updated = list(parts)
        updated[index] = "gate"
        return (".".join(updated),)
    return ()


def native_checkpoint_key_mapping(runtime_names, checkpoint_keys, base_model_prefix=None):
    """Exact source -> runtime key renames for a direct Transformers load.

    The lazy loader validates every rename against the runtime names; the
    direct ``from_pretrained`` path needs the same decision up front because
    Transformers only accepts an explicit ``key_mapping``. Try the full
    canonical chain first, then the leaf-only and attention-only renames, and
    adopt the first candidate that resolves on the model. A dense FFN
    ``mlp.gate_proj`` therefore maps to ``mlp.gate`` when the model has no
    ``mlp.router``, and to ``mlp.router`` when it does.
    """

    from .attention_keys import ATTN_PROJECTION_ALIASES, canonicalize_attn_key

    runtime = set(runtime_names)
    prefix = (base_model_prefix or "").strip(".")
    modules = set()
    for name in runtime:
        parts = name.split(".")
        modules.update(".".join(parts[:index]) for index in range(1, len(parts)))

    def has_module(path):
        if path in modules:
            return True
        return bool(prefix) and f"{prefix}.{path}" in modules

    def resolve_runtime(candidate):
        if candidate in runtime:
            return candidate
        if prefix:
            if not candidate.startswith(f"{prefix}."):
                prefixed = f"{prefix}.{candidate}"
                if prefixed in runtime:
                    return prefixed
            elif candidate[len(prefix) + 1 :] in runtime:
                return candidate[len(prefix) + 1 :]
        return None

    mapping = {}
    for key in checkpoint_keys:
        if key in runtime:
            continue
        container = canonicalize_container_key(key, exists=has_module)
        attn = canonicalize_attn_key(container)
        # Nemotron-H puts attention under a hybrid mixer's slot. Resolve a
        # direct projection only when its runtime destination actually exists.
        attention_prefix, _, leaf = attn.rpartition(".")
        owner, _, projection = attention_prefix.rpartition(".")
        if owner.endswith(".mixer") and projection in ATTN_PROJECTION_ALIASES:
            candidate = ".".join((owner, ATTN_PROJECTION_ALIASES[projection], leaf))
            if resolve_runtime(candidate) is not None:
                attn = candidate
        candidates = (
            canonicalize_moe_router(canonicalize_checkpoint_leaf(attn)),
            canonicalize_checkpoint_leaf(attn),
            canonicalize_moe_router(attn),
            attn,
            canonicalize_moe_router(container),
            container,
        )
        for candidate in candidates:
            resolved = resolve_runtime(candidate)
            if candidate != key and resolved is not None:
                mapping[key] = resolved
                break
        if key in mapping:
            continue
        # Released MoE container spellings whose runtime name is ``mlp``. Only
        # rewrite when the released container is absent from the runtime tree,
        # so a family that still registers ``block_sparse_moe`` alongside a
        # dense ``mlp`` keeps its own MoE container.
        parts = key.split(".")
        for index, part in enumerate(parts):
            replacement = _AMBIGUOUS_FFN_CONTAINERS.get(part)
            if replacement is None or has_module(".".join(parts[: index + 1])):
                continue
            rewritten = list(parts)
            rewritten[index] = replacement
            rewritten_key = ".".join(rewritten)
            rewritten_container = canonicalize_container_key(rewritten_key, exists=has_module)
            rewritten_attn = canonicalize_attn_key(rewritten_container)
            for candidate in (
                canonicalize_moe_router(canonicalize_checkpoint_leaf(rewritten_attn)),
                canonicalize_checkpoint_leaf(rewritten_attn),
                canonicalize_moe_router(rewritten_attn),
                rewritten_attn,
                canonicalize_moe_router(rewritten_container),
                rewritten_container,
            ):
                resolved = resolve_runtime(candidate)
                if resolved is not None:
                    mapping[key] = resolved
                    break
            if key in mapping:
                break
    return mapping


def is_canonical_checkpoint_leaf_module(name, model):
    """Return whether a canonical leaf names a structurally valid runtime module."""
    located = _leaf_location(name)
    if located is None:
        return False
    parts, leaf_index = located
    leaf = parts[leaf_index]
    if leaf not in DEFAULT_CHECKPOINT_LEAVES:
        return False
    if leaf not in _FFN_PROJECTIONS:
        return True
    if leaf == "fused_gate_up":
        return True
    parent = parts[leaf_index - 1] if leaf_index else ""
    if leaf == "up" and parent == "dense" and "feed_forward" in parts[:leaf_index]:
        return True
    parent_path = ".".join(parts[:leaf_index])
    try:
        parent = model.get_submodule(parent_path)
    except AttributeError:
        return False
    siblings = {_ALIAS_TO_CANONICAL.get(name, name) for name, _ in parent.named_children()}
    # Shared-expert and packed-expert banks keep their projections as direct
    # parameters on one module instead of registering child linears. Released
    # Granite checkpoints spell the packed bank ``gate_up_proj``, which
    # canonicalizes to ``fused_gate_up``.
    parameters = {
        _ALIAS_TO_CANONICAL.get(name, name) for name, _ in parent.named_parameters(recurse=False)
    }
    projections = siblings | parameters
    return bool((_FFN_PROJECTIONS - {leaf}) & projections)


def checkpoint_leaf_candidates(name, model=None):
    """Return external spellings for one canonical runtime module leaf."""
    located = _leaf_location(name)
    if located is None:
        return ()
    parts, leaf_index = located
    leaf = parts[leaf_index]
    aliases = _CANONICAL_TO_ALIASES.get(leaf)
    if aliases is None:
        parent = parts[leaf_index - 1] if leaf_index else ""
        if (leaf, parent) not in {("up", "intermediate"), ("up", "dense"), ("down", "output")}:
            return ()
        aliases = ("dense",)
    if model is not None and not is_canonical_checkpoint_leaf_module(name, model):
        return ()
    return tuple(_replace_leaf(parts, leaf_index, alias) for alias in aliases)


def default_checkpoint_leaf(name, model=None):
    """Map a canonical runtime module leaf to its default published spelling."""
    located = _leaf_location(name)
    if located is None:
        return name
    parts, leaf_index = located
    leaf = parts[leaf_index]
    parent = parts[leaf_index - 1] if leaf_index else ""
    target = "dense" if (leaf, parent) in {("up", "intermediate"), ("up", "dense"), ("down", "output")} else DEFAULT_CHECKPOINT_LEAVES.get(leaf)
    if target is None:
        return name
    if model is not None and not is_canonical_checkpoint_leaf_module(name, model):
        return name
    return _replace_leaf(parts, leaf_index, target)


def apply_checkpoint_key_replacements(name, replacements):
    """Map one canonical runtime key to a family's published checkpoint spellings.

    ``replacements`` is an ordered sequence of ``(runtime, published)`` path
    fragments. Published fragments do not match the runtime side, so applying
    the mapping to an already-published key leaves it unchanged.
    """
    for runtime, published in replacements:
        if runtime in name:
            name = name.replace(runtime, published)
    return name


def split_projection_source_key(name: str):
    """Return ``(module_prefix, canonical_projection, field_suffix)`` for FFN weights."""
    parts = name.split(".")
    for index, part in enumerate(parts):
        canonical = _ALIAS_TO_CANONICAL.get(part, part)
        if canonical in {"gate", "up", "down"}:
            return (
                ".".join(parts[:index]),
                canonical,
                ".".join(parts[index + 1 :]),
            )
    return None


def dense_export_gate_up_fusions(source_keys, *, parent_filter):
    """Build fused dense-MLP tensors for models whose schema uses ``gate_up_proj``."""
    parents = {}
    fused_parents = set()
    for key in source_keys:
        parts = key.split(".")
        for index, part in enumerate(parts):
            if _ALIAS_TO_CANONICAL.get(part, part) == "fused_gate_up":
                parent = ".".join(parts[:index])
                if parent_filter(parent):
                    fused_parents.add(parent)
        split = split_projection_source_key(key)
        if split is None:
            continue
        parent, projection, _ = split
        if projection not in {"gate", "up"} or not parent_filter(parent):
            continue
        parents.setdefault(parent, set()).add(projection)

    fusions = []
    for parent in sorted(parents):
        projections = parents[parent]
        if parent in fused_parents:
            raise ValueError(
                f"Checkpoint contains both split gate/up projections and a fused "
                f"gate_up projection for `{parent}`"
            )
        missing = {"gate", "up"} - projections
        if missing:
            raise ValueError(
                f"Incomplete gate/up projection pair for `{parent}`: missing {sorted(missing)}"
            )
        fusions.append(
            DenseExportFusion(
                target=f"{parent}.fused_gate_up.weight",
                source_groups=((f"{parent}.gate.weight", f"{parent}.up.weight"),),
                concat_dim=0,
            )
        )
    return tuple(fusions)


def dense_export_expert_bank_fusions(source_keys, *, num_experts=None):
    """Build fused expert banks from per-expert ``gate``/``up``/``down`` weights."""
    split = {}
    fused_gate_up = set()
    fused_down = set()
    for key in source_keys:
        parts = key.split(".")
        for index, part in enumerate(parts):
            if index < 1 or parts[index - 1] != "experts":
                continue
            canonical = _ALIAS_TO_CANONICAL.get(part, part)
            if canonical == "fused_gate_up":
                fused_gate_up.add(".".join(parts[:index]))
            elif canonical == "down":
                fused_down.add(".".join(parts[:index]))

        split_info = split_projection_source_key(key)
        if split_info is None:
            continue
        module, projection, _ = split_info
        module_parts = module.split(".")
        if (
            len(module_parts) < 2
            or module_parts[-2] != "experts"
            or not module_parts[-1].isdigit()
        ):
            continue
        experts_prefix = ".".join(module_parts[:-1])
        expert_index = int(module_parts[-1])
        split.setdefault(experts_prefix, {}).setdefault(expert_index, set()).add(projection)

    fusions = []
    for experts_prefix in sorted(split):
        by_index = split[experts_prefix]
        indices = sorted(by_index)
        if indices != list(range(len(indices))):
            raise ValueError(
                f"Expert indices for `{experts_prefix}` are not contiguous from 0: {indices}"
            )
        if num_experts is not None:
            expected = int(num_experts)
            if expected <= 0:
                raise ValueError(f"Invalid expert count for `{experts_prefix}`: {num_experts}")
            if len(indices) != expected:
                raise ValueError(
                    f"Expected {expected} experts for `{experts_prefix}`, found {len(indices)}"
                )
        for expert_index in indices:
            missing = {"gate", "up", "down"} - by_index[expert_index]
            if missing:
                raise ValueError(
                    f"Incomplete expert projections for `{experts_prefix}.{expert_index}`: "
                    f"missing {sorted(missing)}"
                )
        if experts_prefix in fused_gate_up or experts_prefix in fused_down:
            raise ValueError(
                f"Checkpoint contains both per-expert and fused projections for `{experts_prefix}`"
            )
        fusions.append(
            DenseExportFusion(
                target=f"{experts_prefix}.fused_gate_up",
                source_groups=tuple(
                    (
                        f"{experts_prefix}.{index}.gate.weight",
                        f"{experts_prefix}.{index}.up.weight",
                    )
                    for index in indices
                ),
                concat_dim=0,
                stack_dim=0,
            )
        )
        fusions.append(
            DenseExportFusion(
                target=f"{experts_prefix}.down",
                source_groups=tuple(
                    (f"{experts_prefix}.{index}.down.weight",)
                    for index in indices
                ),
                concat_dim=0,
                stack_dim=0,
            )
        )
    return tuple(fusions)
