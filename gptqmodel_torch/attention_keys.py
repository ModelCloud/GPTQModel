# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Checkpoint spellings for canonical attention projection modules."""

# Runtime projection roles and the child names a decoder may register for them.
# Package-native decoders use the short canonical name first; Hugging Face
# checkpoints keep the legacy ``*_proj`` spelling. Consumers that need the
# module rather than the checkpoint key resolve through these tuples.
PROJECTION_ROLE_NAMES = {
    "q": ("q", "q_proj"),
    "k": ("k", "k_proj"),
    "v": ("v", "v_proj"),
    "out": ("out", "o_proj"),
    "gate": ("gate", "gate_proj"),
    "up": ("up", "up_proj"),
    "down": ("down", "down_proj"),
}

_PROJECTION_ROLE_BY_LEAF = {
    name: role
    for role, names in PROJECTION_ROLE_NAMES.items()
    for name in names
}

EMBEDDING_NAMES = ("token_embedding", "embed_tokens")


def resolve_post_attn_layernorm(layer):
    """Resolve native and external Llama owners without registering a second module."""
    norm = getattr(layer, "post_attn_layernorm", None)
    return norm if norm is not None else getattr(layer, "post_attention_layernorm")


def resolve_projection_name(module, role):
    """Return the child name ``module`` registers for a projection ``role``.

    ``role`` is the canonical short name (``q``, ``k``, ``v``, ``out``,
    ``gate``, ``up``, ``down``). The canonical runtime spelling wins when a
    module exposes both; otherwise the legacy Hugging Face spelling is used.
    Returns ``None`` when neither is present.
    """
    try:
        names = PROJECTION_ROLE_NAMES[role]
    except KeyError as exc:
        raise ValueError(f"Unknown projection role: {role!r}") from exc
    for name in names:
        if getattr(module, name, None) is not None:
            return name
    return None


def resolve_projection(module, role):
    """Return the projection module registered for ``role``, or ``None``."""
    name = resolve_projection_name(module, role)
    return None if name is None else getattr(module, name)


def resolve_projection_role(name):
    """Return the canonical role for a runtime projection path, or ``None``.

    ``gate`` names both the feed-forward gate and the attention output gate.
    The nearest attention container scopes the latter to ``attention_gate`` so
    consumers that bucket by role do not mix the two.
    """
    parts = name.split(".")
    role = _PROJECTION_ROLE_BY_LEAF.get(parts[-1])
    if role == "gate" and any(
        part in _ATTENTION_CONTAINERS or part.endswith(("_attn", "_attention"))
        for part in parts[:-1]
    ):
        return "attention_gate"
    return role


def resolve_embedding_name(module):
    """Return the token embedding child name, canonical first, or ``None``."""
    for name in EMBEDDING_NAMES:
        if getattr(module, name, None) is not None:
            return name
    return None

SPLIT_PROJECTION_ALIASES = {
    "q_proj": "q",
    "proj_q": "q",
    "project_q": "q",
    "query": "q",
    "wq": "q",
    "Wq": "q",
    "q_lin": "q",
    "linear_q": "q",
    "to_q": "q",
    "k_proj": "k",
    "proj_k": "k",
    "project_k": "k",
    "key": "k",
    "wk": "k",
    "Wk": "k",
    "k_lin": "k",
    "linear_k": "k",
    "to_k": "k",
    "v_proj": "v",
    "proj_v": "v",
    "project_v": "v",
    "value": "v",
    "wv": "v",
    "Wv": "v",
    "v_lin": "v",
    "linear_v": "v",
    "to_v": "v",
}

FUSED_PROJECTION_ALIASES = {
    "qkv": "fused_qkv",
    "qkv_proj": "fused_qkv",
    "q_k_v_proj": "fused_qkv",
    "query_key_value": "fused_qkv",
    "wqkv": "fused_qkv",
    "Wqkv": "fused_qkv",
    "c_attn": "fused_qkv",
    "in_proj": "fused_qkv",
    # A fused query/key projection owns Q and K without V.
    "qk": "fused_qk",
    "query_key": "fused_qk",
    # A fused key/value projection owns K and V without Q.
    "kv": "fused_kv",
    "key_value": "fused_kv",
}

OUTPUT_PROJECTION_ALIASES = {
    "o_proj": "out",
    "out_proj": "out",
    "attention_out": "out",
    "wo": "out",
    "Wo": "out",
    "c_proj": "out",
    "dense": "out",
    "out_lin": "out",
    "to_out": "out",
}

NORM_PROJECTION_ALIASES = {
    "q_layernorm": "q_norm",
    "query_layernorm": "q_norm",
    "k_layernorm": "k_norm",
    "key_layernorm": "k_norm",
}

# Attention output gates are scoped to the attention container, so they can
# share the short canonical ``gate`` leaf with the feed-forward gate.
ATTENTION_GATE_ALIASES = {
    "gate_proj": "gate",
    "g_proj": "gate",
}

ATTENTION_PROJECTION_ALIASES = {
    **SPLIT_PROJECTION_ALIASES,
    **FUSED_PROJECTION_ALIASES,
    **OUTPUT_PROJECTION_ALIASES,
    **NORM_PROJECTION_ALIASES,
    **ATTENTION_GATE_ALIASES,
}

_ATTENTION_CONTAINERS = {
    "attention",
    "attentions",
    "attn",
    "cross_attn",
    "cross_attn_layers",
    "cross_attention",
    "crossattention",
    "encoder_attention",
    "multi_head_attention",
    "encoder_attn",
    "self_attention",
    "self_att",
    "self_attn",
    # RecurrentGemma wraps its sliding-window projections in ``temporal_block``.
    "temporal_block",
}

_DEFAULT_CHECKPOINT_PROJECTIONS = {
    "q": "q_proj",
    "k": "k_proj",
    "v": "v_proj",
    "qkv": "qkv_proj",
    "fused_qkv": "qkv_proj",
    "qk": "query_key",
    "fused_qk": "query_key",
    "kv": "key_value",
    "fused_kv": "key_value",
    "out": "o_proj",
    "gate": "gate_proj",
    # `q_norm`/`k_norm` are both the canonical runtime names and the published
    # spelling of every checkpoint that uses them (Qwen3, Klear, ...). Families
    # that serialize `q_layernorm` declare it through their conversion map.
    "q_norm": "q_norm",
    "k_norm": "k_norm",
}


def _attn_projection_parts(name, aliases):
    """Locate the projection child below the nearest attention container."""
    parts = name.split(".")
    projection_names = set(aliases) | set(aliases.values())
    for index, part in enumerate(parts[:-1]):
        if part in _ATTENTION_CONTAINERS or part.endswith(("_attn", "_attention")):
            for projection_index in range(index + 1, len(parts)):
                if parts[projection_index] in projection_names:
                    return parts, projection_index
    return None


def attn_projection_path(name):
    """Return the module path through a direct attention projection child."""
    located = _attn_projection_parts(name, ATTENTION_PROJECTION_ALIASES)
    if located is None:
        return None
    parts, projection_index = located
    return ".".join(parts[: projection_index + 1])


def rename_attn_projection(name, aliases):
    """Map a projection child of an attention container to its canonical name."""
    located = _attn_projection_parts(name, aliases)
    if located is None:
        return name
    parts, projection_index = located
    target = aliases.get(parts[projection_index])
    if target is None:
        return name
    parts = list(parts)
    parts[projection_index] = target
    if projection_index + 1 < len(parts):
        gate_target = _DEFAULT_CHECKPOINT_PROJECTIONS.get(parts[projection_index + 1])
        if parts[projection_index + 1] in ATTENTION_GATE_ALIASES.values() and gate_target is not None:
            parts[projection_index + 1] = gate_target
    return ".".join(parts)


def canonicalize_attn_key(name):
    """Map every recognized external attention projection spelling to its runtime name."""
    renamed = rename_attn_projection(name, ATTENTION_PROJECTION_ALIASES)
    located = _attn_projection_parts(renamed, ATTENTION_PROJECTION_ALIASES)
    if located is None:
        return renamed
    parts, projection_index = located
    # A fused container may keep released children (`qkv_proj.q_proj`), while
    # the canonical runtime registers `fused_qkv.q`.
    if parts[projection_index] in {"fused_qkv", "fused_qk", "fused_kv"} and projection_index + 1 < len(parts):
        child = parts[projection_index + 1]
        target = SPLIT_PROJECTION_ALIASES.get(child)
        if target is not None:
            parts = list(parts)
            parts[projection_index + 1] = target
            return ".".join(parts)
    # An output gate is a child of the projection (``out.gate_proj``), so the
    # first-projection pass above leaves it behind.
    if projection_index + 1 < len(parts):
        target = ATTENTION_GATE_ALIASES.get(parts[projection_index + 1])
        if target is not None:
            parts = list(parts)
            parts[projection_index + 1] = target
            return ".".join(parts)
    return renamed


def attn_checkpoint_key_candidates(name):
    """Return published spellings for a canonical runtime attention projection."""
    located = _attn_projection_parts(name, ATTENTION_PROJECTION_ALIASES)
    if located is None:
        return ()
    parts, projection_index = located
    projection = parts[projection_index]
    aliases = tuple(alias for alias, canonical in ATTENTION_PROJECTION_ALIASES.items() if canonical == projection)
    candidates: list[str] = []
    for alias in aliases:
        candidates.append(".".join((*parts[:projection_index], alias, *parts[projection_index + 1 :])))
        # A released output gate nests under the projection as ``gate_proj``
        # while the runtime keeps the canonical ``gate`` child.
        if projection_index + 1 < len(parts):
            child = parts[projection_index + 1]
            for gate_alias, gate_canonical in ATTENTION_GATE_ALIASES.items():
                if gate_canonical == child:
                    candidates.append(
                        ".".join(
                            (*parts[:projection_index], alias, gate_alias, *parts[projection_index + 2 :])
                        )
                    )
    return tuple(candidates)


def default_checkpoint_attn_key(name):
    """Map a canonical runtime attention projection to the default published spelling."""
    located = _attn_projection_parts(name, ATTENTION_PROJECTION_ALIASES)
    if located is None:
        return name
    parts, projection_index = located
    target = _DEFAULT_CHECKPOINT_PROJECTIONS.get(parts[projection_index])
    if target is None:
        return name
    parts = list(parts)
    parts[projection_index] = target
    if projection_index + 1 < len(parts):
        child = parts[projection_index + 1]
        for gate_alias, gate_canonical in ATTENTION_GATE_ALIASES.items():
            if gate_canonical == child:
                parts[projection_index + 1] = gate_alias
                break
    return ".".join(parts)
