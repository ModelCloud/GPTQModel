# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Canonical-vocabulary helpers for the native parity oracles.

The package ports use the canonical runtime vocabulary (``token_embedding``,
``self_attn.q``, ``mlp.gate`` ...), while the Transformers oracle installed in
the test environment still registers the released spellings (``embed_tokens``,
``self_attn.q_proj``, ``mlp.gate_proj`` ...). These helpers map one vocabulary
onto the other so the oracles can compare the two trees by role instead of by
spelling.

The router leaf needs a symmetric rule: the runtime may call it ``router`` or
``gate`` depending on the family, so both spellings normalize to ``gate`` for
name comparison.
"""

import torch

from gptqmodel_torch.attention_keys import canonicalize_attention_key
from gptqmodel_torch.checkpoint_keys import (
    canonicalize_checkpoint_leaf,
    canonicalize_container_key,
)


_ACTIVATION_SUFFIX = "Activation"


def canonical_name(name: str) -> str:
    """Map a released module/checkpoint path onto its canonical comparison name."""
    parts = name.split(".")
    parts = ["gate" if part == "router" else part for part in parts]
    name = ".".join(parts)
    return canonicalize_checkpoint_leaf(
        canonicalize_attention_key(canonicalize_container_key(name))
    )


def activation_key(name: str) -> str:
    """Normalize the two equivalent activation spellings used by either tree."""
    if name.endswith(_ACTIVATION_SUFFIX):
        return name[: -len(_ACTIVATION_SUFFIX)]
    return name.lstrip("_")


def module_items(model):
    """Canonical ``(name, class)`` pairs for a module tree."""
    return [(canonical_name(name), activation_key(type(module).__name__)) for name, module in model.named_modules()]


def parameter_items(model):
    """Canonical ``(name, shape)`` pairs for a parameter tree."""
    return [(canonical_name(name), tuple(parameter.shape)) for name, parameter in model.named_parameters()]


def canonical_state_dict(model):
    """Canonical ``name -> tensor`` view of a state dict."""
    state = {}
    for name, tensor in model.state_dict().items():
        canonical = canonical_name(name)
        assert canonical not in state, f"Multiple checkpoint tensors resolve to {canonical}"
        state[canonical] = tensor
    return state


def assert_tensor_close(actual, expected, *, message: str = "") -> None:
    """Compare two tensors allowing only the rounding of a different reduction order."""
    if expected.is_floating_point():
        torch.testing.assert_close(
            actual,
            expected,
            rtol=0,
            atol=min(torch.finfo(expected.dtype).eps * 4, 2e-3),
            msg=message,
        )
    else:
        assert torch.equal(actual, expected), message


def _apply_aliases(name, aliases):
    if not aliases:
        return name
    return ".".join(aliases.get(part, part) for part in name.split("."))


def align_state(source, target, *, aliases=None):
    """Pair a released-vocabulary state dict with a canonical one, by role.

    Exact names win first. The remaining entries are paired through
    :func:`canonical_name`, but only when that role is unambiguous on both
    sides: a container can own both a feed-forward ``gate`` and a router
    ``gate``, and collapsing those would hide a real difference.

    ``aliases`` renames path components before the role lookup for the few
    released spellings whose role depends on the surrounding module (GPT-2's
    root-level ``c_attn``/``c_proj`` are a fused QKV and an output projection,
    while an MLP ``c_proj`` is the down projection).
    """
    source, target = dict(source), dict(target)
    pairs = {key: key for key in source if key in target}
    unmatched_source = [key for key in source if key not in pairs]
    unmatched_target = {key for key in target if key not in pairs}
    source_groups, target_groups = {}, {}
    for key in unmatched_source:
        source_groups.setdefault(canonical_name(_apply_aliases(key, aliases)), []).append(key)
    for key in unmatched_target:
        target_groups.setdefault(canonical_name(key), []).append(key)
    for role, keys in source_groups.items():
        candidates = target_groups.get(role, ())
        if len(keys) == 1 and len(candidates) == 1:
            pairs[keys[0]] = candidates[0]
    missing = sorted(set(target) - set(pairs.values()))
    unexpected = sorted(key for key in source if key not in pairs)
    return pairs, missing, unexpected


def load_oracle_state(model, state, *, aliases=None):
    """Load a released-vocabulary state dict into a canonical-vocabulary model.

    ``state`` may come from an independently constructed Transformers model or
    from a checkpoint it saved. Keys are matched by role, so a released
    ``mlp.gate_proj`` fills the port's ``mlp.gate`` without renaming either tree.
    """
    target = model.state_dict()
    pairs, missing, unexpected = align_state(state, target, aliases=aliases)
    assert not missing and not unexpected, (
        f"{type(model).__name__}: state dict inventory differs; "
        f"missing={missing[:8]} unexpected={unexpected[:8]}"
    )
    for source_key, target_key in pairs.items():
        tensor = state[source_key]
        assert tuple(tensor.shape) == tuple(target[target_key].shape), (
            f"{source_key} -> {target_key}: shape {tuple(tensor.shape)} != {tuple(target[target_key].shape)}"
        )
    model.load_state_dict({target_key: state[source_key] for source_key, target_key in pairs.items()}, strict=True)
    return model


def state_differences(model, state):
    """Return (missing, unexpected, value-differing) roles between two state dicts."""
    target = model.state_dict()
    pairs, missing, unexpected = align_state(state, target)
    differing = [
        source_key for source_key, target_key in pairs.items()
        if not torch.equal(state[source_key], target[target_key])
    ]
    return missing, unexpected, differing
