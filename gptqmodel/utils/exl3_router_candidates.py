# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""EXL3 routed-expert identity, natural-route evidence and recovery contracts.

Also holds the exact learned-router ranking used by recovery capture and
replay.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from typing import Any, Callable

import torch
from torch import nn


RECOVERY_SCORE_FN_ATTR = "_gptqmodel_recovery_score_fn"
RECOVERY_GROUP_POLICY_ATTR = "_gptqmodel_recovery_group_policy"
RECOVERY_CORRECTION_POLICY_ATTR = "_gptqmodel_recovery_correction_policy"
RECOVERY_GROUP_POLICY_CONTRACT = "gptqmodel.learned-router-group-policy-v1"
ROUTER_CANDIDATE_CAPTURE_PAYLOAD_CONTRACT = (
    "gptqmodel.exl3-router-candidate-capture-v3"
)
ROUTE_EVIDENCE_SCHEMA = "ds4rt.exl3-natural-route"
ROUTE_EVIDENCE_SCHEMA_VERSION = 1
ZERO_ROUTE_RECOVERY_SCHEMA = "ds4rt.exl3-zero-route-recovery"
ZERO_ROUTE_RECOVERY_SCHEMA_VERSION = 1
ZERO_ROUTE_RECOVERY_TRIGGER = "natural-route-count-below-1024"
ZERO_ROUTE_RECOVERY_SAMPLE_SOURCE = "same-fixed-calibration-selection"
ZERO_ROUTE_RECOVERY_CAPTURE_METHOD = (
    "direct-expert-router-ranks-7-12-then-identity-residual"
)
ZERO_ROUTE_RECOVERY_SELECTION_POLICY = (
    "rank-ascending-then-fixed-replay-order-v1"
)
ZERO_ROUTE_RECOVERY_CANDIDATE_RANK_MIN = 7
ZERO_ROUTE_RECOVERY_CANDIDATE_RANK_MAX = 12
ZERO_ROUTE_RECOVERY_TARGET_SAMPLE_COUNT = 1024
ZERO_ROUTE_RECOVERY_SELECTION_CAP = 1024
ZERO_ROUTE_RECOVERY_IDENTITY_POLICY = (
    "normalized-2i-residual-to-effective-count-1024-v2"
)
ZERO_ROUTE_RECOVERY_MODE_ROUTER_NEAR = "router-near-rows"
ZERO_ROUTE_RECOVERY_MODE_IDENTITY = "identity-hessian"
ZERO_ROUTE_RECOVERY_MODE_MIXED = "empirical-plus-identity-hessian"
ZERO_ROUTE_RECOVERY_AUTHORIZATION_SCHEMA = (
    "ds4rt.exl3-zero-route-recovery-authorization"
)
ZERO_ROUTE_RECOVERY_AUTHORIZATION_SCHEMA_VERSION = 1
ZERO_ROUTE_RECOVERY_AUTHORIZATION_KINDS = {
    "immutable-family-join",
    "content-bound-execution-upgrade",
}
ZERO_ROUTE_RECOVERY_RECIPE_KEY = "zero_route_recovery_recipe"

_BASE_EXPERT = re.compile(
    r"^(?:model\.)?layers\.(?P<layer>\d+)\.mlp\.experts\."
    r"(?P<expert>\d+)\.(?P<projection>gate_proj|up_proj|down_proj)$"
)
_MTP_EXPERT = re.compile(
    r"^mtp\.(?:layers\.)?(?P<layer>\d+)\.mlp\.experts\."
    r"(?P<expert>\d+)\.(?P<projection>gate_proj|up_proj|down_proj)$"
)
_GLM5_NEXT_EXPERT = re.compile(
    r"^model\.language_model\.layers\.(?P<layer>\d+)\.mlp\.experts\."
    r"(?P<expert>\d+)\.(?P<projection>gate_proj|up_proj|down_proj)$"
)
_PROJECTION_NAMES = {
    "gate_proj": "w1",
    "down_proj": "w2",
    "up_proj": "w3",
}


def _router_score_fn(router: nn.Module) -> Callable[[torch.Tensor], torch.Tensor]:
    score_fn = getattr(router, RECOVERY_SCORE_FN_ATTR, None)
    if score_fn is None:
        score_fn = getattr(router, "score_fn", None)
    if not callable(score_fn):
        raise RuntimeError(
            "EXL3 learned-router recovery requires an explicit score function"
        )
    return score_fn


def _apply_group_policy(
    router: nn.Module,
    choice_scores: torch.Tensor,
) -> torch.Tensor:
    policy = getattr(router, RECOVERY_GROUP_POLICY_ATTR, None)
    if policy is None:
        return choice_scores
    if not isinstance(policy, dict):
        raise RuntimeError("EXL3 learned-router group policy is malformed")
    num_groups = policy.get("num_groups")
    topk_groups = policy.get("topk_groups")
    if (
        policy.get("contract") != RECOVERY_GROUP_POLICY_CONTRACT
        or isinstance(num_groups, bool)
        or not isinstance(num_groups, int)
        or num_groups <= 0
        or isinstance(topk_groups, bool)
        or not isinstance(topk_groups, int)
        or not 0 < topk_groups <= num_groups
        or choice_scores.shape[-1] % num_groups != 0
        or choice_scores.shape[-1] // num_groups < 2
    ):
        raise RuntimeError("EXL3 learned-router group policy is invalid")
    experts_per_group = choice_scores.shape[-1] // num_groups
    group_scores = (
        choice_scores.view(-1, num_groups, experts_per_group)
        .topk(2, dim=-1)[0]
        .sum(dim=-1)
    )
    group_indices = torch.topk(
        group_scores,
        k=topk_groups,
        dim=-1,
        sorted=False,
    ).indices
    group_mask = torch.zeros_like(group_scores, dtype=torch.bool)
    group_mask.scatter_(1, group_indices, True)
    score_mask = (
        group_mask.unsqueeze(-1)
        .expand(-1, num_groups, experts_per_group)
        .reshape_as(choice_scores)
    )
    return choice_scores.masked_fill(~score_mask, float("-inf"))


def learned_router_ranked_choices(
    router: nn.Module,
    logits: torch.Tensor,
    *,
    rank_max: int,
    selected_indices: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return exact corrected router ranks and verify them against live top-k.

    Model adapters must expose non-standard score and group-selection rules via
    the attributes above. Failing closed is intentional: zero-width candidate
    evidence cannot safely support a later under-coverage recovery.
    """

    correction = getattr(router, "e_score_correction_bias", None)
    if (
        correction is None
        and getattr(router, RECOVERY_CORRECTION_POLICY_ATTR, None) == "none"
        and isinstance(logits, torch.Tensor)
        and logits.ndim == 2
    ):
        correction = logits.new_zeros(logits.shape[-1], dtype=torch.float32)
    if (
        not isinstance(logits, torch.Tensor)
        or logits.ndim != 2
        or isinstance(rank_max, bool)
        or not isinstance(rank_max, int)
        or not 0 < rank_max <= logits.shape[-1]
        or not isinstance(correction, torch.Tensor)
        or correction.ndim != 1
        or correction.numel() != logits.shape[-1]
    ):
        raise RuntimeError("EXL3 learned-router recovery geometry is invalid")

    scores = _router_score_fn(router)(logits.float())
    if not isinstance(scores, torch.Tensor) or scores.shape != logits.shape:
        raise RuntimeError("EXL3 learned-router score function output is invalid")
    correction = correction.to(device=logits.device, dtype=torch.float32)
    scores = scores.to(device=logits.device, dtype=torch.float32)
    scores_are_finite = torch.isfinite(scores).all() & torch.isfinite(correction).all()
    choice_scores = _apply_group_policy(
        router,
        scores + correction,
    )
    if selected_indices is not None:
        if (
            not isinstance(selected_indices, torch.Tensor)
            or selected_indices.ndim != 2
            or selected_indices.shape[0] != logits.shape[0]
            or not 0 < selected_indices.shape[1] <= rank_max
            or selected_indices.dtype != torch.int64
        ):
            raise RuntimeError(
                "EXL3 learned-router selected indices have invalid geometry"
            )
        selected_indices = selected_indices.to(device=choice_scores.device)
        selected_count = selected_indices.shape[1]
        expected = torch.sort(
            torch.topk(
                choice_scores,
                selected_count,
                dim=-1,
                largest=True,
                sorted=False,
            ).indices.to(torch.int64),
            dim=-1,
        ).values
        actual = torch.sort(
            selected_indices,
            dim=-1,
        ).values
        if not torch.equal(expected, actual):
            raise RuntimeError(
                "EXL3 recovery ranking does not reproduce the live router top-k"
            )

        # ``torch.topk`` does not promise nested selections when ``k`` changes
        # at a tied boundary. The live router's exact top-k is authoritative;
        # rank only the remaining experts to obtain adjacent recovery choices.
        # Sorting the selected prefix is harmless because recovery starts at
        # top_k + 1, while its final score supplies the live selection boundary.
        selected_scores = choice_scores.gather(1, selected_indices)
        selected_scores, selected_order = torch.sort(
            selected_scores,
            dim=-1,
            descending=True,
        )
        selected_indices = selected_indices.gather(1, selected_order)
        candidate_count = rank_max - selected_count
        if candidate_count:
            remaining_scores = choice_scores.clone()
            remaining_scores.scatter_(
                1,
                selected_indices,
                float("-inf"),
            )
            candidate_scores, candidate_indices = torch.topk(
                remaining_scores,
                candidate_count,
                dim=-1,
                largest=True,
                sorted=True,
            )
            ranked_scores = torch.cat(
                (selected_scores, candidate_scores), dim=-1
            )
            ranked_indices = torch.cat(
                (selected_indices, candidate_indices), dim=-1
            )
        else:
            ranked_scores = selected_scores
            ranked_indices = selected_indices
    else:
        ranked_scores, ranked_indices = torch.topk(
            choice_scores,
            rank_max,
            dim=-1,
            largest=True,
            sorted=True,
        )

    if not bool(
        (scores_are_finite & torch.isfinite(ranked_scores[:, -1]).all()).item()
    ):
        raise RuntimeError(
            "EXL3 learned-router scores are non-finite or the group policy "
            "exposes fewer experts than rank_max"
        )

    return ranked_scores, ranked_indices


def has_learned_router_recovery(router: nn.Module) -> bool:
    return isinstance(router, nn.Module) and not hasattr(router, "tid2eid") and (
        isinstance(getattr(router, "e_score_correction_bias", None), torch.Tensor)
        or (
            getattr(router, RECOVERY_CORRECTION_POLICY_ATTR, None) == "none"
            and callable(getattr(router, RECOVERY_SCORE_FN_ATTR, None))
        )
    )


def _softmax_scores(logits: torch.Tensor) -> torch.Tensor:
    return torch.softmax(logits, dim=-1, dtype=torch.float32)


def bind_softmax_router_recovery(router: nn.Module) -> None:
    """Declare ungrouped softmax ranking without adding checkpoint parameters."""
    if (
        not isinstance(router, nn.Module)
        or getattr(router, "e_score_correction_bias", None) is not None
        or getattr(router, RECOVERY_GROUP_POLICY_ATTR, None) is not None
        or hasattr(router, "tid2eid")
    ):
        raise ValueError("softmax recovery requires an ungrouped router without correction bias")
    setattr(router, RECOVERY_SCORE_FN_ATTR, _softmax_scores)
    setattr(router, RECOVERY_CORRECTION_POLICY_ATTR, "none")


def bind_sigmoid_grouped_router_recovery(router: nn.Module) -> None:
    """Bind the score and group policy implemented by GLM's learned router."""

    num_groups = getattr(router, "num_group", None)
    topk_groups = getattr(router, "topk_group", None)
    if (
        isinstance(num_groups, bool)
        or not isinstance(num_groups, int)
        or isinstance(topk_groups, bool)
        or not isinstance(topk_groups, int)
    ):
        raise RuntimeError("GLM learned router lacks its group-selection geometry")
    setattr(router, RECOVERY_SCORE_FN_ATTR, torch.sigmoid)
    setattr(
        router,
        RECOVERY_GROUP_POLICY_ATTR,
        {
            "contract": RECOVERY_GROUP_POLICY_CONTRACT,
            "num_groups": num_groups,
            "topk_groups": topk_groups,
        },
    )


def _finite_json_value(value: Any, path: str = "record") -> Any:
    """Deep-copy a record while rejecting values JSON cannot bind safely."""

    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"non-finite EXL3 route value at {path}: {value}")
        return value
    if isinstance(value, dict):
        return {
            str(key): _finite_json_value(item, f"{path}.{key}")
            for key, item in value.items()
        }
    if isinstance(value, (list, tuple)):
        return [
            _finite_json_value(item, f"{path}[{index}]")
            for index, item in enumerate(value)
        ]
    raise TypeError(f"unsupported EXL3 route value at {path}: {type(value).__name__}")


def _canonical_json_bytes(value: Any) -> bytes:
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")


def routed_expert_identity(
    module_full_name: str, *, family_join: dict[str, Any] | None = None
) -> dict[str, Any] | None:
    """Map a GPTQModel routed projection name to its stable DS4 identity."""

    glm5_next = _GLM5_NEXT_EXPERT.fullmatch(module_full_name)
    if glm5_next is not None:
        layer = int(glm5_next.group("layer"))
        # Qwen has the same nested target prefix as GLM5-Next, but its target
        # continues beyond layer 45 and its draft lives at mtp.layers.0. Bind
        # that distinction to immutable run provenance, preserving old GLM
        # checkpoint identities when no model type was recorded.
        qwen = isinstance(family_join, dict) and family_join.get("model_type") in {
            "qwen4_exp", "qwen4_exp_text"
        }
        return {
            "block_namespace": "mtp" if layer == 45 and not qwen else "base",
            "logical_layer": layer,
            "expert": int(glm5_next.group("expert")),
            "projection": _PROJECTION_NAMES[glm5_next.group("projection")],
        }

    for namespace, pattern in (("base", _BASE_EXPERT), ("mtp", _MTP_EXPERT)):
        match = pattern.fullmatch(module_full_name)
        if match is None:
            continue
        return {
            "block_namespace": namespace,
            "logical_layer": int(match.group("layer")),
            "expert": int(match.group("expert")),
            "projection": _PROJECTION_NAMES[match.group("projection")],
        }
    return None


def routed_expert_processor_layer(identity: dict[str, Any], *, family_join=None) -> int:
    """Translate a logical draft index to its integrated traversal index."""
    logical = identity["logical_layer"]
    if (
        identity["block_namespace"] == "mtp"
        and isinstance(family_join, dict)
        and family_join.get("model_type") in {"qwen4_exp", "qwen4_exp_text"}
    ):
        target_layers = family_join.get("target_layer_count")
        if isinstance(target_layers, bool) or not isinstance(target_layers, int) or target_layers <= 0:
            raise ValueError("Qwen integrated MTP requires its bound target layer count")
        return target_layers + logical
    return logical


def route_evidence_required(provenance: dict[str, Any] | None) -> bool:
    """Return whether one run explicitly requires natural-route evidence."""

    if not isinstance(provenance, dict):
        return False
    family_join = provenance.get("family_join")
    return (
        isinstance(family_join, dict)
        and family_join.get("route_evidence_contract") == ROUTE_EVIDENCE_SCHEMA
    )


def zero_route_recovery_enabled(provenance: dict[str, Any] | None) -> bool:
    """Return whether this immutable family permits under-coverage top-up."""

    if not isinstance(provenance, dict):
        return False
    family_join = provenance.get("family_join")
    return (
        isinstance(family_join, dict)
        and family_join.get("zero_route_recovery_contract")
        == ZERO_ROUTE_RECOVERY_SCHEMA
    )


def zero_route_recovery_recipe(
    family_join: dict[str, Any] | None,
) -> dict[str, Any]:
    """Resolve the content-bound route-recovery recipe for one model family.

    The original DeepSeek policy remains the default so existing immutable
    plans keep their byte-for-byte contract. New model families can bind a
    different adjacent-rank window (for example ranks 9--16 for a top-8 GLM
    router) without changing global quantizer behavior.
    """

    default = {
        "trigger": ZERO_ROUTE_RECOVERY_TRIGGER,
        "sample_source": ZERO_ROUTE_RECOVERY_SAMPLE_SOURCE,
        "capture_method": ZERO_ROUTE_RECOVERY_CAPTURE_METHOD,
        "selection_policy": ZERO_ROUTE_RECOVERY_SELECTION_POLICY,
        "candidate_rank_min": ZERO_ROUTE_RECOVERY_CANDIDATE_RANK_MIN,
        "candidate_rank_max": ZERO_ROUTE_RECOVERY_CANDIDATE_RANK_MAX,
        "selection_cap": ZERO_ROUTE_RECOVERY_SELECTION_CAP,
        "target_sample_count": ZERO_ROUTE_RECOVERY_TARGET_SAMPLE_COUNT,
        "identity_calibration_policy": ZERO_ROUTE_RECOVERY_IDENTITY_POLICY,
    }
    configured = (
        family_join.get(ZERO_ROUTE_RECOVERY_RECIPE_KEY)
        if isinstance(family_join, dict)
        else None
    )
    if configured is None:
        return default
    clean = _finite_json_value(configured, ZERO_ROUTE_RECOVERY_RECIPE_KEY)
    if not isinstance(clean, dict) or set(clean) != set(default):
        raise ValueError("EXL3 zero-route recovery recipe has invalid fields")
    integer_fields = (
        "candidate_rank_min",
        "candidate_rank_max",
        "selection_cap",
        "target_sample_count",
    )
    if (
        any(
            isinstance(clean.get(field), bool)
            or not isinstance(clean.get(field), int)
            or clean[field] <= 0
            for field in integer_fields
        )
        or clean["candidate_rank_max"] < clean["candidate_rank_min"]
        or clean["selection_cap"] > clean["target_sample_count"]
        or any(
            not isinstance(clean.get(field), str) or not clean[field]
            for field in (
                "trigger",
                "sample_source",
                "capture_method",
                "selection_policy",
                "identity_calibration_policy",
            )
        )
    ):
        raise ValueError("EXL3 zero-route recovery recipe is invalid")
    return clean


def validate_zero_route_recovery_authorization(
    authorization: dict[str, Any],
    *,
    family_join: dict[str, Any],
) -> dict[str, Any]:
    """Validate the immutable authority that permits under-coverage top-up."""

    clean = _finite_json_value(
        authorization,
        "zero_route_recovery_authorization",
    )
    if not isinstance(clean, dict):
        raise ValueError(
            "EXL3 zero-route recovery authorization must be a mapping"
        )
    recipe = zero_route_recovery_recipe(family_join)
    family_join_sha256 = hashlib.sha256(
        _canonical_json_bytes(family_join)
    ).hexdigest()
    digest = clean.get("authorization_sha256")
    if (
        clean.get("schema") != ZERO_ROUTE_RECOVERY_AUTHORIZATION_SCHEMA
        or clean.get("schema_version")
        != ZERO_ROUTE_RECOVERY_AUTHORIZATION_SCHEMA_VERSION
        or clean.get("kind") not in ZERO_ROUTE_RECOVERY_AUTHORIZATION_KINDS
        or clean.get("recovery_contract") != ZERO_ROUTE_RECOVERY_SCHEMA
        or clean.get("trigger") != recipe["trigger"]
        or clean.get("sample_source") != recipe["sample_source"]
        or clean.get("capture_method") != recipe["capture_method"]
        or clean.get("selection_policy") != recipe["selection_policy"]
        or clean.get("candidate_rank_min") != recipe["candidate_rank_min"]
        or clean.get("candidate_rank_max") != recipe["candidate_rank_max"]
        or clean.get("target_sample_count") != recipe["target_sample_count"]
        or clean.get("identity_calibration_policy")
        != recipe["identity_calibration_policy"]
        or clean.get("family_join_sha256") != family_join_sha256
        or not isinstance(digest, str)
        or re.fullmatch(r"[0-9a-f]{64}", digest) is None
    ):
        raise ValueError("EXL3 zero-route recovery authorization is invalid")
    if (
        clean["kind"] == "immutable-family-join"
        and (
            family_join.get("zero_route_recovery_contract")
            != ZERO_ROUTE_RECOVERY_SCHEMA
            or digest != family_join_sha256
        )
    ):
        raise ValueError("EXL3 family-join recovery authorization is invalid")
    return clean


def validate_route_evidence(
    evidence: dict[str, Any],
    *,
    identity: dict[str, Any],
    sample_count: int,
    allow_zero: bool = False,
) -> dict[str, Any]:
    """Validate one routed expert's exposure and gate-mass accounting."""

    clean = _finite_json_value(evidence, "route_evidence")
    if not isinstance(clean, dict):
        raise ValueError("EXL3 natural-route evidence must be a mapping")
    integer_fields = (
        "router_calls",
        "router_token_count",
        "router_selected_route_count",
        "router_top_k",
        "expert_route_count",
    )
    if (
        clean.get("schema") != ROUTE_EVIDENCE_SCHEMA
        or clean.get("schema_version") != ROUTE_EVIDENCE_SCHEMA_VERSION
        or any(
            isinstance(clean.get(field), bool)
            or not isinstance(clean.get(field), int)
            or clean[field] <= 0
            for field in integer_fields[:-1]
        )
        or isinstance(clean.get("expert_route_count"), bool)
        or not isinstance(clean.get("expert_route_count"), int)
        or clean["expert_route_count"] < (0 if allow_zero else 1)
        or clean.get("block_namespace") != identity["block_namespace"]
        or clean.get("logical_layer") != identity["logical_layer"]
        or clean.get("expert") != identity["expert"]
        or clean["expert_route_count"] != int(sample_count)
        or clean["router_selected_route_count"]
        != clean["router_token_count"] * clean["router_top_k"]
        or not isinstance(clean.get("router_weight_dtypes"), list)
        or not clean["router_weight_dtypes"]
        or not all(
            isinstance(value, str) and value for value in clean["router_weight_dtypes"]
        )
        or not isinstance(clean.get("mask_modes"), list)
        or not clean["mask_modes"]
        or not all(isinstance(value, str) and value for value in clean["mask_modes"])
    ):
        raise ValueError("EXL3 natural-route evidence has an invalid contract")

    numeric_fields = (
        "expert_gate_weight_sum",
        "expert_gate_squared_mass",
        "total_gate_weight_sum",
        "total_gate_squared_mass",
        "expert_route_fraction",
        "expert_gate_weight_mass_fraction",
        "expert_gate_squared_mass_fraction",
        "expert_gate_weight_mean",
        "expert_gate_weight_rms",
    )
    if any(
        isinstance(clean.get(field), bool)
        or not isinstance(clean.get(field), (int, float))
        or clean[field] < 0
        for field in numeric_fields
    ):
        raise ValueError("EXL3 natural-route evidence has invalid gate metrics")

    route_count = clean["expert_route_count"]
    selected_count = clean["router_selected_route_count"]
    gate_sum = float(clean["expert_gate_weight_sum"])
    gate_sq = float(clean["expert_gate_squared_mass"])
    total_gate_sum = float(clean["total_gate_weight_sum"])
    total_gate_sq = float(clean["total_gate_squared_mass"])
    expected = {
        "expert_route_fraction": route_count / selected_count,
        "expert_gate_weight_mass_fraction": gate_sum / max(total_gate_sum, 1e-30),
        "expert_gate_squared_mass_fraction": gate_sq / max(total_gate_sq, 1e-30),
        "expert_gate_weight_mean": gate_sum / max(route_count, 1),
        "expert_gate_weight_rms": math.sqrt(gate_sq / max(route_count, 1)),
    }
    if (
        route_count > selected_count
        or (route_count == 0 and (gate_sum != 0 or gate_sq != 0))
        or (route_count > 0 and (gate_sum <= 0 or gate_sq <= 0))
        or total_gate_sum < gate_sum
        or total_gate_sq < gate_sq
        or any(
            not math.isclose(float(clean[field]), value, rel_tol=1e-12, abs_tol=1e-15)
            for field, value in expected.items()
        )
    ):
        raise ValueError("EXL3 natural-route evidence has inconsistent gate metrics")
    return clean


def validate_zero_route_recovery(
    evidence: dict[str, Any],
    *,
    identity: dict[str, Any],
    sample_count: int,
    family_join: dict[str, Any] | None = None,
    expected_authorization: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Validate one deterministic same-selection under-coverage top-up."""

    clean = _finite_json_value(evidence, "zero_route_recovery")
    if not isinstance(clean, dict):
        raise ValueError("EXL3 zero-route recovery evidence must be a mapping")
    integer_fields = (
        "natural_sample_count",
        "router_augmented_sample_count",
        "identity_calibration_count",
        "total_sample_count",
        "forced_pass_count",
    )
    authorization = clean.get("authorization")
    candidate_histogram = clean.get("candidate_rank_histogram")
    candidate_gap = clean.get("candidate_score_gap")
    recovery_mode = clean.get("recovery_mode")
    if not isinstance(family_join, dict):
        raise ValueError("EXL3 zero-route recovery requires family identity")
    recipe = zero_route_recovery_recipe(family_join)
    validated_authorization = validate_zero_route_recovery_authorization(
        authorization,
        family_join=family_join,
    ) if isinstance(authorization, dict) else None
    if (
        clean.get("schema") != ZERO_ROUTE_RECOVERY_SCHEMA
        or clean.get("schema_version") != ZERO_ROUTE_RECOVERY_SCHEMA_VERSION
        or clean.get("trigger") != recipe["trigger"]
        or clean.get("sample_source") != recipe["sample_source"]
        or clean.get("capture_method") != recipe["capture_method"]
        or clean.get("selection_policy") != recipe["selection_policy"]
        or clean.get("candidate_rank_min") != recipe["candidate_rank_min"]
        or clean.get("candidate_rank_max") != recipe["candidate_rank_max"]
        or clean.get("selection_cap") != recipe["selection_cap"]
        or clean.get("target_sample_count") != recipe["target_sample_count"]
        or clean.get("identity_calibration_policy")
        != recipe["identity_calibration_policy"]
        or clean.get("block_namespace") != identity["block_namespace"]
        or clean.get("logical_layer") != identity["logical_layer"]
        or clean.get("expert") != identity["expert"]
        or any(
            isinstance(clean.get(field), bool)
            or not isinstance(clean.get(field), int)
            for field in integer_fields
        )
        or not 0
        <= clean["natural_sample_count"]
        < recipe["target_sample_count"]
        or clean["total_sample_count"]
        != recipe["target_sample_count"]
        or clean["total_sample_count"] != int(sample_count)
        or clean["forced_pass_count"] != 1
        or isinstance(clean.get("candidate_rows_observed"), bool)
        or not isinstance(clean.get("candidate_rows_observed"), int)
        or clean["candidate_rows_observed"] < 0
        or isinstance(clean.get("candidate_rows_selected"), bool)
        or not isinstance(clean.get("candidate_rows_selected"), int)
        or not 0
        <= clean["candidate_rows_selected"]
        <= min(
            clean["candidate_rows_observed"],
            recipe["selection_cap"],
        )
        or not isinstance(candidate_histogram, dict)
        or set(candidate_histogram)
        != {
            str(rank)
            for rank in range(
                recipe["candidate_rank_min"],
                recipe["candidate_rank_max"] + 1,
            )
        }
        or any(
            isinstance(value, bool) or not isinstance(value, int) or value < 0
            for value in candidate_histogram.values()
        )
        or sum(candidate_histogram.values())
        != clean["candidate_rows_selected"]
        or recovery_mode
        not in {
            ZERO_ROUTE_RECOVERY_MODE_ROUTER_NEAR,
            ZERO_ROUTE_RECOVERY_MODE_IDENTITY,
            ZERO_ROUTE_RECOVERY_MODE_MIXED,
        }
        or validated_authorization is None
        or (
            expected_authorization is not None
            and validated_authorization != expected_authorization
        )
    ):
        raise ValueError("EXL3 zero-route recovery evidence has an invalid contract")
    selected = clean["candidate_rows_selected"]
    observed = clean["candidate_rows_observed"]
    if recovery_mode == ZERO_ROUTE_RECOVERY_MODE_ROUTER_NEAR:
        gap_fields = ("min", "mean", "max")
        if (
            clean["identity_calibration_count"] != 0
            or clean["router_augmented_sample_count"]
            != recipe["target_sample_count"]
            - clean["natural_sample_count"]
            or clean["router_augmented_sample_count"] <= 0
            or clean["natural_sample_count"]
            + clean["router_augmented_sample_count"]
            != clean["total_sample_count"]
            or observed <= 0
            or selected <= 0
            or clean["router_augmented_sample_count"] != selected
            or not isinstance(candidate_gap, dict)
            or any(
                isinstance(candidate_gap.get(field), bool)
                or not isinstance(candidate_gap.get(field), (int, float))
                or not math.isfinite(float(candidate_gap[field]))
                or candidate_gap[field] < 0
                for field in gap_fields
            )
            or not candidate_gap["min"]
            <= candidate_gap["mean"]
            <= candidate_gap["max"]
        ):
            raise ValueError("EXL3 router-near recovery evidence is invalid")
    elif recovery_mode == ZERO_ROUTE_RECOVERY_MODE_MIXED:
        if (
            clean["identity_calibration_count"] <= 0
            or clean["natural_sample_count"]
            + clean["router_augmented_sample_count"]
            + clean["identity_calibration_count"]
            != clean["total_sample_count"]
            or clean["router_augmented_sample_count"] != selected
            or selected > observed
            or clean["natural_sample_count"] + selected <= 0
            or (
                selected > 0
                and (
                    not isinstance(candidate_gap, dict)
                    or any(
                        isinstance(candidate_gap.get(field), bool)
                        or not isinstance(candidate_gap.get(field), (int, float))
                        or not math.isfinite(float(candidate_gap[field]))
                        or candidate_gap[field] < 0
                        for field in ("min", "mean", "max")
                    )
                    or not candidate_gap["min"]
                    <= candidate_gap["mean"]
                    <= candidate_gap["max"]
                )
            )
            or (selected == 0 and candidate_gap is not None)
        ):
            raise ValueError("EXL3 mixed recovery evidence is invalid")
    elif (
        clean["natural_sample_count"] != 0
        or clean["router_augmented_sample_count"] != 0
        or clean["identity_calibration_count"]
        != recipe["target_sample_count"]
        or observed != 0
        or selected != 0
        or candidate_gap is not None
    ):
        raise ValueError("EXL3 identity-Hessian recovery evidence is invalid")
    return clean


__all__ = [
    "RECOVERY_GROUP_POLICY_ATTR",
    "RECOVERY_GROUP_POLICY_CONTRACT",
    "RECOVERY_CORRECTION_POLICY_ATTR",
    "RECOVERY_SCORE_FN_ATTR",
    "ROUTER_CANDIDATE_CAPTURE_PAYLOAD_CONTRACT",
    "ROUTE_EVIDENCE_SCHEMA",
    "ROUTE_EVIDENCE_SCHEMA_VERSION",
    "ZERO_ROUTE_RECOVERY_AUTHORIZATION_KINDS",
    "ZERO_ROUTE_RECOVERY_AUTHORIZATION_SCHEMA",
    "ZERO_ROUTE_RECOVERY_AUTHORIZATION_SCHEMA_VERSION",
    "ZERO_ROUTE_RECOVERY_CANDIDATE_RANK_MAX",
    "ZERO_ROUTE_RECOVERY_CANDIDATE_RANK_MIN",
    "ZERO_ROUTE_RECOVERY_CAPTURE_METHOD",
    "ZERO_ROUTE_RECOVERY_IDENTITY_POLICY",
    "ZERO_ROUTE_RECOVERY_MODE_IDENTITY",
    "ZERO_ROUTE_RECOVERY_MODE_MIXED",
    "ZERO_ROUTE_RECOVERY_MODE_ROUTER_NEAR",
    "ZERO_ROUTE_RECOVERY_SAMPLE_SOURCE",
    "ZERO_ROUTE_RECOVERY_SCHEMA",
    "ZERO_ROUTE_RECOVERY_SCHEMA_VERSION",
    "ZERO_ROUTE_RECOVERY_SELECTION_CAP",
    "ZERO_ROUTE_RECOVERY_SELECTION_POLICY",
    "ZERO_ROUTE_RECOVERY_TARGET_SAMPLE_COUNT",
    "ZERO_ROUTE_RECOVERY_TRIGGER",
    "bind_sigmoid_grouped_router_recovery",
    "bind_softmax_router_recovery",
    "has_learned_router_recovery",
    "learned_router_ranked_choices",
    "route_evidence_required",
    "routed_expert_identity",
    "routed_expert_processor_layer",
    "validate_route_evidence",
    "validate_zero_route_recovery",
    "validate_zero_route_recovery_authorization",
    "zero_route_recovery_enabled",
    "zero_route_recovery_recipe",
]
