# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import hashlib
import json
from types import SimpleNamespace

import pytest
import torch

from gptqmodel.looper.exllamav3_processor import EXL3Processor
from gptqmodel.utils.exl3_router_candidates import (
    ROUTE_EVIDENCE_SCHEMA,
    ZERO_ROUTE_RECOVERY_AUTHORIZATION_SCHEMA,
    ZERO_ROUTE_RECOVERY_CANDIDATE_RANK_MAX,
    ZERO_ROUTE_RECOVERY_CANDIDATE_RANK_MIN,
    ZERO_ROUTE_RECOVERY_CAPTURE_METHOD,
    ZERO_ROUTE_RECOVERY_IDENTITY_POLICY,
    ZERO_ROUTE_RECOVERY_MODE_IDENTITY,
    ZERO_ROUTE_RECOVERY_MODE_MIXED,
    ZERO_ROUTE_RECOVERY_MODE_ROUTER_NEAR,
    ZERO_ROUTE_RECOVERY_SAMPLE_SOURCE,
    ZERO_ROUTE_RECOVERY_SCHEMA,
    ZERO_ROUTE_RECOVERY_SELECTION_CAP,
    ZERO_ROUTE_RECOVERY_SELECTION_POLICY,
    ZERO_ROUTE_RECOVERY_TARGET_SAMPLE_COUNT,
    ZERO_ROUTE_RECOVERY_TRIGGER,
    routed_expert_identity,
    validate_route_evidence,
    validate_zero_route_recovery,
    validate_zero_route_recovery_authorization,
    zero_route_recovery_recipe,
)


# The identity of `model.layers.7.mlp.experts.31.*`, which the fixtures bind.
IDENTITY = {"block_namespace": "base", "logical_layer": 7, "expert": 31}


def _route_evidence(scale: float = 1.0) -> dict:
    route_count = 1024
    selected_count = 8192
    gate_sum = 100.0 * scale
    gate_sq = 20.0 * scale
    total_gate_sum = 1000.0 * scale
    total_gate_sq = 200.0 * scale
    return {
        "schema": ROUTE_EVIDENCE_SCHEMA,
        "schema_version": 1,
        "block_namespace": "base",
        "logical_layer": 7,
        "expert": 31,
        "router_calls": 8,
        "router_token_count": 1024,
        "router_selected_route_count": selected_count,
        "router_top_k": 8,
        "expert_route_count": route_count,
        "expert_gate_weight_sum": gate_sum,
        "expert_gate_squared_mass": gate_sq,
        "total_gate_weight_sum": total_gate_sum,
        "total_gate_squared_mass": total_gate_sq,
        "expert_route_fraction": route_count / selected_count,
        "expert_gate_weight_mass_fraction": gate_sum / total_gate_sum,
        "expert_gate_squared_mass_fraction": gate_sq / total_gate_sq,
        "expert_gate_weight_mean": gate_sum / route_count,
        "expert_gate_weight_rms": (gate_sq / route_count) ** 0.5,
        "router_weight_dtypes": ["torch.float32"],
        "mask_modes": ["all-valid"],
    }


def _zero_route_evidence() -> dict:
    evidence = _route_evidence()
    evidence.update(
        {
            "expert_route_count": 0,
            "expert_gate_weight_sum": 0.0,
            "expert_gate_squared_mass": 0.0,
            "expert_route_fraction": 0.0,
            "expert_gate_weight_mass_fraction": 0.0,
            "expert_gate_squared_mass_fraction": 0.0,
            "expert_gate_weight_mean": 0.0,
            "expert_gate_weight_rms": 0.0,
        }
    )
    return evidence


def _zero_route_recovery(
    family_join: dict,
    sample_count: int = 1024,
) -> dict:
    family_digest = hashlib.sha256(
        json.dumps(
            family_join,
            sort_keys=True,
            separators=(",", ":"),
        ).encode()
    ).hexdigest()
    return {
        "schema": ZERO_ROUTE_RECOVERY_SCHEMA,
        "schema_version": 1,
        "trigger": ZERO_ROUTE_RECOVERY_TRIGGER,
        "sample_source": ZERO_ROUTE_RECOVERY_SAMPLE_SOURCE,
        "capture_method": ZERO_ROUTE_RECOVERY_CAPTURE_METHOD,
        "selection_policy": ZERO_ROUTE_RECOVERY_SELECTION_POLICY,
        "candidate_rank_min": ZERO_ROUTE_RECOVERY_CANDIDATE_RANK_MIN,
        "candidate_rank_max": ZERO_ROUTE_RECOVERY_CANDIDATE_RANK_MAX,
        "selection_cap": ZERO_ROUTE_RECOVERY_SELECTION_CAP,
        "target_sample_count": ZERO_ROUTE_RECOVERY_TARGET_SAMPLE_COUNT,
        "identity_calibration_policy": ZERO_ROUTE_RECOVERY_IDENTITY_POLICY,
        "block_namespace": "base",
        "logical_layer": 7,
        "expert": 31,
        "natural_sample_count": 0,
        "router_augmented_sample_count": 0,
        "identity_calibration_count": sample_count,
        "total_sample_count": sample_count,
        "forced_pass_count": 1,
        "recovery_mode": ZERO_ROUTE_RECOVERY_MODE_IDENTITY,
        "candidate_rows_observed": 0,
        "candidate_rows_selected": 0,
        "candidate_rank_histogram": {
            str(rank): 0
            for rank in range(
                ZERO_ROUTE_RECOVERY_CANDIDATE_RANK_MIN,
                ZERO_ROUTE_RECOVERY_CANDIDATE_RANK_MAX + 1,
            )
        },
        "candidate_score_gap": None,
        "authorization": {
            "schema": ZERO_ROUTE_RECOVERY_AUTHORIZATION_SCHEMA,
            "schema_version": 1,
            "kind": "content-bound-execution-upgrade",
            "recovery_contract": ZERO_ROUTE_RECOVERY_SCHEMA,
            "trigger": ZERO_ROUTE_RECOVERY_TRIGGER,
            "sample_source": ZERO_ROUTE_RECOVERY_SAMPLE_SOURCE,
            "capture_method": ZERO_ROUTE_RECOVERY_CAPTURE_METHOD,
            "selection_policy": ZERO_ROUTE_RECOVERY_SELECTION_POLICY,
            "candidate_rank_min": ZERO_ROUTE_RECOVERY_CANDIDATE_RANK_MIN,
            "candidate_rank_max": ZERO_ROUTE_RECOVERY_CANDIDATE_RANK_MAX,
            "target_sample_count": ZERO_ROUTE_RECOVERY_TARGET_SAMPLE_COUNT,
            "identity_calibration_policy": ZERO_ROUTE_RECOVERY_IDENTITY_POLICY,
            "family_join_sha256": family_digest,
            "authorization_sha256": "a" * 64,
        },
    }


def _glm_recovery_recipe() -> dict:
    return {
        "trigger": "natural-route-count-below-1024",
        "sample_source": "same-fixed-calibration-selection",
        "capture_method": (
            "direct-expert-router-ranks-9-16-then-identity-residual"
        ),
        "selection_policy": "rank-ascending-then-fixed-replay-order-v1",
        "candidate_rank_min": 9,
        "candidate_rank_max": 16,
        "selection_cap": 1024,
        "target_sample_count": 1024,
        "identity_calibration_policy": (
            "normalized-2i-residual-to-effective-count-1024-v2"
        ),
    }


@pytest.mark.parametrize("suffix", ["", "_proj"])
def test_routed_expert_identity_covers_base_and_mtp_namespaces(suffix):
    assert routed_expert_identity(f"model.layers.7.mlp.experts.31.gate{suffix}") == {
        "block_namespace": "base",
        "logical_layer": 7,
        "expert": 31,
        "projection": "w1",
    }
    assert routed_expert_identity(f"mtp.2.mlp.experts.255.down{suffix}") == {
        "block_namespace": "mtp",
        "logical_layer": 2,
        "expert": 255,
        "projection": "w2",
    }
    assert routed_expert_identity(f"model.language_model.layers.45.mlp.experts.7.up{suffix}") == {
        "block_namespace": "mtp",
        "logical_layer": 45,
        "expert": 7,
        "projection": "w3",
    }
    assert routed_expert_identity(f"model.layers.7.mlp.shared_experts.up{suffix}") is None


def test_zero_route_recovery_recipe_keeps_deepseek_default_and_binds_glm_window():
    default = zero_route_recovery_recipe(None)
    assert default["candidate_rank_min"] == 7
    assert default["candidate_rank_max"] == 12
    assert default["capture_method"] == ZERO_ROUTE_RECOVERY_CAPTURE_METHOD

    glm_recipe = _glm_recovery_recipe()
    assert zero_route_recovery_recipe(
        {"zero_route_recovery_recipe": glm_recipe}
    ) == glm_recipe


@pytest.mark.parametrize(
    "mutation",
    [
        {"candidate_rank_min": 0},
        {"candidate_rank_min": 17, "candidate_rank_max": 16},
        {"selection_cap": 1025},
        {"capture_method": ""},
    ],
)
def test_zero_route_recovery_recipe_rejects_invalid_model_binding(mutation):
    recipe = {**_glm_recovery_recipe(), **mutation}
    with pytest.raises(ValueError, match="recovery recipe is invalid"):
        zero_route_recovery_recipe({"zero_route_recovery_recipe": recipe})


def test_natural_route_evidence_validates_exposure_accounting():
    evidence = _route_evidence()
    assert validate_route_evidence(
        evidence, identity=IDENTITY, sample_count=1024
    ) == evidence
    with pytest.raises(ValueError, match="natural-route evidence has an invalid"):
        validate_route_evidence(evidence, identity=IDENTITY, sample_count=1023)
    inconsistent = {**evidence, "expert_gate_weight_mean": 1.0}
    with pytest.raises(ValueError, match="inconsistent gate metrics"):
        validate_route_evidence(inconsistent, identity=IDENTITY, sample_count=1024)


def test_zero_route_recovery_is_explicit_and_cannot_relabel_positive_routes():
    family_join = {
        "source_revision": "abc",
        "route_evidence_contract": ROUTE_EVIDENCE_SCHEMA,
    }
    recovery = _zero_route_recovery(family_join)
    assert validate_zero_route_recovery(
        recovery,
        identity=IDENTITY,
        sample_count=1024,
        family_join=family_join,
    ) == recovery
    assert validate_route_evidence(
        _zero_route_evidence(),
        identity=IDENTITY,
        sample_count=recovery["natural_sample_count"],
        allow_zero=True,
    )["expert_route_count"] == 0

    # A zero-route expert needs recovery evidence to be valid.
    with pytest.raises(ValueError, match="natural-route evidence has an invalid"):
        validate_route_evidence(
            _zero_route_evidence(), identity=IDENTITY, sample_count=1024
        )
    # A positively routed expert cannot be relabelled as recovered.
    with pytest.raises(ValueError, match="natural-route evidence has an invalid"):
        validate_route_evidence(
            _route_evidence(),
            identity=IDENTITY,
            sample_count=recovery["natural_sample_count"],
            allow_zero=True,
        )
    malformed = {**recovery, "natural_sample_count": 1}
    with pytest.raises(ValueError, match="identity-Hessian recovery evidence"):
        validate_zero_route_recovery(
            malformed,
            identity=IDENTITY,
            sample_count=1024,
            family_join=family_join,
        )


def test_mixed_recovery_binds_empirical_rows_and_identity_residual() -> None:
    family_join = {
        "source_revision": "abc",
        "route_evidence_contract": ROUTE_EVIDENCE_SCHEMA,
        "zero_route_recovery_contract": ZERO_ROUTE_RECOVERY_SCHEMA,
    }
    natural_count = 300
    router_count = 381
    identity_count = 1024 - natural_count - router_count
    evidence = _route_evidence()
    evidence.update(
        {
            "expert_route_count": natural_count,
            "expert_route_fraction": natural_count
            / evidence["router_selected_route_count"],
            "expert_gate_weight_mean": evidence["expert_gate_weight_sum"]
            / natural_count,
            "expert_gate_weight_rms": (
                evidence["expert_gate_squared_mass"] / natural_count
            )
            ** 0.5,
        }
    )
    recovery = _zero_route_recovery(family_join)
    recovery.update(
        {
            "natural_sample_count": natural_count,
            "router_augmented_sample_count": router_count,
            "identity_calibration_count": identity_count,
            "recovery_mode": ZERO_ROUTE_RECOVERY_MODE_MIXED,
            "candidate_rows_observed": router_count,
            "candidate_rows_selected": router_count,
            "candidate_rank_histogram": {
                "7": router_count,
                "8": 0,
                "9": 0,
                "10": 0,
                "11": 0,
                "12": 0,
            },
            "candidate_score_gap": {
                "min": 0.01,
                "mean": 0.02,
                "max": 0.03,
            },
        }
    )
    validated = validate_zero_route_recovery(
        recovery,
        identity=IDENTITY,
        sample_count=1024,
        family_join=family_join,
    )
    assert validated["identity_calibration_count"] == 343
    assert validated["candidate_rows_selected"] == 381
    assert validate_route_evidence(
        evidence,
        identity=IDENTITY,
        sample_count=natural_count,
        allow_zero=True,
    ) == evidence

    malformed = {**recovery, "identity_calibration_count": 342}
    with pytest.raises(ValueError, match="mixed recovery evidence"):
        validate_zero_route_recovery(
            malformed,
            identity=IDENTITY,
            sample_count=1024,
            family_join=family_join,
        )


@pytest.mark.parametrize(
    ("block_namespace", "logical_layer", "module_prefix"),
    [
        ("base", 7, "model.layers.7"),
        ("mtp", 1, "mtp.1"),
    ],
)
def test_exl3_census_tops_up_undercovered_learned_router_namespaces(
    block_namespace,
    logical_layer,
    module_prefix,
):
    processor = object.__new__(EXL3Processor)
    provenance = {
        "family_join": {
            "route_evidence_contract": ROUTE_EVIDENCE_SCHEMA,
        }
    }
    processor.qcfg = SimpleNamespace(meta={"ds4rt_error_ledger": provenance})
    layer_module = torch.nn.Module()
    layer_module.mlp = torch.nn.Module()
    layer_module.mlp.gate = torch.nn.Module()
    layer_module.mlp.gate.e_score_correction_bias = torch.zeros(256)
    subset = {}
    processor.tasks = {}
    natural_count = 100
    mtp_evidence = _route_evidence()
    mtp_evidence.update(
        {
            "block_namespace": block_namespace,
            "logical_layer": logical_layer,
            "expert_route_count": natural_count,
            "expert_route_fraction": natural_count
            / mtp_evidence["router_selected_route_count"],
            "expert_gate_weight_mean": mtp_evidence["expert_gate_weight_sum"]
            / natural_count,
            "expert_gate_weight_rms": (
                mtp_evidence["expert_gate_squared_mass"] / natural_count
            )
            ** 0.5,
        }
    )
    for projection in ("gate_proj", "up_proj"):
        task_name = f"mlp.experts.31.{projection}"
        subset[task_name] = SimpleNamespace(
            full_name=f"{module_prefix}.mlp.experts.31.{projection}"
        )
        processor.tasks[task_name] = {
            "capture": SimpleNamespace(nsamples=natural_count),
            "route_evidence": dict(mtp_evidence),
        }

    assert processor.plan_subset_zero_route_recovery(
        subset=subset,
        layer_module=layer_module,
    ) == ()

    provenance["family_join"]["zero_route_recovery_contract"] = (
        ZERO_ROUTE_RECOVERY_SCHEMA
    )
    targets = processor.plan_subset_zero_route_recovery(
        subset=subset,
        layer_module=layer_module,
    )
    assert targets == tuple(sorted(subset))
    for task in processor.tasks.values():
        task["capture"].nsamples = ZERO_ROUTE_RECOVERY_TARGET_SAMPLE_COUNT
        task["zero_route_recovery_capture"] = {
            "recovery_mode": ZERO_ROUTE_RECOVERY_MODE_ROUTER_NEAR,
            "router_augmented_sample_count": 924,
            "identity_calibration_count": 0,
            "candidate_rows_observed": 2000,
            "candidate_rows_selected": 924,
            "candidate_rank_histogram": {
                "7": 924,
                "8": 0,
                "9": 0,
                "10": 0,
                "11": 0,
                "12": 0,
            },
            "candidate_score_gap": {"min": 0.01, "mean": 0.02, "max": 0.03},
        }
    processor.finish_subset_zero_route_recovery(
        subset=subset,
        task_names=targets,
    )
    processor.validate_subset_capture_readiness(
        subset=subset,
        layer_module=layer_module,
    )
    assert {
        task["zero_route_recovery"]["router_augmented_sample_count"]
        for task in processor.tasks.values()
    } == {924}

    processor.tasks[targets[0]]["route_evidence"]["expert_route_count"] = 1024
    with pytest.raises(RuntimeError, match="relabeled as recovery"):
        processor.validate_subset_capture_readiness(
            subset=subset,
            layer_module=layer_module,
        )


def test_exl3_census_excludes_deterministic_hash_router_from_topup():
    processor = object.__new__(EXL3Processor)
    processor.qcfg = SimpleNamespace(
        meta={
            "ds4rt_error_ledger": {
                "family_join": {
                    "route_evidence_contract": ROUTE_EVIDENCE_SCHEMA,
                    "zero_route_recovery_contract": ZERO_ROUTE_RECOVERY_SCHEMA,
                }
            }
        }
    )
    layer_module = torch.nn.Module()
    layer_module.mlp = torch.nn.Module()
    layer_module.mlp.gate = torch.nn.Module()
    layer_module.mlp.gate.tid2eid = torch.arange(256)
    task_name = "mlp.experts.31.gate_proj"
    subset = {
        task_name: SimpleNamespace(
            full_name="model.layers.7.mlp.experts.31.gate_proj"
        )
    }
    evidence = _route_evidence()
    route_count = 100
    gate_sum = 10.0
    gate_sq = 2.0
    evidence.update(
        {
            "block_namespace": "base",
            "logical_layer": 7,
            "expert_route_count": route_count,
            "expert_gate_weight_sum": gate_sum,
            "expert_gate_squared_mass": gate_sq,
            "expert_route_fraction": route_count
            / evidence["router_selected_route_count"],
            "expert_gate_weight_mass_fraction": gate_sum
            / evidence["total_gate_weight_sum"],
            "expert_gate_squared_mass_fraction": gate_sq
            / evidence["total_gate_squared_mass"],
            "expert_gate_weight_mean": gate_sum / route_count,
            "expert_gate_weight_rms": (gate_sq / route_count) ** 0.5,
        }
    )
    processor.tasks = {
        task_name: {
            "capture": SimpleNamespace(nsamples=100),
            "route_evidence": evidence,
        }
    }

    assert processor.plan_subset_zero_route_recovery(
        subset=subset,
        layer_module=layer_module,
    ) == ()
    processor.validate_subset_capture_readiness(
        subset=subset,
        layer_module=layer_module,
    )


def test_evidence_validators_reject_non_mapping_input():
    identity = {
        "block_namespace": "base",
        "logical_layer": 7,
        "expert": 31,
    }
    with pytest.raises(ValueError, match="must be a mapping"):
        validate_route_evidence([], identity=identity, sample_count=1)
    with pytest.raises(ValueError, match="must be a mapping"):
        validate_zero_route_recovery(
            [],
            identity=identity,
            sample_count=1,
            family_join={},
        )
    with pytest.raises(ValueError, match="must be a mapping"):
        validate_zero_route_recovery_authorization([], family_join={})


def test_zero_route_recovery_opt_in_is_a_definition_flag():
    """Exactly the learned-router definitions that used to delegate opt in."""

    from gptqmodel.models.auto import MODEL_MAP
    from gptqmodel.models.base import BaseQModel

    definitions = set(MODEL_MAP.values())
    assert BaseQModel.zero_route_recovery is False
    assert {cls.__name__ for cls in definitions if cls.zero_route_recovery} == {
        "DeepSeekV4QModel",
        "Dots3NoteQModel",
        "Dots3NoteTextQModel",
        "Glm5NextQModel",
        "GlmMoeDsaQModel",
    }
    # The recovery is one shared function, not a per-definition method.
    assert not [cls for cls in definitions if hasattr(cls, "zero_route_recovery_context")]
