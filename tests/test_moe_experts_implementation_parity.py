# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Model classes must select the same default experts implementation as Transformers 5.26."""

from __future__ import annotations

import importlib
import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch


_TRANSFORMERS_SPEC = importlib.util.find_spec("transformers")
_TRANSFORMERS_MODELS = (
    Path(_TRANSFORMERS_SPEC.origin).resolve().parent / "models"
    if _TRANSFORMERS_SPEC is not None and _TRANSFORMERS_SPEC.origin is not None
    else None
)
_PORT_MODELS = Path(importlib.import_module("gptqmodel.models.ports").__file__).resolve().parent
# Dense model families whose port classes inherit a cached capability from a
# shared MoE parent, while Transformers' own module has no experts interface.
_DENSE_PARENT_FAMILIES = ("bamba", "qwen4", "youtu")
# Families whose package-owned classes live in a shared port module.
_VENDORED_MODULE_OVERRIDES = {
    "axk1": "gptqmodel.models.ports.decoder_variants.modeling",
    "kolibri1": "gptqmodel.models.ports.decoder_variants.modeling",
    "youtu": "gptqmodel.models.ports.decoder_variants.modeling",
}


def _capability_families() -> list[str]:
    if _TRANSFORMERS_MODELS is None:
        return []
    families = set(_DENSE_PARENT_FAMILIES)
    for path in _TRANSFORMERS_MODELS.glob("*/modeling_*.py"):
        if "@use_experts_implementation" in path.read_text():
            families.add(path.parent.name)
    return sorted(family for family in families if _has_vendored_module(family))


def _has_vendored_module(family: str) -> bool:
    if family in _VENDORED_MODULE_OVERRIDES:
        return True
    return any(
        (_PORT_MODELS / relative).is_file()
        for relative in (
            Path("native") / family / f"modeling_{family}.py",
            Path(family) / f"modeling_{family}.py",
            Path(family) / "modeling.py",
            Path(family) / "__init__.py",
        )
    )


def _vendored_module(family: str):
    if family in _VENDORED_MODULE_OVERRIDES:
        return importlib.import_module(_VENDORED_MODULE_OVERRIDES[family])
    candidates = (
        f"gptqmodel.models.ports.native.{family}.modeling_{family}",
        f"gptqmodel.models.ports.{family}.modeling_{family}",
        f"gptqmodel.models.ports.{family}.modeling",
        f"gptqmodel.models.ports.{family}",
    )
    for name in candidates:
        try:
            spec = importlib.util.find_spec(name)
        except (ImportError, ModuleNotFoundError):
            continue
        if spec is not None:
            return importlib.import_module(name)
    return None


@pytest.mark.parametrize("family", _capability_families())
def test_model_class_experts_capability_matches_transformers(family):
    native_path = next((_TRANSFORMERS_MODELS / family).glob("modeling_*.py"))
    native_module = importlib.import_module(f"transformers.models.{family}.{native_path.stem}")
    vendored_module = _vendored_module(family)
    assert vendored_module is not None

    compared = 0
    for name in sorted(dir(native_module)):
        native_class = getattr(native_module, name)
        if not isinstance(native_class, type) or native_class.__module__ != native_module.__name__:
            continue
        vendored_class = getattr(vendored_module, name, None)
        if not isinstance(vendored_class, type) or not hasattr(native_class, "_can_set_experts_implementation"):
            continue
        assert vendored_class._can_set_experts_implementation() == native_class._can_set_experts_implementation(), (
            f"{family}.{name}: vendored="
            f"{vendored_class._can_set_experts_implementation()} native="
            f"{native_class._can_set_experts_implementation()}"
        )
        compared += 1
    assert compared, f"{family}: no shared model classes compared"


def _experts_config(limit: float, implementation: str) -> SimpleNamespace:
    return SimpleNamespace(
        n_routed_experts=4,
        hidden_size=32,
        moe_intermediate_size=16,
        hidden_act="silu",
        swiglu_limit=limit,
        _experts_implementation=implementation,
    )


def _routed_inputs():
    generator = torch.Generator().manual_seed(0)
    hidden = torch.randn(5, 32, generator=generator)
    indices = torch.tensor([[0, 1], [1, 2], [2, 3], [0, 3], [3, 0]])
    weights = torch.rand(5, 2, generator=generator)
    return hidden, indices, weights


@pytest.mark.parametrize(
    "module_name, class_name",
    [
        ("gptqmodel.models.ports.native.glm5_next.modeling_glm5_next", "Glm5NextTextExperts"),
        ("gptqmodel.models.ports.hy_v4_vl.modeling", "_RoutedExperts"),
    ],
)
def test_grouped_mm_experts_preserve_swiglu_limit(module_name, class_name):
    experts_class = getattr(importlib.import_module(module_name), class_name)
    torch.manual_seed(1)
    eager = experts_class(_experts_config(0.5, "eager")).eval()
    with torch.no_grad():
        for parameter in eager.parameters():
            parameter.normal_(std=0.5)
    grouped = experts_class(_experts_config(0.5, "grouped_mm")).eval()
    grouped.load_state_dict(eager.state_dict())
    hidden, indices, weights = _routed_inputs()

    with torch.no_grad():
        eager_out = eager(hidden, indices, weights)
        grouped_out = grouped(hidden, indices, weights)
        eager.limit = float("inf")
        unclamped_out = eager(hidden, indices, weights)

    torch.testing.assert_close(grouped_out, eager_out, atol=1e-5, rtol=1e-5)
    assert not torch.allclose(eager_out, unclamped_out, atol=1e-4, rtol=1e-4), "swiglu_limit was not reached"


def _vendored_moe_model(family: str):
    fixture = Path(__file__).parent / "fixtures" / "cleanroom" / family
    if family == "mistral_large4":
        from gptqmodel.models.ports.mistral_large4 import (
            MistralLarge4Config,
            MistralLarge4ForConditionalGeneration,
        )

        config = MistralLarge4Config.load(str(fixture))
        config._attn_implementation = "eager"
        return MistralLarge4ForConditionalGeneration(config)
    if family == "step3p7":
        from gptqmodel.models.ports.step3p7.configuration_step3p7 import Step3p7Config
        from gptqmodel.models.ports.step3p7.modeling_step3p7 import (
            Step3p7ForConditionalGeneration,
        )

        config = Step3p7Config.load(str(fixture))
        config._attn_implementation = "eager"
        return Step3p7ForConditionalGeneration(config)
    raise AssertionError(f"unexpected family: {family}")


@pytest.mark.parametrize("family", ["mistral_large4", "step3p7"])
@torch.no_grad()
def test_vendored_moe_default_and_requested_implementation_dispatch(family):
    torch.manual_seed(0)
    model = _vendored_moe_model(family)
    model.eval()
    input_ids = torch.tensor([[5, 8, 11, 12]])

    assert model.get_experts_implementation()["text_config"] == "grouped_mm"

    model.set_experts_implementation("eager")
    assert model.get_experts_implementation()["text_config"] == "eager"
    eager_logits = model(input_ids=input_ids, use_cache=False).logits

    for implementation in ("batched_mm", "grouped_mm"):
        model.set_experts_implementation(implementation)
        assert model.get_experts_implementation()["text_config"] == implementation
        actual = model(input_ids=input_ids, use_cache=False).logits
        torch.testing.assert_close(actual, eager_logits, atol=1e-5, rtol=1e-5)

    model.set_experts_implementation("not_an_implementation")
    with pytest.raises(KeyError, match="not a valid experts implementation"):
        model(input_ids=input_ids, use_cache=False)


@pytest.mark.parametrize("implementation", ["batched_mm", "grouped_mm", "sonicmoe"])
@torch.no_grad()
def test_step3p7_experts_dispatch_preserves_swiglu_limit(implementation):
    from gptqmodel.models.ports.step3p7.modeling_step3p7 import Step3p7Experts

    def config_for(mode):
        return SimpleNamespace(
            experts=4,
            hidden_size=32,
            moe_intermediate_size=16,
            _experts_implementation=mode,
        )

    torch.manual_seed(1)
    eager = Step3p7Experts(config_for("eager"), limit=0.5).eval()
    with torch.no_grad():
        for parameter in eager.parameters():
            parameter.normal_(std=0.5)
    actual = Step3p7Experts(config_for(implementation), limit=0.5).eval()
    actual.load_state_dict(eager.state_dict())
    hidden, indices, weights = _routed_inputs()

    eager_out = eager(hidden, indices, weights)
    actual_out = actual(hidden, indices, weights)
    eager.limit = float("inf")
    unclamped_out = eager(hidden, indices, weights)

    torch.testing.assert_close(actual_out, eager_out, atol=1e-5, rtol=1e-5)
    assert not torch.allclose(eager_out, unclamped_out, atol=1e-4, rtol=1e-4), "swiglu_limit was not reached"
