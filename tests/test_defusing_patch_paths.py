# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Defusing runtime patches match package-owned port class paths."""

import importlib

import pytest

from gptqmodel_torch.defusing.modeling import model_patches
from gptqmodel_torch.defusing.modeling.model_patches import (
    _LEGACY_GLM_OCR_TEXT_MLP,
    _LEGACY_PHI4_MLP,
    _STANDARD_SPLIT_GATE_UP_CLASSES,
    _normalize_class_path,
    _patch_modules_by_class,
    patch_glm_ocr_runtime,
    patch_jetmoe_runtime,
    patch_phi4_multimodal_runtime,
    patch_qwen3_omni_text_runtime,
)


NATIVE = "gptqmodel.models.ports."
GLM = NATIVE + "native.glm.modeling_glm"
PHI3 = NATIVE + "native.phi3.modeling_phi3"
PHI4_AUDIO = NATIVE + "native.phi4_multimodal.audio_encoder"
LEGACY_PHI4 = "transformers.models.phi4_multimodal.modeling_phi4_multimodal"
LEGACY_GLM_OCR = "transformers.models.glm_ocr.modeling_glm_ocr"
LEGACY_JETMOE = "transformers.models.jetmoe.modeling_jetmoe"


def _resolve(class_path: str):
    module_name, class_name = class_path.rsplit(".", 1)
    return getattr(importlib.import_module(module_name), class_name)


def _module_class(module: str, name: str):
    return type(name, (), {"__module__": module})


class _Model:
    def __init__(self, modules):
        self._modules = modules

    def named_modules(self):
        return list(self._modules)


def test_split_gate_up_registry_uses_package_class_paths():
    assert _STANDARD_SPLIT_GATE_UP_CLASSES
    for class_path in _STANDARD_SPLIT_GATE_UP_CLASSES:
        assert class_path.startswith(NATIVE), class_path
        assert _resolve(class_path) is not None


@pytest.mark.parametrize(
    "class_path",
    [
        NATIVE + "jetmoe.JetMoeExpertLinear",
        NATIVE + "native.dbrx.modeling_dbrx.DbrxExperts",
        NATIVE + "native.longcat_flash.modeling_longcat_flash.LongcatFlashExperts",
    ],
)
def test_package_class_paths_resolve(class_path):
    assert _resolve(class_path) is not None


def test_normalize_class_path_maps_framework_paths_to_package():
    assert _normalize_class_path(
        "transformers.models.glm.modeling_glm.GlmMLP"
    ) == NATIVE + "native.glm.modeling_glm.GlmMLP"
    package_path = NATIVE + "native.glm.modeling_glm.GlmMLP"
    assert _normalize_class_path(package_path) == package_path


@pytest.mark.parametrize(
    ("legacy_path", "package_path"),
    [
        (
            _LEGACY_GLM_OCR_TEXT_MLP,
            NATIVE + "native.glm_ocr.modeling_glm_ocr.GlmOcrTextMLP",
        ),
        (
            _LEGACY_PHI4_MLP,
            NATIVE + "native.phi4_multimodal.modeling_phi4_multimodal.Phi4MultimodalMLP",
        ),
        (
            LEGACY_PHI4 + ".Phi4MultimodalAudioMLP",
            PHI4_AUDIO + ".Phi4MultimodalAudioMLP",
        ),
        (
            LEGACY_JETMOE + ".JetMoeParallelExperts",
            NATIVE + "jetmoe.JetMoeExpertLinear",
        ),
    ],
)
def test_legacy_paths_normalize_to_package_namespace(legacy_path, package_path):
    assert _normalize_class_path(legacy_path) == package_path


def test_patch_modules_matches_package_and_legacy_paths():
    package_mlp = _module_class(GLM, "GlmMLP")
    legacy_mlp = _module_class("transformers.models.glm.modeling_glm", "GlmMLP")
    other = _module_class(NATIVE + "native.other.modeling_other", "OtherMLP")
    model = _Model(
        [
            ("layer.package", package_mlp()),
            ("layer.legacy", legacy_mlp()),
            ("layer.other", other()),
        ]
    )
    seen = []

    def patcher(module):
        seen.append(type(module).__name__)
        return True

    applied = _patch_modules_by_class(
        model, {"transformers.models.glm.modeling_glm.GlmMLP": patcher}
    )
    assert applied == ["layer.package", "layer.legacy"]
    assert len(seen) == 2


def test_glm_ocr_patch_only_targets_legacy_text_mlp(monkeypatch):
    calls = []

    def fake_patch(module, variant="standard"):
        calls.append((type(module).__module__, type(module).__name__, variant))
        return True

    monkeypatch.setattr(model_patches, "patch_split_gate_up_mlp", fake_patch)
    legacy_glm_ocr = _module_class(LEGACY_GLM_OCR, "GlmOcrTextMLP")
    package_glm4v = _module_class(
        NATIVE + "native.glm4v.modeling_glm4v", "Glm4vTextMLP"
    )
    model = _Model([("legacy", legacy_glm_ocr()), ("package", package_glm4v())])

    assert patch_glm_ocr_runtime(model) == ["legacy"]
    assert calls == [(LEGACY_GLM_OCR, "GlmOcrTextMLP", "standard")]


def test_phi4_patch_splits_audio_but_keeps_package_text_mlp_fused(monkeypatch):
    calls = []

    def fake_patch(module, variant="standard"):
        calls.append((type(module).__module__, type(module).__name__, variant))
        return True

    monkeypatch.setattr(model_patches, "patch_split_gate_up_mlp", fake_patch)
    package_text = _module_class(PHI3, "Phi3MLP")
    package_audio = _module_class(PHI4_AUDIO, "Phi4MultimodalAudioMLP")
    legacy_text = _module_class(LEGACY_PHI4, "Phi4MultimodalMLP")
    legacy_audio = _module_class(LEGACY_PHI4, "Phi4MultimodalAudioMLP")
    model = _Model(
        [
            ("text", package_text()),
            ("audio", package_audio()),
            ("legacy_text", legacy_text()),
            ("legacy_audio", legacy_audio()),
        ]
    )

    assert patch_phi4_multimodal_runtime(model) == [
        "audio",
        "legacy_text",
        "legacy_audio",
    ]
    assert calls == [
        (PHI4_AUDIO, "Phi4MultimodalAudioMLP", "phi4_audio"),
        (LEGACY_PHI4, "Phi4MultimodalMLP", "standard"),
        (LEGACY_PHI4, "Phi4MultimodalAudioMLP", "phi4_audio"),
    ]


def test_jetmoe_patch_accepts_package_and_legacy_expert_paths(monkeypatch):
    calls = []

    def fake_patch(module):
        calls.append((type(module).__module__, type(module).__name__))
        return True

    monkeypatch.setattr(model_patches, "patch_parallel_experts", fake_patch)
    package = _module_class(NATIVE + "jetmoe", "JetMoeExpertLinear")
    legacy = _module_class(LEGACY_JETMOE, "JetMoeParallelExperts")
    model = _Model([("package", package()), ("legacy", legacy())])

    assert patch_jetmoe_runtime(model) == ["package", "legacy"]
    assert calls == [
        (NATIVE + "jetmoe", "JetMoeExpertLinear"),
        (LEGACY_JETMOE, "JetMoeParallelExperts"),
    ]


@pytest.mark.parametrize(
    "module",
    [
        NATIVE + "native.qwen3_omni_moe.modeling_qwen3_omni_moe",
        "transformers.models.qwen3_omni_moe.modeling_qwen3_omni_moe",
    ],
)
def test_qwen3_omni_text_runtime_matches_package_and_legacy_modules(module):
    def generate(self, *args, return_audio=None, **kwargs):
        return return_audio, kwargs

    model_cls = type(
        "Qwen3OmniMoeForConditionalGeneration",
        (),
        {
            "__module__": module,
            "generate": generate,
            "thinker": lambda self, *args, **kwargs: ("thinker", args, kwargs),
        },
    )
    model = model_cls()

    assert patch_qwen3_omni_text_runtime(model) == ["generate", "forward"]
    assert model.generate() == (False, {})
    assert model.forward(1, flag=True) == ("thinker", (1,), {"flag": True})


def test_qwen3_omni_text_runtime_ignores_other_modules():
    model_cls = type(
        "Other",
        (),
        {"__module__": NATIVE + "native.other.modeling_other"},
    )
    assert patch_qwen3_omni_text_runtime(model_cls()) == []
