# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Declared calibration side modules stage what the per-definition hooks did.

``calibration_device_modules`` (or ``calibration_device_module_paths()``)
replaced a hand-written ``pre_quantize_generate_hook_start``/``_end`` pair in
each definition below. Every case builds the real vendored model on ``meta``
from its native-parity fixture and drives both hooks. ``EXPECTED`` is the
release order the removed hooks used, recorded from them before the change.
The start hook materializes the same modules in the same order, except
Qwen2-VL/Qwen2.5-VL, whose removed start hook materialized ``visual`` first.
Disk offload keeps naming each module relative to its immediate parent.
"""

from __future__ import annotations

import json
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from gptqmodel.models import base as base_module
from gptqmodel.models._const import CPU, DEVICE
from gptqmodel.models.auto import MODEL_MAP
from gptqmodel.models.base import BaseQModel
from gptqmodel.models.ports.native.auto import CONFIG_MAPPING
from gptqmodel.utils.offload import _resolve_offload_module_name
from gptqmodel.utils.structure import _get_qualified_name


PORTS = Path(__file__).resolve().parent / "fixtures" / "ports"
NATIVE = PORTS / "native_parity"

_LM = "model.language_model"
_QWEN_VL = (f"{_LM}.embed_tokens", f"{_LM}.rotary_emb", "model.visual")
EXPECTED = {
    "cohere_compass": (f"{_LM}.embed_tokens", f"{_LM}.norm", f"{_LM}.rotary_emb", "model.visual"),
    "deepseek_ocr2": (
        f"{_LM}.embed_tokens", f"{_LM}.norm", f"{_LM}.rotary_emb", "model.vision_tower", "model.multi_modal_projector",
    ),
    "deepseek_vl": (f"{_LM}.embed_tokens", f"{_LM}.norm", f"{_LM}.rotary_emb", "model.vision_model", "model.aligner"),
    "exaone4_5": _QWEN_VL,
    "gemma3": (
        f"{_LM}.embed_tokens", f"{_LM}.rotary_emb", f"{_LM}.norm", "model.vision_tower", "model.multi_modal_projector",
    ),
    "glm_ocr": _QWEN_VL,
    "internvl": (
        f"{_LM}.embed_tokens", f"{_LM}.norm", f"{_LM}.rotary_emb", "model.vision_tower", "model.multi_modal_projector",
    ),
    "lfm2_vl": (
        f"{_LM}.embed_tokens", f"{_LM}.rotary_emb", f"{_LM}.embedding_norm", "model.vision_tower",
        "model.multi_modal_projector",
    ),
    "lfm3_vl": (
        f"{_LM}.embed_tokens", f"{_LM}.rotary_emb", f"{_LM}.embedding_norm", "model.vision_tower",
        "model.multi_modal_projector",
    ),
    "llava": (
        f"{_LM}.embed_tokens", f"{_LM}.norm", f"{_LM}.rotary_emb", "model.vision_tower", "model.multi_modal_projector",
    ),
    "ovis2": (f"{_LM}.embed_tokens", f"{_LM}.rotary_emb", "model.vision_tower", "model.visual_embeddings_table"),
    "qwen2_5_vl": _QWEN_VL,
    "qwen2_5_vl_text": (),
    "qwen2_audio": (
        "model.audio_tower", "model.multi_modal_projector", f"{_LM}.embed_tokens", f"{_LM}.rotary_emb",
    ),
    "qwen2_vl": _QWEN_VL,
    "qwen2_vl_text": (),
    "qwen3_5_moe": _QWEN_VL,
    "qwen3_vl": _QWEN_VL,
    "qwen3_vl_moe": _QWEN_VL,
    "smolvlm": (
        "model.text_model.embed_tokens", "model.text_model.norm", "model.text_model.rotary_emb",
        "model.vision_model", "model.connector",
    ),
    "unlimited_ocr": (
        "model.vision_tower", "model.multi_modal_projector", f"{_LM}.embed_tokens", f"{_LM}.norm",
        f"{_LM}.rotary_emb",
    ),
}

# Model-specific work around the shared staging, covered by each family's own tests.
_EXTRAS = (
    "_start_outer_input_capture", "_stop_outer_input_capture",
    "_start_deepstack_input_capture", "_stop_deepstack_input_capture",
    "_start_replay_mask_capture", "_stop_replay_mask_capture",
    "_move_direct_parameters", "_restore_vision_position_ids",
)


def _config_dict(model_type):
    if model_type == "gemma3":
        # The composite tiny config tests/test_native_definition_loading_0.py builds.
        return {
            "model_type": "gemma3",
            "text_config": json.loads((NATIVE / "gemma3.json").read_text())["config"],
            "vision_config": {
                "model_type": "siglip_vision_model", "hidden_size": 16, "intermediate_size": 32,
                "num_hidden_layers": 1, "num_attention_heads": 2, "image_size": 28, "patch_size": 14,
            },
            "mm_tokens_per_image": 4,
        }
    if model_type == "qwen2_vl_text":
        return json.loads((PORTS / "qwen2_vl" / "released_text_config.json").read_text())
    if model_type == "qwen2_5_vl_text":
        return json.loads((PORTS / "qwen2_5_vl" / "fixtures" / "published_headless_config.json").read_text())
    return json.loads((NATIVE / f"{model_type}.json").read_text())["config"]


def _definition(model_type, offload_to_disk):
    definition_cls = MODEL_MAP[model_type]
    payload = _config_dict(model_type)
    config = CONFIG_MAPPING[payload.get("model_type", model_type)].from_dict(payload)
    with torch.device("meta"):
        model = definition_cls.loader.from_config(config)

    definition = object.__new__(definition_cls)
    nn.Module.__init__(definition)
    definition.model = model
    definition.model_local_path = ""
    definition.quantize_config = SimpleNamespace(
        device=DEVICE.CUDA,
        offload_to_disk=offload_to_disk,
        offload_to_disk_path="/offload",
    )
    definition._checkpoint_source_lock = threading.RLock()
    definition.checkpoint_source = None
    for name in _EXTRAS:
        if hasattr(definition, name):
            setattr(definition, name, lambda *args, **kwargs: None)
    return definition


@pytest.mark.parametrize("offload_to_disk", [False, True], ids=["cpu", "disk"])
@pytest.mark.parametrize("model_type", sorted(EXPECTED))
def test_declared_side_modules_stage_and_release_the_replaced_hook_modules(
    model_type, offload_to_disk, monkeypatch
):
    definition = _definition(model_type, offload_to_disk)
    root = definition.model
    calls = []

    def materialize(self, target_submodule, device, module_path=None, **kwargs):
        calls.append(("materialize", module_path, target_submodule, device))
        return target_submodule

    def offload(model, module, disk_path):
        calls.append(("offload", _get_qualified_name(root, module), model, module, disk_path))

    def move(module, device):
        calls.append(("move_to", _get_qualified_name(root, module), device))
        return module

    monkeypatch.setattr(BaseQModel, "shell_module_materialize", materialize)
    monkeypatch.setattr(base_module, "offload_to_disk", offload)
    monkeypatch.setattr(base_module, "move_to", move)

    definition.pre_quantize_generate_hook_start()
    definition.pre_quantize_generate_hook_end()

    expected = EXPECTED[model_type]
    started = [call for call in calls if call[0] == "materialize"]
    released = [call for call in calls if call[0] != "materialize"]

    assert [path for _, path, _, _ in started] == list(expected)
    for _, path, module, device in started:
        # The path handed to CheckpointSource is the module's own qualified name, so
        # checkpoint resolution matches the removed path-less calls.
        assert module is root.get_submodule(path)
        assert _get_qualified_name(root, module) == path
        assert device is DEVICE.CUDA

    assert [call[1] for call in released] == list(expected)
    for call in released:
        if offload_to_disk:
            _, path, parent, module, disk_path = call
            parent_path, _, name = path.rpartition(".")
            assert parent is root.get_submodule(parent_path)
            assert _resolve_offload_module_name(parent, module, None) == name
            assert disk_path == "/offload"
        else:
            assert call[0] == "move_to" and call[2] == CPU
