# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Declared ``replay_outer_kwargs`` observe what the removed per-definition pre-hooks did.

``EXPECTED`` records, per affected definition, the module the removed hook was
registered on and the kwargs it kept. Each case builds the vendored model on
``meta`` from its native-parity fixture and drives the base capture hooks.
"""

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from gptqmodel import OffloadConfig
from gptqmodel.models.auto import MODEL_MAP
from gptqmodel.models.base import outer_replay_key
from gptqmodel.models.ports.native.auto import CONFIG_MAPPING
from gptqmodel.utils.load_policy import PlacementConfig


NATIVE = Path(__file__).resolve().parent / "fixtures" / "ports" / "native_parity"
_LFM3 = ("attention_mask", "position_ids")
_DEEPSTACK = ("visual_pos_masks", "deepstack_visual_embeds")
EXPECTED = {
    "lfm3": ("model", _LFM3),
    "lfm3_vl": ("model.language_model", _LFM3),
    "cohere_compass": ("model.language_model", (*_LFM3, *_DEEPSTACK)),
    "gemma3": ("model.language_model", ("attention_mask",)),
    "qwen3_vl": ("model.language_model", _DEEPSTACK),
    "qwen3_vl_moe": ("model.language_model", _DEEPSTACK),
    "qwen3_5_moe": ("model.language_model", _DEEPSTACK),
    "exaone4_5": ("model.language_model", _DEEPSTACK),
    "glm_ocr": ("model.language_model", _DEEPSTACK),
    "qwen3_omni_moe": ("thinker.model.language_model", _DEEPSTACK),
}


def _config(model_type):
    payload = json.loads((NATIVE / f"{model_type}.json").read_text())["config"]
    if model_type == "qwen3_omni_moe":
        return CONFIG_MAPPING[model_type](thinker_config=payload, enable_audio_output=False)
    if model_type == "gemma3":
        vision = {"model_type": "siglip_vision_model", "hidden_size": 16, "intermediate_size": 32,
                  "num_hidden_layers": 1, "num_attention_heads": 2, "image_size": 28, "patch_size": 14}
        payload = {"model_type": "gemma3", "text_config": payload, "vision_config": vision, "mm_tokens_per_image": 4}
    return CONFIG_MAPPING[payload["model_type"]].from_dict(payload)


@pytest.mark.parametrize("model_type", sorted(EXPECTED))
def test_declared_outer_kwargs_hook_the_removed_hooks_module(model_type, monkeypatch):
    module_path, kwargs = EXPECTED[model_type]
    definition_cls = MODEL_MAP[model_type]
    with torch.device("meta"):
        model = definition_cls.loader.build(_config(model_type))
    definition = object.__new__(definition_cls)
    nn.Module.__init__(definition)
    definition.model = model
    # Only the outer hook is under test; side-module staging has its own test.
    definition.quantize_config = SimpleNamespace(placement=PlacementConfig(device="meta"), offload=OffloadConfig(enabled=True, path='/x'))
    definition.shell_module_materialize = lambda module, device, module_path=None, **_: module
    monkeypatch.setattr(definition_cls, "calibration_device_module_paths", lambda self: (), raising=False)
    monkeypatch.setattr(sys.modules[definition_cls.__module__], "offload_to_disk", lambda **_: None, raising=False)

    assert definition.replay_outer_kwargs == kwargs
    target = model.get_submodule(module_path)
    keys = {outer_replay_key(name) for name in kwargs}
    # Before any outer forward every declared kwarg is cached as `None`.
    assert definition.capture_first_layer_input_kwargs((), {}, "meta", {}) == dict.fromkeys(keys)

    before = dict(target._forward_pre_hooks)
    definition.pre_quantize_generate_hook_start()
    try:
        added = [hook for key, hook in target._forward_pre_hooks.items() if key not in before]
        assert len(added) == 1
        added[0](target, (), {**{name: torch.zeros(4, 1, 5) for name in kwargs}, "other": torch.ones(1)})
        cached = definition.capture_first_layer_input_kwargs((), {}, "meta", {})
    finally:
        definition.pre_quantize_generate_hook_end()

    assert set(cached) == keys
    for name in kwargs:
        # Cohere caches its 3-D multimodal position ids batch-first.
        batch_first = model_type == "cohere_compass" and name == "position_ids"
        assert cached[outer_replay_key(name)].device.type == "meta"
        assert cached[outer_replay_key(name)].shape == ((1, 4, 5) if batch_first else (4, 1, 5))
    assert dict(target._forward_pre_hooks) == before
    assert not {"_outer_replay_inputs", "_outer_replay_handle"} & set(definition.__dict__)
