# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Declared calibration side modules stage what the per-definition hooks did.

``calibration_device_modules`` (or ``calibration_device_module_paths()``)
replaced a hand-written ``pre_quantize_generate_hook_start``/``_end`` pair in
each definition below. Every case builds the real vendored model on ``meta``
from its native-parity fixture and drives both hooks. ``EXPECTED`` keeps the
release order recorded from the removed hooks, with module paths in the
canonical runtime vocabulary. The start hook materializes the same modules in
the same order, except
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

from gptqmodel import OffloadConfig
from gptqmodel.models import base as base_module
from gptqmodel.models._const import CPU, DEVICE
from gptqmodel.models.auto import MODEL_MAP
from gptqmodel.models.base import BaseQModel
from gptqmodel.models.ports.native.auto import CONFIG_MAPPING
from gptqmodel.utils.load_policy import PlacementConfig
from gptqmodel.utils.model import get_module_name


PORTS = Path(__file__).resolve().parent / "fixtures" / "ports"
NATIVE = PORTS / "native_parity"

_LM = "model.language_model"
_QWEN_VL = (f"{_LM}.token_embedding", f"{_LM}.rotary_emb", "model.visual")
EXPECTED = {
    "cohere_compass": (f"{_LM}.token_embedding", f"{_LM}.norm", f"{_LM}.rotary_emb", "model.visual"),
    "deepseek_ocr2": (
        f"{_LM}.token_embedding", f"{_LM}.norm", f"{_LM}.rotary_emb", "model.vision_tower", "model.multi_modal_projector",
    ),
    "deepseek_vl": (f"{_LM}.token_embedding", f"{_LM}.norm", f"{_LM}.rotary_emb", "model.vision_model", "model.aligner"),
    "exaone4_5": _QWEN_VL,
    "gemma3": (
        f"{_LM}.token_embedding", f"{_LM}.rotary_emb", f"{_LM}.norm", "model.vision_tower", "model.multi_modal_projector",
    ),
    "glm_ocr": _QWEN_VL,
    "internvl": (
        f"{_LM}.token_embedding", f"{_LM}.norm", f"{_LM}.rotary_emb", "model.vision_tower", "model.multi_modal_projector",
    ),
    "lfm2_vl": (
        f"{_LM}.token_embedding", f"{_LM}.rotary_emb", f"{_LM}.embedding_norm", "model.vision_tower",
        "model.multi_modal_projector",
    ),
    "lfm3_vl": (
        f"{_LM}.token_embedding", f"{_LM}.rotary_emb", f"{_LM}.embedding_norm", "model.vision_tower",
        "model.multi_modal_projector",
    ),
    "llava": (
        f"{_LM}.token_embedding", f"{_LM}.norm", f"{_LM}.rotary_emb", "model.vision_tower", "model.multi_modal_projector",
    ),
    "ovis2": (f"{_LM}.token_embedding", f"{_LM}.rotary_emb", "model.vision_tower", "model.visual_embeddings_table"),
    "qwen2_5_vl": _QWEN_VL,
    "qwen2_5_vl_text": (),
    "qwen2_audio": (
        "model.audio_tower", "model.multi_modal_projector", f"{_LM}.token_embedding", f"{_LM}.rotary_emb",
    ),
    "qwen2_vl": _QWEN_VL,
    "qwen2_vl_text": (),
    "qwen3_5_moe": _QWEN_VL,
    "qwen3_vl": _QWEN_VL,
    "qwen3_vl_moe": _QWEN_VL,
    "smolvlm": (
        "model.text_model.token_embedding", "model.text_model.norm", "model.text_model.rotary_emb",
        "model.vision_model", "model.connector",
    ),
    "unlimited_ocr": (
        "model.vision_tower", "model.multi_modal_projector", f"{_LM}.token_embedding", f"{_LM}.norm",
        f"{_LM}.rotary_emb",
    ),
}

# Model-specific work around the shared staging, covered by each family's own tests.
_EXTRAS = (
    "_start_outer_replay_capture", "_stop_outer_replay_capture",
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
        model = definition_cls.loader.build(config)

    definition = object.__new__(definition_cls)
    nn.Module.__init__(definition)
    definition.model = model
    definition.model_local_path = ""
    definition.quantize_config = SimpleNamespace(
        placement=PlacementConfig(device=DEVICE.CUDA),
        offload=OffloadConfig(enabled=offload_to_disk, path='/offload'),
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
        calls.append(("offload", get_module_name(root, module, allow_root=False), model, module, disk_path))

    def move(module, device):
        calls.append(("move_to", get_module_name(root, module, allow_root=False), device))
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
        assert get_module_name(root, module, allow_root=False) == path
        assert device is DEVICE.CUDA

    assert [call[1] for call in released] == list(expected)
    for call in released:
        if offload_to_disk:
            _, path, parent, module, disk_path = call
            parent_path, _, name = path.rpartition(".")
            assert parent is root.get_submodule(parent_path)
            assert get_module_name(parent, module, unwrap_named=True) == name
            assert disk_path == "/offload"
        else:
            assert call[0] == "move_to" and call[2] == CPU


class _CaptureReturned(Exception):
    """Stops `quantize()` once the input-capture window has closed."""


def _tiny_tied_lfm2_vl_checkpoint(path):
    from tokenizers import Tokenizer, models, pre_tokenizers, trainers

    from gptqmodel.models.ports.runtime import TokenizersBackend

    config = CONFIG_MAPPING["lfm2_vl"].from_dict(_config_dict("lfm2_vl"))
    # The fixture ties the head to `model.language_model.token_embedding`, which
    # the side-module release offloads relative to `model.language_model`.
    assert config.tie_word_embeddings and config.text_config.tie_word_embeddings
    torch.manual_seed(0)
    MODEL_MAP["lfm2_vl"].loader.build(config).save(path)

    tokenizer = Tokenizer(models.WordLevel(unk_token="<unk>"))
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer.train_from_iterator(
        ["the quick brown fox jumps", "lorem ipsum dolor sit amet"],
        trainers.WordLevelTrainer(special_tokens=["<s>", "</s>", "<unk>", "<pad>"], vocab_size=64),
    )
    TokenizersBackend(
        tokenizer_object=tokenizer, pad_token="<pad>", bos_token="<s>", eos_token="</s>",
    ).save(path)
    (Path(path) / "preprocessor_config.json").write_text(json.dumps({
        "image_processor_type": "Lfm2VlImageProcessorFast",
        "processor_class": "Lfm2VlProcessor",
    }))
    (Path(path) / "processor_config.json").write_text(json.dumps({"processor_class": "Lfm2VlProcessor"}))


def test_disk_release_keeps_a_tied_head_on_the_released_embedding(tmp_path, monkeypatch):
    """Closing the capture window must leave a tied `lm_head` tied (and released).

    The disk release file-backs `model.language_model.token_embedding` relative to
    `model.language_model`, so the root-level `lm_head` that the materialization
    tied to the embedding kept the old accelerator tensor: the tie broke and a
    vocab x hidden copy stayed on the quantization device through layer 0.
    """

    from gptqmodel import GPTQModel, PlacementConfig, QuantizeConfig
    from gptqmodel.looper.stage_inputs_capture import StageInputsCapture
    from gptqmodel.quantization.config import CalibrationConfig
    from gptqmodel.weight_loader.filebacked import FILE_BACKED_ATTR

    checkpoint = tmp_path / "checkpoint"
    _tiny_tied_lfm2_vl_checkpoint(checkpoint)
    qmodel = GPTQModel.load(
        str(checkpoint),
        quantization=QuantizeConfig(bits=4, group_size=32, offload=OffloadConfig(path=str(tmp_path / 'offload'))),
        placement=PlacementConfig(device="cpu"),
    )
    assert qmodel.quantize_config.offload.enabled and qmodel.checkpoint_source is not None

    token_embedding = qmodel.model.get_input_embeddings()
    released = {}
    real_cache_inputs = StageInputsCapture.cache_inputs

    def cache_inputs(self, *args, **kwargs):
        real_cache_inputs(self, *args, **kwargs)
        released["embed_weight"] = token_embedding.weight
        released["head_weight"] = qmodel.model.lm_head.weight
        released["embed_backing"] = getattr(token_embedding, FILE_BACKED_ATTR, None)
        raise _CaptureReturned

    monkeypatch.setattr(StageInputsCapture, "cache_inputs", cache_inputs)
    calibration = [
        {"input_ids": torch.randint(4, 60, (1, 16)), "attention_mask": torch.ones(1, 16, dtype=torch.long)}
    ]
    with pytest.raises(_CaptureReturned):
        qmodel.quantize(CalibrationConfig(dataset=calibration, batch_size=1, min_length=1))

    # The release really file-backed the embedding (the transition under test).
    assert released["embed_backing"] is not None
    assert released["head_weight"] is released["embed_weight"], (
        "the tied lm_head kept its pre-release tensor"
    )
