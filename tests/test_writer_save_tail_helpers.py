# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""Pin the shared save-tail helpers to the per-site code they replaced."""

import os

import pytest

from gptqmodel.models.ports.runtime import GenerationConfig
from gptqmodel.models.writer import _remove_weight_files, _save_live_generation_config


class _Model:
    def __init__(self, generation_config, can_generate):
        self.generation_config = generation_config
        if can_generate is not None:
            self.can_generate = lambda: can_generate


@pytest.mark.parametrize("has_config", [True, False])
@pytest.mark.parametrize("can_generate", [None, True, False])  # None: attribute missing
@pytest.mark.parametrize("require_can_generate", [True, False])
def test_live_generation_config_keeps_both_guard_flavours(tmp_path, has_config, can_generate, require_can_generate):
    model = _Model(GenerationConfig(max_new_tokens=17) if has_config else None, can_generate)
    gc, cg = model.generation_config, getattr(model, "can_generate", None)
    if require_can_generate:  # former config-only export guard
        expected = bool(callable(cg) and cg() and gc is not None)
    else:  # former module-replacement / TT block-float guard
        expected = bool(gc is not None and (not callable(cg) or cg()))

    _save_live_generation_config(model, str(tmp_path), require_can_generate=require_can_generate)

    assert (tmp_path / "generation_config.json").exists() is expected


def test_remove_weight_files_keeps_expected_and_foreign_files(tmp_path):
    for name in (
        "model.safetensors", "model.safetensors.index.json",
        "model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors",
        "model-1-of-2.safetensors", "gptq_model-4bit-128g.safetensors", "config.json",
    ):
        (tmp_path / name).write_bytes(b"x")
    os.makedirs(tmp_path / "model-00003-of-00003.safetensors")  # directories are never removed

    _remove_weight_files(str(tmp_path), "model", keep=["model-00002-of-00002.safetensors"])
    assert sorted(os.listdir(tmp_path)) == [
        "config.json", "gptq_model-4bit-128g.safetensors", "model-00002-of-00002.safetensors",
        "model-00003-of-00003.safetensors", "model-1-of-2.safetensors",
    ]

    _remove_weight_files(str(tmp_path), "gptq_model-4bit-128g")
    assert "gptq_model-4bit-128g.safetensors" not in os.listdir(tmp_path)
