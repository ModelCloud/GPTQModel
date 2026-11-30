# SPDX-FileCopyrightText: 2024-2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""GPT-QModel never loads pickle weights: a pickle-only source is refused, a pickle
file next to safetensors weights is ignored (never unpickled)."""

import json

import pytest
import torch
from safetensors.torch import save_file

from gptqmodel.utils.artifact_security import UnsafeModelArtifactError, validate_tensor_files
from gptqmodel.weight_loader import UnsafeCheckpointError
from gptqmodel.weight_loader.session import CheckpointSession
from gptqmodel.weight_loader.source import CheckpointSource


def _no_unpickling(monkeypatch):
    monkeypatch.setattr(torch, "load", lambda *a, **k: pytest.fail("a pickle file was unpickled"))


@pytest.mark.parametrize("name", ["pytorch_model.bin", "model.pt", "weights.pth", "model.ckpt"])
def test_pickle_only_checkpoint_is_refused_at_the_trust_boundary(tmp_path, monkeypatch, name):
    torch.save({"w": torch.ones(2)}, tmp_path / name)
    _no_unpickling(monkeypatch)
    with pytest.raises(UnsafeModelArtifactError, match="convert the checkpoint to safetensors first"):
        validate_tensor_files(tmp_path)


def test_pickle_shard_index_without_safetensors_is_refused(tmp_path, monkeypatch):
    torch.save({"w": torch.ones(2)}, tmp_path / "pytorch_model-00001-of-00001.bin")
    (tmp_path / "pytorch_model.bin.index.json").write_text(
        json.dumps({"weight_map": {"w": "pytorch_model-00001-of-00001.bin"}})
    )
    _no_unpickling(monkeypatch)
    with pytest.raises(UnsafeModelArtifactError, match="pickle"):
        validate_tensor_files(tmp_path)


def test_pickle_next_to_safetensors_is_ignored_not_read(tmp_path, monkeypatch):
    save_file({"w": torch.ones(2)}, str(tmp_path / "model.safetensors"))
    torch.save({"w": torch.zeros(2)}, tmp_path / "pytorch_model.bin")
    _no_unpickling(monkeypatch)
    validate_tensor_files(tmp_path)  # does not raise; the safetensors file is the source


def test_lazy_turtle_refuses_a_pickle_only_source(tmp_path, monkeypatch):
    torch.save({"w": torch.ones(2)}, tmp_path / "pytorch_model.bin")
    _no_unpickling(monkeypatch)
    with pytest.raises(UnsafeCheckpointError, match="convert the checkpoint to safetensors first"):
        CheckpointSource(session=CheckpointSession(str(tmp_path)), config=None, model_init_kwargs={})
