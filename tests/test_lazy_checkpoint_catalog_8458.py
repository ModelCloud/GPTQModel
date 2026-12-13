# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file

import gptqmodel.weight_loader.source as source_module
from gptqmodel.weight_loader.source import CheckpointSource


@pytest.mark.parametrize("guard", ["inventory", "reader"])
def test_module_reads_reuse_checkpoint_catalog(tmp_path, monkeypatch, guard):
    state = {
        "released.layer.weight": torch.arange(16).reshape(4, 4),
        "released.layer.extra.bias": torch.arange(2),
        "released.layer10.weight": torch.arange(4) + 50,
    }
    save_file(state, tmp_path / "model.safetensors")
    model = torch.nn.Module()
    model.layer = torch.nn.Linear(4, 4, bias=False, device="meta")
    source = CheckpointSource.from_checkpoint(
        model_local_path=str(tmp_path), config=SimpleNamespace(),
        checkpoint_aliases=((r"^layer(?=\.|$)", "released.layer"),),
    )

    scans = []
    opens = []

    class CountedMap(dict):
        def __iter__(self):
            scans.append("keys")
            return super().__iter__()

        def items(self):
            scans.append("items")
            return super().items()

    original = source_module.safe_open

    def track_open(*args, **kwargs):
        opens.append(args[0])
        return original(*args, **kwargs)

    source.session.weight_map = CountedMap(source.session.weight_map)
    monkeypatch.setattr(source_module, "safe_open", track_open)
    for recurse in (False, True, False):
        tensors = source.checkpoint_tensors_for_submodule(
            target_model=model, target_submodule=model.layer, module_path="layer", recurse=recurse,
        )
        assert set(tensors) == ({"weight", "extra.bias"} if recurse else {"weight"})
        for name, value in tensors.items():
            assert torch.equal(value, state[f"released.layer.{name}"])
    assert not (scans if guard == "inventory" else opens)
