# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""The restore pass must place packed FP8 weights where the placement says (#4964).

``_restore_checkpoint_buffers`` places tensors the main load never saw (packed
FP8 weights). #4964 was a falsy-ordinal bug: a resolver result of ``0`` made the
call site fall back to the CPU slot, so packed weights stayed on the host while
their scales reached the GPU. Placements now resolve to a ``torch.device`` (or
``None``) and contain no bare ordinals, so device index 0 behaves like index 1.
"""

from __future__ import annotations

import pytest
import torch
from safetensors.torch import save_file
from torch import nn

from gptqmodel.utils.model import _placement_target, _restore_checkpoint_buffers
from gptqmodel.weight_loader import Placement


def test_placement_target_is_always_a_device():
    assert _placement_target(Placement({"": "cuda:0"}), "a.weight") == torch.device("cuda", 0)
    assert _placement_target(Placement({"": torch.device("cuda", 1)}), "a.weight") == torch.device("cuda", 1)
    assert _placement_target(Placement({"": "cpu"}), "a.weight") == torch.device("cpu")
    # CPU offload stores on CPU: the restore writes the CPU slot.
    assert _placement_target(Placement({"": "cpu>cuda:0"}), "a.weight") == torch.device("cpu")


def test_disk_and_uncovered_names_resolve_to_none():
    assert _placement_target(Placement({"": "disk>cuda:0"}), "a.weight") is None
    assert _placement_target(Placement({"": "disk>cuda:0"}), "a.weight", include_disk=True) == "disk"
    assert _placement_target(Placement({"layers": "cuda:0"}), "a.weight") is None
    assert _placement_target(None, "a.weight") is None


def test_most_specific_rule_wins():
    placement = Placement({"": "cuda:0", "layers.0": "cuda:1", "layers.0.mlp": "cuda:2"})
    assert _placement_target(placement, "layers.0.mlp.down_proj.weight") == torch.device("cuda", 2)
    assert _placement_target(placement, "layers.0.self_attn.q_proj.weight") == torch.device("cuda", 1)
    assert _placement_target(placement, "embed_tokens.weight") == torch.device("cuda", 0)


class _Packed(nn.Module):
    """A module shaped like a packed FP8 projection: weight + scale."""

    def __init__(self):
        super().__init__()
        self.register_buffer("weight", torch.zeros(4, 4, dtype=torch.uint8))
        self.register_buffer("weight_scale_inv", torch.zeros(1, dtype=torch.float32))


def _restore(tmp_path, device: str) -> _Packed:
    model = _Packed()
    # The main load leaves the slot on CPU because packed FP8 weights are not in
    # the checkpoint it reads (#4509); the restore has to move it.
    assert model.weight.device.type == "cpu"
    checkpoint = tmp_path / "model.safetensors"
    save_file({"weight": torch.ones(4, 4, dtype=torch.uint8)}, checkpoint)
    _restore_checkpoint_buffers(
        model,
        str(checkpoint),
        {"weight": torch.uint8},
        exact_source_names={"weight"},
        placement=Placement({"": device}),
    )
    assert torch.equal(model.weight.cpu(), torch.ones(4, 4, dtype=torch.uint8))
    return model


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA target device")
def test_packed_weight_lands_on_the_first_gpu(tmp_path):
    """The #4964 regression: device index 0 must place the packed weight on the GPU."""

    assert _restore(tmp_path, "cuda:0").weight.device == torch.device("cuda:0")


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.device_count() < 2,
    reason="needs two visible CUDA devices",
)
def test_packed_weight_lands_on_the_second_gpu(tmp_path):
    assert _restore(tmp_path, "accel:1").weight.device == torch.device("cuda:1")
