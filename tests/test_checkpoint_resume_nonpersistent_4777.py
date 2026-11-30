# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""Regression tests for #4777.

Resuming a QQQ quantization rebuilds finished modules on ``meta`` and fills
them from the checkpoint artifact. The artifact is ``state_dict()``, which
excludes non-persistent buffers, so ``QQQLinear``'s split-K ``workspace``
stayed on ``meta`` with no stored value and every QQQ resume failed with
    ValueError: workspace is on the meta device, we need a `value` to put in on cpu.
Resume now loads the artifact with ``load_state_dict(assign=True)`` (file-backed
views) and materializes non-persistent meta buffers, which are runtime scratch,
never checkpoint state.
"""

from pathlib import Path

import torch
from safetensors.torch import save_file
from torch import nn

from gptqmodel.nn_modules.qlinear.qqq import QQQTorchLinear
from gptqmodel.utils.offload import _materialize_meta_nonpersistent_buffers, is_meta_module
from gptqmodel.weight_loader import safe_open


IN_FEATURES = 128
OUT_FEATURES = 128
GROUP_SIZE = 128


def _kernel_kwargs() -> dict:
    return {
        "bits": 4,
        "group_size": GROUP_SIZE,
        "desc_act": False,
        "sym": True,
        "in_features": IN_FEATURES,
        "out_features": OUT_FEATURES,
        "bias": True,
        "register_buffers": True,
    }


def _seeded_source() -> QQQTorchLinear:
    """A packed QQQ module with finite scales and codes (``__init__`` empties)."""

    torch.manual_seed(4777)
    module = QQQTorchLinear(**_kernel_kwargs())
    module.B.copy_(torch.randint(0, 2**31 - 1, module.B.shape, dtype=torch.int32))
    module.s_channel.copy_(torch.rand(module.s_channel.shape) * 0.02 + 0.001)
    module.s_group.copy_((torch.rand(module.s_group.shape) * 0.02 + 0.001).half())
    module.bias.copy_(torch.randn(module.bias.shape) * 0.01)
    return module


def _write_resume_bundle(source: nn.Module, directory: Path) -> Path:
    """Write the checkpoint artifact a quantization checkpoint captures."""

    directory.mkdir(parents=True, exist_ok=True)
    save_file(source.state_dict(), str(directory / "module.safetensors"))
    return directory


def _meta_restore(directory: Path) -> QQQTorchLinear:
    """Rebuild the module the way ``restore_packed_module`` + resume do."""

    with torch.device("meta"):
        module = QQQTorchLinear(**_kernel_kwargs())
    assert module.workspace.is_meta
    assert "workspace" not in module.state_dict()

    # QuantizationCheckpointAdapter.restore: artifact views, then scratch buffers.
    with safe_open(str(directory / "module.safetensors")) as tensors:
        module.load_state_dict({key: tensors.get_tensor(key) for key in tensors.keys()}, assign=True)
    _materialize_meta_nonpersistent_buffers(module)
    return module


def test_resume_materializes_the_nonpersistent_workspace(tmp_path):
    source = _seeded_source()
    directory = _write_resume_bundle(source, tmp_path / "proj")

    module = _meta_restore(directory)

    # Used to raise `ValueError: workspace is on the meta device ...`.
    assert not module.workspace.is_meta
    assert module.workspace.shape == source.workspace.shape
    assert module.workspace.dtype is torch.int32
    assert torch.equal(module.workspace, torch.zeros_like(module.workspace))


def test_resumed_module_materializes_and_runs(tmp_path):
    source = _seeded_source()
    directory = _write_resume_bundle(source, tmp_path / "proj")

    class _Tree(nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = _meta_restore(directory)

    tree = _Tree()
    assert not is_meta_module(tree.proj)

    x = torch.randn(2, 3, IN_FEATURES, dtype=torch.float16)
    with torch.inference_mode():
        restored = tree.proj(x)
        expected = source(x)

    assert restored.shape == (2, 3, OUT_FEATURES)
    assert torch.equal(restored, expected)


def test_persistent_buffers_come_from_the_artifact(tmp_path):
    """Only non-persistent scratch is allocated; real state comes from the artifact."""

    source = _seeded_source()
    directory = _write_resume_bundle(source, tmp_path / "proj")

    module = _meta_restore(directory)
    # Never replaced by zeros: the packed weight is the artifact's.
    assert not torch.equal(module.B, torch.zeros_like(module.B))
    assert torch.equal(module.B, source.B)
    assert torch.equal(module.s_channel, source.s_channel)
    assert torch.equal(module.s_group, source.s_group)
