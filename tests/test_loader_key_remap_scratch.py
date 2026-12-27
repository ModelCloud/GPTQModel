# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Loader key-remap scratch must stay out of a checkpoint directory.

A legacy-layout checkpoint takes the copy fallback in
``gptqmodel.utils.model._remap_safetensors_checkpoint_keys``: it writes a
header-converted copy of every shard. That copy used to be created next to the
checkpoint, so a load killed before its cleanup left a zero-byte
``gptqmodel-key-remap-*.safetensors`` in the saved checkpoint directory -- the
directory users upload to the Hub. The scratch now lives under the caller's
offload directory or the package cache root, so an abnormal exit cannot pollute
the checkpoint.
"""

import os
import subprocess
import sys
from pathlib import Path

import torch
from safetensors.torch import save_file
from torch import nn

import gptqmodel.utils.model as gm
from gptqmodel.utils.model import load_checkpoint_in_model_then_tie_weights
from gptqmodel.weight_loader import Placement


REPO_ROOT = Path(__file__).resolve().parents[1]
SCRATCH_PREFIX = "gptqmodel-key-remap-"


class _Tiny(nn.Module):
    def __init__(self):
        super().__init__()
        self.block = nn.Linear(4, 4)

    def tie_weights(self):
        pass


def _write_legacy_checkpoint(directory: Path) -> Path:
    directory.mkdir()
    save_file(
        {
            "upstream_block.weight": torch.arange(16, dtype=torch.float32).reshape(4, 4),
            "upstream_block.bias": torch.arange(4, dtype=torch.float32),
        },
        directory / "model.safetensors",
    )
    return directory / "model.safetensors"


def _load_legacy(checkpoint: Path, offload_dir: Path) -> None:
    load_checkpoint_in_model_then_tie_weights(
        _Tiny(),
        checkpoint=str(checkpoint),
        dtype=torch.float32,
        # A `disk>` target takes the copy fallback instead of the lazy
        # per-tensor reader, which is the path that writes key-remap scratch.
        placement=Placement({"": "disk>cpu"}),
        offload_dir=str(offload_dir),
        key_converter=lambda name: name.removeprefix("upstream_"),
    )


def _checkpoint_entries(directory: Path) -> list[str]:
    return sorted(path.name for path in directory.iterdir())


def test_key_remap_scratch_is_not_created_in_the_checkpoint_directory(tmp_path, monkeypatch):
    checkpoint = _write_legacy_checkpoint(tmp_path / "checkpoint")
    scratch_dirs = []
    original = gm.tempfile.mkstemp

    def recording_mkstemp(*args, **kwargs):
        descriptor, path = original(*args, **kwargs)
        if os.path.basename(path).startswith(SCRATCH_PREFIX):
            scratch_dirs.append(os.path.realpath(os.path.dirname(path)))
        return descriptor, path

    monkeypatch.setattr(gm.tempfile, "mkstemp", recording_mkstemp)

    _load_legacy(checkpoint, tmp_path / "offload")

    assert scratch_dirs, "the legacy-layout load did not take the key-remap copy path"
    checkpoint_dir = os.path.realpath(checkpoint.parent)
    inside = [
        directory
        for directory in scratch_dirs
        if os.path.commonpath([directory, checkpoint_dir]) == checkpoint_dir
    ]
    assert not inside, f"loader scratch was created inside the checkpoint directory: {inside}"
    assert _checkpoint_entries(checkpoint.parent) == ["model.safetensors"]


_KILL_CHILD = r"""
import os
import sys

import torch
from torch import nn

import gptqmodel.utils.model as gm
from gptqmodel.utils.model import load_checkpoint_in_model_then_tie_weights
from gptqmodel.weight_loader import Placement

checkpoint, offload = sys.argv[1], sys.argv[2]
original = gm.tempfile.mkstemp


def dying_mkstemp(*args, **kwargs):
    descriptor, path = original(*args, **kwargs)
    if os.path.basename(path).startswith("gptqmodel-key-remap-"):
        # Equivalent to SIGKILL at the moment the scratch file exists: no
        # finally, atexit or weakref cleanup runs.
        os._exit(9)
    return descriptor, path


gm.tempfile.mkstemp = dying_mkstemp


class Tiny(nn.Module):
    def __init__(self):
        super().__init__()
        self.block = nn.Linear(4, 4)

    def tie_weights(self):
        pass


load_checkpoint_in_model_then_tie_weights(
    Tiny(),
    checkpoint=checkpoint,
    dtype=torch.float32,
    placement=Placement({"": "disk>cpu"}),
    offload_dir=offload,
    key_converter=lambda name: name.removeprefix("upstream_"),
)
"""


def test_killed_key_remap_load_leaves_no_scratch_in_the_checkpoint(tmp_path):
    checkpoint = _write_legacy_checkpoint(tmp_path / "checkpoint")
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(
        part for part in (str(REPO_ROOT), env.get("PYTHONPATH", "")) if part
    )
    result = subprocess.run(
        [sys.executable, "-c", _KILL_CHILD, str(checkpoint), str(tmp_path / "offload")],
        capture_output=True,
        text=True,
        timeout=300,
        env=env,
    )

    assert result.returncode == 9, (result.returncode, result.stderr[-2000:])
    assert _checkpoint_entries(checkpoint.parent) == ["model.safetensors"]

def test_loader_scratch_root_uses_package_cache_dir(monkeypatch, tmp_path):
    cache = tmp_path / "cache"
    monkeypatch.setenv("GPTQMODEL_CACHE_DIR", str(cache))
    root = gm._loader_scratch_root()
    assert root == str(cache / "gptqmodel-loader")
    assert os.path.isdir(root)
