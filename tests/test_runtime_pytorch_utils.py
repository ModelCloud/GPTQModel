# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""The package-owned Conv1D and tensor storage helpers."""

import ast
import subprocess
import sys
from pathlib import Path

import torch
import transformers.pytorch_utils as framework

from gptqmodel.models.ports import runtime


def test_conv1d_matches_the_framework_projection():
    torch.manual_seed(0)
    ours = runtime.Conv1D(nf=4, nx=3)
    theirs = framework.Conv1D(nf=4, nx=3)
    assert ours.weight.shape == theirs.weight.shape == (3, 4)
    assert ours.bias.shape == theirs.bias.shape == (4,)
    assert repr(ours) == repr(theirs) == "Conv1D(nf=4, nx=3)"

    ours.weight.data.copy_(theirs.weight.data)
    ours.bias.data.copy_(theirs.bias.data)
    inputs = torch.randn(2, 5, 3)
    torch.testing.assert_close(ours(inputs), theirs(inputs), rtol=0, atol=0)


def test_conv1d_recognition_accepts_package_and_framework_instances():
    ours = runtime.Conv1D(nf=4, nx=3)
    theirs = framework.Conv1D(nf=4, nx=3)
    assert isinstance(ours, runtime.Conv1D)
    assert not isinstance(theirs, runtime.Conv1D)
    assert runtime.is_conv1d(ours)
    assert runtime.is_conv1d(theirs)
    assert not runtime.is_conv1d(torch.nn.Linear(3, 4))


def test_id_tensor_storage_matches_the_framework():
    tensor = torch.zeros(4, 3)
    view = tensor[1:]
    meta = torch.empty(2, device="meta")
    for value in (tensor, view, meta):
        assert runtime.id_tensor_storage(value) == framework.id_tensor_storage(value)


def test_package_does_not_import_pytorch_utils_from_transformers():
    offenders = []
    for root in ("gptqmodel", "gptqmodel_torch"):
        for path in sorted(Path(root).rglob("*.py")):
            if "gptqmodel/models/ports/runtime/" in path.as_posix():
                continue
            tree = ast.parse(path.read_text())
            for node in ast.walk(tree):
                if isinstance(node, ast.ImportFrom) and node.module == "transformers.pytorch_utils":
                    offenders.append(f"{path}:{node.lineno}")
    assert offenders == []


def test_conv1d_and_awq_scale_work_without_transformers():
    program = """
import importlib.abc
import sys

class BlockTransformers(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == "transformers" or fullname.startswith("transformers."):
            raise ImportError(f"blocked {fullname}")
        return None

sys.meta_path.insert(0, BlockTransformers())

import torch

from gptqmodel.models.ports.native.bloom.modeling_bloom import BloomGelu
from gptqmodel.models.ports.native.cohere.modeling_cohere import CohereLayerNorm
from gptqmodel.models.ports.native.llama.modeling_llama import LlamaRMSNorm
from gptqmodel.quantization.awq.quantize.scale import (
    _is_fold_activation,
    _is_fold_norm,
    is_foldable_source,
)
from gptqmodel_torch.activations import GELUActivation, GELUTanh, NewGELUActivation
from gptqmodel_torch.conv1d import Conv1D, is_conv1d
from gptqmodel_torch.layout import is_transformers_conv1d

conv = Conv1D(nf=4, nx=3)
assert is_conv1d(conv)
assert is_transformers_conv1d(conv)
assert not is_conv1d(torch.nn.Linear(3, 4))

for norm in (CohereLayerNorm(4), LlamaRMSNorm(4)):
    assert _is_fold_norm(norm)
    assert is_foldable_source(norm)
for activation in (GELUActivation(), GELUTanh(), NewGELUActivation(), BloomGelu()):
    assert _is_fold_activation(activation)

assert not any(
    name == "transformers" or name.startswith("transformers.") for name in sys.modules
)
"""
    subprocess.run(
        [sys.executable, "-c", program],
        check=True,
        cwd=Path(__file__).resolve().parents[1],
    )
