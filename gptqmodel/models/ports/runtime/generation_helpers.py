# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Small helpers used by the package-owned generation loop.

These replace framework helpers that the decode loop used to import from
``transformers.pytorch_utils``, ``transformers.distributed.*`` and
``transformers.integrations.deepspeed``. GPT-QModel does not integrate
Accelerate or DeepSpeed, so those runtime paths are intentionally absent.
"""

from __future__ import annotations

import importlib.metadata
import importlib.util
import os
from pathlib import Path

import torch
from packaging.requirements import Requirement
from torch import nn

from ....utils.hub import cached_file


def move_to_device(value, device: torch.device):
    """Move tensors nested in dicts, lists and tuples onto ``device``."""
    if isinstance(value, torch.Tensor):
        return value.to(device)
    if isinstance(value, dict):
        return type(value)({k: move_to_device(v, device) for k, v in value.items()})
    if isinstance(value, (list, tuple)):
        return type(value)(move_to_device(v, device) for v in value)
    return value


def prune_linear_layer(layer: nn.Linear, index: torch.LongTensor, dim: int = 0) -> nn.Linear:
    """Prune a linear layer to keep only the entries in ``index``."""
    index = index.to(layer.weight.device)
    weight = layer.weight.index_select(dim, index).detach().clone()
    if layer.bias is not None:
        if dim == 1:
            bias = layer.bias.detach().clone()
        else:
            bias = layer.bias[index].detach().clone()
    new_size = list(layer.weight.size())
    new_size[dim] = len(index)
    new_layer = nn.Linear(new_size[1], new_size[0], bias=layer.bias is not None).to(layer.weight.device)
    new_layer.weight.requires_grad = False
    new_layer.weight.copy_(weight.contiguous())
    new_layer.weight.requires_grad = True
    if layer.bias is not None:
        new_layer.bias.requires_grad = False
        new_layer.bias.copy_(bias.contiguous())
        new_layer.bias.requires_grad = True
    return new_layer


def is_sklearn_available() -> bool:
    return importlib.util.find_spec("sklearn") is not None


def is_fsdp_managed_module(module: nn.Module) -> bool:
    """Whether ``module`` is managed by FSDP1 or FSDP2."""
    if getattr(module, "_is_fsdp_managed_module", False):
        return True
    if not (torch.distributed.is_available() and torch.distributed.is_initialized()):
        return False
    try:
        from torch.distributed.fsdp import FullyShardedDataParallel
    except ImportError:
        return False
    return isinstance(module, FullyShardedDataParallel)


def get_torch_distributed_world_size() -> int:
    if not (torch.distributed.is_available() and torch.distributed.is_initialized()):
        return 1
    return torch.distributed.get_world_size()


def is_deepspeed_zero3_enabled() -> bool:
    """GPT-QModel does not integrate DeepSpeed ZeRO-3."""
    return False


def resolve_custom_generate_trust(trust_remote_code: bool | None, model_name: str) -> bool:
    """Gate ``custom_generate`` execution on explicit ``trust_remote_code=True``."""
    if trust_remote_code is True:
        return True
    raise ValueError(
        f"The repository `{model_name}` contains custom generation code that will override the default "
        "`generate` method. Pass `trust_remote_code=True` to allow custom code to be run."
    )


def check_python_requirements(path_or_repo_id, requirements_file: str = "requirements.txt", **kwargs) -> None:
    """Validate installed packages against a checkpoint ``requirements.txt``."""
    failed = []
    try:
        requirements_path = cached_file(path_or_repo_id, requirements_file, **kwargs)
        with open(requirements_path, encoding="utf-8") as handle:
            lines = handle.readlines()
    except OSError:
        return

    for line in lines:
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        requirement = Requirement(line)
        try:
            installed = importlib.metadata.version(requirement.name)
        except importlib.metadata.PackageNotFoundError:
            failed.append(f"{line} (installed: None)")
            continue
        if requirement.specifier and not requirement.specifier.contains(installed, prereleases=True):
            failed.append(f"{line} (installed: {installed})")

    if failed:
        raise ImportError(
            f"Missing requirements in your local environment for `{path_or_repo_id}`:\n" + "\n".join(failed)
        )


def is_local_directory(path: str | os.PathLike) -> bool:
    return Path(path).is_dir()
