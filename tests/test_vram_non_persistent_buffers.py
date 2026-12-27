# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import torch
from torch import nn

from gptqmodel.utils.vram import (
    compute_module_sizes,
    get_non_persistent_buffers,
    get_vram,
    named_module_tensors,
)


class _Child(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(2, 2))
        self.register_buffer("cache", torch.zeros(64), persistent=False)


class _Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("root_cache", torch.zeros(8), persistent=False)
        self.register_buffer("root_persistent", torch.zeros(8))
        self.child = _Child()


def test_get_non_persistent_buffers_returns_qualified_names_without_mutation():
    model = _Model()

    assert get_non_persistent_buffers(model, recurse=False) == {"root_cache"}
    assert get_non_persistent_buffers(model, recurse=True) == {"root_cache", "child.cache"}
    assert model._non_persistent_buffers_set == {"root_cache"}
    assert get_non_persistent_buffers(model, recurse=False) == {"root_cache"}


def test_named_module_tensors_filters_nested_non_persistent_buffers():
    model = _Model()

    all_names = {name for name, _ in named_module_tensors(model, recurse=True)}
    filtered_names = {name for name, _ in named_module_tensors(model, recurse=True, remove_non_persistent=True)}

    assert all_names == {"child.weight", "root_cache", "root_persistent", "child.cache"}
    assert filtered_names == {"child.weight", "root_persistent"}


class _PackedModel(nn.Module):
    """Packed checkpoints keep int8/uint8 payloads next to int64 indices and float64 stats."""

    def __init__(self):
        super().__init__()
        self.proj = nn.Module()
        self.proj.register_buffer("weight", torch.zeros(4, 8, dtype=torch.int8))
        self.proj.register_buffer("scale", torch.zeros(4, 1, dtype=torch.uint8))
        self.register_buffer("index", torch.zeros(3, dtype=torch.int64))
        self.register_buffer("stats", torch.zeros(2, dtype=torch.float64))
        self.norm = nn.Parameter(torch.zeros(8, dtype=torch.bfloat16))


def test_compute_module_sizes_counts_every_torch_dtype():
    sizes = compute_module_sizes(_PackedModel())

    # Bytes per element by dtype width: int8/uint8 = 1, int64/float64 = 8, bf16 = 2.
    assert sizes["proj"] == 4 * 8 * 1 + 4 * 1 * 1
    assert sizes["index"] == 3 * 8
    assert sizes["stats"] == 2 * 8
    assert sizes["norm"] == 8 * 2
    assert sizes[""] == 36 + 24 + 16 + 16
    assert get_vram(_PackedModel())[0] == "92 bytes"
