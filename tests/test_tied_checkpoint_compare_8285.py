# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch
from safetensors.torch import save_file

from gptqmodel.utils.tied_weights import tensors_equal_in_chunks
from gptqmodel.weight_loader import safe_open


class _TrackedSlice:
    def __init__(self, source):
        self.source = source
        self.read_sizes = []

    def get_shape(self):
        return self.source.get_shape()

    def __getitem__(self, index):
        tensor = self.source[index]
        self.read_sizes.append(tensor.nbytes)
        return tensor


@pytest.mark.parametrize("different", [False, True])
def test_tied_checkpoint_compare_uses_bounded_byte_ranges(tmp_path, different):
    embedding = torch.arange(2 * 320 * 4096, dtype=torch.int32).reshape(640, 4096).to(torch.bfloat16)
    head = embedding.clone()
    if different:
        head[-1, -1] = -5
    path = tmp_path / "model.safetensors"
    save_file({"embed.weight": embedding, "head.weight": head}, str(path))

    with safe_open(path, framework="pt", device="cpu") as reader:
        embed_slice = _TrackedSlice(reader.get_slice("embed.weight"))
        head_slice = _TrackedSlice(reader.get_slice("head.weight"))
        equal = tensors_equal_in_chunks(embed_slice, head_slice)

    assert equal is not different
    assert embed_slice.read_sizes == head_slice.read_sizes
    assert sum(embed_slice.read_sizes) == embedding.nbytes
    assert max(embed_slice.read_sizes) <= 2 * 1024**2
    assert len(embed_slice.read_sizes) <= 4


def test_tied_checkpoint_compare_handles_scalars(tmp_path):
    path = tmp_path / "model.safetensors"
    save_file(
        {"equal_a": torch.tensor(1.5), "equal_b": torch.tensor(1.5), "distinct": torch.tensor(2.5)},
        str(path),
    )

    with safe_open(path, framework="pt", device="cpu") as reader:
        assert tensors_equal_in_chunks(
            reader.get_slice("equal_a"), reader.get_slice("equal_b")
        ) is True
        assert tensors_equal_in_chunks(
            reader.get_slice("equal_a"), reader.get_slice("distinct")
        ) is False
