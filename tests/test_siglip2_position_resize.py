# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode

from gptqmodel_torch.siglip2 import Siglip2VisionEmbeddings


class _OuterProductSize(TorchDispatchMode):
    def __init__(self):
        self.peak = 0

    def __torch_dispatch__(self, operation, types, args=(), kwargs=None):
        output = operation(*args, **(kwargs or {}))
        if operation is torch.ops.aten.mul.Tensor and output.ndim == 4 and output.shape[-2:] == (32, 32):
            self.peak = max(self.peak, output.numel() * output.element_size())
        return output


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA is unavailable",
))])
def test_siglip2_position_raster_preserves_values_without_full_batch_outer_product(device):
    torch.manual_seed(42)
    grid = torch.randn(32, 32, 16, device=device) * 0.02
    shapes = torch.tensor([[32, 32], [28, 32], [24, 16], [3, 7]] * 4, device=device)
    local = Siglip2VisionEmbeddings.resize_positional_embeddings
    with torch.inference_mode():
        expected = torch.cat([local(grid, image_shape[None], 1024) for image_shape in shapes])
        capture = _OuterProductSize()
        with capture:
            actual = local(grid, shapes, 1024)
    torch.testing.assert_close(actual, expected, atol=1e-7, rtol=1e-6)
    assert capture.peak <= 32 * 1024**2


@pytest.mark.parametrize("images,grids", [(1, 2), (2, 1)])
def test_siglip2_requires_one_grid_per_image(images, grids):
    from types import SimpleNamespace

    config = SimpleNamespace(hidden_size=32, patch_size=4, patches=16, channels=3)
    embeddings = Siglip2VisionEmbeddings(config)
    patches = torch.randn(images, 16, 48)
    shapes = torch.tensor([[3, 4], [4, 3]])[:grids]
    with pytest.raises(ValueError, match="one spatial grid per image"):
        embeddings(patches, shapes)
