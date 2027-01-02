# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
import torch

from gptqmodel_torch.mobilenetv5 import MobileNetV5Encoder


@torch.inference_mode()
def test_mobile_encoder_odd_spatial_reference():
    """Pinned timm 1.0.22 values for asymmetric padding, KV downsampling and multiscale fusion."""
    model = MobileNetV5Encoder(channel_multiplier=0.03125, msfa_output_resolution=3).eval()
    generator = torch.Generator().manual_seed(28)
    for name, tensor in sorted(model.state_dict().items()):
        if tensor.ndim > 1:
            tensor.copy_(torch.randn(tensor.shape, generator=generator) * 0.03)
        elif name.endswith("gamma"):
            tensor.fill_(0.1)
        elif name.endswith("bias"):
            tensor.zero_()
        else:
            tensor.fill_(1)
    features = model(torch.randn(2, 3, 65, 71, generator=generator))
    assert features.shape == (2, 2048, 3, 3)
    expected = torch.tensor([
        0.87377357, -0.16680469, 0.52744442, -0.79256570, -0.12497768, -0.41467714,
        -0.74898481, -1.07373869, 0.70261288, -0.05437551, -0.97324580, -0.00337677, 0.67866313,
    ])
    torch.testing.assert_close(features.flatten()[::3000], expected, rtol=2e-4, atol=2e-4)
