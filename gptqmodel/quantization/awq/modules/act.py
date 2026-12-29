# SPDX-FileCopyrightText: 2024-2025 ModelCloud.ai
# SPDX-FileCopyrightText: 2024-2025 qubitium@modelcloud.ai
# SPDX-License-Identifier: Apache-2.0
# Contact: qubitium@modelcloud.ai, x.com/qubitium

import torch.nn as nn


class ScaledActivation(nn.Module):
    def __init__(self, module, scales):
        super().__init__()
        self.act = module
        self.scales = nn.Parameter(scales.data)

    def forward(self, x):
        scales = self.scales.view(1, 1, -1).to(x.device)
        out = self.act(x)
        # Fold the division into the activation output instead of holding a
        # second full activation plane. Fall back to the out-of-place formula
        # when a non-3-D broadcast, dtype promotion, autograd, an identity
        # activation, or a view-returning activation could change the result
        # or its lifetime.
        if (
            out is not x
            and out._base is None
            and out.ndim == 3
            and out.shape[-1] == scales.shape[-1]
            and out.dtype == scales.dtype
            and not out.requires_grad
        ):
            out.div_(scales)
            return out
        return out / scales
