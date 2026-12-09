# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import torch
from transformers.modeling_rope_utils import dynamic_rope_update


class RotaryEmbeddingForward:
    @torch.no_grad()
    @dynamic_rope_update
    def forward(self, x, position_ids):
        with torch.autocast(x.device.type if x.device.type != "mps" else "cpu", enabled=False):
            phase = position_ids.float().unsqueeze(-1) * self.inv_freq.float()
            phase = torch.cat([phase, phase], dim=-1)
            cos = phase.cos() * self.attention_scaling
            sin = phase.sin() * self.attention_scaling
        return cos.to(x.dtype), sin.to(x.dtype)
