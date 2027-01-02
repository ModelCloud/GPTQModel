# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Final inference-only packing for tied BF16 decoder endpoints and RMS gains."""

import torch
from torch import nn

from gptqmodel_nfx.nf12 import encode
from gptqmodel_nfx.nf12.nn import NF12Embedding, NF12Linear
from gptqmodel_torch.norm import RMSNorm

from ..dtypes import DtypePlan


class NF12RMSNorm(nn.Module):
    """Store the gain as a tiled matrix and restore only the vector for normalization."""

    def __init__(self, source):
        super().__init__()
        self.gain = NF12Embedding.from_weight(encode(source.weight.detach().reshape(16, -1)))
        self.normalize = source._normalize
        self.variance_epsilon = source.variance_epsilon

    def forward(self, hidden_states):
        return self.normalize(hidden_states, self.gain.weight.decode().flatten(), self.variance_epsilon)


@torch.no_grad()
def pack_tied_bf16(model):
    """Pack a finalized native decoder in place, after placement and before creating dispatchers."""
    embedding = model.get_input_embeddings()
    head = model.get_output_embeddings()
    if (model.training or type(embedding) is not nn.Embedding or type(head) is not nn.Linear
            or head.weight is not embedding.weight or head.bias is not None
            or embedding.weight.dtype != torch.bfloat16 or not embedding.weight.is_cuda or torch.version.hip
            or model.dtype != torch.bfloat16):
        raise ValueError("Expected an evaluation decoder with tied, bias-free BF16 CUDA endpoints")
    norms = [(name, m) for name, m in model.named_modules()
             if isinstance(m, RMSNorm) and type(m).forward is RMSNorm.forward and m.weight.dtype == torch.bfloat16]
    for module in (embedding, head, *(m for _, m in norms)):
        if (module.training or module._forward_hooks or module._forward_pre_hooks or "forward" in vars(module)
                or hasattr(module, "_placement_hook") or module.weight.device != embedding.weight.device):
            raise ValueError("NF12 packing requires colocated evaluation modules without hooks")
    # Build all replacements before modifying the live decoder.
    replacements = [(name, NF12RMSNorm(m).eval()) for name, m in norms]
    table = NF12Embedding.from_embedding(embedding).eval()
    output = NF12Linear.from_weight(table.weight).eval()
    model.set_input_embeddings(table)
    model.set_output_embeddings(output)
    for name, packed in replacements:
        model.set_submodule(name, packed)
    model.dtypes = DtypePlan.from_model(model, torch.bfloat16)
    return model
