# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
# GPU=-1

"""Embedding quantization must not hold more than two copies of the table.

The activation-order path used to keep the unpermuted clone alive purely to
measure the per-column error at the end, so a large vocabulary paid for a
fourth table-sized buffer.  The error is the same sum in either frame, so it
is now taken in the permuted frame and scattered back.
"""

import pytest
import torch

from gptqmodel.quantization.config import QuantizeConfig
from gptqmodel.quantization.gptq import GPTQ


@pytest.mark.parametrize(
    "overrides",
    [{}, {"desc_act": True}, {"act_group_aware": True}],
)
def test_embedding_quantization_clones_the_table_once(monkeypatch, overrides):
    torch.manual_seed(0)
    embedding = torch.nn.Embedding(48, 64)
    embedding.weight.data.copy_(torch.randn(48, 64))
    indices = torch.randint(0, 48, (3, 16))

    clones = []
    original = GPTQ.clone_module

    def counting(self, *args, **kwargs):
        clones.append(self.name)
        return original(self, *args, **kwargs)

    monkeypatch.setattr(GPTQ, "clone_module", counting)

    solver = GPTQ(embedding, qcfg=QuantizeConfig(bits=4, group_size=32, **overrides))
    solver.quantizer.configure(perchannel=True)
    solver.add_batch(indices, None)
    solver.quantize()

    assert len(clones) == 1
