# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import json
from pathlib import Path

import pytest
import torch

from gptqmodel.models.ports.native.qwen4_exp.configuration_qwen4_exp import Qwen4ExpTextConfig
from gptqmodel.models.ports.native.qwen4_exp.modeling_qwen4_exp import Qwen4ExpForCausalLM


@pytest.mark.parametrize("ple", [False, True])
@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA required",
))])
@torch.inference_mode()
def test_qwen4_packed_documents_match_independent_forwards(ple, device):
    fixture = Path(__file__).parent / "fixtures" / "ports" / "native_parity" / "qwen4_exp.json"
    options = json.loads(fixture.read_text())["config"]
    if not ple:
        options["ple_layer_ids"] = []
    torch.manual_seed(80)
    model = Qwen4ExpForCausalLM(Qwen4ExpTextConfig.from_dict(options)).eval().to(device)
    first = torch.tensor([[4, 19, 10], [2, 20, 11]], device=device)
    second = torch.tensor([[12, 13, 14, 15], [3, 6, 1, 8]], device=device)
    position_ids = torch.tensor([[0, 1, 2, 0, 1, 2, 3]], device=device).expand(2, -1)
    boundaries = torch.tensor([0, 3, 7], dtype=torch.int32, device=device)

    separate = torch.cat([model(part, use_cache=False).logits for part in (first, second)], dim=1)
    packed = model(torch.cat((first, second), dim=1), position_ids=position_ids,
                   cu_seq_lens_q=boundaries, use_cache=False).logits
    torch.testing.assert_close(packed, separate, rtol=0, atol=1e-6)

    other = model(torch.cat((first.flip(0), second), dim=1), position_ids=position_ids,
                  cu_seq_lens_q=boundaries, use_cache=False).logits
    torch.testing.assert_close(other[:, 3:], packed[:, 3:], rtol=0, atol=1e-6)
