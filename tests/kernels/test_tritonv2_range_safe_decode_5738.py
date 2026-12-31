# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""Torch decode stays finite when packed weights exceed FP16 range (#5738)."""

import pytest
import torch

from gptqmodel.nn_modules.qlinear.torch import TorchLinear
from gptqmodel.quantization import FORMAT
from tests.test_torch_weight_storage import state_tensors


BITS = 4
GROUP_SIZE = 32
FEATURES = 32
SCALE = 8192.0
DECODED = ((1 << BITS) - 1) * SCALE  # 122880, outside FP16's 65504
X_VALUE = 0.25


def _fixture():
    module = TorchLinear(
        bits=BITS,
        group_size=GROUP_SIZE,
        sym=False,
        desc_act=False,
        in_features=FEATURES,
        out_features=FEATURES,
        bias=False,
        format=FORMAT.GPTQ_V2,
        register_buffers=True,
    )
    module.qweight.fill_(-1)  # every nibble is 15
    module.qzeros.zero_()     # zero point 0
    module.scales.fill_(SCALE)
    module.post_init()
    return module.cuda().eval()


def _input(dtype):
    x = torch.zeros(1, FEATURES, dtype=dtype, device="cuda")
    x[0, 0] = X_VALUE
    return x


def _oracle(dtype):
    """Independent FP64 product of the decoded weight and the input."""

    weight = torch.full((FEATURES, FEATURES), DECODED, dtype=torch.float64, device="cuda")
    return (_input(torch.float64) @ weight).to(dtype)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_eval_decode_matches_fp64_oracle(dtype):
    module = _fixture()
    assert not module._decoded_weight_fits(torch.float16)
    assert module._decoded_weight_fits(torch.bfloat16)
    with torch.inference_mode():
        torch.testing.assert_close(module(_input(dtype)), _oracle(dtype), rtol=0, atol=0)
    assert not any(tensor.shape == (FEATURES, FEATURES) for tensor in state_tensors(module))
