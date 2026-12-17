# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""GPT-OSS keeps norm weights in fp32; the norm output must match the activation dtype."""

import torch

from gptqmodel.models.ports.native.gpt_oss.modeling_gpt_oss import GptOssRMSNorm


def test_gpt_oss_rms_norm_restores_fp16_activation_dtype_with_fp32_weight():
    norm = GptOssRMSNorm(8).to(torch.float16)
    norm.weight.data = norm.weight.data.float()
    hidden_states = torch.randn(2, 3, 8, dtype=torch.float16)

    output = norm(hidden_states)

    assert output.dtype == torch.float16
    values = hidden_states.float()
    expected = ((values * torch.rsqrt(values.square().mean(-1, keepdim=True) + norm.variance_epsilon)) * norm.weight).to(
        torch.float16
    )
    torch.testing.assert_close(output, expected)
