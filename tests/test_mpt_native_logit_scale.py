# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch
from torch.nn.functional import cross_entropy

from gptqmodel.models.ports.native.mpt.configuration_mpt import MptConfig
from gptqmodel.models.ports.native.mpt.modeling_mpt import MptForCausalLM


@pytest.mark.parametrize(("scale", "factor"), [(0.0, 0.0), (2.0, 2.0), ("inv_sqrt_d_model", 32**-0.5)])
def test_mpt_logit_scale_reaches_loss_and_cached_decode(scale, factor):
    opts = {
        "d_model": 32, "n_heads": 4, "n_layers": 2, "vocab_size": 37, "max_seq_len": 64,
        "bos_token_id": 1, "eos_token_id": 2, "attn_implementation": "eager",
    }
    model = MptForCausalLM(MptConfig(**opts, logit_scale=scale)).eval()
    reference = MptForCausalLM(MptConfig(**opts)).eval()
    reference.load_state_dict(model.state_dict())
    ids = torch.tensor([[1, 3, 4, 5, 6, 7]])
    with torch.inference_mode():
        expected = reference(ids, use_cache=False).logits * factor
        actual = model(ids, labels=ids, use_cache=False)
        torch.testing.assert_close(actual.logits, expected, rtol=0, atol=0)
        loss = cross_entropy(expected[:, :-1].flatten(0, 1), ids[:, 1:].flatten())
        torch.testing.assert_close(actual.loss, loss, rtol=0, atol=0)
        prefix = model(ids[:, :-1], use_cache=True)
        decode = model(ids[:, -1:], cache=prefix.cache, use_cache=True, logits_to_keep=1)
        torch.testing.assert_close(decode.logits, expected[:, -1:], rtol=1e-6, atol=1e-6)
