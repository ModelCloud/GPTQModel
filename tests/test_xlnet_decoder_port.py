# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
import pytest
import torch
from transformers import XLNetConfig as ReferenceConfig
from transformers import XLNetLMHeadModel as Reference

from gptqmodel.models.ports.xlnet_decoder import XLNetConfig, XLNetLMHeadModel
from gptqmodel_torch.checkpoint import runtime_checkpoint_key_map


@pytest.mark.parametrize("same_length", [True, False])
def test_xlnet_causal_streams_memory_and_generation(same_length):
    torch.manual_seed(432)
    options = {
        "d_model": 32,
        "n_head": 4,
        "n_layer": 2,
        "d_inner": 64,
        "vocab_size": 48,
        "mem_len": 4,
        "attn_type": "uni",
        "same_length": same_length,
        "dropout": 0.0,
    }
    ref = Reference(ReferenceConfig(**options)).eval()
    local = XLNetLMHeadModel(XLNetConfig(**options)).eval()
    released = ref.state_dict()
    key_map = runtime_checkpoint_key_map(local, released)
    local.load_state_dict({key_map[key]: value for key, value in released.items()})
    ids = torch.tensor([[4, 9, 8, 3], [7, 10, 15, 2]])
    segments = torch.tensor([[0, 1, 1, 1], [1, 1, 0, 0]])
    with torch.inference_mode():
        expected = ref(ids, token_type_ids=segments)
        actual = local(ids, token_type_ids=segments)
        torch.testing.assert_close(actual.logits, expected.logits, atol=1e-6, rtol=1e-5)
        for a, e in zip(actual.mems, expected.mems, strict=True):
            torch.testing.assert_close(a, e)
        torch.testing.assert_close(
            local(ids[:, :2], mems=actual.mems).logits,
            ref(ids[:, :2], mems=expected.mems).logits,
            atol=1e-6,
            rtol=1e-5,
        )
        ids = ids[:1]
        inputs = ref.prepare_inputs_for_generation(ids)
        torch.testing.assert_close(local(**inputs).logits, ref(**inputs).logits, atol=1e-6, rtol=1e-5)
        torch.testing.assert_close(local.generate(ids, max_new_tokens=3), ref.generate(ids, max_new_tokens=3))


def test_bidirectional_xlnet_checkpoint_cannot_be_quantized_as_unidirectional():
    with pytest.raises(ValueError, match="attn_type='uni'"):
        XLNetLMHeadModel(XLNetConfig(attn_type="bi"))
