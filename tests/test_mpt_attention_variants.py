# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import torch

from gptqmodel.models.ports.native.mpt.configuration_mpt import MptConfig
from gptqmodel.models.ports.native.mpt.modeling_mpt import MptForCausalLM
from gptqmodel.utils.load_policy import PlacementConfig


def _config(attention):
    return MptConfig(d_model=32, n_heads=4, n_layers=2, vocab_size=37, max_seq_len=64,
                     bos_token_id=1, eos_token_id=2, attn_config=attention)


def test_mpt_multiquery_checkpoint_projection_and_cached_logits():
    torch.manual_seed(42)
    compact = MptForCausalLM(_config({"attn_type": "multiquery_attention"})).eval()
    dense = MptForCausalLM(_config({"attn_type": "multihead_attention"})).eval()
    weights = dict(compact.state_dict())
    for name, fused in tuple(weights.items()):
        if name.endswith("self_attn.fused_qkv.weight"):
            assert fused.shape == (48, 32)
            query, key, value = fused.split((32, 8, 8))
            weights[name] = torch.cat((query, key.repeat(4, 1), value.repeat(4, 1)))
    dense.load_state_dict(weights)
    ids = torch.tensor([[1, 3, 4, 5, 6]])
    with torch.inference_mode():
        oracle = dense(ids, use_cache=False).logits
        prefix = compact(ids[:, :-1], use_cache=True)
        actual = compact(ids[:, -1:], cache=prefix.cache, use_cache=True).logits
    assert prefix.cache.layers[0].keys.shape == (1, 1, 5, 8)
    torch.testing.assert_close(prefix.logits, oracle[:, :-1], atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(actual, oracle[:, -1:], atol=1e-6, rtol=1e-6)


def test_mpt_explicit_zero_attention_scale_preserves_only_alibi_scores():
    torch.manual_seed(42)
    native = MptForCausalLM(_config({"softmax_scale": 0.0})).eval()
    ids = torch.tensor([[1, 3, 4, 5, 6]])
    slopes = torch.tensor([0.25, 0.0625, 0.015625, 0.00390625])
    positions = torch.arange(1 - ids.shape[-1], 1)
    bias = (slopes[:, None, None] * positions).expand(4, ids.shape[-1], ids.shape[-1])
    visible = torch.ones(ids.shape[-1], ids.shape[-1], dtype=torch.bool).tril()
    expected = bias.masked_fill(~visible, torch.finfo(torch.float32).min).softmax(-1)
    with torch.inference_mode():
        actual = native(ids, use_cache=False, output_attentions=True).attentions[0][0]
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_native_mpt_multiquery_checkpoint_calibrates(tmp_path):
    from gptqmodel import BACKEND, DtypeConfig, GPTQModel
    from gptqmodel.quantization.config import CalibrationConfig, GPTQConfig
    from tests.test_llama_local_port import save_tokenizer

    config = _config({"attn_type": "multiquery_attention"})
    source = tmp_path / "source"
    MptForCausalLM(config).eval().save(source)
    save_tokenizer(source)
    wrapper = GPTQModel.load(str(source), quantization=GPTQConfig(bits=4, group_size=32, placement=PlacementConfig(device="cpu")),
                             backend=BACKEND.TORCH, dtypes=DtypeConfig(compute=torch.float32))
    ids = torch.tensor([[1, 4, 6, 7, 9]])
    sample = {"input_ids": ids, "attention_mask": torch.ones_like(ids)}
    wrapper.quantize(CalibrationConfig(dataset=[sample] * 3, batch_size=1, min_length=1), backend=BACKEND.TORCH)
    with torch.inference_mode():
        actual = wrapper.model(**sample, use_cache=True)
    assert actual.cache.layers[0].keys.shape == (1, 1, 5, 8)
    assert torch.isfinite(actual.logits).all()
