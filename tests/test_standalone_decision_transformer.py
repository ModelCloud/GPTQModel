# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

from tests.test_standalone_beam import unpack_weights
from tests.test_standalone_llama import released_state_dict


_CONV1D = ("attn.c_attn.weight", "attn.c_proj.weight", "mlp.c_fc.weight", "mlp.c_proj.weight")


@pytest.mark.parametrize("mode", ["gemm", "gptq_v2", "calibrated"])
@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires CUDA",
))])
@torch.inference_mode()
def test_packed_decision_transformer_trajectory(tmp_path, mode, device):
    from datashoal import SafeTensors
    from transformers import DecisionTransformerConfig, DecisionTransformerModel

    from gptqmodel_torch import load_checkpoint
    from gptqmodel_torch.checkpoint import checkpoint_tensors, quantize_checkpoint

    torch.manual_seed(39)
    config = DecisionTransformerConfig(
        n_layer=2, n_head=2, n_positions=32, hidden_size=32, n_inner=48, max_ep_len=32,
        act_dim=3, state_dim=5, action_tanh=mode != "gemm", scale_attn_by_inverse_layer_idx=True,
    )
    config._attn_implementation = "sdpa"
    oracle = DecisionTransformerModel(config).eval()
    source = tmp_path / "source"
    source.mkdir()
    config.architectures = ["DecisionTransformerModel"]
    config.save_pretrained(source)
    tensors = dict(oracle.state_dict())
    for layer in range(config.n_layer):
        root = f"encoder.h.{layer}.attn"
        tensors[f"{root}.bias"] = torch.ones(1, 1, config.n_positions, config.n_positions, dtype=torch.uint8).tril()
        tensors[f"{root}.masked_bias"] = torch.tensor(-10000.0)
    SafeTensors.save(source / "model.safetensors", tensors)
    rows = {
        "states": torch.randn(2, 5, 5), "actions": torch.randn(2, 5, 3), "returns_to_go": torch.randn(2, 5, 1),
        "timesteps": torch.tensor([[0, 0, 1, 2, 3], [0, 1, 3, 5, 8]]),
        "attention_mask": torch.tensor([[0, 1, 1, 1, 1], [1, 1, 0, 1, 1]]),
    }
    fmt = "gptq_v2" if mode == "calibrated" else mode
    target = quantize_checkpoint(
        source, tmp_path / "packed", checkpoint_format=fmt, group_size=16,
        calibration_data=[rows] if mode == "calibrated" else None,
    )
    packed = dict(checkpoint_tensors(target))
    assert "encoder.h.0.self_attn.fused_qkv.qweight" in packed
    assert "encoder.h.0.attn.bias" not in packed
    assert "predict_action.0.weight" in packed
    # The packed writer emits the canonical slots; the stock GPT-2 Conv1D
    # oracle keeps the released ``attn.c_attn``/``mlp.c_fc`` spellings.
    expected = released_state_dict(oracle, unpack_weights(packed, fmt, 16, torch.float32))
    expected = {key: value.T.contiguous() if key.endswith(_CONV1D) else value for key, value in expected.items()}
    oracle.load_state_dict(expected, strict=True)
    oracle.to(device)
    native = load_checkpoint(target, device=device, dtype=torch.float32)
    sample = {key: value.to(device) for key, value in rows.items()}
    actual = native(**sample)
    ref = oracle(**sample)
    keep = sample["attention_mask"].bool()
    for field in ("state_preds", "action_preds", "return_preds"):
        torch.testing.assert_close(getattr(actual, field)[keep], getattr(ref, field)[keep], atol=2e-6, rtol=8e-6)
    torch.testing.assert_close(actual.last_hidden_state[keep.repeat_interleave(3, dim=1)],
                               ref.last_hidden_state[keep.repeat_interleave(3, dim=1)], atol=2e-6, rtol=8e-6)
    assert all(torch.equal(value, getattr(actual, field))
               for value, field in zip(native(**sample, return_dict=False), ("state_preds", "action_preds", "return_preds")))
