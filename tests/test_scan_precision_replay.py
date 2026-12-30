# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Exercise prefill and cached decode across the FP32 scan and residual boundaries."""

import pytest
import torch

from gptqmodel.models.ports.mamba_ssm import Mamba2Config, Mamba2ForCausalLM, MambaConfig, MambaForCausalLM
from gptqmodel.models.ports.native.falcon_h1.configuration_falcon_h1 import FalconH1Config
from gptqmodel.models.ports.native.falcon_h1.modeling_falcon_h1 import FalconH1Mixer
from gptqmodel_torch.mamba import _StateCache


@pytest.fixture(params=["cpu", "cuda"])
def device(request):
    if request.param == "cuda" and not (torch.cuda.is_available() and torch.cuda.is_bf16_supported()):
        pytest.skip("Requires CUDA BF16")
    return request.param


@pytest.mark.parametrize("family", ["mamba", "mamba2"])
@pytest.mark.parametrize("wide_residual", [False, True])
@torch.inference_mode()
def test_residual_precision_through_model_replay(family, wide_residual, device):
    torch.manual_seed(817)
    config = {
        "vocab_size": 96, "hidden_size": 32, "state_size": 8, "num_hidden_layers": 2,
        "expand": 2, "time_step_rank": 8, "residual_in_fp32": wide_residual,
    }
    if family == "mamba2":
        model = Mamba2ForCausalLM(Mamba2Config(**config, num_heads=4, head_dim=16, n_groups=2, chunk_size=4))
    else:
        model = MambaForCausalLM(MambaConfig(**config))
    model = model.eval().to(device=device, dtype=torch.bfloat16)
    tokens = torch.arange(12, device=device).reshape(2, 6)
    layers = model.backbone.layers
    outputs = []
    for layer in layers:
        # Make the state contribution observable after output rounding.
        layer.mixer.D.zero_()
        if family == "mamba2":
            layer.mixer.dt_bias.fill_(0.5)
            layer.mixer.norm.register_forward_pre_hook(lambda _, inputs: outputs.append(inputs[0]))
        layer.register_forward_hook(lambda _, inputs, result: outputs.append(result))
    replay = []
    for enabled in (False, True):
        outputs.clear()
        with torch.autocast(device, enabled=enabled, dtype=torch.bfloat16):
            prefill = model(input_ids=tokens[:, :-1], use_cache=True)
            decode = model(input_ids=tokens[:, -1:], cache=prefill.cache, use_cache=True)
        step = 2 if family == "mamba2" else 1
        assert len(outputs) == step * 4
        if step == 2:
            assert all(x.dtype == torch.float32 for x in outputs[::2])
        residual_dtype = torch.float32 if wide_residual else torch.bfloat16
        assert all(x.dtype == residual_dtype for x in outputs[step - 1::step])
        replay.append((*outputs, prefill.logits, decode.logits))
    torch.testing.assert_close(replay[1], replay[0], rtol=0, atol=0)


@pytest.mark.parametrize("norm_first", [False, True])
@torch.inference_mode()
def test_falcon_scan_replay(norm_first, device):
    torch.manual_seed(71)
    config = FalconH1Config(
        vocab_size=96, hidden_size=64, intermediate_size=128, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2, mamba_d_ssm=64,
        mamba_n_heads=8, mamba_d_head=8, mamba_n_groups=2, mamba_d_state=8,
        mamba_chunk_size=4, mamba_rms_norm=True, mamba_norm_before_gate=norm_first,
    )
    mixer = FalconH1Mixer(config, 0).eval().to(device=device, dtype=torch.bfloat16)
    x = torch.randn(2, 6, 64, device=device).bfloat16()
    captured = []
    mixer.norm.register_forward_pre_hook(lambda _, inputs: captured.append(inputs[0]))
    for enabled in (False, True):
        cache = _StateCache()
        with torch.autocast(device, enabled=enabled, dtype=torch.bfloat16):
            mixer(x[:, :-1], cache=cache)
            mixer(x[:, -1:], cache=cache)
        assert cache.get_recurrent_state(0).dtype == torch.float32
    assert len(captured) == 4
    assert all(value.dtype == torch.float32 for value in captured)
    torch.testing.assert_close(captured[2:], captured[:2], rtol=0, atol=0)


@torch.inference_mode()
def test_standalone_residual_keeps_bits_beyond_the_norm_input(device):
    from gptqmodel_torch.mamba import _Block, _Mixer

    config = {
        "model_type": "mamba", "hidden_size": 32, "layer_norm_epsilon": 1e-5,
        "residual_in_fp32": True, "intermediate_size": 64, "conv_kernel": 4,
        "time_step_rank": 4, "state_size": 4, "use_bias": False, "use_conv_bias": False,
    }
    torch.manual_seed(31)
    block = _Block(config, 0, None, _Mixer).to(device=device, dtype=torch.bfloat16)
    block.mixer.D.zero_()
    block.mixer.A_log.zero_()
    x = torch.linspace(-1, 1, 320, device=device).reshape(2, 5, 32)
    branch = block.norm(x.bfloat16())
    update = block.mixer(branch, None, None)
    expected = x + update
    assert not torch.equal(expected, x.bfloat16().float() + update)
    with torch.autocast(device, dtype=torch.bfloat16):
        actual = block(x, None, None)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
