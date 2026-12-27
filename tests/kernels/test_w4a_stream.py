# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Independent numeric checks for scale-aware activation transport."""

import pytest
import torch

from gptqmodel.nn_modules.qlinear.w4a_activation import W4AActivation, pack_activation
from gptqmodel.nn_modules.qlinear.w4a_floatx import W4AFP8Linear
from gptqmodel.nn_modules.qlinear.w4a_nvfp4 import W4ANVFP4Linear
from tests.kernels.test_w4afp8_gb10 import _assert_native_gemm_close
from tests.w4a_hardware_marks import FP8_HARDWARE, GLUON_FP8, NVFP4_HARDWARE


def _independent_nvfp4_qdq(x: torch.Tensor, global_scale: torch.Tensor) -> torch.Tensor:
    global_scale = global_scale.float()
    values = x.float().reshape(*x.shape[:-1], x.shape[-1] // 16, 16)
    maxima = values.abs().amax(dim=-1)
    codebook = torch.tensor(
        (0., -1., 1., -2., 2., -4., 4., -.5, .5, -1.5, 1.5, -3., 3., -6., 6.),
        device=x.device,
    )
    best_error = torch.full_like(maxima, torch.inf)
    best_reconstructed = torch.zeros_like(values)
    best_values = torch.zeros_like(values)
    seeds = []

    def evaluate(local):
        scale = local[..., None] * global_scale
        nearest = (values[..., None] / scale[..., None] - codebook).abs().argmin(dim=-1)
        quantized = codebook[nearest]
        reconstructed = quantized * scale
        error = (reconstructed - values).square().sum(dim=-1)
        return quantized, reconstructed, error

    def refine(quantized):
        denominator = quantized.square().sum(dim=-1)
        optimal = (values * quantized).sum(dim=-1) / denominator.clamp_min(1.0)
        inverse = optimal / global_scale
        return torch.where(
            denominator > 0,
            inverse.clamp(min=2.0**-9, max=448.0),
            torch.ones_like(inverse),
        ).to(torch.float8_e4m3fn).float()

    for bound in (4.0, 6.0):
        local = torch.where(
            maxima > 0,
            (maxima / (bound * global_scale)).clamp(min=2.0**-9, max=448.0),
            torch.ones_like(maxima),
        ).to(torch.float8_e4m3fn).float()
        quantized, reconstructed, error = evaluate(local)
        seeds.append(quantized)
        use = error < best_error
        best_error = torch.where(use, error, best_error)
        best_reconstructed = torch.where(use[..., None], reconstructed, best_reconstructed)
        best_values = torch.where(use[..., None], quantized, best_values)
    for quantized in seeds:
        quantized, reconstructed, error = evaluate(refine(quantized))
        use = error < best_error
        best_error = torch.where(use, error, best_error)
        best_reconstructed = torch.where(use[..., None], reconstructed, best_reconstructed)
        best_values = torch.where(use[..., None], quantized, best_values)
    _quantized, reconstructed, error = evaluate(refine(best_values))
    return torch.where((error < best_error)[..., None], reconstructed, best_reconstructed).reshape_as(x)


@GLUON_FP8
@pytest.mark.parametrize("mode", [
    pytest.param("w4afp8", marks=FP8_HARDWARE),
    pytest.param("w4a_nvfp4", marks=NVFP4_HARDWARE),
])
@pytest.mark.parametrize("rows,width", [(1, 128), (7, 256), (129, 128)])
def test_encoded_activation_matches_independent_torch_oracle(mode, rows, width):
    generator = torch.Generator(device="cuda").manual_seed(222 + rows)
    x = torch.randn((rows, width), device="cuda", dtype=torch.bfloat16, generator=generator)
    x[0, :16] = 0
    if rows > 1:
        x[1, 0] = 400
    encoded = pack_activation(x, mode)
    assert isinstance(encoded, W4AActivation)
    assert encoded.shape == x.shape
    if mode == "w4afp8":
        assert encoded.codes.dtype == torch.float8_e4m3fn
        amax = x.float().abs().amax(dim=-1)
        reference_scale = torch.where(amax > 0, amax / 448.0, 1.0)
        reference_codes = (x.float() / reference_scale[:, None]).clamp(-448, 448).to(torch.float8_e4m3fn)
        torch.testing.assert_close(encoded.scales, reference_scale, rtol=1e-6, atol=1e-6)
        assert torch.equal(encoded.codes.view(torch.uint8), reference_codes.view(torch.uint8))
        expected = reference_codes.float() * reference_scale[:, None]
    else:
        assert encoded.codes.dtype == torch.float4_e2m1fn_x2
        assert encoded.global_scale.dtype == torch.float32
        expected = _independent_nvfp4_qdq(x, encoded.global_scale)
    torch.cuda.synchronize()
    torch.testing.assert_close(encoded.decode(torch.float32), expected, rtol=1e-6, atol=1e-6)


@GLUON_FP8
@pytest.mark.parametrize("mode,kernel", [
    pytest.param("w4afp8", W4AFP8Linear, marks=FP8_HARDWARE),
    pytest.param("w4a_nvfp4", W4ANVFP4Linear, marks=NVFP4_HARDWARE),
])
def test_prepacked_linear_matches_independent_torch_oracle(mode, kernel):
    k, n, rows = 256, 128, 3
    layer = kernel(bits=4, group_size=128, sym=True, desc_act=False,
                   in_features=k, out_features=n, bias=False).cuda()
    raw = (torch.arange(k, device="cuda")[:, None] + torch.arange(n, device="cuda")[None, :]) % 16
    shifts = (torch.arange(8, device="cuda", dtype=torch.int32) * 4)[None, :, None]
    layer.qweight.copy_((raw.reshape(k // 8, 8, n).to(torch.int32) << shifts).sum(dim=1))
    layer.qzeros.fill_(0x77777777)
    layer.scales[0].fill_(0.125)
    layer.scales[1].fill_(0.25)
    if mode == "w4a_nvfp4":
        layer.activation_global_scale.fill_(0.03125)
    layer.post_init()

    generator = torch.Generator(device="cuda").manual_seed(486)
    x = torch.randn((1, rows, k), device="cuda", dtype=torch.bfloat16, generator=generator)
    x[0, 0, :16] = 0
    encoded = pack_activation(x, mode)
    actual = layer(encoded)
    assert isinstance(actual, torch.Tensor)
    assert actual.shape == (1, rows, n)

    blocks = x.float().reshape(rows, k)
    if mode == "w4afp8":
        maxima = blocks.abs().amax(dim=-1, keepdim=True)
        token_scale = torch.where(maxima > 0, maxima / 448.0, torch.ones_like(maxima))
        xq = (blocks / token_scale).clamp(-448, 448).to(torch.float8_e4m3fn).float() * token_scale
    else:
        global_scale = torch.where(blocks.abs().amax() > 0, blocks.abs().amax() / 1792.0, 1.0)
        xq = _independent_nvfp4_qdq(blocks, global_scale)

    weight = raw.float() - 8
    reference = torch.zeros((rows, n), device="cuda", dtype=torch.float32)
    magnitude = torch.zeros((rows, n), device="cuda", dtype=torch.float32)
    for group in range(2):
        sl = slice(group * 128, (group + 1) * 128)
        reference += (xq[:, sl] @ weight[sl]) * layer.scales[group].float()
        magnitude += (xq[:, sl].abs() @ weight[sl].abs()) * layer.scales[group].float().abs()
    # The Linear returns the model dtype; round the oracle the same way so the
    # comparison tests the GEMM contract rather than the output cast.
    reference = reference.to(actual.dtype)
    torch.cuda.synchronize()
    _assert_native_gemm_close(actual.reshape(rows, n), reference, magnitude)


@GLUON_FP8
@pytest.mark.parametrize("mode,kernel", [
    pytest.param("w4afp8", W4AFP8Linear, marks=FP8_HARDWARE),
    pytest.param("w4a_nvfp4", W4ANVFP4Linear, marks=NVFP4_HARDWARE),
])
def test_rotated_prepacked_input_is_reencoded_before_gemm(monkeypatch, mode, kernel):
    """Online rotation consumes a carrier and produces a fresh hardware operand."""
    k = n = 128
    layer = kernel(
        bits=4, group_size=128, sym=True, desc_act=False,
        in_features=k, out_features=n, bias=False,
    ).cuda()
    raw = (torch.arange(k, device="cuda")[:, None] + torch.arange(n, device="cuda")[None, :]) % 16
    shifts = (torch.arange(8, device="cuda", dtype=torch.int32) * 4)[None, :, None]
    layer.qweight.copy_((raw.reshape(k // 8, 8, n).to(torch.int32) << shifts).sum(dim=1))
    layer.qzeros.fill_(0x77777777)
    layer.scales.fill_(0.125)
    if mode == "w4a_nvfp4":
        layer.activation_global_scale.fill_(0.03125)
    layer.post_init()

    x = torch.randn((1, 2, k), device="cuda", dtype=torch.bfloat16)
    encoded = pack_activation(x, mode)
    rotated_dense = encoded.decode(torch.float32).flip(-1)
    expected_input = pack_activation(rotated_dense, mode, model_dtype=encoded.model_dtype)

    monkeypatch.setattr(type(layer), "_apply_rotation_to_input", lambda _self, value: value.flip(-1))
    layer.online_full_had = True
    actual = layer(encoded)
    layer.online_full_had = False
    expected = layer(expected_input)

    torch.cuda.synchronize()
    torch.testing.assert_close(
        actual.float(), expected.float(), rtol=2e-3, atol=2e-3
    )


@GLUON_FP8
@FP8_HARDWARE
def test_activation_carrier_moves_as_a_single_operand():
    """Placement hooks must be able to re-home the carrier as one operand.

    ``send_to_device`` only relocates arguments that expose
    ``to``. A checkpoint sharded over several devices hands this operand to the
    next device's layer, so the carrier has to follow the module placement the
    way a plain tensor does; otherwise the next RMSNorm multiplies a cuda:0
    activation by a cuda:1 weight.
    """
    from gptqmodel.weight_loader import send_to_device

    generator = torch.Generator(device="cuda").manual_seed(909)
    x = torch.randn((3, 128), device="cuda", dtype=torch.bfloat16, generator=generator)
    carrier = pack_activation(x, "w4afp8", reference=x)
    # A hook on a layer that already owns the operand must not copy it.
    assert send_to_device(carrier, carrier.codes.device) is carrier

    moved = send_to_device(carrier, torch.device("cpu"))
    assert isinstance(moved, W4AActivation)
    assert moved.shape == carrier.shape and moved.mode == carrier.mode
    assert moved.model_dtype == carrier.model_dtype
    for value in (moved.codes, moved.scales, moved.reference):
        assert value.device.type == "cpu"
    assert torch.equal(moved.codes.view(torch.uint8), carrier.codes.view(torch.uint8).cpu())
    torch.testing.assert_close(moved.scales, carrier.scales.cpu(), rtol=0, atol=0)
    torch.testing.assert_close(moved.decode(torch.float32), carrier.decode(torch.float32).cpu(),
                               rtol=0, atol=0)


@GLUON_FP8
@FP8_HARDWARE
@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="requires two CUDA devices")
def test_sharded_layer_launches_kernels_on_its_own_device():
    """A layer placed on cuda:1 must pack and multiply with cuda:1 pointers.

    Triton launches into the current CUDA context, which stays cuda:0 while a
    checkpoint sharded over several devices runs later layers on cuda:1.
    Launching those kernels without switching context fails with "Pointer
    argument cannot be accessed from Triton (cpu tensor?)".
    """
    from gptqmodel.nn_modules.qlinear.w4a_triton import fp8_linear

    k, n, rows = 256, 128, 3
    layer = W4AFP8Linear(bits=4, group_size=128, sym=True, desc_act=False,
                         in_features=k, out_features=n, bias=False).cuda()
    raw = (torch.arange(k, device="cuda")[:, None] + torch.arange(n, device="cuda")[None, :]) % 16
    shifts = (torch.arange(8, device="cuda", dtype=torch.int32) * 4)[None, :, None]
    layer.qweight.copy_((raw.reshape(k // 8, 8, n).to(torch.int32) << shifts).sum(dim=1))
    layer.qzeros.fill_(0x77777777)
    layer.scales.fill_(0.125)
    layer.post_init()

    generator = torch.Generator(device="cuda").manual_seed(1717)
    x = torch.randn((rows, k), device="cuda", dtype=torch.bfloat16, generator=generator)
    expected = fp8_linear(x, layer.fp8_weight_operand(), layer.scales, None)

    sharded = layer.to("cuda:1")
    torch.cuda.set_device(0)
    assert torch.cuda.current_device() == 0
    actual = fp8_linear(x.to("cuda:1"), sharded.fp8_weight_operand(), sharded.scales, None)
    assert actual.device == torch.device("cuda:1")
    # The guard restores the ambient device once the launch is done.
    assert torch.cuda.current_device() == 0
    torch.cuda.synchronize()
    torch.testing.assert_close(actual.cpu(), expected.cpu(), rtol=0, atol=0)


@GLUON_FP8
@pytest.mark.parametrize("mode,kernel", [
    pytest.param("w4afp8", W4AFP8Linear, marks=FP8_HARDWARE),
    pytest.param("w4a_nvfp4", W4ANVFP4Linear, marks=NVFP4_HARDWARE),
])
def test_pre_rotated_carrier_is_consumed_without_second_rounding(monkeypatch, mode, kernel):
    """The MLP producer may rotate before creating the hardware operand."""
    k = n = 128
    layer = kernel(
        bits=4, group_size=128, sym=True, desc_act=False,
        in_features=k, out_features=n, bias=False,
    ).cuda()
    raw = (torch.arange(k, device="cuda")[:, None] + torch.arange(n, device="cuda")[None, :]) % 16
    shifts = (torch.arange(8, device="cuda", dtype=torch.int32) * 4)[None, :, None]
    layer.qweight.copy_((raw.reshape(k // 8, 8, n).to(torch.int32) << shifts).sum(dim=1))
    layer.qzeros.fill_(0x77777777)
    layer.scales.fill_(0.125)
    if mode == "w4a_nvfp4":
        layer.activation_global_scale.fill_(0.03125)
    layer.post_init()

    rotated = torch.randn((1, 2, k), device="cuda", dtype=torch.bfloat16)
    pre_rotated = pack_activation(rotated, mode, rotation_applied=True)
    ordinary = pack_activation(rotated, mode)
    monkeypatch.setattr(
        type(layer), "_apply_rotation_to_input",
        lambda _self, _value: (_ for _ in ()).throw(AssertionError("rotation repeated")),
    )
    layer.online_full_had = True
    actual = layer(pre_rotated)
    layer.online_full_had = False
    expected = layer(ordinary)

    torch.cuda.synchronize()
    torch.testing.assert_close(
        actual.float(), expected.float(), rtol=2e-3, atol=2e-3
    )



@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA"))])
@torch.inference_mode()
def test_w4a_replay_linear_preserves_fp32_carrier_under_autocast(device):
    from gptqmodel.models.ports.native.llama.modeling_llama import LlamaConfig, LlamaForCausalLM
    from gptqmodel.nn_modules.qlinear.w4a_llama_replay import install_w4a_llama_replay, round_w4a_replay_operand
    from gptqmodel.quantization.config import QuantizeConfig

    config = LlamaConfig(vocab_size=32, hidden_size=128, intermediate_size=256,
                         num_hidden_layers=1, num_attention_heads=4, num_key_value_heads=4)
    model = LlamaForCausalLM(config).eval().to(device=device, dtype=torch.bfloat16)
    query = model.model.layers[0].self_attn.q
    query.weight.zero_()
    query.weight[:, 0] = 1
    query.weight[:, 1] = -1.25
    install_w4a_llama_replay(model, QuantizeConfig(
        bits=4, group_size=128, sym=True, desc_act=False, activation={"mode": "w4afp8"},
    ))
    inputs = torch.zeros(1, 128, dtype=torch.float32, device=device)
    inputs[0, :3] = torch.tensor([1.256, 1.004, 448 * 1.004], device=device)
    carrier = round_w4a_replay_operand(inputs, "w4afp8")
    oracle = (carrier.double()[:, :1] - 1.25 * carrier.double()[:, 1:2]).to(torch.bfloat16)
    baseline = query(carrier)
    with torch.autocast(device, dtype=torch.bfloat16):
        actual = query(carrier)

    assert carrier.dtype == torch.float32
    assert baseline.dtype == actual.dtype == torch.bfloat16
    torch.testing.assert_close(baseline, oracle.expand_as(baseline), rtol=0, atol=1e-6)
    torch.testing.assert_close(actual, oracle.expand_as(actual), rtol=0, atol=1e-6)
