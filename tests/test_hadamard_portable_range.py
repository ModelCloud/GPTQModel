# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import math

import pytest
import torch

from gptqmodel.quantization.rotation import hadamard_utils as had


def _walsh_oracle(x: torch.Tensor, scale: float) -> torch.Tensor:
    """Independent FP64 unnormalized Walsh transform scaled by ``scale``."""
    width = x.shape[-1]
    columns = torch.arange(width, dtype=torch.int64)
    products = columns[:, None] & columns[None, :]
    parity = torch.zeros_like(products)
    for bit in range(width.bit_length() - 1):
        parity ^= (products >> bit) & 1
    matrix = (1 - 2 * parity).double()
    return (x.detach().cpu().double() @ matrix) * float(scale)


@pytest.mark.parametrize("width", [8192, 16384])
@pytest.mark.parametrize("amplitude", [8.0, -8.0])
def test_portable_hadamard_half_precision_constant_row_stays_finite(width, amplitude):
    """The pre-normalization DC sum can exceed FP16 even when the result cannot."""
    x = torch.full((1, width), amplitude, dtype=torch.float16)
    scale = 1.0 / math.sqrt(width)

    actual = had._TorchHadamardTransform.hadamard_transform(x, scale)

    assert actual.dtype == torch.float16
    assert torch.isfinite(actual).all()
    expected_dc = torch.tensor(amplitude * math.sqrt(width), dtype=torch.float16)
    assert actual[0, 0] == expected_dc
    assert torch.count_nonzero(actual[0, 1:]) == 0


@pytest.mark.parametrize("backend_name", ["_TorchHadamardTransform", "_TritonHadamardTransform"])
def test_online_hadamard_half_precision_does_not_overflow(backend_name, monkeypatch):
    """Both fallback wrappers route the CPU half-precision case through the fix."""
    backend = getattr(had, backend_name)()
    monkeypatch.setattr(had, "fast_hadamard_transform", backend)
    x = torch.full((2, 8192), 8.0, dtype=torch.float16)

    actual = had.apply_online_hadamard(x, True, False, None, 1)

    assert actual.dtype == torch.float16
    assert torch.isfinite(actual).all()
    expected_dc = torch.tensor(8.0 * math.sqrt(8192), dtype=torch.float16)
    torch.testing.assert_close(actual[:, 0], expected_dc.expand(2), rtol=0, atol=0)
    assert torch.count_nonzero(actual[:, 1:]) == 0


@pytest.mark.parametrize(
    ("dtype", "rtol", "atol"),
    [
        (torch.float16, 2e-3, 2e-3),
        (torch.bfloat16, 2e-2, 2e-2),
        # FP32 control: butterfly summation order differs from the matmul oracle.
        (torch.float32, 2e-4, 2e-4),
    ],
)
def test_portable_hadamard_matches_fp64_walsh_oracle(dtype, rtol, atol):
    torch.manual_seed(3827)
    x = (torch.rand(4, 256, dtype=torch.float64) * 500 - 250).to(dtype)
    scale = 1.0 / math.sqrt(x.shape[-1])

    actual = had._TorchHadamardTransform.hadamard_transform(x, scale)
    expected = _walsh_oracle(x, scale).to(dtype)

    assert actual.dtype == dtype
    torch.testing.assert_close(actual, expected, rtol=rtol, atol=atol)


def test_input_hadamard_preserves_llama_output_bias_on_reload():
    from gptqmodel.models.module_plan import ModulePlan
    from gptqmodel.models.ports.native.llama.modeling_llama import LlamaConfig, LlamaForCausalLM
    from gptqmodel.quantization.rotation.rotation import rotate_ov_proj

    config = LlamaConfig(
        vocab_size=16, hidden_size=16, intermediate_size=32, num_hidden_layers=1,
        num_attention_heads=2, num_key_value_heads=2, attention_bias=True,
    )
    model = LlamaForCausalLM(config).eval()
    layer = model.model.layers[0]
    plan = ModulePlan.from_tree(["model", "layers", "#", {"self_attn": ("v:0:v", "out:1:o")}])
    bias = torch.arange(16, dtype=torch.float32) / 8
    with torch.no_grad():
        layer.self_attn.out.bias.copy_(bias)
        layer.self_attn.v.bias.fill_(1)
        rotate_ov_proj(layer, 2, 8, plan, "self_attn")

    restored = LlamaForCausalLM(config)
    restored.load_state_dict(model.state_dict())
    attention = restored.model.layers[0].self_attn
    torch.testing.assert_close(attention.out.bias, bias, rtol=0, atol=0)
    expected_v = torch.zeros(2, 8)
    expected_v[:, 0] = math.sqrt(8)
    torch.testing.assert_close(attention.v.bias.view(2, 8), expected_v)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("case", ["overflow", "output_overflow", "wide_cancellation", "subnormal"])
def test_online_hadamard_keeps_finite_normalized_values(device, dtype, case, monkeypatch):
    if device == "cuda":
        if not (torch.cuda.is_available() and torch.cuda.is_bf16_supported()):
            pytest.skip("requires a CUDA runtime with BF16 support")
        from gptqmodel.utils.hadamard import hadamard_available

        assert hadamard_available(), "native Hadamard kernel must build for this CUDA test"
        monkeypatch.setattr(had, "fast_hadamard_transform", had._FastHadamardTransform())
    huge = 2.0**126
    small = 2.0**-130
    if case == "overflow":
        values = [huge] * 4
    elif case == "output_overflow":
        values = [huge] * 16
    elif case == "wide_cancellation":
        values = [huge] * 4 + [-huge] * 4 + [small] * 4 + [0.0] * 4
    else:
        values = [small] * 16
    x = torch.tensor([values, [1.0] * len(values)], dtype=dtype, device=device)
    expected = _walsh_oracle(x, 1.0 / math.sqrt(x.shape[-1])).to(x.dtype)
    if case == "wide_cancellation":
        assert expected[0, 0] == small
        assert expected[0, 8] == -small
    if case == "output_overflow":
        assert torch.isposinf(expected[0, 0])
    else:
        assert torch.isfinite(expected).all()

    actual = had.apply_online_hadamard(x, True, False, None, 1)

    assert actual.dtype == x.dtype
    torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=0)


def test_native_hadamard_graph_replay_handles_new_overflowing_inputs(monkeypatch):
    from tests.accelerator_gates import requires_nvidia_cuda

    if not (requires_nvidia_cuda() and torch.cuda.is_bf16_supported()):
        pytest.skip("requires NVIDIA CUDA with BF16 support")
    from gptqmodel.utils.hadamard import hadamard_available

    assert hadamard_available(), "native Hadamard kernel must build for this CUDA test"
    monkeypatch.setattr(had, "fast_hadamard_transform", had._FastHadamardTransform())
    x = torch.ones((1, 16), dtype=torch.bfloat16, device="cuda")
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        had.apply_online_hadamard(x, True, False, None, 1)
    torch.cuda.current_stream().wait_stream(stream)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        actual = had.apply_online_hadamard(x, True, False, None, 1)

    huge = 2.0**126
    small = 2.0**-130
    values = [huge] * 4 + [-huge] * 4 + [small] * 4 + [0.0] * 4
    x.copy_(torch.tensor([values], dtype=x.dtype))
    graph.replay()
    expected = _walsh_oracle(x, 0.25).to(x.dtype)
    torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=0)


@pytest.mark.skipif(not torch.cuda.is_available() or torch.version.hip is not None, reason="NVIDIA CUDA required")
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize("k,inner", [(3, 8), (12, 256), (43, 256)])
def test_cuda_mixed_repair_matches_walsh(dtype, k, inner):
    pytest.importorskip("cuda.bindings.nvrtc")
    if torch.cuda.get_device_capability()[0] < 8:
        pytest.skip("SM80 required")
    from gptqmodel_torch.hadamard_cuda import repair_mixed_output

    torch.manual_seed(23)
    x = torch.randn(3, k, inner, dtype=dtype, device="cuda")
    factor = torch.randn(k, k, dtype=dtype, device="cuda").T
    scale = 1 / math.sqrt(k * inner)
    reference = (factor.cpu().double() @ _walsh_oracle(x, scale)).to(dtype)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        out = torch.full_like(x, -3)
        out[:, 0, :4] = torch.inf
        out[:, -1, -1] = torch.nan
        assert repair_mixed_output(x, factor, out, scale) is out
    torch.cuda.current_stream().wait_stream(stream)
    expected = torch.full_like(reference, -3)
    expected[:, 0, :4] = reference[:, 0, :4]
    expected[:, -1, -1] = reference[:, -1, -1]
    torch.testing.assert_close(out.cpu(), expected)
    assert repair_mixed_output(x, factor, out.transpose(1, 2), scale) is None
