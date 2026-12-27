# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""Tetra runtime kernel contract.

The portable Tetra linear decodes its packed 48-bit words into a temporary
dense tile for the current GEMM and retains no dense weight.  These tests pin
the forward-dtype contract, the FP32 bias epilogue, the checkpoint buffer
set, and the absence of a persistent decoded cache.
"""

import pytest
import torch
import torch.nn as nn

from gptqmodel.models._const import DEVICE
from gptqmodel.nn_modules.qlinear.tetra_torch import TetraLinear
from gptqmodel.quantization.config import METHOD, TetraConfig
from gptqmodel.quantization.tetra import Tetra, TetraQuantResult
from gptqmodel.utils.backend import BACKEND


DTYPES = (torch.float16, torch.bfloat16, torch.float32)
FLOAT_BUFFERS = (
    "row_scales",
    "gain_centroids",
    "rotation_signs",
    "rotation_small",
    "tail",
    "bias",
)


def _device():
    if torch.cuda.is_available():
        return torch.device("cuda:0")
    return torch.device("cpu")


def _devices():
    devices = ["cpu"]
    if torch.cuda.is_available():
        devices.append("cuda:0")
    return devices


def _quantize(in_features=120, out_features=64, seed=0):
    torch.manual_seed(seed)
    layer = nn.Linear(in_features, out_features, bias=True)
    weight = layer.weight.data.float()
    generator = torch.Generator().manual_seed(seed + 1)
    hessian = torch.randn(in_features, in_features, generator=generator)
    hessian = hessian @ hessian.t() / in_features + torch.eye(in_features)
    task = Tetra(layer, TetraConfig(search_effort="fast", percdamp=0.05))
    task.nsamples = 256
    result, loss = task.quantize_weight(weight, hessian)
    return layer, result, loss


def _build(linear, result, dtype):
    module = TetraLinear(
        bits=2,
        in_features=linear.in_features,
        out_features=linear.out_features,
        bias=linear.bias is not None,
        register_buffers=False,
        backend=BACKEND.TETRA_TORCH,
        dtype=dtype,
    )
    module.pack(linear=linear, tetra_result=result)
    return module


def _minimal_module(in_features=50, out_features=2):
    return TetraLinear(
        bits=2,
        in_features=in_features,
        out_features=out_features,
        bias=False,
        backend=BACKEND.TETRA_TORCH,
    )


@pytest.mark.parametrize("dtype", DTYPES)
def test_forward_dtype_and_bias_epilogue(dtype):
    device = _device()
    linear, result, _ = _quantize()
    module = _build(linear, result, dtype).to(device)
    x = torch.randn(5, linear.in_features, device=device, dtype=dtype)
    out = module(x)
    assert out.dtype == dtype
    assert out.shape == (5, linear.out_features)

    # Independent oracle: the wide reduction of the decoded weight plus one
    # bias add, rounded once to the public dtype.
    reference = torch.nn.functional.linear(
        x.float(),
        result.quantized_weight.float().to(device),
        linear.bias.float().to(device),
    ).to(dtype)
    torch.testing.assert_close(out, reference, rtol=2e-3, atol=2e-3)

    # A second forward in the same dtype stays correct and keeps the packed
    # payload unchanged.
    before = module.codes.clone()
    out2 = module(x)
    torch.testing.assert_close(out2, out, rtol=0, atol=0)
    assert torch.equal(module.codes, before)


@pytest.mark.parametrize("dtype", (torch.bfloat16, torch.float16))
@pytest.mark.parametrize("in_features", (120, 125))
def test_whole_module_dtype_cast_before_first_forward(dtype, in_features):
    device = _device()
    linear, result, _ = _quantize(in_features=in_features, out_features=8)
    module = _build(linear, result, dtype)
    stored = {
        name: getattr(module, name).clone()
        for name in FLOAT_BUFFERS
        if getattr(module, name, None) is not None
    }

    # This is the whole-model cast a BF16/FP16 load performs before the first
    # kernel forward. Tetra decodes, rotates and adds the bias in FP32, so the
    # cast may move the storage but must not narrow it.
    module = module.to(device=device, dtype=dtype)
    for name, expected in stored.items():
        actual = getattr(module, name)
        assert actual.dtype == expected.dtype, name
        assert torch.equal(actual.cpu(), expected), name

    x = torch.randn(4, in_features, device=device, dtype=dtype)
    out = module(x)
    assert out.dtype == dtype
    reference = torch.nn.functional.linear(
        x.float(),
        result.quantized_weight.float().to(device),
        linear.bias.float().to(device),
    ).to(dtype)
    torch.testing.assert_close(out, reference, rtol=2e-3, atol=2e-3)


def test_whole_module_dtype_cast_after_first_forward_is_rejected():
    module = TetraLinear(bits=2, in_features=25, out_features=2, bias=False)
    module(torch.zeros(1, 25, dtype=torch.float32))
    with pytest.raises(RuntimeError, match="frozen after the first forward"):
        module.to(torch.bfloat16)
    # The lock is checked before any buffer changes dtype.
    assert module.rotation_small.dtype == torch.float32


@pytest.mark.parametrize(
    "amp_dtype,value,bias,expected",
    [(torch.bfloat16, 257.0, -256.0, 1.0), (torch.float16, 65520.0, -65504.0, 16.0)],
)
def test_fp32_epilogue_under_autocast(amp_dtype, value, bias, expected):
    device = _device()
    # One zero codeword and one exact tail column, with identity rotation.
    module = TetraLinear(bits=2, in_features=25, out_features=1, bias=True)
    module.tail.fill_(value)
    module.bias.fill_(bias)
    module.to(device)
    x = torch.zeros(2, 25, dtype=amp_dtype, device=device)
    x[:, -1] = 1
    reference = torch.full((2, 1), expected, dtype=x.dtype, device=device)
    torch.testing.assert_close(module(x), reference, rtol=0, atol=0)

    with torch.autocast(device.type, dtype=amp_dtype):
        output = module(x)
        assert torch.is_autocast_enabled(device.type)
    torch.testing.assert_close(output, reference, rtol=0, atol=0)


def test_forward_rejects_a_second_dtype():
    device = _device()
    linear, result, _ = _quantize()
    module = _build(linear, result, torch.float16).to(device)
    module(torch.randn(2, linear.in_features, device=device, dtype=torch.float16))
    with pytest.raises(Exception):
        module(torch.randn(2, linear.in_features, device=device, dtype=torch.bfloat16))


def test_no_persistent_dense_weight():
    device = _device()
    linear, result, _ = _quantize()
    module = _build(linear, result, torch.float16).to(device)
    module(torch.randn(2, linear.in_features, device=device, dtype=torch.float16))
    # Only the declared packed buffers may remain; no attribute holds a dense
    # decoded weight after the forward returns.
    allowed = {
        "codes",
        "row_scales",
        "gain_centroids",
        "tail",
        "rotation_signs",
        "rotation_small",
        "bias",
    }
    for name, value in module.__dict__.items():
        if isinstance(value, torch.Tensor) and value.dim() == 2 and value.shape == (
            module.out_features,
            module.in_features,
        ):
            pytest.fail(f"TetraLinear retained a dense weight in `{name}`")
    for name, buffer in module.named_buffers():
        assert name.split(".")[0] in allowed
    assert module.clear_weight_cache() is None


@pytest.mark.parametrize("device", _devices())
@pytest.mark.parametrize("rows", (1, 7))
def test_forward_decodes_bounded_tiles_for_decode_and_prefill(device, rows):
    # Shrink both budgets so the same test exercises the tile loop on a CPU
    # and on an accelerator, including hosts that expose a GPU.
    device = torch.device(device)
    linear, result, _ = _quantize(in_features=125, out_features=66)
    module = _build(linear, result, torch.float32).to(device)
    # 125 columns -> five 24-wide blocks. A 576-value budget decodes four
    # rows per tile, so 66 rows also exercise a partial final tile. The
    # thread cap is raised so the test forces the CPU tile loop on any host.
    module.DECODE_TILE_VALUES = 24 * 24
    module.DECODE_TILE_VALUES_ACCEL = 24 * 24
    module.DECODE_TILE_MAX_THREADS = 1 << 30

    full_calls = []
    original_full = module._decode_weights

    def tracked_full():
        full_calls.append(1)
        return original_full()

    module._decode_weights = tracked_full

    rows_seen = []
    original_rows = getattr(type(module), "_decode_rows", None)
    if original_rows is not None:
        def tracked_rows(self, start, end):
            rows_seen.append((start, end))
            return original_rows(self, start, end)

        module._decode_rows = tracked_rows.__get__(module, type(module))

    x = torch.randn(rows, linear.in_features, device=device, dtype=torch.float32)
    out = module(x)

    # Independent oracle: the quantizer's reconstruction, not the module's
    # own decode, in the original (unrotated) feature order.
    reference = torch.nn.functional.linear(
        x,
        result.quantized_weight.float().to(device),
        linear.bias.float().to(device) if linear.bias is not None else None,
    )
    torch.testing.assert_close(out, reference, rtol=2e-3, atol=2e-3)

    assert not full_calls, "forward decoded the whole layer at once"
    assert original_rows is not None, "TetraLinear must decode bounded row tiles"
    assert rows_seen == [
        (start, min(start + 4, module.out_features))
        for start in range(0, module.out_features, 4)
    ]
    assert rows_seen[0][0] == 0
    assert rows_seen[-1][1] == module.out_features


@pytest.mark.parametrize("device", _devices())
def test_decode_rows_matches_full_decode_slices(device):
    linear, result, _ = _quantize(in_features=125, out_features=66)
    module = _build(linear, result, torch.float32).to(torch.device(device))
    full = module._decode_weights()
    for start, end in ((0, 4), (4, 8), (64, 66)):
        # The CPU tile decode fuses the gain and row scale, so it may differ
        # from the reference full decode by one rounding step. Accelerator
        # tiles use the full decode's vectorized gather and match exactly.
        torch.testing.assert_close(
            module._decode_rows(start, end), full[start:end], rtol=1e-6, atol=1e-6
        )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a CUDA or ROCm GPU")
def test_accelerated_tiles_use_the_vectorized_decoder(monkeypatch):
    linear, result, _ = _quantize(in_features=125, out_features=66)
    module = _build(linear, result, torch.float32).to(torch.device("cuda:0"))
    module.DECODE_TILE_VALUES_ACCEL = 24 * 24

    def forbidden(*args, **kwargs):
        raise AssertionError("accelerator tiles must use the vectorized decoder")

    def forbidden_full(self):
        raise AssertionError("accelerator forward must not decode the whole layer")

    monkeypatch.setattr(TetraLinear, "decode_weights", staticmethod(forbidden))
    monkeypatch.setattr(TetraLinear, "_decode_weights", forbidden_full)
    x = torch.randn(3, linear.in_features, device="cuda", dtype=torch.float32)
    out = module(x)
    reference = torch.nn.functional.linear(
        x,
        result.quantized_weight.float().to(x.device),
        linear.bias.float().to(x.device),
    )
    torch.testing.assert_close(out, reference, rtol=2e-3, atol=2e-3)


def test_tail_columns_stay_exact():
    # A width that is not a multiple of 24 keeps the tail unquantized; it only
    # absorbs the earlier blocks' error feedback.
    linear, result, _ = _quantize(in_features=120, out_features=64)
    assert result.tail.shape == (64, 0)
    linear, result, _ = _quantize(in_features=125, out_features=64)
    assert result.tail.shape == (64, 5)
    quantized = result.quantized_weight.float()
    # The tail is never quantized: the rotated reconstruction reproduces the
    # stored tail exactly.
    from gptqmodel.quantization.tetra import TetraRotation

    rotation = TetraRotation(125, 1234)
    torch.testing.assert_close(
        rotation.apply_rows(quantized)[:, 120:],
        result.tail,
        rtol=0,
        atol=1e-5,
    )


@pytest.mark.parametrize("in_features", [120, 125])
def test_checkpoint_state_dict_round_trip(in_features):
    device = _device()
    linear, result, _ = _quantize(in_features=in_features)
    module = _build(linear, result, torch.float16).to(device)
    state = {key: value.clone() for key, value in module.state_dict().items()}
    required = set(module.CHECKPOINT_REQUIRED_BUFFERS)
    if in_features % 24 == 0:
        required.remove("tail")
    assert state.keys() == required
    twin = _build(linear, result, torch.float16).to(device)
    twin.load_state_dict(state)
    x = torch.randn(3, linear.in_features, device=device, dtype=torch.float16)
    torch.testing.assert_close(twin(x), module(x), rtol=0, atol=0)


@pytest.mark.parametrize(
    "buffer_name",
    ("row_scales", "gain_centroids", "rotation_signs", "rotation_small", "tail"),
)
@pytest.mark.parametrize("bad", (float("nan"), float("inf"), float("-inf")))
def test_post_init_rejects_non_finite_metadata(buffer_name, bad):
    module = _minimal_module()
    module.post_init()

    getattr(module, buffer_name).view(-1)[0] = bad
    with pytest.raises(ValueError, match=rf"buffer `{buffer_name}`"):
        module.post_init()


@pytest.mark.parametrize(
    "buffer_name,value",
    (
        ("row_scales", 0.0),
        ("row_scales", -1.0),
        ("gain_centroids", 0.0),
        ("gain_centroids", -1.0),
        ("rotation_signs", 0.0),
        ("rotation_signs", 2.0),
        ("rotation_small", 2.0),
        ("rotation_small", -2.0),
    ),
)
def test_post_init_rejects_out_of_range_metadata(buffer_name, value):
    module = _minimal_module()
    getattr(module, buffer_name).view(-1)[0] = value
    with pytest.raises(ValueError, match=rf"buffer `{buffer_name}`"):
        module.post_init()


def test_checkpoint_load_rejects_non_finite_row_scale():
    module = _minimal_module()
    state = {key: value.clone() for key, value in module.state_dict().items()}
    state["row_scales"][0] = float("nan")

    twin = _minimal_module()
    twin.load_state_dict(state)
    with pytest.raises(ValueError, match="buffer `row_scales`"):
        twin.post_init()


def test_pack_rejects_non_finite_metadata():
    module = _minimal_module(in_features=48, out_features=4)
    result = TetraQuantResult(
        codes=torch.zeros((4, 2, 6), dtype=torch.uint8),
        row_scales=torch.full((4,), float("nan")),
        gain_centroids=torch.ones(2),
        tail=torch.zeros((4, 0)),
        rotation_signs=torch.ones(48),
        rotation_small=torch.eye(3),
        rotation_m=16,
        rotation_k=3,
    )
    with pytest.raises(ValueError, match="buffer `row_scales`"):
        module.pack(linear=None, tetra_result=result)


def test_declares_expected_device_families():
    assert DEVICE.CUDA in TetraLinear.SUPPORTS_DEVICES
    assert DEVICE.ROCM in TetraLinear.SUPPORTS_DEVICES
    assert TetraLinear.SUPPORTS_BITS == [2]
    assert TetraLinear.SUPPORTS_METHODS == [METHOD.TETRA]


def test_validate_rejects_an_oversized_odd_rotation_factor():
    ok, error = TetraLinear.validate(
        bits=2, in_features=257, out_features=2, pack_dtype=torch.int32
    )
    assert not ok
    assert isinstance(error, NotImplementedError)
    assert "odd rotation factor" in str(error)

    ok, error = TetraLinear.validate(
        bits=2, in_features=255, out_features=2, pack_dtype=torch.int32
    )
    assert ok, error

    # Construction validates before allocating the dense rotation payload.
    with pytest.raises(NotImplementedError, match="odd rotation factor"):
        TetraLinear(bits=2, in_features=257, out_features=2, bias=False)

    module = TetraLinear(bits=2, in_features=255, out_features=2, bias=False)
    assert module.rotation_k == 255
    assert module.rotation_small.shape == (255, 255)
