# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
import pytest
import torch

from gptqmodel_nfx.cuda import NfxCudaLinear
from gptqmodel_nfx.hip import NfxHipLinear


@pytest.fixture
def layer_cls():
    if not torch.cuda.is_available():
        pytest.skip("requires an Ada or RDNA4 GPU")
    pytest.importorskip("triton")
    if torch.version.hip:
        if torch.cuda.get_device_properties(0).gcnArchName.split(":")[0] not in ("gfx1200", "gfx1201"):
            pytest.skip("requires an Ada or RDNA4 GPU")
        return NfxHipLinear
    if torch.cuda.get_device_capability(0) != (8, 9):
        pytest.skip("requires an Ada or RDNA4 GPU")
    return NfxCudaLinear


def test_compensated_forward_and_canonical_checkpoint(layer_cls):
    g = torch.Generator().manual_seed(7639)
    weight = torch.randn(128, 256, generator=g)
    weight[0, 0] = 2.0 ** -25
    bias = torch.randn(128, generator=g)
    x = torch.randn(2, 64, 256, generator=g).cuda()
    layer = layer_cls.from_weight(weight, bias, fp32_mode="compensated")
    assert layer.packed is None and layer.escapes is None
    assert torch.equal(layer.decode().view(torch.int32).cpu(), weight.view(torch.int32))
    native = layer_cls.from_weight(weight, bias)
    state = layer.state_dict()
    assert state.keys() == native.state_dict().keys()
    for key, tensor in native.state_dict().items():
        assert torch.equal(tensor, state[key])
    reference = torch.nn.functional.linear(x.double(), weight.cuda().double(), bias.cuda().double())
    with torch.no_grad():
        prediction = layer(x)
    assert prediction.dtype == torch.float32
    assert ((prediction - reference).norm() / reference.norm()).item() < 2e-6

    unsafe = weight * 256
    unsafe[1, 0] = float("inf")
    with torch.no_grad():
        unsafe_layer = layer_cls.from_weight(unsafe, bias)
    layer.load_state_dict(unsafe_layer.state_dict())
    assert layer.packed is not None and layer._plane_high is None
    assert torch.equal(layer.decode().view(torch.int32).cpu(), unsafe.view(torch.int32))
    layer.load_state_dict(state)
    assert layer.packed is None
    assert torch.equal(layer.decode().view(torch.int32).cpu(), weight.view(torch.int32))


def test_compensated_mode_fused_override(layer_cls):
    weight = torch.ones(64, 64)
    layer = layer_cls.from_weight(weight, fp32_mode="compensated", fast=False)
    assert layer.packed is not None and layer._plane_high is None
    x = torch.ones(1, 64, device="cuda")
    torch.testing.assert_close(layer(x), 64 * x)
    with pytest.raises(ValueError, match="requires NF28"):
        layer_cls.from_weight(weight.double(), fp32_mode="compensated")


def test_planes_move_between_devices_and_export_cpu_checkpoint(layer_cls):
    import io

    weight = torch.randn(64, 128, generator=torch.Generator().manual_seed(34))
    layer = layer_cls.from_weight(weight, fp32_mode="compensated").cpu()
    assert layer._plane_high.device.type == "cpu"
    assert torch.equal(layer.decode().view(torch.int32), weight.view(torch.int32))
    stream = io.BytesIO()
    torch.save(layer.state_dict(), stream)
    stream.seek(0)
    restored = torch.load(stream, map_location="cpu", weights_only=True)
    ordinal = 1 if torch.cuda.device_count() > 1 else 0
    layer.load_state_dict(restored)
    assert layer.packed is not None
    layer.to(f"cuda:{ordinal}")
    assert torch.equal(layer.decode().cpu().view(torch.int32), weight.view(torch.int32))
    x = torch.ones(1, 128, device=f"cuda:{ordinal}")
    torch.testing.assert_close(layer(x).cpu(), weight.sum(dim=1, keepdim=True).T, rtol=1e-5, atol=1e-5)


def test_compensated_grad_autocast_and_extreme_activations(layer_cls):
    g = torch.Generator().manual_seed(95)
    w = torch.randn(64, 64, generator=g).cuda()
    layer = layer_cls.from_weight(w, fp32_mode="compensated")
    x = torch.randn(5, 64, generator=g).cuda().requires_grad_()
    layer(x).sum().backward()
    torch.testing.assert_close(x.grad, w.sum(dim=0).expand_as(x), rtol=1e-5, atol=6e-6)
    with torch.autocast("cuda", dtype=torch.float16), torch.no_grad():
        out = layer(x)
    assert out.dtype == torch.float32
    torch.testing.assert_close(out, x @ w.T, rtol=1e-5, atol=6e-6)
    x = x.detach()
    x[0, 0] = 2.0 ** 60
    x[1, 1] = 2.0 ** -100
    x[2, 2] = float("inf")
    x[3, 3] = float("nan")
    torch.testing.assert_close(layer(x), x @ w.T, rtol=1e-5, atol=6e-6, equal_nan=True)


def test_default_layout_prepares_once_across_decode_and_prefill(layer_cls):
    # A single exact in-window exponent keeps this real dispatch fixture inexpensive to encode.
    weight = torch.ones(4096, 4096)
    layer = layer_cls.from_weight(weight)
    assert layer.fp32_mode == "auto"
    checkpoint = layer.state_dict()
    x = torch.ones(64, 4096, device="cuda")
    torch.testing.assert_close(layer(x), x * 4096)
    assert layer.packed is None
    torch.testing.assert_close(layer(x[:1]), x[:1] * 4096)
    layer.load_state_dict(checkpoint)
    torch.testing.assert_close(layer(x[:1]), x[:1] * 4096)
    assert layer.packed is not None
    torch.testing.assert_close(layer(x), x * 4096)
    assert layer.packed is None
    high = layer._plane_high
    torch.testing.assert_close(layer(x[:1]), x[:1] * 4096)
    assert layer._plane_high is high

    layer.load_state_dict(checkpoint)
    torch.testing.assert_close(layer(x[:1]), x[:1] * 4096)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        replayed = layer(x[:1])
    torch.testing.assert_close(layer(x), x * 4096)
    assert layer.packed is not None
    x[0].mul_(2)
    graph.replay()
    torch.testing.assert_close(replayed, x[:1] * 4096)


def test_compensated_weight_scale_preserves_tiny_values(layer_cls):
    weight = torch.ones(64, 128)
    weight[:, 0] = 2.0**-27
    weight[0, 1] = 7.5
    layer = layer_cls.from_weight(weight, fp32_mode="compensated")
    assert layer.packed is None and layer._plane_weight_scale == 8192
    assert torch.equal(layer.decode().cpu().view(torch.int32), weight.view(torch.int32))
    # Exercise both the split-K and single-kernel CUDA paths; ROCm uses split-K.
    for rows in (16, 256):
        x = torch.zeros(rows, 128, device="cuda")
        x[:, 0] = 1
        torch.testing.assert_close(layer(x), weight[:, 0].cuda().expand(rows, -1), rtol=0, atol=0)


@pytest.mark.parametrize("rows", [16, 32])
def test_small_prefill_recomputes_unsafe_rows_across_partitions(layer_cls, rows):
    if torch.version.hip:
        pytest.skip("Ada two-pass prefill")
    weight = torch.ones(4096, 4096)
    bias = torch.full((4096,), 2.)
    layer = layer_cls.from_weight(weight, bias)
    x = torch.ones(rows, 4096, device="cuda")
    x[0].zero_()
    x[0, 0], x[0, 2048], x[0, -1] = 2.**80, -(2.**80), 3.
    x[1, -1] = float("nan")
    expected = torch.full_like(x, 4098.)
    expected[0].fill_(5.)
    expected[1].fill_(float("nan"))
    torch.testing.assert_close(layer(x), expected, rtol=0, atol=0, equal_nan=True)


def test_staged_upload_rolls_back_and_preserves_caller_storage(layer_cls, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event

    from gptqmodel_nfx._nf28_planes import NF28Planes

    # A short output width exercises the same 8192-wide host upload without a full projection.
    layer = layer_cls.from_weight(torch.ones(64, 8192))
    layer._auto_pending = True
    original = layer.packed
    expected = original.cpu()
    x = torch.ones(16, 8192, device="cuda")
    uploading, reading, resume = Event(), Event(), Event()

    def read_checkpoint():
        reading.set()
        return layer.state_dict()

    def fail_upload(planes, device):
        assert planes.high.device.type == "cpu"
        uploading.set()
        assert resume.wait(60)
        raise RuntimeError("simulated upload failure")

    with monkeypatch.context() as patch, ThreadPoolExecutor(max_workers=2) as executor:
        patch.setattr(NF28Planes, "upload", fail_upload)
        projection = executor.submit(layer, x)
        try:
            assert uploading.wait(60)
            checkpoint = executor.submit(read_checkpoint)
            assert reading.wait(60)
        finally:
            resume.set()
        with pytest.raises(RuntimeError, match="simulated upload failure"):
            projection.result()
        saved = checkpoint.result()["packed"]
        assert saved.device == x.device and torch.equal(saved.cpu(), expected)
    assert layer.packed.device == x.device and layer._auto_pending
    torch.testing.assert_close(layer(x), torch.full((16, 64), 8192., device=x.device), rtol=0., atol=0.)
    assert torch.equal(original.cpu(), expected) and layer.packed is None
    assert layer._plane_high.untyped_storage().data_ptr() == layer._plane_tail.untyped_storage().data_ptr()
