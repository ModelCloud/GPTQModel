# SPDX-FileCopyrightText: 2026 Junhao Zhang
# SPDX-License-Identifier: Apache-2.0
"""Exercise signed grids with actual CUDA quantization, serialization and inference."""

import json

import pytest
import torch
from safetensors.torch import load_file, save_file

from gptqmodel import BACKEND
from gptqmodel.nn_modules.qlinear.marlin import MarlinLinear
from gptqmodel.nn_modules.qlinear.torch import TorchLinear
from gptqmodel.quantization import FORMAT
from tests.accelerator_gates import requires_nvidia_cuda
from tests.test_iterative_gptq_e2e import _make_tiny_model, _reload, _run
from tests.test_iterative_gptq_signed import _grid, _linear


pytestmark = pytest.mark.skipif(
    not requires_nvidia_cuda() or torch.cuda.get_device_capability()[0] < 8, reason="NVIDIA SM80+ required",
)


@pytest.mark.parametrize("bits,backend", [(3, BACKEND.TORCH), (4, BACKEND.TORCH), (4, BACKEND.MARLIN)])
@torch.no_grad()
def test_signed_cuda_grid(bits, backend):
    z, codes, idx, steps = _grid(bits)
    # All codes including -8 or -4 in a negative group. Exact binary
    # fractions isolate sign/packing errors from reduction rounding.
    expected = (codes - z) * steps[:, idx]
    src = torch.nn.Linear(256, 32, bias=False)
    src.weight.copy_(expected)
    layer = _linear(bits)
    layer.pack_with_codes(src, scales=steps, zeros=torch.full_like(steps, z), g_idx=idx, codes=codes)
    if backend == BACKEND.MARLIN:
        target = MarlinLinear(
            bits=bits, group_size=128, desc_act=False, sym=True, in_features=256, out_features=32,
            format=FORMAT.GPTQ_V2, gptq_signed_scales=True, dtype=torch.float16,
        )
        for field in ("qweight", "qzeros", "g_idx", "scales"):
            getattr(target, field).copy_(getattr(layer, field))
        layer = target
    layer.cuda().eval()
    layer.post_init()
    if backend == BACKEND.MARLIN:
        assert layer._marlin_repacked and (layer.scales < 0).sum() == (steps < 0).sum()
    else:
        from gptqmodel.nn_modules.qlinear import _packed_cuda

        for dtype in (torch.float16, torch.bfloat16, torch.float32):
            ref = expected.to(dtype)
            operands = (dtype, layer.qweight, layer.scales, layer.qzeros, layer.g_idx, bits)
            if _packed_cuda.can_decode(*operands):
                decoded = layer._try_packed_cuda(1, dtype)
                assert decoded is not None and torch.equal(decoded.T.cpu(), ref)
            assert torch.equal(layer.dequantize_weight(dtype=dtype).T.cpu(), ref)
    eye = torch.eye(256, device="cuda", dtype=torch.float16)
    for n in (1, 64, 256):
        torch.testing.assert_close(layer(eye[:n]).cpu(), expected.T[:n].half(), rtol=0, atol=0)


@pytest.mark.parametrize("bits", [3, 4])
def test_signed_cuda_checkpoint(tmp_path, bits):
    source, ids = _make_tiny_model(tmp_path)
    path = tmp_path / "signed"
    _, packed = _run(
        source, ids, path, bits, FORMAT.GPTQ_V2, {"mode": "signed", "max_rounds": 3}, device="cuda:0",
    )
    assert any((v < 0).any() for k, v in packed.items() if k.endswith(".scales"))
    reference = _reload(path, BACKEND.AUTO, device="cuda:0", dtype=torch.float16)
    layers = {n: m for n, m in reference.model.named_modules() if isinstance(m, TorchLinear)}
    assert len(layers) == 7
    for name, layer in layers.items():
        assert layer.gptq_signed_scales and layer.scales.is_cuda
        for field in ("qweight", "qzeros", "g_idx", "scales"):
            assert torch.equal(getattr(layer, field).cpu(), packed[f"{name}.{field}"])
    reference.model.eval()
    example = ids[:1].cuda()
    with torch.inference_mode():
        logits = reference.model(input_ids=example, use_cache=False).logits
        assert logits.is_cuda and torch.isfinite(logits).all()
    reference.save(tmp_path / "again")
    restored = load_file(str(tmp_path / "again" / "model.safetensors"))
    assert packed.keys() == restored.keys()
    projection_fields = (".qweight", ".qzeros", ".g_idx", ".scales")
    assert all(torch.equal(t, restored[k]) for k, t in packed.items() if k.endswith(projection_fields))
    if bits == 3:
        with pytest.raises(ValueError, match="W4 inference"):
            _reload(path, BACKEND.MARLIN, device="cuda:0", dtype=torch.float16)
        return
    with pytest.raises(ValueError, match="W4 inference"):
        _reload(path, BACKEND.MARLIN, device="cuda:0", dtype=torch.bfloat16)
    marlin = _reload(path, BACKEND.MARLIN, device="cuda:0", dtype=torch.float16)
    marlin.model.eval()
    with torch.inference_mode():
        for name, layer in layers.items():
            native = marlin.model.get_submodule(name)
            assert isinstance(native, MarlinLinear) and native.gptq_signed_scales and native._marlin_repacked
            assert (native.scales < 0).sum() == (layer.scales < 0).sum()
        actual = marlin.model(input_ids=example, use_cache=False).logits
        torch.testing.assert_close(actual, logits, atol=0.003, rtol=0.01)

    # Exercise the actual loader: a signed Marlin checkpoint must be validated
    # before its zero-point table is discarded or repaired.
    copied = tmp_path / "again"
    key = "model.layers.0.self_attn.k.qzeros"
    save_file({**packed, key: torch.zeros_like(packed[key])}, str(copied / "model.safetensors"), metadata={"format": "pt"})
    with pytest.raises(ValueError, match="midpoint"):
        _reload(copied, BACKEND.MARLIN, device="cuda:0", dtype=torch.float16)
    save_file(packed, str(copied / "model.safetensors"), metadata={"format": "pt"})
    config = json.loads((copied / "config.json").read_text())
    quant = config["quantization_config"]
    del quant["meta"]["iterative"]
    del quant["meta"]["gptq_signed_scales"]
    (copied / "config.json").write_text(json.dumps(config))
    (copied / "quantize_config.json").write_text(json.dumps(quant))
    with pytest.raises(ValueError, match="undeclared negative"):
        _reload(copied, BACKEND.MARLIN, device="cuda:0", dtype=torch.float16)


@torch.no_grad()
def test_signed_marlin_releases_validation_zeros_before_repack():
    layer = MarlinLinear(
        bits=4, group_size=128, desc_act=False, sym=True, in_features=4096, out_features=4096,
        format=FORMAT.GPTQ_V2, gptq_signed_scales=True, dtype=torch.float16,
    ).cuda()
    layer.scales.fill_(-0.25)
    layer.qweight.fill_(0x77777777)
    layer.qzeros.fill_(-2004318072)  # INT32 representation of 0x88888888.
    packed_bytes = layer.qweight.nbytes
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = torch.cuda.memory_allocated()
    layer.post_init()
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated() - start
    # Allow workspace and alignment overhead, but no 512 KiB decoded grid.
    assert peak <= packed_bytes + (256 << 10), peak
    assert layer.qzeros.numel() == 0
    x = torch.zeros((1, 4096), device="cuda", dtype=torch.float16)
    x[0, 0] = 1
    assert (layer(x) == 0.25).all()
