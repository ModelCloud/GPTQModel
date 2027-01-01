# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""Packed-code round-trip tests for DRQ on the CPU Torch kernels.

These tests verify that the refined codes produced by DRQ are recovered
exactly by the existing GPTQ and AWQ packers, that a packed module survives a
safetensors save/load without changing its keys or payload tensors, and that
enabling DRQ does not add any payload tensor beyond the base method layout.
"""

from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
from safetensors.torch import load_file, save_file

from gptqmodel import OffloadConfig
from gptqmodel.looper.awq_processor import AWQProcessor
from gptqmodel.looper.named_module import NamedModule
from gptqmodel.nn_modules.qlinear.gemv_awq import AwqGEMVTorchLinear
from gptqmodel.nn_modules.qlinear.gemv_fast_awq import (
    AwqGEMVFastTorchLinear,
    LLMAwqTorchLinear,
)
from gptqmodel.nn_modules.qlinear.torch import TorchLinear
from gptqmodel.nn_modules.qlinear.torch_awq import AwqTorchLinear
from gptqmodel.quantization.awq.utils.packing_utils import (
    reverse_awq_order,
    unpack_awq,
)
from gptqmodel.quantization.config import (
    FORMAT,
    AWQConfig,
    CalibrationConfig,
    DRQConfig,
    GPTQConfig,
)
from gptqmodel.quantization.gptq import GPTQ
from gptqmodel.utils.load_policy import PlacementConfig
from gptqmodel.utils.model_dequant import _dequantize_awq_gemv_fast
from gptqmodel_torch.awq import awq_affine_codes


_BITS = (2, 3, 4)
_SYMS = (True, False)
_GROUPS = (16, -1)
_GPTQ_IN = 32
_GPTQ_OUT = 32
_AWQ_GEMM_IN = 32
_AWQ_GEMM_OUT = 16


def _gptq_drq_config(tolerance=None):
    return DRQConfig(
        rounds=2,
        search_size=16,
        check_size=8,
        tolerance=tolerance,
    )


def _run_gptq(bits, sym, group_size, fmt=FORMAT.GPTQ, *, use_drq=True):
    torch.manual_seed(0)
    layer = nn.Linear(_GPTQ_IN, _GPTQ_OUT, bias=False, dtype=torch.float32)
    torch.manual_seed(123)
    layer.weight.data.normal_(0.0, 0.5)

    qcfg = GPTQConfig(
        bits=bits,
        group_size=group_size,
        sym=sym,
        desc_act=False,
        act_group_aware=False,
        offload=OffloadConfig(enabled=False),
        format=fmt,
        drq=_gptq_drq_config() if use_drq else None,
    )
    gptq = GPTQ(layer, qcfg=qcfg)
    gptq.quantizer.configure(perchannel=True)
    torch.manual_seed(7)
    rows = torch.randn(128, _GPTQ_IN, dtype=torch.float32)
    gptq.add_batch(rows, None)
    result = gptq.quantize(blocksize=16)
    Q, scales, zeros, g_idx = result[0], result[1], result[2], result[3]
    handoff = gptq.take_replay_pack()
    return layer, qcfg, gptq, Q, scales, zeros, g_idx, handoff


def _pack_gptq(layer, qcfg, handoff, Q, scales, zeros, g_idx):
    layer.weight.data = handoff.pack_source
    packed = TorchLinear(
        bits=qcfg.bits,
        group_size=qcfg.group_size,
        sym=qcfg.sym,
        desc_act=False,
        in_features=_GPTQ_IN,
        out_features=_GPTQ_OUT,
        format=qcfg.format,
        pack_dtype=torch.int32,
    )
    packed.pack_original(layer.cpu(), scales.cpu(), zeros.cpu(), g_idx.cpu())
    return packed


@pytest.mark.parametrize(
    "device",
    ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="No accelerator"))],
)
@pytest.mark.parametrize("scale", [1.4 * 2**-24, 0.125])
def test_gptq_drq_replays_the_codes_that_are_actually_packed(scale, device):
    row = torch.linspace(-7.5, 7.5, _GPTQ_IN, device=device) * scale

    def pack(drq):
        layer = nn.Linear(_GPTQ_IN, _GPTQ_OUT, bias=False, dtype=torch.float32, device=device)
        layer.weight.data.copy_(row.expand_as(layer.weight))
        qcfg = GPTQConfig(
            bits=4,
            group_size=-1,
            sym=True,
            desc_act=False,
            act_group_aware=False,
            offload=OffloadConfig(enabled=False),
            drq=drq,
        )
        gptq = GPTQ(layer, qcfg=qcfg)
        gptq.quantizer.configure(perchannel=True)
        gptq.add_batch(torch.eye(_GPTQ_IN, device=device), None)
        replay, scales, zeros, g_idx, *_ = gptq.quantize(blocksize=16)
        handoff = gptq.take_replay_pack()
        packed = _pack_gptq(layer, qcfg, handoff, replay, scales, zeros, g_idx)
        return replay.cpu(), packed, zeros.cpu()

    _, base, _ = pack(None)
    replay, packed, zeros = pack(_gptq_drq_config())
    assert torch.equal(packed.scales, base.scales)
    assert torch.equal(packed.qzeros, base.qzeros)
    codes = _unpack_gptq_codes(packed.qweight, _GPTQ_IN, 4)
    decoded = (codes - zeros) * packed.scales.float().T
    assert torch.equal(replay, decoded)


def _unpack_gptq_codes(qweight, in_features, bits):
    words = qweight.long()
    out_features = words.shape[1]
    codes = torch.empty((out_features, in_features), dtype=torch.long)
    if bits in (2, 4):
        pack = 32 // bits
        mask = (1 << bits) - 1
        for col in range(in_features):
            codes[:, col] = (words[col // pack] >> (bits * (col % pack))) & mask
        return codes

    assert bits == 3
    mask = 7
    for group in range(in_features // 32):
        a, b, c = words[3 * group], words[3 * group + 1], words[3 * group + 2]
        base = group * 32
        for j in range(10):
            codes[:, base + j] = (a >> (3 * j)) & mask
        codes[:, base + 10] = ((a >> 30) & 3) | (((b >> 0) & 1) << 2)
        for j in range(11, 21):
            codes[:, base + j] = (b >> (3 * (j - 11) + 1)) & mask
        codes[:, base + 21] = ((b >> 31) & 1) | (((c >> 0) & 3) << 1)
        for j in range(22, 32):
            codes[:, base + j] = (c >> (3 * (j - 22) + 2)) & mask
    return codes


def _expected_gptq_codes(pack_source, scales, zeros, g_idx, bits):
    columns = g_idx.long()
    source_cols = scales.float()[:, columns]
    zero_cols = zeros.float()[:, columns]
    max_code = (1 << bits) - 1
    return torch.round((pack_source.float() + zero_cols * source_cols) / source_cols).clamp(0, max_code).to(torch.long)


def _save_and_reload(module, fresh_module, tmp_path, name):
    state = {key: value.detach().contiguous().clone() for key, value in module.state_dict().items()}
    path = tmp_path / f"{name}.safetensors"
    save_file(state, str(path))
    loaded = load_file(str(path))
    result = fresh_module.load_state_dict(loaded, strict=False)
    assert not result.missing_keys
    assert not result.unexpected_keys
    fresh_state = fresh_module.state_dict()
    assert set(fresh_state) == set(state)
    for key, tensor in state.items():
        assert fresh_state[key].shape == tensor.shape
        assert fresh_state[key].dtype == tensor.dtype
        assert torch.equal(fresh_state[key], tensor)
    return fresh_module


def _fresh_gptq_kernel(qcfg):
    return TorchLinear(
        bits=qcfg.bits,
        group_size=qcfg.group_size,
        sym=qcfg.sym,
        desc_act=False,
        in_features=_GPTQ_IN,
        out_features=_GPTQ_OUT,
        format=qcfg.format,
        pack_dtype=torch.int32,
        register_buffers=True,
    )


@pytest.mark.parametrize("bits", _BITS)
@pytest.mark.parametrize("sym", _SYMS)
@pytest.mark.parametrize("group_size", _GROUPS)
def test_gptq_drq_packed_roundtrip_and_reload(tmp_path, bits, sym, group_size):
    layer, qcfg, gptq, Q, scales, zeros, g_idx, handoff = _run_gptq(bits, sym, group_size)

    assert gptq.drq_diagnostics is not None
    assert "changed_codes" in gptq.drq_diagnostics
    assert torch.isfinite(handoff.replay).all()
    assert torch.isfinite(handoff.pack_source).all()

    packed = _pack_gptq(layer, qcfg, handoff, Q, scales, zeros, g_idx)
    expected = _expected_gptq_codes(handoff.pack_source, scales, zeros, g_idx, bits)
    actual = _unpack_gptq_codes(packed.qweight, _GPTQ_IN, bits)
    assert torch.equal(actual, expected)

    fresh = _save_and_reload(packed, _fresh_gptq_kernel(qcfg), tmp_path, f"gptq_{bits}_{sym}_{group_size}")
    reloaded = _unpack_gptq_codes(fresh.qweight, _GPTQ_IN, bits)
    assert torch.equal(reloaded, expected)

    torch.manual_seed(0)
    x = torch.randn(2, _GPTQ_IN, dtype=torch.float32)
    packed.eval()
    fresh.eval()
    with torch.inference_mode():
        y_packed = packed(x)
        y_fresh = fresh(x)
    assert y_packed.shape == (2, _GPTQ_OUT)
    assert torch.isfinite(y_packed).all()
    assert torch.allclose(y_packed, y_fresh, atol=1e-5, rtol=0)


@pytest.mark.parametrize(
    ("bits", "sym", "group_size"),
    [(2, True, 16), (3, False, -1), (4, True, 16)],
)
def test_gptq_v2_drq_packed_roundtrip_and_reload(tmp_path, bits, sym, group_size):
    layer, qcfg, gptq, Q, scales, zeros, g_idx, handoff = _run_gptq(bits, sym, group_size, fmt=FORMAT.GPTQ_V2)

    assert gptq.drq_diagnostics is not None
    packed = _pack_gptq(layer, qcfg, handoff, Q, scales, zeros, g_idx)
    expected = _expected_gptq_codes(handoff.pack_source, scales, zeros, g_idx, bits)
    actual = _unpack_gptq_codes(packed.qweight, _GPTQ_IN, bits)
    assert torch.equal(actual, expected)

    fresh = _save_and_reload(
        packed,
        _fresh_gptq_kernel(qcfg),
        tmp_path,
        f"gptq_v2_{bits}_{sym}_{group_size}",
    )
    assert torch.equal(_unpack_gptq_codes(fresh.qweight, _GPTQ_IN, bits), expected)


def test_gptq_drq_changes_packed_codes_without_payload_growth(tmp_path):
    base = _run_gptq(3, True, 16, use_drq=False)
    drq = _run_gptq(3, True, 16, use_drq=True)
    assert base[2].drq_diagnostics is None
    assert drq[2].drq_diagnostics["changed_codes"] > 0

    base_packed = _pack_gptq(base[0], base[1], base[7], base[3], base[4], base[5], base[6])
    drq_packed = _pack_gptq(drq[0], drq[1], drq[7], drq[3], drq[4], drq[5], drq[6])

    base_state = base_packed.state_dict()
    drq_state = drq_packed.state_dict()
    assert set(base_state) == set(drq_state)
    assert "weight" not in drq_state
    for key, tensor in base_state.items():
        assert drq_state[key].shape == tensor.shape
        assert drq_state[key].dtype == tensor.dtype
    assert not torch.equal(base_state["qweight"], drq_state["qweight"])

    expected = _expected_gptq_codes(drq[7].pack_source, drq[4], drq[5], drq[6], 3)
    assert torch.equal(_unpack_gptq_codes(drq_packed.qweight, _GPTQ_IN, 3), expected)

    fresh = _save_and_reload(
        drq_packed,
        _fresh_gptq_kernel(drq[1]),
        tmp_path,
        "gptq_drq_changed",
    )
    assert torch.equal(_unpack_gptq_codes(fresh.qweight, _GPTQ_IN, 3), expected)


def _awq_processor(model, kernel, **kwargs):
    processor = AWQProcessor(
        tokenizer=None,
        qcfg=AWQConfig(placement=PlacementConfig(device="cpu"), offload=OffloadConfig(enabled=False), **kwargs),
        calibration=CalibrationConfig(),
        gptq_model=SimpleNamespace(
            model=model,
            qlinear_kernel=kernel,
            rotary_embedding=None,
            lm_head="lm_head",
        ),
        model=model,
        calculate_w_wq_diff=False,
    )
    processor.draw_progress = lambda *args, **kwargs: None
    processor.log_new_row = lambda *args, **kwargs: None
    return processor


def _run_awq(
    fmt,
    kernel,
    in_features,
    out_features,
    group_size,
    bits,
    sym,
    pack_dtype,
    *,
    use_drq=True,
    rows_n=64,
    tolerance=None,
):
    torch.manual_seed(0)
    linear = nn.Linear(in_features, out_features, bias=False, dtype=torch.float16)
    linear.weight.data.normal_(0.0, 0.5)
    model = nn.Sequential(linear)
    drq = _gptq_drq_config(tolerance=tolerance) if use_drq else None
    processor = _awq_processor(
        model,
        kernel,
        bits=bits,
        group_size=group_size,
        sym=sym,
        format=fmt,
        pack_dtype=pack_dtype,
        drq=drq,
    )
    named = NamedModule(linear, name="0", full_name="0", layer_index=0)
    torch.manual_seed(7)
    rows = torch.randn(rows_n, in_features, dtype=torch.float16)
    processor.apply_quant({"0": named}, [], input_feat={"0": rows})
    state = named.state
    snapshot = {
        "q_scales": state["q_scales"].clone(),
        "q_zeros": state["q_zeros"].clone(),
        "pack_wq": state["pack_wq"].clone() if state.get("pack_wq") is not None else None,
        "drq_diagnostics": state.get("drq_diagnostics"),
        "replay": linear.weight.detach().clone(),
    }
    processor.pack_module(named)
    return model[0], snapshot


def _unpack_awq_codes(packed, fmt, bits, in_features, out_features, group_size):
    if fmt in (FORMAT.GEMM, FORMAT.GEMV):
        count = out_features if fmt == FORMAT.GEMM else in_features
        raw, _ = unpack_awq(packed.qweight, None, bits, count=count)
        if fmt == FORMAT.GEMM:
            reversed_codes, _ = reverse_awq_order(raw, None, bits)
            return reversed_codes.T.to(torch.int64)
        return raw.to(torch.int64)

    zeros_name = "scaled_zeros" if hasattr(packed, "scaled_zeros") else "qzeros"
    zeros = getattr(packed, zeros_name)
    group_index = group_size if group_size > 0 else in_features
    codes = _dequantize_awq_gemv_fast(
        packed.qweight,
        torch.zeros_like(zeros),
        torch.ones_like(packed.scales),
        bits=bits,
        group_size=group_index,
    )
    return codes.to(torch.int64)


def _expected_awq_codes(snapshot, group_size, in_features, bits):
    group_index = group_size if group_size > 0 else in_features
    max_code = (1 << bits) - 1
    return awq_affine_codes(
        snapshot["pack_wq"],
        snapshot["q_scales"],
        snapshot["q_zeros"],
        group_index,
        max_code,
    ).to(torch.int64)


def _fresh_awq_kernel(
    kernel,
    bits,
    sym,
    group_size,
    in_features,
    out_features,
    pack_dtype,
):
    return kernel(
        bits=bits,
        group_size=group_size,
        sym=sym,
        desc_act=False,
        in_features=in_features,
        out_features=out_features,
        pack_dtype=pack_dtype,
        register_buffers=True,
    )


def _assert_awq_save_reload(
    packed,
    fresh,
    expected,
    fmt,
    bits,
    in_features,
    out_features,
    group_size,
    tmp_path,
    name,
):
    fresh = _save_and_reload(packed, fresh, tmp_path, name)
    assert torch.equal(
        _unpack_awq_codes(fresh, fmt, bits, in_features, out_features, group_size),
        expected,
    )

    torch.manual_seed(0)
    x = torch.randn(2, in_features, dtype=torch.float16)
    packed.eval()
    fresh.eval()
    with torch.inference_mode():
        y_packed = packed(x)
        y_fresh = fresh(x)
    assert y_packed.shape == (2, out_features)
    assert torch.isfinite(y_packed).all()
    assert torch.allclose(y_packed, y_fresh, atol=1e-3, rtol=0)


@pytest.mark.parametrize("bits", _BITS)
@pytest.mark.parametrize("sym", _SYMS)
@pytest.mark.parametrize("group_size", _GROUPS)
def test_awq_gemm_drq_packed_roundtrip_and_reload(tmp_path, bits, sym, group_size):
    packed, snapshot = _run_awq(
        FORMAT.GEMM,
        AwqTorchLinear,
        _AWQ_GEMM_IN,
        _AWQ_GEMM_OUT,
        group_size,
        bits,
        sym,
        torch.int32,
    )
    assert snapshot["drq_diagnostics"] is not None
    assert snapshot["pack_wq"] is not None

    expected = _expected_awq_codes(snapshot, group_size, _AWQ_GEMM_IN, bits)
    actual = _unpack_awq_codes(packed, FORMAT.GEMM, bits, _AWQ_GEMM_IN, _AWQ_GEMM_OUT, group_size)
    assert torch.equal(actual, expected)
    assert "weight" not in packed.state_dict()

    fresh = _fresh_awq_kernel(
        AwqTorchLinear,
        bits,
        sym,
        group_size,
        _AWQ_GEMM_IN,
        _AWQ_GEMM_OUT,
        torch.int32,
    )
    _assert_awq_save_reload(
        packed,
        fresh,
        expected,
        FORMAT.GEMM,
        bits,
        _AWQ_GEMM_IN,
        _AWQ_GEMM_OUT,
        group_size,
        tmp_path,
        f"awq_gemm_{bits}_{sym}_{group_size}",
    )


_AWQ_FAST_CASES = [
    (FORMAT.GEMV, AwqGEMVTorchLinear, 64, 64, 64, torch.int32),
    (FORMAT.GEMV_FAST, AwqGEMVFastTorchLinear, 128, 128, 128, torch.int16),
    (FORMAT.LLM_AWQ, LLMAwqTorchLinear, 128, 128, 128, torch.int16),
]


@pytest.mark.parametrize("fmt,kernel,in_features,out_features,group_size,pack_dtype", _AWQ_FAST_CASES)
@pytest.mark.parametrize("sym", [True, False], ids=["sym", "asym"])
def test_awq_gemv_formats_drq_packed_roundtrip_and_reload(
    tmp_path,
    fmt,
    kernel,
    in_features,
    out_features,
    group_size,
    pack_dtype,
    sym,
):
    packed, snapshot = _run_awq(
        fmt,
        kernel,
        in_features,
        out_features,
        group_size,
        4,
        sym,
        pack_dtype,
    )
    assert snapshot["drq_diagnostics"] is not None
    assert snapshot["pack_wq"] is not None

    expected = _expected_awq_codes(snapshot, group_size, in_features, 4)
    actual = _unpack_awq_codes(packed, fmt, 4, in_features, out_features, group_size)
    assert torch.equal(actual, expected)
    if fmt in (FORMAT.GEMV_FAST, FORMAT.LLM_AWQ):
        offsets = packed.scaled_zeros if fmt is FORMAT.LLM_AWQ else packed.qzeros
        decoded = _dequantize_awq_gemv_fast(packed.qweight, offsets, packed.scales, 4, group_size)
        torch.testing.assert_close(snapshot["replay"], decoded.half(), rtol=0, atol=0)
    assert "weight" not in packed.state_dict()

    fresh = _fresh_awq_kernel(kernel, 4, sym, group_size, in_features, out_features, pack_dtype)
    _assert_awq_save_reload(
        packed,
        fresh,
        expected,
        fmt,
        4,
        in_features,
        out_features,
        group_size,
        tmp_path,
        f"awq_{fmt.value}_{sym}",
    )


def test_awq_drq_changes_packed_codes_without_payload_growth(tmp_path):
    base_packed, _ = _run_awq(
        FORMAT.GEMM,
        AwqTorchLinear,
        _AWQ_GEMM_IN,
        _AWQ_GEMM_OUT,
        16,
        3,
        False,
        torch.int32,
        use_drq=False,
    )
    drq_packed, snapshot = _run_awq(
        FORMAT.GEMM,
        AwqTorchLinear,
        _AWQ_GEMM_IN,
        _AWQ_GEMM_OUT,
        16,
        3,
        False,
        torch.int32,
        use_drq=True,
        tolerance=0.1,
    )
    assert snapshot["drq_diagnostics"]["changed_codes"] > 0

    base_state = base_packed.state_dict()
    drq_state = drq_packed.state_dict()
    assert set(base_state) == set(drq_state)
    assert "weight" not in drq_state
    for key, tensor in base_state.items():
        assert drq_state[key].shape == tensor.shape
        assert drq_state[key].dtype == tensor.dtype
    assert not torch.equal(base_state["qweight"], drq_state["qweight"])

    expected = _expected_awq_codes(snapshot, 16, _AWQ_GEMM_IN, 3)
    assert torch.equal(
        _unpack_awq_codes(
            drq_packed,
            FORMAT.GEMM,
            3,
            _AWQ_GEMM_IN,
            _AWQ_GEMM_OUT,
            16,
        ),
        expected,
    )

    fresh = _fresh_awq_kernel(
        AwqTorchLinear,
        3,
        False,
        16,
        _AWQ_GEMM_IN,
        _AWQ_GEMM_OUT,
        torch.int32,
    )
    fresh = _save_and_reload(drq_packed, fresh, tmp_path, "awq_drq_changed")
    assert torch.equal(
        _unpack_awq_codes(
            fresh,
            FORMAT.GEMM,
            3,
            _AWQ_GEMM_IN,
            _AWQ_GEMM_OUT,
            16,
        ),
        expected,
    )
