# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Bounded transient storage for dense model export and materialization.

The dense-export converters and the embedding materializer publish a
target-dtype tensor, but their pre-change paths also materialized full-plane
INT32, FP32 or decode-dtype intermediates beside it. These tests pin:

* bitwise parity against independent full-plane Torch/FP64 formulations and
  untouched module decoders, including shapes that cross tile boundaries,
  partial edge blocks and transposed (Conv1D) publication;
* bounded CPU live-storage and CUDA peak-allocation ceilings that the
  full-plane paths exceed.
"""

from __future__ import annotations

import weakref

import pytest
import torch
import torch.nn as nn
from safetensors import safe_open
from safetensors.torch import save_file
from torch.utils._python_dispatch import TorchDispatchMode

from gptqmodel.nn_modules.qlinear.nf12 import NF12Linear
from gptqmodel.nn_modules.qlinear.paro import ParoLinear
from gptqmodel.nn_modules.qlinear.qqq import QQQTorchLinear
from gptqmodel.nn_modules.qlinear.torch import TorchQuantEmbeddings, dequantize_model
from gptqmodel.nn_modules.qlinear.vptq_torch import VPTQLinear
from gptqmodel.quantization.awq.utils.packing_utils import (
    reverse_awq_order,
    unpack_awq,
)
from gptqmodel.quantization.dtype import (
    decode_e8m0_scale,
    dequantize_fp8,
)
from gptqmodel.quantization.nvfp4 import decode_e4m3_codes
from gptqmodel.utils import model_dequant
from gptqmodel.utils.gemv import calculate_zeros_width
from gptqmodel.utils.model_dequant import (
    _ShardTensorLookup,
    convert_awq_file,
    convert_fp8_shard,
    convert_mx_shard,
    convert_nf12_file,
    convert_nvfp4_shard,
    convert_paro_file,
    convert_qqq_file,
    convert_vptq_file,
)
from gptqmodel.utils.vptq import pack_vptq_indices


MIB = 1024 * 1024
DEVICES = ["cpu"] + (["cuda:0"] if torch.cuda.is_available() else [])
PREFIX = "model.layers.0.mlp.down_proj"


class _LiveBytesProbe(TorchDispatchMode):
    """Peak live storage bytes of CPU tensors produced by one call."""

    def __init__(self):
        super().__init__()
        self._refs = {}
        self.peak = 0

    def _clean(self):
        for ptr in [ptr for ptr, (ref, _) in self._refs.items() if ref() is None]:
            del self._refs[ptr]

    def _track(self, result):
        items = []
        pending = [result]
        while pending:
            value = pending.pop()
            if isinstance(value, torch.Tensor):
                items.append(value)
            elif isinstance(value, dict):
                pending.extend(value.values())
            elif isinstance(value, (tuple, list)):
                pending.extend(value)
        self._clean()
        for tensor in items:
            if tensor.numel() == 0:
                continue
            storage = tensor.untyped_storage()
            ptr = storage.data_ptr()
            if ptr in self._refs:
                continue
            self._refs[ptr] = (weakref.ref(storage), storage.nbytes())
        self.peak = max(self.peak, sum(size for _, size in self._refs.values()))

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        out = func(*args, **(kwargs or {}))
        self._track(out)
        return out


def _measure_peak_mib(device: torch.device, run, *, warmup: bool = True) -> float:
    if warmup:
        run()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        baseline = torch.cuda.memory_allocated(device)
        output = run()
        torch.cuda.synchronize(device)
        peak = torch.cuda.max_memory_allocated(device) - baseline
        del output
        return peak / MIB
    probe = _LiveBytesProbe()
    with probe:
        output = run()
    del output
    return probe.peak / MIB


def _bitwise_equal(actual: torch.Tensor, expected: torch.Tensor) -> bool:
    if actual.shape != expected.shape or actual.dtype != expected.dtype:
        return False
    if actual.numel() == 0:
        return True
    return torch.equal(
        actual.detach().cpu().contiguous().view(torch.uint8),
        expected.detach().cpu().contiguous().view(torch.uint8),
    )


def _published(value: torch.Tensor, transpose: bool) -> torch.Tensor:
    return value.t().contiguous() if transpose else value


def _write_awq(path, layout, bits, in_features, out_features, group_size):
    generator = torch.Generator().manual_seed(0)
    groups = in_features // group_size
    if layout == "gemm":
        words = (out_features * bits + 31) // 32
        qweight = torch.randint(
            -(2**31), 2**31 - 1, (in_features, words),
            generator=generator, dtype=torch.int32,
        )
        qzeros = torch.randint(
            -(2**31), 2**31 - 1, (groups, words),
            generator=generator, dtype=torch.int32,
        )
        scales = (
            torch.rand((groups, out_features), generator=generator, dtype=torch.float32)
            * 0.5 + 0.5
        ).half()
    else:
        width = calculate_zeros_width(in_features, group_size, 8)
        qweight = torch.randint(
            -(2**31), 2**31 - 1, (out_features, in_features // 8),
            generator=generator, dtype=torch.int32,
        )
        qzeros = torch.randint(
            -(2**31), 2**31 - 1, (out_features, width),
            generator=generator, dtype=torch.int32,
        )
        scales = torch.zeros((out_features, width * 8), dtype=torch.float16)
        scales[:, :groups] = (
            torch.rand((out_features, groups), generator=generator, dtype=torch.float32)
            * 0.5 + 0.5
        ).half()
    save_file(
        {
            f"{PREFIX}.qweight": qweight,
            f"{PREFIX}.qzeros": qzeros,
            f"{PREFIX}.scales": scales,
        },
        str(path),
    )


@pytest.mark.parametrize(
    "layout,bits",
    [("gemm", 2), ("gemm", 3), ("gemm", 4), ("gemm", 8), ("gemv", 4)],
)
@pytest.mark.parametrize("transpose", [False, True])
def test_awq_tiled_export_matches_full_plane_formula(
    tmp_path, monkeypatch, layout, bits, transpose
):
    in_features, out_features, group_size = 64, 40, 32
    path = tmp_path / "awq.safetensors"
    _write_awq(path, layout, bits, in_features, out_features, group_size)
    monkeypatch.setattr(model_dequant, "_DENSE_EXPORT_TILE_BYTES", 2048, raising=False)
    monkeypatch.setattr(model_dequant, "_AWQ_GEMV_DECODE_TILE_BYTES", 1024, raising=False)

    decoded = convert_awq_file(
        path,
        torch.float16,
        "cpu",
        config={"format": layout, "bits": bits, "group_size": group_size},
        transpose_weight=(lambda name: True) if transpose else None,
    )
    actual = decoded[f"{PREFIX}.weight"]

    with safe_open(str(path), framework="pt", device="cpu") as reader:
        qweight = reader.get_tensor(f"{PREFIX}.qweight")
        qzeros = reader.get_tensor(f"{PREFIX}.qzeros")
        scales = reader.get_tensor(f"{PREFIX}.scales")
    if layout == "gemm":
        weight, zeros = unpack_awq(qweight, qzeros, bits, count=out_features)
        weight, zeros = reverse_awq_order(weight, zeros, bits)
        expected = (
            (weight.float() - zeros.float().repeat_interleave(group_size, dim=0))
            * scales.float().repeat_interleave(group_size, dim=0)
        ).t().contiguous()
    else:
        codes, zeros = unpack_awq(qweight, qzeros, 4)
        group_index = torch.arange(in_features) // group_size
        expected = (codes.float() - zeros.float()[:, group_index]) * scales.float()[
            :, group_index
        ]
    expected = _published(expected, transpose).to(torch.float16)
    assert _bitwise_equal(actual, expected)


@pytest.mark.parametrize("semantics", ["multiplier", "inverse", "heuristic"])
@pytest.mark.parametrize("transpose", [False, True])
def test_fp8_tiled_export_matches_full_plane_and_fp64_oracle(
    tmp_path, monkeypatch, semantics, transpose
):
    rows, cols = 130, 100
    block = (32, 32)
    generator = torch.Generator().manual_seed(7)
    weight = (torch.randn((rows, cols), generator=generator) * 2).to(torch.float8_e4m3fn)
    # Exact power-of-two scales let FP64 and FP32 produce identical bits.
    exponents = torch.randint(-4, 0, (5, 4), generator=generator)
    scale = torch.pow(2.0, exponents.to(torch.float32))
    path = tmp_path / "fp8.safetensors"
    key = f"{PREFIX}.weight"
    save_file({key: weight, key + "_scale_inv": scale}, str(path))
    lookup = _ShardTensorLookup(
        model_path=tmp_path,
        device="cpu",
        weight_map={key: path.name, key + "_scale_inv": path.name},
    )
    monkeypatch.setattr(model_dequant, "_DENSE_EXPORT_TILE_BYTES", 1024, raising=False)
    with safe_open(str(path), framework="pt", device="cpu") as reader:
        decoded = convert_fp8_shard(
            reader,
            torch.float16,
            block_shape=block,
            scale_semantics=semantics,
            tensor_lookup=lookup,
            transpose_weight=(lambda name: True) if transpose else None,
        )
    actual = decoded[key]

    row_index = torch.arange(rows) // block[0]
    col_index = torch.arange(cols) // block[1]
    expanded = scale[row_index][:, col_index].to(torch.float32)
    fp64_scale = scale.to(torch.float64)[row_index][:, col_index]
    fp64_values = weight.to(torch.float64)
    if semantics == "multiplier" or (
        semantics == "heuristic" and float(scale.abs().max()) <= 1.0
    ):
        fp64 = fp64_values * fp64_scale
    else:
        fp64 = fp64_values / fp64_scale
    expected = _published(fp64.to(torch.float16), transpose)
    assert _bitwise_equal(actual, expected)

    if semantics == "inverse":
        full = dequantize_fp8(
            weight,
            scale=torch.reciprocal(expanded),
            axis=None,
            target_dtype=torch.float16,
        )
    else:
        full = dequantize_fp8(
            weight,
            scale_inv=expanded,
            axis=None,
            target_dtype=torch.float16,
            scale_semantics=semantics,
        )
    assert _bitwise_equal(actual, _published(full, transpose))


_E2M1_VALUES = (
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
)


def _e2m1_decode(packed, scale, scale_2, target_dtype):
    lookup = torch.tensor(_E2M1_VALUES, dtype=torch.float64)
    bytes_ = packed.view(torch.uint8)
    decoded = torch.empty(
        (*bytes_.shape[:-1], bytes_.shape[-1] * 2), dtype=torch.float64
    )
    decoded[..., 0::2] = lookup[(bytes_ & 0x0F).long()]
    decoded[..., 1::2] = lookup[(bytes_ >> 4).long()]
    block = scale.to(torch.float64).repeat_interleave(16, dim=1)[
        ..., : decoded.shape[-1]
    ]
    if scale_2 is not None:
        block = block * float(scale_2)
    return (decoded * block).to(target_dtype)


@pytest.mark.parametrize("raw", [False, True])
@pytest.mark.parametrize("transpose", [False, True])
@pytest.mark.parametrize("global_scale", [None, 0.25, 1e38])
def test_nvfp4_tiled_export_matches_fp64_oracle(
    tmp_path, monkeypatch, raw, transpose, global_scale
):
    rows, logical_cols = 130, 64
    generator = torch.Generator().manual_seed(11)
    weight = torch.randint(
        0, 256, (rows, logical_cols // 2), generator=generator, dtype=torch.uint8
    )
    if raw:
        scale = torch.randint(
            1, 120, (rows, logical_cols // 16), generator=generator, dtype=torch.uint8
        )
        scale_tensor = scale.view(torch.float8_e4m3fn)
    else:
        scale = (
            torch.rand((rows, logical_cols // 16), generator=generator) * 4 + 0.5
        ).to(torch.float8_e4m3fn)
        scale_tensor = scale
    path = tmp_path / "nvfp4.safetensors"
    key = f"{PREFIX}.weight"
    tensors = {key: weight, key + "_scale": scale_tensor}
    if global_scale is not None:
        tensors[key + "_scale_2"] = torch.tensor(global_scale, dtype=torch.float32)
    save_file(tensors, str(path))
    monkeypatch.setattr(model_dequant, "_DENSE_EXPORT_TILE_BYTES", 1024, raising=False)
    with safe_open(str(path), framework="pt", device="cpu") as reader:
        decoded = convert_nvfp4_shard(
            reader,
            torch.float16,
            raw_e4m3_scales=raw,
            transpose_weight=(lambda name: True) if transpose else None,
        )
    actual = decoded[key]
    effective_scale = decode_e4m3_codes(scale) if raw else scale.float()
    expected = _e2m1_decode(weight, effective_scale, global_scale, torch.float16)
    assert _bitwise_equal(actual, _published(expected, transpose))


@pytest.mark.parametrize("kind", ["fp8", "fp4"])
@pytest.mark.parametrize("transpose", [False, True])
def test_mx_tiled_export_matches_fp64_oracle(tmp_path, monkeypatch, kind, transpose):
    rows, in_features = 130, 64
    logical_cols = in_features
    generator = torch.Generator().manual_seed(13)
    if kind == "fp8":
        weight = (torch.randn((rows, in_features), generator=generator) * 2).to(
            torch.float8_e4m3fn
        )
        raw_weight = weight.to(torch.float64)
    else:
        weight = torch.randint(
            0, 256, (rows, in_features // 2), generator=generator, dtype=torch.uint8
        )
        raw_weight = _e2m1_decode(
            weight,
            torch.ones((rows, logical_cols // 16), dtype=torch.float64),
            None,
            torch.float64,
        )
    e8m0 = torch.randint(
        123, 131, (rows, logical_cols // 32), generator=generator, dtype=torch.uint8
    )
    scale = decode_e8m0_scale(e8m0)
    scale_2 = torch.tensor(0.5, dtype=torch.float32)
    path = tmp_path / "mx.safetensors"
    key = f"{PREFIX}.weight"
    save_file(
        {key: weight, key + "_scale": e8m0, key + "_scale_2": scale_2}, str(path)
    )
    monkeypatch.setattr(model_dequant, "_DENSE_EXPORT_TILE_BYTES", 1024, raising=False)
    with safe_open(str(path), framework="pt", device="cpu") as reader:
        decoded = convert_mx_shard(
            reader,
            torch.float16,
            transpose_weight=(lambda name: True) if transpose else None,
        )
    actual = decoded[key]
    block_scale = scale.to(torch.float64).repeat_interleave(32, dim=1)
    expected = (raw_weight * block_scale * float(scale_2)).to(torch.float16)
    assert _bitwise_equal(actual, _published(expected, transpose))


@pytest.mark.parametrize("group_size", [128, -1])
@pytest.mark.parametrize("transpose", [False, True])
def test_qqq_tiled_export_matches_full_plane_decoder(
    tmp_path, monkeypatch, group_size, transpose
):
    size = 256
    module = QQQTorchLinear(
        bits=4,
        group_size=group_size,
        desc_act=False,
        sym=True,
        in_features=size,
        out_features=size,
        bias=False,
        register_buffers=True,
    )
    generator = torch.Generator().manual_seed(17)
    module.B.copy_(
        torch.randint(
            -(2**31), 2**31 - 1, module.B.shape, generator=generator, dtype=torch.int32
        )
    )
    module.s_channel.copy_(
        torch.rand(module.s_channel.shape, generator=generator, dtype=torch.float32)
        * 0.5 + 0.5
    )
    tensors = {
        f"{PREFIX}.B": module.B,
        f"{PREFIX}.s_channel": module.s_channel,
    }
    if group_size != -1:
        module.s_group.copy_(
            torch.rand(module.s_group.shape, generator=generator, dtype=torch.float32)
            * 0.5 + 0.5
        )
        tensors[f"{PREFIX}.s_group"] = module.s_group
    path = tmp_path / "qqq.safetensors"
    save_file(tensors, str(path))
    monkeypatch.setattr(model_dequant, "_DENSE_EXPORT_TILE_BYTES", 2048, raising=False)

    decoded = convert_qqq_file(
        path,
        torch.float16,
        {"bits": 4, "group_size": group_size},
        "cpu",
        transpose_weight=(lambda name: True) if transpose else None,
    )
    plane, channel = module._dequantize_weight_for_torch()
    expected = (plane * channel.reshape(1, -1)).t().contiguous().to(torch.float16)
    expected = _published(expected, transpose)
    assert _bitwise_equal(decoded[f"{PREFIX}.weight"], expected)


@pytest.mark.parametrize("target_dtype", [torch.float16, torch.float32])
@pytest.mark.parametrize("transpose", [False, True])
def test_nf12_tiled_export_matches_source_and_full_plane(
    tmp_path, monkeypatch, target_dtype, transpose
):
    from gptqmodel_nfx.nf12.codec import encode

    out_features, in_features = 64, 128
    torch.manual_seed(19)
    source = torch.randn(out_features, in_features).to(torch.bfloat16)
    packed, escapes, base = encode(source)
    path = tmp_path / "nf12.safetensors"
    save_file(
        {
            f"{PREFIX}.nf12_packed": packed,
            f"{PREFIX}.nf12_escapes": escapes,
            f"{PREFIX}.nf12_exp_base": torch.tensor([base], dtype=torch.uint8),
        },
        str(path),
    )
    monkeypatch.setattr(model_dequant, "_DENSE_EXPORT_TILE_BYTES", 2048, raising=False)
    decoded = convert_nf12_file(
        path,
        target_dtype,
        {"exp_base": base},
        "cpu",
        transpose_weight=(lambda name: True) if transpose else None,
    )
    expected = source.to(target_dtype)
    assert _bitwise_equal(decoded[f"{PREFIX}.weight"], _published(expected, transpose))

    module = NF12Linear(
        bits=12,
        in_features=in_features,
        out_features=out_features,
        bias=False,
        register_buffers=True,
        exp_base=base,
        dtype=torch.bfloat16,
    )
    module.nf12_packed.copy_(packed)
    module.nf12_escapes = escapes.contiguous().clone()
    module.nf12_exp_base.copy_(torch.tensor([base], dtype=torch.uint8))
    full = module.dequantize_weight(dtype=torch.float32).to(target_dtype)
    assert _bitwise_equal(decoded[f"{PREFIX}.weight"], _published(full, transpose))


@pytest.mark.parametrize("transpose", [False, True])
def test_paro_tiled_export_matches_full_identity(tmp_path, monkeypatch, transpose):
    in_features, out_features, group_size, krot = 128, 256, 16, 2
    module = ParoLinear(
        bits=4,
        group_size=group_size,
        sym=True,
        desc_act=False,
        in_features=in_features,
        out_features=out_features,
        bias=False,
        register_buffers=True,
        krot=krot,
    )
    generator = torch.Generator().manual_seed(23)
    module.qweight.copy_(
        torch.randint(
            -(2**31), 2**31 - 1, module.qweight.shape,
            generator=generator, dtype=torch.int32,
        )
    )
    module.qzeros.copy_(
        torch.randint(
            -(2**31), 2**31 - 1, module.qzeros.shape,
            generator=generator, dtype=torch.int32,
        )
    )
    module.scales.copy_(
        (
            torch.rand(module.scales.shape, generator=generator, dtype=torch.float32)
            * 0.5 + 0.5
        ).half()
    )
    save_file(
        {
            f"{PREFIX}.qweight": module.qweight,
            f"{PREFIX}.qzeros": module.qzeros,
            f"{PREFIX}.scales": module.scales,
            f"{PREFIX}.pairs": module.pairs,
            f"{PREFIX}.theta": module.theta,
            f"{PREFIX}.channel_scales": module.channel_scales,
        },
        str(tmp_path / "paro.safetensors"),
    )
    monkeypatch.setattr(model_dequant, "_DENSE_EXPORT_TILE_BYTES", 2048, raising=False)
    monkeypatch.setattr(model_dequant, "_PARO_DENSE_IDENTITY_BYTES", 2048, raising=False)
    decoded = convert_paro_file(
        tmp_path / "paro.safetensors",
        torch.float16,
        {"bits": 4, "group_size": group_size, "krot": krot, "sym": True},
        "cpu",
        transpose_weight=(lambda name: True) if transpose else None,
    )
    module.eval()
    with torch.inference_mode():
        effective = module(torch.eye(in_features, dtype=torch.float32))
    expected = effective.t().contiguous().to(torch.float16)
    expected = _published(expected, transpose)
    assert _bitwise_equal(decoded[f"{PREFIX}.weight"], expected)


@pytest.mark.parametrize("transpose", [False, True])
def test_vptq_tiled_export_matches_full_plane_decoder(
    tmp_path, monkeypatch, transpose
):
    out_features, in_features, group_size = 128, 128, 32
    group_num = in_features // group_size
    num_centroids, vector_len = 16, 8
    num_indices = (out_features + vector_len - 1) // vector_len
    generator = torch.Generator().manual_seed(29)
    codes = torch.randint(
        0, num_centroids, (group_num, num_indices, group_size),
        generator=generator, dtype=torch.int64,
    )
    indices = pack_vptq_indices(codes, 4)
    centroids = (
        torch.randn(
            (group_num, num_centroids * vector_len),
            generator=generator,
            dtype=torch.float32,
        )
        * 0.1
    ).half()
    path = tmp_path / "vptq.safetensors"
    save_file(
        {
            f"{PREFIX}.indices": indices,
            f"{PREFIX}.centroids.weight": centroids,
        },
        str(path),
    )
    config = {
        "bits": 4,
        "vector_lens": [-1, 8],
        "num_centroids": [-1, 16],
        "num_res_centroids": [-1, -1],
        "npercent": 0.0,
        "group_size": 32,
        "group_num": -1,
        "enable_norm": False,
        "norm_dim": 0,
        "enable_perm": False,
    }
    monkeypatch.setattr(model_dequant, "_DENSE_EXPORT_TILE_BYTES", 2048, raising=False)
    decoded = convert_vptq_file(
        path,
        torch.float16,
        config,
        "cpu",
        shapes={PREFIX: (out_features, in_features, transpose)},
    )
    module = VPTQLinear(
        bits=4,
        in_features=in_features,
        out_features=out_features,
        bias=False,
        register_buffers=True,
        name=PREFIX,
        vector_lens=[-1, 8],
        num_centroids=[-1, 16],
        num_res_centroids=[-1, -1],
        npercent=0.0,
        group_size=32,
        group_num=-1,
        enable_norm=False,
        norm_dim=0,
        enable_perm=False,
        dtype=centroids.dtype,
    )
    module.load_state_dict(
        {"indices": indices, "centroids.weight": centroids}
    )
    module._validate_loaded_state()
    full = module.dequantize(dtype=torch.float32).to(torch.float16)
    expected = full.t().contiguous() if transpose else full
    assert _bitwise_equal(decoded[f"{PREFIX}.weight"], expected)


@pytest.mark.parametrize(
    "target_dtype", [torch.float16, torch.bfloat16, torch.float32]
)
def test_embedding_tiled_materialization_is_bitwise_equal(tmp_path, target_dtype):
    vocab, dim = 128, 64
    module = TorchQuantEmbeddings(
        bits=4,
        group_size=32,
        sym=True,
        desc_act=False,
        in_features=vocab,
        out_features=dim,
        bias=False,
        pack_dtype=torch.int32,
        register_buffers=True,
        compile=False,
    )
    module.post_init()
    module.set_embedding_output_dtype(target_dtype)
    generator = torch.Generator().manual_seed(31)
    module.qweight.copy_(
        torch.randint(
            -(2**31), 2**31 - 1, module.qweight.shape,
            generator=generator, dtype=torch.int32,
        )
    )
    module.qzeros.copy_(
        torch.randint(
            -(2**31), 2**31 - 1, module.qzeros.shape,
            generator=generator, dtype=torch.int32,
        )
    )
    module.scales.copy_(
        torch.rand(module.scales.shape, generator=generator, dtype=torch.float32)
        * 0.5 + 0.5
    )
    module.g_idx.copy_(torch.arange(vocab, dtype=torch.int32) // 32)
    decode_dtype = module._embedding_decode_dtype(target_dtype)
    expected = module.dequantize_weight(dtype=decode_dtype).to(target_dtype)

    class _Holder(nn.Module):
        def __init__(self, embedding):
            super().__init__()
            self.emb = embedding

    model = _Holder(module)
    dequantize_model(model, dtype=target_dtype)
    assert _bitwise_equal(model.emb.weight, expected)


@pytest.mark.parametrize("layout", ["gemm", "gemv"])
@pytest.mark.parametrize("device", DEVICES)
def test_awq_dense_export_peak_is_bounded(tmp_path, layout, device):
    size = 2048
    path = tmp_path / "awq.safetensors"
    _write_awq(path, layout, 4, size, size, 128)

    def run():
        return convert_awq_file(
            path,
            torch.float16,
            device,
            config={"format": layout, "bits": 4, "group_size": 128},
        )

    peak = _measure_peak_mib(torch.device(device), run)
    assert peak < 40.0, f"{layout} export peak {peak:.1f} MiB"


def _shard_cases():
    cases = [("fp8", "cpu"), ("mx", "cpu")]
    if torch.cuda.is_available():
        cases.extend(
            [("fp8", "cuda:0"), ("nvfp4", "cuda:0"), ("mx", "cuda:0")]
        )
    return cases


@pytest.mark.parametrize("kind,device", _shard_cases())
def test_shard_dense_export_peak_is_bounded(tmp_path, kind, device):
    size = 2048
    key = f"{PREFIX}.weight"
    path = tmp_path / "shard.safetensors"
    generator = torch.Generator().manual_seed(7)
    if kind == "fp8":
        weight = torch.randint(
            0, 256, (size, size), generator=generator, dtype=torch.int32
        ).to(torch.uint8).view(torch.float8_e4m3fn)
        scale = torch.rand(
            (size // 128, size // 128), generator=generator, dtype=torch.float32
        ) * 0.5 + 0.5
        scale_key = key + "_scale_inv"
        save_file({key: weight, scale_key: scale}, str(path))
        lookup = _ShardTensorLookup(
            model_path=tmp_path,
            device=device,
            weight_map={key: path.name, scale_key: path.name},
        )

        def run():
            with safe_open(str(path), framework="pt", device=device) as reader:
                return convert_fp8_shard(
                    reader,
                    torch.float16,
                    block_shape=(128, 128),
                    scale_semantics="inverse",
                    tensor_lookup=lookup,
                )

        limit = 48.0
    elif kind == "nvfp4":
        weight = torch.randint(
            0, 256, (size, size // 2), generator=generator, dtype=torch.uint8
        )
        scale = torch.randint(
            1, 120, (size, size // 16), generator=generator, dtype=torch.uint8
        ).view(torch.float8_e4m3fn)
        save_file(
            {key: weight, key + "_scale": scale, key + "_scale_2": torch.tensor(0.25)},
            str(path),
        )

        def run():
            with safe_open(str(path), framework="pt", device=device) as reader:
                return convert_nvfp4_shard(
                    reader, torch.float16, raw_e4m3_scales=True
                )

        limit = 100.0
    else:
        weight = torch.randint(
            0, 256, (size, size), generator=generator, dtype=torch.uint8
        ).view(torch.float8_e4m3fn)
        scale = torch.randint(
            119, 135, (size, size // 32), generator=generator, dtype=torch.uint8
        )
        save_file(
            {key: weight, key + "_scale": scale, key + "_scale_2": torch.tensor(0.5)},
            str(path),
        )

        def run():
            with safe_open(str(path), framework="pt", device=device) as reader:
                return convert_mx_shard(reader, torch.float16)

        limit = 45.0

    peak = _measure_peak_mib(torch.device(device), run)
    assert peak < limit, f"{kind} export peak {peak:.1f} MiB"


def test_qqq_dense_export_peak_is_bounded(tmp_path):
    size = 2048
    module = QQQTorchLinear(
        bits=4,
        group_size=128,
        desc_act=False,
        sym=True,
        in_features=size,
        out_features=size,
        bias=False,
        register_buffers=True,
    )
    generator = torch.Generator().manual_seed(1)
    module.B.copy_(
        torch.randint(
            -(2**31), 2**31 - 1, module.B.shape,
            generator=generator, dtype=torch.int32,
        )
    )
    module.s_group.copy_(
        torch.rand(module.s_group.shape, generator=generator, dtype=torch.float32)
        * 0.5 + 0.5
    )
    module.s_channel.copy_(
        torch.rand(module.s_channel.shape, generator=generator, dtype=torch.float32)
        * 0.5 + 0.5
    )
    path = tmp_path / "qqq.safetensors"
    save_file(
        {
            f"{PREFIX}.B": module.B,
            f"{PREFIX}.s_group": module.s_group,
            f"{PREFIX}.s_channel": module.s_channel,
        },
        str(path),
    )
    peak = _measure_peak_mib(
        torch.device("cpu"),
        lambda: convert_qqq_file(
            path, torch.float16, {"bits": 4, "group_size": 128}, "cpu"
        ),
    )
    assert peak < 30.0, f"qqq export peak {peak:.1f} MiB"


def test_nf12_dense_export_peak_is_bounded(tmp_path):
    size = 2048
    module = NF12Linear(
        bits=12,
        in_features=size,
        out_features=size,
        bias=False,
        register_buffers=True,
        dtype=torch.bfloat16,
    )
    generator = torch.Generator().manual_seed(2)
    module.nf12_packed.copy_(
        torch.randint(
            0, 256, module.nf12_packed.shape,
            generator=generator, dtype=torch.int32,
        ).to(torch.uint8)
    )
    module.nf12_exp_base.fill_(120)
    path = tmp_path / "nf12.safetensors"
    save_file(
        {
            f"{PREFIX}.nf12_packed": module.nf12_packed,
            f"{PREFIX}.nf12_escapes": module.nf12_escapes,
            f"{PREFIX}.nf12_exp_base": module.nf12_exp_base,
        },
        str(path),
    )
    peak = _measure_peak_mib(
        torch.device("cpu"),
        lambda: convert_nf12_file(path, torch.float16, {}, "cpu"),
    )
    assert peak < 36.0, f"nf12 export peak {peak:.1f} MiB"


def test_paro_dense_export_peak_is_bounded(tmp_path):
    size = 2048
    module = ParoLinear(
        bits=4,
        group_size=128,
        sym=True,
        desc_act=False,
        in_features=size,
        out_features=size,
        bias=False,
        register_buffers=True,
        krot=8,
    )
    generator = torch.Generator().manual_seed(3)
    module.qweight.copy_(
        torch.randint(
            -(2**31), 2**31 - 1, module.qweight.shape,
            generator=generator, dtype=torch.int32,
        )
    )
    module.qzeros.copy_(
        torch.randint(
            -(2**31), 2**31 - 1, module.qzeros.shape,
            generator=generator, dtype=torch.int32,
        )
    )
    module.scales.copy_(
        (
            torch.rand(module.scales.shape, generator=generator, dtype=torch.float32)
            * 0.5 + 0.5
        ).half()
    )
    path = tmp_path / "paro.safetensors"
    save_file(
        {
            f"{PREFIX}.qweight": module.qweight,
            f"{PREFIX}.qzeros": module.qzeros,
            f"{PREFIX}.scales": module.scales,
            f"{PREFIX}.pairs": module.pairs,
            f"{PREFIX}.theta": module.theta,
            f"{PREFIX}.channel_scales": module.channel_scales,
        },
        str(path),
    )
    peak = _measure_peak_mib(
        torch.device("cpu"),
        lambda: convert_paro_file(
            path,
            torch.float16,
            {"bits": 4, "group_size": 128, "krot": 8, "sym": True},
            "cpu",
        ),
    )
    assert peak < 46.0, f"paro export peak {peak:.1f} MiB"


def test_vptq_dense_export_peak_is_bounded(tmp_path):
    size = 4096
    group_size, num_centroids, vector_len = 32, 16, 8
    group_num = size // group_size
    num_indices = (size + vector_len - 1) // vector_len
    generator = torch.Generator().manual_seed(29)
    codes = torch.randint(
        0, num_centroids, (group_num, num_indices, group_size),
        generator=generator, dtype=torch.int64,
    )
    indices = pack_vptq_indices(codes, 4)
    centroids = (
        torch.randn(
            (group_num, num_centroids * vector_len),
            generator=generator,
            dtype=torch.float32,
        )
        * 0.1
    ).half()
    path = tmp_path / "vptq.safetensors"
    save_file(
        {
            f"{PREFIX}.indices": indices,
            f"{PREFIX}.centroids.weight": centroids,
        },
        str(path),
    )
    config = {
        "bits": 4,
        "vector_lens": [-1, 8],
        "num_centroids": [-1, 16],
        "num_res_centroids": [-1, -1],
        "npercent": 0.0,
        "group_size": 32,
        "group_num": -1,
        "enable_norm": False,
        "norm_dim": 0,
        "enable_perm": False,
    }
    peak = _measure_peak_mib(
        torch.device("cpu"),
        lambda: convert_vptq_file(
            path,
            torch.float16,
            config,
            "cpu",
            shapes={PREFIX: (size, size, False)},
        ),
    )
    assert peak < 60.0, f"vptq export peak {peak:.1f} MiB"


def _embedding_materialization_peak(
    vocab: int, dim: int, target_dtype: torch.dtype, device: str
) -> float:
    module = TorchQuantEmbeddings(
        bits=4,
        group_size=128,
        sym=True,
        desc_act=False,
        in_features=vocab,
        out_features=dim,
        bias=False,
        pack_dtype=torch.int32,
        register_buffers=True,
        compile=False,
    )
    module.post_init()
    module.set_embedding_output_dtype(target_dtype)
    generator = torch.Generator().manual_seed(5)
    module.qweight.copy_(
        torch.randint(
            -(2**31), 2**31 - 1, module.qweight.shape,
            generator=generator, dtype=torch.int32,
        )
    )
    module.qzeros.copy_(
        torch.randint(
            -(2**31), 2**31 - 1, module.qzeros.shape,
            generator=generator, dtype=torch.int32,
        )
    )
    module.scales.copy_(
        torch.rand(module.scales.shape, generator=generator, dtype=torch.float32)
        * 0.5 + 0.5
    )
    module.g_idx.copy_(torch.arange(vocab, dtype=torch.int32) // 128)

    class _Holder(nn.Module):
        def __init__(self, embedding):
            super().__init__()
            self.emb = embedding

    model = _Holder(module)
    if torch.device(device).type == "cuda":
        model = model.to(device)
    return _measure_peak_mib(
        torch.device(device),
        lambda: dequantize_model(model, dtype=target_dtype),
        warmup=False,
    )


def test_embedding_cpu_materialization_peak_is_bounded():
    peak = _embedding_materialization_peak(2048, 2048, torch.bfloat16, "cpu")
    assert peak < 58.0, f"embedding CPU materialization peak {peak:.1f} MiB"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_embedding_cuda_materialization_peak_is_bounded():
    peak = _embedding_materialization_peak(4096, 4096, torch.bfloat16, "cuda:0")
    assert peak < 120.0, f"embedding CUDA materialization peak {peak:.1f} MiB"
