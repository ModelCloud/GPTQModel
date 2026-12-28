# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Bounded-memory GPTQ dense conversion must preserve every decoded byte.

The decoder previously materialized unpacked codes, expanded zeros/scales, and
the float weight for a whole module at once.  These tests pin both the bounded
peak on accelerator shards and bitwise parity across packing layouts, SINQ
scales, rotated projections, and multi-module shards.
"""

import json

import pytest
import torch
from safetensors.torch import load_file, save_file

from gptqmodel.utils import model_dequant
from gptqmodel.utils.model_dequant import (
    _correct_gptq_v1_qzeros,
    convert_gptq_file,
    dequantize_model,
    pack_cols,
    unpack_cols,
    unpack_rows,
)
from gptqmodel.utils.planar_packing import PLANAR_BITS, planar_pack_rows
from tests.test_model_dequant_dense import _pack_rows


def _planar(bits: int, checkpoint_format: str) -> bool:
    return checkpoint_format == "gptq_p" or bits in PLANAR_BITS


def _packed_tensors(
    prefix: str,
    *,
    bits: int,
    checkpoint_format: str,
    in_features: int,
    out_features: int,
    group_size: int,
    seed: int,
) -> dict[str, torch.Tensor]:
    generator = torch.Generator().manual_seed(seed)
    num_groups = in_features // group_size
    high = (1 << bits) - 1
    codes = torch.randint(0, high + 1, (in_features, out_features), generator=generator, dtype=torch.int32)
    zeros = torch.randint(0, high + 1, (num_groups, out_features), generator=generator, dtype=torch.int32)
    scales = torch.rand((num_groups, out_features), generator=generator, dtype=torch.float32) + 0.125
    # Interleaved group assignment exercises non-monotonic g_idx gathers.
    g_idx = torch.arange(in_features, dtype=torch.int32) % num_groups
    planar = _planar(bits, checkpoint_format)
    if checkpoint_format == "gptq":
        stored_zeros = (zeros - 1) & high
    else:
        stored_zeros = zeros
    if planar:
        qweight = planar_pack_rows(codes, bits)
    else:
        qweight = _pack_rows(codes, bits)
    return {
        f"{prefix}.qweight": qweight,
        f"{prefix}.qzeros": pack_cols(stored_zeros, bits, pack_dtype=torch.int32, planar=planar),
        f"{prefix}.scales": scales,
        f"{prefix}.g_idx": g_idx,
    }


def _full_reference(
    tensors: dict[str, torch.Tensor],
    prefix: str,
    *,
    bits: int,
    checkpoint_format: str,
    in_features: int,
    out_features: int,
    target_dtype: torch.dtype,
) -> torch.Tensor:
    planar = _planar(bits, checkpoint_format)
    qweight = tensors[f"{prefix}.qweight"]
    qzeros = tensors[f"{prefix}.qzeros"]
    scales = tensors[f"{prefix}.scales"]
    g_idx = tensors[f"{prefix}.g_idx"].to(torch.long)
    if checkpoint_format == "gptq" and not planar:
        qzeros = _correct_gptq_v1_qzeros(qzeros, bits, planar=planar)
    codes = unpack_rows(qweight, bits, planar=planar)[:in_features]
    zeros = unpack_cols(qzeros, bits, planar=planar)[:, :out_features]
    weight = (codes.to(torch.float32) - zeros.to(torch.float32)[g_idx]) * scales.to(torch.float32)[g_idx]
    return weight.T.to(target_dtype).contiguous()


@pytest.fixture(params=["cpu", "cuda"])
def device(request):
    if request.param == "cuda" and not torch.cuda.is_available():
        pytest.skip("accelerator required")
    return request.param


@pytest.mark.parametrize(
    ("bits", "checkpoint_format", "in_features", "out_features", "group_size"),
    [
        (2, "gptq_v2", 80, 96, 16),
        (4, "gptq_v2", 80, 96, 16),
        (8, "gptq_v2", 80, 96, 16),
        (4, "gptq", 80, 96, 16),
        (3, "gptq_v2", 128, 96, 16),
        (3, "gptq", 128, 96, 16),
        (3, "gptq_p", 128, 96, 16),
        (5, "gptq_p", 128, 96, 16),
        (6, "gptq_p", 128, 96, 16),
        (7, "gptq_p", 128, 96, 16),
    ],
)
@pytest.mark.parametrize("target_dtype", [torch.float16, torch.float32])
def test_convert_gptq_file_chunked_bitwise_matches_full_reference(
    tmp_path,
    monkeypatch,
    device,
    bits,
    checkpoint_format,
    in_features,
    out_features,
    group_size,
    target_dtype,
):
    prefix = "model.layers.0.mlp.down_proj"
    tensors = _packed_tensors(
        prefix,
        bits=bits,
        checkpoint_format=checkpoint_format,
        in_features=in_features,
        out_features=out_features,
        group_size=group_size,
        seed=10885 + bits,
    )
    path = tmp_path / "model.safetensors"
    save_file(tensors, str(path))

    # Force several logical-row chunks, including a short tail for 80 rows.
    monkeypatch.setattr(
        model_dequant,
        "_GPTQ_DEQUANT_CHUNK_ELEMENTS",
        out_features * 32,
        raising=False,
    )
    decoded = convert_gptq_file(
        path,
        target_dtype,
        {"bits": bits, "checkpoint_format": checkpoint_format},
        device,
    )
    expected = _full_reference(
        tensors,
        prefix,
        bits=bits,
        checkpoint_format=checkpoint_format,
        in_features=in_features,
        out_features=out_features,
        target_dtype=target_dtype,
    )
    actual = decoded[f"{prefix}.weight"]
    assert actual.device.type == "cpu"
    assert actual.dtype == target_dtype
    assert torch.equal(actual, expected)


@pytest.mark.parametrize(
    ("scale_kind", "codebook"),
    [("1d", "uniform"), ("2d", "uniform"), ("2d", "nf4")],
)
def test_convert_gptq_file_chunked_sinq_bitwise_parity(tmp_path, monkeypatch, device, scale_kind, codebook):
    bits = 4
    in_features, out_features, group_size = 128, 80, 64
    num_groups = in_features // group_size
    prefix = "model.layers.0.self_attn.o_proj"
    generator = torch.Generator().manual_seed(2026)
    high = (1 << bits) - 1
    codes = torch.randint(0, high + 1, (in_features, out_features), generator=generator, dtype=torch.int32)
    zeros = torch.randint(0, high + 1, (num_groups, out_features), generator=generator, dtype=torch.int32)
    scales = torch.rand((num_groups, out_features), generator=generator, dtype=torch.float32) + 0.125
    g_idx = torch.arange(in_features, dtype=torch.int32) // group_size
    if scale_kind == "1d":
        sinq_scale = torch.rand(in_features, generator=generator, dtype=torch.float32) + 0.5
    else:
        tiles = (out_features + group_size - 1) // group_size
        sinq_scale = torch.rand((tiles, in_features), generator=generator, dtype=torch.float32) + 0.5
    tensors = {
        f"{prefix}.qweight": _pack_rows(codes, bits),
        f"{prefix}.qzeros": pack_cols(zeros, bits, pack_dtype=torch.int32),
        f"{prefix}.scales": scales,
        f"{prefix}.g_idx": g_idx,
        f"{prefix}.sinq_scale": sinq_scale,
    }
    if codebook != "uniform":
        tensors[f"{prefix}.sinq_zero"] = torch.rand((num_groups, out_features), generator=generator, device="cpu")
    path = tmp_path / "model.safetensors"
    save_file(tensors, str(path))

    monkeypatch.setattr(
        model_dequant,
        "_GPTQ_DEQUANT_CHUNK_ELEMENTS",
        num_groups * 32,
        raising=False,
    )
    config = {
        "bits": bits,
        "group_size": group_size,
        "checkpoint_format": "gptq_v2",
        "codebook": codebook,
    }
    actual = convert_gptq_file(path, torch.float32, config, device, sinq=True)[f"{prefix}.weight"]

    g = g_idx.long()
    if codebook == "uniform":
        base = (codes.to(torch.float32) - zeros.to(torch.float32)[g]) * scales[g]
    else:
        from gptqmodel.quantization.sinq import codebook_tensor

        levels = codebook_tensor(codebook).to(torch.float32)
        codes_clamped = codes.to(torch.int64).clamp_(0, levels.numel() - 1)
        zero = tensors[f"{prefix}.sinq_zero"].to(torch.float32)[g]
        base = (levels[codes_clamped] - zero) * scales[g]
    if sinq_scale.ndim == 1:
        expected = base * sinq_scale.unsqueeze(1)
    else:
        expected = base.clone()
        for tile in range(sinq_scale.shape[0]):
            start = tile * group_size
            stop = min(start + group_size, out_features)
            if start >= stop:
                break
            expected[:, start:stop] *= sinq_scale[tile].unsqueeze(1)
    expected = expected.T.contiguous()
    assert torch.equal(actual, expected)


def test_convert_gptq_file_multi_module_chunked_bitwise_parity(tmp_path, monkeypatch):
    modules = [
        ("model.layers.0.self_attn.q_proj", 4, 80, 96, 1),
        ("model.layers.0.mlp.down_proj", 4, 128, 96, 2),
    ]
    tensors = {}
    expected = {}
    for prefix, bits, in_features, out_features, seed in modules:
        packed = _packed_tensors(
            prefix,
            bits=bits,
            checkpoint_format="gptq_v2",
            in_features=in_features,
            out_features=out_features,
            group_size=16,
            seed=seed,
        )
        tensors.update(packed)
        expected[f"{prefix}.weight"] = _full_reference(
            packed,
            prefix,
            bits=bits,
            checkpoint_format="gptq_v2",
            in_features=in_features,
            out_features=out_features,
            target_dtype=torch.float16,
        )
    path = tmp_path / "model.safetensors"
    save_file(tensors, str(path))
    monkeypatch.setattr(
        model_dequant,
        "_GPTQ_DEQUANT_CHUNK_ELEMENTS",
        96 * 16,
        raising=False,
    )
    decoded = convert_gptq_file(path, torch.float16, {"bits": 4, "checkpoint_format": "gptq_v2"}, "cpu")
    assert set(decoded) == set(expected)
    for key, value in expected.items():
        assert torch.equal(decoded[key], value), key


def test_convert_gptq_file_uses_explicit_target_dtype(tmp_path):
    prefix = "model.layers.0.mlp.down_proj"
    tensors = _packed_tensors(
        prefix,
        bits=4,
        checkpoint_format="gptq_v2",
        in_features=64,
        out_features=32,
        group_size=16,
        seed=10885,
    )
    path = tmp_path / "model.safetensors"
    save_file(tensors, str(path))
    actual = convert_gptq_file(path, torch.int16, {"bits": 4, "checkpoint_format": "gptq_v2"}, "cpu")
    expected = _full_reference(
        tensors,
        prefix,
        bits=4,
        checkpoint_format="gptq_v2",
        in_features=64,
        out_features=32,
        target_dtype=torch.int16,
    )
    assert actual[f"{prefix}.weight"].dtype == expected.dtype
    assert torch.equal(actual[f"{prefix}.weight"], expected)


@pytest.mark.parametrize(("field", "axis", "words", "error"), [
    ("qweight", 0, 1, "qweight expects rows divisible by 3"),
    ("qweight", 0, 3, "qweight"),
    ("qzeros", 1, 3, "qzeros"),
])
def test_convert_gptq_file_rejects_trailing_legacy_int3_words(tmp_path, field, axis, words, error):
    prefix = "model.layers.0.mlp.down_proj"
    tensors = _packed_tensors(
        prefix,
        bits=3,
        checkpoint_format="gptq_v2",
        in_features=64,
        out_features=32,
        group_size=16,
        seed=10885,
    )
    key = f"{prefix}.{field}"
    tensors[key] = torch.cat((tensors[key], tensors[key].narrow(axis, 0, words)), dim=axis)
    path = tmp_path / "model.safetensors"
    save_file(tensors, str(path))
    with pytest.raises(ValueError, match=error):
        convert_gptq_file(path, torch.float32, {"bits": 3, "checkpoint_format": "gptq_v2"}, "cpu")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="accelerator required")
@pytest.mark.parametrize("modules", [1, 3])
def test_convert_gptq_file_bounds_peak_memory(tmp_path, modules):
    in_features = out_features = 4096
    bits = 4
    group_size = 128
    num_groups = in_features // group_size
    pack_factor = 32 // bits
    tensors = {}
    generator = torch.Generator().manual_seed(10885)
    for index in range(modules):
        prefix = f"model.layers.{index}.mlp.down_proj"
        tensors.update(
            {
                f"{prefix}.qweight": torch.randint(
                    -(2**31),
                    2**31 - 1,
                    (in_features // pack_factor, out_features),
                    generator=generator,
                    dtype=torch.int32,
                ),
                f"{prefix}.qzeros": torch.randint(
                    -(2**31),
                    2**31 - 1,
                    (num_groups, out_features // pack_factor),
                    generator=generator,
                    dtype=torch.int32,
                ),
                f"{prefix}.scales": torch.rand(
                    (num_groups, out_features),
                    generator=generator,
                    dtype=torch.float32,
                ),
                f"{prefix}.g_idx": (torch.arange(in_features, dtype=torch.int32) // group_size),
            }
        )
    path = tmp_path / "model.safetensors"
    save_file(tensors, str(path))

    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    baseline = torch.cuda.memory_allocated()
    decoded = convert_gptq_file(
        path,
        torch.float16,
        {"bits": bits, "checkpoint_format": "gptq_v2"},
        "cuda",
    )
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated() - baseline
    assert len(decoded) == modules
    assert all(t.device.type == "cpu" and t.dtype == torch.float16 for t in decoded.values())

    # The CPU outputs accumulate by shard. The accelerator should hold only
    # one packed module (under 9 MiB) plus the same decode scratch in both cases.
    limit = 30 * 1024 * 1024
    assert peak < limit, f"GPTQ dense conversion peak {peak} bytes exceeded bound {limit} for {modules} module(s)"


@pytest.mark.parametrize(
    ("bits", "checkpoint_format", "in_features", "out_features"),
    [
        (4, "gptq_v2", 64, 64),
        (4, "gptq_v2", 192, 80),
        (3, "gptq_p", 128, 64),
        (5, "gptq_p", 128, 64),
    ],
)
def test_disk_dequantize_chunked_rotated_projection_bitwise_matches_full(
    tmp_path, monkeypatch, device, bits, checkpoint_format, in_features, out_features
):
    from gptqmodel.quantization.rotation.hadamard_utils import (
        fold_online_hadamard_weight,
        get_hadK,
    )

    prefix = "model.layers.0.mlp.down_proj"
    group_size = 16
    tensors = _packed_tensors(
        prefix,
        bits=bits,
        checkpoint_format=checkpoint_format,
        in_features=in_features,
        out_features=out_features,
        group_size=group_size,
        seed=10885,
    )
    source = tmp_path / "source"
    source.mkdir()
    config = {
        "architectures": ["LlamaForCausalLM"],
        "model_type": "llama",
        "hidden_size": out_features,
        "intermediate_size": in_features,
        "num_hidden_layers": 1,
        "num_attention_heads": 4,
        "num_key_value_heads": 4,
        "head_dim": out_features // 4,
        "vocab_size": 64,
        "max_position_embeddings": 64,
        "tie_word_embeddings": False,
        "quantization_config": {
            "quant_method": "gptq",
            "checkpoint_format": checkpoint_format,
            "bits": bits,
            "group_size": group_size,
            "sym": True,
            "desc_act": False,
            "rotation": "hadamard",
        },
    }
    (source / "config.json").write_text(json.dumps(config), encoding="utf-8")
    save_file(tensors, str(source / "model.safetensors"))

    dense = tmp_path / "dense"
    monkeypatch.setattr(
        model_dequant,
        "_GPTQ_DEQUANT_CHUNK_ELEMENTS",
        in_features * 32,
        raising=False,
    )
    dequantize_model(src=source, dst=dense, dtype=torch.float32, device=device)
    actual = load_file(str(dense / "model.safetensors"))[f"{prefix}.weight"]

    full = _full_reference(
        tensors,
        prefix,
        bits=bits,
        checkpoint_format=checkpoint_format,
        in_features=in_features,
        out_features=out_features,
        target_dtype=torch.float32,
    ).T.to(device)
    had_K, K = get_hadK(in_features)
    expected = fold_online_hadamard_weight(
        full, online_full_had=True, online_partial_had=False, had_K=had_K, K=K
    ).T.cpu().contiguous()
    assert torch.equal(actual, expected)
