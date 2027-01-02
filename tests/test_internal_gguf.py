# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
# GGUF format: ggml-org/llama.cpp, MIT, https://github.com/ggml-org/llama.cpp

import struct
import tracemalloc
import weakref
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from gptqmodel import RuntimeConfig
from gptqmodel.nn_modules.qlinear import gguf as gguf_qlinear
from gptqmodel.utils import internal_gguf
from gptqmodel.utils.kernel import KernelConfig


def test_internal_gguf_types_match_current_upstream_assignments():
    assert int(internal_gguf.GGMLQuantizationType.NVFP4) == 40
    assert int(internal_gguf.GGMLQuantizationType.Q1_0) == 41
    assert int(internal_gguf.GGMLQuantizationType.Q2_0) == 42
    assert internal_gguf.GGMLQuantizationType.Q1_0_g128 is internal_gguf.GGMLQuantizationType.Q1_0

    assert internal_gguf.GGML_QUANT_SIZES[internal_gguf.GGMLQuantizationType.Q8_1] == (32, 36)
    assert internal_gguf.GGML_QUANT_SIZES[internal_gguf.GGMLQuantizationType.NVFP4] == (64, 36)
    assert internal_gguf.GGML_QUANT_SIZES[internal_gguf.GGMLQuantizationType.Q1_0] == (128, 18)
    assert internal_gguf.GGML_QUANT_SIZES[internal_gguf.GGMLQuantizationType.Q2_0] == (64, 18)


def _encode_gguf_string(value: str) -> bytes:
    data = value.encode("utf-8")
    return struct.pack("<Q", len(data)) + data


def _write_minimal_gguf_tensor(tmp_path, *, tensor_type, shape, data):
    payload = bytearray()
    payload.extend(struct.pack("<I", internal_gguf.GGUF_MAGIC))
    payload.extend(struct.pack("<I", internal_gguf.GGUF_VERSION))
    payload.extend(struct.pack("<Q", 1))
    payload.extend(struct.pack("<Q", 0))
    payload.extend(_encode_gguf_string("weight"))
    payload.extend(struct.pack("<I", len(shape)))
    for dimension in shape:
        payload.extend(struct.pack("<Q", dimension))
    payload.extend(struct.pack("<I", int(tensor_type)))
    payload.extend(struct.pack("<Q", 0))
    payload.extend(b"\x00" * ((-len(payload)) % internal_gguf.GGUF_DEFAULT_ALIGNMENT))
    payload.extend(data)

    path = tmp_path / f"minimal-{tensor_type.name.lower()}.gguf"
    path.write_bytes(payload)
    return path


def test_internal_gguf_dequantizes_prism_q1_0_g128_blocks():
    scale = np.array([1.5], dtype=np.float16).view(np.uint8)
    sign_bits = (np.arange(128, dtype=np.uint8) % 3 == 0).astype(np.uint8)
    packed_bits = np.packbits(sign_bits, bitorder="little")
    row = np.concatenate([scale, packed_bits], axis=0).reshape(1, -1)

    actual = internal_gguf.dequantize(row, internal_gguf.GGMLQuantizationType.Q1_0_g128)
    expected = np.where(sign_bits == 1, np.float32(1.5), np.float32(-1.5)).reshape(1, 128)

    np.testing.assert_allclose(actual, expected, rtol=0.0, atol=0.0)


def test_internal_gguf_quantizes_official_q1_0_blocks():
    values = np.linspace(-2.0, 2.0, 128, dtype=np.float32).reshape(1, -1)

    packed = internal_gguf.quantize(values, internal_gguf.GGMLQuantizationType.Q1_0)
    actual = internal_gguf.dequantize(packed, internal_gguf.GGMLQuantizationType.Q1_0)

    expected_scale = np.mean(np.abs(values)).astype(np.float16).astype(np.float32)
    expected = np.where(values >= 0, expected_scale, -expected_scale)
    assert packed.shape == (1, 18)
    np.testing.assert_allclose(actual, expected, rtol=0.0, atol=0.0)


def test_internal_gguf_quantizes_and_dequantizes_official_q2_0_blocks():
    values = np.tile(np.array([-1.0, 0.0, 1.0, 0.0], dtype=np.float32), 16).reshape(1, -1)
    expected_packed = np.concatenate(
        [
            np.array([1.0], dtype=np.float16).view(np.uint8),
            np.full(16, 0x64, dtype=np.uint8),
        ]
    ).reshape(1, -1)

    actual_packed = internal_gguf.quantize(values, internal_gguf.GGMLQuantizationType.Q2_0)
    actual_values = internal_gguf.dequantize(expected_packed, internal_gguf.GGMLQuantizationType.Q2_0)

    np.testing.assert_array_equal(actual_packed, expected_packed)
    np.testing.assert_allclose(actual_values, values, rtol=0.0, atol=0.0)


@pytest.mark.parametrize(
    ("tensor_qtype", "block_size"),
    [
        (internal_gguf.GGMLQuantizationType.Q2_0, 64),
        (internal_gguf.GGMLQuantizationType.TQ1_0, 256),
        (internal_gguf.GGMLQuantizationType.TQ2_0, 256),
    ],
)
def test_internal_gguf_fallback_rounds_float32_half_thresholds(monkeypatch, tensor_qtype, block_size):
    monkeypatch.setattr(gguf_qlinear, "_GGUF_AVAILABLE", False)
    positive_below = np.nextafter(np.float32(0.5), np.float32(0.0))
    positive_above = np.nextafter(np.float32(0.5), np.float32(1.0))
    negative_below = np.nextafter(np.float32(-0.5), np.float32(-1.0))
    negative_above = np.nextafter(np.float32(-0.5), np.float32(0.0))

    values = np.zeros((1, block_size), dtype=np.float32)
    values[0, :7] = [
        1.0,
        positive_below,
        0.5,
        positive_above,
        negative_below,
        -0.5,
        negative_above,
    ]
    expected = np.zeros_like(values)
    expected[0, :7] = [1.0, 0.0, 1.0, 1.0, -1.0, -1.0, 0.0]

    packed = internal_gguf.quantize(values, tensor_qtype)
    actual = internal_gguf.dequantize(packed, tensor_qtype)

    np.testing.assert_array_equal(actual, expected)


def test_internal_gguf_dequantizes_nvfp4_blocks():
    scales = np.full(4, 64, dtype=np.uint8)
    packed_values = np.full(32, 0x91, dtype=np.uint8)
    packed = np.concatenate([scales, packed_values]).reshape(1, -1)

    actual = internal_gguf.dequantize(packed, internal_gguf.GGMLQuantizationType.NVFP4)
    expected_group = np.concatenate([np.ones(8, dtype=np.float32), -np.ones(8, dtype=np.float32)])
    expected = np.tile(expected_group, 4).reshape(1, -1)

    np.testing.assert_allclose(actual, expected, rtol=0.0, atol=0.0)


@pytest.mark.parametrize(
    ("tensor_qtype", "type_size", "block_size"),
    [
        (internal_gguf.GGMLQuantizationType.Q2_0, 18, 64),
        (internal_gguf.GGMLQuantizationType.TQ1_0, 54, 256),
        (internal_gguf.GGMLQuantizationType.TQ2_0, 66, 256),
        (internal_gguf.GGMLQuantizationType.MXFP4, 17, 32),
        (internal_gguf.GGMLQuantizationType.NVFP4, 36, 64),
    ],
)
def test_internal_gguf_new_dequantizers_preserve_leading_dimensions(tensor_qtype, type_size, block_size):
    one_dimensional = internal_gguf.dequantize(np.zeros(type_size, dtype=np.uint8), tensor_qtype)
    stacked = internal_gguf.dequantize(np.zeros((2, 3, type_size * 2), dtype=np.uint8), tensor_qtype)

    assert one_dimensional.shape == (block_size,)
    assert stacked.shape == (2, 3, block_size * 2)

    with pytest.raises(ValueError, match="row byte width"):
        internal_gguf.dequantize(np.zeros(type_size + 1, dtype=np.uint8), tensor_qtype)


def test_internal_gguf_dequantize_uses_torch_sign_only_path_when_requested(monkeypatch):
    scale = np.array([0.75], dtype=np.float16).view(np.uint8)
    sign_bits = (np.arange(128, dtype=np.uint8) % 5 < 2).astype(np.uint8)
    packed_bits = np.packbits(sign_bits, bitorder="little")
    row = np.concatenate([scale, packed_bits], axis=0).reshape(1, -1)
    expected = np.where(sign_bits == 1, np.float32(0.75), np.float32(-0.75)).reshape(1, 128)

    calls = {"count": 0}
    original = internal_gguf._dequantize_sign_only_torch_to_numpy

    def _wrapped(*args, **kwargs):
        calls["count"] += 1
        return original(*args, **kwargs)

    monkeypatch.setattr(internal_gguf, "_dequantize_sign_only_torch_to_numpy", _wrapped)

    actual = internal_gguf.dequantize(
        row,
        internal_gguf.GGMLQuantizationType.Q1_0_g128,
        policy=KernelConfig(gguf_dequant_device="cpu"),
    )

    assert calls["count"] == 1
    np.testing.assert_allclose(actual, expected, rtol=0.0, atol=0.0)


def test_internal_gguf_dequantize_to_torch_returns_exact_prism_tensor():
    scale = np.array([0.5], dtype=np.float16).view(np.uint8)
    sign_bits = (np.arange(128, dtype=np.uint8) % 7 < 3).astype(np.uint8)
    packed_bits = np.packbits(sign_bits, bitorder="little")
    row = np.concatenate([scale, packed_bits], axis=0).reshape(1, -1)
    expected = np.where(sign_bits == 1, np.float32(0.5), np.float32(-0.5)).reshape(1, 128)

    actual = internal_gguf.dequantize_to_torch(
        row,
        internal_gguf.GGMLQuantizationType.Q1_0_g128,
        device="cpu",
        dtype=torch.float32,
    )

    assert isinstance(actual, torch.Tensor)
    assert actual.device.type == "cpu"
    assert actual.dtype == torch.float32
    np.testing.assert_allclose(actual.numpy(), expected, rtol=0.0, atol=0.0)


def test_internal_gguf_reader_reads_minimal_f32_tensor(tmp_path):
    tensor = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32)
    path = _write_minimal_gguf_tensor(
        tmp_path,
        tensor_type=internal_gguf.GGMLQuantizationType.F32,
        shape=(2, 2),
        data=tensor.tobytes(),
    )

    reader = internal_gguf.GGUFReader(path)

    assert len(reader.tensors) == 1
    assert reader.tensors[0].name == "weight"
    assert reader.tensors[0].tensor_type == internal_gguf.GGMLQuantizationType.F32
    np.testing.assert_allclose(reader.tensors[0].data, tensor, rtol=0.0, atol=0.0)


def test_internal_gguf_bf16_reader_reinterprets_byte_pairs(tmp_path):
    values = torch.tensor(
        [
            [1.0, -2.5, 3.14, 0.001],
            [70144.0, -0.5, 2.0, -3.0],
        ],
        dtype=torch.bfloat16,
    )
    encoded = values.view(torch.uint16).numpy().view(np.uint8).reshape(2, 8)
    path = _write_minimal_gguf_tensor(
        tmp_path,
        tensor_type=internal_gguf.GGMLQuantizationType.BF16,
        shape=(4, 2),
        data=encoded.tobytes(),
    )

    reader = internal_gguf.GGUFReader(path)
    stored = reader.tensors[0].data
    assert stored.dtype == np.uint8
    assert stored.shape == (2, 8)

    oracle_u16 = np.ascontiguousarray(stored).view(np.uint16)
    oracle = np.left_shift(oracle_u16.astype(np.uint32), np.uint32(16)).view(
        np.float32
    )
    expected = values.float().numpy()
    actual = internal_gguf.dequantize(
        stored,
        internal_gguf.GGMLQuantizationType.BF16,
    )
    torch_actual = internal_gguf.dequantize_to_torch(
        stored,
        internal_gguf.GGMLQuantizationType.BF16,
        device="cpu",
        dtype=torch.float32,
    )
    qlinear_actual = gguf_qlinear._dequantize_gguf_tensor_numpy(stored, "BF16")

    np.testing.assert_array_equal(actual, oracle)
    np.testing.assert_array_equal(actual, expected)
    torch.testing.assert_close(torch_actual, torch.from_numpy(expected), rtol=0, atol=0)
    np.testing.assert_array_equal(qlinear_actual, expected)


def test_internal_gguf_bf16_torch_decode_peak_is_bounded():
    rows, columns = 2048, 4096
    packed = np.zeros((rows, columns * 2), dtype=np.uint8)
    packed.view(np.uint16)[:] = 0x3F80  # 1.0 in BF16.

    tracemalloc.start()
    try:
        baseline, _ = tracemalloc.get_traced_memory()
        tracemalloc.reset_peak()
        tensor = internal_gguf.dequantize_to_torch(
            packed,
            internal_gguf.GGMLQuantizationType.BF16,
            device="cpu",
            dtype=torch.float32,
        )
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    output_bytes = rows * columns * torch.float32.itemsize
    # The decoder owns one FP32 output. A second full-size uint32/float32
    # copy (the old astype plus left_shift and the extra .copy()) peaked at
    # twice this size.
    assert peak - baseline <= output_bytes + 8 * 1024 * 1024
    assert tensor.shape == (rows, columns)
    assert tensor.dtype == torch.float32
    assert tensor[0, 0].item() == 1.0


def test_internal_gguf_reader_uses_current_nvfp4_storage_size(tmp_path):
    packed = np.arange(36, dtype=np.uint8)
    path = _write_minimal_gguf_tensor(
        tmp_path,
        tensor_type=internal_gguf.GGMLQuantizationType.NVFP4,
        shape=(64,),
        data=packed.tobytes(),
    )

    tensor = internal_gguf.GGUFReader(path).tensors[0]

    assert tensor.tensor_type == internal_gguf.GGMLQuantizationType.NVFP4
    assert tensor.n_elements == 64
    assert tensor.n_bytes == 36
    np.testing.assert_array_equal(tensor.data, packed)
    assert internal_gguf.dequantize(tensor.data, tensor.tensor_type).shape == (64,)


def test_internal_gguf_reader_uses_current_q8_1_storage_size(tmp_path):
    packed = np.arange(36, dtype=np.uint8)
    path = _write_minimal_gguf_tensor(
        tmp_path,
        tensor_type=internal_gguf.GGMLQuantizationType.Q8_1,
        shape=(32,),
        data=packed.tobytes(),
    )

    tensor = internal_gguf.GGUFReader(path).tensors[0]

    assert tensor.tensor_type == internal_gguf.GGMLQuantizationType.Q8_1
    assert tensor.n_elements == 32
    assert tensor.n_bytes == 36
    np.testing.assert_array_equal(tensor.data, packed)


@pytest.mark.parametrize(
    ("tensor_qtype", "bits_alias"),
    [
        (internal_gguf.GGMLQuantizationType.Q1_0, "q1_0"),
        (internal_gguf.GGMLQuantizationType.Q2_0, "q2_0"),
    ],
)
def test_internal_gguf_inspect_quantized_checkpoint_detects_qwen3_spec(tensor_qtype, bits_alias):
    class _Field:
        def __init__(self, value):
            self._value = value

        def contents(self, index_or_slice=slice(None)):
            del index_or_slice
            return self._value

    reader = SimpleNamespace(
        tensors=[
            SimpleNamespace(
                name="blk.0.attn_q.weight",
                tensor_type=tensor_qtype,
            ),
            SimpleNamespace(
                name="blk.0.ffn_gate.weight",
                tensor_type=tensor_qtype,
            ),
            SimpleNamespace(
                name="output.weight",
                tensor_type=tensor_qtype,
            ),
        ],
        get_field=lambda key: _Field("qwen3") if key == "general.architecture" else None,
    )

    spec = internal_gguf.inspect_quantized_checkpoint(reader)

    assert spec is not None
    assert spec.model_type == internal_gguf.MODEL_ARCH_QWEN3
    assert spec.bits_alias == bits_alias
    assert spec.tensor_qtype == tensor_qtype
    assert spec.lm_head_quantized is True


@pytest.mark.parametrize("tail", [b"", bytes(28), b"marker", bytes(32), bytes(27) + b"x"])
def test_gguf_accepts_only_tensor_data_and_final_alignment(tmp_path, tail):
    path = _write_minimal_gguf_tensor(
        tmp_path, tensor_type=internal_gguf.GGMLQuantizationType.F32,
        shape=(1,), data=struct.pack("<f", 1.25) + tail,
    )
    if tail in (b"", bytes(28)):
        assert internal_gguf.GGUFReader(path).get_tensor(0).data.item() == 1.25
    else:
        with pytest.raises(ValueError, match="Unsafe GGUF"):
            internal_gguf.GGUFReader(path)


@pytest.mark.parametrize("policy", [True, False])
def test_public_gguf_refuses_overlay_before_transformers(tmp_path, monkeypatch, policy):
    from transformers import PreTrainedConfig

    from gptqmodel import GPTQModel, PlacementConfig

    path = _write_minimal_gguf_tensor(
        tmp_path, tensor_type=internal_gguf.GGMLQuantizationType.F32, shape=(1,), data=bytes(4),
    )
    internal_gguf.validate_gguf_file(path)
    with path.open("ab") as stream:
        stream.write(b"marker")
    monkeypatch.setattr(PreTrainedConfig, "get_config_dict", lambda *a, **kw: pytest.fail("read unsafe GGUF"))
    with pytest.raises(ValueError, match="Unsafe GGUF"):
        GPTQModel.load(str(path), placement=PlacementConfig(device="cpu"), runtime=RuntimeConfig(gguf_native_quantized_loader=policy))


@pytest.mark.parametrize("key", ["tokenizer.chat_template", "tokenizer.chat_template.tool_use"])
def test_gguf_template_checked_even_without_tensors(tmp_path, key):
    template = "{{ messages[0].content }}\u2063"
    field = _encode_gguf_string(key) + struct.pack("<I", 8) + _encode_gguf_string(template)
    path = tmp_path / "metadata.gguf"
    path.write_bytes(b"GGUF" + struct.pack("<IQQ", 3, 0, 1) + field)
    with pytest.raises(ValueError, match="Unsafe chat template"):
        internal_gguf.validate_gguf_file(path)


def test_gguf_padding_and_extents_follow_physical_order(tmp_path):
    # Independent two-tensor file with the descriptor order reversed.
    path = tmp_path / "layout.gguf"
    def descriptor(name, offset):
        return _encode_gguf_string(name) + struct.pack("<IQIQ", 1, 1, 0, offset)

    header = b"GGUF" + struct.pack("<IQQ", 3, 2, 0)
    def write(second, *, metadata_pad=0, tensor_pad=0, truncate=False):
        directory = header + descriptor("b", second) + descriptor("a", 0)
        payload = struct.pack("<f", 2) + bytes([tensor_pad]) * 28 + struct.pack("<f", 3)
        path.write_bytes(directory + bytes([metadata_pad]) * (-len(directory) % 32) + (payload[:-1] if truncate else payload))

    write(32)
    assert [t.data.item() for t in internal_gguf.GGUFReader(path).tensors] == [3, 2]
    for offset, options in [(0, {}), (4, {}), (64, {}), (32, {"metadata_pad": 1}),
                            (32, {"tensor_pad": 1}), (32, {"truncate": True})]:
        write(offset, **options)
        with pytest.raises(ValueError, match="Unsafe GGUF"):
            internal_gguf.validate_gguf_file(path)


def test_dequantize_to_torch_keeps_same_dtype_bits_and_owns_them():
    # NaN payload, -0, +0 and -Inf must survive a same-dtype BF16 load.
    bits = np.array([[0x7FC1, 0x8000, 0x0000, 0xFF80]], dtype=np.uint16)
    actual = internal_gguf.dequantize_to_torch(
        bits.view(np.uint8),
        internal_gguf.GGMLQuantizationType.BF16,
        device="cpu",
        dtype=torch.bfloat16,
    )
    assert actual.dtype == torch.bfloat16
    assert torch.equal(actual.view(torch.int16), torch.from_numpy(bits.view(np.int16)))

    half = np.array([[1.0, -2.5]], dtype=np.float16)
    actual_half = internal_gguf.dequantize_to_torch(
        half,
        internal_gguf.GGMLQuantizationType.F16,
        device="cpu",
        dtype=torch.float16,
    )
    assert actual_half.dtype == torch.float16
    assert torch.equal(actual_half, torch.from_numpy(half))

    # The result must not borrow the caller's buffer.
    raw = np.array([[0x3F80, 0x3F80]], dtype=np.uint16).view(np.uint8).copy()
    owned = internal_gguf.dequantize_to_torch(
        raw,
        internal_gguf.GGMLQuantizationType.BF16,
        device="cpu",
        dtype=torch.bfloat16,
    )
    raw[...] = 0
    assert torch.equal(owned, torch.ones(1, 2, dtype=torch.bfloat16))


def test_gguf_mxfp4_pack_bounds_candidate_scratch():
    blocks = np.random.default_rng(42).standard_normal((8193, 32), dtype=np.float32)
    blocks[::257] = 0
    blocks[1::257] *= np.float32(1e-37)
    blocks.flags.writeable = False
    expected = np.concatenate([gguf_qlinear._gguf_quantize_mxfp4(part) for part in np.array_split(blocks, 13)])

    tracemalloc.start()
    try:
        baseline, _ = tracemalloc.get_traced_memory()
        tracemalloc.reset_peak()
        actual = gguf_qlinear._gguf_quantize_mxfp4(blocks)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    # Even one unchunked distance array would exceed 16 MiB.
    assert peak - baseline < 8 * 1024 * 1024
    np.testing.assert_array_equal(actual, expected)


def test_gguf_roundf_bounds_scratch_and_preserves_ties():
    values = np.arange(-524288, 524288, dtype=np.float32).reshape(-1, 32)[:, ::-1] / 8
    values[:, 0] = np.nextafter(values[:, 3], np.float32(0))
    values.flags.writeable = False
    # The FP64 reference keeps adjacent FP32 values distinct at half ties.
    expected = np.sign(values) * np.floor(np.abs(values.astype(np.float64)) + 0.5)

    tracemalloc.start()
    try:
        baseline, _ = tracemalloc.get_traced_memory()
        tracemalloc.reset_peak()
        actual = gguf_qlinear._gguf_roundf(values)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    assert peak - baseline < 2.5 * values.nbytes
    assert actual.dtype == values.dtype
    np.testing.assert_array_equal(actual, expected)


def test_gguf_iq4_nl_pack_bounds_search_scratch():
    blocks = np.random.default_rng(17).standard_normal((32769, 32), dtype=np.float32)
    blocks[::257] = 0
    blocks[1::257] *= np.float32(1e-37)
    blocks.flags.writeable = False
    expected = np.concatenate([gguf_qlinear._gguf_quantize_iq4_nl(part) for part in np.array_split(blocks, 17)])

    tracemalloc.start()
    try:
        baseline, _ = tracemalloc.get_traced_memory()
        tracemalloc.reset_peak()
        actual = gguf_qlinear._gguf_quantize_iq4_nl(blocks)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    # A single full FP64 scaling plane would require more than 8 MiB.
    assert peak - baseline < 5 * 1024 * 1024
    np.testing.assert_array_equal(actual, expected)


def test_gguf_q8_k_pack_bounds_reciprocal_overflow_scratch():
    blocks = np.random.default_rng(55).standard_normal((8193, 256), dtype=np.float32)
    blocks[::257] = 0
    blocks[1::1000] *= np.float32(1e-38)
    blocks.flags.writeable = False
    expected = np.concatenate([gguf_qlinear._gguf_quantize_q8_k(part) for part in np.array_split(blocks, 19)])

    tracemalloc.start()
    try:
        baseline, _ = tracemalloc.get_traced_memory()
        tracemalloc.reset_peak()
        actual = gguf_qlinear._gguf_quantize_q8_k(blocks)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    # Include the packed result and allow less than one full FP32 plane.
    assert peak - baseline < 8 * 1024 * 1024
    np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize("packer,center,offset", [
    (gguf_qlinear._gguf_quantize_q4_0, 8, 2),
    (gguf_qlinear._gguf_quantize_q5_0, 16, 6),
])
def test_gguf_pack_bounds_rounding_scratch(packer, center, offset):
    blocks = np.random.default_rng(56).standard_normal((32769, 32), dtype=np.float32)
    blocks[::257] = 0
    blocks[1::1000] *= np.float32(1e-9)
    # Pin scale to one and put half-integer inputs on both sides of the tile boundary.
    blocks[4095:4097, :4] = [-center, -0.5, 0.5, center - 0.5]
    blocks.flags.writeable = False
    expected = np.concatenate([packer(part) for part in np.array_split(blocks, 17)])

    tracemalloc.start()
    try:
        baseline, _ = tracemalloc.get_traced_memory()
        tracemalloc.reset_peak()
        actual = packer(blocks)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    # Include the packed result but exclude a full FP64 plane.
    assert peak - baseline < 4 * 1024 * 1024
    np.testing.assert_array_equal(actual, expected)
    np.testing.assert_array_equal(actual[4095:4097, offset:offset + 4] & 15, [[0, center % 16, (center + 1) % 16, 15]] * 2)
    if center == 16:
        np.testing.assert_array_equal(actual[4095:4097, 2] & 15, [14, 14])


@pytest.mark.parametrize("pack,center", [
    (gguf_qlinear._gguf_quantize_q4_1, 8),
    (gguf_qlinear._gguf_quantize_q5_1, 16),
])
def test_gguf_affine_pack_bounds_rounding_scratch(pack, center):
    blocks = np.random.default_rng(57).standard_normal((32769, 32), dtype=np.float32)
    blocks[::257] = -3
    # Unit scale puts half steps on either side of the center code.
    blocks[4095:4097, :4] = [-center, -0.5, 0.5, center - 1]
    blocks.flags.writeable = False
    expected = np.concatenate([pack(part) for part in np.array_split(blocks, 17)])

    tracemalloc.start()
    try:
        baseline, _ = tracemalloc.get_traced_memory()
        tracemalloc.reset_peak()
        actual = pack(blocks)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    assert peak - baseline < 4 * 1024 * 1024
    np.testing.assert_array_equal(actual, expected)
    boundary = actual[4095:4097]
    np.testing.assert_array_equal(boundary[:, :4].view(np.float16), [[1, -center]] * 2)
    if center == 8:
        np.testing.assert_array_equal(boundary[:, 4:8] & 15, [[0, 8, 9, 15]] * 2)
    else:
        np.testing.assert_array_equal(boundary[:, 4] & 15, [14, 14])
        np.testing.assert_array_equal(boundary[:, 8:12] & 15, [[0, 0, 1, 15]] * 2)


@pytest.mark.parametrize("pack,width,chunk", [
    (gguf_qlinear._gguf_quantize_q8_0, 32, 4096),
    (gguf_qlinear._gguf_quantize_q2_0, 64, 2048),
])
def test_gguf_pack_bounds_roundf_scratch(pack, width, chunk):
    blocks = np.random.default_rng(58).standard_normal((8 * chunk + 1, width), dtype=np.float32)
    blocks[::257] = 0
    # Unit scale on both sides of the chunk boundary and in the final block.
    rows = [chunk - 1, chunk, -1]
    if width == 32:
        blocks[rows, :5] = [127, -1.5, -0.5, 0.5, 1.5]
    else:
        blocks[rows] = 0
        blocks[rows, :4] = [-0.5, 0, 0.5, 1]
    blocks.flags.writeable = False
    expected = np.concatenate([pack(part) for part in np.array_split(blocks, 17)])

    tracemalloc.start()
    try:
        baseline, _ = tracemalloc.get_traced_memory()
        tracemalloc.reset_peak()
        actual = pack(blocks)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    # Include the packed result but exclude even one full FP32 plane.
    assert peak - baseline < 4 * 1024 * 1024
    np.testing.assert_array_equal(actual, expected)
    np.testing.assert_array_equal(actual[rows, :2].view(np.float16), [[1]] * 3)
    if width == 32:
        np.testing.assert_array_equal(actual[rows, 2:7].view(np.int8), [[127, -2, -1, 1, 2]] * 3)
    else:
        # Q2_0 encodes the four lanes as 0, 1, 2, 2 from least significant to most.
        np.testing.assert_array_equal(actual[rows, 2], [0b10100100] * 3)


@pytest.mark.parametrize("pack,first_byte", [
    (gguf_qlinear._gguf_quantize_tq1_0, 55),
    (gguf_qlinear._gguf_quantize_tq2_0, 0b10100100),
])
def test_gguf_ternary_pack_bounds_rounding_scratch(pack, first_byte):
    blocks = np.random.default_rng(59).standard_normal((4097, 256), dtype=np.float32)
    blocks[::257] = 0
    # Unit scale, codes 0, 1, 2, 2, 1 across the first five 32-lane groups.
    # TQ1 stores ceil(52 * 256 / 243), TQ2 packs the first four codes.
    rows = [511, 512, -1]
    blocks[rows] = 0
    blocks[rows, :160:32] = [-0.5, 0, 0.5, 1, 0]
    blocks.flags.writeable = False
    expected = np.concatenate([pack(part) for part in np.array_split(blocks, 17)])

    tracemalloc.start()
    try:
        baseline, _ = tracemalloc.get_traced_memory()
        tracemalloc.reset_peak()
        actual = pack(blocks)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    assert peak - baseline < 4 * 1024 * 1024
    np.testing.assert_array_equal(actual, expected)
    np.testing.assert_array_equal(actual[rows, -2:].view(np.float16), [[1]] * 3)
    np.testing.assert_array_equal(actual[rows, 0], [first_byte] * 3)


def test_gguf_q8_1_pack_bounds_rounding_scratch():
    blocks = np.random.default_rng(60).standard_normal((32769, 32), dtype=np.float32)
    blocks[::257] = 0
    rows = [4095, 4096, -1]
    blocks[rows] = 0
    blocks[rows, :4] = [127, -0.5, 0.5, 1.5]
    blocks.flags.writeable = False
    pack = gguf_qlinear._gguf_quantize_q8_1
    expected = np.concatenate([pack(part) for part in np.array_split(blocks, 17)])

    tracemalloc.start()
    try:
        baseline, _ = tracemalloc.get_traced_memory()
        tracemalloc.reset_peak()
        actual = pack(blocks)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    assert peak - baseline < 5 * 1024 * 1024
    np.testing.assert_array_equal(actual, expected)
    np.testing.assert_array_equal(actual[rows, :4].view(np.float16), [[1, 129]] * 3)
    np.testing.assert_array_equal(actual[rows, 4:8].view(np.int8), [[127, -1, 1, 2]] * 3)


def test_gguf_q8_1_pack_preserves_global_field_validation_order():
    blocks = np.zeros((4097, 32), dtype=np.float32)
    blocks[0] = 3000  # Only the scale-sum overflows.
    blocks[-1] = 1e7  # Scale errors take priority, even in the final chunk.
    with pytest.raises(ValueError, match="block 4096 of 4097"):
        gguf_qlinear._gguf_quantize_q8_1(blocks)


def test_gguf_sign_only_pack_bounds_magnitude_scratch():
    blocks = np.random.default_rng(61).standard_normal((8193, 128), dtype=np.float32)
    blocks[1023] = 0
    blocks[1024] = -1e-10
    blocks[-1, :8] = [1, -1, -0., 0., -1, 1, -1, 1]
    blocks.flags.writeable = False
    scales = gguf_qlinear._clamp_fp16_scale(np.abs(blocks).mean(axis=1)).astype(np.float16)
    signs = np.packbits((blocks >= 0).astype(np.uint8), axis=1, bitorder="little")

    tracemalloc.start()
    try:
        baseline, _ = tracemalloc.get_traced_memory()
        tracemalloc.reset_peak()
        actual = gguf_qlinear._gguf_quantize_sign_only(blocks, block_size=128)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    assert peak - baseline < 1024 * 1024
    np.testing.assert_array_equal(actual[:, :2], scales.view(np.uint8).reshape(-1, 2))
    np.testing.assert_array_equal(actual[:, 2:], signs)


@pytest.mark.parametrize(
    "device",
    ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA or HIP"))],
)
def test_sign_only_releases_chunk_before_next_decode(monkeypatch, device):
    packed = np.arange(90, dtype=np.uint8).reshape(5, 18)
    packed[:, :2] = [0, 60]
    expected = np.unpackbits(packed[:, 2:], axis=1, bitorder="little").astype(np.float32) * 2 - 1
    decode = internal_gguf._dequantize_sign_only_torch
    chunks = []

    def record(*args, **kwargs):
        assert not chunks or chunks[-1]() is None
        result = decode(*args, **kwargs)
        chunks.append(weakref.ref(result))
        return result

    monkeypatch.setattr(internal_gguf, "_dequantize_sign_only_torch", record)
    actual = internal_gguf.dequantize(
        packed,
        internal_gguf.GGMLQuantizationType.Q1_0,
        policy=KernelConfig(gguf_dequant_device=device, gguf_dequant_chunk_bytes=1024),
    )
    assert len(chunks) == 3
    np.testing.assert_array_equal(actual, expected)
