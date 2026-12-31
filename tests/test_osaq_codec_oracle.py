# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""Test-local W4A16 group-128 codec oracle from the OSAQ specification.

The codec here is intentionally independent of production quantization code.
It defines the complete wire layout and numeric rules from the spec:

* row-major groups of ``G`` weights; each row's final group is padded with its
  own zero point ``z``;
* per-group FP16 scale ``a = FP16((h - l) / 15)`` with ``l=min(0,min w)``,
  ``h=max(0,max w)``, an all-zero group uses ``a=1``, and a stored zero or
  non-finite scale is rejected;
* zero point ``z = clip(roundEven(-l/a), 0, 15)`` and code
  ``q = clip(roundEven(w/a) + z, 0, 15)``, where the rounding happens before
  adding ``z``;
* nibbles pack low half first, the zero-point stream is packed across groups
  the same way, and an odd trailing nibble has a zero high half;
* scales are a separate little-endian FP16 array;
* serialized layer payload = 12-byte little-endian ``(M, N, G)`` header +
  packed codes + packed zero points + FP16 scales.
"""

from __future__ import annotations

import shutil
import struct
import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pytest


DEFAULT_GROUP_SIZE = 128


@dataclass(frozen=True)
class EncodedW4A16:
    rows: int
    columns: int
    group_size: int
    codes: bytes
    zeros: bytes
    scales: bytes

    @property
    def groups_per_row(self) -> int:
        return (self.columns + self.group_size - 1) // self.group_size

    @property
    def group_count(self) -> int:
        return self.rows * self.groups_per_row

    @property
    def payload_bytes(self) -> int:
        return len(self.codes) + len(self.zeros) + len(self.scales)


def _round_even(values: np.ndarray | float) -> np.ndarray:
    return np.rint(np.asarray(values, dtype=np.float64))


def _fp16_scale(raw: float) -> np.float16:
    # NumPy emits a Python RuntimeWarning (not a NumPy floating-point error)
    # when a finite value rounds to FP16 infinity.  The caller rejects that
    # result explicitly, so silence the cast warning here.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.float16(raw)


def _pack_nibbles(nibbles: np.ndarray) -> bytes:
    flat = np.asarray(nibbles, dtype=np.uint8).ravel()
    if np.any(flat > 15):
        raise ValueError("nibble values must be in [0, 15]")
    count = int(flat.size)
    packed = np.zeros((count + 1) // 2, dtype=np.uint8)
    pairs = count // 2
    if pairs:
        packed[:pairs] = flat[0 : 2 * pairs : 2] | (flat[1 : 2 * pairs : 2] << 4)
    if count % 2:
        packed[-1] = flat[-1]
    return packed.tobytes()


def _unpack_nibbles(data: bytes, count: int, name: str) -> np.ndarray:
    raw = np.frombuffer(data, dtype=np.uint8)
    if raw.size != (count + 1) // 2:
        raise ValueError(f"{name} stream has {raw.size} bytes, expected {(count + 1) // 2}")
    unpacked = np.zeros(count, dtype=np.uint8)
    pairs = count // 2
    if pairs:
        unpacked[0 : 2 * pairs : 2] = raw[:pairs] & 0x0F
        unpacked[1 : 2 * pairs : 2] = (raw[:pairs] >> 4) & 0x0F
    if count % 2:
        if raw[-1] >> 4:
            raise ValueError(f"{name} stream has a nonzero trailing high nibble")
        unpacked[-1] = raw[-1] & 0x0F
    return unpacked


def stored_payload_bytes(rows: int, columns: int, group_size: int = DEFAULT_GROUP_SIZE) -> int:
    if rows <= 0 or columns <= 0 or group_size <= 0:
        raise ValueError("rows, columns and group_size must be positive")
    groups = (columns + group_size - 1) // group_size
    group_count = rows * groups
    return (group_count * group_size + 1) // 2 + (group_count + 1) // 2 + 2 * group_count


def stored_layer_bytes(
    rows: int,
    columns: int,
    group_size: int = DEFAULT_GROUP_SIZE,
    *,
    include_header: bool = True,
) -> int:
    return stored_payload_bytes(rows, columns, group_size) + (12 if include_header else 0)


def stored_bpw(
    rows: int,
    columns: int,
    group_size: int = DEFAULT_GROUP_SIZE,
    *,
    include_header: bool = False,
) -> float:
    total_bytes = stored_layer_bytes(rows, columns, group_size, include_header=include_header)
    return 8.0 * total_bytes / float(rows * columns)


def encode_w4a16(weight: np.ndarray, group_size: int = DEFAULT_GROUP_SIZE) -> EncodedW4A16:
    array = np.asarray(weight, dtype=np.float64)
    if array.ndim != 2:
        raise ValueError(f"weight must be 2-D, got shape {array.shape}")
    rows, columns = array.shape
    if rows <= 0 or columns <= 0:
        raise ValueError("weight dimensions must be positive")
    if not isinstance(group_size, (int, np.integer)) or int(group_size) <= 0:
        raise ValueError(f"group_size must be a positive integer, got {group_size!r}")
    group_size = int(group_size)
    if not np.all(np.isfinite(array)):
        raise ValueError("weight contains non-finite values")

    groups = (columns + group_size - 1) // group_size
    codes = np.zeros((rows, groups, group_size), dtype=np.uint8)
    zeros = np.zeros((rows, groups), dtype=np.uint8)
    scales = np.zeros((rows, groups), dtype=np.float16)

    for row in range(rows):
        for group in range(groups):
            start = group * group_size
            stop = min(start + group_size, columns)
            segment = array[row, start:stop]
            actual = stop - start
            if np.all(segment == 0.0):
                scale = np.float16(1.0)
                zero_point = 0
            else:
                low = min(0.0, float(segment.min()))
                high = max(0.0, float(segment.max()))
                scale = _fp16_scale((high - low) / 15.0)
                if not np.isfinite(scale) or scale == 0.0:
                    raise ValueError(f"non-finite or zero FP16 scale after storing row {row} group {group}")
                wide_scale = float(scale)
                zero_point = int(
                    np.clip(
                        int(_round_even(-low / wide_scale)),
                        0,
                        15,
                    )
                )
            wide_scale = float(scale)
            rounded = _round_even(segment / wide_scale).astype(np.int64)
            quantized = np.clip(rounded + zero_point, 0, 15).astype(np.uint8)
            codes[row, group, :actual] = quantized
            codes[row, group, actual:] = zero_point
            zeros[row, group] = zero_point
            scales[row, group] = scale

    flat_codes = _pack_nibbles(codes.reshape(-1))
    flat_zeros = _pack_nibbles(zeros.reshape(-1))
    scale_bytes = np.asarray(scales.reshape(-1), dtype="<f2").tobytes()
    return EncodedW4A16(
        rows=rows,
        columns=columns,
        group_size=group_size,
        codes=flat_codes,
        zeros=flat_zeros,
        scales=scale_bytes,
    )


def serialize_w4a16(encoded: EncodedW4A16) -> bytes:
    expected_payload = stored_payload_bytes(encoded.rows, encoded.columns, encoded.group_size)
    if encoded.payload_bytes != expected_payload:
        raise ValueError(f"encoded payload is {encoded.payload_bytes} bytes, expected {expected_payload}")
    header = struct.pack("<III", encoded.rows, encoded.columns, encoded.group_size)
    return header + encoded.codes + encoded.zeros + encoded.scales


def parse_w4a16(blob: bytes) -> EncodedW4A16:
    data = bytes(blob)
    if len(data) < 12:
        raise ValueError("serialized W4A16 payload is shorter than the 12-byte header")
    rows, columns, group_size = struct.unpack_from("<III", data, 0)
    if rows <= 0 or columns <= 0 or group_size <= 0:
        raise ValueError("serialized W4A16 header dimensions must be positive")
    payload = data[12:]
    expected = stored_payload_bytes(rows, columns, group_size)
    if len(payload) != expected:
        raise ValueError(f"serialized W4A16 payload has {len(payload)} bytes, expected {expected}")
    groups = (columns + group_size - 1) // group_size
    group_count = rows * groups
    code_bytes = (group_count * group_size + 1) // 2
    zero_bytes = (group_count + 1) // 2
    scale_bytes = 2 * group_count
    codes = payload[:code_bytes]
    zeros = payload[code_bytes : code_bytes + zero_bytes]
    scales = payload[code_bytes + zero_bytes : code_bytes + zero_bytes + scale_bytes]
    # Validate both nibble streams and trailing padding immediately.
    _unpack_nibbles(codes, group_count * group_size, "codes")
    _unpack_nibbles(zeros, group_count, "zeros")
    return EncodedW4A16(
        rows=rows,
        columns=columns,
        group_size=group_size,
        codes=codes,
        zeros=zeros,
        scales=scales,
    )


def decode_w4a16(encoded: EncodedW4A16) -> np.ndarray:
    rows = encoded.rows
    columns = encoded.columns
    group_size = encoded.group_size
    groups = (columns + group_size - 1) // group_size
    group_count = rows * groups

    code_values = _unpack_nibbles(encoded.codes, group_count * group_size, "codes").reshape(rows, groups, group_size)
    zero_values = _unpack_nibbles(encoded.zeros, group_count, "zeros").reshape(rows, groups)
    scales = np.frombuffer(encoded.scales, dtype="<f2").astype(np.float64).reshape(rows, groups)
    if not np.all(np.isfinite(scales)) or np.any(scales <= 0.0):
        raise ValueError("stored W4A16 scales must be finite and positive")

    decoded = np.empty((rows, columns), dtype=np.float64)
    for row in range(rows):
        for group in range(groups):
            start = group * group_size
            stop = min(start + group_size, columns)
            actual = stop - start
            zero_point = int(zero_values[row, group])
            scale = float(scales[row, group])
            group_codes = code_values[row, group]
            if np.any(group_codes[actual:] != zero_point):
                raise ValueError(f"tail codes in row {row} group {group} are not padded with z")
            decoded[row, start:stop] = scale * (group_codes[:actual].astype(np.float64) - zero_point)
    return decoded


def encode_decode_w4a16(weight: np.ndarray, group_size: int = DEFAULT_GROUP_SIZE) -> np.ndarray:
    return decode_w4a16(encode_w4a16(weight, group_size))


def test_golden_hand_example_bytes():
    weight = np.array([[-1.0, 0.0, 0.5, 6.5]], dtype=np.float64)
    encoded = encode_w4a16(weight, group_size=4)

    assert encoded.codes.hex() == "20f3"
    assert encoded.zeros.hex() == "02"
    assert encoded.scales.hex() == "0038"
    blob = serialize_w4a16(encoded)
    assert len(blob) == 12 + 5
    assert blob.hex() == "01000000040000000400000020f3020038"
    assert len(blob) == stored_layer_bytes(1, 4, 4)

    decoded = decode_w4a16(encoded)
    np.testing.assert_array_equal(decoded, weight)


def test_round_half_even_and_round_before_zero_point_addition():
    # l=-1, h=14 -> range=15 -> a=1, z=roundEven(1)=1.  The tie values
    # 0.5 and 1.5 round to 0 and 2 before adding z, yielding [0, 1, 3, 15].
    weight = np.array([[-1.0, 0.5, 1.5, 14.0]], dtype=np.float64)
    encoded = encode_w4a16(weight, group_size=4)

    codes = _unpack_nibbles(encoded.codes, 4, "codes")
    np.testing.assert_array_equal(codes, np.array([0, 1, 3, 15], dtype=np.uint8))
    assert encoded.codes.hex() == "10f3"
    assert encoded.zeros.hex() == "01"
    assert encoded.scales.hex() == "003c"

    # Negative half ties round to even; z=roundEven(2.5)=2 is also a tie.
    weight = np.array([[-2.5, -1.5, -0.5, 0.5, 1.5, 2.5, 12.5, 0.0]], dtype=np.float64)
    encoded = encode_w4a16(weight, group_size=8)
    assert int(encoded.zeros[0] & 0x0F) == 2
    codes = _unpack_nibbles(encoded.codes, 8, "codes")
    np.testing.assert_array_equal(codes, np.array([0, 0, 2, 2, 4, 4, 14, 2], dtype=np.uint8))

    # Pack odd nibble counts directly: the trailing high nibble must be zero.
    assert _pack_nibbles(np.array([1, 2, 3], dtype=np.uint8)).hex() == "2103"
    assert _pack_nibbles(np.array([15, 0, 5], dtype=np.uint8)).hex() == "0f05"


def test_tail_group_padding_and_odd_zero_point_tail_nibble():
    weights = np.array(
        [
            [1.0, 2.0, 3.0, 4.0, 5.0],
            [0.0, -1.0, 0.0, 0.0, -2.0],
        ],
        dtype=np.float64,
    )
    encoded = encode_w4a16(weights, group_size=4)
    assert encoded.groups_per_row == 2
    assert encoded.group_count == 4
    codes = _unpack_nibbles(encoded.codes, encoded.group_count * 4, "codes").reshape(2, 2, 4)
    zeros = _unpack_nibbles(encoded.zeros, encoded.group_count, "zeros").reshape(2, 2)
    # Row 0 tail is [5.0, pad, pad, pad]; row 1 tail is [-2.0, pad, pad, pad].
    for row in range(2):
        zero_point = int(zeros[row, 1])
        np.testing.assert_array_equal(codes[row, 1, 1:], np.full(3, zero_point, dtype=np.uint8))
    assert int(zeros[1, 1]) == 15

    # One group means one zero point: packed into one byte with zero high nibble.
    single = encode_w4a16(np.array([[-1.0]]), group_size=128)
    assert single.group_count == 1
    assert len(single.zeros) == 1
    assert single.zeros[0] >> 4 == 0
    assert int(single.zeros[0] & 0x0F) == 15
    codes = _unpack_nibbles(single.codes, 128, "codes")
    np.testing.assert_array_equal(codes[1:], np.full(127, 15, dtype=np.uint8))
    expected_single = -15.0 * float(np.float16(1.0 / 15.0))
    assert decode_w4a16(single)[0, 0] == pytest.approx(expected_single, abs=1e-12)


def test_scale_boundaries_underflow_overflow_subnormal_and_zero_group():
    # All-zero group: a=1, z=0, all codes zero.
    zero_encoded = encode_w4a16(np.zeros((1, 4), dtype=np.float64), group_size=4)
    assert zero_encoded.scales.hex() == "003c"
    assert zero_encoded.zeros.hex() == "00"
    assert zero_encoded.codes.hex() == "0000"
    np.testing.assert_array_equal(decode_w4a16(zero_encoded), np.zeros((1, 4), dtype=np.float64))

    # Exactly the largest finite FP16 scale is accepted.
    max_scale_weight = np.array([[0.0, 0.0, 0.0, 65504.0 * 15.0]])
    max_encoded = encode_w4a16(max_scale_weight, group_size=4)
    np.testing.assert_array_equal(decode_w4a16(max_encoded), max_scale_weight)

    # Just above FP16 max (65520 rounds to inf) is rejected.
    with pytest.raises(ValueError, match="non-finite or zero FP16 scale"):
        encode_w4a16(np.array([[0.0, 0.0, 0.0, 982800.0]]), group_size=4)

    # A finite range whose FP16 scale underflows to zero is rejected.
    with pytest.raises(ValueError, match="non-finite or zero FP16 scale"):
        encode_w4a16(np.array([[0.0, 0.0, 1e-9]]), group_size=4)


def test_scale_subnormal_is_allowed_and_nonfinite_inputs_are_rejected():
    # Just below half of the smallest FP16 subnormal rounds to zero.
    with pytest.raises(ValueError, match="non-finite or zero FP16 scale"):
        encode_w4a16(np.array([[0.0, 0.0, 0.0, 15.0 * 2.9e-8]]), group_size=4)
    # Just above the half-way tie rounds to the smallest positive subnormal.
    subnormal = np.array([[0.0, 0.0, 0.0, 15.0 * 3.0e-8]])
    sub_encoded = encode_w4a16(subnormal, group_size=4)
    assert float(np.frombuffer(sub_encoded.scales, dtype="<f2")[0]) == float(np.float16(3.0e-8))
    # (h-l)/15 = 6e-8 rounds to the smallest positive FP16 subnormal.
    subnormal = np.array([[0.0, 0.0, 0.0, 9e-7]])
    encoded = encode_w4a16(subnormal, group_size=4)
    scale = float(np.frombuffer(encoded.scales, dtype="<f2")[0])
    assert scale > 0.0 and np.isfinite(scale)
    decoded = decode_w4a16(encoded)
    assert decoded[0, 3] > 0.0 and np.isfinite(decoded[0, 3])

    for bad in (np.nan, np.inf, -np.inf):
        weight = np.array([[0.0, 1.0, 2.0, bad]])
        with pytest.raises(ValueError, match="non-finite"):
            encode_w4a16(weight, group_size=4)


def test_exact_stored_byte_and_bpw_budget_for_4096_layer():
    rows = columns = 4096
    group_size = 128
    groups = (columns + group_size - 1) // group_size
    group_count = rows * groups
    assert groups == 32
    assert group_count == 131072
    assert stored_payload_bytes(rows, columns, group_size) == 8_716_288
    assert stored_layer_bytes(rows, columns, group_size) == 8_716_300
    assert stored_layer_bytes(rows, columns, group_size, include_header=False) == 8_716_288

    assert stored_bpw(rows, columns, group_size) == 4.15625
    assert stored_bpw(rows, columns, group_size, include_header=True) == pytest.approx(4.156255722045898, rel=1e-12)
    # Code bytes + zero-point bytes + scale bytes are the three budget terms.
    assert group_count * group_size // 2 == 8_388_608
    assert (group_count + 1) // 2 == 65_536
    assert 2 * group_count == 262_144


def test_serialized_roundtrip_and_artifact_file_cleanup():
    rng = np.random.Generator(np.random.PCG64(4242))
    weight = rng.standard_normal((3, 10)).astype(np.float64)
    weight[1, :] = 0.0
    # Make the tail group of row 0 negative so its padded zero point is nonzero.
    weight[0, 8] = -1.25
    weight[0, 9] = -0.5
    encoded = encode_w4a16(weight, group_size=4)
    blob = serialize_w4a16(encoded)

    assert len(blob) == 12 + stored_payload_bytes(3, 10, 4)
    parsed = parse_w4a16(blob)
    assert parsed == encoded
    np.testing.assert_array_equal(decode_w4a16(parsed), decode_w4a16(encoded))

    # Persistence round-trip is deliberately under the repository, never /tmp.
    repo_root = Path(__file__).resolve().parents[1]
    artifact_dir = repo_root / ".test-artifacts" / "osaq-codec"
    artifact_path = artifact_dir / "payload.bin"
    try:
        artifact_dir.mkdir(parents=True, exist_ok=True)
        artifact_path.write_bytes(blob)
        on_disk = artifact_path.read_bytes()
    finally:
        shutil.rmtree(artifact_dir, ignore_errors=True)

    assert on_disk == blob
    assert decode_w4a16(parse_w4a16(on_disk)).shape == weight.shape
    np.testing.assert_array_equal(decode_w4a16(parse_w4a16(on_disk)), decode_w4a16(encoded))
    assert not artifact_dir.exists()


def test_parser_rejects_truncated_payload_and_bad_tail_nibble():
    weight = np.random.Generator(np.random.PCG64(4243)).standard_normal((3, 10))
    encoded = encode_w4a16(weight, group_size=4)
    blob = serialize_w4a16(encoded)

    with pytest.raises(ValueError, match="shorter|payload"):
        parse_w4a16(blob[:-1])
    with pytest.raises(ValueError, match="shorter"):
        parse_w4a16(blob[:8])

    # group_count=9 is odd, so the final zero-point byte has a zero high nibble.
    group_count = encoded.group_count
    assert group_count % 2 == 1
    code_bytes = (group_count * 4 + 1) // 2
    zero_bytes = (group_count + 1) // 2
    assert len(encoded.zeros) == zero_bytes
    last_zero_offset = 12 + code_bytes + zero_bytes - 1
    corrupted = bytearray(blob)
    corrupted[last_zero_offset] |= 0x10
    with pytest.raises(ValueError, match="trailing high nibble"):
        parse_w4a16(bytes(corrupted))
