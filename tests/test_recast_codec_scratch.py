# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""Bounded ReCast codec, penalty and forward scratch against full-plane oracles."""

import math
import weakref

import pytest
import torch
import torch.nn.functional as F
from torch.utils._python_dispatch import TorchDispatchMode

from gptqmodel.nn_modules.qlinear.recast import ReCastLinear
from gptqmodel.quantization import FORMAT, recast
from gptqmodel.quantization import recast_codec as codec


DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


class _LiveBytesProbe(TorchDispatchMode):
    """Peak live storage bytes of tensors produced by Torch ops in one call."""

    def __init__(self, ignore=()):
        super().__init__()
        self._refs = {}
        self.peak = 0
        self._ignore = {
            tensor.untyped_storage().data_ptr()
            for tensor in ignore
            if isinstance(tensor, torch.Tensor) and tensor.numel() > 0
        }

    def _clean(self):
        for ptr in [
            ptr for ptr, (ref, _) in self._refs.items() if ref() is None
        ]:
            del self._refs[ptr]

    def _track(self, result):
        if isinstance(result, torch.Tensor):
            items = [result]
        elif isinstance(result, (tuple, list)):
            items = [item for item in result if isinstance(item, torch.Tensor)]
        else:
            items = []
        self._clean()
        for tensor in items:
            if tensor.numel() == 0:
                continue
            storage = tensor.untyped_storage()
            ptr = storage.data_ptr()
            if ptr in self._refs or ptr in self._ignore:
                continue
            self._refs[ptr] = (weakref.ref(storage), storage.nbytes())
        self.peak = max(
            self.peak, sum(size for _, size in self._refs.values())
        )

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        result = func(*args, **(kwargs or {}))
        self._track(result)
        return result


def _assert_bitwise_equal(actual, expected):
    assert actual.dtype == expected.dtype
    assert actual.shape == expected.shape
    assert torch.equal(
        actual.detach().cpu().contiguous().reshape(-1).view(torch.uint8),
        expected.detach().cpu().contiguous().reshape(-1).view(torch.uint8),
    )


def _effective_group(columns, group_size):
    if group_size is None or group_size <= 0:
        return columns
    return int(group_size)


def _reference_codes(packed, rows, columns, bits, mode):
    """Independent full-plane unpack used only as a test oracle."""

    packed_i64 = packed.to(torch.int64)
    if mode == "ternary":
        col = torch.arange(columns, device=packed.device)
        byte = col // 5
        power = torch.tensor(
            [1, 3, 9, 27, 81], device=packed.device, dtype=torch.int64
        )[col % 5]
        return (packed_i64[:, byte] // power) % 3
    padded = torch.zeros(
        (rows, packed.shape[1] + 1), dtype=torch.int64, device=packed.device
    )
    padded[:, :-1] = packed_i64
    col = torch.arange(columns, device=packed.device)
    bit = col * bits
    byte = bit // 8
    shift = bit % 8
    value = (padded[:, byte] >> shift) | (
        padded[:, byte + 1] << (8 - shift)
    )
    return value & ((1 << bits) - 1)


def _reference_pack(codes, bits, mode):
    rows, columns = codes.shape
    device = codes.device
    if mode == "ternary":
        chunks = (columns + 4) // 5
        padded_columns = chunks * 5
        padded = torch.zeros(
            (rows, padded_columns), dtype=torch.int64, device=device
        )
        padded[:, :columns] = codes
        blocks = padded.view(rows, chunks, 5)
        packed = torch.zeros((rows, chunks), dtype=torch.int64, device=device)
        power = 1
        for index in range(5):
            packed = packed + blocks[:, :, index] * power
            power *= 3
        return packed.to(torch.uint8)
    step = 8 // math.gcd(8, bits)
    byte_step = bits * step // 8
    chunks = (columns + step - 1) // step
    padded_columns = chunks * step
    padded = torch.zeros(
        (rows, padded_columns), dtype=torch.int64, device=device
    )
    padded[:, :columns] = codes
    blocks = padded.view(rows, chunks, step)
    words = torch.zeros((rows, chunks), dtype=torch.int64, device=device)
    for index in range(step):
        words = words | (blocks[:, :, index] << (index * bits))
    out = torch.empty(
        (rows, chunks, byte_step), dtype=torch.uint8, device=device
    )
    for index in range(byte_step):
        out[:, :, index] = ((words >> (8 * index)) & 0xFF).to(torch.uint8)
    return out.view(rows, chunks * byte_step)[
        :, : codec.recast_packed_bytes(columns, bits, mode)
    ]


def _reference_decode(
    packed, scales, zeros, *, rows, columns, group_size, bits, mode, dtype
):
    codes = _reference_codes(packed, rows, columns, bits, mode)
    step = _effective_group(columns, group_size)
    group_of_col = (
        torch.arange(columns, dtype=torch.int64, device=packed.device) // step
    )
    scale = scales.to(dtype=dtype)[:, group_of_col]
    if zeros is None:
        fixed = float(1 << (bits - 1)) if mode == "signed" else 1.0
        zero = torch.full_like(scale, fixed)
    else:
        zero = zeros.to(dtype=dtype)[:, group_of_col]
    return scale * (codes.to(dtype=dtype) - zero)


def _reference_encode(weight, scales, zeros, *, group_size, bits, mode):
    rows, columns = weight.shape
    work = (
        torch.float64
        if torch.float64 in (weight.dtype, scales.dtype)
        else torch.float32
    )
    w = weight.to(dtype=work)
    step = _effective_group(columns, group_size)
    group_of_col = (
        torch.arange(columns, dtype=torch.int64, device=w.device) // step
    )
    scale = scales.to(device=w.device, dtype=work)[:, group_of_col]
    if zeros is None:
        fixed = float(1 << (bits - 1)) if mode == "signed" else 1.0
        zero = torch.full_like(scale, fixed)
    else:
        zero = zeros.to(device=w.device, dtype=work)[:, group_of_col]
    max_code = 2 if mode == "ternary" else (1 << bits) - 1
    return torch.round(w / scale + zero).clamp(0, max_code).to(torch.int64)


def _reference_penalty(weight, scales, zeros, h, *, bits, group_size, mode):
    columns = weight.shape[1]
    work = (
        torch.float64
        if torch.float64 in (weight.dtype, scales.dtype)
        else torch.float32
    )
    step = _effective_group(columns, group_size)
    group_of_col = (
        torch.arange(columns, dtype=torch.int64, device=weight.device) // step
    )
    s_broadcast = scales.to(dtype=work)[:, group_of_col]
    if zeros is None:
        fixed = float(1 << (bits - 1)) if mode == "signed" else 1.0
        z_broadcast = torch.full_like(s_broadcast, fixed)
    else:
        z_broadcast = zeros.to(dtype=work)[:, group_of_col]
    w = weight.to(dtype=work)
    v = w / s_broadcast + z_broadcast
    max_code, _ = recast._mode_bounds(mode, bits)
    v_bar = v.clamp(min=0.0, max=float(max_code))
    e = (
        s_broadcast / math.pi * torch.sin(math.pi * v_bar)
        + s_broadcast * (v - v_bar)
    )
    energy = h.to(dtype=work).unsqueeze(0)
    numerator = (energy * e.square()).sum()
    denominator = (energy * w.square()).sum()
    return numerator / denominator


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize(
    "mode,bits",
    (("signed", 2), ("signed", 3), ("asymmetric", 4), ("ternary", 2)),
)
@pytest.mark.parametrize("dtype", (torch.float32, torch.float64))
def test_chunked_codec_decode_encode_bitwise_matches_full_plane_oracle(
    device, mode, bits, dtype
):
    torch.manual_seed(601)
    rows, columns, group_size = 1300, 1030, 128
    groups = (columns + group_size - 1) // group_size
    codes = torch.randint(
        0,
        3 if mode == "ternary" else (1 << bits),
        (rows, columns),
        dtype=torch.int64,
        device=device,
    )
    scales = torch.rand(rows, groups, dtype=torch.float16, device=device) + 0.1
    if mode == "signed":
        zeros = torch.where(
            torch.rand(rows, groups, device=device) > 0.5,
            torch.full(
                (rows, groups),
                float((1 << (bits - 1)) - 1),
                dtype=torch.float16,
                device=device,
            ),
            torch.full(
                (rows, groups),
                float(1 << (bits - 1)),
                dtype=torch.float16,
                device=device,
            ),
        )
    elif mode == "asymmetric":
        zeros = (
            torch.randint(0, 4, (rows, groups), device=device)
            .to(torch.float16)
        )
    else:
        zeros = None
    packed = _reference_pack(codes, bits, mode).to(device)
    actual_decode = codec.decode_recast_weight(
        packed,
        scales,
        zeros,
        in_features=columns,
        group_size=group_size,
        bits=bits,
        mode=mode,
        dtype=dtype,
        out_features=rows,
        validate=False,
    )
    expected_decode = _reference_decode(
        packed,
        scales,
        zeros,
        rows=rows,
        columns=columns,
        group_size=group_size,
        bits=bits,
        mode=mode,
        dtype=dtype,
    )
    _assert_bitwise_equal(actual_decode, expected_decode)

    weight = torch.randn(rows, columns, dtype=dtype, device=device) * 0.7
    actual_encode = codec.encode_recast_codes(
        weight, scales, zeros, group_size=group_size, bits=bits, mode=mode
    )
    expected_encode = _reference_encode(
        weight,
        scales,
        zeros,
        group_size=group_size,
        bits=bits,
        mode=mode,
    )
    assert torch.equal(actual_encode, expected_encode)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("bits", (2, 3, 4))
@pytest.mark.parametrize("mode", ("signed", "asymmetric", "ternary"))
def test_chunked_pack_unpack_bitwise_matches_full_plane_oracle(
    device, bits, mode
):
    if mode == "ternary" and bits != 2:
        pytest.skip("ternary is 2-bit only")
    torch.manual_seed(602)
    rows, columns = 1300, 1030
    limit = 3 if mode == "ternary" else (1 << bits)
    codes = torch.randint(0, limit, (rows, columns), device=device)
    expected_packed = _reference_pack(codes, bits, mode)
    actual_packed = codec.pack_recast_codes(codes, bits=bits, mode=mode)
    _assert_bitwise_equal(actual_packed, expected_packed)
    unpacked = codec.unpack_recast_codes(
        actual_packed,
        out_features=rows,
        in_features=columns,
        bits=bits,
        mode=mode,
        check_padding=False,
    )
    assert torch.equal(unpacked, codes)


@pytest.mark.parametrize("device", DEVICES)
def test_chunked_canonical_to_signed_storage_bitwise_matches_full_oracle(
    device
):
    torch.manual_seed(603)
    rows, columns, groups = 1300, 1024, 8
    codes = torch.randint(
        0, 4, (rows, columns), dtype=torch.int64, device=device
    )
    scales = torch.rand(rows, groups, dtype=torch.float16, device=device) + 0.1
    zeros = torch.where(
        torch.rand(rows, groups, device=device) > 0.5,
        torch.ones(rows, groups, dtype=torch.float16, device=device),
        torch.full((rows, groups), 2.0, dtype=torch.float16, device=device),
    )
    actual_codes, actual_scales = codec.canonical_to_signed_storage(
        codes, scales, zeros, bits=2
    )
    mirror = zeros == 1.0
    group_of_col = (
        torch.arange(columns, dtype=torch.int64, device=codes.device)
        // (columns // groups)
    )
    expected_codes = torch.where(mirror[:, group_of_col], 3 - codes, codes)
    expected_scales = scales * torch.where(
        mirror, -torch.ones_like(scales), torch.ones_like(scales)
    ).to(scales.dtype)
    assert torch.equal(actual_codes, expected_codes.to(torch.int64))
    _assert_bitwise_equal(actual_scales, expected_scales)


@pytest.mark.parametrize(
    "mode,bits,group_size,zeros_kind",
    (
        ("signed", 2, 128, "mirror"),
        ("signed", 2, 100, "mirror"),
        ("asymmetric", 2, 128, "random"),
        ("ternary", 2, -1, None),
    ),
)
@pytest.mark.parametrize(
    "shape", ((2048, 1025),)
)
def test_recast_grid_penalty_chunked_matches_fp64_oracle(
    mode, bits, group_size, zeros_kind, shape
):
    rows, columns = shape
    device = torch.device("cpu")
    torch.manual_seed(604)
    groups = (
        (columns + group_size - 1) // group_size if group_size > 0 else 1
    )
    weight = (
        torch.randn(rows, columns, dtype=torch.float32, device=device) * 0.5
    )
    h = torch.rand(columns, dtype=torch.float32, device=device) + 0.1
    scales = (
        torch.rand(rows, groups, dtype=torch.float32, device=device) * 0.2
        + 0.05
    )
    if zeros_kind == "mirror":
        zeros = torch.where(
            torch.rand(rows, groups, device=device) > 0.5,
            torch.ones(rows, groups, dtype=torch.float32, device=device),
            torch.full(
                (rows, groups), 2.0, dtype=torch.float32, device=device
            ),
        )
    elif zeros_kind == "random":
        zeros = torch.randint(0, 3, (rows, groups), device=device).float()
    else:
        zeros = None

    w_grad = weight.detach().clone().requires_grad_(True)
    s_grad = scales.detach().clone().requires_grad_(True)
    z_grad = (
        None if zeros is None else zeros.detach().clone().requires_grad_(True)
    )
    penalty = recast.recast_grid_penalty(
        w_grad, s_grad, z_grad, h, bits=bits, group_size=group_size, mode=mode
    )
    assert penalty is not None
    penalty.backward()

    w64 = weight.to(torch.float64).requires_grad_(True)
    s64 = scales.to(torch.float64).requires_grad_(True)
    z64 = None if zeros is None else zeros.to(torch.float64).requires_grad_(True)
    h64 = h.to(torch.float64)
    reference = _reference_penalty(
        w64, s64, z64, h64, bits=bits, group_size=group_size, mode=mode
    )
    reference.backward()
    assert penalty.item() == pytest.approx(
        reference.item(), rel=2e-5, abs=2e-7
    )
    assert torch.allclose(
        w_grad.grad.to(torch.float64), w64.grad, rtol=2e-5, atol=2e-7
    )
    assert torch.allclose(
        s_grad.grad.to(torch.float64), s64.grad, rtol=2e-5, atol=2e-7
    )
    if zeros is not None:
        assert torch.allclose(
            z_grad.grad.to(torch.float64), z64.grad, rtol=2e-5, atol=2e-7
        )


@pytest.mark.parametrize(
    "mode,bits,group_size,zeros_kind",
    (
        ("signed", 2, 128, "mirror"),
        ("asymmetric", 2, 128, "random"),
    ),
)
@pytest.mark.parametrize(
    "device", DEVICES, ids=["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
)
def test_recast_grid_penalty_chunked_peak_bound(
    device, mode, bits, group_size, zeros_kind
):
    rows, columns = 2048, 2048
    groups = columns // group_size
    torch.manual_seed(605)
    weight = torch.randn(
        rows, columns, dtype=torch.float32, device=device, requires_grad=True
    )
    h = torch.rand(columns, dtype=torch.float32, device=device) + 0.1
    scales = (
        torch.rand(rows, groups, dtype=torch.float32) * 0.2 + 0.05
    ).to(device)
    scales.requires_grad_(True)
    if zeros_kind == "mirror":
        zeros = torch.where(
            torch.rand(rows, groups, device=device) > 0.5,
            torch.ones(rows, groups, dtype=torch.float32, device=device),
            torch.full(
                (rows, groups), 2.0, dtype=torch.float32, device=device
            ),
        )
    else:
        zeros = torch.randint(
            0, 3, (rows, groups), device=device
        ).float()
    zeros.requires_grad_(True)
    probe = _LiveBytesProbe(ignore=(weight, h, scales, zeros))
    with torch.enable_grad(), probe:
        penalty = torch.utils.checkpoint.checkpoint(
            recast.recast_grid_penalty,
            weight,
            scales,
            zeros,
            h,
            bits=bits,
            group_size=group_size,
            mode=mode,
            use_reentrant=False,
        )
        penalty.backward()
    # The pre-fix full-plane penalty peaked at 192 MiB on this fixture.
    assert probe.peak < 100 * (1 << 20), (
        f"chunked ReCast grid penalty held {probe.peak / (1 << 20):.2f} MiB"
    )


@pytest.mark.parametrize(
    "kind", ("recast", "asymmetric", "ternary")
)
@pytest.mark.parametrize(
    "device", DEVICES, ids=["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
)
def test_recast_linear_decode_tile_peak_bound(device, kind):
    torch.manual_seed(606)
    in_features, out_features = 2048, 4096
    mode = "signed" if kind == "recast" else kind
    module = ReCastLinear(
        bits=2,
        in_features=in_features,
        out_features=out_features,
        group_size=128,
        sym=kind != "asymmetric",
        recast_mode=mode,
        bias=True,
        format=FORMAT.RECAST,
        dtype=torch.float16,
    )
    if kind == "ternary":
        module.recast_codes.random_(0, 243)
        tail = in_features % 5
        if tail:
            module.recast_codes[:, -1].remainder_(3 ** tail)
    else:
        module.recast_codes.random_(0, 256)
    module.recast_scales.uniform_(0.25, 1.0)
    if kind == "asymmetric":
        module.recast_zeros.random_(0, 4)
    module.bias.uniform_(-1, 1)
    module.post_init()
    module = module.to(device)
    x = torch.randn(1, in_features, dtype=torch.float16, device=device)
    probe = _LiveBytesProbe(ignore=(x,))
    with torch.no_grad(), probe:
        out = module(x)
    assert out.shape == (1, out_features) and out.dtype == torch.float16
    # The pre-fix decode expanded scale/zero planes for the whole 256 x 2048
    # tile and peaked at 22 MiB on this fixture.
    assert probe.peak < 18 * (1 << 20), (
        f"ReCast forward decode tile held {probe.peak / (1 << 20):.2f} MiB"
    )


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("kind", ("recast", "asymmetric", "ternary"))
@pytest.mark.parametrize("tokens", (1, 512))
def test_recast_linear_forward_bitwise_matches_full_weight_oracle(
    device, kind, tokens
):
    torch.manual_seed(608)
    in_features, out_features, group_size, bits = 512, 512, 64, 2
    mode = "signed" if kind == "recast" else kind
    module = ReCastLinear(
        bits=bits,
        in_features=in_features,
        out_features=out_features,
        group_size=group_size,
        sym=kind != "asymmetric",
        recast_mode=mode,
        bias=True,
        format=FORMAT.RECAST,
        dtype=torch.float16,
    )
    if kind == "ternary":
        module.recast_codes.random_(0, 243)
        tail = in_features % 5
        if tail:
            module.recast_codes[:, -1].remainder_(3 ** tail)
    else:
        module.recast_codes.random_(0, 256)
    module.recast_scales.uniform_(0.25, 1.0)
    if kind == "asymmetric":
        module.recast_zeros.random_(0, 4)
    module.bias.uniform_(-1, 1)
    module.post_init()
    module = module.to(device)
    x = torch.randn(tokens, in_features, dtype=torch.float16, device=device)
    with torch.no_grad():
        actual = module(x)

    codes = _reference_codes(
        module.recast_codes, out_features, in_features, bits, mode
    ).to(torch.float32)
    group_of_col = (
        torch.arange(in_features, dtype=torch.int64, device=device)
        // group_size
    )
    scales = module.recast_scales.to(torch.float32)[:, group_of_col]
    if kind == "asymmetric":
        zeros = module.recast_zeros.to(torch.float32)[:, group_of_col]
    else:
        fixed = 2.0 if mode == "signed" else 1.0
        zeros = torch.full_like(scales, fixed)
    weight = scales * (codes - zeros)
    expected = F.linear(x.to(torch.float32), weight) + module.bias
    expected = expected.to(torch.float16)
    assert torch.equal(actual, expected)


@pytest.mark.parametrize("device", DEVICES)
def test_recast_codec_live_peaks_are_bounded(device):
    rows, columns, group_size, bits = 2048, 2048, 128, 2
    torch.manual_seed(607)
    codes = torch.randint(0, 4, (rows, columns), dtype=torch.int64, device=device)
    scales = torch.rand(
        rows, columns // group_size, dtype=torch.float16, device=device
    ) + 0.1
    zeros = torch.where(
        torch.rand(rows, columns // group_size, device=device) > 0.5,
        torch.ones(
            rows, columns // group_size, dtype=torch.float16, device=device
        ),
        torch.full(
            (rows, columns // group_size),
            2.0,
            dtype=torch.float16,
            device=device,
        ),
    )
    weight = torch.randn(rows, columns, dtype=torch.float32).to(device)

    def probe(fn, ignore):
        p = _LiveBytesProbe(ignore=ignore)
        with p:
            out = fn()
        return out, p.peak

    packed, pack_peak = probe(
        lambda: codec.pack_recast_codes(codes, bits=bits, mode="signed"),
        (codes,),
    )
    assert pack_peak < 22 * (1 << 20), (
        f"ReCast pack held {pack_peak / (1 << 20):.2f} MiB"
    )

    unpacked, unpack_peak = probe(
        lambda: codec.unpack_recast_codes(
            packed,
            out_features=rows,
            in_features=columns,
            bits=bits,
            mode="signed",
            check_padding=False,
        ),
        (packed,),
    )
    assert torch.equal(unpacked, codes)
    assert unpack_peak < 55 * (1 << 20), (
        f"ReCast unpack held {unpack_peak / (1 << 20):.2f} MiB"
    )

    decoded, decode_peak = probe(
        lambda: codec.decode_recast_weight(
            packed,
            scales,
            zeros,
            in_features=columns,
            group_size=group_size,
            bits=bits,
            mode="asymmetric",
            dtype=torch.float32,
            out_features=rows,
            validate=False,
        ),
        (packed, scales, zeros),
    )
    assert decoded.shape == (rows, columns)
    assert decode_peak < 38 * (1 << 20), (
        f"ReCast decode held {decode_peak / (1 << 20):.2f} MiB"
    )

    encoded, encode_peak = probe(
        lambda: codec.encode_recast_codes(
            weight,
            scales,
            zeros,
            group_size=group_size,
            bits=bits,
            mode="asymmetric",
        ),
        (weight, scales, zeros),
    )
    assert encoded.shape == (rows, columns)
    assert encode_peak < 52 * (1 << 20), (
        f"ReCast encode held {encode_peak / (1 << 20):.2f} MiB"
    )

    canonical_input = torch.randint(
        0, 4, (rows, columns), dtype=torch.int64
    ).to(device)
    (canonical_codes, canonical_scales), canonical_peak = probe(
        lambda: codec.canonical_to_signed_storage(
            canonical_input,
            scales,
            zeros,
            bits=bits,
        ),
        (canonical_input, scales, zeros),
    )
    assert canonical_codes.shape == (rows, columns)
    assert canonical_scales.shape == scales.shape
    assert canonical_peak < 60 * (1 << 20), (
        f"ReCast canonical storage held {canonical_peak / (1 << 20):.2f} MiB"
    )
