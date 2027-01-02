# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Numerical tests for the LeapQuant state quantizer."""

import pytest
import torch

from gptqmodel.utils.leapquant import (
    LeapQuantConfig,
    LeapQuantState,
    _check_finite,
    _pack_codes,
    _thin_singular_pairs,
    _unpack_codes,
    mask_is_unpadded,
)


def _devices():
    devices = ["cpu"]
    if torch.cuda.is_available():
        devices.append("cuda")
    return devices


def _fixture(device, sequences=2, heads=2, key_dim=8, value_dim=8, tokens=12, seed=7):
    generator = torch.Generator(device="cpu").manual_seed(seed)

    def draw(*shape):
        return torch.randn(*shape, generator=generator).to(device)

    query = draw(sequences, tokens, heads, key_dim)
    key = draw(sequences, tokens, heads, key_dim)
    value = draw(sequences, tokens, heads, value_dim)
    alpha = (torch.rand(sequences, tokens, heads, generator=generator) * 0.3 + 0.7).to(device)
    beta = (torch.rand(sequences, tokens, heads, generator=generator) * 0.8 + 0.1).to(device)
    return query, key, value, alpha, beta


def _oracle_gdn(query, key, value, alpha, beta):
    state = torch.zeros(
        query.shape[0], query.shape[2], query.shape[3], value.shape[3],
        dtype=torch.float32, device=query.device,
    )
    outputs = []
    for index in range(query.shape[1]):
        state = state * alpha[:, index][..., None, None]
        prediction = (state * key[:, index][..., None]).sum(dim=-2)
        update = beta[:, index][..., None] * (value[:, index] - prediction)
        state = state + key[:, index][..., None] * update[..., None, :]
        outputs.append((state * query[:, index][..., None]).sum(dim=-2))
    return torch.stack(outputs, dim=1), state


def _oracle_kda(query, key, value, alpha, beta):
    state = torch.zeros(
        query.shape[0], query.shape[2], query.shape[3], value.shape[3],
        dtype=torch.float32, device=query.device,
    )
    outputs = []
    for index in range(query.shape[1]):
        state = state * alpha[:, index][..., None]
        prediction = (state * key[:, index][..., None]).sum(dim=-2)
        update = beta[:, index][..., None] * (value[:, index] - prediction)
        state = state + key[:, index][..., None] * update[..., None, :]
        outputs.append((state * query[:, index][..., None]).sum(dim=-2))
    return torch.stack(outputs, dim=1), state


def _relative(actual, expected):
    return ((actual - expected).norm() / expected.norm().clamp_min(1e-12)).item()


def _peak_mib(fn):
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    fn()
    torch.cuda.synchronize()
    return (torch.cuda.max_memory_allocated() - base) / 2**20


@pytest.mark.parametrize("device", _devices())
@pytest.mark.parametrize("bits", [4, 6, 8])
def test_gdn_step_tracks_fp32_oracle(device, bits):
    query, key, value, alpha, beta = _fixture(device)
    expected, expected_state = _oracle_gdn(query, key, value, alpha, beta)
    state = LeapQuantState(
        2, 2, 8, 8,
        LeapQuantConfig(bits=bits, window=4, rank=2, buffer_dtype=torch.float32),
        gate_dim=1,
        device=device,
    )
    actual = torch.cat(
        [
            state.step(query[:, index], key[:, index], value[:, index], alpha[:, index], beta[:, index]).unsqueeze(1)
            for index in range(query.shape[1])
        ],
        dim=1,
    )
    limit = {4: 8e-2, 6: 2e-2, 8: 5e-3}[bits]
    assert _relative(actual, expected) < limit
    assert _relative(state.materialize(), expected_state) < limit * 2


@pytest.mark.parametrize("device", _devices())
@pytest.mark.parametrize("bits", [4, 6, 8])
def test_kda_step_tracks_fp32_oracle(device, bits):
    query, key, value, alpha_scalar, beta = _fixture(device)
    alpha = alpha_scalar[..., None].expand(-1, -1, -1, query.shape[-1])
    expected, expected_state = _oracle_kda(query, key, value, alpha, beta)
    state = LeapQuantState(
        2, 2, 8, 8,
        LeapQuantConfig(bits=bits, window=4, rank=2, buffer_dtype=torch.float32),
        gate_dim=8,
        device=device,
    )
    actual = torch.cat(
        [
            state.step(query[:, index], key[:, index], value[:, index], alpha[:, index], beta[:, index]).unsqueeze(1)
            for index in range(query.shape[1])
        ],
        dim=1,
    )
    limit = {4: 8e-2, 6: 2e-2, 8: 5e-3}[bits]
    assert _relative(actual, expected) < limit
    assert _relative(state.materialize(), expected_state) < limit * 2


@pytest.mark.parametrize("device", _devices())
def test_window_flushes_only_at_the_boundary(device):
    query, key, value, alpha, beta = _fixture(device, tokens=6)
    state = LeapQuantState(
        2, 2, 8, 8,
        LeapQuantConfig(bits=8, window=3, rank=2, buffer_dtype=torch.float32),
        gate_dim=1,
        device=device,
    )
    for index in range(2):
        state.step(query[:, index], key[:, index], value[:, index], alpha[:, index], beta[:, index])
        assert state.window_count == index + 1
        assert torch.count_nonzero(state.buffer_keys[:, :, index]) > 0
    state.step(query[:, 2], key[:, 2], value[:, 2], alpha[:, 2], beta[:, 2])
    assert state.window_count == 0
    assert torch.count_nonzero(state.buffer_keys) == 0
    assert torch.count_nonzero(state.codes) > 0


@pytest.mark.parametrize("device", _devices())
def test_full_rank_compensator_reduces_residual(device):
    generator = torch.Generator(device="cpu").manual_seed(17)
    dense = torch.randn(1, 2, 4, 4, generator=generator).to(device)
    full = LeapQuantState(1, 2, 4, 4, LeapQuantConfig(bits=8, window=2, rank=4), gate_dim=1, device=device)
    none = LeapQuantState(1, 2, 4, 4, LeapQuantConfig(bits=8, window=2, rank=0), gate_dim=1, device=device)
    full.quantize_(dense)
    none.quantize_(dense)
    full_error = (full.dequantize() - dense).norm()
    none_error = (none.dequantize() - dense).norm()
    assert full_error < none_error
    assert full.factors_key.shape[-1] == 4
    assert none.factors_key.shape[-1] == 0


@pytest.mark.parametrize(
    "buffer_dtype",
    [torch.float16, torch.bfloat16, torch.float32],
)
def test_buffer_dtypes_are_finite(buffer_dtype):
    query, key, value, alpha, _beta = _fixture("cpu", tokens=3)
    state = LeapQuantState(
        2, 2, 8, 8,
        LeapQuantConfig(bits=8, window=4, rank=2, buffer_dtype=buffer_dtype),
        gate_dim=1,
        device="cpu",
    )
    for index in range(3):
        output = state.step(
            query[:, index], key[:, index], value[:, index], alpha[:, index],
            torch.full((2, 2), 0.5),
        )
        assert torch.isfinite(output).all()
    assert torch.isfinite(state.materialize()).all()


def test_packed_state_roundtrip_and_storage_accounting():
    query, key, value, alpha, _beta = _fixture("cpu", tokens=3)
    config = LeapQuantConfig(bits=8, window=4, rank=2)
    state = LeapQuantState(2, 2, 8, 8, config, gate_dim=1, device="cpu")
    for index in range(3):
        state.step(query[:, index], key[:, index], value[:, index], alpha[:, index], torch.full((2, 2), 0.5))
    packed = state.packed_state()
    restored = LeapQuantState(2, 2, 8, 8, config, gate_dim=1, device="cpu")
    restored.load_packed_state(packed)
    assert torch.equal(restored.codes, state.codes)
    assert torch.equal(restored.buffer_keys, state.buffer_keys)
    assert restored.window_count == state.window_count
    assert torch.equal(restored.materialize(), state.materialize())
    assert state.storage_bytes() == state.checkpoint_bytes() + state.buffer_bytes()
    assert state.buffer_bytes() > 0


@pytest.mark.parametrize(
    ("bits", "codes", "expected"),
    [
        (4, [1, -1, 7, -7], [0xF1, 0x97]),
        (6, [1, -1, 31, -31], [0xC1, 0xFF, 0x85]),
    ],
)
def test_packed_code_container_bit_layout(bits, codes, expected):
    logical = torch.tensor(codes, dtype=torch.int8).reshape(1, 1, 1, -1)
    packed = _pack_codes(logical, bits)
    assert packed.dtype == torch.uint8
    assert packed.flatten().tolist() == expected
    assert torch.equal(_unpack_codes(packed, bits, len(codes)), logical)


@pytest.mark.parametrize("bits", [4, 6])
def test_packed_code_container_roundtrips_every_representable_code(bits):
    qmax = 2 ** (bits - 1) - 1
    logical = torch.arange(-qmax, qmax + 1, dtype=torch.int8).reshape(1, 1, 1, -1)
    packed = _pack_codes(logical, bits)
    unpacked = _unpack_codes(packed, bits, logical.shape[-1])
    assert torch.equal(unpacked, logical)
    assert torch.equal(_pack_codes(unpacked, bits), packed)


@pytest.mark.parametrize("bits", [4, 6])
@pytest.mark.parametrize("value_dim", [1, 2, 3, 4, 5, 6, 7, 8, 9])
def test_packed_code_container_pads_partial_rows(bits, value_dim):
    qmax = 2 ** (bits - 1) - 1
    generator = torch.Generator(device="cpu").manual_seed(31)
    logical = torch.randint(
        -qmax, qmax + 1, (2, 3, 4, value_dim), generator=generator, dtype=torch.int8,
    )
    packed = _pack_codes(logical, bits)
    expected_width = (value_dim + 1) // 2 if bits == 4 else ((value_dim + 3) // 4) * 3
    assert packed.shape == (2, 3, 4, expected_width)
    assert packed.dtype == torch.uint8
    assert torch.equal(_unpack_codes(packed, bits, value_dim), logical)


@pytest.mark.parametrize("device", _devices())
@pytest.mark.parametrize(("smooth", "power"), [(False, -55), (True, -100)])
def test_leapquant_keeps_small_nonzero_state_through_the_next_step(device, smooth, power):
    config = LeapQuantConfig(bits=4, rank=0, window=4, smooth=smooth, use_cuda=False)
    state = LeapQuantState(1, 1, 4, 4, config, gate_dim=1, device=device)
    source = torch.full((1, 1, 4, 4), 2.0**power, device=device)
    source[..., -1] = 0.0
    source[..., -1, :] = 0.0
    state.quantize_(source)
    assert (state.value_scale > 0).all()
    assert (state.key_scale > 0).all()
    torch.testing.assert_close(state.dequantize(), source, rtol=1e-7, atol=0)

    query = torch.ones((1, 1, 4), device=device)
    zero = torch.zeros_like(query)
    alpha = torch.ones((1, 1), device=device)
    beta = torch.zeros_like(alpha)
    actual = state.step(query, zero, zero, alpha, beta)
    expected = (source.double() * query.double().unsqueeze(-1)).sum(dim=-2)
    torch.testing.assert_close(actual.double(), expected, rtol=1e-7, atol=0)


@pytest.mark.parametrize("bits", [4, 6])
@pytest.mark.parametrize("device", _devices())
def test_packed_codes_match_quantization_oracle(device, bits):
    generator = torch.Generator(device="cpu").manual_seed(43)
    dense = torch.randn(2, 2, 4, 8, generator=generator).to(device) * 0.05
    config = LeapQuantConfig(bits=bits, window=4, rank=0, smooth=False)
    state = LeapQuantState(2, 2, 4, 8, config, gate_dim=1, device=device)
    state.quantize_(dense)

    qmax = config.qmax
    value_scale = dense.abs().amax(dim=-2).clamp_min(1e-12)
    expected_codes = torch.round(dense / value_scale[..., None, :] * qmax).clamp(-qmax, qmax).to(torch.int8)
    expected_state = expected_codes.float() / qmax * value_scale[..., None, :]

    assert state.codes.dtype == torch.uint8
    assert torch.equal(state._codes_i8(), expected_codes)
    torch.testing.assert_close(state.dequantize(), expected_state, rtol=0, atol=0)
    assert torch.equal(_pack_codes(expected_codes, bits), state.codes)


def test_packed_checkpoint_storage_scales_with_bits():
    expected_bytes = {4: 11264, 6: 15360, 8: 19456}
    states = {
        bits: LeapQuantState(
            1, 1, 128, 128,
            LeapQuantConfig(bits=bits, window=16, rank=4),
            gate_dim=1,
            device="cpu",
        )
        for bits in (4, 6, 8)
    }
    for bits, state in states.items():
        assert state.checkpoint_bytes() == expected_bytes[bits]
        assert state.codes.numel() * state.codes.element_size() == expected_bytes[bits] - 3072
    assert states[4].checkpoint_bytes() < states[6].checkpoint_bytes() < states[8].checkpoint_bytes()


@pytest.mark.parametrize("bits", [4, 6])
def test_packed_state_roundtrip_preserves_packed_container(bits):
    query, key, value, alpha, _beta = _fixture("cpu", tokens=3)
    config = LeapQuantConfig(bits=bits, window=4, rank=2)
    state = LeapQuantState(2, 2, 8, 8, config, gate_dim=1, device="cpu")
    for index in range(3):
        state.step(query[:, index], key[:, index], value[:, index], alpha[:, index], torch.full((2, 2), 0.5))

    packed = state.packed_state()
    assert packed["format_version"] == 2
    assert packed["code_container"] == f"packed{bits}"
    restored = LeapQuantState(2, 2, 8, 8, config, gate_dim=1, device="cpu")
    restored.load_packed_state(packed)

    assert restored.codes.dtype == torch.uint8
    assert torch.equal(restored.codes, state.codes)
    assert torch.equal(restored.buffer_keys, state.buffer_keys)
    assert restored.window_count == state.window_count
    assert torch.equal(restored.materialize(), state.materialize())


@pytest.mark.parametrize("bits", [4, 6])
def test_packed_codes_reorder_is_atomic(bits):
    query, key, value, alpha, _beta = _fixture("cpu", tokens=2)
    state = LeapQuantState(
        2, 2, 8, 8, LeapQuantConfig(bits=bits, window=4, rank=2), gate_dim=1, device="cpu",
    )
    for index in range(2):
        state.step(query[:, index], key[:, index], value[:, index], alpha[:, index], torch.full((2, 2), 0.5))
    before = state.packed_state()
    index = torch.tensor([1, 0])
    state.reorder_(index)
    for name in ("codes", "key_scale", "value_scale", "factors_key", "factors_value", "buffer_keys"):
        assert torch.equal(getattr(state, name), before[name].index_select(0, index))


@pytest.mark.parametrize("bits", [4, 6])
def test_packed_restore_rejects_out_of_range_packed_codes(bits):
    config = LeapQuantConfig(bits=bits, window=4, rank=0, smooth=False)
    state = LeapQuantState(1, 1, 1, 4, config, gate_dim=1, device="cpu")
    state.quantize_(torch.ones(1, 1, 1, 4))
    before = state.materialize()
    packed = state.packed_state()
    # Encode the unused negative endpoint (outside the symmetric range).
    packed["codes"][0, 0, 0, 0] = 0x08 if bits == 4 else 0x20
    with pytest.raises(ValueError, match="bit range"):
        state.load_packed_state(packed)
    torch.testing.assert_close(state.materialize(), before, rtol=0, atol=0)


@pytest.mark.parametrize("migrate", [False, True])
@pytest.mark.parametrize("use_cuda", [False, True])
def test_leapquant_unindexed_cuda_binds_the_allocated_ordinal(migrate, use_cuda):
    if torch.cuda.device_count() < 2:
        pytest.skip("requires two CUDA or ROCm devices")
    if use_cuda:
        from gptqmodel.utils.leapquant_cuda import CUDA_AVAILABLE
        if not CUDA_AVAILABLE:
            pytest.skip("requires native CUDA")
    config = LeapQuantConfig(rank=int(use_cuda), window=4, use_cuda=use_cuda)
    if migrate:
        state = LeapQuantState(1, 1, 16, 16, config, gate_dim=1, device="cuda:1")
        with torch.cuda.device(0):
            state.to("cuda")
    else:
        with torch.cuda.device(0):
            state = LeapQuantState(1, 1, 16, 16, config, gate_dim=1, device="cuda")
    assert state.codes.device == torch.device("cuda:0")
    query = torch.ones((1, 1, 16), device="cuda:0")
    alpha = torch.full((1, 1), 0.75, device="cuda:0")
    beta = torch.ones_like(alpha)

    with torch.cuda.device(1):
        output = state.step(query, query * 0.25, query * 0.5, alpha, beta)
        assert state.window_count == 1
        assert state._step_backend == ("cuda" if use_cuda else "torch")
        assert state.device == output.device == torch.device("cuda:0")
        torch.testing.assert_close(output, torch.full_like(output, 2.0), rtol=0, atol=0)
        state.reset()
        assert state.window_count == 0
        assert state.codes.device == torch.device("cuda:0")


def test_reorder_is_atomic():
    query, key, value, alpha, _beta = _fixture("cpu", tokens=2)
    state = LeapQuantState(2, 2, 8, 8, LeapQuantConfig(bits=8, window=4, rank=2), gate_dim=1, device="cpu")
    for index in range(2):
        state.step(query[:, index], key[:, index], value[:, index], alpha[:, index], torch.full((2, 2), 0.5))
    before = state.packed_state()
    index = torch.tensor([1, 0])
    state.reorder_(index)
    for name in ("codes", "key_scale", "value_scale", "factors_key", "factors_value", "buffer_keys"):
        assert torch.equal(getattr(state, name), before[name].index_select(0, index))


def test_nonfinite_values_fail_closed():
    state = LeapQuantState(1, 1, 4, 4, LeapQuantConfig(bits=8, window=2, rank=1), gate_dim=1, device="cpu")
    bad = torch.full((1, 1, 4, 4), float("nan"))
    with pytest.raises(ValueError):
        state.quantize_(bad)
    with pytest.raises(ValueError):
        state.step(
            torch.full((1, 1, 4), float("inf")),
            torch.ones(1, 1, 4),
            torch.ones(1, 1, 4),
            torch.ones(1, 1),
            torch.ones(1, 1),
        )


def test_config_and_mask_validation():
    with pytest.raises(ValueError):
        LeapQuantConfig(bits=5)
    with pytest.raises(ValueError):
        LeapQuantConfig(window=0)
    with pytest.raises(ValueError):
        LeapQuantState(1, 1, 4, 4, LeapQuantConfig(rank=5), gate_dim=1, device="cpu")
    assert mask_is_unpadded(None)
    assert mask_is_unpadded(torch.ones(1, 4, dtype=torch.bool))
    assert not mask_is_unpadded(torch.tensor([[1, 1, 0, 0]], dtype=torch.bool))
    assert not mask_is_unpadded(torch.tensor([[1.0, 1.0, float("-inf")]]))


@pytest.mark.parametrize("device", _devices())
@pytest.mark.parametrize("window", [2, 3])
def test_failed_step_preserves_live_window_for_retry(device, window):
    state = LeapQuantState(
        1, 1, 1, 1,
        LeapQuantConfig(window=window, rank=1, buffer_dtype=torch.float16),
        device=device,
    )
    unit = torch.ones((1, 1, 1), device=device)
    state.step(unit, unit, unit * 2, unit, unit)
    before = state.packed_state()

    # Window 2 fails while encoding the compensator. Window 3 would store an overflowing update.
    value = unit * (2 ** 34)
    with pytest.raises(ValueError, match="non-finite"):
        state.step(unit, unit, value, unit, unit)

    after = state.packed_state()
    for name, previous in before.items():
        current = after[name]
        if isinstance(previous, torch.Tensor):
            torch.testing.assert_close(current, previous, atol=0, rtol=0)
        else:
            assert current == previous
    torch.testing.assert_close(state.step(unit, unit, unit * 4, unit, unit), unit * 4, atol=0, rtol=0)
    torch.testing.assert_close(state.materialize(), (unit * 4).unsqueeze(-1), atol=0, rtol=0)
    assert state.window_count == (2 % window)


@pytest.mark.parametrize("device", _devices())
def test_compensator_stays_fp32_under_autocast(device):
    state = LeapQuantState(1, 1, 2, 2, LeapQuantConfig(rank=2), device=device)
    expected = torch.tensor([[[[65536.0, 0.0], [0.0, 4.0]]]], device=device)

    with torch.autocast(device_type=expected.device.type, dtype=torch.float16):
        state.quantize_(expected)
        actual = state.materialize()

    torch.testing.assert_close(actual, expected, atol=0, rtol=0)


@pytest.mark.parametrize(
    "invalid_field", ["buffer_dtype", "code_container", "buffer_alpha", "window_count", "codes", "key_scale"],
)
def test_packed_restore_validates_before_replacing_live_state(invalid_field):
    config = LeapQuantConfig(window=3, rank=0, smooth=False, buffer_dtype=torch.float32)
    state = LeapQuantState(1, 1, 1, 1, config)
    unit = torch.ones(1, 1, 1)
    state.step(unit, unit, unit * 2, unit, unit)
    donor = LeapQuantState(1, 1, 1, 1, config)
    donor.quantize_((unit * 8).unsqueeze(-1))
    packed = donor.packed_state()
    valid = packed[invalid_field]
    packed[invalid_field] = {
        "buffer_dtype": str(torch.float16),
        "code_container": "packed4",
        "buffer_alpha": torch.empty(1),
        "window_count": config.window,
        "codes": packed["codes"].float(),
        "key_scale": torch.full_like(packed["key_scale"], float("nan")),
    }[invalid_field]

    with pytest.raises(ValueError, match=invalid_field):
        state.load_packed_state(packed)

    torch.testing.assert_close(state.materialize(), (unit * 2).unsqueeze(-1), atol=0, rtol=0)
    assert state.window_count == 1
    packed[invalid_field] = valid
    state.load_packed_state(packed)
    torch.testing.assert_close(state.materialize(), (unit * 8).unsqueeze(-1), atol=0, rtol=0)
    actual = state.step(unit, unit, unit * 4, unit, unit * 0.5)
    torch.testing.assert_close(actual, unit * 6, atol=0, rtol=0)


@pytest.mark.parametrize("field", ["key", "value", "alpha", "beta"])
@pytest.mark.parametrize("length", [1, 3])
def test_prefill_rejects_mismatched_lengths_before_consuming_tokens(field, length):
    inputs = dict(zip(("query", "key", "value", "alpha", "beta"), _fixture("cpu", tokens=3), strict=True))
    prompt = {name: tensor[:, 1:] for name, tensor in inputs.items()}
    state = LeapQuantState(2, 2, 8, 8, LeapQuantConfig(window=4, rank=0, buffer_dtype=torch.float32), gate_dim=1)
    state.step(*(tensor[:, 0] for tensor in inputs.values()))
    previous = state.materialize()

    with pytest.raises(ValueError, match="sequence length"):
        state.prefill(**{**prompt, field: inputs[field][:, :length]})

    assert state.window_count == 1
    torch.testing.assert_close(state.materialize(), previous, rtol=0, atol=0)
    expected, _ = _oracle_gdn(**inputs)
    torch.testing.assert_close(state.prefill(**prompt), expected[:, 1:], rtol=0, atol=0)


@pytest.mark.parametrize("device", _devices())
@pytest.mark.parametrize("bad_value", [float("nan"), 2 ** 20])
def test_failed_prefill_preserves_checkpoint_and_window_for_retry(device, bad_value):
    state = LeapQuantState(
        1, 1, 1, 1, LeapQuantConfig(rank=0, window=2, smooth=False, buffer_dtype=torch.float16), device=device,
    )
    unit = torch.ones(1, 1, 1, device=device)
    state.step(unit, unit, unit * 2, unit, unit)
    before = state.packed_state()
    prompt = unit.unsqueeze(1).expand(-1, 2, -1, -1)
    values = prompt.clone()
    values[:, 1] = bad_value
    with pytest.raises(ValueError, match="non-finite"):
        state.prefill(prompt, prompt, values, prompt, prompt * 0.5)

    after = state.packed_state()
    for name, previous in before.items():
        current = after[name]
        if isinstance(previous, torch.Tensor):
            torch.testing.assert_close(current, previous, rtol=0, atol=0)
        else:
            assert current == previous
    # Starting from 2, beta=0.5 moves the state halfway toward 1 at each token.
    expected = torch.tensor([1.5, 1.25], device=device).reshape_as(prompt)
    torch.testing.assert_close(state.prefill(prompt, prompt, prompt, prompt, prompt * 0.5), expected, rtol=0, atol=0)
    torch.testing.assert_close(state.materialize(), expected[:, -1:], rtol=0, atol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a non-CPU default device")
def test_randomized_compensator_respects_explicit_generator_device():
    state = LeapQuantState(1, 1, 4, 4, LeapQuantConfig(rank=1, window=1), device="cuda")
    key = torch.tensor([1.0, 2.0, 3.0, 4.0], device="cuda").reshape(1, 1, 4)
    value = key.flip(-1)
    gate = torch.ones(1, 1, device="cuda")
    with torch.device(key.device):
        state.step(key, key, value, gate, gate)
    expected = key.unsqueeze(-1) * value.unsqueeze(-2)
    torch.testing.assert_close(state.materialize(), expected, rtol=2e-3, atol=2e-3)


def _cuda_ready(device):
    if not str(device).startswith("cuda") or not torch.cuda.is_available():
        return False
    try:
        from gptqmodel.utils import leapquant_cuda
    except Exception:
        return False
    return leapquant_cuda.CUDA_AVAILABLE


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a CUDA device")
def test_fused_step_backend_selection():
    if not _cuda_ready("cuda"):
        pytest.skip("native CUDA is unavailable")
    query, key, value, alpha, beta = _fixture("cuda", tokens=2)
    state = LeapQuantState(2, 2, 8, 8, LeapQuantConfig(bits=8, window=4, rank=2), gate_dim=1, device="cuda")
    state.step(query[:, 0], key[:, 0], value[:, 0], alpha[:, 0], beta[:, 0])
    assert state._step_backend == "cuda"

    reference = LeapQuantState(
        2, 2, 8, 8, LeapQuantConfig(bits=8, window=4, rank=2, use_cuda=False), gate_dim=1, device="cuda",
    )
    reference.step(query[:, 0], key[:, 0], value[:, 0], alpha[:, 0], beta[:, 0])
    assert reference._step_backend == "torch"

    exact = LeapQuantState(2, 2, 8, 8, LeapQuantConfig(bits=8, window=4, rank=0), gate_dim=1, device="cuda")
    exact.step(query[:, 0], key[:, 0], value[:, 0], alpha[:, 0], beta[:, 0])
    assert exact._step_backend == "torch"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a CUDA device")
@pytest.mark.parametrize("bits", [4, 6, 8])
@pytest.mark.parametrize("gate_dim", [1, 8])
def test_fused_step_matches_torch_path(bits, gate_dim):
    if not _cuda_ready("cuda"):
        pytest.skip("native CUDA is unavailable")
    query, key, value, alpha, beta = _fixture("cuda", tokens=8)
    if gate_dim == 8:
        alpha = alpha[..., None].expand(-1, -1, -1, 8)
    native = LeapQuantState(
        2, 2, 8, 8,
        LeapQuantConfig(bits=bits, window=4, rank=2, buffer_dtype=torch.float32),
        gate_dim=gate_dim,
        device="cuda",
    )
    reference = LeapQuantState(
        2, 2, 8, 8,
        LeapQuantConfig(bits=bits, window=4, rank=2, buffer_dtype=torch.float32, use_cuda=False),
        gate_dim=gate_dim,
        device="cuda",
    )
    reference.load_packed_state(native.packed_state())

    native_outputs = []
    reference_outputs = []
    for index in range(8):
        native_outputs.append(native.step(query[:, index], key[:, index], value[:, index], alpha[:, index], beta[:, index]))
        reference_outputs.append(
            reference.step(query[:, index], key[:, index], value[:, index], alpha[:, index], beta[:, index])
        )
    assert native._step_backend == "cuda"
    assert reference._step_backend == "torch"
    limit = {4: 8e-2, 6: 2e-2, 8: 5e-3}[bits]
    assert _relative(torch.stack(native_outputs), torch.stack(reference_outputs)) < limit
    assert _relative(native.materialize(), reference.materialize()) < limit * 2


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a CUDA device")
def test_fused_fit_backend_selection():
    if not _cuda_ready("cuda"):
        pytest.skip("native CUDA is unavailable")
    generator = torch.Generator(device="cpu").manual_seed(19)
    dense = torch.randn(2, 2, 8, 8, generator=generator).to("cuda") * 0.05
    native = LeapQuantState(2, 2, 8, 8, LeapQuantConfig(bits=8, window=4, rank=2), gate_dim=1, device="cuda")
    native.quantize_(dense)
    assert native._fit_backend == "cuda"

    reference = LeapQuantState(
        2, 2, 8,
        8,
        LeapQuantConfig(bits=8, window=4, rank=2, use_cuda=False),
        gate_dim=1,
        device="cuda",
    )
    reference.quantize_(dense)
    assert reference._fit_backend == "torch"

    native_error = (native.dequantize() - dense).norm() / dense.norm()
    reference_error = (reference.dequantize() - dense).norm() / dense.norm()
    assert abs(native_error - reference_error).item() < 1e-3


def test_use_cuda_must_be_bool():
    with pytest.raises(TypeError):
        LeapQuantConfig(use_cuda=1)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a CUDA device")
def test_fused_step_falls_back_for_unsupported_shape():
    state = LeapQuantState(
        1, 1, 512, 8,
        LeapQuantConfig(bits=8, window=2, rank=2),
        gate_dim=1,
        device="cuda",
    )
    query = torch.randn(1, 1, 512, device="cuda")
    key = torch.randn(1, 1, 512, device="cuda")
    value = torch.randn(1, 1, 8, device="cuda")
    gate = torch.ones(1, 1, device="cuda")
    state.step(query, key, value, gate, gate)
    assert state._step_backend == "torch"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a CUDA device")
def test_fused_step_releases_boundary_state_scratch():
    if not _cuda_ready("cuda"):
        pytest.skip("native CUDA is unavailable")
    batch, heads, key_dim, value_dim = 1, 2, 16, 16
    state = LeapQuantState(
        batch, heads, key_dim, value_dim,
        LeapQuantConfig(bits=8, window=2, rank=1),
        gate_dim=1,
        device="cuda",
    )
    query = torch.ones((batch, heads, key_dim), device="cuda")
    key = torch.ones((batch, heads, key_dim), device="cuda") * 0.5
    value = torch.ones((batch, heads, value_dim), device="cuda") * 0.25
    alpha = torch.ones((batch, heads, 1), device="cuda") * 0.75
    beta = torch.ones((batch, heads), device="cuda") * 0.5

    state.step(query, key, value, alpha, beta)
    state.step(query, key, value, alpha, beta)
    assert state._step_backend == "cuda"
    assert state.window_count == 0

    state_bytes = batch * heads * key_dim * value_dim * 4
    retained = sum(tensor.numel() * tensor.element_size() for tensor in state._scratch.values())
    assert all(tensor.numel() != batch * heads * key_dim * value_dim for tensor in state._scratch.values())
    assert retained < state_bytes


def test_finite_check_spans_chunks_and_layouts():
    good = torch.ones((1, 1, 1024, 2049), dtype=torch.float32)
    _check_finite("state", good)

    bad = good.clone()
    bad[-1, -1, -1, -1] = float("nan")
    with pytest.raises(ValueError, match="non-finite"):
        _check_finite("state", bad)

    transposed = torch.ones((1, 1, 2049, 1024), dtype=torch.float32).transpose(-1, -2)
    assert not transposed.is_contiguous()
    transposed[-1, -1, -1, -1] = float("inf")
    with pytest.raises(ValueError, match="non-finite"):
        _check_finite("state", transposed)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a CUDA device")
@pytest.mark.parametrize("key_dim", [48, 96])
def test_cuda_orthonormalize_non_power_of_two_key_dim(key_dim):
    if not _cuda_ready("cuda"):
        pytest.skip("native CUDA is unavailable")
    from gptqmodel.utils.leapquant_cuda import orthonormalize

    generator = torch.Generator(device="cpu").manual_seed(0)
    cols = 4
    mat = torch.randn(2, 2, key_dim, cols, generator=generator, dtype=torch.float32).to("cuda")
    basis = orthonormalize(mat)
    assert basis is not None
    gram = torch.matmul(basis.transpose(-2, -1), basis)
    eye = torch.eye(cols, device="cuda", dtype=torch.float32).expand_as(gram)
    torch.testing.assert_close(gram, eye, atol=1e-5, rtol=1e-5)

    # Also verify end-to-end LeapQuantState fit parity against Torch for non-power-of-two dims.
    dense = torch.randn(2, 2, key_dim, 12, generator=generator, dtype=torch.float32).to("cuda") * 0.05
    native = LeapQuantState(2, 2, key_dim, 12, LeapQuantConfig(bits=8, window=4, rank=2), gate_dim=1, device="cuda")
    native.quantize_(dense)
    assert native._fit_backend == "cuda"

    reference = LeapQuantState(
        2, 2, key_dim, 12,
        LeapQuantConfig(bits=8, window=4, rank=2, use_cuda=False),
        gate_dim=1,
        device="cuda",
    )
    reference.quantize_(dense)
    assert reference._fit_backend == "torch"

    native_error = (native.dequantize() - dense).norm() / dense.norm()
    reference_error = (reference.dequantize() - dense).norm() / dense.norm()
    assert abs(native_error - reference_error).item() < 1e-3


@pytest.mark.parametrize("bits,dtype", [(4, torch.float16), (6, torch.bfloat16), (8, torch.float32)])
def test_cuda_step_odd_dimensions_and_partial_tiles(bits, dtype):
    if not _cuda_ready("cuda"):
        pytest.skip("native CUDA is unavailable")
    torch.manual_seed(704)
    options = {"bits": bits, "window": 4, "rank": 2, "buffer_dtype": dtype}
    native = LeapQuantState(1, 2, 37, 67, LeapQuantConfig(**options), gate_dim=37, device="cuda")
    reference = LeapQuantState(
        1, 2, 37, 67, LeapQuantConfig(**options, use_cuda=False), gate_dim=37, device="cuda",
    )
    torch.cuda.synchronize()
    with torch.cuda.stream(torch.cuda.Stream()):
        native.quantize_(torch.randn(1, 2, 37, 67, device="cuda") * 0.05)
        reference.load_packed_state(native.packed_state())
        for _ in range(3):
            args = (
                torch.randn(1, 2, 37, device="cuda") * 0.1,
                torch.randn(1, 2, 37, device="cuda") * 0.1,
                torch.randn(1, 2, 67, device="cuda"),
                torch.rand(1, 2, 37, device="cuda"),
                torch.rand(1, 2, device="cuda"),
            )
            torch.testing.assert_close(native.step(*args), reference.step(*args), atol=1e-5, rtol=1e-4)
        assert native._step_backend == "cuda"


def test_leapquant_rejects_retired_backend_switch():
    with pytest.raises(TypeError, match="use_triton"):
        LeapQuantConfig(use_triton=True)


@pytest.mark.parametrize("device", _devices())
@pytest.mark.parametrize("columns", [1, 2, 4, 6, 8, 9, 10, 12, 16])
def test_thin_singular_pairs_match_fp64_oracle(device, columns):
    generator = torch.Generator(device="cpu").manual_seed(columns)
    matrix = torch.randn(2, 3, columns, 64, generator=generator).to(device)
    vectors, values = _thin_singular_pairs(matrix)
    expected = torch.linalg.svdvals(matrix.double()).float()
    torch.testing.assert_close(values, expected, rtol=5e-4, atol=2e-4)
    gram = vectors.transpose(-1, -2) @ vectors
    eye = torch.eye(columns, dtype=matrix.dtype, device=device).expand_as(gram)
    torch.testing.assert_close(gram, eye, rtol=5e-4, atol=5e-4)


@pytest.mark.parametrize("device", _devices())
def test_thin_singular_pairs_handles_rank_deficient_gram(device):
    generator = torch.Generator(device="cpu").manual_seed(91)
    base = torch.randn(2, 2, 4, 64, generator=generator).to(device)
    matrix = torch.cat((base, base[:, :, :4], base[:, :, :4]), dim=-2)
    vectors, values = _thin_singular_pairs(matrix)
    expected = torch.linalg.svdvals(matrix.double()).float()
    torch.testing.assert_close(
        values, expected, rtol=1e-3, atol=1e-3 * expected.amax(),
    )
    assert torch.isfinite(vectors).all()
    gram = vectors.transpose(-1, -2) @ vectors
    eye = torch.eye(matrix.shape[-2], dtype=matrix.dtype, device=device).expand_as(gram)
    torch.testing.assert_close(gram, eye, rtol=1e-3, atol=1e-3)


@pytest.mark.parametrize("device", _devices())
def test_quantize_does_not_mutate_source_state(device):
    generator = torch.Generator(device="cpu").manual_seed(17)
    source = torch.randn(2, 2, 8, 8, generator=generator).to(device) * 0.05
    expected = source.clone()
    state = LeapQuantState(2, 2, 8, 8, LeapQuantConfig(rank=2), gate_dim=1, device=device)
    state.quantize_(source)
    assert torch.equal(source, expected)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a CUDA device")
def test_compensator_fit_uses_bounded_workspace():
    if not _cuda_ready("cuda"):
        pytest.skip("native CUDA is unavailable")
    generator = torch.Generator(device="cpu").manual_seed(5)
    dense = torch.randn(8, 16, 128, 128, generator=generator).to("cuda") * 0.05
    state = LeapQuantState(
        8, 16, 128, 128, LeapQuantConfig(bits=8, window=16, rank=4),
        gate_dim=1, device="cuda",
    )
    state._fit_compensator(dense)
    omega = state._sketch(128, min(4 + state.config.lowrank_oversample, 128))
    matmul_peak_mib = _peak_mib(lambda: dense @ omega)
    peak_mib = _peak_mib(lambda: state._fit_compensator(dense))
    assert peak_mib < matmul_peak_mib + 4.0, (
        f"fit workspace peaked at {peak_mib:.3f} MiB above a "
        f"{matmul_peak_mib:.3f} MiB matmul floor"
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a CUDA device")
def test_fused_boundary_step_peak_is_bounded():
    if not _cuda_ready("cuda"):
        pytest.skip("native CUDA is unavailable")
    generator = torch.Generator(device="cpu").manual_seed(23)
    batch, heads, key_dim, value_dim = 8, 16, 128, 128
    state = LeapQuantState(
        batch, heads, key_dim, value_dim,
        LeapQuantConfig(bits=8, window=2, rank=4),
        gate_dim=1, device="cuda",
    )
    dense = torch.randn(batch, heads, key_dim, value_dim, generator=generator).to("cuda") * 0.05
    state.quantize_(dense)
    query = torch.randn(batch, heads, key_dim, generator=generator).to("cuda") * 0.1
    key = torch.randn(batch, heads, key_dim, generator=generator).to("cuda") * 0.1
    value = torch.randn(batch, heads, value_dim, generator=generator).to("cuda") * 0.1
    alpha = torch.full((batch, heads, 1), 0.9, device="cuda")
    beta = torch.full((batch, heads), 0.5, device="cuda")

    state.step(query, key, value, alpha, beta)
    # Warm the fused kernel before measuring the boundary allocation.
    state.step(query, key, value, alpha, beta)
    state.reset()
    state.quantize_(dense)
    state.step(query, key, value, alpha, beta)
    omega = state._sketch(value_dim, min(4 + state.config.lowrank_oversample, value_dim))
    matmul_peak_mib = _peak_mib(lambda: dense @ omega)
    peak_mib = _peak_mib(lambda: state.step(query, key, value, alpha, beta))
    state_mib = dense.numel() * dense.element_size() / 2**20
    assert peak_mib < state_mib + matmul_peak_mib + 6.0, (
        f"boundary step peaked at {peak_mib:.3f} MiB for a {state_mib:.3f} MiB "
        f"state and {matmul_peak_mib:.3f} MiB matmul floor"
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a CUDA device")
@pytest.mark.parametrize("bits", [4, 6, 8])
@pytest.mark.parametrize("buffer_dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize("gate_dim", [1, 7])
@pytest.mark.parametrize("rank", [0, 2])
def test_native_state_replay_matches_torch_bitwise(bits, buffer_dtype, gate_dim, rank):
    if not _cuda_ready("cuda"):
        pytest.skip("native CUDA is unavailable")
    batch, heads, key_dim, value_dim, window = 1, 2, 7, 11, 4
    generator = torch.Generator(device="cpu").manual_seed(321 + bits + rank)

    def draw(*shape, scale=1.0):
        return torch.randn(*shape, generator=generator).to("cuda") * scale

    dense = draw(batch, heads, key_dim, value_dim, scale=0.05)
    query = draw(batch, heads, key_dim, scale=0.1)
    key = draw(batch, heads, key_dim, scale=0.1)
    value = draw(batch, heads, value_dim, scale=0.1)
    alpha = torch.rand(batch, heads, gate_dim, generator=generator).to("cuda") * 0.3 + 0.7
    beta = torch.rand(batch, heads, generator=generator).to("cuda") * 0.5 + 0.2
    common = {
        "bits": bits,
        "window": window,
        "rank": rank,
        "buffer_dtype": buffer_dtype,
        "smooth": False,
    }
    native = LeapQuantState(
        batch, heads, key_dim, value_dim,
        LeapQuantConfig(use_cuda=True, **common),
        gate_dim=gate_dim, device="cuda",
    )
    reference = LeapQuantState(
        batch, heads, key_dim, value_dim,
        LeapQuantConfig(use_cuda=False, **common),
        gate_dim=gate_dim, device="cuda",
    )
    native.quantize_(dense)
    reference.load_packed_state(native.packed_state())
    assert torch.equal(native.dequantize(), reference.dequantize())

    for _ in range(window - 1):
        native.step(query, key, value, alpha, beta)
    reference.load_packed_state(native.packed_state())
    assert torch.equal(native.materialize(), reference.materialize())
    assert torch.equal(native.dequantize(), reference.dequantize())


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a CUDA device")
@pytest.mark.parametrize("rank", [1, 2, 4, 8, 16])
def test_native_combine_matches_torch_product_and_residual(rank):
    if not _cuda_ready("cuda"):
        pytest.skip("native CUDA is unavailable")
    from gptqmodel.utils import leapquant_cuda

    generator = torch.Generator(device="cpu").manual_seed(91 + rank)
    factors_key = torch.randn(1, 2, 7, rank, generator=generator).half().to("cuda")
    factors_value = torch.randn(1, 2, 11, rank, generator=generator).half().to("cuda")
    source = torch.randn(1, 2, 7, 11, generator=generator).to("cuda")
    product = factors_key.float() @ factors_value.float().transpose(-1, -2)

    actual = torch.empty_like(source)
    assert leapquant_cuda.combine(
        factors_key=factors_key,
        factors_value=factors_value,
        source=source,
        out=actual,
        subtract=False,
        device=torch.device("cuda"),
    )
    assert torch.equal(actual, product)

    expected = source - product
    assert leapquant_cuda.combine(
        factors_key=factors_key,
        factors_value=factors_value,
        source=source,
        out=actual,
        subtract=True,
        device=torch.device("cuda"),
    )
    assert torch.equal(actual, expected)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a CUDA device")
def test_native_state_replay_peak_is_bounded():
    if not _cuda_ready("cuda"):
        pytest.skip("native CUDA is unavailable")
    batch, heads, key_dim, value_dim = 4, 16, 128, 128
    state_mib = batch * heads * key_dim * value_dim * 4 / 2**20
    generator = torch.Generator(device="cpu").manual_seed(17)
    dense = torch.randn(batch, heads, key_dim, value_dim, generator=generator).to("cuda") * 0.05
    state = LeapQuantState(
        batch, heads, key_dim, value_dim,
        LeapQuantConfig(bits=8, window=8, rank=4, use_cuda=True),
        gate_dim=1, device="cuda",
    )
    state.quantize_(dense)
    state.dequantize()
    dequant_peak = _peak_mib(lambda: state.dequantize())
    assert dequant_peak < state_mib + 2.5, (
        f"native dequant peaked at {dequant_peak:.3f} MiB for a {state_mib:.3f} MiB state"
    )

    query = torch.randn(batch, heads, key_dim, device="cuda") * 0.1
    key = torch.randn(batch, heads, key_dim, device="cuda") * 0.1
    value = torch.randn(batch, heads, value_dim, device="cuda") * 0.1
    alpha = torch.full((batch, heads, 1), 0.9, device="cuda")
    beta = torch.full((batch, heads), 0.5, device="cuda")
    for _ in range(state.config.window - 1):
        state.step(query, key, value, alpha, beta)
    replay_peak = _peak_mib(lambda: state.materialize())
    assert replay_peak < state_mib + 2.5, (
        f"native replay peaked at {replay_peak:.3f} MiB for a {state_mib:.3f} MiB state"
    )

    fit_peak = _peak_mib(lambda: state._fit_compensator(dense))
    quantize_peak = _peak_mib(lambda: state._quantize_state(dense, consume=False))
    assert quantize_peak < fit_peak + 1.5, (
        f"quantize staged {quantize_peak - fit_peak:.3f} MiB above the "
        f"{fit_peak:.3f} MiB fit floor"
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a CUDA device")
@pytest.mark.parametrize("bits", [4, 6])
def test_packed_code_staging_peak_is_bounded(bits):
    if not _cuda_ready("cuda"):
        pytest.skip("native CUDA is unavailable")
    batch, heads, key_dim, value_width = 4, 16, 128, 128
    qmax = 2 ** (bits - 1) - 1
    codes = torch.randint(
        -qmax, qmax + 1, (batch, heads, key_dim, value_width), device="cuda", dtype=torch.int8,
    ).float()
    packed = _pack_codes(codes, bits)
    packed_mib = packed.numel() * packed.element_size() / 2**20
    peak_mib = _peak_mib(lambda: _pack_codes(codes, bits))
    margin = 1.3 if bits == 4 else 1.4
    assert peak_mib < packed_mib + margin, (
        f"{bits}-bit packing peaked at {peak_mib:.3f} MiB for a {packed_mib:.3f} MiB container"
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a CUDA device")
def test_torch_state_step_and_materialize_peak_are_bounded():
    if not _cuda_ready("cuda"):
        pytest.skip("native CUDA is unavailable")
    batch, heads, key_dim, value_width = 4, 16, 128, 128
    state_mib = batch * heads * key_dim * value_width * 4 / 2**20
    generator = torch.Generator(device="cpu").manual_seed(29)
    dense = torch.randn(batch, heads, key_dim, value_width, generator=generator).to("cuda") * 0.05
    state = LeapQuantState(
        batch, heads, key_dim, value_width,
        LeapQuantConfig(bits=8, window=8, rank=4, use_cuda=False),
        gate_dim=1, device="cuda",
    )
    state.quantize_(dense)
    query = torch.randn(batch, heads, key_dim).to("cuda") * 0.1
    key = torch.randn(batch, heads, key_dim).to("cuda") * 0.1
    value = torch.randn(batch, heads, value_width).to("cuda") * 0.1
    alpha = torch.full((batch, heads, 1), 0.9, device="cuda")
    beta = torch.full((batch, heads), 0.5, device="cuda")
    state.step(query, key, value, alpha, beta)
    step_peak = _peak_mib(lambda: state.step(query, key, value, alpha, beta))
    assert step_peak < state_mib + 4.0, (
        f"Torch step peaked at {step_peak:.3f} MiB for a {state_mib:.3f} MiB state"
    )
    for _ in range(state.config.window - 3):
        state.step(query, key, value, alpha, beta)
    materialize_peak = _peak_mib(lambda: state.materialize())
    assert materialize_peak < state_mib + 4.0, (
        f"Torch materialize peaked at {materialize_peak:.3f} MiB for a "
        f"{state_mib:.3f} MiB state"
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("operand", ["query", "key", "value", "alpha", "beta"])
def test_cuda_step_respects_logical_token_signs(operand):
    if not _cuda_ready("cuda"):
        pytest.skip("native CUDA is unavailable")
    names = ("query", "key", "value", "alpha", "beta")
    tokens = dict(zip(names, _fixture("cuda", tokens=2), strict=True))

    def run(negative):
        state = LeapQuantState(
            2, 2, 8, 8, LeapQuantConfig(bits=8, window=4, rank=2), gate_dim=1, device="cuda",
        )
        # Seed nonzero history so the second step exercises the decay gate.
        state.step(*(token[:, 0] for token in tokens.values()))
        args = {name: token[:, 1].float().contiguous() for name, token in tokens.items()}
        if negative:
            args[operand] = torch._neg_view(-args[operand])
        output = state.step(**args)
        assert state._step_backend == "cuda"
        return output, state.buffer_keys[:, :, :2], state.buffer_updates[:, :, :2]

    torch.testing.assert_close(run(True), run(False), rtol=0, atol=0)
