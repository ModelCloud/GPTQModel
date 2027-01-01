# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import math
import warnings

import pytest
import torch
from torch.profiler import ProfilerActivity, profile

import gptqmodel.nn_modules.exllamav3_torch as exllamav3_torch
from gptqmodel.nn_modules.exllamav3 import ExllamaV3Linear


@pytest.fixture(autouse=True)
def _clear_cpu_bf16x3_cache():
    exllamav3_torch._cpu_bf16x3_support.cache_clear()
    yield
    exllamav3_torch._cpu_bf16x3_support.cache_clear()


def _make_module(
    size: int = 1024,
    bits: int = 4,
    seed: int = 731,
    *,
    in_features: int | None = None,
    out_features: int | None = None,
    trellis: torch.Tensor | None = None,
) -> exllamav3_torch.ExllamaV3TorchLinear:
    in_features = size if in_features is None else in_features
    out_features = size if out_features is None else out_features
    generator = torch.Generator().manual_seed(seed)
    if trellis is None:
        trellis = torch.randint(
            -32768,
            32767,
            (in_features // 16, out_features // 16, bits * 16),
            dtype=torch.int16,
            generator=generator,
        )
    tensors = {
        "trellis": trellis,
        "suh": (torch.rand(in_features, generator=generator) * 0.02 + 0.001).to(torch.float16),
        "svh": (torch.rand(out_features, generator=generator) * 0.02 + 0.001).to(torch.float16),
        "bias": torch.randn(out_features, generator=generator, dtype=torch.float16) * 0.01,
    }
    return exllamav3_torch.ExllamaV3TorchLinear.from_tensors(
        in_features=in_features,
        out_features=out_features,
        name="cpu_bf16x3",
        tensors=tensors,
    ).eval()


def _relative_l2(actual: torch.Tensor, expected: torch.Tensor) -> float:
    actual = actual.double()
    expected = expected.double()
    return ((actual - expected).norm() / expected.norm()).item()


def _pack_symbols(symbols: torch.Tensor, bits: int) -> torch.Tensor:
    """Pack low-bit EXL3 symbols into trellis words without using the runtime decoder."""

    words = torch.zeros(*symbols.shape[:-1], 16, bits, dtype=torch.int64)
    mask = (1 << bits) - 1
    for pos in range(16):
        value = symbols[..., pos::16] & mask
        bit_offset = pos * bits
        word_idx = bit_offset // 16
        bit_in_word = bit_offset % 16
        if bit_in_word + bits <= 16:
            words[..., word_idx] |= value << (16 - bit_in_word - bits)
        else:
            bits_first = 16 - bit_in_word
            bits_second = bits - bits_first
            words[..., word_idx] |= value >> bits_second
            words[..., word_idx + 1] |= (value & ((1 << bits_second) - 1)) << (16 - bits_second)

    packed = words.reshape(*symbols.shape[:-1], 16 * bits)
    packed = packed.view(*symbols.shape[:-1], -1, 2).flip(-1).reshape(*symbols.shape[:-1], 16 * bits)
    return packed.to(torch.int16)


def _encode_symbols(symbols: torch.Tensor, bits: int) -> torch.Tensor:
    """Reconstruct the tail-biting EXL3 state stream from the stored low-bit symbols."""

    mask = (1 << 16) - 1
    warmup = (16 + bits - 1) // bits - 1
    state = torch.zeros(symbols.shape[:-1], dtype=torch.int64)
    for index in range(256 - warmup, 256):
        state = ((state << bits) | symbols[..., index]) & mask

    encoded = torch.empty_like(symbols)
    for index in range(256):
        state = ((state << bits) | symbols[..., index]) & mask
        encoded[..., index] = state
    return encoded


def _codebook_3inst(encoded: torch.Tensor) -> torch.Tensor:
    raw = (encoded * 89226354 + 64248484) & 0xFFFFFFFF
    raw = 0x3B603B60 ^ (raw & 0x8FFF8FFF)
    halves = torch.stack((raw & 0xFFFF, (raw >> 16) & 0xFFFF), dim=-1)
    halves = halves.to(torch.uint16).contiguous().view(torch.float16).double()
    # Native decode_3inst uses __hadd, which rounds the sum to FP16 before
    # the decoded value is widened for the Hadamard transforms.
    return (halves[..., 0] + halves[..., 1]).half().double()


def _tensor_core_perm_inverse() -> torch.Tensor:
    perm = [0] * 256
    for tile in range(32):
        row0 = (tile % 4) * 2
        row1 = row0 + 1
        row2 = row0 + 8
        row3 = row0 + 9
        col0 = tile // 4
        col1 = col0 + 8
        perm[tile * 8 + 0] = row0 * 16 + col0
        perm[tile * 8 + 1] = row1 * 16 + col0
        perm[tile * 8 + 2] = row2 * 16 + col0
        perm[tile * 8 + 3] = row3 * 16 + col0
        perm[tile * 8 + 4] = row0 * 16 + col1
        perm[tile * 8 + 5] = row1 * 16 + col1
        perm[tile * 8 + 6] = row2 * 16 + col1
        perm[tile * 8 + 7] = row3 * 16 + col1
    inverse = [0] * len(perm)
    for index, value in enumerate(perm):
        inverse[value] = index
    return torch.tensor(inverse, dtype=torch.long)


def _hadamard_128_reference() -> torch.Tensor:
    hadamard = torch.ones((1, 1), dtype=torch.float64)
    while hadamard.shape[0] < 128:
        hadamard = torch.cat(
            (
                torch.cat((hadamard, hadamard), dim=1),
                torch.cat((hadamard, -hadamard), dim=1),
            ),
            dim=0,
        )
    return hadamard / math.sqrt(128.0)


def _independent_weight_oracle(
    symbols: torch.Tensor,
    bits: int,
    suh: torch.Tensor,
    svh: torch.Tensor,
) -> torch.Tensor:
    encoded = _encode_symbols(symbols, bits)
    decoded = _codebook_3inst(encoded)[..., _tensor_core_perm_inverse()]
    tiles_k, tiles_n = decoded.shape[:2]
    inner = decoded.view(tiles_k, tiles_n, 16, 16).permute(0, 2, 1, 3).reshape(
        tiles_k * 16,
        tiles_n * 16,
    )

    hadamard = _hadamard_128_reference()
    inner = (hadamard @ inner.view(-1, 128, inner.shape[1])).view_as(inner)
    inner *= suh.double().unsqueeze(1)
    inner = (inner.view(inner.shape[0], -1, 128) @ hadamard).view_as(inner)
    inner *= svh.double().unsqueeze(0)
    return inner


def _oracle(module: exllamav3_torch.ExllamaV3TorchLinear, x: torch.Tensor) -> torch.Tensor:
    weight = module.get_weight_tensor(torch.float32).double()
    bias = module.bias.double()
    return x.double() @ weight + bias


def _matmul_precision() -> str | None:
    matmul = getattr(torch.backends.mkldnn, "matmul", None)
    return None if matmul is None else matmul.fp32_precision


def _fp32_matmul(
    module: exllamav3_torch.ExllamaV3TorchLinear,
    x: torch.Tensor,
    precision: str,
) -> torch.Tensor:
    previous_precision = _matmul_precision()
    torch.backends.mkldnn.matmul.fp32_precision = precision
    try:
        output = x.float() @ module.get_weight_tensor(torch.float32)
    finally:
        torch.backends.mkldnn.matmul.fp32_precision = previous_precision
    return output + module.bias.float()


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("rows", [1, 7, 25, 64])
def test_exllamav3_torch_cpu_bf16x3_matches_fp64_oracle(dtype, rows):
    module = _make_module()
    generator = torch.Generator().manual_seed(rows + (1000 if dtype == torch.float16 else 0))
    x = torch.randn(rows, module.in_features, dtype=dtype, generator=generator)
    previous_precision = _matmul_precision()

    with torch.inference_mode():
        actual = module(x)

    assert actual.dtype == dtype
    assert _matmul_precision() == previous_precision

    oracle = _oracle(module, x)
    raw_error = _relative_l2(actual, oracle)
    visible_error = _relative_l2(actual, oracle.to(dtype))

    assert raw_error <= 2e-3
    assert visible_error <= 2e-3


@pytest.mark.parametrize("bits", [2, 3, 4, 5, 6, 8])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_exllamav3_torch_chunked_forward_matches_independent_oracle(bits, dtype):
    in_features = 384
    out_features = 256
    generator = torch.Generator().manual_seed(bits + (2000 if dtype == torch.float16 else 0))
    symbols = torch.randint(
        0,
        1 << bits,
        (in_features // 16, out_features // 16, 256),
        dtype=torch.int64,
        generator=generator,
    )
    module = _make_module(
        bits=bits,
        seed=bits,
        in_features=in_features,
        out_features=out_features,
        trellis=_pack_symbols(symbols, bits),
    )
    x = torch.randn(7, in_features, dtype=dtype, generator=generator)

    with torch.inference_mode():
        actual = module(x)

    expected = x.double() @ _independent_weight_oracle(symbols, bits, module.suh, module.svh) + module.bias.double()
    raw_error = _relative_l2(actual, expected)
    visible_error = _relative_l2(actual, expected.to(dtype))

    assert actual.dtype == dtype
    assert raw_error <= 2e-3
    assert visible_error <= 2e-3


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("rows", [32, 33])
def test_exllamav3_bridge_wide_noncontiguous_input_matches_independent_oracle(device, dtype, rows):
    if device == "cuda" and (not torch.cuda.is_available() or torch.version.hip is not None):
        pytest.skip("requires NVIDIA CUDA")
    if dtype == torch.bfloat16 and device == "cuda":
        # BF16 now takes the native FP16 kernels on CUDA (#4767); this test
        # covers the wide Torch reconstruction path, which BF16 still uses on
        # CPU. The native BF16 dispatch is covered by test_exl3_wide_input.py.
        pytest.skip("BF16 uses the native EXL3 path on CUDA")

    bits = 4
    in_features = out_features = 128
    generator = torch.Generator().manual_seed(3)
    symbols = torch.randint(
        0,
        1 << bits,
        (in_features // 16, out_features // 16, 256),
        dtype=torch.int64,
        generator=generator,
    )
    packed = _make_module(size=128, bits=bits, trellis=_pack_symbols(symbols, bits))
    tensors = {
        name: getattr(packed, name, None)
        for name in ("trellis", "suh", "svh", "su", "sv", "bias", "mcg", "mul1")
    }
    module = ExllamaV3Linear.from_tensors(
        in_features=in_features,
        out_features=out_features,
        name="wide_bridge",
        tensors=tensors,
    ).to(device).eval()

    leading_shape = (2, 16) if rows == 32 else (3, 11)
    x = torch.randn((*leading_shape, in_features), generator=generator).transpose(0, 1)
    x[..., 0] = 131072.0  # Beyond the finite FP16 range.
    x = x.to(dtype=dtype, device=device)
    assert not x.is_contiguous()

    weight = _independent_weight_oracle(symbols, bits, packed.suh, packed.svh)
    expected = x.cpu().double() @ weight + packed.bias.double()
    before = {
        name: getattr(module, name).cpu().clone()
        for name in ("trellis", "suh", "svh", "bias")
    }
    packed_pointer = module.trellis.data_ptr()

    with torch.inference_mode():
        actual = module(x)
        repeated = module(x)

    assert actual.dtype == dtype
    assert actual.shape == (*x.shape[:-1], out_features)
    assert torch.isfinite(actual).all()
    assert _relative_l2(actual.cpu(), expected) <= 2e-3
    assert _relative_l2(actual.cpu(), expected.to(dtype)) <= 2e-3
    torch.testing.assert_close(actual, repeated, rtol=0, atol=0)

    assert module._inner is None  # Both row-count branches stay away from FP16-only native code.
    assert module._torch_inner is not None
    assert module.trellis.data_ptr() == packed_pointer
    assert module._torch_inner.trellis.data_ptr() == packed_pointer
    for name, value in before.items():
        torch.testing.assert_close(getattr(module, name).cpu(), value, rtol=0, atol=0)
    for owner in (module, module._torch_inner):
        assert not any(
            tensor.shape == (in_features, out_features)
            for tensor in (*owner.__dict__.values(), *owner.buffers())
            if isinstance(tensor, torch.Tensor)
        )


def test_exllamav3_torch_forward_decodes_per_call_without_dense_cache(monkeypatch):
    monkeypatch.setattr(exllamav3_torch, "_EXL3_OUTPUT_TILES_PER_CHUNK", 8)
    module = _make_module(size=512)
    x = torch.randn(7, module.in_features, dtype=torch.bfloat16)
    dense_elements = module.in_features * module.out_features
    cache_attributes = ("_cache_signature", "_inner_weight_fp32", "_weight_fp32")

    calls = []
    original_decode = module._decode_inner_weight

    def counted_decode(tile_n_start=0, tile_n_end=None):
        calls.append((tile_n_start, tile_n_end))
        return original_decode(tile_n_start, tile_n_end)

    monkeypatch.setattr(module, "_decode_inner_weight", counted_decode)

    with torch.inference_mode():
        module(x)
    first_chunks = [
        (start, min(start + 8, module.out_features // 16))
        for start in range(0, module.out_features // 16, 8)
    ]
    assert calls == first_chunks
    assert all(not hasattr(module, attribute) for attribute in cache_attributes)
    assert all(
        not isinstance(value, torch.Tensor) or value.numel() != dense_elements
        for value in module.__dict__.values()
    )

    with torch.inference_mode():
        module(x)
    assert calls == first_chunks * 2

    with torch.inference_mode():
        module.get_weight_tensor(torch.float32)
    assert calls[-1] == (0, None)
    assert all(not hasattr(module, attribute) for attribute in cache_attributes)
    assert all(
        not isinstance(value, torch.Tensor) or value.numel() != dense_elements
        for value in module.__dict__.values()
    )


def test_exllamav3_torch_optimize_compiles_cpu_forward(monkeypatch):
    module = _make_module(size=512)
    x = torch.randn(7, module.in_features, dtype=torch.bfloat16)
    with torch.inference_mode():
        eager = module(x)

    calls = []

    def fake_compile(fn, **kwargs):
        calls.append(kwargs)

        def compiled(value):
            return fn(value)

        return compiled

    monkeypatch.setattr(exllamav3_torch, "TORCH_HAS_COMPILE", True)
    monkeypatch.setattr(exllamav3_torch, "torch_compile", fake_compile)

    assert module.optimize(backend="inductor") is module
    assert module.optimized
    assert module._compiled_forward is not None
    assert calls == [{"backend": "inductor", "mode": None, "fullgraph": False}]

    with torch.inference_mode():
        compiled = module(x)
    assert torch.equal(compiled, eager)

    module.optimize(backend="inductor")
    assert len(calls) == 1


def test_exllamav3_torch_compiled_forward_invalidates_on_move_and_state_load(monkeypatch):
    module = _make_module(size=256)
    monkeypatch.setattr(exllamav3_torch, "TORCH_HAS_COMPILE", True)
    monkeypatch.setattr(
        exllamav3_torch,
        "torch_compile",
        lambda fn, **_kwargs: lambda value: fn(value),
    )

    module.optimize()
    assert module._compiled_forward is not None
    module._apply(lambda tensor: tensor)
    assert module._compiled_forward is None
    assert not module.optimized

    module.optimize()
    assert module._compiled_forward is not None
    module.load_state_dict(module.state_dict())
    assert module._compiled_forward is None
    assert not module.optimized


def test_exllamav3_torch_compiled_forward_falls_back_to_eager(monkeypatch):
    module = _make_module(size=256)
    x = torch.randn(7, module.in_features, dtype=torch.bfloat16)
    with torch.inference_mode():
        expected = module(x)

    def fail(_value):
        raise RuntimeError("compiled graph failed")

    module._compiled_forward = fail
    module.optimized = True

    with torch.inference_mode():
        actual = module(x)

    assert torch.equal(actual, expected)
    assert module._compiled_forward is None
    assert not module.optimized


def test_exllamav3_torch_optimize_skips_non_cpu_tensors(monkeypatch):
    module = _make_module(size=256)
    module.trellis = module.trellis.to("meta")
    calls = []
    monkeypatch.setattr(exllamav3_torch, "TORCH_HAS_COMPILE", True)
    monkeypatch.setattr(
        exllamav3_torch,
        "torch_compile",
        lambda *args, **kwargs: calls.append((args, kwargs)),
    )

    module.optimize()

    assert calls == []
    assert not module.optimized


def test_model_optimize_dispatches_to_exllamav3_cpu_module(monkeypatch):
    import torch.nn as nn

    import gptqmodel.models.base as model_base

    model = model_base.BaseQModel.__new__(model_base.BaseQModel)
    nn.Module.__init__(model)
    model.quantized = True
    model.compiled = False
    model.model = nn.Module()

    module = _make_module(size=256)
    model.model.add_module("proj", module)
    calls = []

    monkeypatch.setattr(model_base, "TORCH_HAS_COMPILE", True)
    monkeypatch.setattr(
        module,
        "optimize",
        lambda **kwargs: calls.append(kwargs),
    )
    monkeypatch.setattr(
        model_base,
        "torch_compile",
        lambda target, **kwargs: target,
    )

    assert model.optimize(backend="inductor", mode="reduce-overhead") is model
    assert calls == [
        {
            "fullgraph": False,
            "backend": "inductor",
            "mode": "reduce-overhead",
        }
    ]


def test_exllamav3_torch_unpack_indices_slices_output_tiles():
    module = _make_module(size=512)

    full = module._unpack_indices()
    for start, end in ((0, 8), (8, 16), (3, 7)):
        assert torch.equal(module._unpack_indices(start, end), full[:, start:end])


@pytest.mark.parametrize("bits", range(1, 17))
def test_exllamav3_torch_unpack_indices_matches_independent_oracle_for_all_bit_widths(bits):
    in_features = 384
    out_features = 256
    generator = torch.Generator().manual_seed(3000 + bits)
    symbols = torch.randint(
        0,
        1 << bits,
        (in_features // 16, out_features // 16, 256),
        dtype=torch.int64,
        generator=generator,
    )
    module = _make_module(
        bits=bits,
        trellis=_pack_symbols(symbols, bits),
        in_features=in_features,
        out_features=out_features,
    )

    assert torch.equal(module._unpack_indices(), _encode_symbols(symbols, bits))


def test_exllamav3_torch_zero_rows_preserves_shape():
    module = _make_module(size=256)
    x = torch.empty(0, module.in_features, dtype=torch.bfloat16)

    with torch.inference_mode():
        output = module(x)

    assert output.shape == (0, module.out_features)
    assert output.dtype == x.dtype


def test_exllamav3_torch_cpu_bf16x3_scope_restores_precision():
    if not exllamav3_torch._cpu_bf16x3_support():
        pytest.skip("oneDNN BF16x3 is unavailable on this host")

    previous_precision = _matmul_precision()
    if previous_precision is None:
        pytest.skip("torch does not expose oneDNN matmul precision")

    with exllamav3_torch.cpu_bf16x3_scope():
        assert _matmul_precision() == "bf16"
    assert _matmul_precision() == previous_precision


def test_exllamav3_torch_cpu_bf16x3_arithmetic_matches_ieee():
    if not exllamav3_torch._cpu_bf16x3_support():
        pytest.skip("oneDNN BF16x3 is unavailable on this host")

    module = _make_module()
    x = torch.randn(25, module.in_features, dtype=torch.bfloat16)

    with torch.inference_mode():
        bf16x3 = _fp32_matmul(module, x, "bf16")
        ieee = _fp32_matmul(module, x, "ieee")

    assert _relative_l2(bf16x3, ieee) <= 1e-5


def test_exllamav3_torch_cpu_bf16x3_shape_gate():
    assert not exllamav3_torch._cpu_bf16x3_should_use(1, 512, 512)
    assert not exllamav3_torch._cpu_bf16x3_should_use(7, 512, 512)
    assert exllamav3_torch._cpu_bf16x3_should_use(32, 512, 512)
    assert exllamav3_torch._cpu_bf16x3_should_use(1, 1024, 1024)
    assert not exllamav3_torch._cpu_bf16x3_should_use(0, 1024, 1024)


def test_exllamav3_torch_cpu_bf16x3_falls_back_without_avx512_bf16(monkeypatch):
    monkeypatch.setattr(exllamav3_torch, "has_avx512_bf16", lambda: False)
    exllamav3_torch._cpu_bf16x3_support.cache_clear()

    assert not exllamav3_torch._cpu_bf16x3_support()

    module = _make_module()
    x = torch.randn(7, module.in_features, dtype=torch.bfloat16)
    with torch.inference_mode():
        actual = module(x)

    oracle = _oracle(module, x)
    assert _relative_l2(actual, oracle.to(torch.bfloat16)) <= 2e-3


def test_exllamav3_torch_cpu_bf16x3_config_disable():
    from gptqmodel.utils.kernel import KernelConfig, configure_kernel

    configure_kernel(KernelConfig(cpu_bf16x3_matmul=False))
    exllamav3_torch._cpu_bf16x3_support.cache_clear()

    assert not exllamav3_torch._cpu_bf16x3_support()


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_exllamav3_torch_hadamard_preserves_activation_dtype(dtype):
    """The cached FP32 Hadamard must not force a dtype mismatch against activations."""

    x = torch.randn(4, 256, dtype=dtype)
    for apply in (exllamav3_torch._apply_hadamard_right, exllamav3_torch._apply_hadamard_left):
        source = x if apply is exllamav3_torch._apply_hadamard_right else x.t().contiguous()
        actual = apply(source)
        assert actual.dtype == dtype
        hadamard = exllamav3_torch._hadamard_128("cpu", None).double()
        if apply is exllamav3_torch._apply_hadamard_right:
            expected = (source.double().view(source.shape[0], -1, 128) @ hadamard).view_as(source)
        else:
            expected = (hadamard @ source.double().view(-1, 128, source.shape[1])).view_as(source)
        # Pure dtype/rounding check (the forward test above covers accuracy
        # against the FP64 oracle): BF16's unit roundoff is ~7.8e-3, so allow
        # that much relative drift here and keep FP16 at the 2e-3 limit.
        rtol = 8e-3 if dtype is torch.bfloat16 else 2e-3
        torch.testing.assert_close(actual.double(), expected, rtol=rtol, atol=rtol)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_exllamav3_torch_forward_matches_oracle_with_hadamard_matmul(dtype):
    """Exercises the same Hadamard path task AUTO selects on ROCm (EXL3_TORCH)."""

    in_features, out_features = 384, 256
    generator = torch.Generator().manual_seed(17 if dtype is torch.float16 else 29)
    symbols = torch.randint(
        0,
        1 << 4,
        (in_features // 16, out_features // 16, 256),
        dtype=torch.int64,
        generator=generator,
    )
    module = _make_module(
        bits=4,
        seed=3,
        in_features=in_features,
        out_features=out_features,
        trellis=_pack_symbols(symbols, 4),
    )
    x = torch.randn(7, in_features, dtype=dtype, generator=generator)

    with torch.inference_mode():
        actual = module(x)

    expected = x.double() @ _independent_weight_oracle(symbols, 4, module.suh, module.svh) + module.bias.double()
    assert actual.dtype == dtype
    assert _relative_l2(actual, expected) <= 2e-3
    assert _relative_l2(actual, expected.to(dtype)) <= 2e-3


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_exllamav3_wide_activations_stay_finite_through_torch_inner(dtype):
    """End-to-end: BF16/FP32 inputs that overflow FP16 must round-trip finitely.

    ``ExllamaV3Linear.forward`` routes non-FP16 activations through
    ``ExllamaV3TorchLinear`` (#3731). The inner upcasts to FP32 for both the
    Hadamard reconstruction and the bias epilogue, so a value above the FP16
    maximum (65504) must stay finite and match the FP64 oracle.
    """

    in_features, out_features = 128, 128
    module = _make_module(size=128, in_features=in_features, out_features=out_features)
    # 1e10 and 1e-10 straddle FP16's representable range in both directions;
    # a naive FP16 round-trip would turn the first into inf and the second to 0.
    x = torch.tensor(
        [[1e10, 1e-10] + [0.5] * (in_features - 2)], dtype=dtype
    )

    with torch.inference_mode():
        actual = module(x)

    assert actual.dtype == dtype
    assert torch.isfinite(actual).all()

    expected = _oracle(module, x)
    assert _relative_l2(actual, expected) <= 2e-3


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_exllamav3_torch_autocast_keeps_fp32_hadamard_and_projection(dtype):
    """CPU FP16 autocast must not narrow the portable Hadamard/projection (#5837).

    A constant activation tile concentrates the linear weight at the DC entries
    of the two normalized 128-point Hadamards. The packed codes decode to
    ``2**-10`` at every output, so the first output of each 128-column block is
    ``4 * 6000 * 128 * 1.84375 * 2**-10`` and every other output is zero.
    Autocast previously rounded the Hadamard output to FP16 before the
    projection, overflowing every output to ``inf``.
    """

    in_features, out_features = 512, 256
    layer = exllamav3_torch.ExllamaV3TorchLinear(
        in_features=in_features,
        out_features=out_features,
        name="autocast_probe",
        tensors={
            "trellis": torch.zeros((in_features // 16, out_features // 16, 64), dtype=torch.int16),
            "suh": torch.ones(in_features, dtype=torch.float16),
            "svh": torch.full((out_features,), 2**-10, dtype=torch.float16),
            "mcg": torch.tensor(0xCBAC1FED - 2**32, dtype=torch.int32),
        },
    ).eval()
    x = torch.full((1, in_features), 6000.0, dtype=dtype)

    expected = torch.zeros(1, out_features, dtype=dtype)
    expected[:, ::128] = 4 * 6000.0 * (128 * 1.84375 * 2**-10)

    # The eager FP32 path is the oracle for this fixture.
    torch.testing.assert_close(layer(x), expected, rtol=2e-6, atol=2e-3)

    with torch.autocast("cpu", dtype=torch.float16):
        actual = layer(x)
        # Leaving the module must restore the caller's autocast state.
        assert torch.is_autocast_enabled("cpu")

    assert actual.dtype == dtype
    assert torch.isfinite(actual).all()
    torch.testing.assert_close(actual, expected, rtol=2e-6, atol=2e-3)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA device required")
@pytest.mark.parametrize("bits", [1, 2, 3, 5, 8])
def test_exllamav3_torch_unpack_indices_window_scratch_is_bounded(bits):
    """The state-window unpack must not materialize a whole ``warmup+1`` plane."""
    device = torch.device("cuda:0")
    tiles_k, tiles_n = 256, 32
    in_features, out_features = tiles_k * 16, tiles_n * 16
    generator = torch.Generator().manual_seed(1705 + bits)
    symbols = torch.randint(
        0, 1 << bits, (tiles_k, tiles_n, 256), dtype=torch.int64, generator=generator
    )
    module = _make_module(
        bits=bits,
        trellis=_pack_symbols(symbols, bits),
        in_features=in_features,
        out_features=out_features,
    ).to(device)
    expected = _encode_symbols(symbols, bits)

    torch.cuda.synchronize(device)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    baseline = torch.cuda.memory_allocated(device)
    actual = module._unpack_indices(0, tiles_n)
    torch.cuda.synchronize(device)
    peak = (torch.cuda.max_memory_allocated(device) - baseline) / 2**20

    assert torch.equal(actual.cpu(), expected)
    assert peak <= 140.0, (
        f"bits={bits}: unpack window scratch peaked at {peak:.1f} MiB; "
        "the bounded window chunks must stay under 140 MiB"
    )


_R4NX_MULTIPLIER = 0xBC707477
_Q4NX_MULTIPLIER = 0x83DCD12D


def _make_codebook_module(
    codebook: str,
    *,
    dim: int,
    out_features: int | None = None,
    device: torch.device | str = "cpu",
) -> exllamav3_torch.ExllamaV3TorchLinear:
    out_features = dim if out_features is None else out_features
    stored_outputs = ((out_features + 127) // 128) * 128
    generator = torch.Generator().manual_seed(731)
    words = 64 if codebook == "r4nx" else 56
    trellis = torch.randint(
        0,
        65536,
        (dim // 16, stored_outputs // 16, words),
        dtype=torch.int32,
        generator=generator,
    ).to(torch.int16)
    tensors = {
        "trellis": trellis,
        "suh": (torch.rand(dim, generator=generator) * 0.02 + 0.001).half(),
        "svh": (torch.rand(stored_outputs, generator=generator) * 0.02 + 0.001).half(),
        "bias": (torch.randn(out_features, generator=generator) * 0.01).half(),
    }
    marker = _R4NX_MULTIPLIER if codebook == "r4nx" else _Q4NX_MULTIPLIER
    tensors[codebook] = torch.tensor(marker - (1 << 32), dtype=torch.int32)
    return exllamav3_torch.ExllamaV3TorchLinear.from_tensors(
        in_features=dim,
        out_features=out_features,
        name=f"fallback_{codebook}",
        tensors=tensors,
    ).to(device).eval()


def _full_plane_reference(
    module: exllamav3_torch.ExllamaV3TorchLinear, x: torch.Tensor
) -> torch.Tensor:
    """Pre-change full-plane forward kept as the arithmetic reference."""
    out_shape = x.shape[:-1] + (module.out_features,)
    x_2d = x.reshape(-1, module.in_features).to(torch.float32)
    rows = x_2d.shape[0]
    if rows == 0:
        return x.new_empty(out_shape)
    suh = module.suh.to(torch.float32)
    svh = module.svh.to(torch.float32)
    x_work = exllamav3_torch._apply_hadamard_right(x_2d * suh)
    y = torch.empty((rows, module.out_features), dtype=torch.float32, device=x.device)
    tiles_n = module.trellis.shape[1]
    for start in range(0, tiles_n, exllamav3_torch._EXL3_OUTPUT_TILES_PER_CHUNK):
        end = min(start + exllamav3_torch._EXL3_OUTPUT_TILES_PER_CHUNK, tiles_n)
        out_start, out_end = start * 16, end * 16
        chunk = module._decode_inner_weight(start, end).to(torch.float32)
        y_chunk = exllamav3_torch._apply_hadamard_right(x_work @ chunk)
        y_chunk *= svh[out_start:out_end]
        logical_end = min(out_end, module.out_features)
        y[:, out_start:logical_end] = y_chunk[:, : logical_end - out_start]
    bias = getattr(module, "bias", None)
    if bias is not None:
        y = y + bias.to(torch.float32)
    return y.view(*x.shape[:-1], module.out_features).to(x.dtype)


def _cpu_peak_mib(fn, tmp_path) -> float:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)
        with profile(
            activities=[ProfilerActivity.CPU],
            profile_memory=True,
            record_shapes=True,
            with_stack=True,
        ) as prof:
            fn()
        prof.export_memory_timeline(str(tmp_path / "exl3_forward_mem.json"), device="cpu")
        _, sizes = prof.mem_tl._coalesce_timeline("cpu")
    totals = [sum(row) for row in sizes]
    return (max(totals) - totals[0]) / 2**20


def _cuda_peak_mib(fn) -> float:
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    baseline = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    out = fn()
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated()
    del out
    return (peak - baseline) / 2**20


@pytest.mark.parametrize("codebook", ["r4nx", "q4nx"])
@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("rows", [0, 1, 17, 129])
def test_exllamav3_torch_bounded_forward_matches_full_plane_reference(
    codebook, device, rows, monkeypatch
):
    """The bounded forward must be bitwise equal to the full-plane expression."""
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    monkeypatch.setattr(exllamav3_torch, "_cpu_bf16x3_support", lambda: False)
    module = _make_codebook_module(codebook, dim=256, device=device)
    generator = torch.Generator().manual_seed(2200 + rows)
    x = torch.randn(rows, 256, dtype=torch.float16, generator=generator).to(device)
    with torch.inference_mode():
        actual = module(x)
        expected = _full_plane_reference(module, x)
    assert torch.equal(actual.view(torch.int16), expected.view(torch.int16))

    # A non-contiguous leading layout keeps the same arithmetic.
    if rows:
        base = torch.randn(2, rows, 256, dtype=torch.float16, generator=generator).to(device)
        strided = base.transpose(0, 1)
        with torch.inference_mode():
            actual = module(strided)
            expected = _full_plane_reference(module, strided)
        assert torch.equal(actual.view(torch.int16), expected.view(torch.int16))


@pytest.mark.parametrize("codebook", ["r4nx", "q4nx"])
@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize(
    ("dim", "out_features", "rows"),
    [(640, 600, 3), (1024, 1024, 2)],
)
def test_exllamav3_torch_bounded_forward_handles_output_tiles(
    codebook, device, dim, out_features, rows, monkeypatch
):
    """Multi-chunk output tiles and 128-channel padding stay bit-identical."""
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    monkeypatch.setattr(exllamav3_torch, "_cpu_bf16x3_support", lambda: False)
    module = _make_codebook_module(
        codebook, dim=dim, out_features=out_features, device=device
    )
    generator = torch.Generator().manual_seed(3300 + rows)
    x = torch.randn(rows, dim, dtype=torch.float16, generator=generator).to(device)
    with torch.inference_mode():
        actual = module(x)
        expected = _full_plane_reference(module, x)
    assert actual.shape == (rows, out_features)
    assert torch.equal(actual.view(torch.int16), expected.view(torch.int16))


def test_exllamav3_torch_forward_preserves_gradients():
    """The autograd fallback still propagates activation gradients."""
    module = _make_codebook_module("q4nx", dim=256)
    x = torch.randn(3, 256, dtype=torch.float32, requires_grad=True)
    out = module(x)
    assert out.requires_grad
    out.sum().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()
    assert x.grad.abs().sum() > 0


def test_exllamav3_torch_forward_cpu_scratch_is_bounded(tmp_path):
    """The CPU fallback bounds its activation planes for a wide prefill."""
    module = _make_codebook_module("q4nx", dim=2048)
    x = torch.randn(512, 2048, dtype=torch.float16)
    with torch.inference_mode():
        peak = _cpu_peak_mib(lambda: module(x), tmp_path)
    assert peak <= 33.0, (
        f"CPU EXL3 Torch fallback peaked at {peak:.1f} MiB; "
        "the bounded forward must stay under 33 MiB"
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA device required")
@pytest.mark.parametrize(
    ("codebook", "rows", "bound"),
    [
        ("r4nx", 512, 58.0),
        ("r4nx", 2048, 112.0),
        ("q4nx", 512, 68.0),
        ("q4nx", 2048, 128.0),
    ],
)
def test_exllamav3_torch_forward_cuda_scratch_is_bounded(codebook, rows, bound):
    """CUDA prefill must not materialize full-batch activation/output planes."""
    module = _make_codebook_module(codebook, dim=4096, device="cuda")
    x = (torch.randn(rows, 4096, device="cuda") * 0.1).half()
    with torch.inference_mode():
        for _ in range(2):
            module(x)
        torch.cuda.synchronize()
        peak = _cuda_peak_mib(lambda: module(x))
    assert peak < bound, (
        f"{codebook} rows={rows}: forward peaked at {peak:.1f} MiB; "
        f"bound is {bound:.1f} MiB"
    )
