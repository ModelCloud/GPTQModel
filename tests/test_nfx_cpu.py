# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""NF28 (FP32) and NF57 (FP64) CPU AVX-512 decode and inference tests."""

from __future__ import annotations

import os
import subprocess
import sys

import numpy as np
import pytest


torch = pytest.importorskip("torch")

from gptqmodel_nfx import cpu, nf28, nf57  # noqa: E402


def _bits(t: torch.Tensor) -> np.ndarray:
    dtype = np.uint32 if t.dtype == torch.float32 else np.uint64
    return t.detach().cpu().numpy().view(dtype)


def _require() -> None:
    if not cpu.available():
        pytest.skip("CPU extension toolchain is unavailable")


def _layer(weight: torch.Tensor, bias: torch.Tensor | None = None, **kwargs) -> cpu.NfxCpuLinear:
    _require()
    return cpu.NfxCpuLinear.from_weight(weight, bias, **kwargs)


def test_available_reports_toolchain():
    _require()
    assert cpu.available()
    assert cpu.load() is not None


def test_fresh_cpu_worker_uses_published_binary():
    _require()
    cpu.load()
    script = (
        "import sys\n"
        "from gptqmodel_nfx import cpu\n"
        "cpu.load()\n"
        "assert 'torch.utils.cpp_extension' not in sys.modules\n"
    )
    subprocess.run([sys.executable, "-c", script], check=True)


def test_cpu_cache_respects_directory_and_compiler_flags(tmp_path, monkeypatch):
    monkeypatch.setenv("TORCH_EXTENSIONS_DIR", str(tmp_path))
    directory = cpu._cache_directory()
    assert tmp_path in directory.parents
    monkeypatch.setenv("CXXFLAGS", "-march=native")
    assert cpu._cache_directory() != directory


def test_toolchain_reason_requires_ninja_for_cold_build(tmp_path, monkeypatch):
    """A compiler alone cannot build: the first load also needs Ninja (#7826)."""

    monkeypatch.setenv("TORCH_EXTENSIONS_DIR", str(tmp_path / "cache"))
    monkeypatch.setattr(
        cpu.shutil, "which",
        lambda name: "/usr/bin/c++" if name in ("c++", "g++") else None,
    )
    monkeypatch.setattr(cpu, "_find_ninja", lambda: None)
    reason = cpu._toolchain_reason()
    assert reason is not None
    assert "Ninja" in reason


def test_toolchain_reason_accepts_published_binary_without_tools(tmp_path, monkeypatch):
    """A warm cache loads without a compiler or Ninja (#7826)."""

    monkeypatch.setenv("TORCH_EXTENSIONS_DIR", str(tmp_path / "cache"))
    monkeypatch.setattr(cpu.shutil, "which", lambda name: None)
    monkeypatch.setattr(cpu, "_find_ninja", lambda: None)
    directory = cpu._published_directory()
    directory.mkdir(parents=True, exist_ok=True)
    suffix = ".pyd" if os.name == "nt" else ".so"
    (directory / ("gptqmodel_nfx_cpu" + suffix)).write_bytes(b"")
    assert cpu._toolchain_reason() is None


def test_warm_cache_loads_without_compiler(tmp_path, monkeypatch):
    """A binary published with a toolchain stays loadable after it disappears (#7885)."""

    _require()
    monkeypatch.setenv("TORCH_EXTENSIONS_DIR", str(tmp_path / "cache"))
    monkeypatch.delenv("CXX", raising=False)
    monkeypatch.setattr(cpu, "_loader", cpu._ExtensionLoader())
    assert cpu.load() is not None
    artifact = cpu._published_artifact()
    assert artifact is not None and artifact.is_file()

    # A fresh worker on the same cache has neither a compiler nor Ninja.
    monkeypatch.setattr(cpu.shutil, "which", lambda name: None)
    monkeypatch.setattr(cpu, "_find_ninja", lambda: None)
    monkeypatch.setattr(
        cpu, "_build",
        lambda *args, **kwargs: pytest.fail("warm cache attempted a rebuild"),
    )
    monkeypatch.setattr(cpu, "_loader", cpu._ExtensionLoader())

    assert cpu.available(), cpu.last_error()
    assert cpu.load() is not None


def test_find_ninja_resolves_environment_executable(tmp_path, monkeypatch):
    """Ninja installed beside Python is usable even when absent from PATH (#7826)."""

    scripts = tmp_path / "bin"
    scripts.mkdir()
    executable = scripts / ("ninja.exe" if os.name == "nt" else "ninja")
    executable.write_text("")
    monkeypatch.setattr(cpu.shutil, "which", lambda name: None)
    monkeypatch.setattr(
        cpu.sysconfig, "get_path",
        lambda name: str(scripts) if name == "scripts" else None,
    )
    monkeypatch.setattr(cpu.sys, "executable", str(tmp_path / "python"))
    assert cpu._find_ninja() == str(executable)


@pytest.mark.parametrize("build_fails", [False, True])
def test_build_restores_path_after_ninja_discovery(tmp_path, monkeypatch, build_fails):
    """The Ninja fallback must not leak its PATH override to the host (#7896)."""

    import torch.utils.cpp_extension

    scripts = tmp_path / "bin"
    scripts.mkdir()
    executable = scripts / ("ninja.exe" if os.name == "nt" else "ninja")
    executable.write_text("")
    original_path = os.environ.get("PATH")
    monkeypatch.setattr(cpu, "_find_ninja", lambda: str(executable))
    monkeypatch.setattr(cpu.shutil, "which", lambda name: None)

    seen = {}

    def fake_load(**kwargs):
        seen["path"] = os.environ.get("PATH")
        if build_fails:
            raise RuntimeError("build failed")
        return object()

    monkeypatch.setattr(torch.utils.cpp_extension, "load", fake_load)

    if build_fails:
        with pytest.raises(RuntimeError, match="build failed"):
            cpu._build("gptqmodel_nfx_cpu", True, tmp_path / "build")
    else:
        assert cpu._build("gptqmodel_nfx_cpu", True, tmp_path / "build") is not None

    assert seen["path"] == str(scripts) + os.pathsep + (original_path or "")
    assert os.environ.get("PATH") == original_path
    # Launch the child with an explicit interpreter instead of resolving
    # ``python`` through the inherited PATH the build just touched.
    child = subprocess.run(
        [sys.executable, "-c", "import os; print(os.environ.get('PATH', ''))"],
        capture_output=True, text=True, check=True,
    )
    assert child.stdout.strip() == (original_path or "")


def test_nf28_decode_random_is_bit_exact():
    torch.manual_seed(0)
    weight = torch.randn(16, 64, dtype=torch.float32)
    decoded = _layer(weight).decode()
    assert decoded.dtype == torch.float32
    assert np.array_equal(_bits(decoded), _bits(weight))


def test_nf57_decode_random_is_bit_exact():
    torch.manual_seed(1)
    weight = torch.randn(16, 64, dtype=torch.float64)
    decoded = _layer(weight).decode()
    assert decoded.dtype == torch.float64
    assert np.array_equal(_bits(decoded), _bits(weight))


def _adversarial28() -> torch.Tensor:
    patterns = [
        0x00000000,  # +0
        0x80000000,  # -0
        0x00000001,  # smallest subnormal
        0x007FFFFF,  # largest subnormal
        0x7F800000,  # +Inf
        0xFF800000,  # -Inf
        0x7FC00001,  # quiet NaN payload
        0x7FFFFFFF,  # NaN payload
        0xFFC00000,  # negative NaN
        0xFFFFFFFF,  # all ones
        0x00800000,  # smallest normal
        0x7F7FFFFF,  # max finite
        0x3F800000,  # 1.0
        0xBF800000,  # -1.0
    ]
    # A group spanning 2**-100 .. 2**100 cannot fit the 4-bit delta window and
    # must escape to the side table.
    span = [0x2E800000, 0x72800000] + patterns[:6]
    rows = [patterns[:8], patterns[8:] + patterns[:2], span]
    flat = [value for row in rows for value in row]
    return torch.from_numpy(np.array(flat, dtype=np.uint32)).view(torch.float32).reshape(len(rows), 8)


def _adversarial57() -> torch.Tensor:
    patterns = [
        0x0000000000000000,  # +0
        0x8000000000000000,  # -0
        0x0000000000000001,  # smallest subnormal
        0x000FFFFFFFFFFFFF,  # largest subnormal
        0x7FF0000000000000,  # +Inf
        0xFFF0000000000000,  # -Inf
        0x7FF8000000000001,  # quiet NaN payload
        0x7FFFFFFFFFFFFFFF,  # NaN payload
        0xFFF8000000000000,  # negative NaN
        0xFFFFFFFFFFFFFFFF,  # all ones
        0x0010000000000000,  # smallest normal
        0x7FEFFFFFFFFFFFFF,  # max finite
        0x3FF0000000000000,  # 1.0
        0xBFF0000000000000,  # -1.0
    ]
    span = [0x3F00000000000000, 0x4F00000000000000] + patterns[:6]
    rows = [patterns[:8], patterns[8:] + patterns[:2], span]
    flat = [value for row in rows for value in row]
    return torch.from_numpy(np.array(flat, dtype=np.uint64)).view(torch.float64).reshape(len(rows), 8)


def test_nf28_decode_adversarial_is_bit_exact():
    weight = _adversarial28()
    packed, escapes, exp_base = nf28.encode(weight)
    assert escapes.numel() > 0, "adversarial group should force an escape"
    decoded = _layer(weight).decode()
    assert np.array_equal(_bits(decoded), _bits(weight))


def test_nf57_decode_adversarial_is_bit_exact():
    weight = _adversarial57()
    packed, escapes, exp_base = nf57.encode(weight)
    assert escapes.numel() > 0, "adversarial group should force an escape"
    decoded = _layer(weight).decode()
    assert np.array_equal(_bits(decoded), _bits(weight))


def test_nf28_linear_matches_dense():
    torch.manual_seed(2)
    weight = torch.randn(32, 64, dtype=torch.float32)
    bias = torch.randn(32, dtype=torch.float32)
    x = torch.randn(5, 64, dtype=torch.float32)
    layer = _layer(weight, bias)
    out = layer(x)
    ref = x @ weight.T + bias
    assert out.dtype == torch.float32
    assert torch.allclose(out, ref, rtol=1e-5, atol=1e-5)


def test_nf57_linear_matches_dense():
    torch.manual_seed(3)
    weight = torch.randn(32, 64, dtype=torch.float64)
    bias = torch.randn(32, dtype=torch.float64)
    x = torch.randn(5, 64, dtype=torch.float64)
    layer = _layer(weight, bias)
    out = layer(x)
    ref = x @ weight.T + bias
    assert out.dtype == torch.float64
    assert torch.allclose(out, ref, rtol=1e-12, atol=1e-12)


def test_nf28_linear_matches_reference_codec():
    torch.manual_seed(4)
    weight = torch.randn(16, 32, dtype=torch.float32)
    bias = torch.randn(16, dtype=torch.float32)
    x = torch.randn(3, 32, dtype=torch.float32)
    packed, escapes, exp_base = nf28.encode(weight)
    out = _layer(weight, bias)(x)
    ref = nf28.linear(x, packed, escapes, exp_base, bias=bias)
    assert torch.allclose(out, ref, rtol=1e-5, atol=1e-5)


def test_nf57_linear_matches_reference_codec():
    torch.manual_seed(5)
    weight = torch.randn(16, 32, dtype=torch.float64)
    bias = torch.randn(16, dtype=torch.float64)
    x = torch.randn(3, 32, dtype=torch.float64)
    packed, escapes, exp_base = nf57.encode(weight)
    out = _layer(weight, bias)(x)
    ref = nf57.linear(x, packed, escapes, exp_base, bias=bias)
    assert torch.allclose(out, ref, rtol=1e-12, atol=1e-12)


def test_linear_handles_partial_tile_and_mtile_variants():
    torch.manual_seed(6)
    weight = torch.randn(24, 48, dtype=torch.float32)
    bias = torch.randn(24, dtype=torch.float32)
    x = torch.randn(13, 48, dtype=torch.float32)  # not a multiple of the tile
    ref = x @ weight.T + bias
    for mtile in (1, 2, 4, 8, 16, 32):
        out = _layer(weight, bias, mtile=mtile)(x)
        assert torch.allclose(out, ref, rtol=1e-5, atol=1e-5), f"mtile={mtile}"


def test_scalar_fallback_matches_avx512():
    torch.manual_seed(7)
    weight = torch.randn(8, 32, dtype=torch.float64)
    bias = torch.randn(8, dtype=torch.float64)
    x = torch.randn(4, 32, dtype=torch.float64)

    layer = _layer(weight, bias)
    fast = layer.decode()
    fast_out = layer(x)

    layer.force_scalar = True
    slow = layer.decode()
    slow_out = layer(x)

    assert np.array_equal(_bits(fast), _bits(slow))
    assert torch.allclose(fast_out, slow_out, rtol=1e-12, atol=1e-12)
    assert torch.allclose(slow_out, x @ weight.T + bias, rtol=1e-12, atol=1e-12)


def test_scalar_fallback_nf28():
    torch.manual_seed(8)
    weight = torch.randn(4, 24, dtype=torch.float32)
    bias = torch.randn(4, dtype=torch.float32)
    x = torch.randn(3, 24, dtype=torch.float32)

    layer = _layer(weight, bias)
    fast = layer.decode()
    layer.force_scalar = True
    slow = layer.decode()
    assert np.array_equal(_bits(fast), _bits(slow))
    assert torch.allclose(layer(x), x @ weight.T + bias, rtol=1e-5, atol=1e-5)


def test_bias_free_forward_reuses_one_zero_operand():
    from torch.profiler import ProfilerActivity, profile

    torch.manual_seed(9)
    weight = torch.randn(4, 24, dtype=torch.float32)
    x = torch.randn(3, 24, dtype=torch.float32)
    layer = _layer(weight)

    with profile(activities=[ProfilerActivity.CPU]) as prof:
        output = layer(x)

    zeros = [event.key for event in prof.key_averages() if "zero" in event.key.lower()]
    assert zeros == []
    explicit = cpu.NfxCpuLinear(
        layer.packed, layer.escapes, layer.exp_base, 24, 4, torch.float32,
        torch.zeros(4, dtype=torch.float32),
    )
    assert torch.equal(output, explicit(x))
    assert "_zero_bias" not in layer.state_dict()


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_prefill_preserves_projection_dtype_and_hooks(dtype):
    weight = torch.randn(4, 24, dtype=dtype)
    x = torch.randn(2, 128, 24, dtype=dtype)
    layer = _layer(weight)
    outputs = []
    layer.register_forward_hook(lambda module, inputs, output: outputs.append(output))
    with torch.autocast("cpu", dtype=torch.bfloat16):
        result = layer(x)
    assert outputs[0] is result
    torch.testing.assert_close(result, torch.nn.functional.linear(x, weight))


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_invalid_native_buffers_raise(dtype):
    layer = _layer(torch.randn(2, 8, dtype=dtype))
    mod = cpu.load()
    decode = mod.decode28 if dtype == torch.float32 else mod.decode57_bits
    linear = mod.linear28 if dtype == torch.float32 else mod.linear57
    packed = layer.packed.clone()
    packed[0, :5] = 0
    packed[0, 5:9] = 255
    bias = torch.zeros(2, dtype=dtype)
    x = torch.zeros(3, 8, dtype=dtype)
    with pytest.raises(RuntimeError, match="escape index"):
        decode(packed, layer.escapes, layer.exp_base, 2, 8)
    with pytest.raises(RuntimeError, match="escape index"):
        linear(x, packed, layer.escapes, layer.exp_base, bias, 8)
    with pytest.raises(RuntimeError, match="contiguous"):
        linear(x.T.contiguous().T, layer.packed, layer.escapes, layer.exp_base, bias, 8)
    with pytest.raises(RuntimeError, match="bias"):
        linear(x, layer.packed, layer.escapes, layer.exp_base, bias[:, None], 8)
    with pytest.raises(RuntimeError, match="escape matrix"):
        decode(layer.packed, layer.escapes.reshape(-1), layer.exp_base, 2, 8)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_prefill_and_gemv_handle_panel_tails_and_mutated_escapes(dtype):
    generator = torch.Generator().manual_seed(7639)
    weight = torch.randn(67, 520, dtype=dtype, generator=generator)
    weight[-1, -8:] = torch.tensor([0, 1, -1, 2, -2, 3, -3, 0], dtype=dtype)
    bias = torch.randn(67, dtype=dtype, generator=generator)
    x = torch.randn(65, 520, dtype=dtype, generator=generator)
    layer = _layer(weight, bias)
    for rows in (1, 65):
        torch.testing.assert_close(layer(x[:rows]), torch.nn.functional.linear(x[:rows], weight, bias),
                                   atol=3e-5 if dtype == torch.float32 else 1e-12, rtol=1e-5)
    group_bytes = 28 if dtype == torch.float32 else 57
    layer.packed[-1, -group_bytes : -group_bytes + 5] = 0
    layer.packed[-1, -group_bytes + 5 : -group_bytes + 9] = 255
    for rows in (1, 65):
        with pytest.raises(RuntimeError, match="escape index"):
            layer(x[:rows])


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("use_bias", [False, True])
def test_cpu_from_state_dict_adopts_checkpoint(tmp_path, dtype, use_bias):
    weight = torch.randn(7, 24, dtype=dtype)
    weight[0, 0] = torch.inf
    bias = torch.randn(7, dtype=dtype) if use_bias else None
    original = _layer(weight, bias)
    checkpoint = tmp_path / "layer.pt"
    torch.save(original.state_dict(prefix="layer."), checkpoint)
    state = torch.load(checkpoint, weights_only=True, map_location="cpu")
    restored = cpu.NfxCpuLinear.from_state_dict(state, prefix="layer.")
    assert restored.packed is state["layer.packed"]
    assert restored.escapes is state["layer.escapes"]
    assert restored.bias is state.get("layer.bias")
    assert np.array_equal(_bits(restored.decode()), _bits(weight))
