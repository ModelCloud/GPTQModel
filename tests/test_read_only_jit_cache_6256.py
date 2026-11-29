# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import errno
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

from gptqmodel.utils import cpp as cpp_module
from gptqmodel.utils import machete as machete_module
from gptqmodel.utils import marlin as marlin_module


def _make_loader(tmp_path: Path, **overrides) -> cpp_module.TorchOpsJitExtension:
    params = {
        "name": "unit_test_ops",
        "namespace": "unit_test_ns",
        "required_ops": ("kernel",),
        "sources": ["unit_test.cpp"],
        "build_root_env": "UNIT_TEST_BUILD_ROOT",
        "default_build_root": lambda: tmp_path / "jit_build",
        "display_name": "Unit Test Kernel",
        "requires_cuda": False,
    }
    params.update(overrides)
    return cpp_module.TorchOpsJitExtension(**params)


def _fail_creating(path: Path):
    """Raise the error a read-only filesystem returns for `O_CREAT`."""

    raise OSError(errno.EROFS, os.strerror(errno.EROFS), str(path))


@pytest.mark.skipif(cpp_module.fcntl is None, reason="requires fcntl-based cross-process locking")
def test_populated_read_only_jit_cache_loads_without_creating_a_lock(monkeypatch, tmp_path):
    loader = _make_loader(tmp_path)
    build_root = loader.build_root()
    build_root.mkdir(parents=True)
    cached_library = build_root / f"{loader.binary_names[0]}.so"
    cached_library.write_bytes(b"cached")
    lock_path = loader._cross_process_lock_path()

    create_attempts: list[Path] = []
    real_open = os.open

    def read_only_open(path, flags, *args, **kwargs):
        if flags & os.O_CREAT:
            create_attempts.append(Path(path))
            _fail_creating(Path(path))
        return real_open(path, flags, *args, **kwargs)

    state = {"loaded": False}
    load_library_calls: list[Path] = []

    def fake_load_library(path: str):
        load_library_calls.append(Path(path))
        state["loaded"] = True

    monkeypatch.setattr(cpp_module.os, "open", read_only_open)
    monkeypatch.setattr(cpp_module.torch.ops, "load_library", fake_load_library)
    monkeypatch.setattr(loader, "_ops_available", lambda: state["loaded"])

    assert loader.load() is True
    assert load_library_calls == [cached_library]
    assert create_attempts == []
    assert not lock_path.exists()
    assert loader.last_error_message() == ""


@pytest.mark.skipif(cpp_module.fcntl is None, reason="requires fcntl-based cross-process locking")
def test_empty_read_only_jit_cache_reports_the_path_and_remedy(monkeypatch, tmp_path):
    loader = _make_loader(tmp_path)
    lock_path = loader._cross_process_lock_path()
    create_attempts: list[Path] = []
    real_open = os.open

    def read_only_open(path, flags, *args, **kwargs):
        if flags & os.O_CREAT:
            create_attempts.append(Path(path))
            _fail_creating(Path(path))
        return real_open(path, flags, *args, **kwargs)

    monkeypatch.setattr(cpp_module.os, "open", read_only_open)

    assert loader.load() is False
    message = loader.last_error_message()
    assert str(loader.base_build_root()) in message
    assert str(lock_path) in message
    assert "GPTQMODEL_TORCH_EXTENSIONS_DIR" in message
    assert "Pre-build" in message
    assert create_attempts == [lock_path]
    assert not lock_path.exists()


def test_current_marlin_generated_sources_skip_the_generation_lock(monkeypatch, tmp_path):
    cache_root = tmp_path / "cache"
    monkeypatch.setenv("GPTQMODEL_CACHE_DIR", str(cache_root))
    monkeypatch.delenv("XDG_CACHE_HOME", raising=False)

    fingerprint = "test-fingerprint"
    generated_dir = marlin_module._marlin_generated_dir(fingerprint)
    generated_dir.mkdir(parents=True)
    (generated_dir / "kernel_fp16_ku4.cu").write_text("// current\n", encoding="utf-8")
    lock_path = cache_root / "locks" / "marlin-generated.lock"

    generator_calls: list[dict] = []

    def fake_run(generator, source_root, output_dir=None, *, check=False):
        generator_calls.append({"output_dir": output_dir, "check": check})
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(marlin_module, "_marlin_generation_fingerprint", lambda generator: fingerprint)
    monkeypatch.setattr(marlin_module, "_run_marlin_generator", fake_run)

    real_open = os.open

    def read_only_open(path, flags, *args, **kwargs):
        if Path(path) == lock_path and flags & os.O_CREAT:
            _fail_creating(Path(path))
        return real_open(path, flags, *args, **kwargs)

    monkeypatch.setattr(marlin_module.os, "open", read_only_open)

    assert marlin_module._ensure_generated_marlin_kernels() == generated_dir
    assert generator_calls == [{"output_dir": generated_dir, "check": True}]
    assert not lock_path.exists()


@pytest.mark.skipif(cpp_module.fcntl is None, reason="requires fcntl-based cross-process locking")
def test_read_only_marlin_generation_cache_reports_the_path_and_remedy(monkeypatch, tmp_path):
    cache_root = tmp_path / "cache"
    monkeypatch.setenv("GPTQMODEL_CACHE_DIR", str(cache_root))
    monkeypatch.delenv("XDG_CACHE_HOME", raising=False)

    fingerprint = "test-fingerprint"
    lock_path = cache_root / "locks" / "marlin-generated.lock"

    monkeypatch.setattr(marlin_module, "_marlin_generation_fingerprint", lambda generator: fingerprint)
    monkeypatch.setattr(
        marlin_module,
        "_run_marlin_generator",
        lambda *args, **kwargs: SimpleNamespace(returncode=1, stdout="", stderr="stale"),
    )

    real_open = os.open

    def read_only_open(path, flags, *args, **kwargs):
        if Path(path) == lock_path and flags & os.O_CREAT:
            _fail_creating(Path(path))
        return real_open(path, flags, *args, **kwargs)

    monkeypatch.setattr(marlin_module.os, "open", read_only_open)

    with pytest.raises(RuntimeError) as excinfo:
        marlin_module._ensure_generated_marlin_kernels()

    assert isinstance(excinfo.value, cpp_module.JitCacheWriteError)
    message = str(excinfo.value)
    assert str(cache_root) in message
    assert str(lock_path) in message
    assert "GPTQMODEL_CACHE_DIR" in message
    assert "writable" in message
    assert not lock_path.exists()


def test_current_machete_generated_sources_skip_the_generation_lock(monkeypatch, tmp_path):
    generated_dir = tmp_path / "generated"
    generated_dir.mkdir()
    generated_source = generated_dir / "machete_kernel.cu"
    generated_source.write_text("// current\n", encoding="utf-8")
    cutlass_root = tmp_path / "cutlass"
    cutlass_root.mkdir()

    monkeypatch.setattr(machete_module, "_ensure_cutlass_source", lambda: cutlass_root)
    monkeypatch.setattr(machete_module, "_machete_generation_signature", lambda root: "signature")
    monkeypatch.setattr(
        machete_module,
        "_machete_generated_dir",
        lambda fingerprint=None: generated_dir,
    )
    monkeypatch.setattr(
        machete_module,
        "_generated_machete_sources_current",
        lambda root, directory: True,
    )

    def unexpected_lock(name):
        raise AssertionError("generation lock must not be taken when generated sources are current")

    monkeypatch.setattr(machete_module, "_acquire_machete_cache_lock", unexpected_lock)

    assert machete_module._ensure_generated_machete_sources() == [generated_source]


def test_cached_cutlass_checkout_skips_the_download_lock(monkeypatch, tmp_path):
    cached_checkout = tmp_path / "cutlass-cache"
    cached_checkout.mkdir()

    monkeypatch.delenv("GPTQMODEL_CUTLASS_DIR", raising=False)
    monkeypatch.setattr(machete_module, "_repo_local_cutlass_root", lambda: tmp_path / "missing")
    monkeypatch.setattr(machete_module, "_cutlass_cache_dir", lambda: cached_checkout)
    monkeypatch.setattr(machete_module, "_validate_cutlass_checkout", lambda path, **kwargs: None)

    def unexpected_lock(name):
        raise AssertionError("download lock must not be taken when the CUTLASS cache is current")

    monkeypatch.setattr(machete_module, "_acquire_machete_cache_lock", unexpected_lock)

    assert machete_module._ensure_cutlass_source() == cached_checkout.resolve()
