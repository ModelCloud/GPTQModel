# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import os
import subprocess
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from gptqmodel.utils import cpp as cpp_module
from gptqmodel.utils import swordfish


class _FakeSpinner:
    """Capture spinner lifecycle so tests can assert compile-stage UX hooks."""

    def __init__(self, title: str):
        self.title = title
        self.closed = False

    def close(self):
        self.closed = True


class _FakeLogger:
    """Collect durable info logs and spinner titles without rendering output."""

    def __init__(self):
        self.info_messages: list[str] = []
        self.spinners: list[_FakeSpinner] = []

    def info(self, message: str):
        self.info_messages.append(message)

    def spinner(self, title: str = "", *, interval: float = 0.5, tail_length: int = 4):
        del interval, tail_length
        spinner = _FakeSpinner(title)
        self.spinners.append(spinner)
        return spinner


def _make_loader(tmp_path: Path, **overrides) -> cpp_module.TorchOpsJitExtension:
    """Construct a shared torch.ops loader with a disposable build root."""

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


def test_torch_ops_jit_extension_fingerprint_uses_python_abi_only_when_dependent(monkeypatch, tmp_path):
    source = tmp_path / "unit_test.cpp"
    source.write_text("PYBIND11_MODULE(unit_test, m) {}\n", encoding="utf-8")
    loader = _make_loader(tmp_path, sources=[str(source)])
    payloads = []
    real_sha256 = cpp_module.hashlib.sha256

    def capture_sha256(data=b""):
        payloads.append(data)
        return real_sha256(data)

    monkeypatch.setattr(cpp_module.hashlib, "sha256", capture_sha256)
    monkeypatch.setattr(cpp_module.sys, "version_info", SimpleNamespace(major=3, minor=12, micro=9))
    monkeypatch.setattr(
        cpp_module.sysconfig,
        "get_config_var",
        lambda name: "cpython-312-x86_64-linux-gnu" if name == "SOABI" else None,
    )

    first_fingerprint = loader._cache_fingerprint()
    first_payload = payloads[-1].decode()
    monkeypatch.setattr(cpp_module.sys, "version_info", SimpleNamespace(major=3, minor=13, micro=1))
    second_fingerprint = loader._cache_fingerprint()

    assert first_fingerprint == second_fingerprint
    assert "python_abi=cpython-312-x86_64-linux-gnu" in first_payload
    assert "python=3." not in first_payload


def test_torch_ops_jit_extension_agnostic_fingerprint_ignores_python_version(monkeypatch, tmp_path):
    source = tmp_path / "unit_test.cpp"
    source.write_text("int kernel() { return 1; }\n", encoding="utf-8")
    loader = _make_loader(tmp_path, sources=[str(source)])

    monkeypatch.setattr(cpp_module.sys, "version_info", SimpleNamespace(major=3, minor=12, micro=9))
    first_fingerprint = loader._cache_fingerprint()
    monkeypatch.setattr(cpp_module.sys, "version_info", SimpleNamespace(major=3, minor=13, micro=1))

    assert loader._cache_fingerprint() == first_fingerprint


def test_torch_ops_jit_extension_python_abi_falls_back_without_soabi(monkeypatch):
    monkeypatch.setattr(cpp_module.sysconfig, "get_config_var", lambda name: None)
    monkeypatch.setattr(cpp_module.sys, "version_info", SimpleNamespace(major=3, minor=13))
    monkeypatch.setattr(cpp_module.sys, "abiflags", "t")

    assert cpp_module._python_abi_tag() == "cpython-3.13t"


def test_torch_ops_jit_extension_python_abi_fallback_handles_missing_abiflags(monkeypatch):
    monkeypatch.setattr(cpp_module.sysconfig, "get_config_var", lambda name: None)
    monkeypatch.setattr(cpp_module.sys, "version_info", SimpleNamespace(major=3, minor=13))
    monkeypatch.delattr(cpp_module.sys, "abiflags", raising=False)

    assert cpp_module._python_abi_tag() == "cpython-3.13"


def test_torch_ops_jit_extension_detects_conservative_python_abi_markers(tmp_path):
    markers = (
        "#include <Python.h>\n",
        '#include "Python.h"\n',
        "#include <pybind11/pybind11.h>\n",
        '#include "pybind11/pybind11.h"\n',
        "#include <torch/extension.h>\n",
        '#include "torch/python.h"\n',
        "PyObject *object;\n",
        "PyErr_Clear();\n",
        "py::handle object;\n",
        'PYBIND11_TYPE_CASTER(int, _("int"));\n',
    )
    for index, marker in enumerate(markers):
        source = tmp_path / f"marker_{index}.cpp"
        source.write_text(marker, encoding="utf-8")
        loader = _make_loader(tmp_path, sources=[str(source)])

        assert loader._source_abi_flags([str(source)], []) == (True, False)


@pytest.mark.parametrize("header", ("c10/util/SmallVector.h", "caffe2/utils/TypeCast.h"))
def test_torch_ops_jit_extension_explicit_stable_abi_rejects_nonstable_headers(tmp_path, header):
    source = tmp_path / "unit_test.cpp"
    source.write_text(f"#include <{header}>\n", encoding="utf-8")
    loader = _make_loader(tmp_path, sources=[str(source)], torch_stable_abi_target=(2, 10))

    with pytest.raises(RuntimeError, match=header.replace("/", r"\/")):
        loader._cache_fingerprint()


def test_torch_ops_jit_extension_cpu_and_cuda_fingerprints_handle_wheel_switch(monkeypatch, tmp_path):
    source = tmp_path / "unit_test.cpp"
    source.write_text("int kernel() { return 1; }\n", encoding="utf-8")
    cpu_loader = _make_loader(tmp_path, sources=[str(source)])
    cuda_loader = _make_loader(tmp_path, sources=[str(source)], requires_cuda=True)

    monkeypatch.setattr(cpp_module.torch, "__version__", "2.8.0+cpu")
    cpu_fingerprint = cpu_loader._cache_fingerprint()
    cuda_fingerprint = cuda_loader._cache_fingerprint()
    for accelerator_tag in ("cu128", "rocm6.2", "xpu"):
        monkeypatch.setattr(cpp_module.torch, "__version__", f"2.8.0+{accelerator_tag}")
        assert cpu_loader._cache_fingerprint() == cpu_fingerprint
        assert cuda_loader._cache_fingerprint() != cuda_fingerprint

    monkeypatch.setattr(cpp_module.torch, "__version__", "2.8.0")
    plain_fingerprint = cpu_loader._cache_fingerprint()
    assert plain_fingerprint == cpu_fingerprint
    monkeypatch.setattr(cpp_module.torch, "__version__", "2.8.0+gitabc1234")
    assert cpu_loader._cache_fingerprint() != cpu_fingerprint


def test_torch_ops_jit_extension_fingerprint_includes_stable_abi_target(tmp_path):
    source = tmp_path / "unit_test.cpp"
    source.write_text(
        '#include <torch/csrc/stable/library.h>\nSTABLE_TORCH_LIBRARY(unit_test, m) {}\n',
        encoding="utf-8",
    )
    loader = _make_loader(tmp_path, sources=[str(source)], torch_stable_abi_target=(2, 10))
    first_fingerprint = loader._cache_fingerprint()
    target_211_loader = _make_loader(tmp_path, sources=[str(source)], torch_stable_abi_target=(2, 11))

    assert target_211_loader._cache_fingerprint() != first_fingerprint
    assert "-DTORCH_TARGET_VERSION=0x020A000000000000" in loader._resolved_extra_cflags()
    assert "-DTORCH_TARGET_VERSION=0x020A000000000000" in loader._resolved_extra_cuda_cflags()


def test_torch_ops_jit_extension_auto_detected_stable_sources_keep_torch_version(monkeypatch, tmp_path):
    source = tmp_path / "unit_test.cpp"
    source.write_text(
        '#include <torch/csrc/stable/library.h>\nSTABLE_TORCH_LIBRARY(unit_test, m) {}\n',
        encoding="utf-8",
    )
    loader = _make_loader(tmp_path, sources=[str(source)])
    monkeypatch.setattr(cpp_module.torch, "__version__", "2.8.0+cpu")
    first_fingerprint = loader._cache_fingerprint()
    monkeypatch.setattr(cpp_module.torch, "__version__", "2.13.0+cpu")

    assert loader._cache_fingerprint() != first_fingerprint


def test_torch_ops_jit_extension_stable_target_ignores_torch_version(monkeypatch, tmp_path):
    """An explicit stable target must reuse one artifact across torch releases."""

    source = tmp_path / "unit_test.cpp"
    source.write_text(
        '#include <torch/csrc/stable/library.h>\nSTABLE_TORCH_LIBRARY(unit_test, m) {}\n',
        encoding="utf-8",
    )
    loader = _make_loader(tmp_path, sources=[str(source)], torch_stable_abi_target=(2, 10))

    monkeypatch.setattr(cpp_module.torch, "__version__", "2.10.0+cu128")
    fingerprint = loader._cache_fingerprint()
    for version in ("2.11.0+cu128", "2.15.0.dev20260928+cu130"):
        monkeypatch.setattr(cpp_module.torch, "__version__", version)
        assert loader._cache_fingerprint() == fingerprint


def test_torch_ops_jit_extension_stable_target_rejects_older_torch(monkeypatch, tmp_path):
    loader = _make_loader(tmp_path, torch_stable_abi_target=(2, 10))
    monkeypatch.setattr(cpp_module.torch, "__version__", "2.9.0")
    prebuilt_calls = []

    def unexpected_prebuilt_load(_build_root):
        prebuilt_calls.append(True)
        raise AssertionError("stable ABI floor must prevent cache lookup")

    monkeypatch.setattr(loader, "_try_load_prebuilt_library", unexpected_prebuilt_load)

    assert loader.load() is False
    assert "requires torch >= 2.10" in loader.last_error_message()
    assert prebuilt_calls == []


def test_torch_ops_jit_extension_stable_target_rejects_unparseable_torch(monkeypatch, tmp_path):
    loader = _make_loader(tmp_path, torch_stable_abi_target=(2, 10))
    monkeypatch.setattr(cpp_module.torch, "__version__", "nightly")
    prebuilt_calls = []

    monkeypatch.setattr(loader, "_try_load_prebuilt_library", lambda _build_root: prebuilt_calls.append(True))

    assert loader.load() is False
    assert "cannot verify torch stable ABI requirement" in loader.last_error_message()
    assert prebuilt_calls == []


def test_torch_ops_jit_extension_resolves_angle_bracket_local_includes(tmp_path):
    source = tmp_path / "unit_test.cpp"
    include_root = tmp_path / "include"
    include_root.mkdir()
    wrapper = include_root / "wrapper.h"
    source.write_text(
        "#include <wrapper.h>\n#include <nonexistent_sys.h>\nint kernel() { return 1; }\n",
        encoding="utf-8",
    )
    wrapper.write_text("#include <Python.h>\n", encoding="utf-8")
    loader = _make_loader(tmp_path, sources=[str(source)], extra_include_paths=[str(include_root)])

    assert loader._source_abi_flags([str(source)], [str(include_root)]) == (True, False)
    first_fingerprint = loader._cache_fingerprint()
    first_payload = loader._source_cache_fingerprint_payload(str(source), [str(include_root)])
    assert not any("missing_include" in entry and "nonexistent_sys.h" in entry for entry in first_payload)

    wrapper.write_text("#include <c10/util/SmallVector.h>\n", encoding="utf-8")
    second_fingerprint = loader._cache_fingerprint()

    assert second_fingerprint != first_fingerprint
    stable_loader = _make_loader(
        tmp_path,
        sources=[str(source)],
        extra_include_paths=[str(include_root)],
        torch_stable_abi_target=(2, 10),
    )
    with pytest.raises(RuntimeError, match=r"c10/util/SmallVector\.h"):
        stable_loader._cache_fingerprint()


def test_swordfish_static_runtime_error_rejects_older_torch(monkeypatch):
    monkeypatch.setattr(swordfish, "IS_ROCM", False)
    monkeypatch.setattr(swordfish.torch, "__version__", "2.9.1+cpu")

    error = swordfish._swordfish_static_runtime_error()

    assert "requires torch >= 2.10" in error


def test_swordfish_static_runtime_error_rejects_unparseable_torch(monkeypatch):
    monkeypatch.setattr(swordfish, "IS_ROCM", False)
    monkeypatch.setattr(swordfish.torch, "__version__", "nightly")

    error = swordfish._swordfish_static_runtime_error()

    assert "cannot verify torch stable ABI requirement" in error


def test_torch_stable_abi_target_define_matches_libtorch_encoding():
    assert cpp_module.torch_stable_abi_target_define(2, 10) == "-DTORCH_TARGET_VERSION=0x020A000000000000"


def test_default_jit_cflags_allow_noopt(monkeypatch):
    """Guard the noopt path so callers can intentionally omit all `-O*` flags."""

    monkeypatch.delenv("GPTQMODEL_NVCC_COMPILE_LEVEL", raising=False)

    flags = cpp_module.default_jit_cflags(opt_level=None)

    assert any(flag.startswith("-std=c++") for flag in flags)
    assert not any(flag.startswith("-O") for flag in flags)


def test_default_jit_cuda_cflags_respect_o2_override(monkeypatch):
    """Guard the global override so kernels can be forced onto one explicit optimization level."""

    monkeypatch.setattr(cpp_module, "IS_ROCM", False)
    monkeypatch.setenv("GPTQMODEL_NVCC_COMPILE_LEVEL", "O2")

    flags = cpp_module.default_jit_cuda_cflags(
        opt_level="O3",
        include_nvcc_threads=True,
        include_ptxas_optimizations=True,
    )

    assert "-O2" in flags
    assert "-O3" not in flags
    assert "--optimize=2" in flags
    assert flags[flags.index("-Xptxas") + 1] == "-v,-O2,-dlcm=ca"


def test_default_jit_cuda_cflags_respect_noopt_override(monkeypatch):
    """Guard the noopt override so users can disable every emitted `-O*` flag when needed."""

    monkeypatch.setattr(cpp_module, "IS_ROCM", False)
    monkeypatch.setenv("GPTQMODEL_NVCC_COMPILE_LEVEL", "NONE")

    flags = cpp_module.default_jit_cuda_cflags(
        opt_level="O3",
        include_nvcc_threads=True,
        include_ptxas_optimizations=True,
    )

    assert not any(flag.startswith("-O") for flag in flags)
    assert not any(flag.startswith("--optimize=") for flag in flags)
    assert flags[flags.index("-Xptxas") + 1] == "-v,-dlcm=ca"


def test_default_jit_cuda_cflags_allow_quiet_ptxas(monkeypatch):
    """Guard per-kernel PTXAS verbosity overrides so AWQ can suppress giant compile logs."""

    monkeypatch.setattr(cpp_module, "IS_ROCM", False)
    monkeypatch.delenv("GPTQMODEL_NVCC_COMPILE_LEVEL", raising=False)

    flags = cpp_module.default_jit_cuda_cflags(
        include_ptxas_optimizations=True,
        include_ptxas_verbosity=False,
    )

    assert flags[flags.index("-Xptxas") + 1] == "-O3,-dlcm=ca"


def test_default_jit_cuda_cflags_use_hipcc_flags_on_rocm(monkeypatch):
    monkeypatch.setattr(cpp_module, "IS_ROCM", True)
    flags = cpp_module.default_jit_cuda_cflags(
        include_lineinfo=True,
        include_nvcc_threads=True,
        include_ptxas_optimizations=True,
        include_fatbin_compression=True,
    )

    assert "-O3" in flags
    assert "-gline-tables-only" in flags
    assert not any(flag.startswith(("--", "-Xptxas", "-lineinfo")) for flag in flags)
    assert cpp_module.jit_disable_fma_contraction_flag() == "-ffp-contract=off"


def test_rocm_sdk_devel_paths_are_compiler_and_linker_flags(monkeypatch, tmp_path):
    from torch.utils import cpp_extension

    core = tmp_path / "_rocm_sdk_core"
    include = tmp_path / "_rocm_sdk_devel" / "include"
    lib = tmp_path / "_rocm_sdk_devel" / "lib"
    (include / "thrust").mkdir(parents=True)
    lib.mkdir(parents=True)
    (include / "thrust" / "complex.h").touch()
    (lib / "libamdhip64.so").touch()
    monkeypatch.setattr(cpp_extension, "ROCM_HOME", str(core))
    monkeypatch.setattr(cpp_module, "IS_ROCM", True)
    monkeypatch.setattr(cpp_module, "_ROCM_DEFAULT_ROOT", tmp_path / "opt-rocm")
    for env_name in cpp_module._ROCM_TOOLKIT_ROOT_ENV_VARS:
        monkeypatch.delenv(env_name, raising=False)

    loader = _make_loader(
        tmp_path, requires_cuda=True, extra_cflags=["-O2"], extra_ldflags=["-lm"]
    )
    assert loader._resolved_extra_cflags() == ["-O2", f"-I{include}"]
    assert loader._resolved_extra_ldflags() == ["-lm", f"-L{lib}"]
    assert str(include) not in loader._resolved_extra_include_paths()


def _make_rocm_sdk_root(root: Path) -> None:
    """Create the headers, unversioned library and device bitcode of a full SDK."""

    include = root / "include"
    lib = root / "lib"
    bitcode = lib / "llvm" / "amdgcn" / "bitcode"
    (include / "thrust").mkdir(parents=True)
    bitcode.mkdir(parents=True)
    (include / "thrust" / "complex.h").touch()
    (include / "hipsparse").mkdir()
    (include / "hipsparse" / "hipsparse.h").touch()
    (lib / "libamdhip64.so").touch()
    (bitcode / "hip.bc").touch()


def _isolate_rocm_roots(monkeypatch, tmp_path: Path, rocm_home: Path) -> Path:
    """Point the resolver at a disposable /opt/rocm tree and a fake ROCM_HOME."""

    from torch.utils import cpp_extension

    opt_rocm = tmp_path / "opt-rocm"
    opt_rocm.mkdir()
    monkeypatch.setattr(cpp_extension, "ROCM_HOME", str(rocm_home))
    monkeypatch.setattr(cpp_module, "_ROCM_DEFAULT_ROOT", opt_rocm)
    monkeypatch.setattr(cpp_module, "IS_ROCM", True)
    for env_name in cpp_module._ROCM_TOOLKIT_ROOT_ENV_VARS:
        monkeypatch.delenv(env_name, raising=False)
    return opt_rocm


def test_versioned_rocm_core_sdk_supplies_include_lib_and_device_bitcode(monkeypatch, tmp_path):
    """Guard the /opt/rocm/core-* fallback for a sparse pip ROCM_HOME."""

    sparse_core = tmp_path / "site-packages" / "_rocm_sdk_core"
    (sparse_core / "lib").mkdir(parents=True)
    (sparse_core / "lib" / "libamdhip64.so.7").touch()

    opt_rocm = _isolate_rocm_roots(monkeypatch, tmp_path, sparse_core)
    core = opt_rocm / "core-10.1"
    _make_rocm_sdk_root(core)
    monkeypatch.setattr(cpp_module.torch.version, "rocm", "10.1.0")

    assert cpp_module.detected_rocm_include_paths() == [str(core / "include")]
    assert cpp_module.rocm_supplemental_include_cflags() == [f"-I{core / 'include'}"]
    assert cpp_module.rocm_supplemental_ldflags() == [f"-L{core / 'lib'}"]
    assert cpp_module.rocm_supplemental_device_lib_flags() == [
        f"--rocm-device-lib-path={core / 'lib' / 'llvm' / 'amdgcn' / 'bitcode'}"
    ]

    loader = _make_loader(tmp_path, requires_cuda=True, extra_cuda_cflags=["-O2"])
    assert loader._resolved_extra_cuda_cflags() == [
        "-O2",
        f"--rocm-device-lib-path={core / 'lib' / 'llvm' / 'amdgcn' / 'bitcode'}",
    ]
    assert _make_loader(tmp_path, requires_cuda=False)._resolved_extra_cuda_cflags() == []


def test_versioned_rocm_core_sdk_prefers_the_torch_matched_version(monkeypatch, tmp_path):
    """Guard version selection so two installed core SDKs cannot be mixed."""

    sparse_core = tmp_path / "site-packages" / "_rocm_sdk_core"
    sparse_core.mkdir(parents=True)
    opt_rocm = _isolate_rocm_roots(monkeypatch, tmp_path, sparse_core)
    older = opt_rocm / "core-10.1"
    newer = opt_rocm / "core-10.3"
    _make_rocm_sdk_root(older)
    _make_rocm_sdk_root(newer)

    monkeypatch.setattr(cpp_module.torch.version, "rocm", "10.1.0")
    assert cpp_module.detected_rocm_include_paths() == [str(older / "include")]

    monkeypatch.setattr(cpp_module.torch.version, "rocm", "10.3.0")
    assert cpp_module.detected_rocm_include_paths() == [str(newer / "include")]


def test_rocm_device_lib_flag_prefers_the_runtime_bitcode(monkeypatch, tmp_path):
    """Guard version matching: ROCM_HOME bitcode wins over another SDK tree."""

    sparse_core = tmp_path / "site-packages" / "_rocm_sdk_core"
    _make_rocm_sdk_root(sparse_core)
    opt_rocm = _isolate_rocm_roots(monkeypatch, tmp_path, sparse_core)
    other = opt_rocm / "core-10.3"
    _make_rocm_sdk_root(other)
    monkeypatch.setattr(cpp_module.torch.version, "rocm", "10.3.0")

    expected = sparse_core / "lib" / "llvm" / "amdgcn" / "bitcode"
    assert cpp_module.rocm_supplemental_device_lib_flags() == [
        f"--rocm-device-lib-path={expected}"
    ]


def test_rocm_device_lib_flag_is_absent_without_bitcode(monkeypatch, tmp_path):
    """A root without device bitcode must not emit a broken compiler flag."""

    sparse_core = tmp_path / "site-packages" / "_rocm_sdk_core"
    sparse_core.mkdir(parents=True)
    _isolate_rocm_roots(monkeypatch, tmp_path, sparse_core)

    assert cpp_module.rocm_supplemental_device_lib_flags() == []


def test_rocm_bitcode_does_not_come_from_an_unrelated_legacy_root(monkeypatch, tmp_path):
    """A legacy bitcode-only root cannot override the selected complete SDK."""

    sparse_core = tmp_path / "site-packages" / "_rocm_sdk_core"
    sparse_core.mkdir(parents=True)
    opt_rocm = _isolate_rocm_roots(monkeypatch, tmp_path, sparse_core)
    legacy_bitcode = opt_rocm / "lib" / "llvm" / "amdgcn" / "bitcode"
    legacy_bitcode.mkdir(parents=True)
    (legacy_bitcode / "hip.bc").touch()
    core = opt_rocm / "core-10.1"
    _make_rocm_sdk_root(core)
    monkeypatch.setenv("ROCM_PATH", str(opt_rocm))
    monkeypatch.setattr(cpp_module.torch.version, "rocm", "10.1.0")

    selected_bitcode = core / "lib" / "llvm" / "amdgcn" / "bitcode"
    assert cpp_module.rocm_supplemental_device_lib_flags() == [
        f"--rocm-device-lib-path={selected_bitcode}"
    ]
    (selected_bitcode / "hip.bc").unlink()
    assert cpp_module.rocm_supplemental_device_lib_flags() == []


def test_complete_env_root_is_honored_for_include_and_link(monkeypatch, tmp_path):
    """An explicit complete ROCM_PATH/HIP_PATH pair wins over another core version."""

    sparse_core = tmp_path / "site-packages" / "_rocm_sdk_core"
    sparse_core.mkdir(parents=True)
    opt_rocm = _isolate_rocm_roots(monkeypatch, tmp_path, sparse_core)
    older = opt_rocm / "core-10.1"
    env_root = opt_rocm / "core-10.3"
    _make_rocm_sdk_root(older)
    _make_rocm_sdk_root(env_root)
    monkeypatch.setenv("ROCM_PATH", str(env_root))
    monkeypatch.setenv("HIP_PATH", str(env_root))
    from torch.utils import cpp_extension

    monkeypatch.setattr(cpp_extension, "ROCM_HOME", str(env_root))
    monkeypatch.setattr(cpp_module.torch.version, "rocm", "10.1.0")

    assert cpp_module.detected_rocm_include_paths() == [str(env_root / "include")]
    assert cpp_module.rocm_supplemental_ldflags() == [f"-L{env_root / 'lib'}"]
    assert cpp_module.rocm_supplemental_device_lib_flags() == [
        f"--rocm-device-lib-path={env_root / 'lib' / 'llvm' / 'amdgcn' / 'bitcode'}"
    ]


def test_sparse_env_root_falls_back_to_a_complete_core(monkeypatch, tmp_path):
    """A pip-core ROCM_PATH/HIP_PATH must not suppress the versioned SDK fallback."""

    sparse_core = tmp_path / "site-packages" / "_rocm_sdk_core"
    (sparse_core / "lib" / "llvm" / "amdgcn" / "bitcode").mkdir(parents=True)
    (sparse_core / "lib" / "libamdhip64.so.7").touch()
    (sparse_core / "lib" / "llvm" / "amdgcn" / "bitcode" / "hip.bc").touch()
    opt_rocm = _isolate_rocm_roots(monkeypatch, tmp_path, sparse_core)
    core = opt_rocm / "core-10.1"
    _make_rocm_sdk_root(core)
    monkeypatch.setenv("ROCM_PATH", str(sparse_core))
    monkeypatch.setenv("HIP_PATH", str(sparse_core))
    monkeypatch.setattr(cpp_module.torch.version, "rocm", "10.1.0")

    assert cpp_module.detected_rocm_include_paths() == [str(core / "include")]
    assert cpp_module.rocm_supplemental_ldflags() == [f"-L{core / 'lib'}"]
    assert cpp_module.rocm_supplemental_device_lib_flags() == [
        f"--rocm-device-lib-path={sparse_core / 'lib' / 'llvm' / 'amdgcn' / 'bitcode'}"
    ]


def test_legacy_env_root_does_not_mix_include_and_library(monkeypatch, tmp_path):
    """A legacy /opt/rocm lib must not be paired with a newer core include tree."""

    sparse_core = tmp_path / "site-packages" / "_rocm_sdk_core"
    sparse_core.mkdir(parents=True)
    opt_rocm = _isolate_rocm_roots(monkeypatch, tmp_path, sparse_core)
    legacy = opt_rocm
    (legacy / "lib").mkdir()
    (legacy / "lib" / "libamdhip64.so").touch()
    core = opt_rocm / "core-10.1"
    _make_rocm_sdk_root(core)
    monkeypatch.setenv("ROCM_PATH", str(legacy))
    monkeypatch.setenv("HIP_PATH", str(legacy))
    from torch.utils import cpp_extension

    monkeypatch.setattr(cpp_extension, "ROCM_HOME", str(legacy))
    monkeypatch.setattr(cpp_module.torch.version, "rocm", "10.1.0")

    assert cpp_module.detected_rocm_include_paths() == [str(core / "include")]
    assert cpp_module.rocm_supplemental_ldflags() == [f"-L{core / 'lib'}"]


def test_split_rocm_roots_do_not_mix_include_and_library(monkeypatch, tmp_path):
    """A header-only SDK cannot be linked against a different library-only SDK."""

    sparse_core = tmp_path / "site-packages" / "_rocm_sdk_core"
    sparse_core.mkdir(parents=True)
    opt_rocm = _isolate_rocm_roots(monkeypatch, tmp_path, sparse_core)
    header_only = opt_rocm / "core-10.1" / "include" / "thrust"
    header_only.mkdir(parents=True)
    (header_only / "complex.h").touch()
    (opt_rocm / "lib").mkdir()
    (opt_rocm / "lib" / "libamdhip64.so").touch()
    monkeypatch.setattr(cpp_module.torch.version, "rocm", "10.1.0")

    assert cpp_module.detected_rocm_include_paths() == [str(header_only.parent)]
    assert cpp_module.rocm_supplemental_ldflags() == []


def test_blockfloat_hip_jit_does_not_override_shared_rocm_root(monkeypatch, tmp_path):
    """The HIP extension must not put a legacy root ahead of the shared SDK flags."""

    from gptqmodel.utils import tt_blockfloat_hip

    sparse_core = tmp_path / "site-packages" / "_rocm_sdk_core"
    sparse_core.mkdir(parents=True)
    opt_rocm = _isolate_rocm_roots(monkeypatch, tmp_path, sparse_core)
    (opt_rocm / "lib").mkdir()
    (opt_rocm / "lib" / "libamdhip64.so").touch()
    core = opt_rocm / "core-10.1"
    _make_rocm_sdk_root(core)
    monkeypatch.setenv("ROCM_PATH", str(opt_rocm))
    monkeypatch.setenv("HIP_PATH", str(opt_rocm))
    monkeypatch.setattr(cpp_module.torch.version, "rocm", "10.1.0")

    cuda_flags = tt_blockfloat_hip._EXTENSION._resolved_extra_cuda_cflags()
    link_flags = tt_blockfloat_hip._EXTENSION._resolved_extra_ldflags()
    assert not any(flag.startswith("--rocm-path=") for flag in cuda_flags)
    assert f"--rocm-device-lib-path={core / 'lib' / 'llvm' / 'amdgcn' / 'bitcode'}" in cuda_flags
    assert link_flags == [f"-L{core / 'lib'}"]


def test_detected_cuda_wheel_include_paths_discovers_merged_and_split_layouts(monkeypatch, tmp_path):
    """Guard CUDA wheel header discovery so JIT kernels can see NVIDIA pip headers."""

    monkeypatch.setattr(cpp_module, "IS_ROCM", False)
    nvidia_root = tmp_path / "site-packages" / "nvidia"
    (nvidia_root / "cu13" / "include").mkdir(parents=True)
    (nvidia_root / "cusparse" / "include").mkdir(parents=True)
    (nvidia_root / "cublas" / "include").mkdir(parents=True)

    fake_nvidia = type("FakeNvidia", (), {"__path__": [str(nvidia_root)]})()
    monkeypatch.setitem(sys.modules, "nvidia", fake_nvidia)

    assert cpp_module.detected_cuda_wheel_include_paths() == [
        str(nvidia_root / "cu13" / "include"),
        str(nvidia_root / "cublas" / "include"),
        str(nvidia_root / "cusparse" / "include"),
    ]


def test_detected_local_cuda_include_paths_prefers_cuda_home(monkeypatch, tmp_path):
    """Guard local CUDA header discovery so JIT builds can skip wheel headers when toolkit headers exist."""

    cuda_home = tmp_path / "cuda-toolkit"
    (cuda_home / "include").mkdir(parents=True)

    monkeypatch.setattr(cpp_module, "CUDA_HOME", str(cuda_home))
    monkeypatch.delenv("CUDA_PATH", raising=False)

    assert cpp_module.detected_local_cuda_include_paths() == [str(cuda_home / "include")]


def test_cuda_include_paths_with_fallback_use_wheel_headers_when_local_cuda_is_incomplete(monkeypatch, tmp_path):
    """Guard shared CUDA header fallback so incomplete local toolkits still build JIT extensions."""

    local_cuda_include = tmp_path / "local_cuda_include"
    wheel_cuda_include = tmp_path / "wheel_cuda_include"
    local_cuda_include.mkdir()
    wheel_cuda_include.mkdir()
    (wheel_cuda_include / "cusparse.h").write_text("// stub", encoding="utf-8")

    monkeypatch.setattr(cpp_module, "IS_ROCM", False)
    monkeypatch.setattr(cpp_module, "detected_local_cuda_include_paths", lambda: [str(local_cuda_include)])
    monkeypatch.setattr(cpp_module, "detected_cuda_wheel_include_paths", lambda: [str(wheel_cuda_include)])

    include_paths = cpp_module.cuda_include_paths_with_fallback(
        ["/tmp/extension"],
        required_header_names=("cusparse.h",),
    )

    assert include_paths == ["/tmp/extension", str(wheel_cuda_include)]


def test_cuda_include_paths_with_fallback_never_adds_nvidia_headers_on_rocm(monkeypatch, tmp_path):
    """Guard hipcc builds so NVIDIA wheel headers cannot be mixed into a ROCm compile.

    A ROCm host can still have the `nvidia` namespace package installed. Adding
    its `vector_types.h`/`cuda_runtime.h` to a hipcc command line collides with
    HIP's vector type aliases (`uint1`, `int2`, ...) and fails the build.
    """

    local_cuda_include = tmp_path / "local_cuda_include"
    local_cuda_include.mkdir()
    wheel_cuda_include = tmp_path / "wheel_cuda_include"
    wheel_cuda_include.mkdir()
    (wheel_cuda_include / "cusparse.h").write_text("// stub", encoding="utf-8")

    monkeypatch.setattr(cpp_module, "IS_ROCM", True)
    monkeypatch.setattr(cpp_module, "detected_local_cuda_include_paths", lambda: [str(local_cuda_include)])
    monkeypatch.setattr(cpp_module, "detected_cuda_wheel_include_paths", lambda: [str(wheel_cuda_include)])

    include_paths = cpp_module.cuda_include_paths_with_fallback(
        ["/tmp/extension"],
        required_header_names=("cusparse.h",),
    )

    assert include_paths == ["/tmp/extension"]


def test_detected_cuda_wheel_include_paths_returns_nothing_on_rocm(monkeypatch, tmp_path):
    """Guard the NVIDIA wheel header probe itself so ROCm never reports CUDA headers."""

    nvidia_root = tmp_path / "site-packages" / "nvidia"
    (nvidia_root / "cu13" / "include").mkdir(parents=True)

    fake_nvidia = type("FakeNvidia", (), {"__path__": [str(nvidia_root)]})()
    monkeypatch.setitem(sys.modules, "nvidia", fake_nvidia)
    monkeypatch.setattr(cpp_module, "IS_ROCM", True)

    assert cpp_module.detected_cuda_wheel_include_paths() == []


def test_cuda_include_paths_with_fallback_skip_wheel_headers_when_local_cuda_has_required_headers(
    monkeypatch,
    tmp_path,
):
    """Guard shared CUDA header fallback so complete local toolkits do not mix in wheel headers."""

    local_cuda_include = tmp_path / "local_cuda_include"
    wheel_cuda_include = tmp_path / "wheel_cuda_include"
    local_cuda_include.mkdir()
    wheel_cuda_include.mkdir()
    (local_cuda_include / "cusparse.h").write_text("// stub", encoding="utf-8")

    monkeypatch.setattr(cpp_module, "detected_local_cuda_include_paths", lambda: [str(local_cuda_include)])
    monkeypatch.setattr(cpp_module, "detected_cuda_wheel_include_paths", lambda: [str(wheel_cuda_include)])

    include_paths = cpp_module.cuda_include_paths_with_fallback(
        ["/tmp/extension"],
        required_header_names=("cusparse.h",),
    )

    assert include_paths == ["/tmp/extension"]


def test_cuda_cache_fingerprint_payload_includes_resolved_arch_flags(monkeypatch, tmp_path):
    """Guard CUDA cache keys so stale binaries cannot cross architecture targets."""

    loader = _make_loader(tmp_path, requires_cuda=True)

    # This asserts the CUDA branch: pin it so a ROCm host exercises the same
    # payload instead of the HIP/gfx key added in #4815.
    monkeypatch.setattr(cpp_module.torch.version, "hip", None, raising=False)
    monkeypatch.delenv("TORCH_CUDA_ARCH_LIST", raising=False)
    monkeypatch.setattr(cpp_module.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(cpp_module.torch.cuda, "device_count", lambda: 1)
    monkeypatch.setattr(cpp_module.torch.cuda, "get_device_capability", lambda _index: (12, 0))
    monkeypatch.setattr(
        cpp_module,
        "resolved_cuda_arch_flags",
        lambda: [
            "-gencode=arch=compute_120,code=compute_120",
            "-gencode=arch=compute_120,code=sm_120",
        ],
    )

    payload = loader._cuda_cache_fingerprint_payload()

    assert payload == [
        "cuda_ext=1",
        "visible_caps=12.0",
        (
            "resolved_arch_flags="
            "-gencode=arch=compute_120,code=compute_120,"
            "-gencode=arch=compute_120,code=sm_120"
        ),
    ]


def test_cuda_cache_fingerprint_ignores_compiler_parallelism(tmp_path):
    """NVCC worker counts must not create duplicate binary caches."""

    loader = _make_loader(tmp_path)
    loader.extra_cuda_cflags = ["-lineinfo", "--threads", "1", "--split-compile=1"]
    serial = loader._cache_fingerprint()

    loader.extra_cuda_cflags = ["-lineinfo", "--threads=16", "--split-compile", "8"]
    parallel = loader._cache_fingerprint()

    loader.extra_cuda_cflags = ["-lineinfo", "-O2", "--threads", "16", "--split-compile=8"]
    different_codegen = loader._cache_fingerprint()

    assert serial == parallel
    assert serial != different_codegen


def _clear_jit_cache_env(monkeypatch):
    for name in (
        "GPTQMODEL_TORCH_EXTENSIONS_DIR",
        "GPTQMODEL_CACHE_DIR",
        "XDG_CACHE_HOME",
    ):
        monkeypatch.delenv(name, raising=False)


def test_default_torch_ops_build_root_ignores_removed_global_override(monkeypatch):
    _clear_jit_cache_env(monkeypatch)
    monkeypatch.setenv("GPTQMODEL_EXT_BUILD_BASE", "/tmp/obsolete-jit-root")

    assert cpp_module.default_torch_ops_build_root("marlin") == (
        Path.home() / ".cache" / "gptqmodel" / "torch_extensions" / "marlin"
    )


def test_default_torch_ops_build_root_respects_ci_override(monkeypatch):
    monkeypatch.setenv("GPTQMODEL_TORCH_EXTENSIONS_DIR", "/tmp/gptqmodel-ci")

    assert cpp_module.default_torch_ops_build_root("marlin") == Path("/tmp/gptqmodel-ci") / "marlin"


def test_default_torch_ops_build_root_follows_gptqmodel_cache_dir(monkeypatch, tmp_path):
    """``GPTQMODEL_CACHE_DIR`` must relocate compiled extensions too (#6228)."""

    _clear_jit_cache_env(monkeypatch)
    monkeypatch.setenv("GPTQMODEL_CACHE_DIR", str(tmp_path / "custom-cache"))

    assert cpp_module.default_torch_ops_build_root("marlin") == (
        tmp_path / "custom-cache" / "torch_extensions" / "marlin"
    )


def test_default_torch_ops_build_root_follows_xdg_cache_home(monkeypatch, tmp_path):
    """Without the explicit cache dir, ``XDG_CACHE_HOME`` names the same root."""

    _clear_jit_cache_env(monkeypatch)
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "xdg-cache"))

    assert cpp_module.default_torch_ops_build_root("marlin") == (
        tmp_path / "xdg-cache" / "gptqmodel" / "torch_extensions" / "marlin"
    )


def test_default_torch_ops_build_root_prefers_cache_dir_over_xdg(monkeypatch, tmp_path):
    _clear_jit_cache_env(monkeypatch)
    monkeypatch.setenv("GPTQMODEL_CACHE_DIR", str(tmp_path / "custom-cache"))
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "xdg-cache"))

    assert cpp_module.default_torch_ops_build_root("marlin") == (
        tmp_path / "custom-cache" / "torch_extensions" / "marlin"
    )


def test_default_torch_ops_build_root_keeps_ci_override_above_cache_env(monkeypatch, tmp_path):
    _clear_jit_cache_env(monkeypatch)
    monkeypatch.setenv("GPTQMODEL_TORCH_EXTENSIONS_DIR", str(tmp_path / "ci-root"))
    monkeypatch.setenv("GPTQMODEL_CACHE_DIR", str(tmp_path / "custom-cache"))
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "xdg-cache"))

    assert cpp_module.default_torch_ops_build_root("marlin") == (tmp_path / "ci-root" / "marlin")


def test_jit_build_root_and_generated_sources_share_one_cache_root(monkeypatch, tmp_path):
    """The source and build caches must not diverge when the cache is moved."""

    from gptqmodel.utils import machete, marlin, paro

    _clear_jit_cache_env(monkeypatch)
    monkeypatch.setenv("GPTQMODEL_CACHE_DIR", str(tmp_path / "custom-cache"))
    root = tmp_path / "custom-cache"

    assert marlin._marlin_cache_dir() == root
    assert machete._gptqmodel_cache_dir() == root
    assert paro._rotation_autotune_cache_dir() == root
    assert cpp_module.default_torch_ops_build_root("marlin") == root / "torch_extensions" / "marlin"


def test_torch_ops_jit_extension_prefers_explicit_build_root_over_global_default(monkeypatch, tmp_path):
    loader = _make_loader(
        tmp_path,
        default_build_root=lambda: cpp_module.default_torch_ops_build_root("unit_test_ops"),
    )

    monkeypatch.setenv("GPTQMODEL_TORCH_EXTENSIONS_DIR", "/tmp/gptqmodel-ci")
    monkeypatch.setenv("UNIT_TEST_BUILD_ROOT", "/tmp/unit-test-override")

    assert loader.base_build_root() == Path("/tmp/unit-test-override")


def test_torch_ops_jit_extension_prefers_cached_binary(monkeypatch, tmp_path):
    """Guard cache reuse so startup skips expensive JIT rebuilds when ops are already built."""

    loader = _make_loader(tmp_path)
    build_root = loader.build_root()
    build_root.mkdir(parents=True)
    library_path = build_root / "unit_test_ops.so"
    library_path.write_bytes(b"placeholder")

    state = {"ready": False}
    load_library_calls = []
    compile_calls = []

    monkeypatch.setattr(loader, "_ops_available", lambda: state["ready"])

    def fake_load_library(path: str):
        load_library_calls.append(path)
        state["ready"] = True

    monkeypatch.setattr(cpp_module.torch.ops, "load_library", fake_load_library, raising=False)
    monkeypatch.setattr(cpp_module, "load", lambda **kwargs: compile_calls.append(kwargs) or None)

    assert loader.load() is True
    assert load_library_calls == [str(library_path)]
    assert compile_calls == []


def test_torch_ops_jit_extension_explicit_prebuilt_is_authoritative_and_reused(monkeypatch, tmp_path):
    library = tmp_path / "machete.so"
    library.write_bytes(b"prebuilt")
    source_calls: list[str] = []
    load_calls: list[str] = []
    loader = _make_loader(
        tmp_path,
        sources=lambda: source_calls.append("sources") or ["never.cpp"],
        default_build_root=lambda: source_calls.append("build_root") or tmp_path / "jit_build",
        prebuilt_library_env="UNIT_TEST_PREBUILT",
    )
    monkeypatch.setenv("UNIT_TEST_PREBUILT", str(library))
    monkeypatch.setattr(
        cpp_module.torch.ops, "load_library", lambda path: load_calls.append(path)
    )
    monkeypatch.setattr(loader, "_refresh_runtime_cache", lambda: True)

    assert loader.load() is True
    assert loader.load() is True
    assert load_calls == [str(library)]
    assert source_calls == []


def test_torch_ops_jit_extension_rejects_prebuilt_when_ops_are_already_registered(
    monkeypatch, tmp_path
):
    library = tmp_path / "machete.so"
    library.write_bytes(b"prebuilt")
    loader = _make_loader(tmp_path, prebuilt_library_env="UNIT_TEST_PREBUILT")
    monkeypatch.setenv("UNIT_TEST_PREBUILT", str(library))
    monkeypatch.setattr(loader, "_ops_available", lambda: True)
    monkeypatch.setattr(
        cpp_module.torch.ops,
        "load_library",
        lambda _path: pytest.fail("an unverified prebuilt library was loaded"),
    )

    assert loader.load() is False
    assert "already registered" in loader.last_error_message()
    assert "start a new process" in loader.last_error_message()


def test_torch_ops_jit_extension_rejects_in_process_prebuilt_path_switch(
    monkeypatch, tmp_path
):
    first_library = tmp_path / "first.so"
    second_library = tmp_path / "second.so"
    first_library.write_bytes(b"first")
    second_library.write_bytes(b"second")
    loader = _make_loader(tmp_path, prebuilt_library_env="UNIT_TEST_PREBUILT")
    state = {"ops_available": False}
    load_calls: list[str] = []

    def fake_load_library(path: str):
        load_calls.append(path)
        state["ops_available"] = True

    monkeypatch.setenv("UNIT_TEST_PREBUILT", str(first_library))
    monkeypatch.setattr(loader, "_ops_available", lambda: state["ops_available"])
    monkeypatch.setattr(
        loader, "_refresh_runtime_cache", lambda: state["ops_available"]
    )
    monkeypatch.setattr(cpp_module.torch.ops, "load_library", fake_load_library)

    assert loader.load() is True
    monkeypatch.setenv("UNIT_TEST_PREBUILT", str(second_library))
    loader.clear_cache()

    assert loader.load() is False
    assert load_calls == [str(first_library)]
    assert str(first_library) in loader.last_error_message()
    assert str(second_library) in loader.last_error_message()


def test_torch_ops_jit_extension_prebuilt_clear_cache_does_not_touch_jit_root(
    monkeypatch, tmp_path
):
    library = tmp_path / "machete.so"
    library.write_bytes(b"prebuilt")
    source_calls: list[str] = []
    load_calls: list[str] = []
    loader = _make_loader(
        tmp_path,
        sources=lambda: source_calls.append("sources") or ["never.cpp"],
        default_build_root=lambda: source_calls.append("build_root")
        or tmp_path / "jit_build",
        prebuilt_library_env="UNIT_TEST_PREBUILT",
    )
    monkeypatch.setenv("UNIT_TEST_PREBUILT", str(library))
    monkeypatch.setattr(cpp_module.torch.ops, "load_library", lambda path: load_calls.append(path))
    monkeypatch.setattr(loader, "_refresh_runtime_cache", lambda: True)

    assert loader.load() is True
    loader.clear_cache()
    assert loader.load() is True
    assert load_calls == [str(library), str(library)]
    assert source_calls == []


def test_torch_ops_jit_extension_missing_prebuilt_does_not_fall_back_to_jit(monkeypatch, tmp_path):
    source_calls: list[str] = []
    loader = _make_loader(
        tmp_path,
        sources=lambda: source_calls.append("sources") or ["never.cpp"],
        default_build_root=lambda: source_calls.append("build_root") or tmp_path / "jit_build",
        prebuilt_library_env="UNIT_TEST_PREBUILT",
    )
    monkeypatch.setenv("UNIT_TEST_PREBUILT", str(tmp_path / "missing.so"))

    assert loader.load() is False
    assert "configured prebuilt library" in loader.last_error_message()
    assert source_calls == []


def test_torch_ops_jit_extension_force_rebuild_clears_cache(monkeypatch, tmp_path):
    """Guard force-rebuild mode so stale cached libraries never short-circuit a requested rebuild."""

    loader = _make_loader(tmp_path, force_rebuild_env="UNIT_TEST_FORCE_REBUILD")
    build_root = loader.build_root()
    build_root.mkdir(parents=True)
    stale_library = build_root / "unit_test_ops.so"
    stale_library.write_bytes(b"stale")

    state = {"ready": False}
    compile_calls = []
    logger = _FakeLogger()
    runtime = type("RuntimeNamespace", (), {"kernel": object()})()

    monkeypatch.setenv("UNIT_TEST_FORCE_REBUILD", "1")
    monkeypatch.setattr(loader, "_ops_available", lambda: state["ready"])
    monkeypatch.setattr(cpp_module, "setup_logger", lambda: logger)
    monkeypatch.setattr(
        cpp_module.torch.ops,
        "load_library",
        lambda path: (_ for _ in ()).throw(AssertionError(f"unexpected cached load: {path}")),
        raising=False,
    )

    def fake_compile(**kwargs):
        compile_calls.append(kwargs)
        state["ready"] = True
        monkeypatch.setattr(cpp_module.torch.ops, "unit_test_ns", runtime, raising=False)

    monkeypatch.setattr(cpp_module, "load", fake_compile)

    assert loader.load() is True
    assert len(compile_calls) == 1
    assert stale_library.exists() is False
    assert any("clearing cached JIT extension" in message for message in logger.info_messages)


def test_torch_ops_jit_extension_global_kernel_rebuild_clears_cache(monkeypatch, tmp_path):
    """Guard the umbrella rebuild flag so every torch.ops extension gets cold-build behavior."""

    loader = _make_loader(tmp_path)
    build_root = loader.build_root()
    build_root.mkdir(parents=True)
    stale_library = build_root / "unit_test_ops.so"
    stale_library.write_bytes(b"stale")

    state = {"ready": False}
    compile_calls = []
    logger = _FakeLogger()
    runtime = type("RuntimeNamespace", (), {"kernel": object()})()

    monkeypatch.setenv("GPTQMODEL_KERNEL_REBUILD", "1")
    monkeypatch.setattr(loader, "_ops_available", lambda: state["ready"])
    monkeypatch.setattr(cpp_module, "setup_logger", lambda: logger)
    monkeypatch.setattr(
        cpp_module.torch.ops,
        "load_library",
        lambda path: (_ for _ in ()).throw(AssertionError(f"unexpected cached load: {path}")),
        raising=False,
    )

    def fake_compile(**kwargs):
        compile_calls.append(kwargs)
        state["ready"] = True
        monkeypatch.setattr(cpp_module.torch.ops, "unit_test_ns", runtime, raising=False)

    monkeypatch.setattr(cpp_module, "load", fake_compile)

    assert loader.load() is True
    assert len(compile_calls) == 1
    assert stale_library.exists() is False
    assert any("clearing cached JIT extension" in message for message in logger.info_messages)


def test_torch_ops_jit_extension_emits_spinner_logs_around_compile(monkeypatch, tmp_path):
    """Guard compile UX so users get explicit progress feedback before and after JIT build stalls."""

    monkeypatch.setattr(cpp_module, "IS_ROCM", False)
    loader = _make_loader(
        tmp_path,
        extra_cflags=["-O3"],
        extra_cuda_cflags=["-lineinfo"],
        extra_include_paths=["/tmp/include"],
        extra_ldflags=["-lm"],
    )

    state = {"ready": False}
    logger = _FakeLogger()
    compile_calls = []
    runtime = type("RuntimeNamespace", (), {"kernel": object()})()

    monkeypatch.setattr(loader, "_ops_available", lambda: state["ready"])
    monkeypatch.setattr(cpp_module, "setup_logger", lambda: logger)

    def fake_compile(**kwargs):
        compile_calls.append(kwargs)
        state["ready"] = True
        monkeypatch.setattr(cpp_module.torch.ops, "unit_test_ns", runtime, raising=False)

    monkeypatch.setattr(cpp_module, "load", fake_compile)

    assert loader.load() is True
    assert len(compile_calls) == 1
    assert compile_calls[0]["is_python_module"] is False
    assert compile_calls[0]["sources"] == ["unit_test.cpp"]
    assert compile_calls[0]["extra_cflags"] == ["-O3"]
    assert compile_calls[0]["extra_cuda_cflags"] == ["-lineinfo"]
    assert compile_calls[0]["extra_include_paths"] == ["/tmp/include"]
    assert compile_calls[0]["extra_ldflags"] == ["-lm"]
    assert logger.spinners
    assert logger.spinners[0].title == "Compiling extension: Unit Test Kernel..."
    assert logger.spinners[0].closed is True
    assert any("compiling torch.ops JIT extension" in message for message in logger.info_messages)
    assert any("torch.ops JIT extension ready" in message for message in logger.info_messages)


def test_torch_ops_jit_extension_appends_detected_cuda_include_paths(monkeypatch, tmp_path):
    """Guard CUDA JIT kwargs so detected NVIDIA wheel headers reach the compiler."""

    monkeypatch.setattr(cpp_module, "IS_ROCM", False)
    loader = _make_loader(
        tmp_path,
        requires_cuda=True,
        extra_include_paths=["/tmp/include"],
    )

    state = {"ready": False}
    compile_calls = []
    runtime = type("RuntimeNamespace", (), {"kernel": object()})()

    monkeypatch.setattr(loader, "_ops_available", lambda: state["ready"])
    monkeypatch.setattr(cpp_module.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(cpp_module, "detected_local_cuda_include_paths", lambda: [])
    monkeypatch.setattr(
        cpp_module,
        "detected_cuda_wheel_include_paths",
        lambda: ["/tmp/nvidia/cu13/include", "/tmp/nvidia/cusparse/include"],
    )

    def fake_compile(**kwargs):
        compile_calls.append(kwargs)
        state["ready"] = True
        monkeypatch.setattr(cpp_module.torch.ops, "unit_test_ns", runtime, raising=False)

    monkeypatch.setattr(cpp_module, "load", fake_compile)

    assert loader.load() is True
    assert compile_calls[0]["extra_include_paths"] == [
        "/tmp/include",
        "/tmp/nvidia/cu13/include",
        "/tmp/nvidia/cusparse/include",
    ]


def _fake_two_arch_cuda_host(monkeypatch):
    """Make the arch-list helper see sm_89 + sm_120 without touching a GPU."""

    monkeypatch.setattr(cpp_module.torch.version, "cuda", "13.0")
    monkeypatch.setattr(cpp_module.torch.cuda, "device_count", lambda: 2)
    monkeypatch.setattr(
        cpp_module.torch.cuda,
        "get_device_capability",
        lambda device_index=0: (12, 0) if device_index == 0 else (8, 9),
    )
    monkeypatch.setattr(cpp_module.torch.cuda, "get_arch_list", lambda: ["sm_89", "sm_120"])


def test_exllamav3_prepare_build_env_does_not_leak_arch_list(monkeypatch):
    """EXL3 build preparation must not rewrite the process-wide JIT cache key."""

    from gptqmodel.exllamav3 import ext as exllamav3_ext
    from gptqmodel.utils.marlin import _MARLIN_FP16_TORCH_OPS_EXTENSION as marlin_ext

    monkeypatch.delenv("TORCH_CUDA_ARCH_LIST", raising=False)
    _fake_two_arch_cuda_host(monkeypatch)

    marlin_build_root = marlin_ext.build_root()
    exllamav3_ext._prepare_build_env()

    assert "TORCH_CUDA_ARCH_LIST" not in os.environ
    assert marlin_ext.build_root() == marlin_build_root


def test_exllamav3_import_does_not_set_arch_list_env():
    """Importing EXL3 must not mutate the environment before any build starts."""

    script = """
import os
import torch
from types import SimpleNamespace

torch.version.cuda = "13.0"
torch.version.hip = None
torch.cuda.device_count = lambda: 2
torch.cuda.get_device_capability = lambda index=0: (12, 0) if index == 0 else (8, 9)
torch.cuda.get_arch_list = lambda: ["sm_89", "sm_120"]
# Torch's own device enumeration (torchao has_triton) must see a matching
# two-device view; faking only device_count leaves it indexing a device that
# the real host does not expose.
torch.cuda.get_device_properties = lambda device=None: SimpleNamespace(
    major=12 if device in (None, 0) else 8,
    minor=0 if device in (None, 0) else 9,
    name="fake-gpu",
    total_memory=1 << 30,
    gcnArchName="",
)
torch.cuda.current_device = lambda: 0

import gptqmodel.exllamav3.ext as ext

assert "TORCH_CUDA_ARCH_LIST" not in os.environ, os.environ.get("TORCH_CUDA_ARCH_LIST")
ext._prepare_build_env()
assert "TORCH_CUDA_ARCH_LIST" not in os.environ, os.environ.get("TORCH_CUDA_ARCH_LIST")
print("ok")
"""
    env = os.environ.copy()
    env.pop("TORCH_CUDA_ARCH_LIST", None)
    repo_root = str(Path(__file__).resolve().parents[1])
    env["PYTHONPATH"] = repo_root + os.pathsep + env.get("PYTHONPATH", "")

    result = subprocess.run(
        [sys.executable, "-c", script],
        cwd=repo_root,
        env=env,
        capture_output=True,
        text=True,
        timeout=300,
    )

    assert result.returncode == 0, result.stderr
    assert "ok" in result.stdout


def test_exllamav3_arch_list_scope_restores_unset_env(monkeypatch):
    """The EXL3 arch override must disappear again when the build scope exits."""

    from gptqmodel.exllamav3.util.arch_list import scoped_arch_list_env

    monkeypatch.delenv("TORCH_CUDA_ARCH_LIST", raising=False)
    _fake_two_arch_cuda_host(monkeypatch)

    with scoped_arch_list_env():
        # Numeric ordering puts "+PTX" on the highest architecture.
        assert os.environ["TORCH_CUDA_ARCH_LIST"] == "8.9;12.0+PTX"

    assert "TORCH_CUDA_ARCH_LIST" not in os.environ


def test_exllamav3_arch_list_scope_preserves_preexisting_env(monkeypatch):
    """A caller-provided arch list must be left exactly as it was."""

    from gptqmodel.exllamav3.util.arch_list import scoped_arch_list_env

    monkeypatch.setenv("TORCH_CUDA_ARCH_LIST", "8.0")
    _fake_two_arch_cuda_host(monkeypatch)

    with scoped_arch_list_env():
        assert os.environ["TORCH_CUDA_ARCH_LIST"] == "8.0"

    assert os.environ["TORCH_CUDA_ARCH_LIST"] == "8.0"


def test_exllamav3_arch_list_scope_restores_on_exception(monkeypatch):
    """A failed EXL3 build must still restore the previous environment."""

    from gptqmodel.exllamav3.util.arch_list import scoped_arch_list_env

    monkeypatch.delenv("TORCH_CUDA_ARCH_LIST", raising=False)
    _fake_two_arch_cuda_host(monkeypatch)

    try:
        with scoped_arch_list_env():
            assert os.environ["TORCH_CUDA_ARCH_LIST"] == "8.9;12.0+PTX"
            raise RuntimeError("build failed")
    except RuntimeError as exc:
        assert str(exc) == "build failed"
    else:
        raise AssertionError("expected scoped_arch_list_env() to propagate the build failure")

    assert "TORCH_CUDA_ARCH_LIST" not in os.environ


def test_exllamav3_arch_list_scope_does_not_clobber_concurrent_value(monkeypatch):
    """Restoring must not overwrite a value another thread installed meanwhile."""

    from gptqmodel.exllamav3.util.arch_list import scoped_arch_list_env

    monkeypatch.delenv("TORCH_CUDA_ARCH_LIST", raising=False)
    _fake_two_arch_cuda_host(monkeypatch)

    with scoped_arch_list_env():
        assert os.environ["TORCH_CUDA_ARCH_LIST"] == "8.9;12.0+PTX"

        def install_other_value():
            os.environ["TORCH_CUDA_ARCH_LIST"] = "9.0"

        other = threading.Thread(target=install_other_value)
        other.start()
        other.join()

    assert os.environ["TORCH_CUDA_ARCH_LIST"] == "9.0"


def test_torch_ops_jit_extension_restores_build_env_scope_on_compile_failure(monkeypatch, tmp_path):
    """The extension loader must run the build scope for exactly the compile call."""

    import contextlib

    events = []

    @contextlib.contextmanager
    def build_env_scope():
        events.append("enter")
        try:
            yield
        finally:
            events.append("exit")

    loader = _make_loader(tmp_path, requires_cuda=True, build_env_scope=build_env_scope)
    monkeypatch.setattr(loader, "_ops_available", lambda: False)
    monkeypatch.setattr(cpp_module.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(
        cpp_module,
        "load",
        lambda **kwargs: (_ for _ in ()).throw(RuntimeError("compile failed")),
    )

    assert loader.load() is False
    assert events == ["enter", "exit"]


def test_torch_ops_jit_extension_merges_visible_capability_into_compile_override(monkeypatch, tmp_path):
    """Guard CUDA JIT builds so manual arch overrides still compile for the visible GPU."""

    loader = _make_loader(
        tmp_path,
        requires_cuda=True,
    )

    state = {"ready": False}
    compile_calls = []
    runtime = type("RuntimeNamespace", (), {"kernel": object()})()

    monkeypatch.setattr(loader, "_ops_available", lambda: state["ready"])
    monkeypatch.setenv("TORCH_CUDA_ARCH_LIST", "8.9+PTX")
    monkeypatch.setattr(cpp_module.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(cpp_module.torch.cuda, "device_count", lambda: 1)
    monkeypatch.setattr(cpp_module.torch.cuda, "get_device_capability", lambda device_index=0: (8, 0))
    monkeypatch.setattr(cpp_module.torch.cuda, "get_arch_list", lambda: ["sm_80", "sm_89"])
    monkeypatch.setattr(cpp_module, "_get_cuda_arch_flags", lambda: [os.environ["TORCH_CUDA_ARCH_LIST"]])

    def fake_compile(**kwargs):
        compile_calls.append(kwargs)
        state["ready"] = True
        monkeypatch.setattr(cpp_module.torch.ops, "unit_test_ns", runtime, raising=False)

    monkeypatch.setattr(cpp_module, "load", fake_compile)

    assert loader.load() is True
    arch_flags = [
        flag
        for flag in compile_calls[0]["extra_cuda_cflags"]
        if flag.startswith("-gencode=")
    ]
    assert arch_flags == [
        "-gencode=arch=compute_89,code=sm_89",
        "-gencode=arch=compute_89,code=compute_89",
        "-gencode=arch=compute_80,code=sm_80",
    ]
    assert os.environ["TORCH_CUDA_ARCH_LIST"] == "8.9+PTX"


def test_torch_ops_jit_extension_can_skip_visible_capability_merge_when_requested(monkeypatch, tmp_path):
    """Guard Hopper-only build flows so forced arch overrides can stay isolated from local GPUs."""

    loader = _make_loader(
        tmp_path,
        requires_cuda=True,
        merge_visible_cuda_arch_override=False,
    )

    state = {"ready": False}
    compile_calls = []
    runtime = type("RuntimeNamespace", (), {"kernel": object()})()

    monkeypatch.setattr(loader, "_ops_available", lambda: state["ready"])
    monkeypatch.setenv("TORCH_CUDA_ARCH_LIST", "9.0a")
    monkeypatch.setattr(cpp_module.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(cpp_module.torch.cuda, "device_count", lambda: 1)
    monkeypatch.setattr(cpp_module.torch.cuda, "get_device_capability", lambda device_index=0: (8, 0))
    monkeypatch.setattr(cpp_module.torch.cuda, "get_arch_list", lambda: ["sm_80", "sm_90a"])
    monkeypatch.setattr(cpp_module, "_get_cuda_arch_flags", lambda: [os.environ["TORCH_CUDA_ARCH_LIST"]])

    def fake_compile(**kwargs):
        compile_calls.append(kwargs)
        state["ready"] = True
        monkeypatch.setattr(cpp_module.torch.ops, "unit_test_ns", runtime, raising=False)

    monkeypatch.setattr(cpp_module, "load", fake_compile)

    assert loader.load() is True
    assert not any(
        flag.startswith("-gencode=")
        for flag in compile_calls[0].get("extra_cuda_cflags", ())
    )
    assert os.environ["TORCH_CUDA_ARCH_LIST"] == "9.0a"


def test_extension_load_forwards_explicit_verbose(monkeypatch):
    from gptqmodel import extension as extension_api

    calls = {}

    def fake_load_one(name, **kwargs):
        calls["name"] = name
        calls.update(kwargs)

    monkeypatch.setattr(extension_api, "_load_one", fake_load_one)
    monkeypatch.setattr(extension_api, "_resolve_requested_extensions", lambda name: ("pack_block_cpu",))

    assert extension_api.load(name="pack_block_cpu", verbose=True) == {"pack_block_cpu": True}
    assert calls == {"name": "pack_block_cpu", "use_cache": True, "verbose": True}


def test_pack_block_verbose_does_not_mutate_the_environment(monkeypatch, tmp_path):
    from gptqmodel import extension as extension_api

    source = tmp_path / "pack_block.cpp"
    source.write_text("", encoding="utf-8")
    monkeypatch.setattr(cpp_module, "_pack_block_source_path", lambda: source)
    monkeypatch.setattr(cpp_module, "_PACK_BLOCK_EXTENSION", None)
    monkeypatch.setattr(cpp_module, "_PACK_BLOCK_EXTENSION_INITIALISED", False)
    monkeypatch.setattr(
        cpp_module.torch, "ops", SimpleNamespace(gptqmodel=SimpleNamespace())
    )
    monkeypatch.delenv("GPTQMODEL_EXT_VERBOSE", raising=False)

    calls = {}

    def fake_load(name, **kwargs):
        calls["name"] = name
        calls["kwargs"] = kwargs
        return {"pack_block_cpu": object()}

    monkeypatch.setattr(extension_api, "load", fake_load)

    assert cpp_module.load_pack_block_extension(verbose=True) is not None
    assert calls == {"name": "pack_block_cpu", "kwargs": {"verbose": True}}
    assert "GPTQMODEL_EXT_VERBOSE" not in os.environ


def test_torch_ops_jit_extension_uses_original_compile_paths(monkeypatch, tmp_path):
    local_root = tmp_path / "repo"
    (local_root / "src").mkdir(parents=True)
    (local_root / "include").mkdir(parents=True)
    source_path = local_root / "src" / "unit_test.cpp"
    include_path = local_root / "include"
    source_path.write_text('#include "unit_test.h"\nint kernel() { return 1; }\n', encoding="utf-8")
    (include_path / "unit_test.h").write_text("inline int unit_test_header() { return 1; }\n", encoding="utf-8")

    loader = _make_loader(
        tmp_path,
        sources=[str(source_path)],
        extra_include_paths=[str(include_path), "/usr/local/cuda/include"],
    )

    state = {"ready": False}
    compile_calls = []
    runtime = type("RuntimeNamespace", (), {"kernel": object()})()

    # HIP builds stage sources into the build cache (#4092/#4487); this test
    # covers the non-HIP path that passes authoritative paths unchanged.
    monkeypatch.setattr(cpp_module, "IS_ROCM", False)
    monkeypatch.setattr(loader, "_ops_available", lambda: state["ready"])

    def fake_compile(**kwargs):
        compile_calls.append(kwargs)
        state["ready"] = True
        monkeypatch.setattr(cpp_module.torch.ops, "unit_test_ns", runtime, raising=False)

    monkeypatch.setattr(cpp_module, "load", fake_compile)

    assert loader.load() is True
    assert compile_calls[0]["sources"] == [str(source_path)]
    assert compile_calls[0]["extra_include_paths"] == [str(include_path), "/usr/local/cuda/include"]


def test_torch_ops_jit_extension_skips_cuda_wheel_include_paths_when_local_headers_exist(monkeypatch, tmp_path):
    """Guard local-toolkit builds so wheel headers do not get mixed into one CUDA compile invocation."""

    loader = _make_loader(
        tmp_path,
        requires_cuda=True,
        extra_include_paths=["/tmp/include"],
    )

    state = {"ready": False}
    compile_calls = []
    runtime = type("RuntimeNamespace", (), {"kernel": object()})()

    monkeypatch.setattr(cpp_module, "IS_ROCM", False)
    monkeypatch.setattr(loader, "_ops_available", lambda: state["ready"])
    monkeypatch.setattr(cpp_module.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(cpp_module, "detected_local_cuda_include_paths", lambda: ["/usr/local/cuda/include"])
    monkeypatch.setattr(
        cpp_module,
        "detected_cuda_wheel_include_paths",
        lambda: ["/tmp/nvidia/cu13/include", "/tmp/nvidia/cusparse/include"],
    )

    def fake_compile(**kwargs):
        compile_calls.append(kwargs)
        state["ready"] = True
        monkeypatch.setattr(cpp_module.torch.ops, "unit_test_ns", runtime, raising=False)

    monkeypatch.setattr(cpp_module, "load", fake_compile)

    assert loader.load() is True
    assert compile_calls[0]["extra_include_paths"] == ["/tmp/include"]


def test_torch_ops_jit_extension_reuses_cached_namespace_after_first_load(monkeypatch, tmp_path):
    """Guard steady-state hot paths so repeated runtime checks skip torch.ops probing after first success."""

    loader = _make_loader(tmp_path)
    runtime = type("RuntimeNamespace", (), {"kernel": object()})()
    monkeypatch.setattr(cpp_module.torch.ops, "unit_test_ns", runtime, raising=False)

    state = {"ready": True}
    monkeypatch.setattr(loader, "_ops_available", lambda: state["ready"])

    assert loader.load() is True
    assert loader.op("kernel") is runtime.kernel

    def unexpected_probe():
        raise AssertionError("steady-state load should not re-probe torch.ops after first success")

    monkeypatch.setattr(loader, "_ops_available", unexpected_probe)

    assert loader.load() is True
    assert loader.namespace_object() is runtime
    assert loader.op("kernel") is runtime.kernel


def test_torch_ops_jit_extension_serializes_different_extensions_with_one_shared_lock(monkeypatch, tmp_path):
    """Guard that different JIT extensions do not compile in parallel."""

    loader_a = _make_loader(
        tmp_path,
        name="unit_test_ops_a",
        namespace="unit_test_ns_a",
    )
    loader_b = _make_loader(
        tmp_path,
        name="unit_test_ops_b",
        namespace="unit_test_ns_b",
    )

    states = {
        "unit_test_ops_a": False,
        "unit_test_ops_b": False,
    }
    runtime_a = type("RuntimeNamespaceA", (), {"kernel": object()})()
    runtime_b = type("RuntimeNamespaceB", (), {"kernel": object()})()
    logger = _FakeLogger()
    compile_tracker = {
        "active": 0,
        "max_active": 0,
    }
    compile_tracker_lock = threading.Lock()
    start_barrier = threading.Barrier(3)
    errors: list[Exception] = []

    monkeypatch.setattr(loader_a, "_ops_available", lambda: states["unit_test_ops_a"])
    monkeypatch.setattr(loader_b, "_ops_available", lambda: states["unit_test_ops_b"])
    monkeypatch.setattr(cpp_module.torch.ops, "unit_test_ns_a", runtime_a, raising=False)
    monkeypatch.setattr(cpp_module.torch.ops, "unit_test_ns_b", runtime_b, raising=False)
    monkeypatch.setattr(cpp_module, "setup_logger", lambda: logger)

    def fake_compile(**kwargs):
        extension_name = kwargs["name"]
        with compile_tracker_lock:
            compile_tracker["active"] += 1
            compile_tracker["max_active"] = max(compile_tracker["max_active"], compile_tracker["active"])
        time.sleep(0.02)
        states[extension_name] = True
        with compile_tracker_lock:
            compile_tracker["active"] -= 1

    monkeypatch.setattr(cpp_module, "load", fake_compile)

    def runner(loader):
        try:
            start_barrier.wait(timeout=1.0)
            assert loader.load() is True
        except Exception as exc:  # pragma: no cover - assertion path below
            errors.append(exc)

    threads = [
        threading.Thread(target=runner, args=(loader_a,)),
        threading.Thread(target=runner, args=(loader_b,)),
    ]
    for thread in threads:
        thread.start()
    start_barrier.wait(timeout=1.0)
    for thread in threads:
        thread.join()

    assert errors == []
    assert compile_tracker["max_active"] == 1


def test_torch_ops_jit_extension_cuda_fingerprint_tracks_visible_capabilities(monkeypatch, tmp_path):
    """Guard CUDA cache keys so binaries do not get reused across incompatible GPU architectures."""

    loader = _make_loader(tmp_path, requires_cuda=True)

    # CUDA-only cache-key test: pin the non-HIP branch so a ROCm host does not
    # silently exercise the gfx-based key added in #4815.
    monkeypatch.setattr(cpp_module.torch.version, "hip", None, raising=False)
    monkeypatch.delenv("TORCH_CUDA_ARCH_LIST", raising=False)
    monkeypatch.setattr(cpp_module.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(cpp_module.torch.cuda, "device_count", lambda: 2)
    monkeypatch.setattr(
        cpp_module.torch.cuda,
        "get_device_capability",
        lambda device_index=0: (8, 9) if device_index == 0 else (8, 0),
    )
    first_build_root = loader.build_root()

    monkeypatch.setattr(
        cpp_module.torch.cuda,
        "get_device_capability",
        lambda device_index=0: (8, 9) if device_index == 0 else (9, 0),
    )
    second_build_root = loader.build_root()

    assert first_build_root != second_build_root


def test_torch_ops_jit_extension_cuda_fingerprint_prefers_arch_override(monkeypatch, tmp_path):
    """Guard explicit arch overrides so manual build targets produce isolated caches."""

    loader = _make_loader(tmp_path, requires_cuda=True)

    monkeypatch.setattr(cpp_module.torch.version, "hip", None, raising=False)
    monkeypatch.setenv("TORCH_CUDA_ARCH_LIST", "8.0")
    first_build_root = loader.build_root()

    monkeypatch.setenv("TORCH_CUDA_ARCH_LIST", "8.9+PTX")
    second_build_root = loader.build_root()

    assert first_build_root != second_build_root


def test_resolved_cuda_arch_flags_appends_visible_capability_missing_from_override(monkeypatch):
    """Guard JIT arch resolution so manual overrides still build for the currently visible GPU."""

    monkeypatch.setenv("TORCH_CUDA_ARCH_LIST", "8.0 8.6")
    monkeypatch.setattr(cpp_module.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(cpp_module.torch.cuda, "device_count", lambda: 1)
    monkeypatch.setattr(cpp_module.torch.cuda, "get_device_capability", lambda device_index=0: (7, 5))
    monkeypatch.setattr(cpp_module.torch.cuda, "get_arch_list", lambda: ["sm_75", "sm_80", "sm_86"])

    def fail_if_env_is_consulted(*args, **kwargs):
        raise AssertionError("resolved_cuda_arch_flags must not mutate or re-read the environment")

    monkeypatch.setattr(cpp_module, "_get_cuda_arch_flags", fail_if_env_is_consulted)

    assert cpp_module.resolved_cuda_arch_flags() == [
        "-gencode=arch=compute_80,code=sm_80",
        "-gencode=arch=compute_86,code=sm_86",
        "-gencode=arch=compute_75,code=sm_75",
    ]
    assert os.environ["TORCH_CUDA_ARCH_LIST"] == "8.0 8.6"


def test_torch_ops_jit_extension_cuda_fingerprint_tracks_visible_capabilities_even_with_override(monkeypatch, tmp_path):
    """Guard cache keys so fixed arch overrides cannot reuse binaries across omitted visible GPU targets."""

    loader = _make_loader(tmp_path, requires_cuda=True)

    monkeypatch.setattr(cpp_module.torch.version, "hip", None, raising=False)
    monkeypatch.setenv("TORCH_CUDA_ARCH_LIST", "8.0")
    monkeypatch.setattr(cpp_module.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(cpp_module.torch.cuda, "device_count", lambda: 1)
    monkeypatch.setattr(cpp_module.torch.cuda, "get_arch_list", lambda: ["sm_75", "sm_80", "sm_89"])
    monkeypatch.setattr(cpp_module, "_get_cuda_arch_flags", lambda: [os.environ["TORCH_CUDA_ARCH_LIST"]])

    monkeypatch.setattr(cpp_module.torch.cuda, "get_device_capability", lambda device_index=0: (7, 5))
    first_build_root = loader.build_root()

    monkeypatch.setattr(cpp_module.torch.cuda, "get_device_capability", lambda device_index=0: (8, 9))
    second_build_root = loader.build_root()

    assert first_build_root != second_build_root


def test_torch_ops_jit_extension_cuda_fingerprint_tracks_detected_include_paths(monkeypatch, tmp_path):
    """Guard cache keys so CUDA wheel header layout changes invalidate old JIT binaries."""

    loader = _make_loader(tmp_path, requires_cuda=True)

    monkeypatch.setattr(cpp_module, "IS_ROCM", False)
    monkeypatch.setenv("TORCH_CUDA_ARCH_LIST", "8.0")
    monkeypatch.setattr(cpp_module, "detected_local_cuda_include_paths", lambda: [])
    monkeypatch.setattr(cpp_module, "detected_cuda_wheel_include_paths", lambda: ["/tmp/nvidia/cu13/include"])
    first_build_root = loader.build_root()

    monkeypatch.setattr(
        cpp_module,
        "detected_cuda_wheel_include_paths",
        lambda: ["/tmp/nvidia/cu13/include", "/tmp/nvidia/cusparse/include"],
    )
    second_build_root = loader.build_root()

    assert first_build_root != second_build_root


def test_torch_ops_jit_extension_fingerprint_tracks_transitive_local_includes(tmp_path):
    """Guard cache keys so changes under quoted transitive includes rebuild stale entrypoint binaries."""

    source_root = tmp_path / "src"
    source_root.mkdir()
    entry = source_root / "entry.cpp"
    middle = source_root / "middle.h"
    leaf = source_root / "leaf.inc"

    entry.write_text('#include "middle.h"\nint kernel() { return answer(); }\n', encoding="utf-8")
    middle.write_text('#include "leaf.inc"\ninline int answer() { return ANSWER_VALUE; }\n', encoding="utf-8")
    leaf.write_text("#define ANSWER_VALUE 1\n", encoding="utf-8")

    loader = _make_loader(tmp_path, sources=[str(entry)])
    first_build_root = loader.build_root()

    leaf.write_text("#define ANSWER_VALUE 12345\n", encoding="utf-8")
    second_build_root = loader.build_root()

    assert first_build_root != second_build_root


def test_torch_ops_jit_extension_fingerprint_ignores_unrelated_sibling_files(monkeypatch, tmp_path):
    """One kernel's source/header shadow must not change an unrelated extension's cache key."""

    project_root = tmp_path / "project"
    src_dir = project_root / "src"
    src_dir.mkdir(parents=True)
    include_dir = project_root / "includes"
    include_dir.mkdir(parents=True)
    other_kernel_dir = project_root / "other_kernel"
    other_kernel_dir.mkdir(parents=True)

    source = src_dir / "unit_test.cpp"
    source.write_text(
        '#include "local.h"\n#include <torch/all.h>\n',
        encoding="utf-8",
    )
    (src_dir / "local.h").write_text("int local_value = 1;\n", encoding="utf-8")

    loader = _make_loader(
        tmp_path,
        sources=[str(source)],
        extra_include_paths=[str(src_dir), str(include_dir)],
        python_abi_dependent=False,
    )
    monkeypatch.setattr(cpp_module, "_FINGERPRINT_ROOT", project_root)
    monkeypatch.setattr(cpp_module.torch, "__version__", "2.8.0+cpu")

    first_fingerprint = loader._cache_fingerprint()

    # Simulate an unrelated kernel dropping a header that would shadow the
    # angle-bracket ``<torch/all.h>`` include if the cache scanner resolved
    # system-style includes against local search roots.
    shadow = include_dir / "torch" / "all.h"
    shadow.parent.mkdir(parents=True)
    shadow.write_text("// unrelated shadow header\n", encoding="utf-8")
    (other_kernel_dir / "kernel.cu").write_text(
        "__global__ void unrelated() {}\n",
        encoding="utf-8",
    )

    second_fingerprint = loader._cache_fingerprint()
    assert second_fingerprint == first_fingerprint

    # Ensure the final payload does not embed the temporary absolute path so the
    # cache key is independent of checkout/install location.
    payloads = []
    real_sha256 = cpp_module.hashlib.sha256

    def capture_sha256(data=b""):
        payloads.append(data)
        return real_sha256(data)

    monkeypatch.setattr(cpp_module.hashlib, "sha256", capture_sha256)
    loader._cache_fingerprint()
    final_payload = payloads[-1].decode("utf-8")
    assert str(tmp_path) not in final_payload


def _spawn_flock_holder(lock_path: Path) -> subprocess.Popen:
    """Start a child process that holds an exclusive flock on `lock_path` until killed."""

    holder = subprocess.Popen(
        [
            sys.executable,
            "-c",
            (
                "import fcntl, os, time\n"
                f"fd = os.open({str(lock_path)!r}, os.O_CREAT | os.O_RDWR)\n"
                "fcntl.flock(fd, fcntl.LOCK_EX)\n"
                "print('held', flush=True)\n"
                "time.sleep(60)\n"
            ),
        ],
        stdout=subprocess.PIPE,
        text=True,
    )
    assert holder.stdout.readline().strip() == "held"
    return holder


def test_torch_ops_jit_extension_removes_stale_torch_build_lock_before_compile(monkeypatch, tmp_path, caplog):
    """Guard stale torch baton cleanup so a lock file left by a dead process cannot hang new builds."""

    monkeypatch.setattr(cpp_module, "_torch_jit_lock_is_file_baton", lambda: True)
    loader = _make_loader(tmp_path)
    build_root = loader.build_root()
    build_root.mkdir(parents=True)
    stale_baton = build_root / "lock"
    stale_baton.write_bytes(b"")

    state = {"ready": False}
    baton_present_during_compile = []
    logger = _FakeLogger()
    runtime = type("RuntimeNamespace", (), {"kernel": object()})()

    monkeypatch.setattr(loader, "_ops_available", lambda: state["ready"])
    monkeypatch.setattr(cpp_module, "setup_logger", lambda: logger)

    def fake_compile(**kwargs):
        baton_present_during_compile.append(stale_baton.exists())
        state["ready"] = True
        monkeypatch.setattr(cpp_module.torch.ops, "unit_test_ns", runtime, raising=False)

    monkeypatch.setattr(cpp_module, "load", fake_compile)

    with caplog.at_level("WARNING"):
        assert loader.load() is True
    assert baton_present_during_compile == [False]
    assert stale_baton.exists() is False
    # The baton records no owner; the warning must not attribute it to a pid
    # (it used to print this process's own pid as the "dead process").
    warnings = [record.getMessage() for record in caplog.records if "torch JIT build lock" in record.getMessage()]
    assert len(warnings) == 1
    assert "pid=" not in warnings[0]


def test_torch_ops_jit_extension_keeps_inert_torch_filelock_file(monkeypatch, tmp_path, caplog):
    """torch >= 2.14 leaves `lock` behind after every build; it is not stale and must not warn."""

    monkeypatch.setattr(cpp_module, "_torch_jit_lock_is_file_baton", lambda: False)
    loader = _make_loader(tmp_path)
    build_root = loader.build_root()
    build_root.mkdir(parents=True)
    lock_file = build_root / "lock"
    lock_file.write_bytes(b"")

    state = {"ready": False}
    runtime = type("RuntimeNamespace", (), {"kernel": object()})()
    monkeypatch.setattr(loader, "_ops_available", lambda: state["ready"])
    monkeypatch.setattr(cpp_module, "setup_logger", lambda: _FakeLogger())

    def fake_compile(**kwargs):
        state["ready"] = True
        monkeypatch.setattr(cpp_module.torch.ops, "unit_test_ns", runtime, raising=False)

    monkeypatch.setattr(cpp_module, "load", fake_compile)

    with caplog.at_level("WARNING"):
        assert loader.load() is True
    assert lock_file.exists() is True
    assert not [record for record in caplog.records if "torch JIT build lock" in record.getMessage()]


def test_installed_torch_lock_detection_matches_cpp_extension():
    """Pin the detector to the installed torch: FileBaton exists only before torch 2.14."""

    from torch.utils import cpp_extension

    assert cpp_module._torch_jit_lock_is_file_baton() is hasattr(cpp_extension, "FileBaton")


def _failing_build(calls: list, message: str = "nvcc exploded"):
    def fake_compile(**kwargs):
        calls.append(os.environ.get("TORCH_NO_COMPILER_WRAPPER"))
        raise RuntimeError(message)

    return fake_compile


def _no_compiler_wrapper(monkeypatch):
    monkeypatch.setattr(cpp_module, "_torch_compiler_wrapper", lambda: None)


def test_torch_ops_jit_extension_failed_build_is_not_retried_by_the_next_process(monkeypatch, tmp_path):
    """A failed build is recorded on disk, so a fresh process goes straight to the fallback path."""

    _no_compiler_wrapper(monkeypatch)
    calls: list = []
    monkeypatch.setattr(cpp_module, "load", _failing_build(calls))
    monkeypatch.setattr(cpp_module, "setup_logger", lambda: _FakeLogger())

    first = _make_loader(tmp_path)
    monkeypatch.setattr(first, "_ops_available", lambda: False)
    assert first.load() is False
    assert len(calls) == 1
    assert (first.build_root() / cpp_module._BUILD_FAILURE_MARKER).exists()

    # A new loader instance stands in for a new process sharing the cache.
    logger = _FakeLogger()
    monkeypatch.setattr(cpp_module, "setup_logger", lambda: logger)
    second = _make_loader(tmp_path)
    monkeypatch.setattr(second, "_ops_available", lambda: False)
    assert second.load() is False
    assert len(calls) == 1
    assert "nvcc exploded" in second.last_error_message()
    assert any("failed earlier in this environment" in message for message in logger.info_messages)


@pytest.mark.parametrize("invalidate", ["environment", "expired", "force_rebuild"])
def test_torch_ops_jit_extension_recorded_build_failure_is_retried_when_invalidated(
    monkeypatch, tmp_path, invalidate
):
    """A changed toolchain, an old record, or an explicit rebuild request retries the build."""

    _no_compiler_wrapper(monkeypatch)
    calls: list = []
    monkeypatch.setattr(cpp_module, "load", _failing_build(calls))
    monkeypatch.setattr(cpp_module, "setup_logger", lambda: _FakeLogger())

    first = _make_loader(tmp_path)
    monkeypatch.setattr(first, "_ops_available", lambda: False)
    assert first.load() is False
    assert len(calls) == 1

    if invalidate == "environment":
        monkeypatch.setenv("CUDA_HOME", str(tmp_path / "another-cuda"))
    elif invalidate == "expired":
        real_time = time.time
        monkeypatch.setattr(
            cpp_module.time, "time", lambda: real_time() + cpp_module._BUILD_FAILURE_RETRY_SECONDS + 1.0
        )
    else:
        monkeypatch.setenv("GPTQMODEL_KERNEL_REBUILD", "1")

    second = _make_loader(tmp_path)
    monkeypatch.setattr(second, "_ops_available", lambda: False)
    assert second.load() is False
    assert len(calls) == 2


def test_torch_ops_jit_extension_successful_build_clears_recorded_failure(monkeypatch, tmp_path):
    """Once a retried build succeeds, the failure record is gone."""

    _no_compiler_wrapper(monkeypatch)
    calls: list = []
    monkeypatch.setattr(cpp_module, "load", _failing_build(calls))
    monkeypatch.setattr(cpp_module, "setup_logger", lambda: _FakeLogger())

    first = _make_loader(tmp_path)
    monkeypatch.setattr(first, "_ops_available", lambda: False)
    assert first.load() is False
    marker = first.build_root() / cpp_module._BUILD_FAILURE_MARKER
    assert marker.exists()

    monkeypatch.setenv("CUDA_HOME", str(tmp_path / "fixed-cuda"))
    state = {"ready": False}
    runtime = type("RuntimeNamespace", (), {"kernel": object()})()

    def fake_compile(**kwargs):
        state["ready"] = True
        monkeypatch.setattr(cpp_module.torch.ops, "unit_test_ns", runtime, raising=False)

    monkeypatch.setattr(cpp_module, "load", fake_compile)
    second = _make_loader(tmp_path)
    monkeypatch.setattr(second, "_ops_available", lambda: state["ready"])
    assert second.load() is True
    assert not marker.exists()


def test_torch_ops_jit_extension_retries_without_compiler_launcher(monkeypatch, tmp_path):
    """A build that fails through an allowed launcher is retried once with it disabled."""

    monkeypatch.delenv("TORCH_NO_COMPILER_WRAPPER", raising=False)
    monkeypatch.setattr(cpp_module, "_torch_compiler_wrapper", lambda: "ccache")
    logger = _FakeLogger()
    monkeypatch.setattr(cpp_module, "setup_logger", lambda: logger)

    state = {"ready": False}
    calls: list = []
    runtime = type("RuntimeNamespace", (), {"kernel": object()})()

    versioner = getattr(cpp_module.torch.utils.cpp_extension, "JIT_EXTENSION_VERSIONER", None)
    entries = getattr(versioner, "entries", None)
    if not isinstance(entries, dict):
        pytest.skip("torch has no in-process JIT extension versioner")

    def fake_compile(**kwargs):
        wrapper_disabled = os.environ.get("TORCH_NO_COMPILER_WRAPPER")
        calls.append(wrapper_disabled)
        if not wrapper_disabled:
            # Like torch: the build inputs are recorded before compiling, so an
            # unreset record makes the retry skip the compile entirely.
            monkeypatch.setitem(entries, kwargs["name"], "recorded-before-failed-build")
            raise RuntimeError("fatbinary fatal   : Could not open input file 'x.sm_80.cubin'")
        assert kwargs["name"] not in entries
        state["ready"] = True
        monkeypatch.setattr(cpp_module.torch.ops, "unit_test_ns", runtime, raising=False)

    monkeypatch.setattr(cpp_module, "load", fake_compile)
    loader = _make_loader(tmp_path)
    monkeypatch.setattr(loader, "_ops_available", lambda: state["ready"])

    assert loader.load() is True
    assert calls == [None, "1"]
    assert "TORCH_NO_COMPILER_WRAPPER" not in os.environ
    assert any("compiler launcher `ccache` failed" in message for message in logger.info_messages)
    assert not (loader.build_root() / cpp_module._BUILD_FAILURE_MARKER).exists()


def test_torch_ops_jit_extension_does_not_retry_without_a_compiler_launcher(monkeypatch, tmp_path):
    _no_compiler_wrapper(monkeypatch)
    calls: list = []
    monkeypatch.setattr(cpp_module, "load", _failing_build(calls))
    monkeypatch.setattr(cpp_module, "setup_logger", lambda: _FakeLogger())
    loader = _make_loader(tmp_path)
    monkeypatch.setattr(loader, "_ops_available", lambda: False)

    assert loader.load() is False
    assert calls == [None]


def test_torch_compiler_wrapper_honors_torch_opt_out(monkeypatch):
    monkeypatch.setattr(cpp_module.shutil, "which", lambda name: f"/usr/bin/{name}" if name == "sccache" else None)
    monkeypatch.delenv("TORCH_NO_COMPILER_WRAPPER", raising=False)
    expected = "sccache" if hasattr(cpp_module.torch.utils.cpp_extension, "_wrap_compiler") else None
    if cpp_module.torch.version.hip is not None:
        expected = None
    assert cpp_module._torch_compiler_wrapper() == expected
    monkeypatch.setenv("TORCH_NO_COMPILER_WRAPPER", "1")
    assert cpp_module._torch_compiler_wrapper() is None


def test_torch_ops_jit_extension_build_lock_is_released_when_holder_is_killed(monkeypatch, tmp_path):
    """Guard the killed-holder case so a dead process can never leave the JIT cache locked."""

    if cpp_module.fcntl is None:
        pytest.skip("requires fcntl-based cross-process locking")

    loader = _make_loader(tmp_path)
    lock_path = loader._cross_process_lock_path()
    lock_path.parent.mkdir(parents=True, exist_ok=True)

    holder = _spawn_flock_holder(lock_path)
    holder.kill()
    holder.wait()

    state = {"ready": False}
    compile_calls = []
    logger = _FakeLogger()
    runtime = type("RuntimeNamespace", (), {"kernel": object()})()

    monkeypatch.setenv("GPTQMODEL_TORCH_OPS_LOCK_TIMEOUT", "5")
    monkeypatch.setattr(loader, "_ops_available", lambda: state["ready"])
    monkeypatch.setattr(cpp_module, "setup_logger", lambda: logger)

    def fake_compile(**kwargs):
        compile_calls.append(kwargs)
        state["ready"] = True
        monkeypatch.setattr(cpp_module.torch.ops, "unit_test_ns", runtime, raising=False)

    monkeypatch.setattr(cpp_module, "load", fake_compile)

    started = time.perf_counter()
    assert loader.load() is True
    assert time.perf_counter() - started < 5.0
    assert len(compile_calls) == 1
    assert lock_path.exists() is True


def test_torch_ops_jit_extension_build_lock_wait_is_bounded(monkeypatch, tmp_path):
    """Guard the bounded wait so a stuck live holder degrades the load instead of hanging it."""

    if cpp_module.fcntl is None:
        pytest.skip("requires fcntl-based cross-process locking")

    loader = _make_loader(tmp_path)
    lock_path = loader._cross_process_lock_path()
    lock_path.parent.mkdir(parents=True, exist_ok=True)

    holder = _spawn_flock_holder(lock_path)
    try:
        compile_calls = []
        logger = _FakeLogger()

        monkeypatch.setenv("GPTQMODEL_TORCH_OPS_LOCK_TIMEOUT", "0.5")
        monkeypatch.setattr(loader, "_ops_available", lambda: False)
        monkeypatch.setattr(cpp_module, "setup_logger", lambda: logger)
        monkeypatch.setattr(cpp_module, "load", lambda **kwargs: compile_calls.append(kwargs))

        assert loader.load() is False
        assert compile_calls == []
        assert "timed out" in loader.last_error_message()
        assert any("fallback" in message for message in logger.info_messages)
    finally:
        holder.kill()
        holder.wait()


def test_torch_ops_jit_extension_reports_ninja_on_path(monkeypatch, tmp_path):
    """A JIT failure must name the build tools it actually found."""

    loader = _make_loader(tmp_path)
    monkeypatch.setattr(cpp_module.shutil, "which", lambda name: f"/opt/tools/{name}")
    monkeypatch.setattr(
        cpp_module.subprocess,
        "run",
        lambda *args, **kwargs: SimpleNamespace(stdout="1.11.1\n", stderr="", returncode=0),
    )
    monkeypatch.delenv("CONDA_PREFIX", raising=False)

    lines = loader._toolchain_diagnostic_lines()

    assert "ninja=/opt/tools/ninja (1.11.1)" in lines
    assert "cmake=/opt/tools/cmake (1.11.1)" in lines
    assert not any(line.startswith("hint=") for line in lines)


def test_torch_ops_jit_extension_hints_at_conda_env_ninja(monkeypatch, tmp_path):
    """The reported real-world case: ninja exists in $CONDA_PREFIX/bin, not PATH."""

    loader = _make_loader(tmp_path)
    env_bin = tmp_path / "conda_env" / "bin"
    env_bin.mkdir(parents=True)
    (env_bin / "ninja").write_text("", encoding="utf-8")

    monkeypatch.setattr(cpp_module.shutil, "which", lambda name: None)
    monkeypatch.setenv("CONDA_PREFIX", str(tmp_path / "conda_env"))
    monkeypatch.setenv("PATH", "/usr/local/bin:/usr/bin")

    lines = loader._toolchain_diagnostic_lines()

    assert "ninja=<not on PATH>" in lines
    hint = next(line for line in lines if line.startswith("PATH_hint="))
    assert str(env_bin) in hint
    assert str(env_bin / "ninja") in hint
    assert any("needs `ninja` on PATH" in line for line in lines)


def test_torch_ops_jit_extension_build_failure_includes_toolchain(monkeypatch, tmp_path):
    """The diagnostics reach `last_error_message()`, which callers show on skip/failure."""

    loader = _make_loader(tmp_path)
    logger = _FakeLogger()

    monkeypatch.setattr(loader, "_ops_available", lambda: False)
    monkeypatch.setattr(cpp_module, "setup_logger", lambda: logger)
    monkeypatch.setattr(cpp_module.shutil, "which", lambda name: None)
    monkeypatch.setattr(
        cpp_module,
        "load",
        lambda **kwargs: (_ for _ in ()).throw(RuntimeError("Ninja is required to load C++ extensions")),
    )

    assert loader.load() is False
    message = loader.last_error_message()
    assert "Ninja is required" in message
    assert "ninja=<not on PATH>" in message
    assert "needs `ninja` on PATH" in message


def _ready_compile(monkeypatch, calls: list, state: dict, *, fail_with_wrapper: bool = False):
    runtime = type("RuntimeNamespace", (), {"kernel": object()})()

    def fake_compile(**kwargs):
        wrapper_disabled = os.environ.get("TORCH_NO_COMPILER_WRAPPER")
        calls.append(wrapper_disabled)
        if fail_with_wrapper and not wrapper_disabled:
            raise RuntimeError("fatbinary fatal   : Could not open input file 'x.sm_80.cubin'")
        state["ready"] = True
        monkeypatch.setattr(cpp_module.torch.ops, "unit_test_ns", runtime, raising=False)

    return fake_compile


def _launcher_case(
    monkeypatch,
    tmp_path,
    *,
    wrapper,
    nvcc,
    policy,
    source="unit_test.cu",
    fail_with_wrapper=False,
    sccache_version=(0, 13, 0),
):
    from gptqmodel.utils.kernel import KernelConfig

    monkeypatch.delenv("TORCH_NO_COMPILER_WRAPPER", raising=False)
    monkeypatch.setattr(cpp_module, "_torch_compiler_wrapper", lambda: wrapper)
    monkeypatch.setattr(cpp_module, "_nvcc_version", lambda: nvcc)
    monkeypatch.setattr(cpp_module.shutil, "which", lambda name: f"/opt/bin/{name}")
    monkeypatch.setattr(cpp_module, "_sccache_version", lambda executable: sccache_version)
    monkeypatch.setattr(cpp_module, "get_kernel_config", lambda: KernelConfig(compiler_cache=policy))
    logger = _FakeLogger()
    monkeypatch.setattr(cpp_module, "setup_logger", lambda: logger)
    calls: list = []
    state = {"ready": False}
    monkeypatch.setattr(cpp_module, "load", _ready_compile(monkeypatch, calls, state, fail_with_wrapper=fail_with_wrapper))
    loader = _make_loader(tmp_path, sources=[source])
    monkeypatch.setattr(loader, "_ops_available", lambda: state["ready"])
    return loader, calls, logger


@pytest.mark.parametrize("source", ["unit_test.cu", "unit_test.cpp"])
@pytest.mark.parametrize("nvcc", [(12, 9), (13, 3)])
@pytest.mark.parametrize("sccache_version", [(0, 13, 0), (0, 17, 9), None])
def test_auto_launcher_policy_never_uses_sccache_older_than_0_18(
    monkeypatch, tmp_path, sccache_version, nvcc, source
):
    """sccache < 0.18 (or of unknown version) on PATH is never used, for any source or nvcc."""

    loader, calls, logger = _launcher_case(
        monkeypatch,
        tmp_path,
        wrapper="sccache",
        nvcc=nvcc,
        policy=None,
        source=source,
        fail_with_wrapper=True,
        sccache_version=sccache_version,
    )
    assert loader.load() is True
    assert calls == ["1"]
    assert "TORCH_NO_COMPILER_WRAPPER" not in os.environ
    skipped = [message for message in logger.info_messages if "not compiling through `sccache`" in message]
    assert len(skipped) == 1
    assert "0.18.0" in skipped[0]


@pytest.mark.parametrize(
    ("wrapper", "sccache_version"),
    [
        ("sccache", (0, 18, 0)),  # first release with the upstream fix
        ("sccache", (0, 20, 1)),
        ("ccache", None),  # ccache runs nvcc whole; its version is never checked
    ],
)
def test_auto_launcher_policy_keeps_supported_launchers(monkeypatch, tmp_path, wrapper, sccache_version):
    loader, calls, _ = _launcher_case(
        monkeypatch, tmp_path, wrapper=wrapper, nvcc=(13, 3), policy=None, sccache_version=sccache_version
    )
    assert loader.load() is True
    assert calls == [None]


def test_kernel_config_can_disable_compiler_launcher(monkeypatch, tmp_path):
    """`KernelConfig(compiler_cache=False)` turns the launcher off for every build."""

    loader, calls, _ = _launcher_case(
        monkeypatch, tmp_path, wrapper="ccache", nvcc=(13, 2), policy=False, source="unit_test.cpp"
    )
    assert loader.load() is True
    assert calls == ["1"]
    assert "TORCH_NO_COMPILER_WRAPPER" not in os.environ


def test_kernel_config_can_force_compiler_launcher_without_retry(monkeypatch, tmp_path):
    """`compiler_cache=True` keeps sccache even on CUDA 13 and does not retry around it."""

    loader, calls, _ = _launcher_case(
        monkeypatch, tmp_path, wrapper="sccache", nvcc=(13, 3), policy=True, fail_with_wrapper=True
    )
    assert loader.load() is False
    assert calls == [None]
    assert "Could not open input file" in loader.last_error_message()


def test_changing_launcher_policy_retries_a_recorded_failure(monkeypatch, tmp_path):
    """A build that failed with the launcher forced on is retried once the policy changes."""

    loader, calls, _ = _launcher_case(
        monkeypatch, tmp_path, wrapper="sccache", nvcc=(13, 3), policy=True, fail_with_wrapper=True
    )
    assert loader.load() is False
    assert (loader.build_root() / cpp_module._BUILD_FAILURE_MARKER).exists()

    retry, retry_calls, _ = _launcher_case(
        monkeypatch, tmp_path, wrapper="sccache", nvcc=(13, 3), policy=False, fail_with_wrapper=True
    )
    assert retry.load() is True
    assert retry_calls == ["1"]


def test_compiler_cache_reaches_kernel_config_from_runtime_config():
    from gptqmodel.utils.backend_config import RuntimeConfig
    from gptqmodel.utils.kernel import KernelConfig

    assert KernelConfig().compiler_cache is None
    assert RuntimeConfig(compiler_cache=False).to_kernel_config().compiler_cache is False
    with pytest.raises(TypeError, match="compiler_cache"):
        KernelConfig(compiler_cache="off")


def test_launcher_policy_follows_the_installed_kernel_config(monkeypatch, tmp_path):
    """The policy is read from the process-wide config that load/quantize install."""

    from gptqmodel.utils.kernel import KernelConfig, configure_kernel, reset_kernel_config

    monkeypatch.delenv("TORCH_NO_COMPILER_WRAPPER", raising=False)
    monkeypatch.setattr(cpp_module, "_torch_compiler_wrapper", lambda: "ccache")
    monkeypatch.setattr(cpp_module, "setup_logger", lambda: _FakeLogger())
    calls: list = []
    state = {"ready": False}
    monkeypatch.setattr(cpp_module, "load", _ready_compile(monkeypatch, calls, state))
    loader = _make_loader(tmp_path)
    monkeypatch.setattr(loader, "_ops_available", lambda: state["ready"])
    configure_kernel(KernelConfig(compiler_cache=False))
    try:
        assert loader.load() is True
    finally:
        reset_kernel_config()
    assert calls == ["1"]


def test_sccache_version_parser(monkeypatch):
    cpp_module._sccache_version.cache_clear()
    monkeypatch.setattr(
        cpp_module.subprocess,
        "run",
        lambda *args, **kwargs: SimpleNamespace(stdout="sccache 0.13.0\n", stderr=""),
    )
    try:
        assert cpp_module._sccache_version("/opt/bin/sccache") == (0, 13, 0)
    finally:
        cpp_module._sccache_version.cache_clear()
