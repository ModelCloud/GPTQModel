# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""HIP JIT loaders must leave installed NFX sources untouched."""

from pathlib import Path

import pytest
import torch.utils.cpp_extension

from gptqmodel_nfx import _ext, hip


@pytest.mark.parametrize("backend,filename", [(_ext, "nfx_device.cu"), (hip, "nfx_hip.cu")])
def test_hipify_isolated_from_installed_sources(backend, filename, monkeypatch, tmp_path):
    installed = tmp_path / "package"
    installed.mkdir()
    (installed / filename).write_text('#include "nfx_format.h"\n')
    header = installed / "nfx_format.h"
    cache = tmp_path / "cache"
    monkeypatch.setenv("TORCH_EXTENSIONS_DIR", str(cache))
    monkeypatch.setattr(_ext, "is_rocm", lambda: True)
    monkeypatch.setattr(backend, "source_root", lambda: installed)
    monkeypatch.setattr(backend, "_toolchain_reason", lambda: None)

    def simulate_hipify(*, sources, extra_include_paths, **kwargs):
        source = Path(sources[0])
        assert source.is_relative_to(cache)
        assert Path(extra_include_paths[0]) == source.parent
        source.with_suffix(".hip").write_text("// generated\n")
        return source.parent

    monkeypatch.setattr(torch.utils.cpp_extension, "load", simulate_hipify)
    stages = []
    for version in ("old", "new"):
        header.write_text(version)
        monkeypatch.setattr(backend._loader, "module", None)
        stage = backend.load()
        assert (stage / filename).read_bytes() == (installed / filename).read_bytes()
        stages.append(stage)
    assert [stage.joinpath(header.name).read_text() for stage in stages] == ["old", "new"]
    assert sorted(path.name for path in installed.iterdir()) == sorted([filename, header.name])


def test_loader_preserves_compiler_diagnostic_until_retry_succeeds():
    loader = _ext._ExtensionLoader()

    def fail():
        raise RuntimeError("compiler failed")

    with pytest.raises(RuntimeError, match="compiler failed"):
        loader.load(lambda: None, fail, "unavailable")
    assert loader.error == "compiler failed"
    module = loader.load(lambda: None, object, "unavailable")
    assert loader.error is None
    assert loader.load(lambda: None, fail, "unavailable") is module
