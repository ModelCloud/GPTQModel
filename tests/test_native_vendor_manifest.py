# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""The vendored Transformers tree is exactly what scripts/vendor_transformers_ports.py generates.

GPT-QModel's hand edits to vendored files are recorded as scripts/vendor_patches/<family>.patch and
applied by the generator, so regenerating from Transformers 5.26 reproduces the committed tree byte for
byte. native/MANIFEST.json pins every generated file (sha256, verbatim/patched/generated).
"""

import ast
import hashlib
import importlib.metadata
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest


REPO = Path(__file__).resolve().parents[1]
NATIVE = REPO / "gptqmodel" / "models" / "ports" / "native"
SCRIPT = REPO / "scripts" / "vendor_transformers_ports.py"
PATCHES = REPO / "scripts" / "vendor_patches"


def _generator():
    spec = importlib.util.spec_from_file_location("vendor_transformers_ports", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _manifest():
    return json.loads((NATIVE / "MANIFEST.json").read_text())


def _tree():
    return sorted(
        path.relative_to(NATIVE).as_posix()
        for path in NATIVE.rglob("*")
        if path.is_file() and "__pycache__" not in path.parts and path.suffix != ".pyc"
    )


def _patched_files():
    found = set()
    for patch in PATCHES.glob("*.patch"):
        for line in patch.read_text().splitlines():
            if line.startswith("+++ "):
                found.add(line[len("+++ b/"):].strip())
    return found


def test_all_native_modeling_modules_are_package_owned():
    paths = {path.relative_to(NATIVE).as_posix() for path in NATIVE.glob("*/modeling_*.py")}
    generator = _generator()
    assert paths == {f"{family}/modeling_{family}.py" for family in generator.INDEPENDENT_FAMILIES}
    assert paths.isdisjoint(_manifest())


def test_manifest_pins_every_vendored_file():
    generator = _generator()
    manifest = _manifest()
    tree = set(_tree())
    assert tree - set(manifest) == set(generator.HAND_WRITTEN), sorted(tree - set(manifest) - set(generator.HAND_WRITTEN))
    assert not set(manifest) - tree, sorted(set(manifest) - tree)
    for relative, entry in manifest.items():
        digest = hashlib.sha256((NATIVE / relative).read_bytes()).hexdigest()
        assert digest == entry["sha256"], f"{relative} changed without re-recording (run --record-patches)"
    patched = _patched_files()
    assert {k for k, v in manifest.items() if v["status"] == "patched"} == patched
    tokenizer_shims = {
        f"{family}/{filename}"
        for family, providers in generator._TOKENICER_PROVIDERS.items()
        for filename in providers
    }
    assert {k for k, v in manifest.items() if v["status"] == "generated"} == {"auto/_registry.py"} | tokenizer_shims
    assert {v["status"] for v in manifest.values()} <= {"verbatim", "patched", "generated"}


def _transformers_source():
    """The Transformers 5.26 package sources: $GPTQMODEL_TRANSFORMERS_SRC or the installed 5.26.0 wheel."""

    explicit = os.environ.get("GPTQMODEL_TRANSFORMERS_SRC")
    if explicit:
        return Path(explicit)
    try:
        dist = importlib.metadata.distribution("transformers")
    except importlib.metadata.PackageNotFoundError:
        return None
    if dist.version != "5.26.0":
        return None
    source = Path(dist.locate_file("transformers"))
    return source if (source / "models").is_dir() else None


def test_generator_reads_only_the_selected_sources(tmp_path, monkeypatch):
    generator = _generator()
    monkeypatch.setattr(generator, "TASK_TABLES", {"CONFIG": ("configuration_auto", "CONFIG_MAPPING_NAMES")})
    for family in ("first", "second"):
        source = tmp_path / family
        auto = source / "models" / "auto"
        auto.mkdir(parents=True)
        (auto / "auto_mappings.py").write_text(
            'raise AssertionError("executed mapping source")\n'
            'CONFIG_MAPPING_NAMES = OrderedDict([("demo", "DemoConfig")])\n'
            f'SPECIAL_MODEL_TYPE_TO_MODULE_NAME = OrderedDict([("demo", "{family}")])\n'
        )
        (auto / "configuration_auto.py").write_text("")
        model = source / "models" / family
        model.mkdir()
        (model / f"configuration_{family}.py").write_text(
            'raise AssertionError("executed model source")\n__all__ = ["DemoConfig"]\n'
        )
        generator._configure(source, tmp_path / "output")
        assert generator.registry([family])["CONFIG"] == {
            "demo": [f"gptqmodel.models.ports.native.{family}.configuration_{family}", "DemoConfig"]
        }


def test_generator_reproduces_the_committed_tree(tmp_path):
    source = _transformers_source()
    if source is None or not (source / "models").is_dir():
        pytest.skip("Transformers 5.26 source tree not available")
    generator = _generator()
    families = sorted(p.name for p in NATIVE.iterdir() if p.is_dir() and p.name not in {"auto", "__pycache__"})
    runner = """
import runpy
import sys

class BlockTransformers:
    def find_spec(self, fullname, path=None, target=None):
        if fullname == "transformers" or fullname.startswith("transformers."):
            raise AssertionError(f"generator tried to import {fullname}")

sys.meta_path.insert(0, BlockTransformers())
sys.argv = sys.argv[1:]
runpy.run_path(sys.argv[0], run_name="__main__")
"""
    result = subprocess.run(
        [sys.executable, "-c", runner, str(SCRIPT), str(source), str(tmp_path), *families, "--refresh"],
        cwd=REPO, capture_output=True, text=True, timeout=600,
    )
    assert result.returncode == 0, result.stderr[-4000:]
    assert generator.differences(tmp_path, REPO) == []
    generated = sorted(
        path.relative_to(tmp_path.joinpath(*generator.NATIVE_PARTS)).as_posix()
        for path in tmp_path.joinpath(*generator.NATIVE_PARTS).rglob("*")
        if path.is_file() and "__pycache__" not in path.parts
    )
    # Nothing committed beyond the generator's output and the few hand-written package files.
    assert set(_tree()) - set(generated) == set(generator.HAND_WRITTEN) - {"MANIFEST.json"}


def test_native_tokenizer_defaults_resolve_package_classes():
    from gptqmodel.models.ports.native.auto import _local_registry, _registry
    from gptqmodel_torch.tokenization._tokenizer_classes import TOKENIZER_MAPPING_NAMES

    for model_type in _registry.CONFIG.keys() & TOKENIZER_MAPPING_NAMES.keys():
        module, name = _local_registry.TOKENIZER[model_type]
        assert name == TOKENIZER_MAPPING_NAMES[model_type]
        assert module.startswith(("gptqmodel.", "gptqmodel_torch.", "tokenicer.compat."))


def test_generated_registry_has_no_framework_module_paths_and_owns_tokenizers():
    from importlib import import_module

    from gptqmodel.models.ports.native.auto import _local_registry
    from gptqmodel.models.ports.runtime import TokenizersBackend

    tree = ast.parse((NATIVE / "auto" / "_registry.py").read_text())
    framework_modules = [
        node.value
        for node in ast.walk(tree)
        if isinstance(node, ast.Constant)
        and isinstance(node.value, str)
        and node.value.startswith("transformers.")
    ]
    assert framework_modules == []

    backend_entries = {
        model_type: entry
        for model_type, entry in _local_registry.TOKENIZER.items()
        if entry[1] == "TokenizersBackend"
    }
    assert backend_entries
    assert {entry[0] for entry in backend_entries.values()} == {
        "tokenicer.compat.runtime.tokenization"
    }
    for module_name, class_name in backend_entries.values():
        assert getattr(import_module(module_name), class_name) is TokenizersBackend


def test_patches_apply_strictly():
    generator = _generator()
    before = {"m.py": "a\nb\nc\nd\ne\nf\ng\n"}
    after = {"m.py": "a\nb\nc\nD\ne\nf\ng\nh\n"}
    patch = generator.make_patch("fam", before, after)
    files = dict(before)
    assert generator.apply_patch(files, patch, "fam") == {"m.py"}
    assert files == after
    # Upstream drift under a hunk must fail loudly instead of silently mis-applying.
    drifted = {"m.py": "a\nb\nC\nd\ne\nf\ng\n"}
    with pytest.raises(SystemExit, match="does not apply"):
        generator.apply_patch(drifted, patch, "fam")
    with pytest.raises(SystemExit, match="not add or remove"):
        generator.make_patch("fam", before, {"m.py": before["m.py"], "new.py": "x\n"})


def test_vendored_modules_omit_upstream_modular_editing_instructions():
    for path in NATIVE.rglob("*.py"):
        assert "This file was automatically generated from src/transformers/" not in path.read_text(), path

def test_refresh_and_patch_recording_leave_independent_modeling_alone(tmp_path, monkeypatch):
    generator = _generator()
    source = tmp_path / "reference"
    repo = tmp_path / "checkout"
    family = "test_decoder"
    name = "modeling_test_decoder.py"
    reference = source / "models" / family
    reference.mkdir(parents=True)
    (reference / name).write_text("raise RuntimeError('reference only')\n")
    (reference / "configuration_test_decoder.py").write_text("VERSION = 1\n")

    generator._configure(source, repo)
    local = generator.DEST / family / name
    local.parent.mkdir(parents=True)
    local.write_text("IMPLEMENTATION = 'local'\n")
    monkeypatch.setattr(generator, "HAND_WRITTEN", generator.HAND_WRITTEN | {f"{family}/{name}"})
    monkeypatch.setattr(generator, "PATCHES", tmp_path / "patches")

    statuses = generator.vendor(family)
    generator.record_patches([family])
    assert local.read_text() == "IMPLEMENTATION = 'local'\n"
    assert "configuration_test_decoder.py" in statuses
    assert name not in statuses
    assert not list(generator.PATCHES.glob("*.patch"))



def test_generator_routes_activation_bindings_to_standalone():
    source = (
        "from ...activations import ACT2FN\n"
        "if enabled:\n"
        "    from transformers.activations import GELUTanh as TanhGELU\n"
        "from ...cache_utils import DynamicCache\n"
    )
    assert _generator().rewrite(source) == (
        "from gptqmodel_torch.activations import ACT2FN\n"
        "if enabled:\n"
        "    from gptqmodel_torch.activations import GELUTanh as TanhGELU\n"
        "from ...runtime import DynamicCache\n"
    )
