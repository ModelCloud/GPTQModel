# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
import runpy
import subprocess
import sys
from email.parser import BytesParser
from pathlib import Path
from zipfile import ZipFile


def test_standalone_wheel_contains_shared_runtime_and_minimal_dependencies(tmp_path):
    repo = Path(__file__).resolve().parents[1]
    subprocess.run([sys.executable, str(repo / "scripts/build_standalone_wheel.py"), "--out-dir", str(tmp_path)],
                   cwd=tmp_path, check=True)
    wheel, = tmp_path.glob("*-py3-none-any.whl")
    with ZipFile(wheel) as archive:
        files = archive.namelist()
        metadata_path, = [name for name in files if name.endswith(".dist-info/METADATA")]
        metadata = BytesParser().parsebytes(archive.read(metadata_path))
        assert metadata["Name"] == "gptqmodel-torch"
        assert metadata["Version"] == runpy.run_path(str(repo / "gptqmodel/version.py"))["__version__"]
        requirements_lines = [
            line.strip()
            for line in (repo / "requirements.txt").read_text(encoding="utf-8").splitlines()
            if line.strip().startswith("datashoal")
        ]
        assert len(requirements_lines) == 1, requirements_lines
        datashoal_req = requirements_lines[0]
        assert set(metadata.get_all("Requires-Dist")) == {
            "torch>=2.15.0", datashoal_req, 'tokenizers>=0.20; extra == "engram"',
            'timm>=1.0.22; extra == "gemma3n"', 'timm>=1.0.22; extra == "fastvlm"',
        }
        assert datashoal_req == "datashoal==0.1.5"
        assert metadata.get_all("Provides-Extra") == ["engram", "fastvlm", "gemma3n"]
        assert {name.split("/")[0] for name in files} == {"gptqmodel_torch", metadata_path.split("/")[0]}
        sources = {path.relative_to(repo).as_posix(): path for path in (repo / "gptqmodel_torch").rglob("*.py")}
        assert {name for name in files if name.startswith("gptqmodel_torch/")} == sources.keys()
        for name, path in sources.items():
            assert archive.read(name) == path.read_bytes()
        assert archive.read(metadata_path.rsplit("/", 1)[0] + "/licenses/LICENSE") == (repo / "LICENSE").read_bytes()
        for name in ("LICENSE-Apple", "LICENSE-S2", "ACKNOWLEDGEMENTS", "NOTICE"):
            source = repo / "gptqmodel/models/ports/llava_qwen2" / name
            assert archive.read(metadata_path.rsplit("/", 1)[0] + "/licenses/third_party/fastvlm/" + name) == source.read_bytes()
