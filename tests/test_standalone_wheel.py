# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
import runpy
import subprocess
import sys
from email.parser import BytesParser
from pathlib import Path
from zipfile import ZipFile

from packaging.requirements import Requirement
from packaging.utils import canonicalize_name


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
        assert metadata["Version"] == runpy.run_path(str(repo / "gptqmodel_torch/version.py"))["__version__"]
        expected_base_names = {
            "torch", "datashoal", "packaging", "pypcre", "logbar",
            "tokenicer",
        }
        lines = (repo / "requirements.txt").read_text(encoding="utf-8").splitlines()
        main_requirements = {}
        for line in lines:
            if line.strip() and not line.lstrip().startswith("#"):
                requirement = Requirement(line)
                main_requirements[canonicalize_name(requirement.name)] = requirement
        assert "tqdm" not in main_requirements
        expected_extras = {
            'timm>=1.0.22; extra == "gemma3n"', 'timm>=1.0.22; extra == "fastvlm"',
            'sacremoses>=0.2; extra == "moses"', 'rjieba; extra == "roformer"',
        }
        assert set(map(Requirement, metadata.get_all("Requires-Dist"))) == {
            *(main_requirements[name] for name in expected_base_names), *map(Requirement, expected_extras),
        }
        assert set(metadata.get_all("Provides-Extra")) == {"engram", "fastvlm", "gemma3n", "moses", "roformer"}
        assert {name.split("/")[0] for name in files} == {"gptqmodel_torch", metadata_path.split("/")[0]}
        package = repo / "gptqmodel_torch"
        sources = {
            path.relative_to(repo).as_posix(): path
            for path in package.rglob("*")
            if path.is_file() and path.suffix in {".py", ".cu", ".cuh", ".h"}
        }
        assert {name for name in files if name.startswith("gptqmodel_torch/")} == sources.keys()
        for name, path in sources.items():
            assert archive.read(name) == path.read_bytes()
        assert archive.read(metadata_path.rsplit("/", 1)[0] + "/licenses/LICENSE") == (repo / "LICENSE").read_bytes()
        for name in ("LICENSE-Apple", "LICENSE-S2", "ACKNOWLEDGEMENTS", "NOTICE"):
            source = repo / "gptqmodel/models/ports/llava_qwen2" / name
            assert archive.read(metadata_path.rsplit("/", 1)[0] + "/licenses/third_party/fastvlm/" + name) == source.read_bytes()
        for name, licenses in {
            "tokenization": ("LICENSE", "LICENSE-tiktoken", "NOTICE"),
            "defusing": ("LICENSE", "NOTICE"),
        }.items():
            for filename in licenses:
                source = repo / "gptqmodel_torch" / name / filename
                archived = metadata_path.rsplit("/", 1)[0] + f"/licenses/third_party/{name}/{filename}"
                assert archive.read(archived) == source.read_bytes()


def test_distributions_do_not_request_triton():
    import tomllib

    repo = Path(__file__).resolve().parents[1]
    for path in (repo / "pyproject.toml", repo / "scripts/standalone-wheel.toml"):
        config = tomllib.loads(path.read_text(encoding="utf-8"))
        project = config["project"]
        extras = project.get("optional-dependencies", {})
        assert "triton" not in extras
        requirements = [*project.get("dependencies", []), *config["build-system"]["requires"]]
        for group in extras.values():
            requirements.extend(group)
        assert all(canonicalize_name(Requirement(r).name) != "triton" for r in requirements)
    for line in (repo / "requirements.txt").read_text(encoding="utf-8").splitlines():
        if line.strip() and not line.lstrip().startswith("#"):
            assert canonicalize_name(Requirement(line).name) != "triton"


def test_core_import_and_inference_without_triton():
    script = """
import sys
sys.modules["triton"] = None
import torch
from gptqmodel import GPTQModel
from gptqmodel_torch.qwen_delta import unit_lower_solve
from gptqmodel.quantization.rotation.hadamard_utils import matmul_hadU_cuda

system = torch.eye(16)
rhs = torch.ones(16, 2)
torch.testing.assert_close(unit_lower_solve(system, rhs), rhs)
if torch.cuda.is_available() and torch.version.hip is None:
    x = torch.ones(1, 16, device="cuda")
    factor = torch.eye(2, device=x.device)
    y = matmul_hadU_cuda(x, factor, 2, portable=True)
    torch.testing.assert_close(y.view(2, 8)[:, 0], x.new_full((2,), 2))
"""
    subprocess.run([sys.executable, "-c", script], check=True, cwd=Path(__file__).resolve().parents[1])
