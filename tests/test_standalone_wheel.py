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

    triton_packages = {"triton", "triton-windows", "pytorch-triton", "pytorch-triton-xpu", "pytorch-triton-rocm"}
    repo = Path(__file__).resolve().parents[1]
    for path in (repo / "pyproject.toml", repo / "scripts/standalone-wheel.toml"):
        config = tomllib.loads(path.read_text(encoding="utf-8"))
        project = config["project"]
        extras = project.get("optional-dependencies", {})
        assert triton_packages.isdisjoint(map(canonicalize_name, extras))
        requirements = [*project.get("dependencies", []), *config["build-system"]["requires"]]
        for group in extras.values():
            requirements.extend(group)
        assert all(canonicalize_name(Requirement(r).name) not in triton_packages for r in requirements)
    for line in (repo / "requirements.txt").read_text(encoding="utf-8").splitlines():
        if line.strip() and not line.lstrip().startswith("#"):
            assert canonicalize_name(Requirement(line).name) not in triton_packages


def test_core_import_and_inference_without_triton():
    script = """
import sys
sys.modules["triton"] = None
import torch
from types import SimpleNamespace
from gptqmodel import GPTQModel
from gptqmodel.nn_modules.qlinear.bitsandbytes_cuda import dequantize_4bit
from gptqmodel.nn_modules.qlinear.w4a_cuda import fp8_pack, unpack_int4_to_e4m3
from gptqmodel.utils.fp8_block_cuda import fp8_block_decode, fp8_block_decode_supported
from gptqmodel_torch.qwen_delta import unit_lower_solve
from gptqmodel.quantization.rotation.hadamard_utils import matmul_hadU_cuda

state = SimpleNamespace(shape=(1, 2), dtype=torch.float32, code=torch.arange(16),
                        blocksize=64, absmax=torch.tensor([2.]))
torch.testing.assert_close(dequantize_4bit(torch.tensor([0x12], dtype=torch.uint8), state),
                           torch.tensor([[2., 4.]]))
system = torch.eye(16)
rhs = torch.ones(16, 2)
torch.testing.assert_close(unit_lower_solve(system, rhs), rhs)
if torch.cuda.is_available() and torch.version.hip is None:
    x = torch.ones(1, 16, device="cuda")
    factor = torch.eye(2, device=x.device)
    y = matmul_hadU_cuda(x, factor, 2, portable=True)
    torch.testing.assert_close(y.view(2, 8)[:, 0], x.new_full((2,), 2))
    if torch.cuda.get_device_capability() >= (8, 0):
        from gptqmodel.nn_modules.qlinear._packed_cuda import decode

        groups = x.new_zeros(32, dtype=torch.int32)
        for bits in (2, 4, 8):
            word = sum(1 << shift for shift in range(0, 32, bits))
            weights = groups.new_full((bits, 32), word)
            result = decode(x.dtype, weights, x.new_ones((1, 32)), groups.new_zeros((1, bits)), groups, bits)
            torch.testing.assert_close(result, x.new_ones((32, 32)))
    if torch.cuda.get_device_capability() >= (8, 9):
        from gptqmodel.quantization.awq.quantize.clip_cuda import try_clip_cuda
        from gptqmodel.utils.macaq_triton import dequantize_mxfp4, quantize_mxfp4
        from gptqmodel.utils.nvfp4_triton import mxfp8_w8a16_linear, nvfp4_w4a16_linear
        from gptqmodel.quantization.awq.modules.dequant import awq_dequantize
        from gptqmodel.quantization.paro.modules.dequant import paro_dequantize

        row = x.new_ones((1, 128), dtype=torch.float16)
        clipped = row.clone()
        assert try_clip_cuda(clipped, row.new_full((1, 1, 1), 0.5))
        torch.testing.assert_close(clipped, row * 0.5)
        packed, exponents = quantize_mxfp4(row)
        torch.testing.assert_close(dequantize_mxfp4(packed, exponents, 128), row.float())
        # E2M1 code 2 and E4M3 code 56 both represent one.
        weights = row.new_full((16, 64), 0x22, dtype=torch.uint8)
        factors = weights.new_full((16, 8), 56)
        torch.testing.assert_close(nvfp4_w4a16_linear(row, weights, factors), row.new_full((1, 16), 128))
        mx_codes = weights.new_full((16, 128), 56)
        mx_scales = weights.new_full((16, 4), 127)
        torch.testing.assert_close(mxfp8_w8a16_linear(row, mx_codes, mx_scales), row.new_full((1, 16), 128))
        words = weights.new_full((128, 4), 0x11111111, dtype=torch.int32)
        for decode in (awq_dequantize, paro_dequantize):
            dense = decode(words, row.new_ones((1, 32)), words.new_zeros((1, 4)))
            torch.testing.assert_close(dense, row.new_ones((128, 32)))
        q, scales = fp8_pack(x.half())
        torch.testing.assert_close(q.float() * scales[:, None], x)
        words = torch.full((1, 16), 0x11111111, device=x.device, dtype=torch.int32)
        codes = torch.empty((8, 16), device=x.device, dtype=q.dtype)
        unpack_int4_to_e4m3(words, codes)
        torch.testing.assert_close(codes.float(), x.new_full(codes.shape, -7))
        scale = x.new_full((1, 1), 2)
        if fp8_block_decode_supported(codes, scale, fp8_format="float8_e4m3fn",
                                      block_size=(8, 16), dtype=x.dtype):
            decoded = fp8_block_decode(codes, scale, block_size=(8, 16), inverse=False, dtype=x.dtype)
            torch.testing.assert_close(decoded, x.new_full(codes.shape, -14))
"""
    subprocess.run([sys.executable, "-c", script], check=True, cwd=Path(__file__).resolve().parents[1])
