# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Build the standalone Torch distribution from the shared runtime sources."""

import argparse
import runpy
import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory


_ROOT = Path(__file__).resolve().parents[1]


def build_wheel(destination):
    destination = Path(destination).resolve()
    destination.mkdir(parents=True, exist_ok=True)
    version = runpy.run_path(str(_ROOT / "gptqmodel_torch" / "version.py"))["__version__"]
    with TemporaryDirectory() as temp:
        stage = Path(temp)
        package = _ROOT / "gptqmodel_torch"
        # Python modules and the native sources compiled on first use.
        sources = list(package.rglob("*.py"))
        for directory in (package / "csrc", package / "linalg" / "csrc"):
            sources.extend(path for pattern in ("*.cu", "*.cuh", "*.h") for path in directory.glob(pattern))
        for module in sources:
            target = stage / module.relative_to(_ROOT)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(module, target)
        shutil.copyfile(_ROOT / "LICENSE", stage / "LICENSE")
        notices = stage / "third_party/fastvlm"
        notices.mkdir(parents=True)
        source = _ROOT / "gptqmodel/models/ports/llava_qwen2"
        for name in ("LICENSE-Apple", "LICENSE-S2", "ACKNOWLEDGEMENTS", "NOTICE"):
            shutil.copyfile(source / name, notices / name)
        llada_notice = stage / "third_party/llada2/NOTICE"
        llada_notice.parent.mkdir(parents=True)
        shutil.copyfile(_ROOT / "gptqmodel/models/ports/llada2/NOTICE", llada_notice)
        notices = stage / "third_party/openvla"
        notices.mkdir(parents=True)
        for name in ("LICENSE", "NOTICE"):
            shutil.copyfile(_ROOT / "gptqmodel/models/ports/openvla" / name, notices / name)
        for name in ("tokenization", "defusing"):
            notices = stage / "third_party" / name
            notices.mkdir()
            shutil.copyfile(package / name / "NOTICE", notices / "NOTICE")
            for license_file in (package / name).glob("LICENSE*"):
                shutil.copyfile(license_file, notices / license_file.name)
        shutil.copyfile(_ROOT / "scripts" / "standalone-wheel.toml", stage / "pyproject.toml")
        (stage / "VERSION").write_text(version + "\n", encoding="utf-8")
        subprocess.run(
            [sys.executable, "-c", "import sys; from setuptools.build_meta import build_wheel; build_wheel(sys.argv[1])",
             str(destination)],
            cwd=stage, check=True,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=Path("dist"))
    build_wheel(parser.parse_args().out_dir)
