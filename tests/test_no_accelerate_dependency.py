# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""GPT-QModel runs with Accelerate absent (#6471).

The subprocess blocks ``accelerate`` (``sys.modules["accelerate"] = None``)
before transformers is imported, so transformers reports it unavailable and
any ``import accelerate`` raises, exactly as on a host without it.
"""

import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pcre
import pytest
import torch


REPO = Path(__file__).resolve().parents[1]
DENSE_MODEL = "/monster/data/model/Qwen2.5-0.5B-Instruct"
_ACCELERATE_IMPORT = pcre.compile(r"^\s*(from accelerate|import accelerate)\b")


def _run_blocked(body: str) -> subprocess.CompletedProcess:
    script = textwrap.dedent(
        """
        import sys
        sys.modules["accelerate"] = None
        from transformers.utils import is_accelerate_available
        assert not is_accelerate_available(), "accelerate must look absent"
        """
    ) + textwrap.dedent(body) + textwrap.dedent(
        """
        assert sys.modules.get("accelerate") is None, "something imported accelerate"
        print("NO_ACCELERATE_OK")
        """
    )
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(REPO), env.get("PYTHONPATH")]))
    return subprocess.run(
        [sys.executable, "-c", script],
        cwd=str(REPO),
        env=env,
        capture_output=True,
        text=True,
        timeout=1800,
    )


def _assert_ok(result: subprocess.CompletedProcess) -> str:
    assert result.returncode == 0 and "NO_ACCELERATE_OK" in result.stdout, (
        f"exit={result.returncode}\nstdout:\n{result.stdout[-4000:]}\nstderr:\n{result.stderr[-4000:]}"
    )
    return result.stdout


def test_gptqmodel_imports_without_accelerate():
    _assert_ok(
        _run_blocked(
            """
            import gptqmodel
            import gptqmodel.weight_loader
            import gptqmodel.utils.model
            import gptqmodel.utils.offload
            import gptqmodel.utils.looper_helpers
            import gptqmodel.looper.module_looper
            import gptqmodel.looper.stage_inputs_capture
            import gptqmodel.models.loader
            import gptqmodel.quantization.awq.utils.utils
            import gptqmodel.utils.ebss
            """
        )
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.skipif(not os.path.isdir(DENSE_MODEL), reason=f"{DENSE_MODEL} is not available")
def test_dense_load_and_generate_without_accelerate():
    stdout = _assert_ok(
        _run_blocked(
            f"""
            from gptqmodel import GPTQModel

            model = GPTQModel.load({DENSE_MODEL!r}, device="cuda:0")
            assert {{str(p.device) for p in model.model.parameters()}} == {{"cuda:0"}}
            inputs = model.tokenizer("The capital of France is", return_tensors="pt").to(model.device)
            out = model.generate(**inputs, max_new_tokens=4, do_sample=False)
            assert out.shape[-1] == inputs["input_ids"].shape[-1] + 4
            print("GENERATED:", model.tokenizer.decode(out[0], skip_special_tokens=True))
            """
        )
    )
    assert "GENERATED:" in stdout


def test_library_source_has_no_accelerate_import():
    offenders = []
    for path in sorted((REPO / "gptqmodel").rglob("*.py")):
        if (REPO / "gptqmodel" / "models" / "ports") in path.parents:
            continue
        for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            if _ACCELERATE_IMPORT.match(line):
                offenders.append(f"{path.relative_to(REPO)}:{lineno}: {line.strip()}")
    assert not offenders, "accelerate imports remain:\n" + "\n".join(offenders)


def test_requirements_do_not_list_accelerate():
    for requirements in [REPO / "requirements.txt", *sorted((REPO / "requirements").glob("*.txt"))]:
        for line in requirements.read_text(encoding="utf-8").splitlines():
            name = pcre.split(r"[<>=!~\[;\s]", line.strip(), maxsplit=1)[0].lower()
            assert name != "accelerate", f"{requirements.relative_to(REPO)} still requires accelerate: {line}"
