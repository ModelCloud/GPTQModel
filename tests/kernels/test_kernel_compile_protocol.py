# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Every registered kernel declares its compile/graph capability.

The declarations live in the kernel modules (`SUPPORTS_COMPILE_LEVEL` and
`SUPPORTS_GRAPH_CAPTURE`); this test is the registry that keeps them honest:

* every registered kernel declares both, explicitly (no silent inheritance);
* a `CUDAGRAPH` or `SUPPORTS_GRAPH_CAPTURE=True` claim cannot coexist with a
  host-sync / host-transfer / device-address construct in that kernel's own
  `forward`;
* a `SUPPORTS_COMPILE=True` policy claim implies at least `DYNAMO`;
* a kernel that reaches `INDUCTOR` (the documented bar for a compiled decode
  win) either opts into the #4669 policy or records the measured loss in
  `SUPPORTS_COMPILE_EAGER_REASON`, so the two declarations cannot drift apart
  (#4984);
* `docs/kernel-compile-matrix.md` lists exactly the registered kernels and
  matches their declarations.

The per-family `test_kernel_compile_levels_*.py` files re-measure the level on
real hardware; this file checks the declaration surface and its static
consistency.
"""

import subprocess
import sys
import textwrap
from pathlib import Path

import pytest
import torch

from gptqmodel.models._const import DEVICE
from gptqmodel.nn_modules.qlinear._compile_support import (
    COMPILE_LEVEL,
    COMPILE_POLICY_FLOOR,
    compile_level,
    compile_policy_is_justified,
    compile_policy_reason,
    describe_kernel,
    graph_capture_safe,
    supports_compiled_generation,
)
from tests.kernels.compile_probe import graph_unsafe_constructs, protocol_kernels


MATRIX = Path(__file__).resolve().parents[2] / "docs" / "kernel-compile-matrix.md"

pytestmark = [pytest.mark.cpu]


def _kernels():
    return protocol_kernels()


def test_every_registered_kernel_declares_both_attributes():
    missing = [
        cls.__name__
        for cls in _kernels()
        if "SUPPORTS_COMPILE_LEVEL" not in cls.__dict__
        or "SUPPORTS_GRAPH_CAPTURE" not in cls.__dict__
    ]

    assert not missing, (
        "these kernels do not declare SUPPORTS_COMPILE_LEVEL and "
        "SUPPORTS_GRAPH_CAPTURE in their own class body: "
        + ", ".join(missing)
        + ". Measure the forward with tests/kernels/compile_probe.py and declare "
        "the result (see docs/kernel-compile-matrix.md)."
    )


def test_declared_levels_are_compile_levels():
    for cls in _kernels():
        value = cls.__dict__.get("SUPPORTS_COMPILE_LEVEL")
        assert isinstance(value, COMPILE_LEVEL), (
            f"{cls.__name__}.SUPPORTS_COMPILE_LEVEL must be a COMPILE_LEVEL, "
            f"got {type(value).__name__}"
        )
        assert type(cls.__dict__.get("SUPPORTS_GRAPH_CAPTURE")) is bool, (
            f"{cls.__name__}.SUPPORTS_GRAPH_CAPTURE must be a bool"
        )


def test_cpu_capable_kernels_do_not_declare_a_cuda_graph_cpu_level():
    """A CPU level above INDUCTOR cannot be measured: CUDA graphs are CUDA-only.

    ``mode="reduce-overhead"`` captures a CUDA graph, which has no CPU
    equivalent, so a kernel that can run on CPU must record its CPU ceiling as
    at most ``INDUCTOR`` (or a per-device override). Without this, a
    CPU-resident caller reads ``CUDAGRAPH`` and asks for a backend that cannot
    exist on its device.
    """

    offenders = []
    for cls in _kernels():
        devices = getattr(cls, "SUPPORTS_DEVICES", None)
        if not devices or DEVICE.CPU not in devices:
            continue
        level = compile_level(cls, device_type="cpu")
        if level > COMPILE_LEVEL.INDUCTOR:
            offenders.append(f"{cls.__name__}={level.name}")

    assert not offenders, (
        "these CPU-capable kernels declare a CUDA-graph CPU level, which cannot "
        "be measured on a CPU: " + ", ".join(offenders) + ". Record the CPU "
        "ceiling in SUPPORTS_COMPILE_LEVEL_BY_DEVICE={'cpu': ...}."
    )


@pytest.mark.parametrize("cls", _kernels(), ids=lambda cls: cls.__name__)
def test_capture_claims_have_no_host_sync_in_forward(cls):
    claims_capture = graph_capture_safe(cls) or compile_level(cls) >= COMPILE_LEVEL.CUDAGRAPH
    if not claims_capture:
        pytest.skip("kernel does not claim graph capture")

    unsafe = graph_unsafe_constructs(cls)
    assert not unsafe, (
        f"{cls.__name__} claims CUDA-graph capture safety, but its own forward "
        f"contains: {', '.join(unsafe)}. A capture cannot cross a host sync or "
        "transfer; lower the declaration or move the call out of forward."
    )


@pytest.mark.parametrize("cls", _kernels(), ids=lambda cls: cls.__name__)
def test_compiled_generation_claim_is_traceable(cls):
    if not getattr(cls, "SUPPORTS_COMPILE", False):
        pytest.skip("kernel does not opt into compiled generation")
    if compile_level(cls) is COMPILE_LEVEL.NOT_APPLICABLE:
        # MLX/TTNN/XLA kernels are not torch modules; their own compiler owns
        # the graph, so the torch-compile policy flag does not apply.
        pytest.skip("kernel is not a torch module")
    assert compile_level(cls) >= COMPILE_LEVEL.DYNAMO, (
        f"{cls.__name__} sets SUPPORTS_COMPILE=True (compiling is not a "
        "pessimization) but declares a level below DYNAMO, so the compiled "
        "generation path would pay for graph fragments."
    )


@pytest.mark.parametrize("cls", _kernels(), ids=lambda cls: cls.__name__)
def test_compile_capable_kernels_pair_the_policy_with_a_reason(cls):
    """A traceable kernel cannot opt out of compiled generation for free (#4984).

    ``SUPPORTS_COMPILE_LEVEL >= INDUCTOR`` is the documented bar for "a
    compiled decode can pay off". Keeping the #4669 policy off from there is
    allowed (eager really can be faster), but the measured loss has to be
    recorded next to the declaration, otherwise the two answers drift apart and
    a trace-clean kernel stays 2-9x slower by default.
    """

    level = max(compile_level(cls), compile_level(cls, device_type="cpu"))
    if level < COMPILE_POLICY_FLOOR:
        pytest.skip("kernel does not reach the compiled-generation policy floor")

    reason = compile_policy_reason(cls)
    if supports_compiled_generation(cls):
        assert reason is None, (
            f"{cls.__name__} opts into compiled generation but still carries "
            f"SUPPORTS_COMPILE_EAGER_REASON={reason!r}; drop the stale reason."
        )
    else:
        assert reason, (
            f"{cls.__name__} declares {level.name} (>= "
            f"{COMPILE_POLICY_FLOOR.name}) but keeps SUPPORTS_COMPILE=False. "
            "Record the measured loss in SUPPORTS_COMPILE_EAGER_REASON, or opt "
            "the kernel in when a compiled static-cache decode is faster."
        )
    assert compile_policy_is_justified(cls)


def _matrix_rows():
    rows = {}
    for line in MATRIX.read_text(encoding="utf-8").splitlines():
        if not line.startswith("| `"):
            continue
        cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
        kernel = cells[0].strip("`")
        rows[kernel] = {
            "module": cells[1].strip("`"),
            "level": cells[2].strip("`"),
            "level_cpu": cells[3].strip("`"),
            "graph_capture": cells[4].lower() == "yes",
            "compiled_generation": cells[5].lower() == "yes",
            "compiled_generation_reason": None if cells[6] == "-" else cells[6],
        }
    return rows


def test_docs_matrix_matches_the_declarations():
    rows = _matrix_rows()
    declared = {cls.__name__: describe_kernel(cls) for cls in _kernels()}

    assert set(rows) == set(declared), (
        "docs/kernel-compile-matrix.md is out of sync with the registry; "
        f"missing={sorted(set(declared) - set(rows))} "
        f"stale={sorted(set(rows) - set(declared))}. "
        "Regenerate it with `python -m tests.kernels.gen_compile_matrix`."
    )
    for name, row in rows.items():
        want = declared[name]
        assert row["module"] == want["module"].replace(
            "gptqmodel.nn_modules.qlinear.", ""
        ), (
            f"{name}: docs module is {row['module']}, kernel lives in "
            f"{want['module']}"
        )
        assert row["level"] == want["compile_level"], (
            f"{name}: docs say {row['level']}, kernel declares {want['compile_level']}"
        )
        assert row["level_cpu"] == want["compile_level_cpu"], (
            f"{name}: docs CPU level is {row['level_cpu']}, kernel declares "
            f"{want['compile_level_cpu']}"
        )
        assert row["graph_capture"] is want["graph_capture"], (
            f"{name}: docs graph capture is stale"
        )
        assert row["compiled_generation"] is want["compiled_generation"], (
            f"{name}: docs compiled-generation policy is stale"
        )
        assert row["compiled_generation_reason"] == want["compiled_generation_reason"], (
            f"{name}: docs policy reason is stale"
        )


def test_registry_does_not_depend_on_triton_being_installed():
    """The docs matrix lists every shipped kernel, so the registry must too.

    ``ParoTritonLinear`` used to import its Triton GEMM at module scope, so on a
    host without Triton the class never registered and the matrix check failed
    with ``stale=['ParoTritonLinear']``. Block Triton in a fresh interpreter and
    require the kernel to register and report itself unavailable instead.
    """

    script = textwrap.dedent(
        """
        import sys
        sys.modules["triton"] = None
        from gptqmodel.utils import importer
        from gptqmodel.nn_modules.qlinear.paro_triton import ParoTritonLinear
        names = {cls.__name__ for cls in importer._registry_kernel_classes()}
        assert "ParoTritonLinear" in names, sorted(names)
        ok, err = ParoTritonLinear.validate_once()
        assert ok is False and isinstance(err, ImportError), (ok, err)
        """
    )
    result = subprocess.run(
        [sys.executable, "-c", script],
        cwd=Path(__file__).resolve().parents[2],
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert result.returncode == 0, result.stdout + result.stderr


class _CommentOnlyKernel(torch.nn.Module):
    def forward(self, x):
        # The native quantizer reads data_ptr() and may call .item() for a log;
        # a comment must not be mistaken for an executed host transfer.
        return x + 1


class _StringLiteralKernel(torch.nn.Module):
    def forward(self, x):
        raise RuntimeError("this branch would call .cpu() or data_ptr()")
        return x + 1


class _HostSyncKernel(torch.nn.Module):
    def forward(self, x):
        return x + x.item()


def test_static_scan_ignores_comments_and_strings():
    assert graph_unsafe_constructs(_CommentOnlyKernel) == []
    assert graph_unsafe_constructs(_StringLiteralKernel) == []


def test_static_scan_still_finds_executed_host_sync():
    found = graph_unsafe_constructs(_HostSyncKernel)
    assert any(".item()" in item for item in found), found
