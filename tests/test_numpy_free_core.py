# SPDX-License-Identifier: Apache-2.0
"""Guards the NumPy-free core: no direct imports, and graceful degradation.

GPT-QModel is moving toward installs where NumPy is not guaranteed. The modules
listed here must not import NumPy at all, and the checkpoint RNG capture must
tolerate its absence while remaining byte-identical when it is present.
"""

import ast
import builtins
import math
import sys
from pathlib import Path

import pytest
import torch


REPO_ROOT = Path(__file__).resolve().parent.parent

NUMPY_FREE_MODULES = (
    "gptqmodel/utils/tensor.py",
    "gptqmodel/utils/loading.py",
    "gptqmodel/utils/audio.py",
    "gptqmodel/utils/marlin.py",
    "gptqmodel/nn_modules/qlinear/__init__.py",
    "gptqmodel/nn_modules/qlinear/qqq.py",
    "gptqmodel/nn_modules/qlinear/marlin.py",
    "gptqmodel/quantization/rco.py",
    "gptqmodel/looper/gptq_checkpoint.py",
    "gptqmodel/looper/gsq_training_model.py",
    "gptqmodel/models/loader.py",
    "gptqmodel/utils/model.py",
    "gptqmodel/utils/offload.py",
    "gptqmodel/utils/exl3_projection_checkpoint.py",
    "gptqmodel/utils/calibration.py",
)


def _numpy_import_nodes(tree: ast.AST) -> list[ast.AST]:
    found = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            if any(alias.name.split(".")[0] == "numpy" for alias in node.names):
                found.append(node)
        elif isinstance(node, ast.ImportFrom) and node.module:
            if node.module.split(".")[0] == "numpy":
                found.append(node)
    return found


def _catches_module_not_found(handler: ast.ExceptHandler) -> bool:
    target = handler.type
    if target is None:
        return True  # bare except: still degrades instead of failing import
    names = target.elts if isinstance(target, ast.Tuple) else [target]
    return any(isinstance(item, ast.Name) and item.id == "ModuleNotFoundError" for item in names)


def test_base_requirements_do_not_declare_numpy() -> None:
    requirements = (REPO_ROOT / "requirements.txt").read_text(encoding="utf-8")
    declared = [
        line.split(";")[0].strip().lower()
        for line in requirements.splitlines()
        if line.strip() and not line.strip().startswith("#")
    ]
    assert not any(name.startswith("numpy") for name in declared), declared


def test_numpy_is_declared_by_the_optional_extras() -> None:
    tomllib = pytest.importorskip("tomllib")
    data = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    extras = data["project"]["optional-dependencies"]
    # `bitblas` is withdrawn for CUDA 13 (issue #6380), so it no longer
    # declares NumPy; `bitblas` itself still provides NumPy at runtime.
    for extra in ("gguf", "mlx"):
        assert any(dep.lower().startswith("numpy") for dep in extras[extra]), extra


@pytest.mark.parametrize(
    "relative_path",
    (
        "gptqmodel/utils/loading.py",
        "gptqmodel/models/loader.py",
        "gptqmodel/looper/paro_processor.py",
        "gptqmodel/nn_modules/qlinear/fp8.py",
    ),
)
def test_optional_numpy_modules_are_not_imported_eagerly(relative_path: str) -> None:
    """The core must not import the NumPy-backed GGUF/MLX modules at module scope."""
    optional_modules = (
        "qlinear.gguf",
        "internal_gguf",
        "qlinear.mlx",
        "mlx_paro",
        "mlx_packing",
        "mlx_bitsandbytes",
        "rco_mlx",
    )
    tree = ast.parse((REPO_ROOT / relative_path).read_text(encoding="utf-8"))
    offenders = []
    for node in tree.body:
        if isinstance(node, ast.ImportFrom) and node.module:
            if any(name in node.module for name in optional_modules):
                offenders.append((node.lineno, node.module))
        elif isinstance(node, ast.Import):
            offenders.extend(
                (node.lineno, alias.name)
                for alias in node.names
                if any(name in alias.name for name in optional_modules)
            )
    assert not offenders, f"{relative_path} imports an optional NumPy module eagerly: {offenders}"


@pytest.mark.parametrize("relative_path", NUMPY_FREE_MODULES)
def test_module_scope_has_no_numpy_import(relative_path: str) -> None:
    path = REPO_ROOT / relative_path
    tree = ast.parse(path.read_text(encoding="utf-8"))
    offenders = []
    for node in tree.body:
        if isinstance(node, ast.Import):
            offenders.extend(alias.name for alias in node.names if alias.name.split(".")[0] == "numpy")
        elif isinstance(node, ast.ImportFrom) and node.module:
            if node.module.split(".")[0] == "numpy":
                offenders.append(node.module)
    assert not offenders, f"{relative_path} still imports numpy at module scope: {offenders}"


@pytest.mark.parametrize("relative_path", NUMPY_FREE_MODULES)
def test_function_local_numpy_imports_are_guarded(relative_path: str) -> None:
    """A lazy NumPy probe is only allowed behind ``except ModuleNotFoundError``."""
    tree = ast.parse((REPO_ROOT / relative_path).read_text(encoding="utf-8"))
    guarded = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Try) and any(_catches_module_not_found(h) for h in node.handlers):
            for child in ast.walk(node):
                guarded.add(id(child))
    unguarded = [node for node in _numpy_import_nodes(tree) if id(node) not in guarded and node not in tree.body]
    assert not unguarded, (
        f"{relative_path} imports numpy without a ModuleNotFoundError guard at "
        f"line(s) {[node.lineno for node in unguarded]}"
    )


def test_checkpoint_rng_capture_round_trips_when_numpy_is_present() -> None:
    pytest.importorskip("numpy")
    from gptqmodel.looper.gptq_checkpoint import _capture_numpy_rng, _restore_numpy_rng

    saved = _capture_numpy_rng()
    assert saved is not None
    assert _restore_numpy_rng(saved) is True


def test_checkpoint_rng_capture_degrades_without_numpy(monkeypatch) -> None:
    from gptqmodel.looper.gptq_checkpoint import _capture_numpy_rng, _restore_numpy_rng

    # The capture only consults sys.modules; it never imports NumPy.
    monkeypatch.delitem(sys.modules, "numpy", raising=False)
    assert _capture_numpy_rng() is None
    # A checkpoint captured with NumPy cannot be verified without it.
    assert _restore_numpy_rng(("MT19937", [1, 2, 3, 624], 0, 0, 0.0)) is False


def test_tensor_bytes_matches_numpy_tobytes() -> None:
    pytest.importorskip("numpy")
    from gptqmodel.utils.tensor import tensor_bytes

    tensor = torch.arange(-32, 32, dtype=torch.int16)
    assert tensor_bytes(tensor) == tensor.numpy().tobytes()
    assert tensor_bytes(torch.tensor([], dtype=torch.uint8)) == b""
    assert tensor_bytes(torch.arange(16)[3:9]) == torch.arange(16)[3:9].numpy().tobytes()
    assert tensor_bytes(torch.randn(4, 4, dtype=torch.bfloat16)).__len__() == 32


def test_tensor_bytes_does_not_import_numpy(monkeypatch) -> None:
    from gptqmodel.utils.tensor import tensor_bytes

    real_import = builtins.__import__

    def blocked(name, *args, **kwargs):
        if name == "numpy" or name.startswith("numpy."):
            raise ModuleNotFoundError("No module named 'numpy'")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", blocked)
    tensor = torch.arange(8, dtype=torch.uint8)
    assert tensor_bytes(tensor) == bytes(range(8))


@pytest.mark.parametrize("bits", [4, 8])
def test_marlin_zero_points_do_not_import_numpy(monkeypatch, bits: int) -> None:
    from gptqmodel.utils import marlin as marlin_utils

    real_import = builtins.__import__

    def blocked(name, *args, **kwargs):
        if name == "numpy" or name.startswith("numpy."):
            raise ModuleNotFoundError("No module named 'numpy'")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", blocked)

    size_k, size_n = 16, 128
    pack_factor = 32 // bits
    mask = (1 << bits) - 1
    torch.manual_seed(20261231 + bits)
    logical = torch.randint(0, mask + 1, (size_k, size_n), dtype=torch.int32)
    # Row 0 saturates every lane so bit 31 is set in every packed word.
    logical[0, :] = mask

    source_map = marlin_utils._marlin_zero_point_source_map(bits, awq=False)
    expected_rows = []
    for row in logical.tolist():
        words = []
        for col in range(0, size_n, pack_factor):
            word = 0
            for lane in range(pack_factor):
                out_col = col + lane
                src_col = (out_col // 64) * 64 + source_map[out_col % 64]
                word |= (row[src_col] & mask) << (lane * bits)
            if word >= (1 << 31):
                word -= 1 << 32
            words.append(word)
        expected_rows.append(words)
    expected = torch.tensor(expected_rows, dtype=torch.int32)

    packed = marlin_utils.marlin_zero_points(logical, size_k, size_n, bits)
    assert torch.equal(packed, expected)
    assert bool((packed[0] == -1).all())

    awq_source_map = marlin_utils._marlin_zero_point_source_map(bits, awq=True)
    awq_packed = torch.empty((size_k, size_n // pack_factor), dtype=torch.int32)
    for col in range(size_n // pack_factor):
        word = torch.zeros(size_k, dtype=torch.int32)
        for lane in range(pack_factor):
            word = word | (logical[:, col * pack_factor + lane] << (lane * bits))
        awq_packed[:, col] = word

    awq_expected_rows = []
    for row in logical.tolist():
        words = []
        for col in range(0, size_n, pack_factor):
            word = 0
            for lane in range(pack_factor):
                out_col = col + lane
                src_col = (out_col // 64) * 64 + awq_source_map[out_col % 64]
                word |= (row[src_col] & mask) << (lane * bits)
            if word >= (1 << 31):
                word -= 1 << 32
            words.append(word)
        awq_expected_rows.append(words)
    awq_expected = torch.tensor(awq_expected_rows, dtype=torch.int32)

    converted = marlin_utils.awq_to_marlin_zero_points(awq_packed, size_k, size_n, bits)
    assert torch.equal(converted, awq_expected)
    assert bool((converted[0] == -1).all())

    if torch.cuda.is_available():
        packed_cuda = marlin_utils.marlin_zero_points(logical.cuda(), size_k, size_n, bits)
        assert torch.equal(packed_cuda.cpu(), packed)
        converted_cuda = marlin_utils.awq_to_marlin_zero_points(
            awq_packed.cuda(), size_k, size_n, bits
        )
        assert torch.equal(converted_cuda.cpu(), converted)


def _reference_dp(gained: torch.Tensor, steps: list[list[int]], budget: int) -> torch.Tensor:
    """Pure-Python DP used as an independent oracle (no NumPy, no Torch ops)."""
    n_layers, n_options = gained.shape
    neg_inf = float("-inf")
    table = [neg_inf] * (budget + 1)
    table[0] = 0.0
    choice = [[0] * (budget + 1) for _ in range(n_layers)]
    for layer in range(n_layers):
        updated = [neg_inf] * (budget + 1)
        for option in range(n_options):
            step = steps[layer][option]
            if step > budget:
                continue
            gain = float(gained[layer, option])
            for j in range(step, budget + 1):
                best = table[j - step] + gain
                if best > updated[j]:
                    updated[j] = best
                    choice[layer][j] = option
        table = updated
    if not any(math.isfinite(value) for value in table):
        raise RuntimeError("RCO rounding found no feasible assignment under the budget")
    position = max(range(len(table)), key=table.__getitem__)
    out = [0] * n_layers
    for layer in range(n_layers - 1, -1, -1):
        option = choice[layer][position]
        out[layer] = option
        position -= steps[layer][option]
    return torch.tensor(out, dtype=torch.long)


def test_rco_dp_paths_match_reference() -> None:
    """The compiled kernel and the Torch fallback must match an independent DP."""
    from gptqmodel.quantization import rco

    compiled = rco._rco_dp_compiled()
    for case in range(200):
        generator = torch.Generator().manual_seed(500 + case)
        n_layers = int(torch.randint(1, 7, (1,), generator=generator))
        n_options = int(torch.randint(1, 6, (1,), generator=generator))
        budget = int(torch.randint(1, 400, (1,), generator=generator))
        scores = torch.randn(n_layers, n_options, generator=generator, dtype=torch.float64)
        if case % 4 == 0:
            scores = scores.round()  # ties
        if case % 7 == 0:
            scores = scores * 1e3  # saturated
        unit_costs = torch.randint(1, max(2, budget), (n_layers, n_options), generator=generator)
        steps = unit_costs.tolist()

        try:
            expected = _reference_dp(scores, steps, budget)
        except RuntimeError as exc:
            # Both paths must agree that the budget is infeasible.
            with pytest.raises(RuntimeError, match=str(exc)):
                rco._budget_dp_torch(scores, steps, budget, n_layers, n_options)
            if compiled is not None:
                with pytest.raises(RuntimeError, match=str(exc)):
                    compiled(scores, unit_costs, budget)
            continue
        assert torch.equal(
            rco._budget_dp_torch(scores, steps, budget, n_layers, n_options), expected
        ), f"torch case {case}"
        if compiled is not None:
            assert torch.equal(compiled(scores, unit_costs, budget), expected), f"compiled case {case}"

    # A non-contiguous input must still hit the kernel's raw pointers correctly.
    noncontiguous = torch.randn(7, 4, dtype=torch.float64).t()
    costs = torch.randint(1, 40, (4, 7))
    steps = costs.tolist()
    expected = _reference_dp(noncontiguous, steps, 120)
    assert torch.equal(rco._budget_dp(noncontiguous, costs, 120, 4, 7), expected)
