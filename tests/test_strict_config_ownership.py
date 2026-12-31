# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
import ast
from pathlib import Path

import pytest

from gptqmodel import GPTQModel, QuantizeConfig, RuntimeConfig, TorchConfig
from gptqmodel.utils.backend_config import resolve_backend_config
from gptqmodel.utils.kernel import KernelConfig


def test_typed_default_cannot_be_overridden_by_kernel_snapshot():
    with pytest.raises(ValueError, match="torch_streaming"):
        resolve_backend_config(TorchConfig(streaming=False), KernelConfig(torch_streaming=True))


def test_no_kernel_constructor_override():
    with pytest.raises(TypeError, match="kernel"):
        QuantizeConfig(kernel=KernelConfig())


@pytest.mark.parametrize("alias,value", [
    ("wbits", 8), ("fmt", "awq"), ("version", "awq"), ("zero_point", True),
    ("quant_method", "awq"), ("checkpoint_format", "awq"),
])
def test_only_checkpoint_reader_accepts_aliases(alias, value):
    with pytest.raises(TypeError, match=alias):
        QuantizeConfig(bits=4, sym=True, method="gptq", format="gptq", **{alias: value})


def test_failed_load_preserves_recipe(monkeypatch):
    from gptqmodel.models import auto

    recipe = QuantizeConfig()
    def stop(*args, **kwargs):
        raise RuntimeError("injected prewarm failure")

    monkeypatch.setattr(auto, "_kick_quantize_prewarms", stop)
    with pytest.raises(RuntimeError, match="injected prewarm failure"):
        GPTQModel.load("unused", quantization=recipe, runtime=RuntimeConfig(cpu_workers=2), backend=TorchConfig(streaming=True))
    assert recipe.runtime is None
    assert getattr(recipe, "_resolved_kernel", None) is None
    assert getattr(recipe, "_backend_config", None) is None


def test_repository_uses_typed_config_owners():
    """Check direct calls, including imports under local aliases and test fixtures."""
    from gptqmodel.quantization import config

    root = Path(__file__).resolve().parents[1]
    recipes = {name for name, cls in vars(config).items() if isinstance(cls, config.QuantizeConfigMeta)}
    retired = config._CHECKPOINT_ONLY_KEYS | {
        "kernel", "device", "p2p", "compute_device_filter", "offload_to_disk", "offload_to_disk_path",
        "calibration_data_device", "compile",
    }
    loader = {"kernel", "device", "device_map", "p2p", "dtype", "torch_dtype", "compute_device_filter"}
    violations = []
    for directory in ("gptqmodel", "gptqmodel_torch", "scripts", "tests"):
        for path in (root / directory).rglob("*.py"):
            source = path.read_text(encoding="utf-8")
            if "gptqmodel" not in source or ("Config" not in source and ".load(" not in source):
                continue
            tree = ast.parse(source, filename=str(path))
            names = set(recipes)
            models = {"GPTQModel"}
            calls = []
            negative = set()
            for node in ast.walk(tree):
                if isinstance(node, ast.ImportFrom) and (node.module or "").startswith("gptqmodel"):
                    for item in node.names:
                        if item.asname and item.name in recipes:
                            names.add(item.asname)
                        if item.asname and item.name == "GPTQModel":
                            models.add(item.asname)
                elif isinstance(node, ast.ImportFrom) and (node.module or "").startswith("transformers"):
                    names.difference_update(item.asname or item.name for item in node.names)
                elif isinstance(node, ast.With) and any(
                    isinstance(item.context_expr, ast.Call) and
                    getattr(item.context_expr.func, "attr", None) == "raises" for item in node.items
                ):
                    negative.update(ast.walk(node))
                elif isinstance(node, ast.Call) and node.keywords:
                    calls.append(node)
            for call in calls:
                if call in negative:
                    continue
                func = call.func
                if getattr(func, "id", None) in names or getattr(func, "attr", None) in names:
                    forbidden = retired
                elif isinstance(func, ast.Attribute) and func.attr == "load" and getattr(func.value, "id", None) in models:
                    forbidden = loader
                else:
                    continue
                for kw in call.keywords:
                    if kw.arg in forbidden:
                        violations.append(f"{path.relative_to(root)}:{kw.lineno} {kw.arg}")
    assert not violations, "\n".join(violations)
