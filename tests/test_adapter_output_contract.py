# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Quantized projections use one generic adapter output boundary."""

import ast
from pathlib import Path

import pytest
import torch

from gptqmodel.nn_modules.qlinear import _adapter_output


def test_only_shared_output_calls_adapter_apply():
    offenders = []
    root = Path(_adapter_output.__file__).parent
    for path in root.rglob("*.py"):
        if path == Path(_adapter_output.__file__):
            continue
        source = path.read_text(encoding="utf-8")
        if "adapter" not in source:
            continue
        for node in ast.walk(ast.parse(source)):
            if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Attribute):
                continue
            target = node.func.value
            if node.func.attr == "apply" and (
                (isinstance(target, ast.Attribute) and target.attr == "adapter")
                or (isinstance(target, ast.Name) and target.id == "adapter")
            ):
                offenders.append(f"{path.name}:{node.lineno}")
    assert not offenders, f"Route generic adapter output through finish_adapter at {offenders}"


@pytest.mark.parametrize("rows,width", [(0, 8), (6, 0), (6, 8)])
def test_flat_adapter_preserves_output_shape_and_gradient(rows, width):
    x = torch.ones(2, rows // 2, 4, requires_grad=True)
    base = torch.zeros(2, rows // 2, width, requires_grad=True)
    weight = torch.ones(4, width, requires_grad=True)

    class Projection:
        def apply(self, *, x, out):
            assert x.shape == (rows, 4)
            assert out.shape == (rows, width)
            return out + x @ weight

    out = _adapter_output.finish_flat_adapter(x, base, Projection(), rows)
    torch.testing.assert_close(out, torch.full_like(base, 4))
    out.sum().backward()
    torch.testing.assert_close(x.grad, torch.full_like(x, width))
    torch.testing.assert_close(base.grad, torch.ones_like(base))
    torch.testing.assert_close(weight.grad, torch.full_like(weight, rows))
