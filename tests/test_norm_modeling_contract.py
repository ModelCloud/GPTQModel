# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Keep new local normalization reductions and pre-gate rounding out of modeling code."""

import ast
from pathlib import Path


_ROOT = Path(__file__).resolve().parents[1]


def _name(expr):
    if isinstance(expr, ast.Name):
        return expr.id
    if isinstance(expr, ast.Attribute):
        return expr.attr
    return ""


def _narrowing(expr, casts):
    # Follow shape-only operations between the cast and the consumer.
    while (isinstance(expr, ast.Call) and isinstance(expr.func, ast.Attribute)
           and expr.func.attr in {"flatten", "unflatten", "reshape", "view", "contiguous", "transpose", "permute"}):
        expr = expr.func.value
    if isinstance(expr, ast.Name):
        return expr.id in casts
    if not isinstance(expr, ast.Call):
        return False
    method = _name(expr.func)
    if method in {"half", "bfloat16", "type_as"}:
        return True
    if method != "to":
        return False
    args = [*expr.args, *(kw.value for kw in expr.keywords if kw.arg == "dtype")]
    return any(_name(arg) in {"dtype", "float16", "half", "bfloat16"} for arg in args)


class _NormCheck(ast.NodeVisitor):
    def __init__(self):
        self.owner = ""
        self.casts = set()
        self.reductions = set()
        self.rounding = []

    def visit_ClassDef(self, node):
        previous = self.owner
        self.owner = node.name
        self.generic_visit(node)
        self.owner = previous

    def visit_FunctionDef(self, node):
        previous = self.owner, self.casts
        self.owner = f"{self.owner}.{node.name}" if self.owner else node.name
        self.casts = set()
        self.generic_visit(node)
        self.owner, self.casts = previous

    def _track_cast(self, target, value):
        if isinstance(target, ast.Name):
            if _narrowing(value, self.casts):
                self.casts.add(target.id)
            else:
                self.casts.discard(target.id)

    def visit_Assign(self, node):
        self.visit(node.value)
        for target in node.targets:
            self._track_cast(target, node.value)

    def visit_AnnAssign(self, node):
        if node.value is not None:
            self.visit(node.value)
            self._track_cast(node.target, node.value)

    def visit_Call(self, node):
        name = _name(node.func)
        if "norm" in self.owner.lower() and name in {"rsqrt", "var_mean", "var", "mean"}:
            self.reductions.add(self.owner)
        if name in {"gate_output", "gated_rms_norm", "scan_gate_output", "pre_norm_residual"} or (
            name == "norm" and (
                (len(node.args) >= 2 and _name(node.args[1]) == "gate")
                or any(kw.arg == "gate" for kw in node.keywords)
            )
        ):
            inputs = node.args[:1] or [kw.value for kw in node.keywords if kw.arg in {"x", "hidden", "hidden_states", "y", "scan"}]
            for arg in inputs:
                if _narrowing(arg, self.casts):
                    self.rounding.append(node.lineno)
        self.generic_visit(node)


def _check(source):
    check = _NormCheck()
    check.visit(ast.parse(source))
    return check


def test_norm_guard_distinguishes_before_and_after_gain():
    check = _check("""
class LocalRMSNorm:
    def forward(self, x):
        return x * torch.rsqrt(x.square().mean(-1) + 1e-5)

class SharedRMSNorm:
    def forward(self, x):
        return rms_norm(x, self.eps)

def mixer(self, y, gate, hidden):
    y = y.flatten(-2).to(hidden.dtype)
    self.gate_output(y, gate)
    self.norm(hidden.half(), gate)
    scan_gate_output(scan=hidden.to(dtype=torch.bfloat16).flatten(-2), gate=gate)
    y = hidden.float()
    return self.norm(y, gate).to(hidden.dtype)
""")
    assert check.reductions == {"LocalRMSNorm.forward"}
    assert check.rounding == [12, 13, 14]


def test_residual_guard_tracks_annotated_alias_and_reassignment():
    check = _check("""
def block(self, hidden):
    branch: Tensor = hidden.to(self.norm.weight.dtype).transpose(0, 1)
    pre_norm_residual(branch, self.norm, True)
    pre_norm_residual(hidden=hidden.bfloat16(), norm=self.norm, residual_in_fp32=True)
    branch = hidden
    return pre_norm_residual(branch, self.norm, True)
""")
    assert check.rounding == [4, 5]


def test_model_norm_precision_contract():
    reductions = set()
    rounding = []
    for root in ("gptqmodel/models/ports", "gptqmodel_torch"):
        for path in (_ROOT / root).rglob("*.py"):
            name = path.relative_to(_ROOT).as_posix()
            if name in {"gptqmodel_torch/norm.py", "gptqmodel_torch/nn.py",
                        "gptqmodel_torch/feature_norm.py"}:
                continue
            source = path.read_text(encoding="utf-8")
            if not any(word in source for word in ("rsqrt", "var", "mean", "gate_output", "norm")):
                continue
            check = _check(source)
            reductions.update(f"{name}:{owner}" for owner in check.reductions)
            rounding.extend(f"{name}:{line}" for line in check.rounding)
    assert not rounding, f"Preserve scan and residual precision at normalization boundaries: {rounding}"
    assert not reductions, f"Move local reductions to shared normalization operators: {sorted(reductions)}"
