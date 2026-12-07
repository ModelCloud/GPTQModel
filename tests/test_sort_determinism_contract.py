# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Every ordering that can decide checkpoint contents is tie-deterministic.

``torch.sort``/``argsort`` without ``stable=True`` and ``torch.topk`` leave the
order of equal keys unspecified, and CPU and CUDA really return different
orders. A tie-heavy Hessian diagonal (dead columns) or a masked beam cost then
quantizes the same calibration data to different checkpoints per device.

The contract for the quantization, looper, utils, kernel-module and EXL3 code:

* every ``sort``/``argsort`` passes ``stable=True``;
* top-k uses ``gptqmodel.utils.deterministic_order.deterministic_topk``;
* a raw ``topk`` is allowed only at the sites below, each with the reason it
  cannot change a checkpoint across devices.

Model ports under ``gptqmodel/models`` are out of scope: their routers must
reproduce upstream forward semantics exactly.
"""

import ast
import functools
import pathlib

import pytest


REPO = pathlib.Path(__file__).resolve().parents[1]
SCOPES = (
    "gptqmodel/quantization",
    "gptqmodel/looper",
    "gptqmodel/utils",
    "gptqmodel/nn_modules",
    "gptqmodel/exllamav3",
)

# (file, enclosing function) -> why a raw topk is safe there.
RAW_TOPK_ALLOWED = {
    ("gptqmodel/utils/deterministic_order.py", "deterministic_topk"):
        "the helper itself; ties at the boundary are detected and recomputed exactly",
    ("gptqmodel/utils/deterministic_order.py", "_topk_by_unique_keys"):
        "keys are unique (value order, then index), so there are no ties",
    ("gptqmodel/exllamav3/r4nx.py", "encode_r4nx_states"):
        "keys are unique int64 (cost bits, then state), so there are no ties",
    ("gptqmodel/looper/awq_processor.py", "_remember_reservoir_candidates"):
        "CPU-only fp64 uniform priorities from a seeded CPU generator",
    ("gptqmodel/looper/awq_processor.py", "_merge_reservoir_rows"):
        "CPU-only fp64 uniform priorities from a seeded CPU generator",
    ("gptqmodel/looper/awq_processor.py", "_seed_reservoir_from_captures"):
        "CPU-only fp64 uniform priorities from a seeded CPU generator",
    ("gptqmodel/looper/awq_processor.py", "_materialize_reservoir_provenance"):
        "CPU-only fp64 uniform priorities from a seeded CPU generator",
    ("gptqmodel/utils/exl3_router_candidates.py", "_apply_group_policy"):
        "replays the model router's own topk; must match the model forward",
    ("gptqmodel/utils/exl3_router_candidates.py", "learned_router_ranked_choices"):
        "replays the model router's own topk; must match the model forward",
    ("gptqmodel/utils/model.py", "forward_with_topk"):
        "MoE router forward; must match the model forward",
    ("gptqmodel/utils/ebss.py", "_extract_router_indices"):
        "MoE router forward; must match the model forward",
    ("gptqmodel/utils/ebss.py", "_sample_ebss_sequences"):
        "beam scores come from model logits, which already differ by device; no structural ties",
    ("gptqmodel/quantization/ost/train.py", "_teacher_topk"):
        "training loss over teacher logits; sorted=False set, no checkpoint ordering",
    ("gptqmodel/exllamav3/modules/quant/exl3_lib/quantize.py", "reconstruction_error_metrics"):
        "diagnostic report only",
    ("gptqmodel/utils/linalg_warmup.py", "_run_quantize_prewarm"):
        "kernel warmup; the result is discarded",
}

SORTS = {"sort", "argsort", "msort"}


@functools.cache
def _ordering_calls():
    return tuple(_scan())


def _scan():
    for scope in SCOPES:
        for path in sorted((REPO / scope).rglob("*.py")):
            rel = path.relative_to(REPO).as_posix()
            tree = ast.parse(path.read_text(), rel)
            parents = {child: node for node in ast.walk(tree) for child in ast.iter_child_nodes(node)}
            for node in ast.walk(tree):
                if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)):
                    continue
                name = node.func.attr
                if name not in SORTS | {"topk"}:
                    continue
                keywords = {kw.arg: kw.value for kw in node.keywords}
                base = ast.unparse(node.func.value)
                if name == "sort" and (base == "list" or "key" in keywords or "reverse" in keywords):
                    continue  # Python list.sort is stable
                if name == "sort" and not node.args and not keywords:
                    continue  # Python list.sort() with no arguments
                if base in {"np", "numpy", "mx"}:
                    continue  # covered by the NumPy/MLX rule in the skill, not torch
                function = None
                cursor = node
                while cursor in parents:
                    cursor = parents[cursor]
                    if isinstance(cursor, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        function = cursor.name
                        break
                yield rel, function, name, node, keywords


def test_scanner_sees_the_known_sites():
    calls = {(rel, name) for rel, _, name, _, _ in _ordering_calls()}

    assert ("gptqmodel/quantization/gar.py", "sort") in calls
    assert ("gptqmodel/exllamav3/r4nx.py", "topk") in calls


def test_every_sort_is_stable():
    unstable = []
    for rel, function, name, node, keywords in _ordering_calls():
        if name not in SORTS:
            continue
        stable = keywords.get("stable")
        if not (isinstance(stable, ast.Constant) and stable.value is True):
            unstable.append(f"{rel}:{node.lineno} [{function}] {ast.unparse(node)}")

    assert not unstable, "pass stable=True (see the module docstring):\n" + "\n".join(unstable)


def test_raw_topk_only_at_reviewed_sites():
    raw = []
    for rel, function, name, node, _ in _ordering_calls():
        if name == "topk" and (rel, function) not in RAW_TOPK_ALLOWED:
            raw.append(f"{rel}:{node.lineno} [{function}] {ast.unparse(node)}")

    assert not raw, "use deterministic_topk or document the site in RAW_TOPK_ALLOWED:\n" + "\n".join(raw)


@pytest.mark.parametrize("site", sorted(RAW_TOPK_ALLOWED))
def test_allowed_raw_topk_sites_still_exist(site):
    rel, function = site
    present = {(r, f) for r, f, name, _, _ in _ordering_calls() if name == "topk"}

    assert site in present, f"{rel}:{function} no longer has a raw topk; drop it from RAW_TOPK_ALLOWED"
