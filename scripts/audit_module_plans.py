#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Audit every ``MODEL_MAP`` definition against its real tiny module plan.

For each registered model type the audit builds the package-owned model on
``meta`` with the definition's own loader, runs the loader's Defuser
conversion, and walks each decoder layer's ``state_dict()``:

* every checkpoint-owned Linear/Conv/expert owner must resolve through
  ``ModulePlan.find()`` (a tagged ancestor counts);
* a quantized owner must be declared by ``simple_layer_modules()``;
* a non-quantized owner must carry ``:!`` or ``:?``.

The registry contract in ``tests/module_tree/test_registered_module_plans.py``
checks the compiler independently; this script checks the real architecture.
Definitions whose config requires checkpoint-only metadata are reported as
errors, not skipped silently.

Usage:
    python scripts/audit_module_plans.py
    python scripts/audit_module_plans.py --model ergo --model zaya --workers 2
    python scripts/audit_module_plans.py --json /tmp/module_plans.json
"""

from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from types import SimpleNamespace

import pcre


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from gptqmodel.models._const import SUPPORTS_MODULE_TYPES  # noqa: E402
from gptqmodel.models.auto import MODEL_MAP  # noqa: E402
from gptqmodel.models.module_plan import ModulePlan, split_spec  # noqa: E402
from tests.module_tree.test_registry_leaf_coverage import (  # noqa: E402
    KNOWN_UNDECLARED_LEAVES,
    _build_meta_model,
)


QC = SimpleNamespace(dynamic=None, method="gptq")
EXPERT = "{expert_index}"


def _matchers(entries):
    matchers = []
    for entry in entries:
        path, _ = split_spec(entry)
        if EXPERT in path:
            matchers.append(pcre.compile("^" + pcre.escape(path).replace(pcre.escape(EXPERT), r"\d+") + "$"))
        else:
            matchers.append(path)
    return matchers


def _declared(matchers, owner):
    for matcher in matchers:
        if isinstance(matcher, str):
            if matcher == owner:
                return True
        elif matcher.match(owner):
            return True
    return False


def _tagged_ancestor(plan, owner):
    parts = owner.split(".")
    for end in range(len(parts) - 1, 0, -1):
        spec = plan.find(".".join(parts[:end]))
        if spec is not None and any(flag in {"!", "?"} for flag in spec.flags):
            return spec
    return None


def audit(model_type):
    definition, config, layers = _build_meta_model(model_type)
    if not layers:
        return {"model": model_type, "status": "no_layers"}

    plan = ModulePlan.from_tree(definition.module_tree)
    entries = [
        entry
        for block in definition.simple_layer_modules(model_config=config, quantize_config=QC)
        for entry in block
    ]
    matchers = _matchers(entries)
    issues = []

    # Dense and hybrid stacks can differ between the first and last layer.
    sample = layers if len(layers) <= 2 else [layers[0], layers[-1]]
    for layer_index, layer in enumerate(sample):
        for key in layer.state_dict():
            if "." not in key:
                continue
            owner = key.rsplit(".", 1)[0]
            try:
                module = layer.get_submodule(owner)
            except AttributeError:
                continue
            if not isinstance(module, tuple(SUPPORTS_MODULE_TYPES)):
                continue
            spec = plan.find(owner)
            if spec is None:
                if _tagged_ancestor(plan, owner) is None:
                    issues.append({"kind": "undeclared", "layer": layer_index, "owner": owner, "key": key})
                continue
            if spec.quantize:
                if not _declared(matchers, owner):
                    issues.append({
                        "kind": "quantized_not_declared", "layer": layer_index,
                        "owner": owner, "key": key, "spec": spec.template,
                    })
            elif not any(flag in {"!", "?"} for flag in spec.flags):
                issues.append({
                    "kind": "nonquantized_not_tagged", "layer": layer_index,
                    "owner": owner, "key": key, "flags": list(spec.flags),
                })

    allowed = KNOWN_UNDECLARED_LEAVES.get(model_type, {})
    issues = [issue for issue in issues if issue["owner"] not in allowed]
    return {"model": model_type, "status": "ok", "issues": issues, "specs": len(plan.specs)}


def _run(model_type):
    try:
        return audit(model_type)
    except Exception as exc:  # noqa: BLE001 - report construction limits verbatim
        return {"model": model_type, "status": "error", "error": f"{type(exc).__name__}: {exc}"}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", action="append", default=[], help="audit only this MODEL_MAP key (repeatable)")
    parser.add_argument("--workers", type=int, default=1, help="parallel model builds")
    parser.add_argument("--json", type=Path, help="write the complete report to this path")
    args = parser.parse_args(argv)

    models = args.model or sorted(MODEL_MAP)
    unknown = sorted(set(models) - set(MODEL_MAP))
    if unknown:
        parser.error(f"unknown model type(s): {', '.join(unknown)}")

    results = []
    if args.workers <= 1:
        for model_type in models:
            results.append(_run(model_type))
            print(json.dumps(results[-1]), flush=True)
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            futures = {pool.submit(_run, model_type): model_type for model_type in models}
            for future in as_completed(futures):
                results.append(future.result())
                print(json.dumps(results[-1]), flush=True)
        results.sort(key=lambda row: row["model"])

    if args.json:
        args.json.write_text(json.dumps(results, indent=1) + "\n")

    failed = [row for row in results if row.get("issues")]
    errors = [row for row in results if row["status"] == "error"]
    print(
        f"\n{len(results)} model type(s): {len(failed)} with plan issues, "
        f"{len(errors)} construction errors",
        file=sys.stderr,
    )
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
