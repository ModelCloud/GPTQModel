#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Regenerate the generated blocks in ``docs/fusion-model-coverage.md``.

The qualification inventory (``tests/module_tree/fixtures/fusable_models.json``)
is the source of truth for qualified and unqualified model types. This script
renders the summary counts and both coverage tables from that fixture plus
``MODEL_MAP``; it never edits the hand-written prose around them.

Usage:
    python scripts/generate_fusion_coverage.py
    python scripts/generate_fusion_coverage.py --check
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

DOC = ROOT / "docs/fusion-model-coverage.md"
INVENTORY = ROOT / "tests/module_tree/fixtures/fusable_models.json"

BEGIN = "<!-- BEGIN GENERATED: {} -->"
END = "<!-- END GENERATED: {} -->"


def _load():
    from gptqmodel.models.auto import MODEL_MAP

    inventory = json.loads(INVENTORY.read_text())["models"]
    registered = set(MODEL_MAP)
    if set(inventory) != registered:
        missing = sorted(registered - set(inventory))
        extra = sorted(set(inventory) - registered)
        raise SystemExit(f"fusion inventory drift: missing={missing} extra={extra}")
    for model_type, row in inventory.items():
        definition = MODEL_MAP[model_type].__name__
        if row["definition"] != definition:
            raise SystemExit(
                f"{model_type}: inventory definition {row['definition']!r} != MODEL_MAP {definition!r}"
            )
        if "profiles" in row:
            if not row["profiles"]:
                raise SystemExit(f"{model_type}: qualified entry has no profiles")
            for group in row.get("groups", ()):
                for field in ("parent_type", "family"):
                    if not group.get(field):
                        raise SystemExit(f"{model_type}: group missing {field}")
        elif not row.get("reason"):
            raise SystemExit(f"{model_type}: unqualified entry has no reason")
    return inventory


def _replace_block(text, name, body):
    begin = BEGIN.format(name)
    end = END.format(name)
    if text.count(begin) != 1 or text.count(end) != 1:
        raise SystemExit(f"expected exactly one generated block {name!r}")
    head, rest = text.split(begin, 1)
    _, tail = rest.split(end, 1)
    return f"{head}{begin}\n{body}\n{end}{tail}"


def _summary(inventory):
    qualified = {key: row for key, row in inventory.items() if "profiles" in row}
    unqualified = len(inventory) - len(qualified)
    groups = sum(len(row.get("groups", ())) for row in qualified.values())
    cases = groups * 4
    expert_types = ", ".join(f"`{key}`" for key, row in inventory.items() if "expert_profiles" in row)
    topology = len(qualified)
    total = cases + topology + 1
    return (
        f"The checked-in [qualification inventory](../tests/module_tree/fixtures/fusable_models.json)\n"
        f"accounts for all **{len(inventory)} registered model types**: **{len(qualified)} qualified** and "
        f"**{unqualified} not\nqualified for the standard dense executor**. Qualified means the real tiny native\n"
        f"model resolves the declared parents and the planner admits them. It does not\n"
        f"mean every layer or quantization setting is compatible. The standard matrix\n"
        f"excludes routed experts. The separate opt-in Torch GPTQ path supports\n"
        f"{expert_types}. It requires\n"
        f"routed experts with frozen LoRA on both projections. Enable it with\n"
        f'`model.fuse(overrides={{"expert_gate_up": True}})`. Each routed expert shares\n'
        f"one base multiplication across its own gate and up projections.\n\n"
        f"The native numerical matrix covers **{groups} qualified model/parent/family groups**, each\n"
        f"with GPTQ and AWQ, FP16 and BF16: **{cases} cases** using symmetric INT4,\n"
        f"`group_size=128`, `desc_act=False`, and Marlin on NVIDIA CUDA. All use separate\n"
        f"native-forward baselines plus an independent integer-code weight oracle with\n"
        f"`rtol=atol=2e-3`. Together with one registry contract and {topology} real-model topology\n"
        f"checks, the qualification suite has **{total} passing cases** in the tested\n"
        f"Transformers 5.26 / Torch 2.15.0+cu132 environment. The full-model generation,\n"
        f"accuracy and performance results in the [fusion planner guide](fusion-planner.md)\n"
        f"are measured on Llama 3.2 1B; they are not measurements for every architecture."
    )


def _qualified_table(inventory):
    rows = [
        "| Model type | Definition | Profiles | Observed runtime parents (test evidence) |",
        "| --- | --- | --- | --- |",
    ]
    for model_type in sorted(inventory):
        row = inventory[model_type]
        if "profiles" not in row:
            continue
        profiles = ", ".join(f"`{name}`" for name in row["profiles"])
        parents = []
        for group in row.get("groups", ()):
            parent = group["parent_type"].rsplit(".", 1)[-1]
            if parent not in parents:
                parents.append(parent)
        observed = ", ".join(f"`{parent}`" for parent in parents) or "—"
        rows.append(f"| `{model_type}` | `{row['definition']}` | {profiles} | {observed} |")
    return "\n".join(rows)


def _unqualified_table(inventory):
    rows = [
        "| Model type | Definition | Reason |",
        "| --- | --- | --- |",
    ]
    for model_type in sorted(inventory):
        row = inventory[model_type]
        if "profiles" in row:
            continue
        rows.append(f"| `{model_type}` | `{row['definition']}` | {row['reason']} |")
    return "\n".join(rows)


def render():
    inventory = _load()
    text = DOC.read_text()
    text = _replace_block(text, "fusion-summary", _summary(inventory))
    text = _replace_block(text, "fusion-qualified", _qualified_table(inventory))
    text = _replace_block(text, "fusion-unqualified", _unqualified_table(inventory))
    return text


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="fail instead of rewriting the document")
    args = parser.parse_args(argv)
    rendered = render()
    current = DOC.read_text()
    if args.check:
        if rendered != current:
            print(f"{DOC} is stale; run scripts/generate_fusion_coverage.py", file=sys.stderr)
            return 1
        return 0
    if rendered != current:
        DOC.write_text(rendered)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
