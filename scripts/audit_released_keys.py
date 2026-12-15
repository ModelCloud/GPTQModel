#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Audit released-checkpoint key coverage for every ``MODEL_MAP`` definition.

A released checkpoint may spell a module differently from the canonical
runtime name (``embed_tokens``/``token_embedding``, ``gate``/``router``,
``w1``/``gate``...). The loader must map every released spelling onto a live
runtime parameter; otherwise the tensor is reported as ``UNEXPECTED`` and the
module keeps random initialization.

For each definition this script builds the real tiny model on ``meta`` and:

* derives the published spelling of every runtime key from the definition's
  own ``checkpoint_key_for_save`` or ``resolve_hf_conversion_map_reversed``;
* falls back to the generic published spelling
  (``default_checkpoint_leaf`` / ``default_checkpoint_attention_key`` /
  ``moe_router_checkpoint_candidates``) when the definition declares none;
* round-trips each released key through the exact converter the loader uses
  (``_checkpoint_key_converter(..., to_runtime=True)``) and requires it to land
  on an existing runtime key;
* requires the save direction to be reversible.

Three outcomes are reported:

* ``ok`` -- every declared released spelling round-trips onto a live key.
* ``issues`` -- a definition's own save/load map is inconsistent: a released
  key maps to nothing, or a runtime key has no inverse.
* ``unverified`` -- the definition declares no released-key map, so only the
  shared generic tables can be checked. These are candidates, not defects;
  verify against a released checkpoint fixture before filing.

Usage:
    python scripts/audit_released_keys.py
    python scripts/audit_released_keys.py --model dory --model ergo
    python scripts/audit_released_keys.py --json /tmp/released_keys.json
"""

from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import pcre


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from gptqmodel.models.auto import MODEL_MAP  # noqa: E402
from gptqmodel.models.loader import _checkpoint_key_converter  # noqa: E402
from gptqmodel_torch.attention_keys import (  # noqa: E402
    default_checkpoint_attention_key,
)
from gptqmodel_torch.checkpoint_keys import (  # noqa: E402
    default_checkpoint_leaf,
    moe_router_checkpoint_candidates,
)


def _generic_save(name: str) -> str:
    """Published spelling produced by the shared checkpoint tables."""
    router = moe_router_checkpoint_candidates(name)
    if router:
        name = router[0]
    return default_checkpoint_leaf(default_checkpoint_attention_key(name))


def _unmatched_runtime_patterns(definition, model, runtime_keys):
    """Declared runtime spellings that match no live runtime key.

    ``resolve_hf_conversion_map_reversed`` is the save-direction map: its
    patterns describe runtime names. A pattern that matches nothing means the
    definition still names a module the port renamed, so a released checkpoint
    using that spelling is dropped as ``UNEXPECTED``.
    """

    try:
        mapping = definition.resolve_hf_conversion_map_reversed(target_model=model)
    except Exception:
        return []
    if not mapping:
        return []
    patterns = []
    if isinstance(mapping, dict):
        patterns = list(mapping)
    else:
        for transform in mapping:
            sources = getattr(transform, "source_patterns", None)
            if sources:
                patterns.extend(sources)
    unmatched = []
    for pattern in patterns:
        try:
            compiled = pcre.compile(pattern)
        except pcre.error:
            continue
        if not any(compiled.match(name) for name in runtime_keys):
            unmatched.append(pattern)
    return unmatched


def audit(model_type: str):
    from tests.module_tree.test_registry_leaf_coverage import _build_meta_model

    try:
        definition, config, layers = _build_meta_model(model_type)
    except Exception as exc:  # noqa: BLE001 - reported, not skipped
        return {"model": model_type, "status": "construction_error", "error": f"{type(exc).__name__}: {exc}"}
    if not layers:
        return {"model": model_type, "status": "no_layers"}

    import torch

    try:
        with torch.device("meta"):
            model = definition.loader.from_config(config)
    except Exception as exc:  # noqa: BLE001
        return {"model": model_type, "status": "construction_error", "error": f"{type(exc).__name__}: {exc}"}

    runtime_keys = list(model.state_dict())
    runtime_set = set(runtime_keys)
    to_load = _checkpoint_key_converter(definition, model, to_runtime=True)
    to_save = _checkpoint_key_converter(definition, model, to_runtime=False)

    explicit = callable(getattr(definition, "checkpoint_key_for_save", None)) or callable(
        getattr(definition, "checkpoint_key_for_load", None)
    )
    source = "save" if explicit else "generic"

    dropped = []
    redirected = []
    inverse_missing = []
    checked = 0
    for runtime in runtime_keys:
        try:
            released = to_save(runtime)
        except Exception as exc:  # noqa: BLE001
            inverse_missing.append({"runtime": runtime, "error": f"{type(exc).__name__}: {exc}"})
            continue
        if released == runtime and not explicit:
            # No definition map and no generic rename: try the shared tables.
            released = _generic_save(runtime)
        if released == runtime:
            continue
        checked += 1
        try:
            loaded = to_load(released)
        except Exception as exc:  # noqa: BLE001
            dropped.append({"released": released, "runtime": runtime, "error": f"{type(exc).__name__}: {exc}"})
            continue
        if loaded == runtime:
            continue
        if loaded in runtime_set:
            redirected.append({"released": released, "declared": runtime, "observed": loaded})
        else:
            dropped.append({"released": released, "expected": runtime, "observed": loaded})

    if dropped or inverse_missing:
        # The generic table is a convenience fallback, not a released-format
        # contract: without a family fixture we cannot assert the published
        # spelling. Only an explicit definition map proves a gap.
        status = "issues" if source in {"map", "save"} else "unverified"
    else:
        status = "ok"
    unmatched = _unmatched_runtime_patterns(definition, model, runtime_keys)
    return {
        "model": model_type,
        "definition": definition.__name__,
        "status": status,
        "source": source,
        "runtime_keys": len(runtime_keys),
        "mapped": checked,
        "dropped": dropped,
        "redirected": redirected,
        "inverse_missing": inverse_missing,
        "unmatched_patterns": unmatched,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", action="append", default=None)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--json", type=Path, default=None)
    args = parser.parse_args()

    models = args.model or list(MODEL_MAP)
    results = []
    if args.workers > 1:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            futures = {pool.submit(audit, model): model for model in models}
            for future in as_completed(futures):
                results.append(future.result())
    else:
        results = [audit(model) for model in models]
    results.sort(key=lambda row: row["model"])

    counts = {}
    for row in results:
        counts[row["status"]] = counts.get(row["status"], 0) + 1
    print(json.dumps(counts, sort_keys=True))
    for row in results:
        if row["status"] in {"ok", "no_layers"}:
            continue
        if row["status"] == "construction_error":
            print(f"ERROR {row['model']}: {row['error']}")
            continue
        if row["status"] == "unverified":
            print(f"UNVERIFIED {row['model']} ({row['definition']}): {len(row['dropped'])} candidate keys")
            continue
        print(f"ISSUE {row['model']} ({row['definition']}, source={row['source']})")
        for group in ("dropped", "redirected", "inverse_missing", "unmatched_patterns"):
            for item in row[group][:20]:
                print(f"  {group}: {item}")
        for group in ("dropped", "redirected", "inverse_missing", "unmatched_patterns"):
            extra = len(row[group]) - 20
            if extra > 0:
                print(f"  {group}: ... {extra} more")

    if args.json is not None:
        args.json.write_text(json.dumps(results, indent=2, sort_keys=True))
        print(f"wrote {args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
