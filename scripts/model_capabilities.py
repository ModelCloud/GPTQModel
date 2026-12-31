# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Generate the architecture support table from the runtime declarations."""

import argparse
import json
from pathlib import Path

from gptqmodel import FEATURE, GPTQModel
from gptqmodel.capabilities import FLASH


DOC = Path(__file__).resolve().parents[1] / "docs" / "model-capabilities.md"


def records():
    for name in sorted(GPTQModel.list_models()):
        caps = GPTQModel.capabilities(name)
        yield name, {
            "traits": sorted(t.value for t in caps.traits),
            "supports": sorted(f.value for f in caps.supports),
        }


def markdown():
    columns = [f for f in FEATURE if f is not FEATURE.FLASH_FAMILY]
    rows = [
        "# Architecture capabilities",
        "",
        "Generated with `python -m scripts.model_capabilities`. See [attention selection](attention-support.md).",
        "Y means a declared port route. ? means the port advertises Flash without a generation guarantee.",
        "A dash means no declaration. These are architecture defaults, not hardware test results.",
        "",
        "| Model type | Declared traits | Eager | SDPA | FA2 | FA3 | FA4 | Flex | Rotation | OST | Omni |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for name, record in records():
        features = record["supports"]
        cells = [name, ", ".join(record["traits"]) or "-"]
        for feature in columns:
            conditional = feature in FLASH and FEATURE.FLASH_FAMILY.value in features
            cells.append("Y" if feature.value in features else "?" if conditional else "-")
        rows.append("| " + " | ".join(cells) + " |")
    return "\n".join(rows) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", type=Path, help="Write a machine-readable inventory instead")
    args = parser.parse_args()
    if args.json:
        args.json.write_text(json.dumps(dict(records()), indent=2) + "\n")
    else:
        DOC.write_text(markdown())
