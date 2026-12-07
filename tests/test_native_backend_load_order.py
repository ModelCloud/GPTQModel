# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Native attention and expert dispatch must be independent of prior model loads."""

import json
import subprocess
import sys
from importlib import import_module
from pathlib import Path


def _probe(reverse):
    from gptqmodel.models.ports.native.auto import NativePreTrainedModel

    native = Path(__file__).resolve().parents[1] / "gptqmodel/models/ports/native"
    paths = sorted(native.glob("*/modeling_*.py"), reverse=reverse)
    capabilities = {}
    for path in paths:
        module = import_module(f"gptqmodel.models.ports.native.{path.parent.name}.{path.stem}")
        classes = sorted(vars(module).items(), reverse=reverse)
        for name, cls in classes:
            if isinstance(cls, type) and cls.__module__ == module.__name__ and issubclass(cls, NativePreTrainedModel):
                capabilities[f"{path.parent.name}.{name}"] = [
                    cls._can_set_attn_implementation(),
                    cls._can_set_experts_implementation(),
                ]
    return capabilities


def test_native_backend_load_order(tmp_path):
    snapshots = []
    for direction in ("forward", "reverse"):
        output = tmp_path / f"{direction}.json"
        subprocess.run(
            [sys.executable, "-m", "tests.test_native_backend_load_order", direction, str(output)],
            cwd=Path(__file__).resolve().parents[1],
            check=True,
        )
        snapshots.append(json.loads(output.read_text()))
    assert snapshots[0] == snapshots[1]


if __name__ == "__main__":
    Path(sys.argv[2]).write_text(json.dumps(_probe(reverse=sys.argv[1] == "reverse")))
