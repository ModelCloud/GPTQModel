# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Console-script launcher that can explain a broken install.

The CLI itself lives in :mod:`gptqmodel.cli.main`, but importing that package
imports ``gptqmodel`` first, which imports PyTorch and the model stack. With a
missing dependency the console script would die with a traceback before the
diagnostic ever runs. This module deliberately imports nothing from the package
until it is called, so the failure can be reported as a message and exit 2.
"""

from __future__ import annotations

import sys
from typing import Optional, Sequence


__all__ = ["main"]


def main(argv: Optional[Sequence[str]] = None) -> int:
    try:
        from gptqmodel.cli.main import main as cli_main
    except ImportError as exc:
        missing = getattr(exc, "name", None)
        detail = f"`{missing}`" if missing else f"{type(exc).__name__}: {exc}"
        print(
            "gptqmodel: cannot start because a required dependency is unavailable: "
            f"{detail}.\n"
            "Install GPT-QModel's dependencies (for example `pip install -e .` in a "
            "checkout, or `pip install gptqmodel`) and retry.",
            file=sys.stderr,
        )
        return 2
    return cli_main(argv)


if __name__ == "__main__":
    raise SystemExit(main())
