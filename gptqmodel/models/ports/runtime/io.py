# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Small file helpers used by the processing ports."""

from __future__ import annotations

import json


def safe_load_json_file(json_file: str):
    """Load a JSON file and report malformed content as ``OSError``."""

    try:
        with open(json_file, encoding="utf-8") as reader:
            text = reader.read()
        return json.loads(text)
    except json.JSONDecodeError:
        raise OSError(f"It looks like the config file at '{json_file}' is not a valid JSON file.")


__all__ = ["safe_load_json_file"]
