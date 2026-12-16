# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Copy checkpoint Python modules beside an exported model."""

from __future__ import annotations

import os
import shutil
import sys
from pathlib import Path
from typing import Any

import pcre

from .logger import setup_logger


log = setup_logger()


def get_relative_imports(module_file: str | os.PathLike) -> list[str]:
    """Return the relative modules imported by ``module_file``."""
    with open(module_file, encoding="utf-8") as handle:
        content = handle.read()

    relative_imports = pcre.findall(
        r"^\s*import\s+\.(\S+)\s*$", content, pcre.MULTILINE
    )
    relative_imports += pcre.findall(
        r"^\s*from\s+\.(\S+)\s+import", content, pcre.MULTILINE
    )
    return list(set(relative_imports))


def get_relative_import_files(module_file: str | os.PathLike) -> list[str]:
    """Return every module file reachable through relative imports."""
    no_change = False
    files_to_check = [module_file]
    all_relative_imports: list[str] = []

    while not no_change:
        new_imports: list[str] = []
        for file_name in files_to_check:
            new_imports.extend(get_relative_imports(file_name))

        module_path = Path(module_file).parent
        new_import_files = [f"{str(module_path / name)}.py" for name in new_imports]
        files_to_check = [name for name in new_import_files if name not in all_relative_imports]

        no_change = len(files_to_check) == 0
        all_relative_imports.extend(files_to_check)

    return all_relative_imports


def custom_object_save(
    obj: Any, folder: str | os.PathLike, config: dict | None = None
) -> list[str] | None:
    """Save the module defining ``obj`` and its relative imports into ``folder``.

    When ``config`` is supplied, register the class under its ``_auto_class``
    entry in ``config.auto_map``.
    """
    if obj.__module__ == "__main__":
        log.warning(
            "We can't save the code defining %s in %s as it's been defined in __main__. "
            "You should put this code in a separate module so we can include it in the saved folder "
            "and make it easier to share via the Hub.",
            obj,
            folder,
        )
        return None

    def _set_auto_map_in_config(_config):
        module_name = obj.__class__.__module__
        last_module = module_name.split(".")[-1]
        full_name = f"{last_module}.{obj.__class__.__name__}"
        if "Tokenizer" in full_name:
            slow_tokenizer_class = None
            fast_tokenizer_class = None
            if obj.__class__.__name__.endswith("Fast"):
                fast_tokenizer_class = f"{last_module}.{obj.__class__.__name__}"
                slow_tokenizer = getattr(obj, "slow_tokenizer_class", None)
                if slow_tokenizer is not None:
                    slow_tok_module_name = slow_tokenizer.__module__
                    last_slow_tok_module = slow_tok_module_name.split(".")[-1]
                    slow_tokenizer_class = (
                        f"{last_slow_tok_module}.{slow_tokenizer.__name__}"
                    )
            else:
                slow_tokenizer_class = f"{last_module}.{obj.__class__.__name__}"
            full_name = (slow_tokenizer_class, fast_tokenizer_class)

        if isinstance(_config, dict):
            auto_map = _config.get("auto_map", {})
            auto_map[obj._auto_class] = full_name
            _config["auto_map"] = auto_map
        elif getattr(_config, "auto_map", None) is not None:
            _config.auto_map[obj._auto_class] = full_name
        else:
            _config.auto_map = {obj._auto_class: full_name}

    if isinstance(config, (list, tuple)):
        for cfg in config:
            _set_auto_map_in_config(cfg)
    elif config is not None:
        _set_auto_map_in_config(config)

    result = []
    object_file = sys.modules[obj.__module__].__file__
    dest_file = Path(folder) / Path(object_file).name
    shutil.copyfile(object_file, dest_file)
    result.append(dest_file)

    for needed_file in get_relative_import_files(object_file):
        dest_file = Path(folder) / Path(needed_file).name
        shutil.copyfile(needed_file, dest_file)
        result.append(dest_file)

    return result
