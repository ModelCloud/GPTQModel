# SPDX-License-Identifier: Apache-2.0
"""Check GPU entry names or migrate definitions and same-family references with --write."""

import argparse
import ast
import subprocess
from collections import defaultdict
from pathlib import Path

import pcre


ROOT = Path(__file__).resolve().parents[1]
PREFIX = "cutlass_"
# Include multiline launch bounds on either side of void and explicit template instantiations.
GLOBAL = pcre.compile(r"\b__global__\b")
ENTRY = pcre.compile(r"\b__global__\s+(?:__launch_bounds__\s*\([^;{}]*?\)\s+)?void\s+"
                     r"(?:__launch_bounds__\s*\([^;{}]*?\)\s+)?(\w+)")
COMMENTS = pcre.compile(r"//[^\n]*|/\*[\s\S]*?\*/")
NATIVE = {".cu", ".cuh", ".h", ".hpp", ".cpp", ".cc", ".inl", ".inc"}
STANDALONE = {"triton.jit", "gluon.jit", "_gluon_jit", "_jit"}


def entries(path, text):
    """The package JIT prefixes emitted symbols itself. Standalone trees cannot import it."""
    names = set()
    if "__global__" in text:
        code = COMMENTS.sub(" ", text)
        declarations = ENTRY.findall(code)
        names.update(declarations)
        if len(declarations) != len(GLOBAL.findall(code)):
            raise ValueError(f"Unrecognized CUDA declaration in {path}")
    if path.suffix == ".py" and "jit" in text:
        for fn in ast.walk(ast.parse(text)):
            if not isinstance(fn, ast.FunctionDef):
                continue
            for deco in fn.decorator_list:
                callee = deco.func if isinstance(deco, ast.Call) else deco
                if ast.unparse(callee) in STANDALONE:
                    names.add(fn.name)
    return names


def sources():
    paths = subprocess.check_output(
        ["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard", "--", "gptqmodel*"],
        cwd=ROOT,
    ).decode().split("\0")
    for name in paths:
        path = Path(name)
        if path.suffix in NATIVE | {".py"} and (ROOT / path).is_file():
            yield path


def family(path):
    # Limit substitutions to a single extension or standalone implementation.
    if path.suffix == ".py" and path.parts[0] != "gptqmodel_ext":
        if path.parts[0] == "gptqmodel_nfx" and path.name.startswith("_nf28_"):
            return path.parent / "_nf28"
        return path
    return Path(*path.parts[:2])


def migrate(text, names, path):
    # Keep includes, comments, strings and host bindings intact. Embedded CUDA
    # and Marlin's instantiation generator also carry names in string literals.
    symbols = r"\b(?:" + "|".join(sorted(names)) + r")\b"
    skip = r'//[^\n]*|/\*[\s\S]*?\*/|"(?:\\.|[^"\\])*"'
    pattern = pcre.compile(symbols if path.suffix == ".py" else f"(?:{skip})|{symbols}")

    def rename(match):
        name = match.group()
        if name not in names or text.startswith((".cu", ".h"), match.end()):
            return name
        if path.name == "generate_kernels.py" and not text.startswith("<", match.end()):
            return name
        return PREFIX + name.lstrip("_")

    return pattern.sub(rename, text)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="apply renames, then review cross-file consumers")
    args = parser.parse_args()
    pending = defaultdict(set)
    paths = list(sources())
    for path in paths:
        names = entries(path, (ROOT / path).read_text())
        missing = {name for name in names if not name.startswith(PREFIX)}
        if missing:
            print(path, *sorted(missing))
            pending[family(path)].update(missing)
    if not args.write:
        return int(bool(pending))
    for path in paths:
        names = pending.get(family(path))
        if names:
            src = ROOT / path
            text = src.read_text()
            updated = migrate(text, names, path)
            if text != updated:
                src.write_text(updated)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
