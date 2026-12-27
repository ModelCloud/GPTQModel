# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Documented ``run_w4a_gb10_safe.sh`` commands must pass its allowlist.

``docs/gptq-w4a-accuracy-notes.md`` points readers at the GB10 wrapper for the
GPTAQ experiment. The wrapper rejects a test path outside its allowlist with
exit status 2, so a documented command can be unrunnable even when the test
file exists. This guard extracts every documented test path and asks the
wrapper to validate it in ``--check-only`` mode, which reuses the same ``case``
dispatch as a real run without starting pytest or the memory scope.
"""

import subprocess
from pathlib import Path

import pcre


REPO_ROOT = Path(__file__).resolve().parents[1]
WRAPPER = REPO_ROOT / "tests/models/run_w4a_gb10_safe.sh"
DOCS = tuple(sorted((REPO_ROOT / "docs").rglob("*.md")))

# The GPTAQ experiment is the command the wrapper used to reject
# (docs/gptq-w4a-accuracy-notes.md); keep it required even if the prose stops
# showing the literal command.
REQUIRED_PATHS = ("tests/models/test_w4a_nvfp4_gptaq_experiment.py",)

_COMMAND = pcre.compile(r"run_w4a_gb10_safe\.sh\s+([^\s`\\]+)")
_TEST_PATH = pcre.compile(r"^tests/.+\.py$")
_ALLOWLIST_PATH = pcre.compile(r"tests/[A-Za-z0-9_./-]+\.py")


def _documented_test_paths() -> set[str]:
    paths = set()
    for doc in DOCS:
        for match in _COMMAND.finditer(doc.read_text(encoding="utf-8")):
            candidate = match.group(1).rstrip(".,;:)]}'\"")
            if _TEST_PATH.match(candidate):
                paths.add(candidate)
    return paths


def _check_only(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["bash", str(WRAPPER), "--check-only", *args],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        timeout=60,
    )


def test_documented_w4a_gb10_safe_paths_are_in_the_allowlist():
    """The allowlist itself names every documented test path.

    This is the static half of the guard: it reports the missing path even on
    a wrapper that has no dry-run mode yet.
    """

    required = _documented_test_paths() | set(REQUIRED_PATHS)
    allowlist = set(_ALLOWLIST_PATH.findall(WRAPPER.read_text(encoding="utf-8")))
    assert allowlist, "no test path found in the wrapper allowlist"
    missing = sorted(required - allowlist)
    assert not missing, (
        "docs tell readers to run these tests through "
        "tests/models/run_w4a_gb10_safe.sh, but the wrapper allowlist omits "
        f"them: {missing}"
    )


def test_documented_w4a_gb10_safe_test_paths_pass_the_allowlist():
    required = _documented_test_paths() | set(REQUIRED_PATHS)
    assert required, "no documented run_w4a_gb10_safe.sh test path found"

    missing = sorted(path for path in required if not (REPO_ROOT / path).is_file())
    assert not missing, f"documented test paths do not exist: {missing}"

    rejected = []
    for path in sorted(required):
        result = _check_only(path)
        if result.returncode != 0:
            rejected.append(f"{path} (exit {result.returncode}: {result.stderr.strip()})")
    assert not rejected, (
        "docs tell readers to run these tests through "
        "tests/models/run_w4a_gb10_safe.sh, but the wrapper allowlist rejects "
        "them:\n" + "\n".join(rejected)
    )


def test_check_only_still_rejects_unknown_paths():
    result = _check_only("tests/models/not_a_w4a_test.py")
    assert result.returncode == 2
    assert "Only the W4A tests" in result.stderr
