# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
# GPU=-1

"""The pull-request smoke lane must stay a real, CPU-only gate.

``unit_tests.yml`` owns the authoritative matrix but is dispatch-only and runs
on the self-hosted pool, so it cannot gate a review. ``pr_suite_smoke.yml`` is
the cheap public-runner complement. These contracts keep it from decaying into
a green job that tests nothing:

* it must still be triggered by ``pull_request``;
* it must force CPU so it runs on a runner with no accelerator;
* the loading-contract globs must still match real files (a rename would
  otherwise silently shrink the lane);
* the collection job must keep covering the whole ``tests`` tree.
"""

import re
from pathlib import Path

import pytest


yaml = pytest.importorskip("yaml")

REPO_ROOT = Path(__file__).resolve().parents[1]
WORKFLOW = REPO_ROOT / ".github/workflows/pr_suite_smoke.yml"
TESTS_DIR = REPO_ROOT / "tests"

# A rename that drops the lane below this many files is a real coverage loss,
# not a cosmetic change: the family covered 31 files when the lane was added.
MIN_LOADING_CONTRACT_FILES = 24


def _load_workflow():
    with WORKFLOW.open(encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def _job(document, name):
    jobs = document.get("jobs") or {}
    assert name in jobs, f"{WORKFLOW.name} no longer defines the `{name}` job"
    return jobs[name]


def _run_blocks(job):
    return [
        step["run"]
        for step in job.get("steps") or []
        if isinstance(step, dict) and isinstance(step.get("run"), str)
    ]


def _loading_contract_globs():
    """Return the globs from the `files=(...)` block of the contract job."""

    for block in _run_blocks(_job(_load_workflow(), "loading-contracts")):
        match = re.search(r"files=\((.*?)\)", block, re.S)
        if match is None:
            continue
        return [
            line.strip()
            for line in match.group(1).splitlines()
            if line.strip() and not line.strip().startswith("#")
        ]
    raise AssertionError(
        f"{WORKFLOW.name} must select the contract tests with a `files=(...)` glob block"
    )


def test_the_lane_is_triggered_by_a_pull_request():
    triggers = _load_workflow().get(True) or _load_workflow().get("on") or {}

    assert "pull_request" in triggers, (
        "pr_suite_smoke.yml must run on pull_request; a dispatch-only workflow "
        "cannot gate a review (that is why unit_tests.yml went dormant)"
    )
    paths = triggers["pull_request"].get("paths") or []
    assert "gptqmodel/**" in paths, "a change under gptqmodel/ must run the lane"
    assert "tests/**" in paths, "a change under tests/ must run the lane"


def test_the_lane_forces_a_cpu_only_runner():
    env = _load_workflow().get("env") or {}

    assert env.get("CUDA_VISIBLE_DEVICES") == "", (
        "the lane must set CUDA_VISIBLE_DEVICES to the empty string so it runs "
        "on a runner with no accelerator and CUDA tests skip instead of fail"
    )


def test_every_contract_glob_still_matches_files():
    globs = _loading_contract_globs()
    assert globs, "the loading-contract job selects no files"

    matched = set()
    for pattern in globs:
        hits = {path.name for path in TESTS_DIR.glob(pattern)}
        assert hits, (
            f"the loading-contract glob `{pattern}` matches nothing in tests/; "
            "update the glob (not the file list) when the family is renamed"
        )
        matched |= hits

    assert len(matched) >= MIN_LOADING_CONTRACT_FILES, (
        f"the loading-contract lane only matches {len(matched)} files, below the "
        f"{MIN_LOADING_CONTRACT_FILES} it covered when it was added; a rename has "
        "silently shrunk the gate"
    )


def test_the_collection_job_covers_the_whole_suite():
    blocks = _run_blocks(_job(_load_workflow(), "collect"))
    collect = [block for block in blocks if "--collect-only" in block]

    assert collect, "the collect job must run pytest --collect-only"
    assert any("tests" in block for block in collect), (
        "the collection gate must cover the whole tests tree, not a subset"
    )


def test_the_lane_does_not_duplicate_the_curated_matrix():
    """It is a complement to unit_tests.yml, not a second full matrix."""

    triggers = _load_workflow().get(True) or _load_workflow().get("on") or {}

    assert "push" not in triggers, (
        "the smoke lane should not run on every push: unit_tests.yml already "
        "owns post-merge coverage, and duplicating it doubles CI cost"
    )


def test_the_slow_model_tree_job_is_nightly_only():
    """The ~12 min definition sweep must never slow down a pull request."""

    document = _load_workflow()
    job = _job(document, "module-tree")

    assert job.get("if") == "github.event_name != 'pull_request'", (
        "the module-tree job must be excluded from pull_request runs; it takes "
        "~12.5 min CPU-only and belongs in the nightly slot"
    )

    triggers = document.get(True) or document.get("on") or {}
    assert "schedule" in triggers, (
        "the module-tree job only runs on a non-PR event, so the workflow must "
        "define a schedule for it to ever execute"
    )

    blocks = _run_blocks(job)
    assert any("module_tree" in block for block in blocks), (
        "the module-tree job must run the module_tree suite"
    )
