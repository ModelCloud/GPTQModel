# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
# GPU=-1

"""The authoritative unit-test matrix must have an unattended trigger.

``unit_tests.yml`` plans the whole suite (1872 files via
``.github/scripts/ci_workflow.py``) but historically ran only on
``repository_dispatch`` and manual ``workflow_dispatch``. Nothing scheduled it,
so its last successful run was 2026-06-06 and a merge wave could break 100+
nodes without any workflow turning red.

These contracts keep the scheduled path working. A ``schedule`` event carries
no inputs, so every ``github.event.inputs.*`` reference must tolerate an empty
value — that is the same shape as ``repository_dispatch``, which the workflow
already supported, and it is what makes adding the schedule safe.
"""

from pathlib import Path

import pcre
import pytest


yaml = pytest.importorskip("yaml")

REPO_ROOT = Path(__file__).resolve().parents[1]
WORKFLOW = REPO_ROOT / ".github/workflows/unit_tests.yml"
REUSABLE = REPO_ROOT / ".github/workflows/unit_tests_reusable.yml"
RUNNER_OUTPUTS = REPO_ROOT / ".github/scripts/ci_write_runner_outputs.sh"


def _triggers():
    with WORKFLOW.open(encoding="utf-8") as fh:
        document = yaml.safe_load(fh)
    return document.get(True) or document.get("on") or {}


def test_the_matrix_has_a_scheduled_trigger():
    triggers = _triggers()

    assert "schedule" in triggers, (
        "unit_tests.yml must run on a schedule; with only repository_dispatch "
        "and workflow_dispatch it went dormant (last success 2026-06-06) and "
        "the 1872-file matrix could not catch a merge regression"
    )

    crons = [entry["cron"] for entry in triggers["schedule"] if "cron" in entry]
    assert crons, "the schedule trigger must define at least one cron entry"
    for cron in crons:
        assert len(cron.split()) == 5, (
            f"`{cron}` is not a five-field cron expression"
        )


def test_the_existing_triggers_are_preserved():
    """The schedule is an addition; the orchestrator and manual paths stay."""

    triggers = _triggers()

    assert "repository_dispatch" in triggers, (
        "the external PR orchestrator dispatches this workflow; removing the "
        "trigger would drop pull-request coverage entirely"
    )
    assert "workflow_dispatch" in triggers, (
        "manual dispatch is how a maintainer re-runs the matrix for a ref"
    )


def test_a_scheduled_run_cannot_require_a_dispatch_input():
    """A `schedule` event has no inputs, so `max-parallel` must stay optional.

    `check-vm` forwards `github.event.inputs['max-parallel']` straight into
    `ci_write_runner_outputs.sh`. If that script ever required the argument, a
    scheduled run would fail before any test executed.

    This only covers the *producer*: an optional argument means the script
    writes no `max-parallel` output, which the consumer must tolerate too — see
    ``test_the_reusable_matrix_tolerates_an_absent_max_parallel``.
    """

    script = RUNNER_OUTPUTS.read_text(encoding="utf-8")

    assert pcre.search(r'max_parallel="\$\{3:-\}"', script), (
        "ci_write_runner_outputs.sh must default `max_parallel` to empty "
        "(`${3:-}`) so a schedule event, which supplies no inputs, still works"
    )
    assert 'if [[ -n "$max_parallel" ]]' in script, (
        "the script must only emit `max-parallel` when a value was supplied"
    )


def test_the_reusable_matrix_tolerates_an_absent_max_parallel():
    """An unattended run writes no `max-parallel`, so the consumer must default it.

    A `schedule` event (and `repository_dispatch`) supplies no inputs, so
    ``ci_write_runner_outputs.sh`` writes no ``max-parallel`` output and
    ``check-vm.outputs['max-parallel']`` is the empty string. The reusable
    workflow then receives ``check_vm_max_parallel: ''``.

    Every other possibly-empty input in these workflows supplies its default
    *inside* the ``fromJSON`` call — ``github.event.inputs.pr_number || '0'``,
    ``inputs.matrix_json || '[]'``, ``needs.list-test-files.outputs.cpu-shard-indexes
    || '[0]'``. ``check_vm_max_parallel`` must do the same: an empty string is not
    valid JSON, so a bare ``fromJson(inputs.check_vm_max_parallel)`` would fail at
    matrix evaluation and no test would run.
    """

    with REUSABLE.open(encoding="utf-8") as fh:
        document = yaml.safe_load(fh)

    expression = document["jobs"]["test"]["strategy"]["max-parallel"]

    assert "check_vm_max_parallel" in expression, (
        "the reusable workflow should still size the matrix from the allocator "
        "payload"
    )
    assert pcre.search(r"fromJson\(\s*inputs\.check_vm_max_parallel\s*\|\|", expression), (
        "`fromJson(inputs.check_vm_max_parallel)` must supply a default inside "
        "the call (e.g. `|| '{}'`); a scheduled run passes an empty string, "
        "which is not valid JSON, and the matrix would fail to evaluate before "
        "any test ran"
    )
