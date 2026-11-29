# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""Public kernel-inventory accessor and registration input validation (#6057).

``tests/test_kernel_registry_membership_6057.py`` pins the selection contract:
an unregistered out-of-package subclass cannot displace a shipped owner, and a
registered triple resolves and joins the AUTO map. This file covers the two
parts of that contract that had no public entry point:

* ``get_kernel_inventory()`` is the public view of the classes selection can
  actually pick, as opposed to the ``iter_quant_linear_kernels()``
  introspection view that also reports unregistered subclasses.
* ``register_kernel()`` rejects non-kernel inputs before touching the registry.

Each assertion runs in a fresh interpreter, for the reason documented in the
membership suite: a class defined by an earlier test would otherwise stay in
``BaseQuantLinear.__subclasses__()`` and change the answer.
"""

from __future__ import annotations

import os
import subprocess
import sys
import textwrap
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]

_SCRUBBED_ENV = (
    "DEBUG",
    "GPTQMODEL_DEBUG_KERNEL_MAPS",
    "PYTHONPATH",
    "PYTHONSTARTUP",
)


def _run(code: str, *, module_dir: Path | None = None) -> subprocess.CompletedProcess:
    env = {key: value for key, value in os.environ.items() if key not in _SCRUBBED_ENV}
    paths = [str(REPO_ROOT)]
    if module_dir is not None:
        paths.insert(0, str(module_dir))
    env["PYTHONPATH"] = os.pathsep.join(paths)
    return subprocess.run(
        [sys.executable, "-c", textwrap.dedent(code)],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        timeout=600,
        env=env,
    )


def _assert_ok(completed: subprocess.CompletedProcess) -> None:
    assert completed.returncode == 0, completed.stderr[-4000:]


def test_get_kernel_inventory_is_the_public_selectable_view(tmp_path):
    """Inventory == shipped kernels + registrations, never bare subclasses."""

    (tmp_path / "external_probe.py").write_text(
        textwrap.dedent(
            """
            from gptqmodel.nn_modules.qlinear import BaseQuantLinear
            from gptqmodel.nn_modules.qlinear.torch import TorchLinear
            from gptqmodel.quantization import FORMAT, METHOD
            from gptqmodel.utils.backend import BACKEND


            class Probe(TorchLinear):
                SUPPORTS_FORMATS = TorchLinear.SUPPORTS_FORMATS


            class Registered(BaseQuantLinear):
                SUPPORTS_BACKENDS = [BACKEND.GPTQ_TORCH_ATEN]
                SUPPORTS_METHODS = [METHOD.AWQ]
                SUPPORTS_FORMATS = {FORMAT.LLM_AWQ: 5}
            """
        )
    )
    _assert_ok(
        _run(
            """
            import external_probe

            from gptqmodel.nn_modules.qlinear import BaseQuantLinear
            from gptqmodel.nn_modules.qlinear.torch import TorchLinear
            from gptqmodel.quantization import FORMAT, METHOD
            from gptqmodel.utils.backend import BACKEND
            from gptqmodel.utils.importer import (
                get_kernel_for_backend,
                get_kernel_inventory,
                iter_quant_linear_kernels,
                register_kernel,
            )

            inventory = get_kernel_inventory()
            assert inventory, "inventory must not be empty"
            # Shipped kernels are selectable and reported.
            assert TorchLinear in inventory
            assert all(issubclass(cls, BaseQuantLinear) for cls in inventory)

            # The public accessor and the introspection view disagree exactly on
            # the unregistered out-of-package subclass.
            assert external_probe.Probe in iter_quant_linear_kernels()
            assert external_probe.Probe not in inventory

            # Registration publishes membership to the same accessor.
            assert register_kernel(external_probe.Registered) is external_probe.Registered
            assert external_probe.Registered in get_kernel_inventory()
            key = BACKEND.GPTQ_TORCH_ATEN, METHOD.AWQ, FORMAT.LLM_AWQ
            assert get_kernel_for_backend(*key) is external_probe.Registered

            # Re-registering is idempotent and does not duplicate the entry.
            register_kernel(external_probe.Registered)
            assert get_kernel_inventory().count(external_probe.Registered) == 1
            """,
            module_dir=tmp_path,
        )
    )


def test_register_kernel_rejects_non_kernel_types():
    """A malformed registration raises before the registry is touched."""

    _assert_ok(
        _run(
            """
            from gptqmodel.utils.importer import get_kernel_inventory, register_kernel

            before = list(get_kernel_inventory())

            for bad in (object, "NotAClass", None, 7):
                try:
                    register_kernel(bad)
                except TypeError as exc:
                    assert "BaseQuantLinear" in str(exc), (bad, str(exc))
                else:
                    raise AssertionError(f"register_kernel({bad!r}) was accepted")

            assert get_kernel_inventory() == before, "rejected input changed the inventory"
            """
        )
    )


def test_register_kernel_validates_the_kernel_declaration():
    """A malformed declaration raises at registration, not at every later lookup.

    The map builder rejects a non-int ``SUPPORTS_FORMATS`` priority. Before this
    check, such a class registered successfully and then made *every* map build
    raise, leaving the process unable to select any kernel.
    """

    _assert_ok(
        _run(
            """
            from gptqmodel.nn_modules.qlinear import BaseQuantLinear
            from gptqmodel.quantization import FORMAT, METHOD
            from gptqmodel.utils.backend import BACKEND
            from gptqmodel.utils.importer import (
                build_kernel_support_maps,
                get_kernel_inventory,
                register_kernel,
            )

            before = list(get_kernel_inventory())

            def kernel(name, **declarations):
                return type(name, (BaseQuantLinear,), declarations)

            base = dict(
                SUPPORTS_BACKENDS=[BACKEND.GPTQ_TORCH_ATEN],
                SUPPORTS_METHODS=[METHOD.AWQ],
            )
            bad = {
                "NonIntPriority": kernel(
                    "NonIntPriority",
                    SUPPORTS_FORMATS={FORMAT.LLM_AWQ: "high"},
                    **base,
                ),
                "NonePriority": kernel(
                    "NonePriority",
                    SUPPORTS_FORMATS={FORMAT.LLM_AWQ: None},
                    **base,
                ),
                "NonFormatKey": kernel(
                    "NonFormatKey",
                    SUPPORTS_FORMATS={"not-a-format": 5},
                    **base,
                ),
                "EmptyFormats": kernel("EmptyFormats", SUPPORTS_FORMATS={}, **base),
                "NoBackends": kernel(
                    "NoBackends",
                    SUPPORTS_FORMATS={FORMAT.LLM_AWQ: 5},
                    SUPPORTS_METHODS=[METHOD.AWQ],
                ),
                "NoMethods": kernel(
                    "NoMethods",
                    SUPPORTS_FORMATS={FORMAT.LLM_AWQ: 5},
                    SUPPORTS_BACKENDS=[BACKEND.GPTQ_TORCH_ATEN],
                ),
                # A hard opt-out is not a default: registration may not undo it.
                "OptedOut": kernel(
                    "OptedOut",
                    SUPPORTS_FORMATS={FORMAT.LLM_AWQ: 5},
                    SUPPORTS_BACKEND_SELECTION=False,
                    **base,
                ),
            }

            for name, cls in bad.items():
                try:
                    register_kernel(cls)
                except ValueError as exc:
                    assert name in str(exc), (name, str(exc))
                else:
                    raise AssertionError(f"{name} registered despite a bad declaration")

            assert get_kernel_inventory() == before, "a rejected class changed the inventory"

            # The registry must still be usable after every rejection.
            build_kernel_support_maps.cache_clear()
            build_kernel_support_maps()

            # A well-formed class still registers and joins the inventory.
            good = kernel(
                "GoodKernel", SUPPORTS_FORMATS={FORMAT.LLM_AWQ: 5}, **base
            )
            assert register_kernel(good) is good
            assert good in get_kernel_inventory()
            """
        )
    )


def test_registration_survives_a_map_cache_reset():
    """A cache reset drops derived maps, not the user's explicit declarations."""

    _assert_ok(
        _run(
            """
            from gptqmodel.nn_modules.qlinear import BaseQuantLinear
            from gptqmodel.quantization import FORMAT, METHOD
            from gptqmodel.utils.backend import BACKEND
            from gptqmodel.utils.importer import (
                build_kernel_support_maps,
                get_kernel_for_backend,
                get_kernel_inventory,
                register_kernel,
            )

            class KeepMe(BaseQuantLinear):
                SUPPORTS_BACKENDS = [BACKEND.GPTQ_TORCH_ATEN]
                SUPPORTS_METHODS = [METHOD.AWQ]
                SUPPORTS_FORMATS = {FORMAT.LLM_AWQ: 7}

            key = BACKEND.GPTQ_TORCH_ATEN, METHOD.AWQ, FORMAT.LLM_AWQ
            register_kernel(KeepMe)
            assert get_kernel_for_backend(*key) is KeepMe

            build_kernel_support_maps.cache_clear()

            assert KeepMe in get_kernel_inventory(), (
                "cache_clear() unregistered an explicit declaration"
            )
            assert get_kernel_for_backend(*key) is KeepMe
            """
        )
    )
