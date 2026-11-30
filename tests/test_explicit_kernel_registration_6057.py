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
            from gptqmodel.nn_modules.qlinear.torch import TorchLinear
            from gptqmodel.quantization import FORMAT, METHOD
            from gptqmodel.utils.backend import BACKEND
            from tests.kernels.registration import external_torch_kernel


            class Probe(TorchLinear):
                SUPPORTS_FORMATS = TorchLinear.SUPPORTS_FORMATS


            Registered = external_torch_kernel(
                "Registered", SUPPORTS_BACKENDS=[BACKEND.GPTQ_TORCH_ATEN],
                SUPPORTS_METHODS=[METHOD.AWQ], SUPPORTS_FORMATS={FORMAT.LLM_AWQ: 5},
            )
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
            from gptqmodel.quantization import FORMAT, METHOD
            from gptqmodel.utils.backend import BACKEND
            from gptqmodel.utils.importer import (
                build_kernel_support_maps,
                get_kernel_inventory,
                register_kernel,
            )
            from tests.kernels.registration import external_torch_kernel

            before = list(get_kernel_inventory())

            base = dict(
                SUPPORTS_BACKENDS=[BACKEND.GPTQ_TORCH_ATEN],
                SUPPORTS_METHODS=[METHOD.AWQ],
            )
            bad = {
                "NonIntPriority": external_torch_kernel(
                    "NonIntPriority",
                    SUPPORTS_FORMATS={FORMAT.LLM_AWQ: "high"},
                    **base,
                ),
                "NonePriority": external_torch_kernel(
                    "NonePriority",
                    SUPPORTS_FORMATS={FORMAT.LLM_AWQ: None},
                    **base,
                ),
                "NonFormatKey": external_torch_kernel(
                    "NonFormatKey",
                    SUPPORTS_FORMATS={"not-a-format": 5},
                    **base,
                ),
                "EmptyFormats": external_torch_kernel("EmptyFormats", SUPPORTS_FORMATS={}, **base),
                "NoBackends": external_torch_kernel(
                    "NoBackends",
                    SUPPORTS_BACKENDS=[],
                    SUPPORTS_FORMATS={FORMAT.LLM_AWQ: 5},
                    SUPPORTS_METHODS=[METHOD.AWQ],
                ),
                "NoMethods": external_torch_kernel(
                    "NoMethods",
                    SUPPORTS_METHODS=[],
                    SUPPORTS_FORMATS={FORMAT.LLM_AWQ: 5},
                    SUPPORTS_BACKENDS=[BACKEND.GPTQ_TORCH_ATEN],
                ),
                # A hard opt-out is not a default: registration may not undo it.
                "OptedOut": external_torch_kernel(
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
            good = external_torch_kernel(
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
            from gptqmodel.quantization import FORMAT, METHOD
            from gptqmodel.utils.backend import BACKEND
            from gptqmodel.utils.importer import (
                build_kernel_support_maps,
                get_kernel_for_backend,
                get_kernel_inventory,
                register_kernel,
            )
            from tests.kernels.registration import external_torch_kernel

            KeepMe = external_torch_kernel(
                "KeepMe", SUPPORTS_BACKENDS=[BACKEND.GPTQ_TORCH_ATEN],
                SUPPORTS_METHODS=[METHOD.AWQ], SUPPORTS_FORMATS={FORMAT.LLM_AWQ: 7},
            )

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


def test_incomplete_registration_preserves_cpu_auto_selection():
    _assert_ok(
        _run(
            """
            import pytest
            import torch

            from gptqmodel.nn_modules.qlinear import BaseQuantLinear
            from gptqmodel.nn_modules.qlinear.torch import TorchLinear
            from gptqmodel.quantization import FORMAT, METHOD
            from gptqmodel.utils.backend import BACKEND
            from gptqmodel.utils.importer import get_kernel_inventory, register_kernel, select_quant_linear

            class Incomplete(BaseQuantLinear):
                SUPPORTS_BACKENDS = [BACKEND.GPTQ_TORCH_ATEN]
                SUPPORTS_METHODS = [METHOD.GPTQ]
                SUPPORTS_FORMATS = {FORMAT.GPTQ_P: 5}

            def cpu_candidates():
                return select_quant_linear(
                    bits=4, group_size=128, desc_act=False, sym=True, device="cpu",
                    format=FORMAT.GPTQ_P, dtype=torch.float16, pack_dtype=torch.int32,
                    multi_select=True,
                )

            before = cpu_candidates()
            assert TorchLinear in before
            with pytest.raises(ValueError, match="SUPPORTS_DEVICES"):
                register_kernel(Incomplete)
            assert Incomplete not in get_kernel_inventory()
            assert cpu_candidates() == before
            """
        )
    )


def test_registration_uses_the_lookup_backend_for_each_method():
    _assert_ok(
        _run(
            """
            import pytest
            import torch

            from gptqmodel.nn_modules.qlinear.torch import TorchLinear
            from gptqmodel.quantization import FORMAT, METHOD
            from gptqmodel.utils.backend import BACKEND
            from gptqmodel.utils.importer import (
                build_kernel_support_maps, get_kernel_for_backend, get_kernel_inventory,
                register_kernel, select_quant_linear,
            )
            from tests.kernels.registration import external_torch_kernel

            conflict = external_torch_kernel(
                "Conflict", SUPPORTS_BACKENDS=[BACKEND.TORCH], SUPPORTS_FORMATS={FORMAT.GPTQ: 10000},
            )
            warm, _ = build_kernel_support_maps()
            with pytest.raises(ValueError, match="Conflict.*gptq_torch.*TorchLinear"):
                register_kernel(conflict)
            assert conflict not in get_kernel_inventory()
            assert build_kernel_support_maps()[0] is warm
            assert get_kernel_for_backend(BACKEND.TORCH, METHOD.GPTQ, FORMAT.GPTQ) is TorchLinear

            # The same input alias resolves differently for each declared method.
            plugin = external_torch_kernel(
                "Plugin", SUPPORTS_BACKENDS=["torch_int8"], SUPPORTS_METHODS=[METHOD.AWQ, METHOD.GPTQ],
                SUPPORTS_FORMATS={FORMAT.GPTQ_P: 10000, FORMAT.LLM_AWQ: 10000},
            )
            register_kernel(plugin)
            auto, supported = build_kernel_support_maps()
            for method, fmt, canonical in (
                (METHOD.AWQ, FORMAT.LLM_AWQ, BACKEND.AWQ_TORCH_INT8),
                (METHOD.GPTQ, FORMAT.GPTQ_P, BACKEND.GPTQ_TORCH_INT8),
            ):
                assert auto[method][fmt][canonical] is plugin
                assert BACKEND.TORCH_INT8 not in auto[method][fmt]
                assert canonical in supported[method][fmt]
                assert BACKEND.TORCH_INT8 not in supported[method][fmt]
                for backend in (BACKEND.TORCH_INT8, canonical, BACKEND.AUTO):
                    assert select_quant_linear(
                        bits=4, group_size=128, desc_act=False, sym=True, device="cpu",
                        format=fmt, quant_method=method, backend=backend,
                        dtype=torch.float16, pack_dtype=torch.int32,
                    ) is plugin
            """
        )
    )
