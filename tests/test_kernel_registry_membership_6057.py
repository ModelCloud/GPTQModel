# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""Kernel selection membership is explicit for out-of-package subclasses (#6057).

#3469 restricted the lazy AUTO maps to shipped kernel classes, but explicit
backend lookup still walked the interpreter's live subclasses. A test helper or
downstream class that merely inherited a shipped kernel's declarations became a
second owner and made ``get_kernel_for_backend()`` raise "Multiple kernels
matched". These tests pin the contract: introspection keeps seeing every
subclass, while lookup/AUTO/fallback read one inventory seeded by the shipped
package plus explicit ``register_kernel()`` entries.

Each assertion runs in a fresh interpreter so a pytest session that already
imported other test doubles cannot change the answer.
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


_PROBE_MODULE = """
from gptqmodel.nn_modules.qlinear.torch import TorchLinear


class Probe(TorchLinear):
    SUPPORTS_FORMATS = TorchLinear.SUPPORTS_FORMATS
"""


def test_external_subclass_keeps_builtin_owner_with_cold_maps(tmp_path):
    """A subclass imported before the first lookup must not become selectable."""

    (tmp_path / "external_probe.py").write_text(_PROBE_MODULE)
    _assert_ok(
        _run(
            """
            from gptqmodel.nn_modules.qlinear.torch import TorchLinear
            from gptqmodel.quantization import FORMAT, METHOD
            from gptqmodel.utils.backend import BACKEND
            from gptqmodel.utils.importer import (
                _registry_kernel_classes,
                build_kernel_support_maps,
                get_auto_backend_kernel_mapping,
                get_kernel_for_backend,
                iter_quant_linear_kernels,
            )

            key = BACKEND.GPTQ_TORCH, METHOD.GPTQ, FORMAT.GPTQ

            # Lookup before the external module exists; the AUTO map stays cold.
            assert get_kernel_for_backend(*key) is TorchLinear
            assert build_kernel_support_maps.cache_info().currsize == 0

            import external_probe

            # Lookup after the external import, still on a cold AUTO map.
            assert get_kernel_for_backend(*key) is TorchLinear
            assert build_kernel_support_maps.cache_info().currsize == 0

            # Cold AUTO map, built after the subclass already exists.
            auto = get_auto_backend_kernel_mapping()
            assert auto[METHOD.GPTQ][FORMAT.GPTQ][BACKEND.GPTQ_TORCH] is TorchLinear

            # Introspection still reports the subclass; selection does not.
            assert external_probe.Probe in iter_quant_linear_kernels()
            assert external_probe.Probe not in _registry_kernel_classes()
            """,
            module_dir=tmp_path,
        )
    )


def test_external_subclass_keeps_builtin_owner_with_warm_maps(tmp_path):
    """Warm maps and explicit lookup survive a later external import."""

    (tmp_path / "external_probe.py").write_text(_PROBE_MODULE)
    _assert_ok(
        _run(
            """
            from gptqmodel.nn_modules.qlinear.torch import TorchLinear
            from gptqmodel.quantization import FORMAT, METHOD
            from gptqmodel.utils.backend import BACKEND
            from gptqmodel.utils.importer import (
                get_auto_backend_kernel_mapping,
                get_kernel_for_backend,
                iter_quant_linear_kernels,
            )

            key = BACKEND.GPTQ_TORCH, METHOD.GPTQ, FORMAT.GPTQ

            # Look up and warm the AUTO map before the external module exists.
            assert get_kernel_for_backend(*key) is TorchLinear
            warm_auto = get_auto_backend_kernel_mapping()
            assert warm_auto[METHOD.GPTQ][FORMAT.GPTQ][BACKEND.GPTQ_TORCH] is TorchLinear

            import external_probe

            # Both routes keep the built-in owner; the map is still warm.
            assert get_kernel_for_backend(*key) is TorchLinear
            auto = get_auto_backend_kernel_mapping()
            assert auto is warm_auto
            assert auto[METHOD.GPTQ][FORMAT.GPTQ][BACKEND.GPTQ_TORCH] is TorchLinear

            assert external_probe.Probe in iter_quant_linear_kernels()
            """,
            module_dir=tmp_path,
        )
    )


_REGISTERED_MODULE = """
from gptqmodel.nn_modules.qlinear.torch import TorchLinear
from gptqmodel.quantization import FORMAT, METHOD
from gptqmodel.utils.backend import BACKEND


class FirstExternal(TorchLinear):
    SUPPORTS_BACKENDS = [BACKEND.GPTQ_TORCH_ATEN]
    SUPPORTS_METHODS = [METHOD.GPTQ]
    SUPPORTS_FORMATS = {FORMAT.GPTQ_P: 5}


class SecondExternal(TorchLinear):
    SUPPORTS_BACKENDS = [BACKEND.GPTQ_TORCH_ATEN]
    SUPPORTS_METHODS = [METHOD.GPTQ]
    SUPPORTS_FORMATS = {FORMAT.GPTQ_P: 5}


class ShippedClone(TorchLinear):
    SUPPORTS_BACKENDS = [BACKEND.GPTQ_TORCH]
    SUPPORTS_METHODS = [METHOD.GPTQ]
    SUPPORTS_FORMATS = {FORMAT.GPTQ: 5}
"""


def test_registered_external_triple_resolves_and_joins_auto_map(tmp_path):
    (tmp_path / "external_registered.py").write_text(_REGISTERED_MODULE)
    _assert_ok(
        _run(
            """
            import external_registered

            from gptqmodel.quantization import FORMAT, METHOD
            from gptqmodel.utils.backend import BACKEND
            from gptqmodel.utils.importer import (
                _registry_kernel_classes,
                get_auto_backend_kernel_mapping,
                get_kernel_for_backend,
                register_kernel,
            )

            key = BACKEND.GPTQ_TORCH_ATEN, METHOD.GPTQ, FORMAT.GPTQ_P

            try:
                get_kernel_for_backend(*key)
            except ValueError:
                pass
            else:
                raise AssertionError("distinct external triple unexpectedly already owned")

            # Warm the AUTO map before registration: membership must invalidate it.
            warm_auto = get_auto_backend_kernel_mapping()
            assert BACKEND.GPTQ_TORCH_ATEN not in warm_auto[METHOD.GPTQ][FORMAT.GPTQ_P]

            assert register_kernel(external_registered.FirstExternal) is external_registered.FirstExternal
            # Re-registering the same class is idempotent.
            assert register_kernel(external_registered.FirstExternal) is external_registered.FirstExternal

            assert get_kernel_for_backend(*key) is external_registered.FirstExternal
            auto = get_auto_backend_kernel_mapping()
            assert auto is not warm_auto
            assert auto[METHOD.GPTQ][FORMAT.GPTQ_P][BACKEND.GPTQ_TORCH_ATEN] is external_registered.FirstExternal
            assert external_registered.FirstExternal in _registry_kernel_classes()
            """,
            module_dir=tmp_path,
        )
    )


def test_conflicting_registration_names_both_owners_and_keeps_inventory(tmp_path):
    (tmp_path / "external_registered.py").write_text(_REGISTERED_MODULE)
    _assert_ok(
        _run(
            """
            import external_registered

            from gptqmodel.nn_modules.qlinear.torch import TorchLinear
            from gptqmodel.quantization import FORMAT, METHOD
            from gptqmodel.utils.backend import BACKEND
            from gptqmodel.utils.importer import (
                _registry_kernel_classes,
                get_auto_backend_kernel_mapping,
                get_kernel_for_backend,
                register_kernel,
            )

            key = BACKEND.GPTQ_TORCH_ATEN, METHOD.GPTQ, FORMAT.GPTQ_P
            register_kernel(external_registered.FirstExternal)

            try:
                register_kernel(external_registered.SecondExternal)
            except ValueError as exc:
                message = str(exc)
                assert "FirstExternal" in message, message
                assert "SecondExternal" in message, message
            else:
                raise AssertionError("duplicate registration was accepted")

            # The original registered owner is still selectable everywhere.
            assert get_kernel_for_backend(*key) is external_registered.FirstExternal
            auto = get_auto_backend_kernel_mapping()
            assert auto[METHOD.GPTQ][FORMAT.GPTQ_P][BACKEND.GPTQ_TORCH_ATEN] is external_registered.FirstExternal
            assert external_registered.SecondExternal not in _registry_kernel_classes()

            # A shipped owner is protected the same way.
            try:
                register_kernel(external_registered.ShippedClone)
            except ValueError as exc:
                message = str(exc)
                assert "ShippedClone" in message, message
                assert "TorchLinear" in message, message
            else:
                raise AssertionError("registration replaced a shipped owner")

            shipped_key = BACKEND.GPTQ_TORCH, METHOD.GPTQ, FORMAT.GPTQ
            assert get_kernel_for_backend(*shipped_key) is TorchLinear
            assert external_registered.ShippedClone not in _registry_kernel_classes()
            """,
            module_dir=tmp_path,
        )
    )


def test_shipped_priority_zero_reader_keeps_explicit_and_fallback_routes():
    """A priority-zero reader is inventory, not an AUTO candidate."""

    _assert_ok(
        _run(
            """
            import torch

            from gptqmodel.models._const import DEVICE
            from gptqmodel.nn_modules.qlinear.gemv_fast_awq import LLMAwqTorchLinear
            from gptqmodel.quantization import FORMAT, METHOD
            from gptqmodel.utils.backend import BACKEND
            from gptqmodel.utils.importer import (
                _portable_fallback,
                get_auto_backend_kernel_mapping,
                get_kernel_for_backend,
                select_quant_linear,
            )

            key = BACKEND.AWQ_TORCH, METHOD.AWQ, FORMAT.LLM_AWQ
            assert get_kernel_for_backend(*key) is LLMAwqTorchLinear
            assert _portable_fallback(METHOD.AWQ, FORMAT.LLM_AWQ, {DEVICE.CPU}) is LLMAwqTorchLinear

            auto = get_auto_backend_kernel_mapping()
            assert BACKEND.AWQ_TORCH not in auto[METHOD.AWQ][FORMAT.LLM_AWQ]

            selected = select_quant_linear(
                bits=4,
                group_size=128,
                desc_act=False,
                sym=False,
                device=DEVICE.CPU,
                backend=BACKEND.AUTO,
                format=FORMAT.LLM_AWQ,
                quant_method=METHOD.AWQ,
                pack=False,
                pack_dtype=torch.int16,
            )
            assert selected is LLMAwqTorchLinear
            """
        ),
    )
