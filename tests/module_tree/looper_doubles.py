# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""Shared looper doubles.

``ProcessorDouble`` is a ``LoopProcessor`` that skips ``__init__`` and takes
its state as keyword attributes, like the ``SimpleNamespace`` doubles it
replaces. The looper stages call the optional processor hooks directly, so a
double must inherit their ``LoopProcessor`` defaults instead of lacking them.

The ``gptq_model`` doubles serve ``ModuleLooper.create_named_modules``.

``ModuleLooper`` asks the owning model which module the calibration forward
should run on::

    packed_module = self.gptq_model._maybe_auto_dtype_cast_forward_module(
        source_module, device=..., named_module=subset[name]
    )

and replaces the subset module only when a different object comes back. The
production method returns the module unchanged when ``auto_dtype_cast`` is not
``AutoDtypeCast.AUTO_NF12``.

The model-tree tests below build dense fixtures that never model NF12 packing,
so they need exactly that disabled branch. These doubles keep the real
signature and the same-object contract, which is what the looper observes; they
must not become the only place the casting contract is exercised. The
cast-and-swap path is covered with a full harness in
``tests/test_auto_dtype_cast.py``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from gptqmodel.looper.loop_processor import LoopProcessor


if TYPE_CHECKING:  # pragma: no cover - typing only
    import torch
    from torch import nn

    from gptqmodel.looper.named_module import NamedModule


def no_auto_dtype_cast_forward(
    module: "nn.Module",
    *,
    device: "torch.device",
    named_module: "NamedModule",
) -> "nn.Module":
    """Return ``module`` unchanged, as an AUTO_NF12-disabled model would.

    Bind this directly on a ``SimpleNamespace`` fixture; it takes no ``self``.
    """

    return module


class NoAutoDtypeCastForward:
    """Mixin for class-based ``gptq_model`` doubles that never cast a module."""

    def _maybe_auto_dtype_cast_forward_module(
        self,
        module: "nn.Module",
        *,
        device: "torch.device",
        named_module: "NamedModule",
    ) -> "nn.Module":
        return no_auto_dtype_cast_forward(
            module, device=device, named_module=named_module
        )


class ProcessorDouble(LoopProcessor):
    """``LoopProcessor`` with only the given attributes and the base hook defaults.

    ``LoopProcessor.__init__`` is deliberately not called: it needs a tokenizer
    and a ``QuantizeConfig`` and builds the real calibration, lifecycle, lock and
    result state. These doubles replace ``SimpleNamespace`` processors, so a test
    sees exactly the attributes it passes plus the class-level hook defaults, and
    an attribute it does not pass stays missing as before.
    """

    # Plain attribute instead of the lifecycle property, so a double may assign
    # ``forward`` and an unset one reads as missing (None), as before.
    forward = None

    def __init__(self, **attrs):
        self.__dict__.update(attrs)
