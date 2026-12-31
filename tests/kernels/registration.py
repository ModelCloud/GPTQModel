# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from gptqmodel.kernel_capabilities import KERNEL_FEATURE
from gptqmodel.nn_modules.qlinear.torch import TorchLinear


def external_torch_kernel(name, **declarations):
    """Build a selectable external kernel with the concrete Torch capabilities."""
    from dataclasses import replace

    features = TorchLinear.SUPPORTS
    if not declarations.pop("backend_selection", True):
        features = features - {KERNEL_FEATURE.BACKEND_SELECTION}
    return type(name, (TorchLinear,), {
        "TRAITS": TorchLinear.TRAITS, "SUPPORTS": features,
        "CONSTRAINTS": replace(TorchLinear.CONSTRAINTS, **declarations),
    })
