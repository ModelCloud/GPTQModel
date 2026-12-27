# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from gptqmodel.nn_modules.qlinear.torch import TorchLinear


def external_torch_kernel(name, **declarations):
    """Build a selectable external kernel with the concrete Torch capabilities."""
    supports = {key: value for key, value in vars(TorchLinear).items() if key.startswith("SUPPORTS_")}
    return type(name, (TorchLinear,), {**supports, **declarations})
