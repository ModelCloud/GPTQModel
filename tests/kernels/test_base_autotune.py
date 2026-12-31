# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import torch

from gptqmodel.kernel_capabilities import KERNEL_FEATURE, KernelConstraints
from gptqmodel.models._const import DEVICE, PLATFORM
from gptqmodel.nn_modules.qlinear import BaseQuantLinear
from gptqmodel.quantization import METHOD
from gptqmodel.utils.backend import BACKEND


class _AutotuneTestKernel(BaseQuantLinear):
    TRAITS = frozenset([])
    SUPPORTS = frozenset([KERNEL_FEATURE.TRAINING])
    from gptqmodel.nn_modules.qlinear._compile_support import COMPILE_LEVEL
    CONSTRAINTS = KernelConstraints(backends=[BACKEND.TORCH], methods=[METHOD.GPTQ], formats={}, bits=[4], group_sizes=[4], desc_act=[False], sym=[True], in_features_divisible_by=[1], out_features_divisible_by=[1], pack_dtypes=[torch.int32], adapters=[], devices=[DEVICE.ALL], platforms=[PLATFORM.ALL], dtypes=[torch.float16, torch.float32, torch.bfloat16], compile_level=COMPILE_LEVEL.EAGER)

    def __init__(self, *, autotune: bool):
        self.AUTOTUNE = autotune
        self.autotune_calls = 0
        super().__init__(
            bits=4,
            in_features=4,
            out_features=4,
            bias=False,
            backend=BACKEND.TORCH,
            adapter=None,
            register_buffers=False,
            validate_kwargs={
                "group_size": 4,
                "desc_act": False,
                "sym": True,
                "pack_dtype": torch.int32,
            },
        )

    def _autotune(self, x: torch.Tensor):
        self.autotune_calls += 1
        return (x.shape, x.dtype)

    def forward(self, x: torch.Tensor):
        self.maybe_autotune(x)
        return x


def test_base_quant_linear_autotune_runs_once_per_instance():
    module = _AutotuneTestKernel(autotune=True).eval()
    x = torch.randn(2, 4)

    module(x)
    module(x)

    assert module.autotune_calls == 1
    assert module.get_autotune_result() == (x.shape, x.dtype)


def test_base_quant_linear_autotune_disabled_by_default():
    module = _AutotuneTestKernel(autotune=False).eval()
    x = torch.randn(2, 4)

    module(x)
    module(x)

    assert module.autotune_calls == 0
    assert module.get_autotune_result() is None


def test_base_quant_linear_clear_autotune_reenables_autotune():
    module = _AutotuneTestKernel(autotune=True).eval()
    x = torch.randn(2, 4)

    module(x)
    assert module.autotune_calls == 1

    module.clear_autotune()
    module(x)

    assert module.autotune_calls == 2


def test_base_quant_linear_train_mode_clears_autotune_state():
    module = _AutotuneTestKernel(autotune=True).eval()
    x = torch.randn(2, 4)

    module(x)
    module.train(True)
    module.train(False)
    module(x)

    assert module.autotune_calls == 2
