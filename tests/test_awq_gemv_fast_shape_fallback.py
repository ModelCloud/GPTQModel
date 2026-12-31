# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""AWQ shape fallback must stay inside the checkpoint format.

GEMV_FAST and LLM_AWQ store ``out_features`` in 128-wide interleaved tiles. A
GQA ``k_proj``/``v_proj`` of 4 x 48 = 192 (TinyMoE, Mixtral-style small
models) or DeepSeek-V2's ``kv_a_proj_with_mqa`` (576) cannot be stored in that
layout. The shape fallback picked the GEMM-layout ``AwqTorchLinear`` for those
modules, so quantize() calibrated the first layer and then crashed in finalize
with ``AwqTorchLinear does not support pack_dtype: torch.int16``. Even with a
matching pack dtype, a GEMM-layout module inside a GEMV_FAST checkpoint would
not load.
"""

from types import SimpleNamespace

import pytest
import torch
from torch import nn

from gptqmodel.looper.awq_processor import AWQProcessor
from gptqmodel.looper.named_module import NamedModule
from gptqmodel.nn_modules.qlinear.gemm_awq import AwqGEMMLinear
from gptqmodel.nn_modules.qlinear.gemv_awq import AwqGEMVLinear
from gptqmodel.nn_modules.qlinear.gemv_fast_awq import AwqGEMVFastLinear, LLMAwqLinear
from gptqmodel.nn_modules.qlinear.torch_awq import AwqTorchLinear
from gptqmodel.quantization import FORMAT, METHOD
from gptqmodel.quantization.config import CalibrationConfig, QuantizeConfig
from gptqmodel.utils.load_policy import PlacementConfig


_KERNEL_BY_FORMAT = {
    FORMAT.GEMM: AwqGEMMLinear,
    FORMAT.GEMV: AwqGEMVLinear,
    FORMAT.GEMV_FAST: AwqGEMVFastLinear,
    FORMAT.LLM_AWQ: LLMAwqLinear,
}


def _processor(fmt: FORMAT) -> AWQProcessor:
    qcfg = QuantizeConfig(
        bits=4,
        group_size=128,
        desc_act=False,
        placement=PlacementConfig(device="cpu"),
        method=METHOD.AWQ,
        format=fmt,
    )
    gptq_model = SimpleNamespace(
        qlinear_kernel=_KERNEL_BY_FORMAT[fmt],
        lm_head="lm_head",
        quantize_config=qcfg,
    )
    return AWQProcessor(
        tokenizer=None,
        qcfg=qcfg,
        calibration=CalibrationConfig(),
        gptq_model=gptq_model,
        model=None,
        calculate_w_wq_diff=False,
    )


def _named(linear: nn.Linear, full_name: str) -> NamedModule:
    return NamedModule(
        linear,
        name=full_name.rsplit(".", 1)[-1],
        full_name=full_name,
        layer_index=0,
    )


@pytest.mark.parametrize("fmt", [FORMAT.GEMV, FORMAT.GEMV_FAST, FORMAT.LLM_AWQ])
@pytest.mark.parametrize(
    "in_features,out_features",
    [(384, 192), (2048, 576), (8192, 288)],
    ids=["gqa_k_proj_384x192", "dsv2_kv_a_proj_2048x576", "x_proj_8192x288"],
)
def test_non_gemm_format_never_falls_back_to_the_gemm_layout(fmt, in_features, out_features):
    processor = _processor(fmt)

    resolved = processor._resolve_qlinear_kernel(
        "model.layers.0.self_attn.k_proj",
        in_features=in_features,
        out_features=out_features,
    )

    # Whatever kernel is chosen must write this checkpoint's own layout.
    assert resolved is not AwqTorchLinear
    assert fmt in resolved.CONSTRAINTS.formats


@pytest.mark.parametrize("fmt", [FORMAT.GEMV_FAST, FORMAT.LLM_AWQ])
@pytest.mark.parametrize(
    "in_features,out_features",
    [(384, 192), (2048, 576)],
    ids=["gqa_k_proj_384x192", "dsv2_kv_a_proj_2048x576"],
)
def test_unrepresentable_module_fails_before_calibration(fmt, in_features, out_features):
    processor = _processor(fmt)
    module = _named(
        nn.Linear(in_features, out_features, bias=False, dtype=torch.float16),
        "model.layers.0.self_attn.k_proj",
    )

    with pytest.raises(
        ValueError,
        match=rf"AWQ FORMAT\.{fmt.name} cannot pack module `model\.layers\.0\.self_attn\.k_proj`",
    ):
        processor.preprocess(module)

    # Rejected before any capture task exists for the module.
    assert "k_proj" not in processor.tasks


@pytest.mark.parametrize("fmt", [FORMAT.GEMV, FORMAT.GEMV_FAST, FORMAT.LLM_AWQ, FORMAT.GEMM])
def test_representable_module_keeps_the_native_kernel(fmt):
    processor = _processor(fmt)
    module = _named(
        nn.Linear(2048, 2048, bias=False, dtype=torch.float16),
        "model.layers.0.self_attn.q_proj",
    )

    assert processor._resolve_qlinear_kernel(
        module.full_name, in_features=2048, out_features=2048
    ) is _KERNEL_BY_FORMAT[fmt]
    processor.preprocess(module)
    assert "q_proj" in processor.tasks


def test_gemm_still_falls_back_to_awq_torch_linear():
    """The #4567 GEMM fallback is unchanged."""

    processor = _processor(FORMAT.GEMM)

    assert processor._resolve_qlinear_kernel(
        "model.layers.0.mixer.x_proj", in_features=8192, out_features=288
    ) is AwqTorchLinear
