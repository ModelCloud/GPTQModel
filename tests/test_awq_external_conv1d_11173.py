# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""AWQ must preserve the layout contract of external ``transformers.Conv1D``.

``transformers.Conv1D`` stores ``[in_features, out_features]`` and is not a
package-owned module. AWQ branches on the Conv1D layout when staging the
quantized weight and when deriving fold groups, so those checks must recognize
the external class too.
"""

import io
from types import SimpleNamespace

import pytest
import torch
import transformers

from gptqmodel.looper.awq_processor import AWQProcessor
from gptqmodel.looper.named_module import NamedModule
from gptqmodel.models.awq_folds import _weight_2d
from gptqmodel.nn_modules.qlinear.torch_awq import AwqTorchLinear
from gptqmodel.quantization.awq.fold_rules import declared_fold
from gptqmodel.quantization.config import FORMAT, AWQConfig, CalibrationConfig
from gptqmodel_torch.conv1d import Conv1D as PackageConv1D


def _processor(model, **config):
    processor = AWQProcessor(
        tokenizer=None,
        qcfg=AWQConfig(device="cpu", **config),
        calibration=CalibrationConfig(),
        gptq_model=SimpleNamespace(
            model=model,
            qlinear_kernel=AwqTorchLinear,
            rotary_embedding=None,
            lm_head="lm_head",
        ),
        model=model,
        calculate_w_wq_diff=False,
    )
    processor.draw_progress = lambda *args: None
    processor.log_new_row = lambda *args: None
    return processor


@torch.inference_mode()
def test_external_conv1d_layout_survives_pack_save_reload_and_forward():
    """An external Conv1D keeps its caller layout through quantization and packing."""

    torch.manual_seed(11173)
    source = transformers.Conv1D(nx=32, nf=8).to(dtype=torch.float16)
    model = torch.nn.Sequential(source)
    processor = _processor(
        model, bits=8, group_size=-1, sym=False, format=FORMAT.GEMM,
    )
    named = NamedModule(source, name="0", full_name="0", layer_index=0)

    processor.apply_quant({"0": named}, [])

    # The caller's Conv1D contract is [in_features, out_features].
    assert named.weight.data.shape == (32, 8)

    processor.pack_module(named)
    packed = model[0]
    assert isinstance(packed, AwqTorchLinear)
    assert packed.in_features == 32
    assert packed.out_features == 8
    assert packed.qweight.shape[0] == 32

    # The packed module must round-trip through a checkpoint and still infer.
    state_file = io.BytesIO()
    torch.save(packed.state_dict(), state_file)
    state_file.seek(0)
    reloaded = AwqTorchLinear(
        bits=8,
        group_size=-1,
        sym=False,
        desc_act=False,
        in_features=32,
        out_features=8,
        bias=True,
        register_buffers=True,
    )
    reloaded.load_state_dict(torch.load(state_file, map_location="cpu", weights_only=True))
    reloaded.post_init()

    x = torch.randn(2, 32, dtype=torch.float16)
    expected = packed(x)
    actual = reloaded(x)
    assert actual.shape == (2, 8)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize(
    "module_cls",
    [PackageConv1D, transformers.Conv1D],
    ids=["package", "transformers"],
)
def test_awq_fold_helpers_reject_conv1d_as_out_in_linear(module_cls):
    """Both Conv1D implementations have [in, out] storage, not [out, in]."""

    if module_cls is transformers.Conv1D:
        module = module_cls(nx=32, nf=8)
    else:
        module = module_cls(nf=8, nx=32)

    assert _weight_2d(module) is None


@pytest.mark.parametrize(
    "module_cls",
    [PackageConv1D, transformers.Conv1D],
    ids=["package", "transformers"],
)
def test_declared_awq_fold_rejects_conv1d_target(module_cls):
    """A declared fold target must own an [out, in] weight, not a Conv1D."""

    if module_cls is transformers.Conv1D:
        target = module_cls(nx=32, nf=8)
    else:
        target = module_cls(nf=8, nx=32)
    layer = torch.nn.Module()
    layer.source = torch.nn.Linear(8, 8, bias=False)
    layer.target = target

    class Plan:
        def find(self, path):
            return SimpleNamespace(quantize=True, flags=())

    verdict = declared_fold(
        layer,
        Plan(),
        SimpleNamespace(
            source="source",
            targets=("target",),
            consumers=(),
            span_roots=False,
            boundary=None,
        ),
        0,
        {},
    )
    assert verdict.kind == "raise"
    assert "has no [out, in] weight" in verdict.reason
