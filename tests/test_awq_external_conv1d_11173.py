# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""AWQ must preserve the layout contract of external ``transformers.Conv1D``.

``transformers.Conv1D`` stores ``[in_features, out_features]`` and is not a
package-owned module. AWQ branches on the Conv1D layout when staging the
quantized weight and when deriving fold groups, so those checks must recognize
the external class too.
"""

from types import SimpleNamespace

import pytest
import torch
from datashoal import SafeTensors

from gptqmodel import OffloadConfig
from gptqmodel.looper.awq_processor import AWQProcessor
from gptqmodel.looper.named_module import NamedModule
from gptqmodel.models.awq_folds import AWQFoldDeclaration, canonical_awq_folds
from gptqmodel.nn_modules.qlinear.gemm_awq import AwqGEMMLinear
from gptqmodel.nn_modules.qlinear.torch_awq import AwqTorchLinear
from gptqmodel.quantization.awq.fold_rules import FALLBACK, OK, check_replay, declared_fold, weight_reads
from gptqmodel.quantization.config import FORMAT, AWQConfig, CalibrationConfig
from gptqmodel.utils.load_policy import PlacementConfig
from gptqmodel.weight_loader import safe_open
from gptqmodel_torch.conv1d import Conv1D as PackageConv1D
from tests.accelerator_gates import requires_nvidia_cuda


def _external_conv1d():
    return pytest.importorskip("transformers").Conv1D


@pytest.fixture(params=["package", "transformers"])
def conv1d_type(request):
    return PackageConv1D if request.param == "package" else _external_conv1d()


def _processor(model, *, device="cpu", **config):
    processor = AWQProcessor(
        tokenizer=None,
        qcfg=AWQConfig(placement=PlacementConfig(device=device), offload=OffloadConfig(enabled=False), **config),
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
def test_external_conv1d_layout_survives_pack_save_reload_and_forward(tmp_path):
    """An external Conv1D keeps its caller layout through quantization and packing."""

    torch.manual_seed(11173)
    source = _external_conv1d()(nx=32, nf=8).to(dtype=torch.float16)
    source.bias.copy_(torch.linspace(-0.1, 0.1, 8))
    model = torch.nn.Sequential(source)
    processor = _processor(
        model, bits=8, group_size=-1, sym=False, format=FORMAT.GEMM,
    )
    named = NamedModule(source, name="0", full_name="0", layer_index=0)

    processor.apply_quant({"0": named}, [])

    # The caller's Conv1D contract is [in_features, out_features].
    assert named.weight.data.shape == (32, 8)
    x = torch.randn(2, 32, dtype=torch.float16)
    expected = source(x)

    processor.pack_module(named)
    packed = model[0]
    assert isinstance(packed, AwqTorchLinear)
    assert packed.in_features == 32
    assert packed.out_features == 8
    assert packed.qweight.shape[0] == 32

    # The packed module must round-trip through a checkpoint and still infer.
    state = {key: value.contiguous() for key, value in packed.state_dict().items()}
    checkpoint = tmp_path / "model.safetensors"
    SafeTensors.save(checkpoint, state, metadata={"format": "pt"})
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
    with safe_open(checkpoint, device="cpu") as reader:
        reloaded.load_state_dict({key: reader.get_tensor(key) for key in reader.keys()})
    reloaded.post_init()

    for key, tensor in reloaded.state_dict().items():
        torch.testing.assert_close(tensor, state[key], rtol=0, atol=0)
    actual = reloaded(x)
    assert actual.shape == (2, 8)
    torch.testing.assert_close(actual, packed(x), rtol=0, atol=0)
    torch.testing.assert_close(actual, expected, rtol=2e-3, atol=2e-3)


@pytest.mark.skipif(not requires_nvidia_cuda(), reason="Requires CUDA AWQ GEMM")
@torch.inference_mode()
def test_external_conv1d_pack_uses_same_format_shape_fallback():
    source = _external_conv1d()(nx=128, nf=64).to(dtype=torch.float16)
    model = torch.nn.Sequential(source)
    processor = _processor(model, device="cuda", bits=4, group_size=-1, sym=False, format=FORMAT.GEMM)
    processor.gptq_model.qlinear_kernel = AwqGEMMLinear
    named = NamedModule(source, name="0", full_name="0", layer_index=0)

    processor.apply_quant({"0": named}, [])
    inputs = torch.randn(512, 128, dtype=torch.float16)
    expected = source(inputs)
    processor.pack_module(named)
    packed = model[0]
    assert type(packed) is AwqTorchLinear
    packed.cuda()
    for rows in (1, 512):
        torch.testing.assert_close(packed(inputs[:rows].cuda()).cpu(), expected[:rows], rtol=2e-3, atol=2e-3)


def test_awq_reader_discovery_uses_conv1d_input_axis(conv1d_type):
    module = conv1d_type(nx=32, nf=8)
    assert weight_reads(module, 32)
    assert not weight_reads(module, 8)


@pytest.mark.parametrize("role", ["target", "consumer"])
def test_declared_awq_fold_rejects_conv1d_reader(conv1d_type, role):
    """Declared fold readers must own [out, in] weights."""

    layer = torch.nn.Module()
    layer.source = torch.nn.Linear(8, 8, bias=False)
    layer.target = torch.nn.Linear(8, 8, bias=False)
    setattr(layer, role, conv1d_type(nx=8, nf=8))
    plan = SimpleNamespace(find=lambda path: SimpleNamespace(quantize=path != "consumer", flags=()))

    verdict = declared_fold(
        layer,
        plan,
        SimpleNamespace(
            source="source",
            targets=("target",),
            consumers=("consumer",) if role == "consumer" else (),
            span_roots=False,
            boundary=None,
        ),
        0,
        {},
    )
    assert verdict.kind == "raise"
    assert verdict.path == role
    assert "has no [out, in] weight" in verdict.reason


@pytest.mark.parametrize("role", ["target", "consumer", "unscored target"])
def test_awq_replay_rejects_square_conv1d_reader(conv1d_type, role):
    layer = torch.nn.Module()
    layer.source = torch.nn.LayerNorm(8)
    layer.target = torch.nn.Linear(8, 8)
    layer.reader = torch.nn.Linear(8, 8)
    x = torch.randn(2, 8)

    def check():
        layers = [layer.target, layer.reader] if role == "target" else [layer.target]
        return check_replay(
            layer, layer.source, layers, x, layer,
            consumers=["reader"] if role == "consumer" else (),
            fold_layers=[layer.target, layer.reader] if role == "unscored target" else (),
        )

    assert check()[0].kind == OK
    layer.reader = conv1d_type(nx=8, nf=8)
    verdict, replay_targets = check()
    assert verdict.kind == FALLBACK
    assert not replay_targets


@pytest.mark.parametrize("layout", ["dense", "quantized", "shared input tag"])
def test_awq_canonical_fold_preserves_shared_norm_with_conv1d_reader(conv1d_type, layout):
    layer = torch.nn.Module()
    layer.norm = torch.nn.LayerNorm(8)
    layer.branch = torch.nn.Module()
    layer.branch.linear = torch.nn.Linear(8, 8)
    layer.branch.other = torch.nn.Linear(8, 16)
    quantized = layout != "dense"
    flags = ("in=shared",) if layout == "shared input tag" else ()
    specs = {
        "norm": SimpleNamespace(quantize=False, flags=(), roles=()),
        "branch.linear": SimpleNamespace(quantize=True, flags=flags, roles=()),
        "branch.other": SimpleNamespace(quantize=quantized, flags=flags, roles=()),
    }
    plan = SimpleNamespace(find=specs.get, is_moe=lambda path: False, moe_roots=lambda: ())
    blocks = [["norm:!"], ["branch.linear"]]
    if layout == "shared input tag":
        blocks.append(["branch.other"])
    else:
        blocks[-1].append("branch.other" if quantized else "branch.other:!")

    fold, = canonical_awq_folds(plan, layer, blocks)
    assert fold.source == "norm"
    assert "branch.other" in (*fold.targets, *fold.consumers)

    layer.branch.other = conv1d_type(nx=8, nf=16)
    assert canonical_awq_folds(plan, layer, blocks) == []
    declared = [AWQFoldDeclaration("norm", ("branch.linear",))]
    with pytest.raises(ValueError, match=r"branch\.other.*\[in, out\]"):
        canonical_awq_folds(plan, layer, blocks, declared=declared)


def test_dense_conv1d_in_later_tagged_block_blocks_shared_fold(conv1d_type):
    layer = torch.nn.Module()
    layer.norm = torch.nn.LayerNorm(8)
    layer.linear = torch.nn.Linear(8, 8)
    layer.other = conv1d_type(nx=8, nf=16)
    specs = {
        "norm": SimpleNamespace(quantize=False, flags=(), roles=()),
        "linear": SimpleNamespace(quantize=True, flags=("in=shared",), roles=()),
        "other": SimpleNamespace(quantize=False, flags=("in=other",), roles=()),
    }
    plan = SimpleNamespace(find=specs.get, is_moe=lambda path: False, moe_roots=lambda: ())
    blocks = [["norm:!"], ["linear"], ["other:!"]]
    fold, = canonical_awq_folds(plan, layer, blocks)
    assert fold.source == "norm"

    specs["other"].flags = ("in=shared",)
    assert canonical_awq_folds(plan, layer, blocks) == []
    with pytest.raises(ValueError, match=r"other.*\[in, out\]"):
        canonical_awq_folds(plan, layer, blocks, declared=[AWQFoldDeclaration("norm", ("linear",))])
