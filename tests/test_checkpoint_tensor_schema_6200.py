# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""Kernel-validated packed checkpoint tensor schemas (#6200).

The checkpoint continuation stores a versioned descriptor of every persistent
packed tensor, and the registered kernel declares the layouts it can legally
restore. Resume validates both before replacing a live module. These tests use
real CPU packers so a descriptor cannot silently drift from the artifact.
"""

import copy
import threading
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import load_file, save_file

from gptqmodel import OffloadConfig
from gptqmodel.looper.checkpoint_modules import packed_module_config
from gptqmodel.looper.checkpoint_store import CheckpointError
from gptqmodel.looper.checkpoint_tensor_schema import (
    capture_tensor_schema,
    restore_tensor_schema,
)
from gptqmodel.looper.gptq_checkpoint import QuantizationCheckpointAdapter
from gptqmodel.nn_modules.qlinear.cptc import CPTCLinear
from gptqmodel.nn_modules.qlinear.fitq import FITQLinear
from gptqmodel.nn_modules.qlinear.macaq import MacaqLinear
from gptqmodel.nn_modules.qlinear.nf12 import NF12Linear
from gptqmodel.nn_modules.qlinear.tetra_torch import TetraLinear
from gptqmodel.nn_modules.qlinear.torch import TorchLinear
from gptqmodel.nn_modules.qlinear.torch_awq import AwqTorchLinear
from gptqmodel.nn_modules.qlinear.twla import TwlaTorchLinear
from gptqmodel.quantization import macaq
from gptqmodel.quantization.config import (
    FORMAT,
    AWQConfig,
    CPTCConfig,
    FITQConfig,
    MacaqConfig,
    NF12Config,
    QuantizeConfig,
    TetraConfig,
    TWLAConfig,
)
from gptqmodel.utils.offload import restore_disk_offloaded_modules


IN_FEATURES = 128
OUT_FEATURES = 64


def _adapter(model, config, offload, kernel):
    adapter = QuantizationCheckpointAdapter()
    adapter.model = SimpleNamespace(
        model=model,
        quantize_config=config,
        qlinear_kernel=kernel,
        lm_head="lm_head",
    )
    adapter.execution = SimpleNamespace(
        execution_state_dict=dict, load_execution_state_dict=lambda state: None
    )
    adapter.processors = ()
    adapter.processor = SimpleNamespace(lock=threading.Lock())
    adapter.shared_state = {}
    adapter.offload = offload
    adapter._artifacts = {}
    return adapter


def _capture(adapter):
    state, payloads = adapter.capture()
    artifacts = {}
    for name, payload in payloads.items():
        path = adapter.offload / "bundles" / f"{name}.safetensors"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(payload)
        artifacts[name] = path
    return state, artifacts


def _reference(module):
    return {
        key: (tuple(value.shape), value.dtype, value.detach().clone())
        for key, value in module.state_dict().items()
    }


def _assert_materialized(tree, name, expected):
    assert restore_disk_offloaded_modules(tree, device=torch.device("cpu")) == []
    actual = tree.get_submodule(name).state_dict()
    assert actual.keys() == expected.keys()
    for key, (shape, dtype, value) in expected.items():
        assert tuple(actual[key].shape) == shape, key
        assert actual[key].dtype is dtype, key
        torch.testing.assert_close(actual[key], value, atol=0, rtol=0)


def _replace_with_plain(tree, name):
    original = tree.get_submodule(name)
    tree._modules[name] = torch.nn.Linear(
        original.in_features, original.out_features, bias=original.bias is not None
    )


def _awq_config():
    return AWQConfig(bits=4, group_size=128, format=FORMAT.GEMM, desc_act=False)


def _awq_module(*, scales_dtype=torch.bfloat16, bias_dtype=torch.float32):
    dense = torch.nn.Linear(IN_FEATURES, OUT_FEATURES, bias=True)
    with torch.no_grad():
        dense.weight.fill_(0.125)
        dense.bias.fill_(-257)
        dense.bias = dense.bias.to(bias_dtype)
    packed = AwqTorchLinear(
        bits=4,
        group_size=128,
        desc_act=False,
        sym=True,
        in_features=IN_FEATURES,
        out_features=OUT_FEATURES,
        bias=True,
        format=FORMAT.GEMM,
        register_buffers=True,
    )
    scales = torch.full(
        (OUT_FEATURES, IN_FEATURES // 128), 0.125, dtype=scales_dtype
    )
    zeros = torch.full_like(scales, 8)
    packed.pack(dense, scales, zeros)
    return packed


def test_awq_descriptor_materializes_with_independent_scale_and_bias_widths(tmp_path):
    config = _awq_config()
    packed = _awq_module()
    assert packed.scales.dtype is torch.bfloat16
    assert packed.bias.dtype is torch.float32
    expected = _reference(packed)

    tree = torch.nn.ModuleDict({"proj": packed})
    adapter = _adapter(tree, config, tmp_path, AwqTorchLinear)
    state, artifacts = _capture(adapter)
    descriptor = state["modules"]["proj"]["tensor_schema"]
    assert descriptor["version"] == 1
    assert descriptor["tensors"]["scales"]["dtype"] == "bfloat16"
    assert descriptor["tensors"]["bias"]["dtype"] == "float32"

    # The descriptor is authoritative: the legacy per-field hints may be gone.
    state["modules"]["proj"].pop("scales_dtype", None)
    state["modules"]["proj"].pop("bias_dtype", None)
    _replace_with_plain(tree, "proj")
    adapter.restore(state, artifacts)
    _assert_materialized(tree, "proj", expected)


def test_gptq_bias_width_materializes_from_the_descriptor(tmp_path):
    config = QuantizeConfig(bits=4, group_size=-1, format="gptq", desc_act=False)
    dense = torch.nn.Linear(IN_FEATURES, OUT_FEATURES, bias=True)
    with torch.no_grad():
        dense.weight.fill_(0.125)
        dense.bias.fill_(-257)
    packed = TorchLinear(
        bits=4,
        group_size=-1,
        desc_act=False,
        sym=True,
        in_features=IN_FEATURES,
        out_features=OUT_FEATURES,
        bias=True,
        pack_dtype=torch.int32,
        format=FORMAT.GPTQ,
        register_buffers=True,
    )
    scales = torch.full((OUT_FEATURES, 1), 0.125, dtype=torch.float32)
    zeros = torch.full((OUT_FEATURES, 1), 8, dtype=torch.int32)
    packed.pack(dense, scales, zeros, torch.zeros(IN_FEATURES, dtype=torch.int32))
    assert packed.bias.dtype is torch.float32
    expected = _reference(packed)

    tree = torch.nn.ModuleDict({"proj": packed})
    adapter = _adapter(tree, config, tmp_path, TorchLinear)
    state, artifacts = _capture(adapter)
    assert state["modules"]["proj"]["tensor_schema"]["tensors"]["bias"]["dtype"] == "float32"
    state["modules"]["proj"].pop("bias_dtype", None)

    _replace_with_plain(tree, "proj")
    adapter.restore(state, artifacts)
    _assert_materialized(tree, "proj", expected)


def test_nf12_populated_escape_table_materializes_from_the_descriptor(tmp_path):
    config = NF12Config(bits=12)
    dense = torch.nn.Linear(64, 16, bias=True)
    with torch.no_grad():
        dense.weight.fill_(1.0)
        dense.weight[:, ::2] = torch.tensor(2.0**-20, dtype=torch.float32)
        dense.bias.fill_(-3)
    packed = NF12Linear(
        bits=12,
        in_features=64,
        out_features=16,
        bias=True,
        pack_dtype=torch.int32,
        dtype=torch.float16,
        register_buffers=True,
    )
    packed.pack_original(dense)
    assert packed.nf12_escapes.shape[0] > 0
    expected = _reference(packed)

    tree = torch.nn.ModuleDict({"proj": packed})
    adapter = _adapter(tree, config, tmp_path, NF12Linear)
    state, artifacts = _capture(adapter)
    descriptor = state["modules"]["proj"]["tensor_schema"]["tensors"]
    assert descriptor["nf12_escapes"]["shape"] == [
        packed.nf12_escapes.shape[0],
        8,
    ]
    state["modules"]["proj"].pop("escape_rows", None)

    _replace_with_plain(tree, "proj")
    adapter.restore(state, artifacts)
    _assert_materialized(tree, "proj", expected)


def test_macaq_compute_dtype_layout_materializes_from_the_descriptor(tmp_path):
    config = MacaqConfig(bits=4)
    dense = torch.nn.Linear(IN_FEATURES, OUT_FEATURES, bias=True)
    with torch.no_grad():
        dense.weight.copy_(torch.randn(OUT_FEATURES, IN_FEATURES))
        dense.bias.fill_(-257)
    result = macaq.macaq_quantize_weight(
        dense.weight.detach(),
        torch.eye(IN_FEATURES),
        IN_FEATURES,
        rotation="hadamard",
        pre_mode="balance",
        do_flip=False,
        exp_screen=False,
        n_flip_iters=0,
    )
    packed = MacaqLinear(
        bits=4,
        group_size=32,
        in_features=IN_FEATURES,
        out_features=OUT_FEATURES,
        bias=True,
        pack_dtype=torch.int32,
        dtype=torch.bfloat16,
        register_buffers=True,
    )
    packed.pack(dense, macaq_result=result)
    assert packed.BH.dtype is torch.bfloat16
    assert packed.pre_scale.dtype is torch.bfloat16
    assert packed.bias.dtype is torch.float32
    expected = _reference(packed)

    tree = torch.nn.ModuleDict({"proj": packed})
    adapter = _adapter(tree, config, tmp_path, MacaqLinear)
    state, artifacts = _capture(adapter)
    descriptor = state["modules"]["proj"]["tensor_schema"]["tensors"]
    assert descriptor["BH"]["dtype"] == "bfloat16"
    assert descriptor["pre_scale"]["dtype"] == "bfloat16"
    assert state["modules"]["proj"]["compute_dtype"] == "torch.bfloat16"

    _replace_with_plain(tree, "proj")
    adapter.restore(state, artifacts)
    _assert_materialized(tree, "proj", expected)


def _two_awq_modules():
    tree = torch.nn.ModuleDict(
        {"proj0": _awq_module(), "proj1": _awq_module()}
    )
    config = _awq_config()
    adapter = _adapter(tree, config, None, AwqTorchLinear)
    return tree, adapter, config


def test_tampered_bundle_scale_dtype_raises_before_either_module_is_replaced(tmp_path):
    tree, adapter, _ = _two_awq_modules()
    adapter.offload = tmp_path
    state, artifacts = _capture(adapter)
    assert "tensor_schema" in state["modules"]["proj1"]

    bundle = artifacts["proj1"]
    tensors = load_file(str(bundle))
    tensors["scales"] = tensors["scales"].to(torch.float32)
    save_file(tensors, str(bundle), metadata={"format": "pt"})

    first, second = tree.proj0, tree.proj1
    with pytest.raises(CheckpointError, match="checkpoint tensor schema differs: proj1"):
        adapter.restore(state, artifacts)
    assert tree.proj0 is first
    assert tree.proj1 is second
    assert not (tmp_path / "proj0" / "index.json").exists()
    assert not (tmp_path / "proj1" / "index.json").exists()


def test_descriptor_and_bundle_agreeing_on_an_illegal_scale_shape_are_rejected(tmp_path):
    tree, adapter, _ = _two_awq_modules()
    adapter.offload = tmp_path
    state, artifacts = _capture(adapter)
    module_config = state["modules"]["proj1"]
    assert "tensor_schema" in module_config

    groups = IN_FEATURES // 128
    illegal_shape = [groups, OUT_FEATURES + 1]
    tensors = load_file(str(artifacts["proj1"]))
    tensors["scales"] = torch.zeros(illegal_shape, dtype=torch.bfloat16)
    save_file(tensors, str(artifacts["proj1"]), metadata={"format": "pt"})
    module_config["tensor_schema"]["tensors"]["scales"]["shape"] = illegal_shape

    first, second = tree.proj0, tree.proj1
    with pytest.raises(CheckpointError, match="checkpoint tensor schema differs: proj1"):
        adapter.restore(state, artifacts)
    assert tree.proj0 is first
    assert tree.proj1 is second
    assert not (tmp_path / "proj0" / "index.json").exists()
    assert not (tmp_path / "proj1" / "index.json").exists()


def test_legacy_fp16_awq_generation_without_a_scale_dtype_field_restores(tmp_path):
    config = _awq_config()
    packed = _awq_module(scales_dtype=torch.float16)
    assert packed.scales.dtype is torch.float16
    expected = _reference(packed)

    tree = torch.nn.ModuleDict({"proj": packed})
    adapter = _adapter(tree, config, tmp_path, AwqTorchLinear)
    state, artifacts = _capture(adapter)
    assert state["version"] == adapter.VERSION == 7
    assert state["modules"]["proj"]["tensor_schema"]["version"] == 1

    legacy = copy.deepcopy(state)
    legacy["version"] = 6
    legacy["modules"]["proj"].pop("tensor_schema")
    legacy["modules"]["proj"].pop("scales_dtype", None)
    _replace_with_plain(tree, "proj")
    adapter.restore(legacy, artifacts)
    _assert_materialized(tree, "proj", expected)


def test_capture_reusing_a_committed_bundle_records_that_artifact_header(tmp_path):
    config = _awq_config()
    packed = _awq_module()
    tree = torch.nn.ModuleDict({"proj": packed})
    adapter = _adapter(tree, config, tmp_path, AwqTorchLinear)
    state, artifacts = _capture(adapter)

    adapter._artifacts = artifacts
    reused_state, reused_artifacts = adapter.capture()

    assert reused_artifacts["proj"] == artifacts["proj"]
    assert (
        reused_state["modules"]["proj"]["tensor_schema"]
        == state["modules"]["proj"]["tensor_schema"]
    )


def _assert_illegal_layout_rejected(module, config, kernel, key, shape, dtype, mutate):
    module_config = packed_module_config(module, config, module_name="proj")
    rules = kernel.checkpoint_tensor_rules(module_config)
    assert rules is not None
    assert key in rules
    assert rules[key].accepts(shape, dtype)

    mutate(module)
    schema = capture_tensor_schema(module)
    with pytest.raises(CheckpointError, match="checkpoint tensor schema differs: proj"):
        restore_tensor_schema(
            module,
            schema,
            kernel=kernel,
            module_config=module_config,
            name="proj",
        )


def test_fitq_descriptor_rules_reject_an_illegal_stream_dtype():
    module = FITQLinear(
        bits=3, in_features=32, out_features=16, bias=True, register_buffers=True
    )
    _assert_illegal_layout_rejected(
        module,
        FITQConfig(bits=3, offload=OffloadConfig(enabled=False)),
        FITQLinear,
        "fitq_streams",
        (2, 24),
        torch.int32,
        lambda layer: setattr(layer, "fitq_streams", layer.fitq_streams.to(torch.int64)),
    )


def test_tetra_descriptor_rules_reject_an_illegal_code_dtype():
    module = TetraLinear(
        bits=2, in_features=48, out_features=8, bias=True, register_buffers=True
    )
    _assert_illegal_layout_rejected(
        module,
        TetraConfig(offload=OffloadConfig(enabled=False)),
        TetraLinear,
        "codes",
        (8, 2, 6),
        torch.uint8,
        lambda layer: setattr(layer, "codes", layer.codes.to(torch.int64)),
    )


def test_twla_descriptor_rules_reject_an_illegal_packed_dtype():
    module = TwlaTorchLinear(
        bits=2,
        in_features=32,
        out_features=8,
        bias=True,
        group_size=-1,
        sym=False,
        desc_act=False,
        register_buffers=True,
        bias_dtype=torch.float16,
    )
    _assert_illegal_layout_rejected(
        module,
        TWLAConfig(offload=OffloadConfig(enabled=False)),
        TwlaTorchLinear,
        "qweight",
        (2, 8),
        torch.int32,
        lambda layer: setattr(layer, "qweight", layer.qweight.to(torch.int64)),
    )


def test_cptc_descriptor_rules_reject_an_illegal_packed_dtype():
    module = CPTCLinear(4, 32, 16, True, register_buffers=True)
    _assert_illegal_layout_rejected(
        module,
        CPTCConfig(bits=4, offload=OffloadConfig(enabled=False)),
        CPTCLinear,
        "cptc_packed",
        (16, 1, 64),
        torch.uint8,
        lambda layer: setattr(layer, "cptc_packed", layer.cptc_packed.to(torch.int32)),
    )


def test_fitq_layout_materializes_from_the_descriptor(tmp_path):
    config = FITQConfig(bits=3, offload=OffloadConfig(enabled=False))
    packed = FITQLinear(
        bits=3, in_features=32, out_features=16, bias=True, register_buffers=True
    )
    expected = _reference(packed)

    tree = torch.nn.ModuleDict({"proj": packed})
    adapter = _adapter(tree, config, tmp_path, FITQLinear)
    state, artifacts = _capture(adapter)
    assert state["modules"]["proj"]["tensor_schema"]["tensors"]["fitq_streams"]["shape"] == [2, 24]

    _replace_with_plain(tree, "proj")
    adapter.restore(state, artifacts)
    _assert_materialized(tree, "proj", expected)


def test_tetra_layout_materializes_from_the_descriptor(tmp_path):
    config = TetraConfig(offload=OffloadConfig(enabled=False))
    packed = TetraLinear(
        bits=2, in_features=48, out_features=8, bias=True, register_buffers=True
    )
    expected = _reference(packed)

    tree = torch.nn.ModuleDict({"proj": packed})
    adapter = _adapter(tree, config, tmp_path, TetraLinear)
    state, artifacts = _capture(adapter)
    assert state["modules"]["proj"]["tensor_schema"]["tensors"]["codes"]["shape"] == [8, 2, 6]

    _replace_with_plain(tree, "proj")
    adapter.restore(state, artifacts)
    _assert_materialized(tree, "proj", expected)


def test_twla_layout_materializes_from_the_descriptor(tmp_path):
    config = TWLAConfig(offload=OffloadConfig(enabled=False))
    packed = TwlaTorchLinear(
        bits=2,
        in_features=32,
        out_features=8,
        bias=True,
        group_size=-1,
        sym=False,
        desc_act=False,
        register_buffers=True,
        bias_dtype=torch.float16,
    )
    expected = _reference(packed)

    tree = torch.nn.ModuleDict({"proj": packed})
    adapter = _adapter(tree, config, tmp_path, TwlaTorchLinear)
    state, artifacts = _capture(adapter)
    assert state["modules"]["proj"]["tensor_schema"]["tensors"]["qweight"]["shape"] == [2, 8]

    _replace_with_plain(tree, "proj")
    adapter.restore(state, artifacts)
    _assert_materialized(tree, "proj", expected)


def test_cptc_non_default_layout_materializes_from_the_descriptor(tmp_path):
    # The global config keeps CPTC's defaults; the committed descriptor must
    # carry the non-default trellis/block/YAQA constructor options.
    config = CPTCConfig(bits=4, offload=OffloadConfig(enabled=False))
    packed = CPTCLinear(
        4,
        32,
        16,
        True,
        trellis_depth=8,
        block_size=256,
        yaqa=True,
        register_buffers=True,
    )
    expected = _reference(packed)

    tree = torch.nn.ModuleDict({"proj": packed})
    adapter = _adapter(tree, config, tmp_path, CPTCLinear)
    state, artifacts = _capture(adapter)
    assert state["modules"]["proj"]["tensor_schema"]["tensors"]["cptc_packed"]["shape"] == [1, 2, 128]

    _replace_with_plain(tree, "proj")
    adapter.restore(state, artifacts)
    _assert_materialized(tree, "proj", expected)
    assert state["modules"]["proj"]["options"]["trellis_depth"] == 8
    assert state["modules"]["proj"]["options"]["block_size"] == 256
    assert state["modules"]["proj"]["options"]["yaqa"] is True
