# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import importlib
import os
import subprocess
import sys
from inspect import signature
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from gptqmodel.looper.gptq_processor import GPTQProcessor, clone_gptq_config_for_module
from gptqmodel.looper.loop_processor import (
    CalibrationTypes,
    CheckpointSupport,
    ForwardConfig,
    ProcessorLifecycleConfig,
)
from gptqmodel.looper.stage_subset import _resolve_subset_calibration_coverage_policy
from gptqmodel.models import ProcessorStep, QuantizationRunPlan
from gptqmodel.models._const import DEVICE
from gptqmodel.models.quantization_run_plan import (
    _CHECKPOINT_ROLE_BY_STEP,
    processor_class,
)
from gptqmodel.nn_modules.qlinear.torch import TorchLinear
from gptqmodel.quantization.config import FORMAT, METHOD, CalibrationConfig, QuantizeConfig
from gptqmodel.utils.backend import BACKEND
from gptqmodel.utils.model import create_quant_module


def test_repro_issue_2326_script_imports_lifecycle_contracts():
    """Diagnostics must track the lifecycle API, not the removed ExecutionConfig."""

    script = Path(__file__).parents[1] / "scripts" / "repro_issue_2326.py"
    result = subprocess.run(
        [sys.executable, str(script)],
        capture_output=True,
        text=True,
        env={**os.environ, "CUDA_VISIBLE_DEVICES": ""},
        timeout=120,
    )

    assert "ImportError" not in result.stderr, result.stderr
    # No visible CUDA device: the script exits with its documented precondition
    # code instead of failing during import.
    assert result.returncode == 2, result.stderr


def test_run_plan_is_the_single_processor_chain_contract():
    config = QuantizeConfig(
        bits=4,
        group_size=128,
        method=METHOD.GPTQ,
        dynamic={r"+:^model\.layers\.0\.self_attn\.q_proj$": {"bits": 3}},
    )

    plan = QuantizationRunPlan.build(
        config,
        format_code=FORMAT.GPTQ,
        pack_backend=None,
        loop_backend=None,
        batch_size=2,
        needs_lora=False,
    )

    assert plan.processors == (ProcessorStep.GPTQ,)
    assert plan.checkpoint_supported
    assert plan.describe()["format"] == FORMAT.GPTQ.value


def test_run_plan_normalizes_string_backend_for_diagnostics():
    config = QuantizeConfig(bits=4, group_size=128, method=METHOD.GPTQ)

    plan = QuantizationRunPlan.build(
        config,
        format_code=FORMAT.GPTQ,
        pack_backend=BACKEND.GPTQ_TORCH,
        loop_backend="torch",
        batch_size=1,
        needs_lora=False,
    )

    assert plan.loop_backend is BACKEND.GPTQ_TORCH
    assert plan.describe()["loop_backend"] == BACKEND.GPTQ_TORCH.value


def test_run_plan_preserves_auto_backend_for_diagnostics():
    config = QuantizeConfig(bits=4, group_size=128, method=METHOD.GPTQ)

    plan = QuantizationRunPlan.build(
        config,
        format_code=FORMAT.GPTQ,
        pack_backend=None,
        loop_backend=BACKEND.AUTO,
        batch_size=1,
        needs_lora=False,
    )

    assert plan.loop_backend is BACKEND.AUTO
    assert plan.describe()["loop_backend"] == BACKEND.AUTO.value


def test_checkpoint_roles_match_processor_lifecycles():
    for step, role in _CHECKPOINT_ROLE_BY_STEP.items():
        declared = processor_class(step).lifecycle.checkpointing
        assert declared.value == role, step

    for step in set(ProcessorStep) - set(_CHECKPOINT_ROLE_BY_STEP):
        declared = processor_class(step).lifecycle.checkpointing
        assert declared is CheckpointSupport.UNSUPPORTED, step


def test_processor_forward_delegates_to_mutable_lifecycle():
    processor = GPTQProcessor(
        tokenizer=None,
        qcfg=QuantizeConfig(bits=4, group_size=128, method=METHOD.GPTQ),
        calibration=CalibrationConfig(),
    )

    assert processor.forward.required is True
    processor.lifecycle.forward = ForwardConfig(required=False)
    assert processor.forward.required is False


def test_lifecycle_calibration_policy_is_declared_by_processor():
    processor = SimpleNamespace(
        lifecycle=ProcessorLifecycleConfig(
            calibration=CalibrationTypes.EACH_MODULE_NEEDS_INPUT,
            checkpointing=CheckpointSupport.PRIMARY,
        )
    )

    policy = _resolve_subset_calibration_coverage_policy(processor, fallback=None)

    assert policy.validate_input_coverage
    assert policy.prune_uncovered_modules


# Error text each processor raised before the eight copies were folded into
# ``LoopProcessor.verify_calibration_dataset``. AWQ and QQQ really did say
# "GPTQProcessor"; G2PTQ inherits GPTQ's text.
_MISSING_CALIBRATION_ERRORS = {
    ("gptqmodel.looper.gptq_processor", "GPTQProcessor"): "GPTQProcessor",
    ("gptqmodel.looper.g2ptq_processor", "G2PTQProcessor"): "GPTQProcessor",
    ("gptqmodel.looper.awq_processor", "AWQProcessor"): "GPTQProcessor",
    ("gptqmodel.looper.qqq_processor", "QQQProcessor"): "GPTQProcessor",
    ("gptqmodel.looper.native_processor", "NativeProcessor"): "NativeProcessor",
    ("gptqmodel.looper.exllamav3_processor", "EXL3Processor"): "EXL3Processor",
    ("gptqmodel.looper.macaq_processor", "MacaqProcessor"): "MacaqProcessor",
    ("gptqmodel.looper.vptq_processor", "VPTQProcessor"): "VPTQProcessor",
    ("gptqmodel.looper.aqlm_processor", "AQLMProcessor"): "AQLMProcessor",
    ("gptqmodel.looper.paro_processor", "ParoProcessor"): "ParoProcessor",
}


def _bare_processor(module_name, class_name, calibration_dataset):
    processor = object.__new__(getattr(importlib.import_module(module_name), class_name))
    processor.calibration_dataset = calibration_dataset
    return processor


@pytest.mark.parametrize(("module_name", "class_name"), sorted(_MISSING_CALIBRATION_ERRORS))
@pytest.mark.parametrize("processor_index", [0, 1])
def test_calibrated_processors_keep_their_missing_dataset_error(module_name, class_name, processor_index):
    owner = _MISSING_CALIBRATION_ERRORS[(module_name, class_name)]

    with pytest.raises(ValueError) as excinfo:
        _bare_processor(module_name, class_name, None).verify_calibration_dataset(processor_index)
    assert str(excinfo.value) == f"{owner}'s calibration_dataset must be provided."

    for dataset in ([], [{"input_ids": [1]}]):
        assert _bare_processor(module_name, class_name, dataset).verify_calibration_dataset(processor_index) is True


@pytest.mark.parametrize(
    ("module_name", "class_name"),
    [
        ("gptqmodel.looper.loop_processor", "LoopProcessor"),
        ("gptqmodel.looper.weight_only_processor", "WeightOnlyProcessor"),
        ("gptqmodel.looper.shared_input", "SharedInputCaptureProcessor"),
    ],
)
def test_processors_without_calibration_owner_do_not_check_the_dataset(module_name, class_name):
    # No ``calibration_dataset`` attribute: the default must not read it.
    processor = object.__new__(getattr(importlib.import_module(module_name), class_name))

    assert processor.verify_calibration_dataset(0) is None


def test_processor_lifecycle_config_is_mutable():
    lifecycle = ProcessorLifecycleConfig()
    lifecycle.calibration = CalibrationTypes.EACH_MODULE_NEEDS_INPUT

    assert lifecycle.calibration is CalibrationTypes.EACH_MODULE_NEEDS_INPUT


def test_processor_constructor_accepts_forward_config():
    parameters = signature(GPTQProcessor).parameters

    assert parameters["forward"].default is None
    assert "calibration" in parameters
    assert "prepare_dataset_func" not in parameters
    assert "calibration_concat_size" not in parameters
    assert "calibration_sort" not in parameters
    assert "calibration_concat_separator" not in parameters
    assert "batch_size" not in parameters
    assert "require_fwd" not in parameters


def test_calibration_config_groups_dataset_pipeline_settings():
    def prepare(**kwargs):
        return []

    config = CalibrationConfig(
        dataset=["sample"], concat_size=2048, sort="desc", concat_separator="\n", batch_size=4
    ).bind(prepare)

    assert config.dataset == ["sample"]
    assert config.prepare_dataset is prepare
    assert config.concat_size == 2048
    assert config.sort == "desc"
    assert config.concat_separator == "\n"
    assert config.batch_size == 4


def test_lifecycle_use_returns_configured_copy():
    lifecycle = ProcessorLifecycleConfig()
    configured = lifecycle.use(
        ForwardConfig(
            required=False,
            replay_after_process=False,
            all_modules_in_single_pass=True,
            subset_early_stop=True,
            activation_capture=True,
            capture_layer_context=True,
        )
    )

    assert configured is not lifecycle
    assert configured.forward.required is False
    assert configured.forward.replay_after_process is False
    assert configured.forward.all_modules_in_single_pass is True
    assert configured.forward.subset_early_stop is True
    assert configured.forward.activation_capture is True
    assert configured.forward.capture_layer_context is True
    assert lifecycle.forward.required is True
    assert lifecycle.forward.replay_after_process is True
    assert lifecycle.forward.all_modules_in_single_pass is False
    assert lifecycle.forward.subset_early_stop is False
    assert lifecycle.forward.activation_capture is False
    assert lifecycle.forward.capture_layer_context is False


def test_resolved_module_config_is_ordered_and_immutable():
    config = QuantizeConfig(
        bits=4,
        group_size=128,
        dynamic={
            r"-:^model\.layers\.0\.mlp\.down_proj$": {},
            r"+:^model\.layers\.0\.": {"bits": 3, "group_size": 64},
        },
    )

    selected = config.resolve_module_config("model.layers.0.self_attn.q_proj")
    excluded = config.resolve_module_config("model.layers.0.mlp.down_proj")
    assert selected.source_pattern.endswith(r"model\.layers\.0\.")
    assert selected.get("bits") == 3
    assert excluded.excluded

    config.dynamic[selected.source_pattern] = {"bits": 2, "group_size": 32}
    assert selected.get("bits") == 3
    assert config.resolve_module_config("model.layers.0.self_attn.q_proj").get("bits") == 2


def test_one_module_snapshot_drives_clone_and_pack_settings():
    from gptqmodel.looper.checkpoint_modules import (
        packed_module_config,
        restore_packed_module,
    )

    config = QuantizeConfig(
        bits=4,
        group_size=128,
        dynamic={r"+:^proj$": {"bits": 3, "group_size": 64}},
    )
    resolved_cfg = config.resolve_module_config("proj")
    config.dynamic[r"+:^proj$"] = {"bits": 2, "group_size": 32}

    clone = clone_gptq_config_for_module(config, "proj", resolved_cfg=resolved_cfg)

    assert clone.bits == 3
    assert clone.group_size == 64

    model = torch.nn.Module()
    model.proj = torch.nn.Linear(128, 128, bias=False, dtype=torch.float16)
    create_quant_module(
        name="proj",
        linear_cls=TorchLinear,
        bits=config.bits,
        desc_act=False,
        dynamic=config.dynamic,
        group_size=config.group_size,
        module=model,
        submodule=model.proj,
        sym=True,
        device=DEVICE.CPU,
        lm_head_name="lm_head",
        pack_dtype=torch.int32,
        format=FORMAT.GPTQ,
        resolved_module_config=resolved_cfg,
    )
    assert model.proj.bits == 3
    assert model.proj.group_size == 64

    module_config = packed_module_config(model.proj, clone, module_name="proj")
    restored = restore_packed_module(
        module_config,
        name="proj",
        config=clone,
        kernel=TorchLinear,
        lm_head_name="lm_head",
    )
    assert restored.bits == 3
    assert restored.group_size == 64


def test_dynamic_pack_dtype_is_normalized_during_module_creation():
    config = QuantizeConfig(
        bits=4,
        group_size=32,
        dynamic={r"+:^proj$": {"bits": 8, "pack_dtype": "int16"}},
    )
    resolved_cfg = config.resolve_module_config("proj")
    model = torch.nn.Module()
    model.proj = torch.nn.Linear(128, 128, bias=False, dtype=torch.float16)

    create_quant_module(
        name="proj",
        linear_cls=TorchLinear,
        bits=4,
        desc_act=False,
        dynamic=config.dynamic,
        group_size=32,
        module=model,
        submodule=model.proj,
        sym=True,
        device=DEVICE.CPU,
        lm_head_name="lm_head",
        pack_dtype=torch.int32,
        format=FORMAT.GPTQ,
        resolved_module_config=resolved_cfg,
    )

    assert model.proj.bits == 8
    assert model.proj.pack_dtype is torch.int16


def test_module_snapshot_cannot_leak_to_another_pack_name():
    config = QuantizeConfig(dynamic={r"+:^other$": {"bits": 3}})
    resolved_cfg = config.resolve_module_config("other")
    model = torch.nn.Module()
    model.proj = torch.nn.Linear(16, 16, bias=False, dtype=torch.float16)

    with pytest.raises(ValueError, match="does not match quantized module name"):
        create_quant_module(
            name="proj",
            linear_cls=TorchLinear,
            bits=4,
            desc_act=False,
            dynamic=config.dynamic,
            group_size=128,
            module=model,
            submodule=model.proj,
            sym=True,
            device=DEVICE.CPU,
            lm_head_name="lm_head",
            pack_dtype=torch.int32,
            format=FORMAT.GPTQ,
            resolved_module_config=resolved_cfg,
        )


def test_packing_and_checkpoint_share_one_constructor_config():
    from gptqmodel.quantization.module_config import (
        module_constructor_config,
        resolve_module_constructor_config,
    )

    config = QuantizeConfig(
        bits=4,
        group_size=128,
        desc_act=False,
        sym=True,
        pack_dtype=torch.int32,
        format=FORMAT.GPTQ,
        dynamic={
            r"+:^proj$": {
                "bits": 8,
                "group_size": 64,
                "sym": False,
                "pack_dtype": "int16",
            },
        },
    )
    resolved_cfg = config.resolve_module_config("proj")

    packed = resolve_module_constructor_config(
        bits=4,
        group_size=128,
        desc_act=False,
        sym=True,
        pack_dtype=torch.int32,
        format=FORMAT.GPTQ,
        overrides=resolved_cfg.overrides,
    )
    assert packed.bits == 8
    assert packed.group_size == 64
    assert packed.sym is False
    assert packed.pack_dtype is torch.int16

    model = torch.nn.Module()
    model.proj = torch.nn.Linear(64, 64, bias=False, dtype=torch.float16)
    create_quant_module(
        name="proj",
        linear_cls=TorchLinear,
        bits=config.bits,
        desc_act=config.desc_act,
        dynamic=config.dynamic,
        group_size=config.group_size,
        module=model,
        submodule=model.proj,
        sym=config.sym,
        device=DEVICE.CPU,
        lm_head_name="lm_head",
        pack_dtype=config.pack_dtype,
        format=FORMAT.GPTQ,
        resolved_module_config=resolved_cfg,
    )

    # Checkpoint derives its config from the packed module, not a second field
    # inventory, and must agree with the config packing used.
    checkpoint = module_constructor_config(model.proj, config, module_name="proj")
    assert (checkpoint.bits, checkpoint.group_size) == (packed.bits, packed.group_size)
    assert checkpoint.sym is packed.sym
    assert checkpoint.pack_dtype is packed.pack_dtype
    assert checkpoint.format is packed.format

    # An excluded module resolves to no config at all.
    excluded = QuantizeConfig(dynamic={r"-:^proj$": {}})
    excluded_cfg = excluded.resolve_module_config("proj")
    assert resolve_module_constructor_config(
        bits=4,
        group_size=128,
        desc_act=False,
        sym=True,
        pack_dtype=torch.int32,
        format=FORMAT.GPTQ,
        overrides=False if excluded_cfg.excluded else excluded_cfg.overrides,
    ) is None
