# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace

import pytest
import torch

from gptqmodel import CalibrationConfig, SinkTokenPolicy
from gptqmodel.looper.gptvq_processor import GPTVQProcessor
from gptqmodel.looper.loop_processor import CalibrationTypes, CheckpointSupport
from gptqmodel.looper.named_module import NamedModule
from gptqmodel.models.quantization_run_plan import (
    ProcessorStep,
    QuantizationRunPlan,
    processor_class,
)
from gptqmodel.quantization.config import FORMAT, METHOD, GPTVQConfig
from gptqmodel.quantization.gptvq import GPTVQ, GPTVQQuantResult
from gptqmodel.quantization.gptvq_codec import (
    GPTVQ_CODEBOOK_SIZE,
    GPTVQ_GROUP_BYTES,
    GPTVQ_LAYOUT_VERSION,
    gptvq_group_count,
)
from gptqmodel.utils.backend import BACKEND
from gptqmodel.utils.torch import CPU
from gptqmodel_torch.conv1d import Conv1D


def test_processor_registration_and_lifecycle():
    config = GPTVQConfig()
    plan = QuantizationRunPlan.build(
        config,
        format_code=FORMAT.GPTVQ,
        pack_backend=BACKEND.GPTVQ_TORCH,
        loop_backend=BACKEND.AUTO,
        batch_size=1,
        needs_lora=False,
    )
    assert plan.method is METHOD.GPTVQ
    assert plan.format is FORMAT.GPTVQ
    assert plan.processors == (ProcessorStep.GPTVQ,)
    assert plan.checkpoint_supported is False
    assert processor_class(ProcessorStep.GPTVQ) is GPTVQProcessor
    assert GPTVQProcessor.method is METHOD.GPTVQ
    assert GPTVQProcessor.format is FORMAT.GPTVQ
    assert GPTVQProcessor.name() == "gptvq"
    assert GPTVQProcessor.task_cls is GPTVQ

    lifecycle = GPTVQProcessor.lifecycle
    assert lifecycle.forward.required is True
    assert lifecycle.forward.replay_after_process is True
    assert lifecycle.forward.subset_early_stop is True
    assert lifecycle.calibration is CalibrationTypes.EACH_MODULE_NEEDS_INPUT
    assert lifecycle.checkpointing is CheckpointSupport.UNSUPPORTED
    assert GPTVQProcessor.checkpoint_subset_boundaries is False
    assert GPTVQProcessor.calibration_dataset_owner == "GPTVQProcessor"
    assert GPTVQProcessor.supports_attention_sink_weight is True


def test_processor_construction_and_task_helpers():
    calibration = CalibrationConfig(attention_sink=[SinkTokenPolicy(weight=4.0)])
    processor = GPTVQProcessor(
        tokenizer=None,
        qcfg=GPTVQConfig(),
        calibration=calibration,
    )
    assert processor.name() == "gptvq"
    assert processor.has_captured_input_ids("missing") is False
    assert processor._shared_input_task_enabled(None) is False
    assert processor._shared_input_task_signature(None) is None

    processor.tasks["layer"] = SimpleNamespace(fwd_counter=2)
    assert processor.has_captured_input_ids("layer") is True

    with pytest.raises(NotImplementedError):
        processor.set_calibration_dataset(object())


def test_processor_preprocess_builds_gptvq_task():
    linear = torch.nn.Linear(256, 8, bias=True)
    named = NamedModule(linear, "proj", "model.layers.0.proj", layer_index=0)
    processor = GPTVQProcessor(
        tokenizer=None,
        qcfg=GPTVQConfig(kmeans_iters=1),
        calibration=CalibrationConfig(),
    )
    processor.total_calibration_tokens = 32
    processor.preprocess(named)
    task = processor.tasks["proj"]
    assert isinstance(task, GPTVQ)
    assert task.qcfg.bits == 2
    assert task.fallback == processor.qcfg.fallback
    assert task.expected_nsamples == 32


def test_processor_helpers_result_to_cpu_and_replay_weight():
    groups = gptvq_group_count(8, 256)
    result = SimpleNamespace(
        indices=torch.zeros((groups, GPTVQ_GROUP_BYTES), dtype=torch.uint8),
        codebook=torch.zeros((groups, GPTVQ_CODEBOOK_SIZE, 2), dtype=torch.int8),
        codebook_scale=torch.ones((groups,), dtype=torch.float32),
        quantized_weight=torch.ones((8, 256), dtype=torch.float32),
    )
    converted = GPTVQProcessor._result_to_cpu(result)
    assert converted.quantized_weight is None
    for name in ("indices", "codebook", "codebook_scale"):
        assert getattr(converted, name).device == CPU

    weight = torch.arange(8, dtype=torch.float32).reshape(2, 4)
    linear_named = SimpleNamespace(module=torch.nn.Linear(4, 2))
    assert GPTVQProcessor._replay_weight(linear_named, weight) is weight

    conv_named = SimpleNamespace(module=Conv1D(4, 2))
    torch.testing.assert_close(GPTVQProcessor._replay_weight(conv_named, weight), weight.t())


def test_processor_process_uses_task_result_and_preserves_module_state():
    linear = torch.nn.Linear(256, 8, bias=True)
    named = NamedModule(linear, "proj", "model.layers.0.proj", layer_index=0)
    processor = GPTVQProcessor(
        tokenizer=None,
        qcfg=GPTVQConfig(kmeans_iters=1),
        calibration=CalibrationConfig(),
    )
    groups = gptvq_group_count(8, 256)
    replay = torch.randn(8, 256)
    result = GPTVQQuantResult(
        indices=torch.zeros((groups, GPTVQ_GROUP_BYTES), dtype=torch.uint8),
        codebook=torch.zeros((groups, GPTVQ_CODEBOOK_SIZE, 2), dtype=torch.int8),
        codebook_scale=torch.ones((groups,), dtype=torch.float32),
        quantized_weight=replay.clone(),
        in_features=256,
        out_features=8,
        bits=2,
        group_size=2048,
        group_rows=8,
        group_columns=256,
        vector_size=2,
        index_bits=4,
        layout_version=GPTVQ_LAYOUT_VERSION,
        stats={"damp": 0.01},
    )

    class _FakeTask:
        nsamples = 16
        fwd_counter = 1
        freed = False

        def quantize(self):
            return result, 0.25, 0.5

        def free(self):
            self.freed = True

    task = _FakeTask()
    processor.tasks["proj"] = task
    processor.process(named)

    assert task.freed is True
    assert torch.equal(named.weight.data, replay)
    stored = named.state["gptvq_result"]
    assert stored.quantized_weight is None
    assert stored.indices.device == CPU
    assert stored.codebook.device == CPU
    assert stored.codebook_scale.device == CPU
    assert processor.log, "process should record a stat row"
    row = processor.log[-1]
    assert row["loss"] == "0.5000000000"
    assert row["samples"] == "16"


def test_processor_finalize_sets_method_and_releases_run_state():
    processor = GPTVQProcessor(
        tokenizer=None,
        qcfg=GPTVQConfig(kmeans_iters=1),
        calibration=CalibrationConfig(),
    )
    processor.tasks["proj"] = SimpleNamespace(fwd_counter=1)
    model = SimpleNamespace(
        model=torch.nn.Sequential(torch.nn.Linear(4, 4)),
        quantize_config=SimpleNamespace(
            method=METHOD.GPTQ,
            format=FORMAT.GPTQ,
            keep_processor_logs=False,
        ),
        quantized=False,
        _quantized_no_module=False,
    )
    processor.finalize(model)
    assert model.quantized is True
    assert model._quantized_no_module is True
    assert model.quantize_config.method is METHOD.GPTVQ
    assert model.quantize_config.format is FORMAT.GPTVQ
    assert not hasattr(processor, "tasks")
