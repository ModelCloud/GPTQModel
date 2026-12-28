# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""Processor, capture and checkpoint integration for the ResComp solver."""

import threading
from types import SimpleNamespace

import pytest
import torch
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from torch import nn
from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

from gptqmodel import BACKEND, GPTQModel
from gptqmodel.looper.gptq_checkpoint import validate_checkpoint_support
from gptqmodel.looper.gptq_processor import GPTQProcessor, clone_gptq_config_for_module
from gptqmodel.looper.named_module import NamedModule
from gptqmodel.looper.native_processor import NATIVE_INPUTS_STATE_KEY, NativeProcessor
from gptqmodel.models.quantization_run_plan import ProcessorStep, QuantizationRunPlan
from gptqmodel.models.shared_input import build_shared_input_plan
from gptqmodel.nn_modules.qlinear import BaseQuantLinear
from gptqmodel.quantization.config import (
    FORMAT,
    CalibrationConfig,
    GPTAQConfig,
    GPTQConfig,
    ResCompConfig,
)
from gptqmodel.quantization.rescomp import ResComp


def _named_linear(name="proj", in_features=8, out_features=4):
    return NamedModule(
        nn.Linear(in_features, out_features, bias=False),
        name=name,
        full_name=f"model.layers.0.{name}",
        layer_index=0,
    )


def _config(**kwargs):
    return GPTQConfig(
        bits=4,
        group_size=8,
        offload_to_disk=False,
        rescomp=ResCompConfig(alpha=0.25, beta=0.5, device="cpu"),
        **kwargs,
    )


def test_processor_selects_rescomp_task():
    config = _config()
    processor = GPTQProcessor(
        tokenizer=None, qcfg=config, calibration=CalibrationConfig()
    )
    named = _named_linear()
    named.state[NATIVE_INPUTS_STATE_KEY] = []
    processor.preprocess(named)

    task = processor.tasks[named.name]
    assert type(task) is ResComp
    assert task._use_native_delta is True
    assert processor.name() == "rescomp"
    task.free()


def test_clone_config_applies_dynamic_rescomp_override():
    config = _config(
        dynamic={r".*\.q$": {"rescomp": {"alpha": 1.0, "beta": 0.0, "device": "cpu"}}}
    )
    clone = clone_gptq_config_for_module(config, "model.layers.0.self_attn.q")
    assert isinstance(clone.rescomp, ResCompConfig)
    assert clone.rescomp.alpha == 1.0
    assert clone.rescomp.beta == 0.0
    assert config.rescomp.alpha == 0.25


def test_dynamic_rescomp_conflicts_with_run_level_gptaq():
    config = GPTQConfig(
        bits=4,
        offload_to_disk=False,
        gptaq=GPTAQConfig(alpha=0.25),
        dynamic={r".*\.q$": {"rescomp": {"alpha": 1.0, "beta": 1.0}}},
    )
    with pytest.raises(ValueError, match="rescomp"):
        clone_gptq_config_for_module(config, "model.layers.0.self_attn.q")


@pytest.mark.parametrize(
    "rescomp,expected_count",
    [
        (ResCompConfig(alpha=0.0, beta=0.0), 0),
        (ResCompConfig(alpha=0.0, beta=0.5), 2),
        (ResCompConfig(alpha=0.5, beta=0.0), 2),
    ],
)
def test_native_capture_records_only_when_a_correction_is_active(rescomp, expected_count):
    config = GPTQConfig(
        bits=4,
        group_size=8,
        offload_to_disk=False,
        rescomp=rescomp,
    )
    processor = NativeProcessor(
        tokenizer=None, qcfg=config, calibration=CalibrationConfig(batch_size=2)
    )
    named = _named_linear()
    processor.preprocess(named)
    processor._mask_tls = threading.local()
    processor._mask_tls.value = torch.tensor(
        [[True, True, False], [True, False, False]]
    )
    processor._set_current_batch_index(0)
    hook = processor.pre_process_fwd_hook(named.name)
    activation = torch.arange(48, dtype=torch.float32).reshape(2, 3, 8)
    hook(named.module, (activation,), None)
    processor.process(named)

    entries = named.state[NATIVE_INPUTS_STATE_KEY]
    assert len(entries) == expected_count
    if expected_count:
        batch_index, tensor = entries[0]
        assert batch_index == 0
        torch.testing.assert_close(
            tensor.to(activation.device), activation[0, :2]
        )


def test_native_capture_uses_rescomp_staging_device():
    config = GPTQConfig(
        bits=4,
        group_size=8,
        offload_to_disk=False,
        rescomp=ResCompConfig(alpha=0.25, beta=0.25, device="cpu"),
    )
    processor = NativeProcessor(
        tokenizer=None, qcfg=config, calibration=CalibrationConfig(batch_size=1)
    )
    named = _named_linear()
    processor.preprocess(named)
    assert processor._native_devices[named.name] == "cpu"


def test_rescomp_run_plan_includes_native_capture_step():
    config = _config()
    plan = QuantizationRunPlan.build(
        config,
        format_code=FORMAT.GPTQ,
        pack_backend=BACKEND.TORCH,
        loop_backend=BACKEND.TORCH,
        batch_size=1,
        needs_lora=False,
    )
    assert ProcessorStep.NATIVE in plan.processors


def test_rescomp_zero_coefficients_run_plan_omits_native_capture():
    config = GPTQConfig(
        bits=4,
        group_size=8,
        offload_to_disk=False,
        rescomp=ResCompConfig(alpha=0.0, beta=0.0),
    )
    plan = QuantizationRunPlan.build(
        config,
        format_code=FORMAT.GPTQ,
        pack_backend=BACKEND.TORCH,
        loop_backend=BACKEND.TORCH,
        batch_size=1,
        needs_lora=False,
    )
    assert ProcessorStep.NATIVE not in plan.processors


def test_checkpoint_resume_rejects_rescomp():
    config = GPTQConfig(
        bits=4,
        group_size=8,
        true_sequential=True,
        offload_to_disk=True,
        rescomp=ResCompConfig(alpha=1.0, beta=1.0),
    )
    model = SimpleNamespace(
        quantize_config=config,
        model=SimpleNamespace(config=SimpleNamespace(model_type="llama")),
    )
    with pytest.raises(NotImplementedError, match="checkpoint"):
        validate_checkpoint_support(model)


@pytest.mark.parametrize(
    ("value", "rejected"),
    [
        ({"alpha": 0.5, "beta": 0.5}, True),
        ({"alpha": 0.0, "beta": 0.0}, False),
        (False, False),
    ],
)
def test_checkpoint_resume_rejects_dynamic_rescomp(value, rejected):
    config = GPTQConfig(
        bits=4,
        group_size=8,
        true_sequential=True,
        offload_to_disk=True,
        dynamic={r".*\.q$": {"rescomp": value}},
    )
    model = SimpleNamespace(
        quantize_config=config,
        model=SimpleNamespace(config=SimpleNamespace(model_type="llama")),
    )
    if rejected:
        with pytest.raises(NotImplementedError, match="checkpoint"):
            validate_checkpoint_support(model)
    else:
        validate_checkpoint_support(model)


def _shared_plan():
    tree = [
        "model",
        "layers",
        "#",
        {
            "self_attn": ("q:0:in=x", "k:0:in=x"),
        },
    ]
    return build_shared_input_plan(tree, [["self_attn.q", "self_attn.k"]])


def _fake_shared_model(plan, qcfg):
    def shared_input_plan(model_config=None, quantize_config=None, is_awq_quantize: bool = False):
        del model_config, quantize_config, is_awq_quantize
        return plan

    return SimpleNamespace(
        shared_input_plan=shared_input_plan,
        model=SimpleNamespace(config=SimpleNamespace(num_hidden_layers=1)),
        quantize_config=qcfg,
    )


def test_rescomp_shared_input_adopts_h_and_dxxt():
    batches = [
        torch.randn(1, 5, 16, generator=torch.Generator().manual_seed(index))
        for index in range(3)
    ]
    qcfg = GPTQConfig(
        bits=4,
        group_size=8,
        offload_to_disk=False,
        rescomp=ResCompConfig(alpha=0.25, beta=0.5, device="cpu"),
    )
    processor = GPTQProcessor(tokenizer=None, qcfg=qcfg, calibration=CalibrationConfig())
    plan = _shared_plan()
    model = _fake_shared_model(plan, qcfg)
    names = ["self_attn.q", "self_attn.k"]
    modules = {}
    shared_weight = torch.randn(8, 16)
    for index, name in enumerate(names):
        named = NamedModule(
            nn.Linear(16, 8, bias=False),
            name=name,
            full_name=f"model.layers.0.{name}",
            layer_index=0,
        )
        with torch.no_grad():
            named.module.weight.copy_(shared_weight)
        named.state[NATIVE_INPUTS_STATE_KEY] = [
            (batch_index, x) for batch_index, x in enumerate(batches)
        ]
        processor.preprocess(named)
        modules[name] = named

    leaders = processor.begin_shared_input_capture(model, names)
    assert leaders == {"self_attn.k": "self_attn.q"}
    hooks = {name: processor.pre_process_fwd_hook(name) for name in names}
    for batch_index, x in enumerate(batches):
        processor._set_current_batch_index(batch_index)
        for name in names:
            module = modules[name].module
            out = module(x)
            hooks[name](module, (x,), out)
    processor._set_current_batch_index(None)

    tasks = {name: processor.tasks[name] for name in names}
    assert tasks["self_attn.q"].fwd_counter == len(batches)
    assert tasks["self_attn.k"].fwd_counter == 0
    processor.end_shared_input_capture(names)

    follower = tasks["self_attn.k"]
    leader = tasks["self_attn.q"]
    assert follower.fwd_counter == len(batches)
    assert follower.native_inps == []
    assert processor.shared_input_dedup_count == 1
    assert torch.equal(follower.H, leader.H)
    assert follower.H.data_ptr() != leader.H.data_ptr()
    assert follower.dXXT is not None
    assert torch.equal(follower.dXXT, leader.dXXT)
    assert follower.dXXT.data_ptr() != leader.dXXT.data_ptr()
    assert follower._gptaq_batch_request_count == leader._gptaq_batch_request_count

    # Both tasks solve the same calibration and weight; follower's adopted
    # statistics must reproduce the leader's quantized output.
    follower.quantizer.configure(perchannel=True)
    leader.quantizer.configure(perchannel=True)
    reference_out = leader.quantize(blocksize=2)
    follower_out = follower.quantize(blocksize=2)
    for expected, actual in zip(reference_out[:4], follower_out[:4]):
        assert torch.equal(actual, expected)
    follower.free()
    leader.free()


_VOCAB = {"<pad>": 0, "<s>": 1, "eos": 2, **{f"w{i}": i for i in range(3, 128)}}
_CALIBRATION = [
    {"input_ids": torch.randint(4, 128, (32,)).tolist()}
    for _ in range(4)
]


def _tiny_checkpoint(directory):
    config = LlamaConfig(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=64,
    )
    torch.manual_seed(0)
    LlamaForCausalLM(config).save_pretrained(directory)
    tokenizer = Tokenizer(WordLevel(vocab=_VOCAB, unk_token="<pad>"))
    tokenizer.pre_tokenizer = Whitespace()
    PreTrainedTokenizerFast(
        tokenizer_object=tokenizer,
        pad_token="<pad>",
        bos_token="<s>",
        eos_token="eos",
    ).save_pretrained(directory)


def test_rescomp_quantize_save_and_reload_tiny_model(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    _tiny_checkpoint(source)
    config = GPTQConfig(
        bits=4,
        group_size=32,
        device="cpu",
        offload_to_disk=False,
        rescomp=ResCompConfig(alpha=0.5, beta=0.75, device="cpu"),
    )
    model = GPTQModel.load(
        str(source), quant=config, dtype=torch.float16, backend=BACKEND.TORCH
    )
    model.quantize(
        CalibrationConfig(dataset=_CALIBRATION, batch_size=2),
        backend=BACKEND.TORCH,
    )
    projection = model.model.model.layers[0].self_attn.q
    assert isinstance(projection, BaseQuantLinear)
    assert torch.isfinite(projection.qweight.float()).all()

    destination = tmp_path / "quantized"
    model.save(destination)
    reloaded = GPTQModel.load(
        str(destination), dtype=torch.float16, backend=BACKEND.TORCH
    )
    assert isinstance(reloaded.quantize_config.rescomp, ResCompConfig)
    assert reloaded.quantize_config.rescomp.alpha == pytest.approx(0.5)
    assert reloaded.quantize_config.rescomp.beta == pytest.approx(0.75)
    assert isinstance(
        reloaded.model.model.layers[0].self_attn.q, BaseQuantLinear
    )


def test_dynamic_rescomp_rule_quantizes_tiny_model(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    _tiny_checkpoint(source)
    config = GPTQConfig(
        bits=4,
        group_size=32,
        device="cpu",
        offload_to_disk=False,
        dynamic={
            r"+:model\.layers\.0\.self_attn\.q$": {
                "rescomp": {"alpha": 0.5, "beta": 0.5, "device": "cpu"}
            }
        },
    )
    model = GPTQModel.load(
        str(source), quant=config, dtype=torch.float16, backend=BACKEND.TORCH
    )
    model.quantize(
        CalibrationConfig(dataset=_CALIBRATION, batch_size=2),
        backend=BACKEND.TORCH,
    )
    projection = model.model.model.layers[0].self_attn.q
    assert isinstance(projection, BaseQuantLinear)
    assert torch.isfinite(projection.qweight.float()).all()
