# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from concurrent.futures import Future
from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch
from module_tree.looper_doubles import ModelDouble
from torch import nn

import gptqmodel.looper.weight_only_looper as weight_only_looper_module
from gptqmodel import OffloadConfig
from gptqmodel.looper.named_module import NamedModule
from gptqmodel.looper.weight_only_looper import WeightOnlyLooper
from gptqmodel.looper.weight_only_processor import WeightOnlyProcessor
from gptqmodel.models.module_plan import ModulePlan
from gptqmodel.quantization.config import QuantizeEmbed, QuantizeEmbedConfig, RTNConfig, VramStrategy
from gptqmodel.utils.kernel import KernelConfig, configure_kernel, get_kernel_config
from gptqmodel.utils.load_policy import PlacementConfig


class _FakeProgress:
    def __init__(self):
        self.current_iter_step = 0
        self.titles = []
        self.subtitles = []
        self.draw_calls = []
        self.closed = False

    def manual(self):
        return self

    def set(self, **_kwargs):
        return self

    def title(self, value):
        self.titles.append(value)
        return self

    def subtitle(self, value):
        self.subtitles.append(value)
        return self

    def draw(self, force: bool = False):
        self.draw_calls.append((self.current_iter_step, force))
        return self

    def next(self):
        self.current_iter_step += 1
        return self

    def close(self):
        self.closed = True


class _FakeLogger:
    def __init__(self):
        self.progress = _FakeProgress()
        self.progresses = []
        self.iterable = None
        self.iterables = []

    def pb(self, iterable, *, output_interval=None):
        del output_interval
        iterable_list = list(iterable)
        self.iterables.append(iterable_list)
        if self.iterable is None:
            self.iterable = iterable_list
        if not self.progresses:
            progress = self.progress
        else:
            progress = _FakeProgress()
        self.progresses.append(progress)
        return progress

    def info(self, *_args, **_kwargs):
        return None

    def debug(self, *_args, **_kwargs):
        return None


class _TinyLayer(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(4, 4, bias=False)


class _WideLayer(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear_a = nn.Linear(4, 4, bias=False)
        self.linear_b = nn.Linear(4, 4, bias=False)
        self.linear_c = nn.Linear(4, 4, bias=False)


class _ExpertMlp(nn.Module):
    def __init__(self):
        super().__init__()
        self.gate_proj = nn.Linear(4, 4, bias=False)
        self.up_proj = nn.Linear(4, 4, bias=False)


class _ExpertAttn(nn.Module):
    def __init__(self):
        super().__init__()
        self.q_proj = nn.Linear(4, 4, bias=False)


class _SharedExpert(nn.Module):
    def __init__(self):
        super().__init__()
        self.down_proj = nn.Linear(4, 4, bias=False)


class _ExpertBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.experts = nn.ModuleList([_ExpertMlp(), _ExpertMlp()])
        self.shared_expert = _SharedExpert()


class _ExpertLayer(nn.Module):
    def __init__(self):
        super().__init__()
        self.self_attn = _ExpertAttn()
        self.mlp = _ExpertBlock()

class _TinyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.config = SimpleNamespace(
            use_cache=True,
            model_type="tiny_weight_only_progress",
            tie_word_embeddings=False,
        )
        self.layers = nn.ModuleList([_TinyLayer(), _TinyLayer()])
        self.embed_tokens = nn.Embedding(8, 4)
        self.lm_head = nn.Linear(4, 8, bias=False)


class _FakeQModel(ModelDouble):
    def __init__(self, qcfg):
        super().__init__(model=_TinyModel(), quantize_config=qcfg)
        self.layer_modules_strict = True
        self.lm_head = "lm_head"
        self.tokenizer = None
        self.quant_log = None

    def extract_layers_node(self):
        return ["layers"]

    def get_modules_with_direct_meta_tensors(self, _model):
        return []

    def simple_layer_modules(self, **_kwargs):
        return [["linear"]]

    def full_layer_modules(self, **_kwargs):
        return [["linear"]]

    def pre_quantize(self, module, module_path=None):
        return module

    def post_quantize(self, module):
        return module

    def get_input_embeddings_name(self):
        return "embed_tokens"

    def get_input_embeddings(self):
        return self.model.embed_tokens

    def get_output_embeddings_name(self):
        return "lm_head"

    def get_output_embeddings(self):
        return self.model.lm_head


class _FakeProcessor:
    def __init__(self, qcfg):
        self.qcfg = qcfg
        self.log = []
        self.layer_count = None
        self.pb = None
        self.memory_calls = []
        self.quantized = []
        self.finalized = []
        self.finalize_called = False
        self.quant_devices = []
        self.skip_checks = []

    def name(self):
        return "fake_weight_only"

    def collect_memory_info(self, layer_index):
        self.memory_calls.append(layer_index)

    def is_skipped(self, module):
        self.skip_checks.append(module.full_name)
        return self.qcfg.dynamic_get(layer_name=module.full_name) is False

    def quantize_module(self, module, *, device=None):
        self.quantized.append(module.full_name)
        self.quant_devices.append(device)
        return SimpleNamespace(placement=PlacementConfig(device=device if device is not None else self.qcfg.placement.device))

    def submodule_finalize(self, module, _model, *, qcfg=None):
        self.finalized.append((module.full_name, qcfg.placement.device))

    def release_run_workspace(self):
        pass

    def finalize(self, *, model):
        del model
        self.finalize_called = True


@pytest.mark.parametrize("cursor", [0, 1, 2])
def test_weight_only_extension_resumes_at_quiescent_boundary(monkeypatch, cursor):
    qcfg = RTNConfig(bits=4, group_size=4, offload=OffloadConfig(enabled=False), placement=PlacementConfig(device="cpu"))
    model = _FakeQModel(qcfg)
    processor = _FakeProcessor(qcfg)
    seen = []

    class Extension:
        def on_start(self, context):
            assert [step.name for step in context.plan.steps] == ["layers.0", "layers.1"]
            assert context.processors == (processor,)
            state = context.execution.execution_state_dict()
            context.execution.load_execution_state_dict(state)
            assert context.execution.execution_state_dict() == state
            return cursor

        def on_boundary(self, boundary):
            boundary.quiesce()
            assert processor.finalized[-1][0] == f"layers.{boundary.step.index}.linear"
            seen.append(boundary.step.index)

    monkeypatch.setattr(weight_only_looper_module, "log", _FakeLogger())
    monkeypatch.setattr(weight_only_looper_module, "get_layers_with_prefixes",
                        lambda *_: (list(model.model.layers), ["layers.0", "layers.1"]))
    WeightOnlyLooper(model, processor, extensions=(Extension(),)).loop()
    assert seen == list(range(cursor, 2))
    assert processor.quantized == [f"layers.{index}.linear" for index in range(cursor, 2)]
    assert processor.finalize_called
    assert model.model.config.use_cache


def test_weight_only_looper_unset_policy_resets_previous_run():
    qcfg = RTNConfig(bits=4, group_size=4, offload=OffloadConfig(enabled=False), placement=PlacementConfig(device="cpu"))
    previous = get_kernel_config()
    try:
        configure_kernel(KernelConfig(marlin_fp32=False, cpu_pack_workers=2))
        WeightOnlyLooper(model=_FakeQModel(qcfg), processor=_FakeProcessor(qcfg))
        assert get_kernel_config().to_dict() == KernelConfig().to_dict()
    finally:
        configure_kernel(previous)


def test_weight_only_looper_reports_logbar_progress(monkeypatch):
    qcfg = RTNConfig(bits=4, group_size=4, offload=OffloadConfig(enabled=False), placement=PlacementConfig(device="cpu"))
    qcfg.lm_head = False
    fake_logger = _FakeLogger()
    processor = _FakeProcessor(qcfg)
    model = _FakeQModel(qcfg)

    monkeypatch.setattr(weight_only_looper_module, "log", fake_logger)
    monkeypatch.setattr(
        weight_only_looper_module,
        "get_layers_with_prefixes",
        lambda _model, _nodes: (list(model.model.layers), ["layers.0", "layers.1"]),
    )

    looper = WeightOnlyLooper(model=model, processor=processor)
    total_log = looper.loop()

    assert total_log == {"fake_weight_only": []}
    assert model.model.config.use_cache is True
    assert processor.layer_count == 2
    assert processor.pb is fake_logger.progress
    assert processor.memory_calls == [0, 1]
    assert processor.quantized == ["layers.0.linear", "layers.1.linear"]
    assert processor.finalize_called is True

    assert fake_logger.iterable == [0, 1]
    assert fake_logger.progress.titles == [
        "Weight-only quantization (2 layers)",
        "Weight-only quantizing layer 0 of 1",
        "Weight-only quantizing layer 1 of 1",
    ]
    assert fake_logger.progress.subtitles == ["", ""]
    assert fake_logger.progress.draw_calls[0] == (0, False)
    assert fake_logger.progress.draw_calls[-1] == (2, False)
    assert fake_logger.progress.closed is True
    assert fake_logger.iterables == [[0, 1], [0], [0]]
    assert fake_logger.progresses[1].titles == [
        "Layer 0 Submodule finalize 0/1",
        "Layer 0 Finalize 1/1",
    ]
    assert fake_logger.progresses[2].titles == [
        "Layer 1 Submodule finalize 0/1",
        "Layer 1 Finalize 1/1",
    ]
    assert fake_logger.progresses[1].closed is True
    assert fake_logger.progresses[2].closed is True


def test_weight_only_looper_quantizes_input_and_lm_head_embeddings_only(monkeypatch):
    qcfg = RTNConfig(bits=4, group_size=4, offload=OffloadConfig(enabled=True), placement=PlacementConfig(device="cpu"))
    qcfg.lm_head = False
    fake_logger = _FakeLogger()
    processor = _FakeProcessor(qcfg)
    model = _FakeQModel(qcfg)

    monkeypatch.setattr(weight_only_looper_module, "log", fake_logger)
    monkeypatch.setattr(
        weight_only_looper_module,
        "get_layers_with_prefixes",
        lambda _model, _nodes: (list(model.model.layers), ["layers.0", "layers.1"]),
    )

    looper = WeightOnlyLooper(
        model=model,
        processor=processor,
        embed_quant_config=QuantizeEmbedConfig(embed_quant_mode=QuantizeEmbed.BOTH),
    )
    total_log = looper.loop()

    assert total_log == {"fake_weight_only": []}
    assert processor.quantized == ["embed_tokens", "lm_head"]
    assert processor.memory_calls == []
    assert model._module_replacement_prefixes == {"embed_tokens", "lm_head"}
    assert model._model_free_weight_only_replacements_only is True
    # ``offload_to_disk=True`` binds a private per-run config copy (#4368), so
    # the embed-only overrides land on the run's config, not the caller's.
    run_config = model.quantize_config
    assert run_config is not qcfg
    assert qcfg.offload.enabled is True
    assert run_config.offload.enabled is False
    assert run_config.dynamic["embed_tokens"] == {"bits": 8, "group_size": 32}
    assert run_config.dynamic["lm_head"] == {"bits": 8, "group_size": 32}


@pytest.mark.parametrize(
    "embed_quant_config",
    [
        QuantizeEmbedConfig(embed_quant_mode=QuantizeEmbed.BOTH),
        QuantizeEmbedConfig(),
    ],
)
def test_weight_only_looper_rejects_tied_embedding_parameters_before_quantization(
    monkeypatch,
    embed_quant_config,
):
    qcfg = RTNConfig(bits=4, group_size=4, offload=OffloadConfig(enabled=False), placement=PlacementConfig(device="cpu"))
    qcfg.lm_head = False
    processor = _FakeProcessor(qcfg)
    model = _FakeQModel(qcfg)
    model.model.lm_head.weight = model.model.embed_tokens.weight

    monkeypatch.setattr(weight_only_looper_module, "log", _FakeLogger())

    looper = WeightOnlyLooper(model=model, processor=processor, embed_quant_config=embed_quant_config)
    with pytest.raises(NotImplementedError, match="shared weight parameter"):
        looper.loop()

    assert processor.quantized == []
    assert processor.finalize_called is False
    assert not hasattr(model, "_module_replacement_prefixes")
    assert not hasattr(model, "_model_free_weight_only_replacements_only")
    assert qcfg.dynamic is None


def test_weight_only_looper_deduplicates_same_embedding_parameter(monkeypatch):
    qcfg = RTNConfig(bits=4, group_size=4, offload=OffloadConfig(enabled=False), placement=PlacementConfig(device="cpu"))
    qcfg.lm_head = False
    processor = _FakeProcessor(qcfg)
    model = _FakeQModel(qcfg)
    model.get_output_embeddings_name = model.get_input_embeddings_name
    model.get_output_embeddings = model.get_input_embeddings

    monkeypatch.setattr(weight_only_looper_module, "log", _FakeLogger())
    monkeypatch.setattr(
        weight_only_looper_module,
        "get_layers_with_prefixes",
        lambda _model, _nodes: (list(model.model.layers), ["layers.0", "layers.1"]),
    )

    looper = WeightOnlyLooper(
        model=model,
        processor=processor,
        embed_quant_config=QuantizeEmbedConfig(embed_quant_mode=QuantizeEmbed.BOTH),
    )
    looper.loop()

    assert processor.quantized == ["embed_tokens"]
    assert model._module_replacement_prefixes == {"embed_tokens"}


@pytest.mark.parametrize(
    ("embed_quant_mode", "expected_quantized", "expected_progress"),
    [
        (
            QuantizeEmbed.OUTPUT,
            ["lm_head", "layers.0.linear", "layers.1.linear"],
            [0, 1, 2],
        ),
        (
            QuantizeEmbed.BOTH,
            ["embed_tokens", "lm_head", "layers.0.linear", "layers.1.linear"],
            [0, 1, 2, 3],
        ),
    ],
)
def test_weight_only_looper_does_not_requantize_lm_head_embedding_in_layer_loop(
    monkeypatch,
    embed_quant_mode,
    expected_quantized,
    expected_progress,
):
    qcfg = RTNConfig(bits=4, group_size=4, offload=OffloadConfig(enabled=False), placement=PlacementConfig(device="cpu"))
    qcfg.lm_head = True
    fake_logger = _FakeLogger()
    processor = _FakeProcessor(qcfg)
    model = _FakeQModel(qcfg)
    model.lm_head = model.model.lm_head

    monkeypatch.setattr(weight_only_looper_module, "log", fake_logger)
    monkeypatch.setattr(
        weight_only_looper_module,
        "get_layers_with_prefixes",
        lambda _model, _nodes: (list(model.model.layers), ["layers.0", "layers.1"]),
    )

    looper = WeightOnlyLooper(
        model=model,
        processor=processor,
        embed_quant_config=QuantizeEmbedConfig(embed_quant_mode=embed_quant_mode, embed_only=False),
    )
    looper.loop()

    assert processor.quantized == expected_quantized
    assert processor.quantized.count("lm_head") == 1
    assert processor.memory_calls == [0, 1]
    assert processor.finalize_called is True
    assert fake_logger.iterable == expected_progress
    assert all("quantizing lm_head" not in title for title in fake_logger.progress.titles)


def test_weight_only_looper_quantizes_embeddings_and_regular_modules(monkeypatch):
    qcfg = RTNConfig(bits=4, group_size=4, offload=OffloadConfig(enabled=False), placement=PlacementConfig(device="cpu"))
    qcfg.lm_head = False
    fake_logger = _FakeLogger()
    processor = _FakeProcessor(qcfg)
    model = _FakeQModel(qcfg)

    monkeypatch.setattr(weight_only_looper_module, "log", fake_logger)
    monkeypatch.setattr(
        weight_only_looper_module,
        "get_layers_with_prefixes",
        lambda _model, _nodes: (list(model.model.layers), ["layers.0", "layers.1"]),
    )

    looper = WeightOnlyLooper(
        model=model,
        processor=processor,
        embed_quant_config=QuantizeEmbedConfig(embed_quant_mode=QuantizeEmbed.INPUT, embed_only=False),
    )
    looper.loop()

    assert processor.quantized == ["embed_tokens", "layers.0.linear", "layers.1.linear"]
    assert model._module_replacement_prefixes == {"embed_tokens"}
    assert model._model_free_weight_only_replacements_only is False


def test_weight_only_processor_reports_dynamic_exclusions():
    qcfg = RTNConfig(
        bits=4,
        group_size=4,
        offload=OffloadConfig(enabled=False),
        placement=PlacementConfig(device="cpu"),
        dynamic={r"-:^layers\.0\.linear_b$": {}},
    )
    processor = WeightOnlyProcessor(tokenizer=None, qcfg=qcfg)

    included = NamedModule(
        nn.Linear(4, 4, bias=False),
        name="linear_a",
        full_name="layers.0.linear_a",
        layer_index=0,
    )
    excluded = NamedModule(
        nn.Linear(4, 4, bias=False),
        name="linear_b",
        full_name="layers.0.linear_b",
        layer_index=0,
    )

    assert processor.is_skipped(included) is False
    assert processor.is_skipped(excluded) is True


def test_weight_only_looper_skips_dynamic_exclusions_before_device_scheduling(monkeypatch):
    qcfg = RTNConfig(
        bits=4,
        group_size=4,
        offload=OffloadConfig(enabled=False),
        placement=PlacementConfig(device="cuda:0"),
        dynamic={r"-:^layers\.0\.linear_b$": {}},
    )
    qcfg.lm_head = False
    fake_logger = _FakeLogger()
    processor = _FakeProcessor(qcfg)
    model = _FakeQModel(qcfg)
    model.model.layers = nn.ModuleList([_WideLayer()])
    model.simple_layer_modules = lambda **_kwargs: [["linear_a", "linear_b", "linear_c"]]

    devices = [torch.device("cuda:0"), torch.device("cuda:1")]
    submitted_devices = []

    def fake_submit(device, fn, *args, **kwargs):
        submitted_devices.append(device)
        future = Future()
        future.set_result(fn(*args, **kwargs))
        return future

    monkeypatch.setattr(weight_only_looper_module, "log", fake_logger)
    monkeypatch.setattr(weight_only_looper_module, "select_forward_devices", lambda _device: devices)
    monkeypatch.setattr(weight_only_looper_module, "device_ctx", lambda _device: nullcontext())
    monkeypatch.setattr(weight_only_looper_module, "move_module_to_device", lambda obj, *args, **kwargs: obj)
    monkeypatch.setattr(weight_only_looper_module.DEVICE_THREAD_POOL, "submit", fake_submit)
    monkeypatch.setattr(
        weight_only_looper_module,
        "get_layers_with_prefixes",
        lambda _model, _nodes: (list(model.model.layers), ["layers.0"]),
    )

    looper = WeightOnlyLooper(model=model, processor=processor)
    looper.loop()

    expected_devices = [torch.device("cuda:0"), torch.device("cuda:1")]
    assert processor.skip_checks == [
        "layers.0.linear_a",
        "layers.0.linear_b",
        "layers.0.linear_c",
    ]
    assert processor.quantized == ["layers.0.linear_a", "layers.0.linear_c"]
    assert processor.quant_devices == expected_devices
    assert processor.finalized == [
        ("layers.0.linear_a", torch.device("cuda:0")),
        ("layers.0.linear_c", torch.device("cuda:1")),
    ]
    assert submitted_devices == expected_devices + expected_devices


def test_weight_only_looper_fast_mode_stops_before_trailing_excluded_layers(monkeypatch):
    qcfg = RTNConfig(
        bits=4,
        group_size=4,
        offload=OffloadConfig(enabled=False),
        placement=PlacementConfig(device="cpu"),
        dynamic={
            r"-:^layers\.1\.": {},
            r"-:^layers\.2\.": {},
        },
    )
    qcfg.lm_head = False
    fake_logger = _FakeLogger()
    processor = _FakeProcessor(qcfg)
    model = _FakeQModel(qcfg)
    model.model.layers = nn.ModuleList([_TinyLayer(), _TinyLayer(), _TinyLayer()])

    monkeypatch.setattr(weight_only_looper_module, "log", fake_logger)
    monkeypatch.setattr(
        weight_only_looper_module,
        "get_layers_with_prefixes",
        lambda _model, _nodes: (
            list(model.model.layers),
            ["layers.0", "layers.1", "layers.2"],
        ),
    )

    looper = WeightOnlyLooper(model=model, processor=processor)
    looper.loop()

    assert processor.memory_calls == [0]
    assert processor.skip_checks == ["layers.0.linear"]
    assert processor.quantized == ["layers.0.linear"]
    assert processor.finalized == [("layers.0.linear", torch.device("cpu"))]


def test_weight_only_looper_quantizes_subset_across_multiple_devices(monkeypatch):
    qcfg = RTNConfig(bits=4, group_size=4, offload=OffloadConfig(enabled=False), placement=PlacementConfig(device="cuda:0"))
    qcfg.lm_head = False
    fake_logger = _FakeLogger()
    processor = _FakeProcessor(qcfg)
    model = _FakeQModel(qcfg)
    model.model.layers = nn.ModuleList([_WideLayer()])
    model.simple_layer_modules = lambda **_kwargs: [["linear_a", "linear_b", "linear_c"]]

    devices = [torch.device("cuda:0"), torch.device("cuda:1")]
    submitted_devices = []

    def fake_submit(device, fn, *args, **kwargs):
        submitted_devices.append(device)
        future = Future()
        future.set_result(fn(*args, **kwargs))
        return future

    monkeypatch.setattr(weight_only_looper_module, "log", fake_logger)
    monkeypatch.setattr(weight_only_looper_module, "select_forward_devices", lambda _device: devices)
    monkeypatch.setattr(weight_only_looper_module, "device_ctx", lambda _device: nullcontext())
    monkeypatch.setattr(weight_only_looper_module, "move_module_to_device", lambda obj, *args, **kwargs: obj)
    monkeypatch.setattr(weight_only_looper_module.DEVICE_THREAD_POOL, "submit", fake_submit)
    monkeypatch.setattr(
        weight_only_looper_module,
        "get_layers_with_prefixes",
        lambda _model, _nodes: (list(model.model.layers), ["layers.0"]),
    )

    looper = WeightOnlyLooper(model=model, processor=processor)
    looper.loop()

    expected_devices = [torch.device("cuda:0"), torch.device("cuda:1"), torch.device("cuda:0")]
    assert submitted_devices[:3] == expected_devices
    assert submitted_devices[3:] == expected_devices
    assert processor.quantized == [
        "layers.0.linear_a",
        "layers.0.linear_b",
        "layers.0.linear_c",
    ]
    assert processor.quant_devices == expected_devices
    assert processor.finalized == [
        ("layers.0.linear_a", torch.device("cuda:0")),
        ("layers.0.linear_b", torch.device("cuda:1")),
        ("layers.0.linear_c", torch.device("cuda:0")),
    ]


def test_weight_only_looper_applies_compute_device_filter(monkeypatch):
    qcfg = RTNConfig(bits=4, group_size=4, offload=OffloadConfig(enabled=False), placement=PlacementConfig(device="cuda:0"))
    qcfg.lm_head = False
    devices = [torch.device("cuda:0"), torch.device("cuda:1")]
    captured = {}

    def compute_device_filter(candidates):
        captured["candidates"] = list(candidates)
        return [candidates[1]]

    qcfg.placement = PlacementConfig(device="cuda", compute_device_filter=compute_device_filter)
    monkeypatch.setattr(weight_only_looper_module, "select_forward_devices", lambda _device: devices)

    looper = WeightOnlyLooper(model=_FakeQModel(qcfg), processor=_FakeProcessor(qcfg))

    assert captured["candidates"] == devices
    assert looper._quant_devices == [torch.device("cuda:1")]


def test_weight_only_looper_respects_dense_and_moe_vram_strategy_devices(monkeypatch):
    qcfg = RTNConfig(bits=4, group_size=4, offload=OffloadConfig(enabled=False), placement=PlacementConfig(device="cuda:0"))
    qcfg.lm_head = False
    qcfg.true_sequential = False
    qcfg.dense_vram_strategy = VramStrategy.EXCLUSIVE
    qcfg.dense_vram_strategy_devices = ["cuda:0"]
    qcfg.moe_vram_strategy = VramStrategy.BALANCED
    qcfg.moe_vram_strategy_devices = ["cuda:1", "cuda:2"]
    fake_logger = _FakeLogger()
    processor = _FakeProcessor(qcfg)
    model = _FakeQModel(qcfg)
    # Production wrappers expose the model definition's ModulePlan; without it
    # expert families are indistinguishable from dense projections.
    model.module_plan = lambda: ModulePlan.from_tree([
        "model", "layers", "#",
        {
            "self_attn": ("q_proj:0",),
            "mlp:moe": {
                "experts": {"#": ("gate_proj:0", "up_proj:0")},
                "shared_expert": ("down_proj:1",),
            },
        },
    ])
    model.model.layers = nn.ModuleList([_ExpertLayer()])
    model.simple_layer_modules = lambda **_kwargs: [
        ["self_attn.q_proj"],
        ["mlp.experts.0.gate_proj", "mlp.experts.0.up_proj"],
        ["mlp.experts.1.gate_proj", "mlp.experts.1.up_proj"],
        ["mlp.shared_expert.down_proj"],
    ]

    devices = [torch.device("cuda:0"), torch.device("cuda:1"), torch.device("cuda:2")]

    def fake_submit(_device, fn, *args, **kwargs):
        future = Future()
        future.set_result(fn(*args, **kwargs))
        return future

    monkeypatch.setattr(weight_only_looper_module, "log", fake_logger)
    monkeypatch.setattr(weight_only_looper_module, "select_forward_devices", lambda _device: devices)
    monkeypatch.setattr(weight_only_looper_module, "device_ctx", lambda _device: nullcontext())
    monkeypatch.setattr(weight_only_looper_module, "move_module_to_device", lambda obj, *args, **kwargs: obj)
    monkeypatch.setattr(weight_only_looper_module.DEVICE_THREAD_POOL, "submit", fake_submit)
    monkeypatch.setattr(
        weight_only_looper_module,
        "get_layers_with_prefixes",
        lambda _model, _nodes: (list(model.model.layers), ["layers.0"]),
    )

    looper = WeightOnlyLooper(model=model, processor=processor)
    looper.loop()

    assert processor.finalized == [
        ("layers.0.self_attn.q_proj", torch.device("cuda:0")),
        ("layers.0.mlp.experts.0.gate_proj", torch.device("cuda:1")),
        ("layers.0.mlp.experts.0.up_proj", torch.device("cuda:1")),
        ("layers.0.mlp.experts.1.gate_proj", torch.device("cuda:2")),
        ("layers.0.mlp.experts.1.up_proj", torch.device("cuda:2")),
        ("layers.0.mlp.shared_expert.down_proj", torch.device("cuda:0")),
    ]


class _RecordingFuture:
    """A future that records whether its worker result was consumed."""

    def __init__(self, fn, args):
        self._fn = fn
        self._args = args
        self.resolved = False

    def result(self):
        self.resolved = True
        return self._fn(*self._args)


def _named_linear(name: str) -> NamedModule:
    return NamedModule(
        nn.Linear(4, 4, bias=False),
        name=name,
        full_name=f"layers.0.{name}",
        layer_index=0,
    )


def test_weight_only_quantize_subset_drains_workers_after_a_failure(monkeypatch):
    looper = WeightOnlyLooper.__new__(WeightOnlyLooper)
    looper._quant_devices = [torch.device("cuda:0"), torch.device("cuda:1")]
    looper._assign_quant_device_for_module = lambda named, fallback: torch.device("cpu")

    named = [_named_linear("linear_a"), _named_linear("linear_b")]
    futures = []

    def fake_submit(device, fn, *args, **kwargs):
        del device, kwargs
        future = _RecordingFuture(fn, args)
        futures.append(future)
        return future

    def fake_quantize(module, device):
        del device
        if module.name == "linear_a":
            raise RuntimeError("quantize failed")
        return module, SimpleNamespace(placement=PlacementConfig(device="cpu"))

    looper._quantize_named_module = fake_quantize
    monkeypatch.setattr(weight_only_looper_module.DEVICE_THREAD_POOL, "submit", fake_submit)
    monkeypatch.setattr(
        weight_only_looper_module, "as_completed", list
    )

    with pytest.raises(RuntimeError, match="quantize failed"):
        looper._quantize_subset_modules(named)

    assert len(futures) == 2
    assert all(future.resolved for future in futures)


def test_weight_only_finalize_subset_drains_workers_after_a_failure(monkeypatch):
    looper = WeightOnlyLooper.__new__(WeightOnlyLooper)
    looper._quant_devices = [torch.device("cuda:0"), torch.device("cuda:1")]
    looper.processor = SimpleNamespace(name=lambda: "fake_weight_only")

    named = [_named_linear("linear_a"), _named_linear("linear_b")]
    modules = [
        (named[0], SimpleNamespace(placement=PlacementConfig(device="cuda:0"))),
        (named[1], SimpleNamespace(placement=PlacementConfig(device="cuda:1"))),
    ]
    futures = []

    def fake_submit(device, fn, *args, **kwargs):
        del device, kwargs
        future = _RecordingFuture(fn, args)
        futures.append(future)
        return future

    def fake_finalize(module, active_qcfg):
        del active_qcfg
        if module.name == "linear_a":
            raise RuntimeError("finalize failed")
        return module.full_name

    looper._finalize_quantized_module = fake_finalize
    monkeypatch.setattr(weight_only_looper_module, "log", _FakeLogger())
    monkeypatch.setattr(weight_only_looper_module.DEVICE_THREAD_POOL, "submit", fake_submit)
    monkeypatch.setattr(
        weight_only_looper_module, "as_completed", list
    )

    with pytest.raises(RuntimeError, match="finalize failed"):
        looper._finalize_subset_modules(modules)

    assert len(futures) == 2
    assert all(future.resolved for future in futures)
