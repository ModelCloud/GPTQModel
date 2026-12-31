import copy
import json
import os
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

from gptqmodel import OffloadConfig, SaveConfig, ShardConfig
from gptqmodel.kernel_capabilities import KERNEL_FEATURE
from gptqmodel.models.base import BaseQModel
from gptqmodel.quantization.config import FORMAT, METHOD
from gptqmodel.utils.checkpoint_paths import CheckpointPathError
from gptqmodel.utils.load_policy import PlacementConfig
from gptqmodel.weight_loader import load_into_existing


class _DummyKernel:
    TRAITS = frozenset([])
    SUPPORTS = frozenset([KERNEL_FEATURE.SHARDS])


class _DummyQuantizeConfig:
    method = METHOD.GPTQ
    format = FORMAT.GPTQ
    checkpoint_format = FORMAT.GPTQ
    quant_method = METHOD.GPTQ
    damp_percent = 0.0
    damp_auto_increment = 0.0
    static_groups = False
    true_sequential = False
    mse = False
    gptaq = None
    act_group_aware = False
    adapter = None
    dynamic = False
    offload_to_disk = False
    offload_to_disk_path = None
    lm_head = False

    def __init__(self):
        self.meta = {}

    def __deepcopy__(self, memo):
        clone = type(self)()
        memo[id(self)] = clone
        clone.meta = copy.deepcopy(self.meta, memo)
        return clone

    def has_dynamic_exclusions(self):
        # ``writer._gptq_explicit_quantized_modules`` asks the config whether a
        # ``-:`` rule leaves modules unquantized; a GPTQ config with no dynamic
        # patterns answers False.
        return any(
            isinstance(pattern, str) and pattern.startswith("-:")
            for pattern in (self.dynamic or ())
        )

    def meta_set_versionable(self, key, value):
        self.meta[key] = value

    def meta_set(self, key, value):
        self.meta[key] = value

    def to_dict(self):
        return {"meta": dict(self.meta)}

    def save(self, save_dir):
        with open(os.path.join(save_dir, "quantize_config.json"), "w", encoding="utf-8") as handle:
            json.dump({"meta": dict(self.meta)}, handle)

    def extract_adapter_rank_patterns(self):
        return {}


class _DummyConfig:
    def __deepcopy__(self, memo):
        clone = type(self)()
        memo[id(self)] = clone
        clone.__dict__ = copy.deepcopy(self.__dict__, memo)
        return clone

    def save(self, save_dir):
        with open(os.path.join(save_dir, "config.json"), "w", encoding="utf-8") as handle:
            json.dump({"dummy": True}, handle)


class _DummyGenerationConfig(_DummyConfig):
    def save(self, save_dir):
        with open(os.path.join(save_dir, "generation_config.json"), "w", encoding="utf-8") as handle:
            json.dump({"do_sample": False}, handle)


class _TinySplitModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = nn.Module()
        self.model.embed_tokens = nn.Embedding(6, 4)
        self.model.layers = nn.ModuleList(
            [
                nn.Linear(4, 4),
                nn.Linear(4, 4),
            ]
        )
        self.model.norm = nn.LayerNorm(4)
        self.lm_head = nn.Linear(4, 6, bias=False)
        self.config = _DummyConfig()
        self.generation_config = _DummyGenerationConfig()

        with torch.no_grad():
            for idx, (_, tensor) in enumerate(self.state_dict().items(), start=1):
                tensor.copy_(torch.arange(tensor.numel(), dtype=tensor.dtype).reshape(tensor.shape) + idx)

    def save(self, save_dir, state_dict=None, is_main_process=True):
        with open(os.path.join(save_dir, "config.json"), "w", encoding="utf-8") as handle:
            json.dump({"dummy": True}, handle)
        with open(os.path.join(save_dir, "generation_config.json"), "w", encoding="utf-8") as handle:
            json.dump({"do_sample": False}, handle)


def _build_writer(tmp_path):
    class _Base(BaseQModel):
        lm_head = "lm_head"

        @classmethod
        def extract_layers_node(cls):
            return ["model.layers"]

    instance = _Base.__new__(_Base)
    torch.nn.Module.__init__(instance)
    instance.quantized = True
    instance.quantize_config = _DummyQuantizeConfig()
    instance.quant_log = []
    instance.load_quantized_model = False
    instance.qlinear_kernel = _DummyKernel()
    instance.model_local_path = str(tmp_path / "original")
    instance.trust_remote_code = False
    instance.tokenizer = None
    instance.processor = None
    instance.checkpoint_source = SimpleNamespace()
    instance.model = _TinySplitModel()
    os.makedirs(instance.model_local_path, exist_ok=True)
    return instance


def _patch_writer_env(monkeypatch):
    monkeypatch.setattr("gptqmodel.models.writer.get_model_files_size", lambda _: 1)
    monkeypatch.setattr("gptqmodel.models.writer.materialize_all_meta_from_source", lambda *args, **kwargs: None)
    monkeypatch.setattr("gptqmodel.models.writer.sanitize_generation_config_file", lambda *_args, **_kwargs: False)


def test_save_quantized_split_by_layer_writes_per_layer_dirs(tmp_path, monkeypatch):
    writer = _build_writer(tmp_path)
    _patch_writer_env(monkeypatch)

    save_dir = tmp_path / "save"
    writer.save(dst=save_dir, config=SaveConfig(shard=ShardConfig(layout="per_layer", max_shard_size=None)))

    assert (save_dir / "model.layers.0" / "layer.safetensors").exists()
    assert (save_dir / "model.layers.1" / "layer.safetensors").exists()
    assert (save_dir / "model.embed_tokens.safetensors").exists()
    assert (save_dir / "model.norm.safetensors").exists()
    assert (save_dir / "lm_head.safetensors").exists()
    assert not (save_dir / "model.embed_tokens").exists()
    assert not (save_dir / "model.norm").exists()
    assert not (save_dir / "lm_head").exists()
    assert not (save_dir / "model.safetensors").exists()

    index = json.loads((save_dir / "model.safetensors.index.json").read_text())

    assert index["weight_map"]["model.layers.0.weight"] == "model.layers.0/layer.safetensors"
    assert index["weight_map"]["model.layers.1.bias"] == "model.layers.1/layer.safetensors"
    assert index["weight_map"]["model.embed_tokens.weight"] == "model.embed_tokens.safetensors"
    assert index["weight_map"]["model.norm.weight"] == "model.norm.safetensors"
    assert index["weight_map"]["lm_head.weight"] == "lm_head.safetensors"


def test_save_quantized_split_by_layer_rejects_escaping_tensor_group(tmp_path, monkeypatch):
    import gptqmodel.models.writer as writer_module

    writer = _build_writer(tmp_path)
    _patch_writer_env(monkeypatch)
    save_dir = tmp_path / "save"
    writer.save(dst=save_dir, config=SaveConfig(shard=ShardConfig(layout="per_layer", max_shard_size=None)))
    previous = {
        path.relative_to(save_dir): path.read_bytes()
        for path in save_dir.rglob("*")
        if path.is_file()
    }

    escaped_dir = tmp_path / "outside-layer.safetensors"
    safe_name = "model.layers.0.weight"
    unsafe_name = "../../outside-layer.safetensors.weight"
    monkeypatch.setattr(
        writer_module,
        "get_state_dict_for_save",
        lambda *_args, **_kwargs: {
            safe_name: writer_module._tensor_source_from_tensor(safe_name, torch.ones(1)),
            unsafe_name: writer_module._tensor_source_from_tensor(unsafe_name, torch.ones(1)),
        },
    )

    with pytest.raises(CheckpointPathError, match="Unsafe per-layer group"):
        writer.save(dst=save_dir, config=SaveConfig(shard=ShardConfig(layout="per_layer", max_shard_size=None)))

    assert not escaped_dir.exists()
    assert {
        path.relative_to(save_dir): path.read_bytes()
        for path in save_dir.rglob("*")
        if path.is_file()
    } == previous


@pytest.mark.parametrize("supports_shards", [True, False])
def test_single_global_keeps_root_together_with_small_layer_limit(tmp_path, monkeypatch, supports_shards):
    writer = _build_writer(tmp_path)
    _patch_writer_env(monkeypatch)
    writer.qlinear_kernel.SUPPORTS = frozenset({KERNEL_FEATURE.SHARDS}) if supports_shards else frozenset()
    shard = ShardConfig(layout="per_layer_with_single_global", max_shard_size=64)
    dst = tmp_path / "save"
    writer.save(dst=dst, config=SaveConfig(shard=shard))

    index = json.loads((dst / "model.safetensors.index.json").read_text())
    files = index["weight_map"]
    assert {name for key, name in files.items() if not key.startswith("model.layers.")} == {"global.safetensors"}
    assert (dst / "global.safetensors").is_file()
    layer = {files["model.layers.0.weight"], files["model.layers.0.bias"]}
    assert len(layer) == (2 if supports_shards else 1)
    assert all((dst / name).is_file() for name in layer)
    assert shard.max_shard_size == 64
    assert shard.layer_prefixes is None


def test_save_quantized_split_by_layer_still_shards_large_layer(tmp_path, monkeypatch):
    writer = _build_writer(tmp_path)
    _patch_writer_env(monkeypatch)

    save_dir = tmp_path / "save"
    writer.save(dst=save_dir, config=SaveConfig(shard=ShardConfig(layout="per_layer", max_shard_size=64)))

    layer0_dir = save_dir / "model.layers.0"
    layer0_shards = sorted(path.name for path in layer0_dir.glob("*.safetensors"))
    assert layer0_shards == [
        "layer-00001-of-00002.safetensors",
        "layer-00002-of-00002.safetensors",
    ]

    index = json.loads((save_dir / "model.safetensors.index.json").read_text())
    weight_file = index["weight_map"]["model.layers.0.weight"]
    bias_file = index["weight_map"]["model.layers.0.bias"]

    assert weight_file.startswith("model.layers.0/layer-")
    assert bias_file.startswith("model.layers.0/layer-")
    assert weight_file != bias_file


def test_split_by_layer_index_loads_nested_layer_shards(tmp_path, monkeypatch):
    writer = _build_writer(tmp_path)
    _patch_writer_env(monkeypatch)

    save_dir = tmp_path / "save"
    expected_state = {name: tensor.clone() for name, tensor in writer.model.state_dict().items()}

    writer.save(dst=save_dir, config=SaveConfig(shard=ShardConfig(layout="per_layer", max_shard_size=64)))

    reloaded = _TinySplitModel()
    with torch.no_grad():
        for tensor in reloaded.state_dict().values():
            tensor.zero_()

    load_into_existing(reloaded, str(save_dir / "model.safetensors.index.json"))

    reloaded_state = reloaded.state_dict()
    for name, expected in expected_state.items():
        torch.testing.assert_close(reloaded_state[name], expected)


class _RecordingLog:
    def __init__(self, inner):
        self.inner = inner
        self.warnings = []
        self.infos = []

    def warn(self, message, *args, **kwargs):
        self.warnings.append(message % args if args else message)

    def info(self, message, *args, **kwargs):
        self.infos.append(message % args if args else message)

    def __getattr__(self, name):
        return getattr(self.inner, name)


def test_save_quantized_split_by_layer_warns_once(tmp_path, monkeypatch):
    import gptqmodel.models.writer as writer_module

    recorder = _RecordingLog(writer_module.log)
    monkeypatch.setattr(writer_module, "log", recorder)
    writer = _build_writer(tmp_path)
    _patch_writer_env(monkeypatch)

    writer.save(dst=tmp_path / "save", config=SaveConfig(shard=ShardConfig(layout="per_layer", max_shard_size=None)))

    warnings = [message for message in recorder.warnings if "per-layer" in message]
    assert len(warnings) == 1
    assert "SGLang" in warnings[0]
    assert "shard=None" in warnings[0]


def test_per_layer_layout_detection_and_load_log(tmp_path, monkeypatch):
    import gptqmodel.models.loader as loader_module

    flat = tmp_path / "flat"
    flat.mkdir()
    (flat / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"model.layers.0.weight": "model-00001-of-00002.safetensors"}})
    )
    nested = tmp_path / "nested"
    nested.mkdir()
    (nested / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"model.layers.0.weight": "model.layers.0/layer.safetensors"}})
    )

    assert not loader_module._checkpoint_uses_per_layer_dirs(
        str(flat / "model.safetensors.index.json")
    )
    assert loader_module._checkpoint_uses_per_layer_dirs(
        str(nested / "model.safetensors.index.json")
    )

    recorder = _RecordingLog(loader_module.log)
    monkeypatch.setattr(loader_module, "log", recorder)
    loader_module._log_per_layer_checkpoint_layout(str(flat / "model.safetensors.index.json"))
    assert recorder.infos == []

    loader_module._log_per_layer_checkpoint_layout(str(nested / "model.safetensors.index.json"))
    assert len(recorder.infos) == 1
    assert "per-layer" in recorder.infos[0]
    assert "SGLang" in recorder.infos[0]
    assert "loading bug" in recorder.infos[0]


@pytest.mark.parametrize("shard_size", [None, "8KB"])
def test_flat_save_retires_previous_layer_payloads(tmp_path, shard_size):
    from safetensors.torch import load_file
    from test_resave_preserves_checkpoint_dtypes_4379 import CALIBRATION, _tiny_source

    from gptqmodel import BACKEND, CalibrationConfig, GPTQModel
    from gptqmodel.quantization.config import QuantizeConfig
    from gptqmodel.reshard import ShardLayout, reshard

    source = _tiny_source(tmp_path / "source")
    qcfg = QuantizeConfig(bits=4, group_size=32, desc_act=False, placement=PlacementConfig(device="cpu"), offload=OffloadConfig(enabled=False))
    model = GPTQModel.load(str(source), quantization=qcfg, backend=BACKEND.GPTQ_TORCH)
    model.quantize(CalibrationConfig(dataset=CALIBRATION, batch_size=1, min_length=1), backend=BACKEND.GPTQ_TORCH)

    destination = tmp_path / "checkpoint"
    model.save(str(destination), config=SaveConfig(shard=ShardConfig(max_shard_size="8KB")))
    assert (destination / "global.safetensors").is_file()
    index = json.loads((destination / "model.safetensors.index.json").read_text())
    old_weights = {destination / name for name in index["weight_map"].values()}
    assert any(path.parent != destination for path in old_weights)
    assert all(path.is_file() for path in old_weights)
    independent = destination / "keep.txt"
    independent.write_text("independent metadata")

    model.save(str(destination), config=SaveConfig(shard=ShardConfig(layout="flat", max_shard_size=shard_size)))
    assert independent.read_text() == "independent metadata"
    reshaped = tmp_path / "reshard"
    reshard(destination, reshaped, shard=ShardConfig(layout=ShardLayout.SINGLE))
    current_files = set(destination.rglob("*.safetensors"))
    assert current_files.isdisjoint(old_weights)
    if shard_size is None:
        assert current_files == {destination / "model.safetensors"}
    else:
        updated_index = json.loads((destination / "model.safetensors.index.json").read_text())
        assert current_files == {destination / name for name in updated_index["weight_map"].values()}
        assert len(current_files) > 1
    before = {name: tensor for path in current_files for name, tensor in load_file(path).items()}
    after = load_file(reshaped / "model.safetensors")
    assert before
    assert before.keys() == after.keys()
    for name in before:
        torch.testing.assert_close(after[name], before[name], rtol=0, atol=0)
