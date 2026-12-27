# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""The configuration seam owns the base config and its small helpers."""

import ast
from pathlib import Path
from types import SimpleNamespace

import pytest
import transformers.configuration_utils as framework

from gptqmodel.models.ports import runtime


def test_configuration_seam_owns_the_config_base():
    assert runtime.ConfigBase is not framework.PreTrainedConfig
    assert runtime.SubConfigSpec is not framework.SubConfigSpec
    assert runtime.ConfigBase.__module__ == "gptqmodel.models.ports.runtime.configuration"
    assert runtime.SubConfigSpec.__module__ == "gptqmodel.models.ports.runtime.configuration"


def test_package_config_accepts_package_subconfig_specs():
    class ChildConfig(runtime.ConfigBase):
        model_type = "runtime_seam_child"

    class ParentConfig(runtime.ConfigBase):
        child_config: ChildConfig | None = None
        sub_configs_defaults = {"child_config": runtime.SubConfigSpec(config_class=ChildConfig)}

    parent = ParentConfig()
    assert ParentConfig.sub_configs == {"child_config": ChildConfig}
    assert isinstance(parent.child_config, ChildConfig)


def test_package_config_distinguishes_framework_configs_at_the_boundary():
    framework_config = framework.PreTrainedConfig()

    assert not isinstance(framework_config, runtime.ConfigBase)
    assert not issubclass(framework.PreTrainedConfig, runtime.ConfigBase)


def test_package_config_round_trips_and_serializes():
    config = runtime.ConfigBase(
        vocab_size=32,
        hidden_size=16,
        num_hidden_layers=2,
        layer_types=["attention", "mamba"],
        id2label={0: "no", 1: "yes"},
    )

    assert config.layer_types == ["full_attention", "linear_attention"]
    assert config.num_labels == 2
    assert config.to_dict()["hidden_size"] == 16
    assert config.to_dict()["transformers_version"]
    assert runtime.ConfigBase.from_dict(config.to_dict()).to_dict() == config.to_dict()


def test_released_rope_scaling_is_normalized_at_parse_time():
    class RopeConfig(runtime.ConfigBase):
        model_type = "runtime_rope"
        rope_parameters: dict | None = None

    config = RopeConfig(rope_scaling=None, rope_theta=1_000_000.0)
    assert config.rope_parameters == {"rope_type": "default", "rope_theta": 1_000_000.0}

    config = RopeConfig(rope_scaling={"rope_type": "linear", "factor": 2.0}, rope_theta=10_000.0)
    assert config.rope_parameters["rope_type"] == "linear"
    assert config.rope_parameters["factor"] == 2.0


def test_package_classproperty_evaluates_on_the_class():
    class Model:
        name = "demo"

        @runtime.classproperty
        def label(cls):
            return f"model:{cls.name}"

    assert Model.label == "model:demo"
    assert Model().label == "model:demo"


@pytest.mark.parametrize(
    "layer_types",
    [
        [],
        ["full_attention", "linear_attention", "indexed_attention", "other"],
        ["attention", "mamba", "deepseek_sparse_attention", "qwen_sparse_attention", "minimax_m3_sparse"],
    ],
)
def test_remap_legacy_layer_types_matches_framework(layer_types):
    assert runtime.remap_legacy_layer_types(layer_types) == framework.remap_legacy_layer_types(layer_types)


def test_remap_legacy_layer_types_updates_config_in_place():
    config = SimpleNamespace(layer_types=["attention", "mamba"], mtp_layer_types=["attention"])
    assert runtime.remap_legacy_layer_types(config=config) is None
    assert config.layer_types == ["full_attention", "linear_attention"]
    assert config.mtp_layer_types == ["full_attention"]

    with pytest.raises(ValueError, match="exactly one"):
        runtime.remap_legacy_layer_types(["attention"], config=SimpleNamespace())


def test_ports_do_not_import_configuration_utils_from_transformers():
    offenders = []
    for path in sorted(Path("gptqmodel/models/ports").rglob("*.py")):
        if "gptqmodel/models/ports/runtime/" in path.as_posix():
            continue
        tree = ast.parse(path.read_text())
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module == "transformers.configuration_utils":
                offenders.append(f"{path}:{node.lineno}")
            if isinstance(node, ast.ImportFrom) and node.module == "transformers":
                for alias in node.names:
                    if alias.name in {"PreTrainedConfig", "PretrainedConfig", "SubConfigSpec"}:
                        offenders.append(f"{path}:{node.lineno}:{alias.name}")
    assert offenders == []


def test_package_gguf_config_builders_match_framework(monkeypatch):
    from transformers.integrations.gguf.gguf_config_mapping import get_gguf_config

    from gptqmodel_torch import checkpoint_metadata, gguf_metadata

    metadata = {
        "general.architecture": "qwen35",
        "general.name": "tiny",
        "qwen35.attention.key_length": 64,
        "qwen35.ssm.time_step_rank": 4,
        "qwen35.nextn_predict_layers": 1,
        "qwen35.context_length": 32768,
        "qwen35.embedding_length": 2048,
        "qwen35.attention.head_count": 8,
        "qwen35.attention.head_count_kv": 4,
        "qwen35.attention.layer_norm_rms_epsilon": 1e-6,
        "qwen35.full_attention_interval": 4,
        "qwen35.ssm.conv_kernel": 4,
        "qwen35.ssm.state_size": 128,
        "qwen35.ssm.group_count": 8,
        "qwen35.block_count": 25,
        "qwen35.ssm.inner_size": 4096,
        "qwen35.rope.freq_base": 1000000.0,
        "qwen35.rope.dimension_sections": [16, 16, 16, 0],
        "qwen35.rope.dimension_count": 32,
        "qwen35.feed_forward_length": 8192,
        "tokenizer.ggml.tokens": 32000,
        "tokenizer.ggml.eos_token_id": 2,
    }
    tensors = {"token_embd.weight": (2048, 32000)}

    def fake_read(path, *, wanted_fields=(), counted_arrays=()):
        assert "tokenizer.ggml.tokens" in wanted_fields
        assert "tokenizer.ggml.tokens" in counted_arrays
        return metadata, tensors

    monkeypatch.setattr(gguf_metadata, "read_gguf_metadata", fake_read)
    assert checkpoint_metadata.read_gguf_config("fake.gguf") == get_gguf_config(
        metadata, tuple(tensors)
    )

    lfm2 = {
        "general.architecture": "lfm2",
        "lfm2.context_length": 128000,
        "lfm2.embedding_length": 1024,
        "lfm2.feed_forward_length": 3072,
        "lfm2.block_count": 3,
        "lfm2.attention.head_count": 8,
        "lfm2.attention.head_count_kv": [8, 0, 0],
        "lfm2.attention.layer_norm_rms_epsilon": 1e-5,
        "lfm2.shortconv.l_cache": 3,
        "lfm2.rope.freq_base": 1000000.0,
        "tokenizer.ggml.tokens": 32000,
    }
    monkeypatch.setattr(
        gguf_metadata,
        "read_gguf_metadata",
        lambda path, *, wanted_fields=(), counted_arrays=(): (lfm2, {"output.weight": (1024, 1024)}),
    )
    assert checkpoint_metadata.read_gguf_config("fake.gguf") == get_gguf_config(
        lfm2, ("output.weight",)
    )


def test_package_gguf_config_reader_covers_framework_architectures(tmp_path):
    gguf = pytest.importorskip("gguf")
    from transformers.modeling_gguf_pytorch_utils import load_gguf_checkpoint

    from gptqmodel_torch.checkpoint_metadata import read_gguf_config

    value_types = gguf.GGUFValueType
    common = {
        "context_length": (32, value_types.UINT32),
        "block_count": (1, value_types.UINT32),
        "feed_forward_length": (64, value_types.UINT32),
        "embedding_length": (16, value_types.UINT32),
        "attention.head_count": (2, value_types.UINT32),
        "attention.head_count_kv": (1, value_types.UINT32),
        "attention.layer_norm_rms_epsilon": (1e-5, value_types.FLOAT32),
        "rope.freq_base": (10000.0, value_types.FLOAT32),
        "vocab_size": (100, value_types.UINT32),
    }
    qwen_moe = {
        "expert_count": (4, value_types.UINT32),
        "expert_used_count": (2, value_types.UINT32),
    }
    qwen3_moe = qwen_moe | {"attention.key_length": (8, value_types.UINT32)}
    minimax = {
        "attention.key_length": (8, value_types.UINT32),
        "attention.value_length": (999, value_types.UINT32),
        "expert_count": (4, value_types.UINT32),
        "expert_used_count": (2, value_types.UINT32),
        "expert_feed_forward_length": (999, value_types.UINT32),
        "expert_gating_func": (2, value_types.UINT32),
        "rope.dimension_count": (4, value_types.UINT32),
    }
    t5 = {
        "attention.key_length": (8, value_types.UINT8),
        "attention.layer_norm_epsilon": (1e-5, value_types.FLOAT32),
        "attention.relative_buckets_count": (32, value_types.UINT32),
        "decoder_start_token_id": (0, value_types.UINT32),
    }
    cases = (
        ("qwen2moe", None, qwen_moe),
        ("qwen2_moe", None, qwen_moe),
        ("qwen3moe", None, qwen3_moe),
        ("qwen3_moe", None, qwen3_moe),
        (
            "gpt-oss",
            None,
            {
                "expert_count": (4, value_types.UINT32),
                "expert_used_count": (2, value_types.UINT32),
                "sliding_window": (16, value_types.UINT32),
            },
        ),
        (
            "gpt_oss",
            None,
            {
                "expert_count": (4, value_types.UINT32),
                "expert_used_count": (2, value_types.UINT32),
                "sliding_window": (16, value_types.UINT32),
            },
        ),
        ("minimax-m2", None, minimax),
        ("minimax_m2", None, minimax),
        (
            "mamba",
            None,
            {
                "ssm.conv_kernel": (4, value_types.UINT32),
                "ssm.state_size": (16, value_types.UINT32),
                "ssm.time_step_rank": (8, value_types.UINT32),
                "ssm.inner_size": (32, value_types.UINT32),
            },
        ),
        ("nemotron", None, {}),
        ("deci", None, {}),
        (
            "gemma4",
            None,
            {
                "attention.key_length": (8, value_types.UINT32),
                "attention.sliding_window": (16, value_types.UINT32),
            },
        ),
        ("t5", "umt5-small", t5),
        ("t5", None, t5),
        ("t5encoder", "umt5-small", t5),
        ("t5encoder", None, t5),
        ("umt5", None, t5),
        ("umt5", "umt5-small", t5),
    )
    for architecture, name, extra in cases:
        fields = common | extra
        path = tmp_path / f"{architecture}-{name or 'default'}.gguf"
        writer = gguf.GGUFWriter(str(path), architecture)
        if name is not None:
            writer.add_name(name)
        for key, (value, value_type) in fields.items():
            writer.add_key_value(f"{architecture}.{key}", value, value_type)
        writer.add_token_list(["a", "b", "c"])
        writer.write_header_to_file()
        writer.write_kv_data_to_file()
        writer.write_tensors_to_file()
        writer.close()

        expected = load_gguf_checkpoint(str(path), return_tensors=False)["config"]
        expected.pop("_model_name_or_path", None)
        assert read_gguf_config(path) == expected, architecture


def test_package_gguf_metadata_can_count_arrays(tmp_path):
    import struct

    from gptqmodel_torch.gguf_metadata import read_gguf_metadata

    def string(value):
        encoded = value.encode()
        return struct.pack("<Q", len(encoded)) + encoded

    fields = [
        ("general.architecture", 8, string("llama")),
        ("tokenizer.ggml.tokens", 9, struct.pack("<IQ", 8, 2) + string("a") + string("b")),
    ]
    payload = b"GGUF" + struct.pack("<IQQ", 3, 0, len(fields))
    for key, value_type, value in fields:
        payload += string(key) + struct.pack("<I", value_type) + value
    path = tmp_path / "tiny.gguf"
    path.write_bytes(payload)

    metadata, tensors = read_gguf_metadata(
        path,
        wanted_fields={"general.architecture", "tokenizer.ggml.tokens"},
        counted_arrays={"tokenizer.ggml.tokens"},
    )
    assert metadata == {"general.architecture": "llama", "tokenizer.ggml.tokens": 2}
    assert tensors == {}


def test_package_gguf_config_reader_reconstructs_gpt_oss_rope_scaling(monkeypatch):
    from gptqmodel_torch import checkpoint_metadata, gguf_metadata

    metadata = {
        "general.architecture": "gpt-oss",
        "gpt-oss.rope.scaling.type": "yarn",
        "gpt-oss.rope.scaling.factor": 4.0,
        "gpt-oss.rope.scaling.original_context_length": 128,
    }
    monkeypatch.setattr(
        gguf_metadata,
        "read_gguf_metadata",
        lambda path, *, wanted_fields=(), counted_arrays=(): (metadata, {}),
    )

    config = checkpoint_metadata.read_gguf_config("fake.gguf")

    assert config["model_type"] == "gpt_oss"
    assert config["rope_scaling"] == {
        "rope_type": "yarn",
        "factor": 4.0,
        "original_max_position_embeddings": 128,
    }


def test_package_gguf_config_reader_rejects_unknown_architecture(monkeypatch):
    from gptqmodel_torch import checkpoint_metadata, gguf_metadata

    metadata = {"general.architecture": "unknown"}
    monkeypatch.setattr(
        gguf_metadata,
        "read_gguf_metadata",
        lambda path, *, wanted_fields=(), counted_arrays=(): (metadata, {}),
    )

    with pytest.raises(ValueError, match="not supported yet"):
        checkpoint_metadata.read_gguf_config("fake.gguf")


@pytest.mark.parametrize("family", ["base", "llama"])
def test_config_auth_is_consumed_by_the_reader(tmp_path, monkeypatch, family):
    from gptqmodel.models.ports.native.llama.configuration_llama import LlamaConfig

    loader = runtime.ConfigBase if family == "base" else LlamaConfig
    for invalid in (True, False):
        with pytest.raises(TypeError, match="auth must be"):
            loader.load(src=tmp_path, auth=invalid)
    (tmp_path / "config.json").write_text('{"hidden_size": 32}', encoding="utf-8")
    calls = []
    original = loader.get_config_dict if family == "base" else loader._read_config_dict

    def read(src, **options):
        calls.append(options["token"])
        return original(src, **options)

    method = "get_config_dict" if family == "base" else "_read_config_dict"
    monkeypatch.setattr(loader, method, staticmethod(read))
    config, unused = loader.load(src=tmp_path, auth="fixture-credential", return_unused_kwargs=True, extra_flag=True)
    assert calls == ["fixture-credential"]
    assert unused == {"extra_flag": True}
    assert "fixture-credential" not in config.to_json_string()
