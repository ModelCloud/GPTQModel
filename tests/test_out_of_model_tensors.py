# SPDX-FileCopyrightText: 2024-2025 ModelCloud.ai
# SPDX-FileCopyrightText: 2024-2025 qubitium@modelcloud.ai
# SPDX-License-Identifier: Apache-2.0
# Contact: qubitium@modelcloud.ai, x.com/qubitium

import copy
import json
import os
from types import SimpleNamespace

import pytest
import torch
from safetensors import safe_open
from safetensors.torch import save_file
from transformers import AutoConfig, LlamaConfig, LlamaForCausalLM

from gptqmodel.models.auto import check_and_get_model_definition
from gptqmodel.models.local import LocalModelLoader
from gptqmodel.models.writer import ModelWriter, _merge_selected_tensors_into_state_dict
from gptqmodel.quantization.config import FORMAT, METHOD
from gptqmodel.utils.checkpoint_paths import CheckpointPathError
from gptqmodel.utils.model import TensorSource


class _DummyKernel:
    REQUIRES_FORMAT_V2 = False
    SUPPORTS_SHARDS = True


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
        self._meta = {}

    def __deepcopy__(self, memo):
        clone = type(self)()
        memo[id(self)] = clone
        clone._meta = copy.deepcopy(self._meta, memo)
        return clone

    def meta_set_versionable(self, key, value):
        self._meta[key] = value

    def meta_set(self, key, value):
        self._meta[key] = value

    def to_dict(self):
        return {"meta": dict(self._meta)}

    def save_pretrained(self, save_dir):
        with open(os.path.join(save_dir, "quantize_config.json"), "w", encoding="utf-8") as handle:
            json.dump({"meta": dict(self._meta)}, handle)

    def has_dynamic_exclusions(self):
        return False

    def extract_adapter_rank_patterns(self):
        return {}


class _DummyConfig:
    def __init__(self):
        self.some_field = 1

    def __deepcopy__(self, memo):
        clone = type(self)()
        memo[id(self)] = clone
        clone.__dict__ = copy.deepcopy(self.__dict__, memo)
        return clone

    def save_pretrained(self, save_dir):
        with open(os.path.join(save_dir, "config.json"), "w", encoding="utf-8") as handle:
            json.dump(self.__dict__, handle)


class _DummyGenerationConfig(_DummyConfig):
    def save_pretrained(self, save_dir):
        with open(os.path.join(save_dir, "generation_config.json"), "w", encoding="utf-8") as handle:
            json.dump(self.__dict__, handle)


_REAL_GLM4_MOE_CONFIG = {
    # Based on a real GLM-4.5-Air MoE config.json, reduced for a fast unit test.
    "architectures": ["Glm4MoeForCausalLM"],
    "attention_bias": True,
    "attention_dropout": 0.0,
    "bos_token_id": None,
    "dtype": "bfloat16",
    "eos_token_id": [1, 2, 3],
    "first_k_dense_replace": 1,
    "head_dim": 16,
    "hidden_act": "silu",
    "hidden_size": 64,
    "initializer_range": 0.02,
    "intermediate_size": 128,
    "max_position_embeddings": 256,
    "model_type": "glm4_moe",
    "moe_intermediate_size": 32,
    "n_group": 1,
    "n_routed_experts": 2,
    "n_shared_experts": 1,
    "norm_topk_prob": True,
    "num_attention_heads": 4,
    "num_experts_per_tok": 1,
    "num_hidden_layers": 1,
    "num_key_value_heads": 1,
    "num_nextn_predict_layers": 1,
    "pad_token_id": 0,
    "partial_rotary_factor": 0.5,
    "rms_norm_eps": 1e-5,
    "rope_parameters": {
        "partial_rotary_factor": 0.5,
        "rope_theta": 1_000_000,
        "rope_type": "default",
    },
    "routed_scaling_factor": 2.5,
    "tie_word_embeddings": False,
    "topk_group": 1,
    "transformers_version": "5.5.0",
    "use_cache": True,
    "use_qk_norm": True,
    "vocab_size": 256,
}

_REAL_QWEN3_5_CONFIG = {
    # Based on a real Qwen3.5 config.json, reduced for a fast unit test.
    "architectures": ["Qwen3_5ForConditionalGeneration"],
    "dtype": "bfloat16",
    "model_type": "qwen3_5",
    "image_token_id": 1,
    "video_token_id": 2,
    "vision_start_token_id": 3,
    "vision_end_token_id": 4,
    "tie_word_embeddings": False,
    "transformers_version": "5.5.0",
    "text_config": {
        "dtype": "bfloat16",
        "model_type": "qwen3_5_text",
        "attention_bias": False,
        "attention_dropout": 0.0,
        "bos_token_id": None,
        "eos_token_id": 5,
        "hidden_act": "silu",
        "hidden_size": 64,
        "initializer_range": 0.02,
        "head_dim": 16,
        "intermediate_size": 128,
        "layer_types": ["full_attention"],
        "linear_conv_kernel_dim": 4,
        "linear_key_head_dim": 16,
        "linear_num_key_heads": 2,
        "linear_num_value_heads": 4,
        "linear_value_head_dim": 16,
        "max_position_embeddings": 256,
        "num_attention_heads": 4,
        "num_key_value_heads": 1,
        "num_hidden_layers": 1,
        "output_router_logits": False,
        "pad_token_id": 5,
        "partial_rotary_factor": 0.25,
        "rms_norm_eps": 1e-6,
        "rope_parameters": {
            "partial_rotary_factor": 0.25,
            "rope_theta": 10_000,
            "rope_type": "default",
        },
        "tie_word_embeddings": False,
        "use_cache": True,
        "vocab_size": 256,
    },
    "vision_config": {
        "model_type": "qwen3_5_vision",
        "depth": 1,
        "dtype": "bfloat16",
        "hidden_act": "gelu_pytorch_tanh",
        "hidden_size": 32,
        "in_channels": 3,
        "initializer_range": 0.02,
        "intermediate_size": 64,
        "num_heads": 4,
        "num_position_embeddings": 64,
        "out_hidden_size": 64,
        "patch_size": 4,
        "spatial_merge_size": 1,
        "temporal_patch_size": 2,
    },
}

_REAL_QWEN3_5_TEXT_CONFIG = {
    # Based on a real Qwen3.5 text-only config.json, reduced for a fast unit test.
    "architectures": ["Qwen3_5MoeForCausalLM"],
    "dtype": "bfloat16",
    "model_type": "qwen3_5_text",
    "tie_word_embeddings": False,
    "transformers_version": "5.5.0",
    "attention_bias": False,
    "attention_dropout": 0.0,
    "bos_token_id": None,
    "eos_token_id": 5,
    "hidden_act": "silu",
    "hidden_size": 64,
    "initializer_range": 0.02,
    "head_dim": 16,
    "intermediate_size": 128,
    "layer_types": ["full_attention"],
    "linear_conv_kernel_dim": 4,
    "linear_key_head_dim": 16,
    "linear_num_key_heads": 2,
    "linear_num_value_heads": 4,
    "linear_value_head_dim": 16,
    "max_position_embeddings": 256,
    "num_attention_heads": 4,
    "num_key_value_heads": 1,
    "num_hidden_layers": 1,
    "output_router_logits": False,
    "pad_token_id": 5,
    "partial_rotary_factor": 0.25,
    "rms_norm_eps": 1e-6,
    "rope_parameters": {
        "partial_rotary_factor": 0.25,
        "rope_theta": 10_000,
        "rope_type": "default",
    },
    "use_cache": True,
    "vocab_size": 256,
}

_REAL_QWEN3_5_MOE_CONFIG = {
    # Based on a real Qwen3.5-MoE config.json, reduced for a fast unit test.
    "architectures": ["Qwen3_5MoeForConditionalGeneration"],
    "dtype": "bfloat16",
    "model_type": "qwen3_5_moe",
    "image_token_id": 1,
    "video_token_id": 2,
    "vision_start_token_id": 3,
    "vision_end_token_id": 4,
    "tie_word_embeddings": False,
    "transformers_version": "5.5.0",
    "text_config": {
        "dtype": "bfloat16",
        "model_type": "qwen3_5_moe_text",
        "attention_bias": False,
        "attention_dropout": 0.0,
        "bos_token_id": None,
        "eos_token_id": 5,
        "hidden_act": "silu",
        "hidden_size": 64,
        "initializer_range": 0.02,
        "head_dim": 16,
        "num_attention_heads": 4,
        "num_key_value_heads": 1,
        "num_hidden_layers": 1,
        "num_experts": 2,
        "num_experts_per_tok": 1,
        "moe_intermediate_size": 32,
        "shared_expert_intermediate_size": 32,
        "layer_types": ["full_attention"],
        "linear_conv_kernel_dim": 4,
        "linear_key_head_dim": 16,
        "linear_num_key_heads": 2,
        "linear_num_value_heads": 4,
        "linear_value_head_dim": 16,
        "max_position_embeddings": 256,
        "output_router_logits": False,
        "pad_token_id": 5,
        "partial_rotary_factor": 0.25,
        "rms_norm_eps": 1e-6,
        "rope_parameters": {
            "partial_rotary_factor": 0.25,
            "rope_theta": 10_000,
            "rope_type": "default",
        },
        "router_aux_loss_coef": 0.001,
        "tie_word_embeddings": False,
        "use_cache": True,
        "vocab_size": 256,
    },
    "vision_config": {
        "model_type": "qwen3_5_moe",
        "depth": 1,
        "dtype": "bfloat16",
        "hidden_act": "gelu_pytorch_tanh",
        "hidden_size": 32,
        "in_channels": 3,
        "initializer_range": 0.02,
        "intermediate_size": 64,
        "num_heads": 4,
        "num_position_embeddings": 64,
        "out_hidden_size": 64,
        "patch_size": 4,
        "spatial_merge_size": 1,
        "temporal_patch_size": 2,
    },
}

_REAL_QWEN3_5_MOE_TEXT_CONFIG = {
    # Based on a real Qwen3.5 MOE text-only config.json, reduced for a fast unit test.
    "architectures": ["Qwen3_5ForCausalLM"],
    "dtype": "bfloat16",
    "model_type": "qwen3_5_moe_text",
    "attention_bias": False,
    "attention_dropout": 0.0,
    "bos_token_id": None,
    "eos_token_id": 5,
    "hidden_act": "silu",
    "hidden_size": 64,
    "initializer_range": 0.02,
    "head_dim": 16,
    "num_attention_heads": 4,
    "num_key_value_heads": 1,
    "num_hidden_layers": 1,
    "num_experts": 2,
    "num_experts_per_tok": 1,
    "moe_intermediate_size": 32,
    "shared_expert_intermediate_size": 32,
    "layer_types": ["full_attention"],
    "linear_conv_kernel_dim": 4,
    "linear_key_head_dim": 16,
    "linear_num_key_heads": 2,
    "linear_num_value_heads": 4,
    "linear_value_head_dim": 16,
    "max_position_embeddings": 256,
    "output_router_logits": False,
    "pad_token_id": 5,
    "partial_rotary_factor": 0.25,
    "rms_norm_eps": 1e-6,
    "rope_parameters": {
        "partial_rotary_factor": 0.25,
        "rope_theta": 10_000,
        "rope_type": "default",
    },
    "router_aux_loss_coef": 0.001,
    "tie_word_embeddings": False,
    "use_cache": True,
    "vocab_size": 256,
}


class _DummyModel:
    def __init__(self):
        self.config = _DummyConfig()
        self.generation_config = _DummyGenerationConfig()

    def named_modules(self):
        return iter(())

    def modules(self):
        return iter(())

    def save_pretrained(self, save_dir, state_dict=None, is_main_process=True):
        with open(os.path.join(save_dir, "config.json"), "w", encoding="utf-8") as handle:
            json.dump({"dummy": True}, handle)
        with open(os.path.join(save_dir, "generation_config.json"), "w", encoding="utf-8") as handle:
            json.dump({"do_sample": True}, handle)


def _tensor_source(name: str, tensor: torch.Tensor) -> TensorSource:
    return TensorSource(name=name, torch_dtype=tensor.dtype, shape=tuple(tensor.shape), source=tensor)


def _build_writer_with_out_of_model_file(model_local_path, out_of_model_tensor_files=None):
    class _Base:
        lm_head = "lm_head"

    _Base.out_of_model_tensors = out_of_model_tensor_files or []

    DummyWriter = ModelWriter(_Base)
    instance = DummyWriter()
    instance.quantized = True
    instance.quantize_config = _DummyQuantizeConfig()
    instance.quant_log = []
    instance.load_quantized_model = False
    instance.qlinear_kernel = _DummyKernel()
    instance.model_local_path = model_local_path
    instance.trust_remote_code = False
    instance.tokenizer = None
    instance.processor = None
    instance.checkpoint_source = SimpleNamespace()
    instance.model = _DummyModel()
    return instance


def _write_real_glm4_moe_config(model_dir):
    with open(os.path.join(model_dir, "config.json"), "w", encoding="utf-8") as handle:
        json.dump(_REAL_GLM4_MOE_CONFIG, handle)


def _write_real_qwen3_5_config(model_dir):
    with open(os.path.join(model_dir, "config.json"), "w", encoding="utf-8") as handle:
        json.dump(_REAL_QWEN3_5_CONFIG, handle)


def _write_real_qwen3_5_text_config(model_dir):
    with open(os.path.join(model_dir, "config.json"), "w", encoding="utf-8") as handle:
        json.dump(_REAL_QWEN3_5_TEXT_CONFIG, handle)


def _write_real_qwen3_5_moe_config(model_dir):
    with open(os.path.join(model_dir, "config.json"), "w", encoding="utf-8") as handle:
        json.dump(_REAL_QWEN3_5_MOE_CONFIG, handle)

def _write_real_qwen3_5_moe_text_config(model_dir):
    with open(os.path.join(model_dir, "config.json"), "w", encoding="utf-8") as handle:
        json.dump(_REAL_QWEN3_5_MOE_TEXT_CONFIG, handle)

def _build_writer_from_real_model_config(model_local_path, expected_out_of_model_tensors, monkeypatch=None):
    model_definition = check_and_get_model_definition(model_local_path, trust_remote_code=False)
    assert model_definition.out_of_model_tensors == expected_out_of_model_tensors

    if getattr(model_definition, "require_load_processor", False):
        assert monkeypatch is not None
        monkeypatch.setattr(
            "gptqmodel.models.base.AutoProcessor.from_pretrained",
            lambda *args, **kwargs: None,
        )
        monkeypatch.setattr(LocalModelLoader, "load_processor", lambda self, *args, **kwargs: None)

    if isinstance(model_definition.loader, LocalModelLoader):
        config = model_definition.loader.load_config(model_local_path)
    else:
        config = AutoConfig.from_pretrained(model_local_path, trust_remote_code=False)
    model = model_definition.loader.from_config(config, trust_remote_code=False)

    instance = model_definition(
        model=model,
        quantized=True,
        quantize_config=_DummyQuantizeConfig(),
        tokenizer=None,
        qlinear_kernel=_DummyKernel(),
        load_quantized_model=False,
        trust_remote_code=False,
        model_local_path=model_local_path,
        checkpoint_source=SimpleNamespace(),
    )
    return instance


def _build_writer_from_real_glm4_moe_config(model_local_path, monkeypatch=None):
    return _build_writer_from_real_model_config(
        model_local_path,
        expected_out_of_model_tensors={"files": ["mtp.safetensors"]},
        monkeypatch=monkeypatch,
    )


def _build_writer_from_real_qwen3_5_moe_config(model_local_path, monkeypatch):
    return _build_writer_from_real_model_config(
        model_local_path,
        expected_out_of_model_tensors={"prefixes": ["mtp"]},
        monkeypatch=monkeypatch,
    )


def _patch_streaming(monkeypatch, shard_count=1):
    def _fake_streaming_state_dict_to_shards(state_dict, save_dir, model_base_name, single_file_name, metadata, *_args,
                                             **_kwargs):
        expected_files = []
        tensor_to_filename = {}
        for idx in range(shard_count):
            if shard_count == 1:
                shard_name = "model.safetensors"
            else:
                shard_name = f"{model_base_name}-{idx + 1:05d}-of-{shard_count:05d}.safetensors"
            file_path = os.path.join(save_dir, shard_name)
            tensor_data = {
                name: ts.source if isinstance(ts, TensorSource) else ts
                for name, ts in state_dict.items()
            }
            save_file(tensor_data, file_path, metadata=metadata)
            expected_files.append(shard_name)
            for name in state_dict:
                tensor_to_filename.setdefault(name, shard_name)
        total_size = sum(os.path.getsize(os.path.join(save_dir, fname)) for fname in expected_files)
        return expected_files, tensor_to_filename, total_size

    monkeypatch.setattr(
        "gptqmodel.models.writer.streaming_state_dict_to_shards",
        _fake_streaming_state_dict_to_shards,
    )


def _patch_basic_env(monkeypatch, state_dict_tensor):
    monkeypatch.setattr("gptqmodel.models.writer.get_model_files_size", lambda _: 1)
    monkeypatch.setattr("gptqmodel.models.writer.materialize_all_meta_from_source", lambda *args, **kwargs: None)
    monkeypatch.setattr("gptqmodel.models.writer.sanitize_generation_config_file", lambda *_args, **_kwargs: False)
    monkeypatch.setattr(
        "gptqmodel.models.writer.get_state_dict_for_save",
        lambda *_args, **_kwargs: state_dict_tensor,
    )


def test_merge_prefixed_tensors(tmp_path, monkeypatch):
    original_dir = tmp_path / "original"
    original_dir.mkdir()

    shard_a_name = "model-00001-of-00002.safetensors"
    shard_b_name = "model-00002-of-00002.safetensors"

    save_file(
        {
            "base.weight": torch.zeros(1),
            "mtp.fc.weight": torch.ones(2),
        },
        str(original_dir / shard_a_name),
    )
    save_file(
        {
            "model.layers.0.weight": torch.full((1,), 2.0),
            "mtp.model.layers.0.weight": torch.full((3,), 3.0),
        },
        str(original_dir / shard_b_name),
    )

    with open(original_dir / "model.safetensors.index.json", "w", encoding="utf-8") as handle:
        json.dump(
            {
                "metadata": {"total_size": 0},
                "weight_map": {
                    "mtp.fc.weight": shard_a_name,
                    "mtp.model.layers.0.weight": shard_b_name,
                },
            },
            handle,
        )

    writer = _build_writer_with_out_of_model_file(
        str(original_dir), out_of_model_tensor_files=[{"prefixes": ["mtp"]}]
    )
    state_dict_data = {"model.weight": _tensor_source("model.weight", torch.zeros(1))}

    _patch_basic_env(monkeypatch, state_dict_data)
    _patch_streaming(monkeypatch)

    save_dir = tmp_path / "save"
    writer.save_quantized(save_dir=str(save_dir))

    assert not (save_dir / "mtp.safetensors").exists()

    with safe_open(save_dir / "model.safetensors", framework="pt", device="cpu") as handle:
        keys = set(handle.keys())
    assert {"mtp.fc.weight", "mtp.model.layers.0.weight"} <= keys


def test_merge_suffix_and_exact_tensors(tmp_path, monkeypatch):
    original_dir = tmp_path / "original"
    original_dir.mkdir()
    shard_name = "model.safetensors"
    save_file(
        {
            "layers.0.ffn.gate.bias_vl": torch.ones(2),
            "image_start": torch.full((2,), 2.0),
            "unselected": torch.full((2,), 3.0),
        },
        str(original_dir / shard_name),
    )
    with open(original_dir / "model.safetensors.index.json", "w", encoding="utf-8") as handle:
        json.dump(
            {
                "metadata": {"total_size": 0},
                "weight_map": {
                    "layers.0.ffn.gate.bias_vl": shard_name,
                    "image_start": shard_name,
                    "unselected": shard_name,
                },
            },
            handle,
        )

    writer = _build_writer_with_out_of_model_file(
        str(original_dir),
        out_of_model_tensor_files=[
            {
                "suffixes": [".ffn.gate.bias_vl"],
                "tensors": ["image_start"],
            }
        ],
    )
    state_dict_data = {"model.weight": _tensor_source("model.weight", torch.zeros(1))}
    _patch_basic_env(monkeypatch, state_dict_data)
    _patch_streaming(monkeypatch)

    save_dir = tmp_path / "save"
    writer.save_quantized(save_dir=str(save_dir))

    with safe_open(save_dir / "model.safetensors", framework="pt", device="cpu") as handle:
        keys = set(handle.keys())
    assert "layers.0.ffn.gate.bias_vl" in keys
    assert "image_start" in keys
    assert "unselected" not in keys


def test_merge_prefixed_tensors_with_multiple_shards(tmp_path, monkeypatch):
    original_dir = tmp_path / "original"
    original_dir.mkdir()

    for shard_idx in range(2):
        shard_name = f"model-{shard_idx + 1:05d}-of-00002.safetensors"
        save_file(
            {
                "model.weight": torch.zeros(1),
                "mtp.fc.weight": torch.ones(2),
            },
            str(original_dir / shard_name),
        )

    with open(original_dir / "model.safetensors.index.json", "w", encoding="utf-8") as handle:
        json.dump(
            {
                "metadata": {"total_size": 0},
                "weight_map": {
                    "mtp.fc.weight": "model-00001-of-00002.safetensors",
                },
            },
            handle,
        )

    writer = _build_writer_with_out_of_model_file(
        str(original_dir), out_of_model_tensor_files=[{"prefixes": ["mtp"]}]
    )
    state_dict_data = {"model.weight": _tensor_source("model.weight", torch.zeros(1))}

    _patch_basic_env(monkeypatch, state_dict_data)
    _patch_streaming(monkeypatch, shard_count=2)

    save_dir = tmp_path / "save"
    writer.save_quantized(save_dir=str(save_dir))

    assert (save_dir / "model-00001-of-00002.safetensors").exists()
    assert (save_dir / "model-00002-of-00002.safetensors").exists()
    assert (save_dir / "model.safetensors.index.json").exists()

    keys = []
    with safe_open(save_dir / "model-00001-of-00002.safetensors", framework="pt", device="cpu") as handle:
        keys += handle.keys()
    with safe_open(save_dir / "model-00002-of-00002.safetensors", framework="pt", device="cpu") as handle:
        keys += handle.keys()
    assert {"mtp.fc.weight"} <= set(keys)

    with open(save_dir / "model.safetensors.index.json", "r", encoding="utf-8") as handle:
        index_data = json.load(handle)
    assert index_data["weight_map"]["mtp.fc.weight"] == "model-00001-of-00002.safetensors"


def _write_index(path, weight_map):
    with open(path / "model.safetensors.index.json", "w", encoding="utf-8") as handle:
        json.dump({"weight_map": weight_map}, handle)


@pytest.mark.parametrize("failure", ["missing-shard", "unreadable-shard", "missing-tensor"])
def test_merge_prefixed_tensors_rejects_incomplete_declared_tensors(tmp_path, failure):
    save_file({"mtp.a": torch.ones(2)}, str(tmp_path / "first.safetensors"))
    if failure == "unreadable-shard":
        (tmp_path / "second.safetensors").write_bytes(b"truncated")
    elif failure == "missing-tensor":
        save_file({"model.weight": torch.ones(2)}, str(tmp_path / "second.safetensors"))
    _write_index(tmp_path, {"mtp.a": "first.safetensors", "mtp.b": "second.safetensors"})
    state_dict = {}

    with pytest.raises(ValueError, match=r"missing from or unreadable in \['second.safetensors'\], e.g. \['mtp.b'\]"):
        _merge_selected_tensors_into_state_dict(["mtp"], [], [], str(tmp_path), state_dict)
    assert state_dict == {}


@pytest.mark.parametrize("selector_kind", ["suffix", "exact"])
@pytest.mark.parametrize("failure", ["missing-shard", "unreadable-shard", "missing-tensor"])
def test_merge_suffix_and_exact_selectors_reject_incomplete_declared_tensors(
    tmp_path, selector_kind, failure
):
    present_tensor = (
        "model.layers.0.ffn.gate.bias_vl"
        if selector_kind == "suffix"
        else "image_start"
    )
    missing_tensor = (
        "model.layers.1.ffn.gate.bias_vl"
        if selector_kind == "suffix"
        else "image_end"
    )
    save_file({present_tensor: torch.ones(2)}, str(tmp_path / "first.safetensors"))
    if failure == "unreadable-shard":
        (tmp_path / "second.safetensors").write_bytes(b"truncated")
    elif failure == "missing-tensor":
        save_file({"model.weight": torch.ones(2)}, str(tmp_path / "second.safetensors"))
    _write_index(
        tmp_path,
        {
            present_tensor: "first.safetensors",
            missing_tensor: "second.safetensors",
        },
    )
    suffixes = [".ffn.gate.bias_vl"] if selector_kind == "suffix" else []
    tensor_names = ["image_start", "image_end"] if selector_kind == "exact" else []

    with pytest.raises(
        ValueError,
        match=r"missing from or unreadable in \['second.safetensors'\], e\.g\.",
    ):
        _merge_selected_tensors_into_state_dict(
            [], suffixes, tensor_names, str(tmp_path), {}
        )


def test_merge_prefixed_tensors_keeps_undeclared_prefix_optional(tmp_path):
    save_file({"model.weight": torch.ones(2)}, str(tmp_path / "first.safetensors"))
    _write_index(tmp_path, {"model.weight": "first.safetensors", "model.bias": "absent.safetensors"})
    state_dict = {}

    _merge_selected_tensors_into_state_dict(["mtp"], [], [], str(tmp_path), state_dict)
    assert state_dict == {}


def test_merge_prefixed_tensors_checks_whole_dotted_prefixes(tmp_path):
    save_file({"model.layers.61.a": torch.ones(2)}, str(tmp_path / "first.safetensors"))
    _write_index(
        tmp_path,
        {
            "model.layers.61.a": "first.safetensors",
            "model.layers.61.b": "second.safetensors",
            "model.layers.610.c": "second.safetensors",
        },
    )

    with pytest.raises(ValueError, match=r"1 tensors .* e\.g\. \['model\.layers\.61\.b'\]"):
        _merge_selected_tensors_into_state_dict(["model.layers.61"], [], [], str(tmp_path), {})


def test_merge_prefixed_tensors_without_a_readable_index_scans_shards(tmp_path):
    save_file({"mtp.a": torch.ones(2)}, str(tmp_path / "first.safetensors"))
    (tmp_path / "model.safetensors.index.json").write_text("{", encoding="utf-8")
    state_dict = {}

    _merge_selected_tensors_into_state_dict(["mtp"], [], [], str(tmp_path), state_dict)
    assert list(state_dict) == ["mtp.a"]


@pytest.mark.parametrize("failure", ["missing-shard", "unreadable-shard", "missing-tensor"])
def test_save_quantized_preserves_checkpoint_when_declared_tensor_is_unavailable(tmp_path, failure):
    source_dir = tmp_path / "source"
    save_dir = tmp_path / "saved"
    source_dir.mkdir()
    save_file({"mtp.a": torch.ones(4)}, str(source_dir / "aux.safetensors"))
    _write_index(source_dir, {"mtp.a": "aux.safetensors"})

    writer = _build_writer_with_out_of_model_file(str(source_dir), [{"prefixes": ["mtp"]}])
    writer.model = LlamaForCausalLM(
        LlamaConfig(
            vocab_size=32,
            hidden_size=8,
            intermediate_size=16,
            num_hidden_layers=1,
            num_attention_heads=2,
            num_key_value_heads=1,
        )
    )
    writer.checkpoint_source = None

    # The first save shards the model and cleans up obsolete shard names on
    # every later save through the real Hugging Face save_pretrained() call.
    writer.save_quantized(str(save_dir), max_shard_size=512)
    original_shards = sorted(path.name for path in save_dir.glob("model-*.safetensors"))
    assert len(original_shards) > 1

    original_files = {path.name: path.read_bytes() for path in save_dir.iterdir()}
    writer.quant_log = [{}]
    if failure == "missing-shard":
        (source_dir / "aux.safetensors").unlink()
    elif failure == "unreadable-shard":
        (source_dir / "aux.safetensors").write_bytes(b"truncated")
    else:
        save_file({"model.weight": torch.ones(4)}, str(source_dir / "aux.safetensors"))

    with pytest.raises(ValueError, match=r"mtp\.a"):
        writer.save_quantized(str(save_dir), max_shard_size=512)

    assert {path.name: path.read_bytes() for path in save_dir.iterdir()} == original_files
    new_save_dir = tmp_path / "new-save"
    with pytest.raises(ValueError, match=r"mtp\.a"):
        writer.save_quantized(str(new_save_dir), max_shard_size=512)
    assert not new_save_dir.exists()

    save_file({"mtp.a": torch.ones(4)}, str(source_dir / "aux.safetensors"))
    writer.save_quantized(str(save_dir), max_shard_size=512)
    index = json.loads((save_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))
    with safe_open(save_dir / index["weight_map"]["mtp.a"], framework="pt", device="cpu") as handle:
        torch.testing.assert_close(handle.get_tensor("mtp.a"), torch.ones(4))


def test_save_quantized_retains_auxiliary_tensors_when_overwriting_source(tmp_path):
    source_dir = tmp_path / "source"
    save_dir = tmp_path / "saved"
    source_dir.mkdir()
    auxiliary_tensor = torch.arange(4, dtype=torch.float32)
    save_file({"mtp.a": auxiliary_tensor}, str(source_dir / "aux.safetensors"))
    _write_index(source_dir, {"mtp.a": "aux.safetensors"})
    writer = _build_writer_with_out_of_model_file(str(source_dir), [{"prefixes": ["mtp"]}])
    writer.model = LlamaForCausalLM(
        LlamaConfig(
            vocab_size=32,
            hidden_size=8,
            intermediate_size=16,
            num_hidden_layers=1,
            num_attention_heads=2,
            num_key_value_heads=1,
        )
    )
    writer.checkpoint_source = None
    writer.save_quantized(str(save_dir), max_shard_size=512)
    assert len(list(save_dir.glob("model-*.safetensors"))) > 1

    writer.model_local_path = str(save_dir)
    writer.save_quantized(str(save_dir), max_shard_size=512)

    expected_tensors = {**writer.model.state_dict(), "mtp.a": auxiliary_tensor}
    index = json.loads((save_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))
    assert set(index["weight_map"]) == set(expected_tensors)
    for filename in set(index["weight_map"].values()):
        with safe_open(save_dir / filename, framework="pt", device="cpu") as handle:
            for name in handle.keys():
                torch.testing.assert_close(handle.get_tensor(name), expected_tensors[name], rtol=0, atol=0)


def test_copy_existing_file(tmp_path, monkeypatch):
    original_dir = tmp_path / "original"
    original_dir.mkdir()

    mtp_file = original_dir / "mtp.safetensors"
    save_file({"mtp.linear.weight": torch.ones(1)}, str(mtp_file))

    writer = _build_writer_with_out_of_model_file(
        str(original_dir), out_of_model_tensor_files=[{"files": ["mtp.safetensors"]}]
    )
    state_dict_data = {"model.weight": _tensor_source("model.weight", torch.zeros(1))}

    _patch_basic_env(monkeypatch, state_dict_data)
    _patch_streaming(monkeypatch)

    save_dir = tmp_path / "save"
    writer.save_quantized(save_dir=str(save_dir))

    with safe_open(save_dir / "mtp.safetensors", framework="pt", device="cpu") as handle:
        mtp_keys = set(handle.keys())
    assert mtp_keys == {"mtp.linear.weight"}

    with safe_open(save_dir / "model.safetensors", framework="pt", device="cpu") as handle:
        mtp_keys = set(handle.keys())
    assert mtp_keys == {"model.weight"}


def test_copy_file_rejects_symlink_escaping_checkpoint(tmp_path, monkeypatch):
    original_dir = tmp_path / "original"
    original_dir.mkdir()
    outside_file = tmp_path / "outside.safetensors"
    save_file({"outside.weight": torch.ones(1)}, str(outside_file))
    os.symlink(outside_file, original_dir / "mtp.safetensors")

    writer = _build_writer_with_out_of_model_file(
        str(original_dir), out_of_model_tensor_files=[{"files": ["mtp.safetensors"]}]
    )
    _patch_basic_env(monkeypatch, {"model.weight": _tensor_source("model.weight", torch.zeros(1))})
    _patch_streaming(monkeypatch)

    save_dir = tmp_path / "save"
    with pytest.raises(CheckpointPathError, match="resolves outside the checkpoint tree"):
        writer.save_quantized(save_dir=str(save_dir))

    assert not (save_dir / "mtp.safetensors").exists()


def test_copy_file_follows_hf_cache_snapshot_symlink(tmp_path, monkeypatch):
    repo_dir = tmp_path / "hub" / "models--org--repo"
    blob = repo_dir / "blobs" / "0123abcd"
    snapshot = repo_dir / "snapshots" / "rev"
    blob.parent.mkdir(parents=True)
    snapshot.mkdir(parents=True)
    save_file({"mtp.linear.weight": torch.full((2,), 3.0)}, str(blob))
    os.symlink(os.path.join("..", "..", "blobs", "0123abcd"), snapshot / "mtp.safetensors")

    writer = _build_writer_with_out_of_model_file(
        str(snapshot), out_of_model_tensor_files=[{"files": ["mtp.safetensors"]}]
    )
    _patch_basic_env(monkeypatch, {"model.weight": _tensor_source("model.weight", torch.zeros(1))})
    _patch_streaming(monkeypatch)

    save_dir = tmp_path / "save"
    writer.save_quantized(save_dir=str(save_dir))

    copied = save_dir / "mtp.safetensors"
    assert copied.is_file() and not copied.is_symlink()
    with safe_open(copied, framework="pt", device="cpu") as handle:
        torch.testing.assert_close(handle.get_tensor("mtp.linear.weight"), torch.full((2,), 3.0))


def test_copy_existing_file_with_glm4_moe(tmp_path, monkeypatch):
    original_dir = tmp_path / "original"
    original_dir.mkdir()
    _write_real_glm4_moe_config(str(original_dir))

    mtp_file = original_dir / "mtp.safetensors"
    save_file({"mtp.linear.weight": torch.ones(1)}, str(mtp_file))

    writer = _build_writer_from_real_glm4_moe_config(str(original_dir))
    state_dict_data = {"model.weight": _tensor_source("model.weight", torch.zeros(1))}

    _patch_basic_env(monkeypatch, state_dict_data)
    _patch_streaming(monkeypatch)

    save_dir = tmp_path / "save"
    writer.save_quantized(save_dir=str(save_dir))

    with safe_open(save_dir / "mtp.safetensors", framework="pt", device="cpu") as handle:
        mtp_keys = set(handle.keys())
    assert mtp_keys == {"mtp.linear.weight"}

    with open(save_dir / "config.json", "r", encoding="utf-8") as handle:
        saved_config = json.load(handle)
    assert saved_config["model_type"] == "glm4_moe"


def _test_copy_existing_file(tmp_path, monkeypatch, model_type):
    original_dir = tmp_path / "original"
    original_dir.mkdir()

    out_of_model_tensors = None
    if model_type == "qwen3_5":
        _write_real_qwen3_5_config(str(original_dir))
        from gptqmodel.models.auto import Qwen3_5QModel
        out_of_model_tensors = Qwen3_5QModel.out_of_model_tensors
    elif model_type == "qwen3_5_text":
        _write_real_qwen3_5_text_config(str(original_dir))
        from gptqmodel.models.auto import Qwen3_5TextQModel
        out_of_model_tensors = Qwen3_5TextQModel.out_of_model_tensors
    elif model_type == "qwen3_5_moe":
        _write_real_qwen3_5_moe_config(str(original_dir))
        from gptqmodel.models.auto import Qwen3_5_MoeQModel
        out_of_model_tensors = Qwen3_5_MoeQModel.out_of_model_tensors
    elif model_type == "qwen3_5_moe_text":
        _write_real_qwen3_5_moe_text_config(str(original_dir))
        from gptqmodel.models.auto import Qwen3_5_MoeTextQModel
        out_of_model_tensors = Qwen3_5_MoeTextQModel.out_of_model_tensors
    else:
        raise ValueError(f"Unkown model_type: {model_type}")

    mtp_file = original_dir / "mtp.safetensors"
    save_file({"mtp.linear.weight": torch.ones(1)}, str(mtp_file))

    from gptqmodel.models.auto import Qwen3_5TextQModel

    writer = _build_writer_from_real_model_config(
        str(original_dir),
        expected_out_of_model_tensors=out_of_model_tensors,
        monkeypatch=monkeypatch,
    )
    state_dict_data = {"model.weight": _tensor_source("model.weight", torch.zeros(1))}

    _patch_basic_env(monkeypatch, state_dict_data)
    _patch_streaming(monkeypatch)

    save_dir = tmp_path / "save"
    writer.save_quantized(save_dir=str(save_dir))

    assert not (save_dir / "mtp.safetensors").exists()

    with safe_open(save_dir / "model.safetensors", framework="pt", device="cpu") as handle:
        keys = set(handle.keys())
    assert {"mtp.linear.weight"} <= keys

    with open(save_dir / "config.json", "r", encoding="utf-8") as handle:
        saved_config = json.load(handle)
    assert saved_config["model_type"] == model_type


def test_copy_existing_file_with_qwen3_5(tmp_path, monkeypatch):
    _test_copy_existing_file(tmp_path, monkeypatch, "qwen3_5")

def test_copy_existing_file_with_qwen3_5_text(tmp_path, monkeypatch):
    _test_copy_existing_file(tmp_path, monkeypatch, "qwen3_5_text")

def test_merge_prefixed_tensors_with_qwen3_5_moe(tmp_path, monkeypatch):
    _test_copy_existing_file(tmp_path, monkeypatch, "qwen3_5_moe")

def test_merge_prefixed_tensors_with_qwen3_5_moe_text(tmp_path, monkeypatch):
    _test_copy_existing_file(tmp_path, monkeypatch, "qwen3_5_moe_text")
