# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Package-owned GenerationConfig parity and framework interoperability."""

from __future__ import annotations

import ast
from pathlib import Path

import pytest
import torch
from transformers import CompileConfig as FrameworkCompileConfig
from transformers import GenerationConfig as FrameworkGenerationConfig
from transformers import GPT2Config, GPT2LMHeadModel
from transformers.generation import GenerationMode as FrameworkGenerationMode
from transformers.generation.configuration_utils import ContinuousBatchingConfig as FrameworkContinuousBatchingConfig

from gptqmodel.models.ports.runtime import (
    CompileConfig,
    ContinuousBatchingConfig,
    GenerationConfig,
    GenerationMode,
    SynthIDTextWatermarkingConfig,
    WatermarkingConfig,
)
from gptqmodel_torch.kv_policy import BatchConfig, KVCacheConfig


def test_generation_config_is_package_owned():
    assert GenerationConfig.__module__.startswith("gptqmodel.")
    assert GenerationConfig is not FrameworkGenerationConfig
    assert CompileConfig is not FrameworkCompileConfig


def test_defaults_and_serialization_match_framework(tmp_path):
    ours = GenerationConfig()
    theirs = FrameworkGenerationConfig()

    expected = theirs.to_dict()
    expected.pop("_from_model_config", None)
    assert expected.pop("continuous_batching_config", None) is None
    assert ours.to_dict() == expected
    assert ours.to_json_string() == theirs.to_json_string()
    assert ours == GenerationConfig()

    config = GenerationConfig(
        max_new_tokens=7,
        do_sample=True,
        temperature=0.5,
        eos_token_id=[1, 2],
        compile_config=CompileConfig(mode="max-autotune"),
    )
    config.save(tmp_path)
    loaded = GenerationConfig.load(str(tmp_path))
    assert loaded.compile_config is None
    assert loaded.max_new_tokens == 7
    assert loaded.eos_token_id == [1, 2]


def test_from_model_config_and_update_match_framework():
    from gptqmodel.models.ports.runtime import ConfigBase

    # Use a package config so this exercises the package path directly.
    class _Config(ConfigBase):
        model_type = "runtime-generation-config-test"

        def __init__(self, **kwargs):
            super().__init__(**kwargs)
            self.max_length = 12
            self.do_sample = False
            self.eos_token_id = 3

    model_config = _Config()
    ours = GenerationConfig.from_model_config(model_config)
    theirs = FrameworkGenerationConfig.from_model_config(model_config)

    expected = theirs.to_dict()
    expected.pop("_from_model_config", None)
    assert expected.pop("continuous_batching_config", None) is None
    assert ours.to_dict() == expected

    unused = ours.update(max_new_tokens=4, unknown_option=True)
    assert unused == {"unknown_option": True}
    assert ours.max_new_tokens == 4

    defaults_only = GenerationConfig(max_new_tokens=9)
    defaults_only.update(defaults_only=True, max_new_tokens=2, top_k=4)
    assert defaults_only.max_new_tokens == 9
    assert defaults_only.top_k == 4


@pytest.mark.parametrize(
    ("kwargs", "expected"),
    [
        ({}, GenerationMode.GREEDY_SEARCH),
        ({"do_sample": True}, GenerationMode.SAMPLE),
        ({"num_beams": 2}, GenerationMode.BEAM_SEARCH),
        ({"num_beams": 2, "do_sample": True}, GenerationMode.BEAM_SAMPLE),
        ({"num_beams": 2, "num_beam_groups": 2}, GenerationMode.GROUP_BEAM_SEARCH),
        ({"do_sample": True, "prompt_lookup_num_tokens": 2}, GenerationMode.ASSISTED_GENERATION),
        ({"do_sample": True, "dola_layers": "low"}, GenerationMode.DOLA_GENERATION),
    ],
)
def test_generation_modes_match_framework(kwargs, expected):
    ours = GenerationConfig(**kwargs)
    theirs = FrameworkGenerationConfig(**kwargs)

    assert ours.get_generation_mode() is expected
    assert ours.get_generation_mode() == theirs.get_generation_mode()
    assert ours.get_generation_mode() == FrameworkGenerationMode(theirs.get_generation_mode().value)


def test_validation_matches_framework():
    with pytest.raises(ValueError):
        GenerationConfig(max_new_tokens=0)
    with pytest.raises(ValueError):
        GenerationConfig(cache_implementation="not-a-cache")
    with pytest.raises(ValueError):
        GenerationConfig(logits_processor=[])

    # The framework's CompileConfig remains accepted at the boundary.
    config = GenerationConfig(compile_config=FrameworkCompileConfig())
    assert isinstance(config.compile_config, FrameworkCompileConfig)
    config.validate()


def test_watermarking_configuration_round_trip(tmp_path):
    config = GenerationConfig(
        watermarking_config={
            "ngram_len": 3,
            "keys": [1, 2, 3],
            "context_history_size": 16,
        }
    )
    assert isinstance(config.watermarking_config, SynthIDTextWatermarkingConfig)

    other = GenerationConfig(watermarking_config=WatermarkingConfig(bias=1.5))
    assert isinstance(other.watermarking_config, WatermarkingConfig)

    path = tmp_path / "generation_config.json"
    config.to_json_file(path)
    loaded = GenerationConfig.load(str(tmp_path))
    assert isinstance(loaded.watermarking_config, SynthIDTextWatermarkingConfig)
    assert loaded.watermarking_config.keys == [1, 2, 3]


def test_framework_generate_accepts_package_generation_config():
    model = GPT2LMHeadModel(
        GPT2Config(
            vocab_size=32,
            n_positions=16,
            n_embd=16,
            n_layer=1,
            n_head=2,
            bos_token_id=0,
            eos_token_id=1,
            pad_token_id=0,
        )
    ).eval()
    model.generation_config = GenerationConfig(
        max_new_tokens=3,
        do_sample=False,
        pad_token_id=0,
        eos_token_id=1,
    )

    generated = model.generate(torch.tensor([[2, 3, 4]]), max_new_tokens=3)

    assert generated.shape == (1, 6)


def test_generation_runtime_does_not_import_framework_configuration_module():
    runtime = Path(__file__).parents[1] / "gptqmodel/models/ports/runtime"
    for name in ("generation.py", "generation_config.py", "generation_watermark.py"):
        tree = ast.parse((runtime / name).read_text())
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module:
                assert node.module != "transformers.generation.configuration_utils"
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name != "transformers.generation.configuration_utils"


def test_continuous_batching_config_is_package_owned_and_matches_framework():
    assert ContinuousBatchingConfig is not FrameworkContinuousBatchingConfig

    ours = ContinuousBatchingConfig()
    theirs = FrameworkContinuousBatchingConfig()
    assert ours.batching == BatchConfig(batch=2)
    assert ours.kv.tokens_per_page == 16
    for field, value in vars(ours).items():
        if field not in {"kv", "batching"}:
            assert value == getattr(theirs, field)

    assert ours.cuda_graph_booleans == (False, False)
    assert ContinuousBatchingConfig(use_cuda_graph=True).cuda_graph_booleans == (True, True)
    assert ContinuousBatchingConfig(use_cuda_graph=(False, True)).cuda_graph_booleans == (False, True)
    assert ours.fallback_max_blocks_per_request == 32

    compiled = ContinuousBatchingConfig(
        varlen_compile_config={"mode": "max-autotune"},
        decode_compile_config={"mode": "default"},
    )
    assert isinstance(compiled.varlen_compile_config, CompileConfig)
    assert isinstance(compiled.decode_compile_config, CompileConfig)
    assert compiled.varlen_compile_config.mode == "max-autotune"
    assert compiled.decode_compile_config.mode == "default"

    for name in ("max_requests_per_batch", "max_batch_tokens", "batch", "tokens_per_page", "page_size", "block_size", "max_cached_graphs", "use_default_compile_configs"):
        with pytest.raises(TypeError, match=name):
            ContinuousBatchingConfig(**{name: 64})


def test_batch_scheduler_rejects_unimplemented_kv_modes():
    from gptqmodel_torch.kv_policy import RadixConfig

    for policy in (KVCacheConfig(), KVCacheConfig(backend="paged", radix=RadixConfig()),
                   KVCacheConfig(backend="paged", attn="gather")):
        with pytest.raises(ValueError, match="native paged"):
            ContinuousBatchingConfig(kv=policy)


def test_native_provenance_is_local_and_tracks_generation_edits(tmp_path):
    from gptqmodel.models.ports.runtime import ConfigBase

    model = ConfigBase(name_or_path=tmp_path, _name_or_path="stale")
    assert model.name_or_path == str(tmp_path)
    assert not hasattr(model, "_name_or_path")
    assert {"name_or_path", "_name_or_path"}.isdisjoint(model.to_dict())

    settings = {"eos_token_id": 2, "_from_model_config": False, "hidden_size": 64}
    generated = GenerationConfig.from_model_config(settings)
    assert settings["_from_model_config"] is False
    assert generated.origin.model_defaults
    assert not hasattr(generated, "hidden_size")
    assert {"origin", "_from_model_config", "_original_object_hash"}.isdisjoint(generated.to_dict())
    generated.save(tmp_path)
    loaded = GenerationConfig.load(tmp_path)
    assert not loaded.origin.model_defaults
    assert loaded.origin.loaded_hash == hash(loaded)
    loaded.max_new_tokens = 5
    assert loaded.origin.loaded_hash != hash(loaded)

    sidecar = GenerationConfig.from_dict({"origin": {}, "model_defaults": True, "custom_setting": 4})
    assert not sidecar.origin.model_defaults
    assert sidecar.custom_setting == 4


def test_compile_device_policy_is_runtime_only():
    options = CompileConfig(compile_all_devices=True)
    assert options.compile_all_devices
    assert options.to_dict() == CompileConfig().to_dict()
    with pytest.raises(TypeError, match="compile_all_devices"):
        CompileConfig(compile_all_devices="yes")
    config = GenerationConfig.from_dict({"_mask_length": 9})
    assert "_mask_length" not in vars(config)


def test_checkpoint_commit_hash_is_not_forwarded_to_model():
    from gptqmodel.models.ports.native.llama.configuration_llama import LlamaConfig

    config, unused = LlamaConfig.from_dict({"_commit_hash": "old"}, return_unused_kwargs=True, _commit_hash="other")
    assert "_commit_hash" not in unused
    assert "_commit_hash" not in vars(config)
    assert "_commit_hash" not in config.to_dict()
