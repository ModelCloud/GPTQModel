# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
import json
import subprocess
import sys
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

from gptqmodel_torch.checkpoint_inspection import inspect_checkpoint, read_config, resolve_config


ROOT = Path(__file__).resolve().parents[1]


def test_all_checkpoint_selections_match_current_registry_with_frameworks_blocked(tmp_path):
    from gptqmodel.models.auto import MODEL_MAP

    manifest = {name: owner.loader.config_class for name, owner in MODEL_MAP.items()}
    payload = tmp_path / "expected.json"
    payload.write_text(json.dumps(manifest))
    code = """
import json, sys
from tests.test_standalone_llama import _block_model_dependencies
_block_model_dependencies()
from gptqmodel_torch.checkpoint_inspection import resolve_config
for key, config_class in json.load(open(sys.argv[1])).items():
    result = resolve_config({"model_type":key, "text_config":{"custom_field":17}, "auto_map":{"bad":"untrusted.Code"}})
    assert result.model_type == key
    assert result.config_class == config_class
    assert result.config["text_config"]["custom_field"] == 17
"""
    subprocess.run([sys.executable, "-c", code, str(payload)], cwd=ROOT, check=True)


def test_generated_registry_stays_current():
    from scripts.generate_checkpoint_registry import render_registry

    assert (ROOT / "gptqmodel_torch/_checkpoint_registry.py").read_text() == render_registry()


def test_case_aliases_legacy_selection_and_nested_configs():
    assert resolve_config({"model_type": "REFINEDWEBMODEL"}).model_type == "refinedWebModel"
    assert resolve_config({"architectures": ["MiniCPMForCausalLM"]}).model_type == "minicpm"
    layers = ["full_attention", "sliding_attention"]
    assert resolve_config({"model_type": "mistral", "layer_types": layers}).model_type == "ministral"
    assert resolve_config({"model_type": "mistral", "layer_types": ["full_attention"]}).model_type == "mistral"
    for bad in [
        {"architectures": ["MiniCPMForCausalLM", "Unexpected"]},
        {"architectures": ["LlamaForCausalLM"]},
        {"model_type": None, "architectures": ["MiniCPMForCausalLM"]},
    ]:
        with pytest.raises(ValueError):
            resolve_config(bad)


def test_actual_nested_config_payloads_keep_model_specific_fields():
    from gptqmodel.models.auto import MODEL_MAP_CASEFOLD

    count = 0
    for path in sorted((ROOT / "tests/fixtures/ports/native_parity").glob("*.json")):
        data = json.loads(path.read_text())["config"]
        if data["model_type"].casefold() in MODEL_MAP_CASEFOLD:
            selected = resolve_config(data)
            assert selected.config == {**data, "model_type": selected.model_type}
            count += 1
    assert count > 100


@pytest.mark.parametrize("method", ["awq", "gptq"])
def test_unmigrated_family_packed_layout_preflight_without_reading_weights(tmp_path, monkeypatch, method):
    from datashoal.torch_ranges import CheckpointIndex

    # Choose a representation-only family: packed layout validation is independent of an executable decoder.
    (tmp_path / "config.json").write_text(json.dumps({"model_type": "qwen2_vl_text"}))
    metadata = {"bits": 4, "quant_method": method, "group_size": 16, "desc_act": False}
    (tmp_path / "quantize_config.json").write_text(json.dumps(metadata))
    assert read_config(src=tmp_path).config["quantization_config"] == metadata
    parts = {
        "proj.qweight": torch.zeros((32, 8) if method == "awq" else (4, 64), dtype=torch.int32),
        "proj.qzeros": torch.zeros(2, 8, dtype=torch.int32),
        "proj.scales": torch.ones(2, 64, dtype=torch.float16),
        "embedding.weight": torch.zeros(16, 32, dtype=torch.float16),
    }

    def deny(*args, **kwargs):
        pytest.fail("header inspection read tensor payload")

    monkeypatch.setattr(CheckpointIndex, "load", deny)
    path = tmp_path / "model.safetensors"
    save_file(parts, path)
    report = inspect_checkpoint(src=tmp_path)
    assert report.model_type == "qwen2_vl_text"
    assert (report.packed_projections, report.packed_parameters, report.tensors) == (1, 2048, 4)
    assert report.stored_bytes == sum(t.numel() * t.element_size() for t in parts.values())
    for changes in (
        {"proj.weight": torch.empty(64, 32)},
        {"proj.qzeros": torch.empty(2, 7, dtype=torch.int32)},
        {"proj.scales": torch.zeros(2, 64, dtype=torch.int32)},
        {"proj.qweight": torch.empty(3)},
    ):
        save_file(parts | changes, path)
        with pytest.raises(ValueError):
            inspect_checkpoint(src=tmp_path)
    del parts["proj.qzeros"]
    save_file(parts, path)
    with pytest.raises(ValueError, match="missing packed"):
        inspect_checkpoint(src=tmp_path)


def test_config_only_precedence_and_duplicate_json(tmp_path):
    config = tmp_path / "config.json"
    config.write_text('{"model_type":"mamba","quantization_config":{"bits":4}}')
    (tmp_path / "quantize_config.json").write_text('{"bits":8}')
    assert read_config(src=tmp_path).config["quantization_config"] == {"bits": 4}
    config.write_text('{"model_type":"mamba","model_type":"llama"}')
    with pytest.raises(ValueError, match="Duplicate"):
        read_config(src=tmp_path)


@pytest.mark.parametrize(
    "name",
    [
        "model.language_model.token_embedding",
        "model.token_embedding",
        "model.language_model.embed_tokens",
        "model.embed_tokens",
    ],
)
def test_sensenova_row_major_awq_embedding_inspection_accepts_canonical_and_released_names(tmp_path, name):
    width, vocab, group_size = 64, 8, 16
    config = {
        "model_type": "sensenova_loop",
        "text_config": {"hidden_size": width, "vocab_size": vocab},
        "quantization_config": {
            "quant_method": "awq",
            "bits": 4,
            "group_size": group_size,
            "zero_point": True,
            "checkpoint_format": "gemm",
            "embedding": {
                "bits": 4,
                "group_size": group_size,
                "layout": "row_major",
                "zero_point": True,
            },
        },
    }
    (tmp_path / "config.json").write_text(json.dumps(config))
    parts = {
        f"{name}.qweight": torch.zeros((vocab, width // 8), dtype=torch.int32),
        f"{name}.qzeros": torch.zeros((vocab, (width // group_size + 7) // 8), dtype=torch.int32),
        f"{name}.scales": torch.ones((vocab, width // group_size), dtype=torch.float16),
    }
    save_file(parts, tmp_path / "model.safetensors")

    report = inspect_checkpoint(src=tmp_path)
    assert report.model_type == "sensenova_loop"
    assert (report.packed_projections, report.packed_parameters) == (1, width * vocab)

    parts[f"{name}.qzeros"] = torch.zeros((vocab, 2), dtype=torch.int32)
    save_file(parts, tmp_path / "model.safetensors")
    with pytest.raises(ValueError, match="incompatible row-major AWQ embedding header"):
        inspect_checkpoint(src=tmp_path)
