# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from pathlib import Path

import numpy as np
import pytest
import torch

from gptqmodel import BACKEND, AWQConfig, CalibrationConfig, DtypeConfig, EagerAttn, GPTQConfig, GPTQModel, HubConfig
from gptqmodel.models.definitions.ast import ASTQModel
from gptqmodel.models.module_plan import ModulePlan
from gptqmodel.models.ports.ast.checkpoint import normalize_checkpoint_state
from gptqmodel.models.ports.ast.configuration import ASTConfig
from gptqmodel.models.ports.ast.modeling import ASTForAudioClassification
from gptqmodel.models.ports.ast.processing import ASTFeatureExtractor
from gptqmodel.weight_loader import safe_open


_TINY = {"hidden_size": 32, "num_hidden_layers": 2, "num_attention_heads": 4, "intermediate_size": 64,
             "max_length": 48, "num_mel_bins": 32, "patch_size": 8, "frequency_stride": 6, "time_stride": 8, "num_labels": 5}
_TARGETS = {"self_attn.q", "self_attn.k", "self_attn.v", "self_attn.out", "mlp.up", "mlp.down"}


def test_audioset_encoder_plan():
    config = ASTConfig.load(Path(__file__).parents[1] / "fixtures/ports/ast")
    with torch.device("meta"):
        model = ASTForAudioClassification(config)
    assert len(model.state_dict()) == 203
    assert model.embedder.position_embedding.shape == (1, 1214, 768)
    assert model.classifier.dense.weight.shape == (527, 768)
    plan = ModulePlan.from_tree(ASTQModel.module_tree)
    assert len(model.encoder.layers) == 12
    for layer in model.encoder.layers:
        owners = {key.rsplit(".", 1)[0] for key in layer.state_dict()}
        assert {key for key in owners if plan.find(key).quantize} == _TARGETS
        assert owners - _TARGETS == {"input_layernorm", "post_attention_layernorm"}
        assert ASTQModel.awq_fold_declarations(None, layer) == []


@torch.inference_mode()
def test_ast_spectrogram_and_logits_match_reference():
    reference = pytest.importorskip("transformers", minversion="5.26.0")
    with torch.random.fork_rng():
        torch.manual_seed(404)
        oracle = reference.ASTForAudioClassification(reference.ASTConfig(**_TINY, attn_implementation="eager")).eval()
        model = ASTForAudioClassification(ASTConfig(**_TINY, attn_implementation="eager")).eval()
    model.load_state_dict(normalize_checkpoint_state(oracle.state_dict()), strict=True)
    rng = np.random.default_rng(144)
    audio = [rng.normal(0, 0.05, n).astype(np.float32) for n in (1200, 14000)]
    options = {"num_mel_bins": 32, "max_length": 48}
    expected = reference.ASTFeatureExtractor(**options)(audio, sampling_rate=16000, return_tensors="pt")
    actual = ASTFeatureExtractor(**options)(audio)
    torch.testing.assert_close(actual.input_values, expected.input_values, atol=3e-4, rtol=0)
    torch.testing.assert_close(model(**expected).logits, oracle(**expected).logits, atol=2e-6, rtol=1e-5)
    with pytest.raises(ValueError, match="mono"):
        ASTFeatureExtractor()(audio[0][:32])


@pytest.mark.parametrize("method", [GPTQConfig, AWQConfig])
def test_audio_calibration_and_offline_reload(tmp_path, method):
    source = tmp_path / "nested"
    with torch.random.fork_rng():
        torch.manual_seed(42)
        dense = ASTForAudioClassification(ASTConfig(**_TINY)).eval()
    state = dense.state_dict()
    for source_name, target in (
        ("embeddings.patch_embeddings.projection.weight", "embedder.patch_embedding.weight"),
        ("encoder.layer.0.attention.attention.query.weight", "encoder.layers.0.self_attn.q.weight"),
        ("encoder.layer.1.output.dense.bias", "encoder.layers.1.mlp.down.bias"),
    ):
        state["audio_spectrogram_transformer." + source_name] = state.pop(target)
    dense.save(source, state_dict=state, save_original_format=False)
    ASTFeatureExtractor(num_mel_bins=32, max_length=48).save(source)
    direct = ASTForAudioClassification.load(source, local_files_only=True)
    torch.testing.assert_close(direct.state_dict(), dense.state_dict(), rtol=0, atol=0)
    quant = method(bits=4, group_size=16, device="cpu", fallback=None, offload_to_disk=method is GPTQConfig)
    options = {"backend": BACKEND.TORCH, "attn": EagerAttn(), "dtypes": DtypeConfig(compute=torch.bfloat16)}
    model = GPTQModel.load(tmp_path, hub=HubConfig(offline=True, subfolder="nested"), quant=quant, **options)
    rng = np.random.default_rng(88)
    rows = [dict(model.processor(rng.normal(size=n).astype(np.float32))) for n in (4800, 7200, 8400)]
    model.quantize(CalibrationConfig(dataset=rows, batch_size=1, min_length=1), backend=BACKEND.TORCH)
    dst = tmp_path / "packed"
    model.save(dst)
    with safe_open(dst / "model.safetensors", framework="pt") as file:
        assert {key for key in file.keys() if key.endswith(".qweight")} == {
            f"encoder.layers.{i}.{name}.qweight" for i in range(2) for name in _TARGETS
        }
        torch.testing.assert_close(file.get_tensor("classifier.dense.weight"), dense.classifier.dense.weight.bfloat16())
    loaded = GPTQModel.load(dst, hub=HubConfig(offline=True), device="cpu", **options)
    audio = rng.normal(size=6400).astype(np.float32)
    with torch.inference_mode():
        actual = loaded(**loaded.processor(audio)).logits
        assert actual.isfinite().all()
        torch.testing.assert_close(actual, model(**model.processor(audio)).logits, atol=0, rtol=0)
