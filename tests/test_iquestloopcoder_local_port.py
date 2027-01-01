# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Local-port contracts for IQuest Loop Coder beyond the frozen fixtures."""

from __future__ import annotations

import json
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import load_file, save_file

from gptqmodel import BACKEND, DtypeConfig, GPTQModel, OffloadConfig, PlacementConfig
from gptqmodel.models.definitions.iquestloopcoder import IQuestLoopCoderQModel
from gptqmodel.models.looped_capture import LoopedLayerCaptureMixin
from gptqmodel.models.ports.iquestloopcoder import (
    IQuestLoopCoderCache,
    IQuestLoopCoderConfig,
    IQuestLoopCoderForCausalLM,
)
from gptqmodel.quantization.config import QuantizeConfig
from gptqmodel.utils.model import get_layers_with_prefixes
from gptqmodel.weight_loader import Placement


FIXTURES = Path(__file__).parent / "fixtures" / "cleanroom" / "iquestloopcoder"


def _write_tokenizer(path: Path):
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel

    from gptqmodel.models.ports.runtime import TokenizersBackend

    backend = Tokenizer(
        WordLevel(
            {"[PAD]": 0, "[UNK]": 1, "[EOS]": 2, **{str(i): i for i in range(3, 32)}},
            unk_token="[UNK]",
        )
    )
    TokenizersBackend(
        tokenizer_object=backend, pad_token="[PAD]", unk_token="[UNK]", eos_token="[EOS]"
    ).save(dst=path)


def _tiny_model():
    raw = json.loads((FIXTURES / "dual.json").read_text())
    config = IQuestLoopCoderConfig(**raw)
    config._attn_implementation = "eager"
    model = IQuestLoopCoderForCausalLM(config).eval()
    from gptqmodel_torch.checkpoint_keys import iquestloopcoder_checkpoint_key_for_load

    weights = load_file(FIXTURES / "dual-weights.safetensors")
    model.load_state_dict({iquestloopcoder_checkpoint_key_for_load(k): v for k, v in weights.items()}, strict=True)
    return model, raw


def test_node_identity_and_embedding_replacement():
    model, _ = _tiny_model()
    embedding = model.model.token_embedding
    attn = model.model.layers[0].self_attn
    assert (embedding.node_name, embedding.node_path) == ("token_embedding", ".text.token_embedding")
    assert attn.q.node_name == "q"
    assert attn.q.node_path == ".text.layer.0.self_attn.q"
    assert attn.query_gate.node_path == ".text.layer.0.self_attn.query_gate"
    assert model.lm_head.node_path == ".text.lm_head"

    replacement = torch.nn.Embedding(model.config.vocab_size, model.config.hidden_size)
    model.set_input_embeddings(replacement)
    assert model.get_input_embeddings() is replacement
    assert (replacement.node_name, replacement.node_path) == (
        embedding.node_name,
        embedding.node_path,
    )

    original_head = model.get_output_embeddings()
    new_head = torch.nn.Linear(model.config.hidden_size, model.config.vocab_size, bias=False)
    model.set_output_embeddings(new_head)
    assert model.get_output_embeddings() is new_head
    assert (new_head.node_name, new_head.node_path) == (
        original_head.node_name,
        original_head.node_path,
    )


def _checkpoint_source(tmp_path):
    model, raw = _tiny_model()
    source = tmp_path / "source"
    source.mkdir()
    (source / "config.json").write_text(json.dumps(raw))
    save_file(load_file(FIXTURES / "dual-weights.safetensors"), source / "model.safetensors")
    _write_tokenizer(source)
    return model, source


def test_offloaded_leaf_matches_resident(tmp_path):
    model, source = _checkpoint_source(tmp_path)

    ids = load_file(FIXTURES / "inputs.safetensors")["ids"][:1]
    with torch.inference_mode():
        expected = model(ids, use_cache=False).logits

    leaf = "model.layers.0.self_attn.q"
    loaded = GPTQModel.load(
        str(source),
        backend=BACKEND.TORCH,
        placement=PlacementConfig(device="cpu", plan=Placement({"": "cpu", leaf: "disk>cpu"}, offload_dir=tmp_path / "offload")),
        dtypes=DtypeConfig(compute=torch.float32),
    )
    assert loaded.model.get_submodule(leaf).weight.is_meta
    with torch.inference_mode():
        actual = loaded.model(ids, use_cache=False).logits
    torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)


def test_lazy_loader_materialization_matches_resident(tmp_path):
    model, source = _checkpoint_source(tmp_path)
    loaded = GPTQModel.load(
        str(source),
        quantization=QuantizeConfig(
            placement=PlacementConfig(device="cpu"),
            group_size=-1,
            offload=OffloadConfig(enabled=True, path=str(tmp_path / 'offload')),
        ),
        dtypes=DtypeConfig(compute=torch.float32),
    )
    assert loaded.checkpoint_source is not None
    layer = loaded.model.model.layers[0]
    assert layer.self_attn.q.weight.device.type == "meta"
    loaded.shell_module_materialize(
        layer, torch.device("cpu"), module_path="model.layers.0"
    )
    torch.testing.assert_close(
        layer.self_attn.q.weight,
        model.model.layers[0].self_attn.q.weight,
        rtol=0,
        atol=0,
    )


def test_lm_head_failure_restores_supplied_cache():
    model, _ = _tiny_model()
    ids = load_file(FIXTURES / "inputs.safetensors")["ids"][:1]

    cache = IQuestLoopCoderCache(model.config)
    with torch.inference_mode():
        model(ids[:, :5], cache=cache, use_cache=True)
    before = cache.snapshot()
    original = model.lm_head.forward

    def fail(_hidden):
        raise RuntimeError("injected head failure")

    model.lm_head.forward = fail
    try:
        with pytest.raises(RuntimeError, match="injected head failure"):
            with torch.inference_mode():
                model(ids[:, 5:7], cache=cache, use_cache=True)
    finally:
        model.lm_head.forward = original
    after = cache.snapshot()
    assert after[4] == before[4]
    assert torch.equal(after[2][0], before[2][0])


def test_looped_capture_records_every_physical_layer_pass():
    assert issubclass(IQuestLoopCoderQModel, LoopedLayerCaptureMixin)
    model, _ = _tiny_model()
    wrapper = object.__new__(IQuestLoopCoderQModel)
    torch.nn.Module.__init__(wrapper)
    wrapper._checkpoint_source_lock = threading.RLock()
    wrapper.model = model
    wrapper.checkpoint_source = None
    wrapper.quantize_config = SimpleNamespace(placement=PlacementConfig(device=torch.device("cpu")))

    layers, layer_names = get_layers_with_prefixes(
        model, IQuestLoopCoderQModel.extract_layers_node()
    )
    cache = wrapper.build_quantization_input_cache(
        layers=layers,
        calibration_data=[{"input_ids": torch.tensor([[1, 2, 3, 4, 5, 6]])}],
        use_cache=False,
        layer_names=layer_names,
    )
    per_layer = wrapper._looped_per_layer
    assert len(layers) == 2
    assert [len(per_layer[id(layer)]["layer_inputs"]) for layer in layers] == [2, 2]
    assert cache.captured_batch_count == 2

    for layer in layers:
        bucket = per_layer[id(layer)]
        assert [kwargs["pass_index"] for kwargs in bucket["layer_input_kwargs"]] == [0, 1]
        first, later = bucket["layer_input_kwargs"]
        assert "replay_global_key_value" not in first
        global_key, global_value = later["replay_global_key_value"]
        assert global_key.shape[0] == 1
        assert global_key.shape[1] == model.config.kv_heads
        assert global_key.shape[2] == 6
        assert global_value.shape == global_key.shape
        for inputs, mask, kwargs in zip(
            bucket["layer_inputs"],
            bucket["attention_masks"],
            bucket["layer_input_kwargs"],
            strict=True,
        ):
            with torch.inference_mode():
                output = layer(inputs[0], attention_mask=mask, **kwargs)
            assert output.shape == inputs[0].shape
            assert torch.isfinite(output).all()
    wrapper.after_quantize()
