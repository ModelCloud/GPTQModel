# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
import json
import shutil

import pytest
import torch
from safetensors.torch import load_file

from gptqmodel_torch import KVCacheConfig, RadixConfig
from tests.test_standalone_llama import _worker, assert_greedy_decoding


@pytest.mark.parametrize("model_type", ["qwen3", "marin"])
def test_standalone_marin_matches_released_shape_inventory(model_type):
    from gptqmodel_torch.calibration import calibration_plan
    from gptqmodel_torch.checkpoint import _source_shapes
    from gptqmodel_torch.checkpoint_inspection import resolve_config
    from gptqmodel_torch.checkpoint_keys import native_checkpoint_key_mapping
    from gptqmodel_torch.llama import StandaloneMarin, StandaloneQwen3, decoder_class
    from tests.port_assets import read_port_json
    from tests.test_qwen3_local_port import FIXTURES, asset

    config = resolve_config(json.loads(asset("marin", "config.json"))).config
    assert config["model_type"] == "qwen3"
    config["model_type"] = model_type
    config["quantization_config"] = {"quant_method": "gptq", "checkpoint_format": "gptq_v2", "bits": 4, "group_size": 128}
    cls = decoder_class(config)
    assert cls is (StandaloneQwen3 if model_type == "qwen3" else StandaloneMarin)
    with torch.device("meta"):
        model = cls(config)
    assert model.config["model_type"] == model_type
    assert calibration_plan(model_type) is calibration_plan("qwen3")
    shapes, projections = _source_shapes(model)
    released = read_port_json(FIXTURES / "marin-headers.json")
    renames = native_checkpoint_key_mapping(shapes, released)
    assert shapes == {renames.get(name, name): tuple(item["shape"]) for name, item in released.items()}
    assert (len(shapes), len(projections)) == (707, 448)
    assert model.layer_windows == (None,) * 64
    assert model.rope["type"] == "llama3"


@pytest.fixture(scope="module", params=["full", "mixed_bias"])
def qwen3_checkpoint(request, tmp_path_factory):
    from transformers import Qwen2Tokenizer, Qwen3Config, Qwen3ForCausalLM

    root = tmp_path_factory.mktemp("qwen3-" + request.param)
    mixed = request.param == "mixed_bias"
    config = Qwen3Config(
        vocab_size=96,
        hidden_size=64,
        intermediate_size=128,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32 if mixed else 128,
        num_hidden_layers=2,
        attention_bias=mixed,
        use_sliding_window=mixed,
        sliding_window=3,
        max_window_layers=1,
        tie_word_embeddings=not mixed,
        bos_token_id=1,
        eos_token_id=2,
        pad_token_id=0,
        rms_norm_eps=1e-5,
        rope_theta=1000000.0,
    )
    torch.manual_seed(742)
    model = Qwen3ForCausalLM(config)
    with torch.no_grad():
        for layer in model.model.layers:
            layer.self_attn.q_norm.weight.uniform_(0.3, 1.7)
            layer.self_attn.k_norm.weight.uniform_(0.3, 1.7)
            if mixed:
                for name in ("q_proj", "k_proj", "v_proj", "o_proj"):
                    getattr(layer.self_attn, name).bias.uniform_(-0.1, 0.1)
    dense = root / "dense"
    model.half().save_pretrained(dense, max_shard_size="64KB")
    if not mixed:
        config_file = dense / "config.json"
        payload = json.loads(config_file.read_text())
        payload.pop("head_dim", None)
        config_file.write_text(json.dumps(payload))
    vocab = {"<pad>": 0, "<s>": 1, "</s>": 2, "<unk>": 3}
    vocab.update({chr(i + 32): i for i in range(4, config.vocab_size)})
    Qwen2Tokenizer(
        vocab=vocab, merges=[], pad_token="<pad>", bos_token="<s>", eos_token="</s>", unk_token="<unk>"
    ).save_pretrained(dense)
    _worker("convert", dense, "cpu", root / "packed")
    return root / "packed"


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param("cuda:0", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")),
    ],
)
def test_production_qwen3_matches_standalone_qk_norm_and_cached_decode(qwen3_checkpoint, device, tmp_path):
    reference, standalone = tmp_path / "reference.json", tmp_path / "standalone.json"
    _worker("reference", qwen3_checkpoint, device, reference)
    _worker("standalone", qwen3_checkpoint, device, standalone)
    expected = load_file(reference.with_suffix(".safetensors"))["logits"]
    outputs = load_file(standalone.with_suffix(".safetensors"))
    for logits in outputs.values():
        torch.testing.assert_close(logits, expected, atol=1e-3, rtol=2e-3)
    assert_greedy_decoding(standalone, reference)


def test_marin_alias_loads_packed_qwen3_with_identical_dispatch(qwen3_checkpoint, tmp_path):
    from gptqmodel_torch import load_checkpoint

    alias = shutil.copytree(qwen3_checkpoint, tmp_path / "marin")
    config_file = alias / "config.json"
    config = json.loads(config_file.read_text())
    config["model_type"] = "marin"
    config_file.write_text(json.dumps(config))
    ids = torch.tensor([[4, 5, 6, 7]])

    def probe(path):
        model = load_checkpoint(path, device="cpu", dtype=torch.float32)
        dispatcher = model.continuous_dispatch(kv=KVCacheConfig(backend="paged", tokens_per_page=2, attn="gather", radix=RadixConfig()))
        dispatcher.submit("text", ids[0].tolist(), max_new_tokens=3)
        with torch.inference_mode():
            output = model(ids, use_cache=True)
        tokens = [token for _ in range(8) for _, token, _ in dispatcher.step()]
        return output.logits, tokens

    original, original_tokens = probe(qwen3_checkpoint)
    renamed, renamed_tokens = probe(alias)
    torch.testing.assert_close(renamed, original, atol=0, rtol=0)
    assert renamed_tokens == original_tokens
