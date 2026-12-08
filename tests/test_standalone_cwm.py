# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
import json

import pytest
import torch

from tests.test_standalone_llama import compare_decoding, convert_sharded


@pytest.fixture(scope="module", params=["default", "explicit"])
def packed(tmp_path_factory, request):
    from transformers import CwmConfig, CwmForCausalLM

    from tests.test_llama_local_port import save_tokenizer

    root = tmp_path_factory.mktemp("cwm")
    dense = root / "dense"
    explicit = request.param == "explicit"
    config = CwmConfig(
        vocab_size=96,
        hidden_size=64,
        intermediate_size=96,
        num_hidden_layers=5,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        sliding_window=3,
        mlp_bias=explicit,
        tie_word_embeddings=explicit,
        layer_types=["sliding_attention", "full_attention", "full_attention", "sliding_attention", "full_attention"]
        if explicit
        else None,
        rope_parameters={"rope_type": "default", "rope_theta": 8000} if explicit else None,
        pad_token_id=0,
        bos_token_id=1,
        eos_token_id=2,
    )
    with torch.random.fork_rng(), torch.no_grad():
        torch.manual_seed(123)
        model = CwmForCausalLM(config).half().eval()
        for name, parameter in model.named_parameters():
            if name.endswith(".bias"):
                parameter.uniform_(-0.03, 0.03)
            elif "norm.weight" in name:
                parameter.uniform_(0.6, 1.4)
        model.save_pretrained(dense, max_shard_size="24KB")
    if not explicit:
        path = dense / "config.json"
        raw = json.loads(path.read_text())
        for key in ("rope_parameters", "layer_types"):
            raw.pop(key, None)
        path.write_text(json.dumps(raw))
    save_tokenizer(dense)
    return convert_sharded(dense, root / "packed", "calibrate_gptq_v2" if explicit else "convert")


@pytest.mark.parametrize(
    "device",
    ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable"))],
)
def test_cwm_packed_logits_and_interleaved_greedy(packed, device, tmp_path):
    compare_decoding(packed, tmp_path, device)


def test_cwm_layer_cache_retention(packed):
    from gptqmodel_torch import load_checkpoint

    model = load_checkpoint(packed, device="cpu")
    raw = json.loads((packed / "config.json").read_text())
    if raw.get("layer_types") is None:
        expected = [None, 3, 3, 3, None]
        assert model.rope["type"] == "llama3"
        assert model.rope["theta"] == 1000000.0
    else:
        expected = [3, None, None, 3, None]
    assert list(model.layer_windows) == expected
    ids = torch.arange(11)[None]
    with torch.inference_mode():
        cache = model(ids, use_cache=True).cache
    for index, window in enumerate(expected):
        keys, values = cache.layers[index]
        assert keys.size(2) == values.size(2) == (ids.size(1) if window is None else window - 1)
