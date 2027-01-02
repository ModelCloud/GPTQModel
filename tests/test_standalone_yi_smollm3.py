# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
import json

import pytest
import torch
from safetensors.torch import load_file, save_file

from tests.test_standalone_llama import _worker, assert_greedy_decoding


@pytest.fixture(scope="module", params=["Yi", "smollm3"])
def packed(request, tmp_path_factory):
    from tokenizers import Tokenizer, models
    from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast, SmolLM3Config, SmolLM3ForCausalLM

    family = request.param
    folder = tmp_path_factory.mktemp(family)
    dense = folder / "dense"
    common = {
        "vocab_size": 96,
        "hidden_size": 64,
        "intermediate_size": 128,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "bos_token_id": 1,
        "eos_token_id": 2,
        "pad_token_id": 0,
    }
    torch.manual_seed(859)
    if family == "Yi":
        model = LlamaForCausalLM(LlamaConfig(**common, rms_norm_eps=1e-5, rope_theta=5_000_000.0))
    else:
        model = SmolLM3ForCausalLM(
            SmolLM3Config(
                **common,
                no_rope_layer_interval=2,
                use_sliding_window=True,
                sliding_window=3,
                attention_bias=True,
                mlp_bias=True,
            )
        )
    with torch.no_grad():
        for layer in model.model.layers:
            layer.input_layernorm.weight.uniform_(0.6, 1.4)
            layer.post_attention_layernorm.weight.uniform_(0.6, 1.4)
    model.half().save_pretrained(dense)
    path = dense / "config.json"
    config = json.loads(path.read_text())
    if family == "Yi":
        source = dense / "model.safetensors"
        tensors = {
            k.replace(".input_layernorm.", ".ln1.").replace(".post_attention_layernorm.", ".ln2."): v
            for k, v in load_file(source).items()
        }
        save_file(tensors, source)
        config.update(model_type="Yi", architectures=["YiForCausalLM"])
        config.pop("rms_norm_eps", None)
    else:
        config.pop("no_rope_layers", None)
        config.pop("layer_types", None)
    config.pop("rope_parameters", None)
    path.write_text(json.dumps(config))
    PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(models.WordLevel({str(i): i for i in range(96)}, unk_token="0")),
        unk_token="0",
        pad_token="0",
        bos_token="1",
        eos_token="2",
    ).save_pretrained(dense)
    _worker("convert", dense, "cpu", folder / "packed")
    if family == "Yi":
        packed_tensors = load_file(folder / "packed" / "model.safetensors")
        for i, layer in enumerate(model.model.layers):
            for name, reference in (("input_layernorm", "input_layernorm"), ("post_attn_layernorm", "post_attention_layernorm")):
                torch.testing.assert_close(
                    packed_tensors[f"model.layers.{i}.{name}.weight"], getattr(layer, reference).weight
                )
    return folder / "packed"


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param("cuda:0", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")),
    ],
)
def test_yi_smollm3_packed_parity(packed, device, tmp_path):
    oracle = tmp_path / "reference.json"
    actual = tmp_path / "standalone.json"
    _worker("reference", packed, device, oracle)
    _worker("standalone", packed, device, actual)
    logits = load_file(oracle.with_suffix(".safetensors"))["logits"]
    for result in load_file(actual.with_suffix(".safetensors")).values():
        torch.testing.assert_close(result, logits, atol=1e-3, rtol=2e-3)
    assert_greedy_decoding(actual, oracle)


def test_smollm3_explicit_schedules():
    from gptqmodel_torch.smollm3 import StandaloneSmolLM3

    config = {
        "model_type": "smollm3",
        "hidden_size": 64,
        "intermediate_size": 128,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "vocab_size": 96,
        "sliding_window": 3,
        "no_rope_layers": [0, 1],
        "layer_types": ["full_attention", "sliding_attention"],
        "quantization_config": {"bits": 4, "group_size": 32, "quant_method": "awq"},
    }
    with torch.device("meta"):
        model = StandaloneSmolLM3(config)
    assert [layer.use_rope for layer in model.model.layers] == [False, True]
    assert model.layer_windows == (None, 3)
    with pytest.raises(ValueError, match="one rotary flag"):
        StandaloneSmolLM3({**config, "no_rope_layers": [0]})
