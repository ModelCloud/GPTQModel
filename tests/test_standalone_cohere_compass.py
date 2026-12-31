# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Production and Torch-only parity for packed Cohere Compass text checkpoints."""

import json

import pytest
import torch
from safetensors.torch import load_file

from gptqmodel import SaveConfig, ShardConfig
from tests.test_standalone_llama import _worker, assert_greedy_decoding


@pytest.fixture(scope="module", params=["convert", "convert_gptq_v2", "calibrate_gptq_v2"], ids=["awq", "gptq-v2", "calibrated"])
def cohere_compass_checkpoint(request, tmp_path_factory):
    from tokenizers import Tokenizer, models

    from gptqmodel.models.ports.native.cohere_compass.configuration_cohere_compass import CohereCompassTextConfig
    from gptqmodel.models.ports.native.cohere_compass.modeling_cohere_compass import CohereCompassForCausalLM
    from gptqmodel.models.ports.runtime import TokenizersBackend

    root = tmp_path_factory.mktemp("cohere_compass")
    dense, packed = root / "dense", root / "packed"
    config = CohereCompassTextConfig(
        vocab_size=96,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=3,
        sliding_window=4,
        layer_types=["full_attention", "sliding_attention", "full_attention"],
        rope_parameters=(
            {
                "full_attention": {"rope_type": "default", "rope_theta": 3000, "mrope_section": [2, 3, 3]},
                "sliding_attention": None,
            }
            if request.param == "convert"
            else None
        ),
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=128,
        layer_norm_eps=1e-5,
        logit_scale=None if request.param == "convert" else 0.3125,
        attention_bias=True,
        tie_word_embeddings=request.param == "convert",
        bos_token_id=1,
        eos_token_id=2,
        pad_token_id=0,
    )
    with torch.random.fork_rng(), torch.no_grad():
        torch.manual_seed(27182)
        model = CohereCompassForCausalLM(config).half().eval()
        for name, parameter in model.named_parameters():
            if "norm.weight" in name:
                parameter.uniform_(0.5, 1.5)
            elif name.endswith(".bias"):
                parameter.uniform_(-0.04, 0.04)
        model.save(dense, config=SaveConfig(shard=ShardConfig(layout="flat", max_shard_size="40KB")))
    vocab = {str(i): i for i in range(config.vocab_size)}
    TokenizersBackend(
        tokenizer_object=Tokenizer(models.WordLevel(vocab, unk_token="0")),
        unk_token="0",
        pad_token="0",
        bos_token="1",
        eos_token="2",
    ).save(dense)
    _worker(request.param, dense, "cpu", packed)
    return packed


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param("cuda:0", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")),
    ],
)
def test_cohere_compass_packed_logits_and_interleaved_greedy(cohere_compass_checkpoint, device, tmp_path):
    reference, actual = tmp_path / "oracle.json", tmp_path / "torch.json"
    _worker("reference", cohere_compass_checkpoint, device, reference)
    _worker("standalone", cohere_compass_checkpoint, device, actual)
    expected = load_file(reference.with_suffix(".safetensors"))["logits"]
    outputs = load_file(actual.with_suffix(".safetensors"))
    assert set(outputs) == {"logits", "streamed"}
    for logits in outputs.values():
        torch.testing.assert_close(logits, expected, atol=1e-3, rtol=2e-3)
    assert_greedy_decoding(actual, reference)


def test_compass_multiaxis_rotary(cohere_compass_checkpoint):
    from gptqmodel import BACKEND, DtypeConfig, EagerAttn, GPTQModel, PlacementConfig
    from gptqmodel_torch import load_checkpoint

    packed = cohere_compass_checkpoint
    reference = GPTQModel.load(
        str(packed), backend=BACKEND.TORCH, placement=PlacementConfig(device="cpu"), dtypes=DtypeConfig(compute=torch.float16), attn=EagerAttn()
    ).model.eval()
    actual = load_checkpoint(packed, device="cpu", dtype=torch.float16).eval()
    ids = torch.tensor([[8, 19, 7, 13, 44, 88, 60]])
    position = torch.arange(ids.size(1))[None, :]
    axes = torch.stack((position, position * 17, position * 23))
    with torch.inference_mode():
        for positions in (axes, torch.cat([position[None], axes])):
            expected = reference(input_ids=ids, position_ids=positions).logits
            observed = actual(input_ids=ids, position_ids=positions).logits
            torch.testing.assert_close(observed, expected, atol=1e-3, rtol=2e-3)


def test_compass_missing_checkpoint_options(cohere_compass_checkpoint):
    from gptqmodel_torch.cohere_compass import StandaloneCohereCompassText

    config = json.loads((cohere_compass_checkpoint / "config.json").read_text())
    for option in ("layer_types", "logit_scale", "rope_parameters"):
        config.pop(option, None)
    with torch.device("meta"):
        model = StandaloneCohereCompassText(config)
    assert model.layer_windows == (None,) * config["num_hidden_layers"]
    assert model.rotary_parameters == {}
    assert model.logit_scale == 1.0
