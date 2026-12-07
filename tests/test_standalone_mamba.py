# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
import json

import pytest
import torch
from safetensors.torch import load_file

from tests.test_standalone_llama import _worker


@pytest.fixture(scope="module", params=["mamba", "falcon_mamba"])
def packed_mamba(request, tmp_path_factory):
    from tokenizers import Tokenizer, models
    from transformers import AutoConfig, AutoModelForCausalLM, PreTrainedTokenizerFast

    folder = tmp_path_factory.mktemp(request.param)
    config = AutoConfig.for_model(
        request.param,
        vocab_size=96,
        hidden_size=64,
        state_size=8,
        num_hidden_layers=2,
        time_step_rank=8,
        expand=2,
        use_bias=True,
        bos_token_id=1,
        eos_token_id=2,
        pad_token_id=0,
        tie_word_embeddings=request.param == "falcon_mamba",
    )
    torch.manual_seed(850)
    model = AutoModelForCausalLM.from_config(config)
    model.half().save_pretrained(folder / "dense")
    PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(models.WordLevel({str(i): i for i in range(96)}, unk_token="0")),
        unk_token="0",
        pad_token="0",
        bos_token="1",
        eos_token="2",
    ).save_pretrained(folder / "dense")
    _worker("convert", folder / "dense", "cpu", folder / "packed")
    return folder / "packed"


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param("cuda:0", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")),
    ],
)
def test_packed_mamba_state_matches_production(packed_mamba, device, tmp_path):
    oracle, actual = tmp_path / "reference.json", tmp_path / "standalone.json"
    _worker("reference", packed_mamba, device, oracle)
    _worker("standalone", packed_mamba, device, actual)
    logits = load_file(oracle.with_suffix(".safetensors"))["logits"]
    outputs = load_file(actual.with_suffix(".safetensors"))
    # The CUDA AWQ reference accumulates with its own FP32 reduction.
    # Chunked inference also changes the GEMM and convolution shapes.
    atol = 2e-3 if device.startswith("cuda") else 1e-3
    for result in outputs.values():
        torch.testing.assert_close(result, logits, atol=atol, rtol=2e-3)
    assert json.loads(oracle.read_text()) == json.loads(actual.read_text())


def test_mamba_rejects_unaligned_packed_state_projection():
    from gptqmodel_torch.mamba import StandaloneMamba

    config = {
        "model_type": "mamba",
        "vocab_size": 96,
        "hidden_size": 64,
        "state_size": 8,
        "num_hidden_layers": 1,
        "time_step_rank": "auto",
        "quantization_config": {"quant_method": "awq", "bits": 4, "group_size": 32},
    }
    with torch.device("meta"), pytest.raises(ValueError, match="128 x 20"):
        StandaloneMamba(config)
