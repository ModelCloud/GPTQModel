# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch
from safetensors.torch import load_file

from tests.test_standalone_llama import _worker, assert_greedy_decoding, convert_sharded


@pytest.fixture(scope="module", params=["mamba", "falcon_mamba", "mamba2"])
def packed_mamba(request, tmp_path_factory):
    from tokenizers import Tokenizer, models
    from transformers import AutoConfig, AutoModelForCausalLM, PreTrainedTokenizerFast

    folder = tmp_path_factory.mktemp(request.param)
    parameters = {
        "vocab_size": 96,
        "hidden_size": 64,
        "state_size": 8,
        "num_hidden_layers": 2,
        "time_step_rank": 8,
        "expand": 2,
        "use_bias": True,
        "bos_token_id": 1,
        "eos_token_id": 2,
        "pad_token_id": 0,
        "tie_word_embeddings": request.param == "falcon_mamba",
    }
    torch.manual_seed(850)
    if request.param == "mamba2":
        from gptqmodel import SaveConfig, ShardConfig
        from gptqmodel.models.ports.mamba_ssm import Mamba2Config, Mamba2ForCausalLM

        config = Mamba2Config(
            **parameters, num_heads=8, head_dim=16, n_groups=2, chunk_size=4, time_step_limit=(0.01, 0.25)
        )
        model = Mamba2ForCausalLM(config)
    else:
        config = AutoConfig.for_model(request.param, **parameters)
        model = AutoModelForCausalLM.from_config(config)
    if request.param == "mamba2":
        model.half().save(folder / "dense", config=SaveConfig(shard=ShardConfig(max_shard_size="32KB")))
    else:
        model.half().save_pretrained(folder / "dense", max_shard_size="32KB")
    PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(models.WordLevel({str(i): i for i in range(96)}, unk_token="0")),
        unk_token="0",
        pad_token="0",
        bos_token="1",
        eos_token="2",
    ).save_pretrained(folder / "dense")
    if request.param == "mamba2":
        return convert_sharded(folder / "dense", folder / "packed", "convert")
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
    reference = load_file(oracle.with_suffix(".safetensors"))
    logits = reference["logits"]
    outputs = load_file(actual.with_suffix(".safetensors"))
    # The CUDA AWQ reference accumulates with its own FP32 reduction.
    # Chunked inference also changes the GEMM and convolution shapes.
    atol = 2e-3 if device.startswith("cuda") else 1e-3
    for name, result in outputs.items():
        torch.testing.assert_close(result, logits, atol=atol, rtol=2e-3)
        if name in reference:
            torch.testing.assert_close(result, reference[name], atol=atol, rtol=2e-3)
    assert_greedy_decoding(actual, oracle, atol=atol, rtol=2e-3)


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


def test_mamba2_chunk_scan_matches_recurrent_equations():
    from gptqmodel_torch.mamba2_ops import selective_scan

    rng = torch.Generator().manual_seed(31)
    heads, dim, groups, states = 4, 3, 2, 2
    x = torch.randn(2, 11, heads * dim, generator=rng)
    b, c = torch.randn(2, 2, 11, groups * states, generator=rng).unbind()
    dt = torch.randn(2, 11, heads, generator=rng)
    bias, a_log, direct = torch.randn(3, heads, generator=rng).unbind()
    initial = torch.randn(2, heads, dim, states, generator=rng)
    state = initial.double()
    logits = []
    group_ids = torch.arange(heads) // (heads // groups)
    for t in range(x.size(1)):
        delta = torch.nn.functional.softplus(dt[:, t].double() + bias.double()).clamp(0.03, 0.7)
        signal = x[:, t].double().reshape(2, heads, dim)
        B = b[:, t].reshape(2, groups, states)[:, group_ids].double()
        C = c[:, t].reshape(2, groups, states)[:, group_ids].double()
        decay = torch.exp(-delta * a_log.double().exp())
        state = state * decay[..., None, None] + signal[..., None] * (delta[..., None] * B).unsqueeze(-2)
        logits.append((state * C.unsqueeze(-2)).sum(-1) + direct[:, None].double() * signal)
    previous = initial
    pieces = []
    for group in (slice(0, 6), slice(6, 7), slice(7, 11)):
        y, previous = selective_scan(
            x[:, group],
            b[:, group],
            c[:, group],
            dt[:, group],
            bias,
            a_log,
            direct,
            heads,
            dim,
            groups,
            (0.03, 0.7),
            4,
            previous,
        )
        pieces.append(y)
    torch.testing.assert_close(torch.cat(pieces, 1).double(), torch.stack(logits, 1), atol=2e-6, rtol=2e-6)
    torch.testing.assert_close(previous.double(), state, atol=2e-6, rtol=2e-6)
