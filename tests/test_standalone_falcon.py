# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Packed Falcon/RW projection layouts, positional encodings and generation."""

import json
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from tests.test_standalone_llama import _block_model_dependencies, compare_decoding


_LAYOUTS = [
    ("falcon", False, True, True, None, False, "convert"),
    ("falcon", True, False, True, 2, True, "convert_gptq"),
    ("falcon", True, True, True, 1, False, "convert"),
    ("RefinedWebModel", False, False, False, 1, True, "convert_gptq_v2"),
    ("refinedWebModel", False, True, True, 1, False, "convert"),
    ("RefinedWeb", True, False, True, 2, False, "convert_gptq_v2"),
    ("falcon", True, False, True, 2, True, "calibrate_gptq_v2"),
    ("RefinedWebModel", False, False, False, 1, True, "calibrate_gptq_v2"),
    ("RefinedWeb", True, False, True, 2, False, "calibrate_gptq_v2"),
]


@pytest.fixture(
    scope="module", params=_LAYOUTS,
    ids=["mqa", "gqa-alibi", "gqa-shared-norm", "rw-mha", "rw-mqa", "rw-gqa",
         "calibrated-falcon", "calibrated-rw-mha", "calibrated-rw-gqa"],
)
def packed_falcon(request, tmp_path_factory):
    from tokenizers import Tokenizer, models
    from transformers import FalconConfig, FalconForCausalLM, PreTrainedTokenizerFast

    family, grouped, mqa, parallel, norms, alibi, conversion = request.param
    folder = tmp_path_factory.mktemp("falcon")
    dense = folder / "dense"
    payload = {
        "vocab_size": 96,
        "hidden_size": 96,
        "num_hidden_layers": 2,
        "num_attention_heads": 6,
        "num_kv_heads": 2 if grouped else 6,
        "multi_query": mqa,
        "new_decoder_architecture": grouped,
        "parallel_attn": parallel,
        "num_ln_in_parallel_attn": norms,
        "alibi": alibi,
        "bias": True,
        "tie_word_embeddings": not mqa,
        "bos_token_id": 1,
        "eos_token_id": 2,
        "pad_token_id": 0,
    }
    if family == "falcon":
        payload["ffn_hidden_size"] = 160
    cfg = FalconConfig(**payload)
    with torch.random.fork_rng(), torch.no_grad():
        torch.manual_seed(42481)
        model = FalconForCausalLM(cfg).half().eval()
        for name, value in model.named_parameters():
            if name.endswith(".bias"):
                value.uniform_(-0.07, 0.07)
            if ("ln_" in name or "layernorm" in name) and name.endswith(".weight"):
                value.uniform_(0.6, 1.4)
        model.save_pretrained(dense, max_shard_size="40KB")
    if family != "falcon":
        payload.update(architectures=["RWForCausalLM"], model_type=family)
        for old, new in (
            ("n_embed", "hidden_size"),
            ("n_head", "num_attention_heads"),
            ("n_head_kv", "num_kv_heads"),
            ("n_layer", "num_hidden_layers"),
        ):
            payload[old] = payload.pop(new)
        payload.pop("new_decoder_architecture")
        payload.pop("num_ln_in_parallel_attn")
        if grouped:
            payload["parallel_attn"] = False
        (dense / "config.json").write_text(json.dumps(payload))
    PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(models.WordLevel({str(i): i for i in range(96)}, unk_token="0")),
        unk_token="0",
        bos_token="1",
        eos_token="2",
        pad_token="0",
    ).save_pretrained(dense)
    subprocess.run(
        [sys.executable, "-m", "tests.test_standalone_falcon", str(dense), str(folder / "packed"), conversion],
        cwd=Path(__file__).resolve().parents[1],
        check=True,
        timeout=120,
    )
    assert (dense / "model.safetensors.index.json").is_file()
    assert (folder / "packed" / "model.safetensors.index.json").is_file()
    if conversion == "calibrate_gptq_v2":
        quant = json.loads((folder / "packed" / "config.json").read_text())["quantization_config"]
        assert quant["true_sequential"] and quant["desc_act"]
    return folder / "packed"


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param("cuda:0", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")),
    ],
)
def test_falcon_packed_matches_production(packed_falcon, device, tmp_path):
    compare_decoding(packed_falcon, tmp_path, device)


@pytest.mark.parametrize("family", ["falcon", "RefinedWeb", "RefinedWebModel"])
def test_falcon_default_source_schema(family):
    from gptqmodel.models.ports.native.falcon.modeling_falcon import FalconForCausalLM
    from gptqmodel.models.ports.rw import FalconConfig, RWConfig
    from gptqmodel_torch.checkpoint import _source_shapes
    from gptqmodel_torch.llama import decoder_class

    settings = {"model_type": family, "quantization_config": {"quant_method": "awq", "bits": 4, "group_size": -1}}
    native = FalconConfig() if family == "falcon" else RWConfig(model_type=family)
    with torch.device("meta"):
        expected = FalconForCausalLM(native)
        model = decoder_class(settings)(settings)
    assert _source_shapes(model)[0] == {k: tuple(v.shape) for k, v in expected.state_dict().items()}


@torch.inference_mode()
def test_falcon_padding_and_cached_key_geometry(packed_falcon):
    from gptqmodel import BACKEND, GPTQModel
    from gptqmodel_torch import load_checkpoint

    model = load_checkpoint(packed_falcon, device="cpu", dtype=torch.float16)
    ref = GPTQModel.load(
        str(packed_falcon), backend=BACKEND.TORCH, device="cpu", dtype=torch.float16, attn_implementation="eager"
    ).model.eval()
    ids = torch.tensor([[0, 0, 1, 2, 3, 4, 5], [1, 2, 0, 3, 0, 4, 5]])
    mask = ids.ne(0)
    expected = ref(ids, attention_mask=mask.long(), use_cache=False).logits
    cache = None
    for start, end in ((0, 3), (3, 4), (4, 7)):
        out = model(ids[:, start:end], attention_mask=mask[:, :end], cache=cache, use_cache=True)
        visible = mask[:, start:end]
        torch.testing.assert_close(out.logits[visible], expected[:, start:end][visible], atol=1e-3, rtol=2e-3)
        cache = out.cache
    assert cache.layers[0][0].shape == (2, model.config["kv_heads"], ids.size(1), model.head_dim)


if __name__ == "__main__":
    _block_model_dependencies()
    from gptqmodel_torch import checkpoint
    from tests.test_standalone_llama import _run

    checkpoint._SHARD_BYTES = 16 * 1024
    _run(sys.argv[3], Path(sys.argv[1]), "cpu", Path(sys.argv[2]))


@pytest.mark.parametrize(
    "config",
    [
        {"model_type": "RefinedWebModel", "n_head": 8, "num_attention_heads": 4},
        {"model_type": "RefinedWebModel", "n_head": 8, "n_head_kv": 2},
        {"model_type": "RefinedWeb", "new_decoder_architecture": False},
        {"model_type": "RefinedWebModel", "num_ln_in_parallel_attn": 2},
        {"model_type": "RefinedWeb", "ffn_hidden_size": 96},
    ],
)
def test_invalid_legacy_falcon_layout(config):
    from gptqmodel_torch.falcon import StandaloneFalcon

    with pytest.raises(ValueError, match="Conflicting|requires"):
        StandaloneFalcon(config)
