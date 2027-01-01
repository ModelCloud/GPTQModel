# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import hashlib
import json

import pytest
import torch

from gptqmodel import SaveConfig, ShardConfig
from tests.test_standalone_llama import compare_decoding, convert_sharded


@pytest.fixture(scope="module", params=["convert", "calibrate_gptq_v2"], ids=["awq", "calibrated_gptq"])
def packed(request, tmp_path_factory):
    from tokenizers import Tokenizer, models

    from gptqmodel.models.ports.decoder_variants.configuration import YoutuConfig
    from gptqmodel.models.ports.decoder_variants.modeling import YoutuForCausalLM
    from gptqmodel.models.ports.runtime import TokenizersBackend

    root = tmp_path_factory.mktemp("youtu")
    config = YoutuConfig(
        vocab_size=96,
        hidden_size=64,
        intermediate_size=96,
        num_hidden_layers=2,
        num_attention_heads=4,
        q_lora_rank=32,
        kv_lora_rank=32,
        qk_nope_head_dim=8,
        qk_rope_head_dim=8,
        v_head_dim=8,
        rope_parameters={"rope_type": "default", "rope_theta": 1_600_000},
        rope_interleave=True,
        bos_token_id=1,
        eos_token_id=2,
    )
    torch.manual_seed(391)
    model = YoutuForCausalLM(config).half().eval()
    model.save(root / "dense", config=SaveConfig(shard=ShardConfig(layout="flat", max_shard_size="32KB")))
    TokenizersBackend(
        tokenizer_object=Tokenizer(models.WordLevel({str(i): i for i in range(96)}, unk_token="0")),
        unk_token="0",
        pad_token="0",
        bos_token="1",
        eos_token="2",
    ).save(root / "dense")
    return convert_sharded(root / "dense", root / "packed", request.param), request.param


@pytest.mark.parametrize(
    "device",
    ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required"))],
)
def test_youtu_sharded_checkpoint_cache_and_dispatch(packed, device, tmp_path):
    checkpoint, conversion = packed
    # Calibrated GPTQ-v2 reconstruction error is device-independent, so the
    # relaxed bound applies to CPU as well as CUDA.
    atol = 5e-3 if conversion == "calibrate_gptq_v2" else 1e-3
    compare_decoding(checkpoint, tmp_path, device, atol=atol, rtol=3e-3)


def test_youtu_release_tensor_shapes():
    from gptqmodel_torch.checkpoint import _source_shapes, checkpoint_tied_keys
    from gptqmodel_torch.deepseek import StandaloneYoutu

    # tencent/Youtu-LLM-2B at d69af0fc88814aafe7528eda55b63283c7790931.
    config = {
        "model_type": "youtu",
        "architectures": ["YoutuForCausalLM"],
        "hidden_size": 2048,
        "intermediate_size": 6144,
        "vocab_size": 128256,
        "num_hidden_layers": 32,
        "num_attention_heads": 16,
        "quantization_config": {
            "quant_method": "awq", "bits": 4, "group_size": 32, "zero_point": True, "version": "gemm",
        },
    }
    with torch.device("meta"):
        model = StandaloneYoutu(config)
    shapes, _ = _source_shapes(model)
    assert checkpoint_tied_keys(model) == ("model.embed_tokens.weight", "lm_head.weight")
    del shapes["lm_head.weight"]
    assert len(shapes) == 386
    inventory = json.dumps(sorted(shapes.items()), separators=(",", ":")).encode()
    assert hashlib.sha256(inventory).hexdigest() == "2de99799e8c7a0c22e12119064b711a954dfbbbf7f41316f05b956bc97423ece"
