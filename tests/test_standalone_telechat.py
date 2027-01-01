# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import hashlib

import pytest
import torch

from gptqmodel import SaveConfig, ShardConfig
from tests.test_standalone_llama import compare_decoding, convert_sharded
from tests.test_telechat2_local_port import _assets


@pytest.fixture(scope="module", params=["convert", "calibrate_gptq_v2"], ids=["awq", "calibrated_gptq"])
def packed(request, tmp_path_factory):
    from gptqmodel.models.ports.telechat2.configuration_telechat2 import Telechat2Config
    from gptqmodel.models.ports.telechat2.modeling_telechat2 import Telechat2ForCausalLM

    root = tmp_path_factory.mktemp("telechat")
    modern = request.param == "calibrate_gptq_v2"
    config = Telechat2Config(
        vocab_size=96, hidden_size=64, n_head=4, num_key_value_heads=2, n_layer=2, ffn_hidden_size=96,
        training_seqlen=4, base_seqlen=4, embed_layernorm=modern, rope_theta=1e6 if modern else None,
        telechat_rope_precision="bfloat16" if modern else "float16",
        apply_residual_connection_post_layernorm=modern,
    )
    torch.manual_seed(213)
    source = root / "dense"
    Telechat2ForCausalLM(config).half().eval().save(source, config=SaveConfig(shard=ShardConfig(layout="flat", max_shard_size="32KB")))
    _assets(source)
    return convert_sharded(source, root / "packed", request.param)


@pytest.mark.parametrize(
    "device",
    ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required"))],
)
def test_telechat_sharded_checkpoint_cache_and_dispatch(packed, device, tmp_path):
    compare_decoding(packed, tmp_path, device, atol=1e-3, rtol=3e-3)


def test_telechat2_release_index_keys():
    from gptqmodel_torch.checkpoint import _source_shapes
    from gptqmodel_torch.telechat import StandaloneTelechat

    # Tele-AI/TeleChat2-7B-32K at e82932bf48391c89242fd7e28730c5e8a7992509.
    config = {
        "model_type": "telechat",
        "architectures": ["TeleChat2ForCausalLM"],
        "vocab_size": 131072,
        "hidden_size": 4096,
        "ffn_hidden_size": 12288,
        "n_layer": 30,
        "n_head": 32,
        "num_key_value_heads": 32,
        "base_seqlen": 32768,
        "training_seqlen": 32768,
        "rope_theta": 1e6,
        "torch_dtype": "bfloat16",
        "tie_word_embeddings": False,
        "quantization_config": {
            "quant_method": "awq", "bits": 4, "version": "gemm", "group_size": 64, "zero_point": True,
        },
    }
    with torch.device("meta"):
        model = StandaloneTelechat(config)
    shapes, _ = _source_shapes(model)
    assert len(shapes) == 303
    assert hashlib.sha256("\n".join(sorted(shapes)).encode()).hexdigest() == (
        "343a1a2a6b590b8b420b7e449217d29bf295629121f8d0f7c5c4d113737333d9"
    )
