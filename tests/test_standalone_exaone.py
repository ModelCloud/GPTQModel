# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
import json

import pytest
import torch

from tests.test_standalone_llama import _worker, compare_decoding
from tests.test_standalone_rwkv import write_tokenizer


_VARIANTS = ("exaone", "exaone_native", "exaone4", "exaone4_5_text")


@pytest.fixture(scope="module", params=[*_VARIANTS, *(f"calibrated-{variant}" for variant in _VARIANTS)])
def packed_checkpoint(request, tmp_path_factory):
    family = request.param.removeprefix("calibrated-")
    args = {
        "vocab_size": 96,
        "hidden_size": 64,
        "intermediate_size": 128,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "num_hidden_layers": 3,
        "bos_token_id": 1,
        "eos_token_id": 2,
    }
    if family in ("exaone", "exaone_native"):
        from gptqmodel.models.ports.exaone.configuration_exaone import ExaoneConfig
        from gptqmodel.models.ports.exaone.modeling_exaone import ExaoneForCausalLM

        config = ExaoneConfig(
            **args,
            rope_parameters={"rope_type": "yarn", "factor": 2.0},
            max_position_embeddings=64,
            mlp_bias=True,
            attention_bias=True,
        )
        cls = ExaoneForCausalLM
    else:
        from gptqmodel.models.ports.native.exaone4.configuration_exaone4 import Exaone4Config
        from gptqmodel.models.ports.native.exaone4.modeling_exaone4 import Exaone4ForCausalLM

        config = Exaone4Config(**args, sliding_window=4, sliding_window_pattern=2)
        cls = Exaone4ForCausalLM
    torch.manual_seed(37)
    if family == "exaone_native":
        from transformers import AutoConfig, AutoModelForCausalLM

        values = config.to_dict()
        values.pop("model_type")
        model = AutoModelForCausalLM.from_config(AutoConfig.for_model("exaone", **values))
    else:
        model = cls(config)
    model = model.half().eval()
    with torch.no_grad():
        for name, param in model.named_parameters():
            if "norm" in name or name.endswith(".bias") or ".ln_" in name:
                param.add_(torch.randn_like(param) * 0.035)
    source = tmp_path_factory.mktemp(family)
    model.save_pretrained(source, max_shard_size="64KB", save_original_format=family != "exaone_native")
    write_tokenizer(source)
    if family == "exaone4_5_text":
        path = source / "config.json"
        payload = json.loads(path.read_text())
        payload["model_type"] = family
        path.write_text(json.dumps(payload))
    target = source / "packed"
    conversion = "convert_gptq_v2" if family == "exaone4" else "convert"
    if request.param.startswith("calibrated-"):
        conversion = "calibrate_gptq_v2"
    _worker(conversion, source, "cpu", target)
    return target


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param("cuda:0", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")),
    ],
)
def test_standalone_exaone_production(packed_checkpoint, device, tmp_path):
    compare_decoding(packed_checkpoint, tmp_path, device)


@pytest.mark.parametrize("kind", ["default", "linear", "dynamic", "yarn", "llama3", "longrope"])
def test_exaone_rotary_tables_are_request_local(kind):
    from gptqmodel.models.ports.exaone.modeling_exaone import ExaoneRotaryEmbedding
    from gptqmodel_torch.exaone import StandaloneExaone
    from tests.test_exaone_local_port import ROPE, tiny_config

    config = tiny_config(rope_parameters=ROPE[kind])
    with torch.device("meta"):
        model = StandaloneExaone(
            {
                **config.to_dict(),
                "quantization_config": {"quant_method": "awq", "bits": 4, "zero_point": True, "group_size": -1},
            }
        )
    reference = ExaoneRotaryEmbedding(config)
    positions = torch.tensor([[0, 1, 4], [11, 12, 16]])
    cosine, sine = model.rotary_embeddings(positions, torch.float32)
    for row in range(2):
        native_cos, native_sin = reference(torch.empty(1), positions[row : row + 1])
        torch.testing.assert_close(cosine[row], native_cos)
        torch.testing.assert_close(sine[row], native_sin)
