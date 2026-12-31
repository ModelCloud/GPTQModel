# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
import pytest
import torch

from gptqmodel import SaveConfig, ShardConfig
from tests.test_standalone_llama import _worker, compare_decoding
from tests.test_standalone_rwkv import write_tokenizer


@pytest.fixture(scope="module", params=[
    pytest.param((name, mode), id=f"{name}-{mode}")
    for name in ("Arcee", "Nemotron", "HyperCLOVAX", "VaultGemma", "Jais2", "NanoChat")
    for mode in ("calibrate_gptq_v2", "convert_gptq_v2" if name == "Nemotron" else "convert")
])
def packed_decoder(request, tmp_path_factory):
    from gptqmodel.models.ports.decoder_variants import configuration, modeling

    name, mode = request.param
    source = tmp_path_factory.mktemp(name)
    options = {
        "VaultGemma": {
            "sliding_window": 4,
            "head_dim": 16,
            "query_pre_attn_scalar": 7,
            "attn_logit_softcapping": 2.0,
            "final_logit_softcapping": 3.0,
        },
        "Jais2": {"layer_norm_eps": 0.00075},
        "NanoChat": {"head_dim": 16, "final_logit_softcapping": 0.125},
        "Arcee": {"attention_bias": True, "mlp_bias": True},
        "Nemotron": {"partial_rotary_factor": 0.5, "norm_eps": 1e-4},
        "HyperCLOVAX": {
            "embedding_multiplier": 1.7,
            "attention_multiplier": 0.625,
            "residual_multiplier": 0.8,
            "logits_scaling": 1.25,
        },
    }[name]
    if name == "Jais2":
        from transformers import Jais2Config, Jais2ForCausalLM

        config_class, model_class = Jais2Config, Jais2ForCausalLM
    elif name == "NanoChat":
        from gptqmodel.models.ports.nanochat import NanoChatConfig, NanoChatForCausalLM

        config_class, model_class = NanoChatConfig, NanoChatForCausalLM
    else:
        config_class = getattr(configuration, name + "Config")
        model_class = getattr(modeling, name + "ForCausalLM")
    config = config_class(
        vocab_size=96,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        bos_token_id=1,
        eos_token_id=2,
        **options,
    )
    torch.manual_seed(1887)
    model = model_class(config).half().eval()
    # Exercise checkpoint-specific scaling in norms and biases rather than initializer constants.
    with torch.no_grad():
        for key, weight in model.named_parameters():
            if "norm" in key or key.endswith(".bias"):
                weight.add_(torch.randn_like(weight) * 0.05)
    model.save(source, config=SaveConfig(shard=ShardConfig(layout="flat", max_shard_size="64KB")))
    write_tokenizer(source)
    target = source / "packed"
    _worker(mode, source, "cpu", target)
    return target, name, mode


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param("cuda:0", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")),
    ],
)
def test_decoding_matches_production(packed_decoder, device, tmp_path):
    target, name, mode = packed_decoder
    # Separate FP16 attention and norm reductions can differ after replaying
    # calibrated projections through HyperCLOVAX's post-sublayer norms.
    atol = 1.5e-3 if name == "HyperCLOVAX" and mode == "calibrate_gptq_v2" else 1e-3
    compare_decoding(target, tmp_path, device, atol=atol)


def test_jais2_defaults_match_reference_schema():
    from transformers import Jais2Config, Jais2ForCausalLM

    from gptqmodel_torch.llama import _AWQLinear, decoder_class

    config = {"model_type": "jais2", "quantization_config": {
        "quant_method": "awq", "version": "gemm", "bits": 4, "group_size": 128,
    }}
    with torch.device("meta"):
        reference = Jais2ForCausalLM(Jais2Config())
        model = decoder_class(config)(config)
    schema = {key: tensor.shape for key, tensor in model.named_parameters()}
    for name, projection in model.named_modules():
        if isinstance(projection, _AWQLinear):
            schema[name + ".weight"] = (projection.out_features, projection.in_features)
    assert schema == {key: tensor.shape for key, tensor in reference.named_parameters()}
    assert model.model.norm.eps == reference.model.norm.eps
