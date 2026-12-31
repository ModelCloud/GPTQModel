# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""ERNIE 4.5 packed text decoders and independent paged inference."""

import pytest
import torch

from gptqmodel import SaveConfig, ShardConfig
from tests.test_standalone_llama import convert_sharded
from tests.test_standalone_mixtral import check_packed_moe


@pytest.fixture(scope="module", params=["ernie4_5", "ernie4_5_moe"])
def ernie_source(request, tmp_path_factory):
    from gptqmodel.models.local import local_model_loader
    from gptqmodel.models.ports.native.auto import NativeConfig
    from tests.test_llama_local_port import save_tokenizer

    family = request.param
    settings = {
        "vocab_size": 96, "hidden_size": 64, "intermediate_size": 96, "num_hidden_layers": 3,
        "num_attention_heads": 4, "num_key_value_heads": 2, "use_bias": True, "tie_word_embeddings": True,
        "max_position_embeddings": 128, "rope_theta": 500000.0, "pad_token_id": 0, "bos_token_id": 1, "eos_token_id": 2,
    }
    if family == "ernie4_5_moe":
        settings.update(
            moe_intermediate_size=32, moe_k=2, moe_num_experts=4, moe_num_shared_experts=2,
            moe_layer_start_index=0, moe_layer_end_index=2, moe_layer_interval=2,
        )
    else:
        # ERNIE's dense query width can exceed the residual width.
        settings["head_dim"] = 32
    torch.manual_seed(514)
    model = local_model_loader(family).build(NativeConfig.build(family, **settings)).half().eval()
    with torch.no_grad():
        for name, value in model.named_parameters():
            if name.endswith(".bias"):
                value.uniform_(-0.05, 0.05)
        if family == "ernie4_5_moe":
            for index in (0, 2):
                router = model.model.layers[index].mlp.router.float()
                router.moe_statics.e_score_correction_bias.copy_(torch.tensor([[0.03, 0.01, -0.02, -0.01]]))
    source = tmp_path_factory.mktemp(family) / "source"
    model.save(source, config=SaveConfig(shard=ShardConfig(layout="flat", max_shard_size="40KB")), save_original_format=False)
    save_tokenizer(source)
    return family, source


@pytest.fixture(scope="module", params=["convert", "convert_gptq_v2"])
def ernie_packed(request, ernie_source):
    family, source = ernie_source
    mode = request.param
    count = 3 * 7
    if family == "ernie4_5_moe":
        count += 2 * 4 * 3
    elif mode == "convert_gptq_v2":
        mode = "calibrate_gptq_v2"
    packed = convert_sharded(source, source.parent / mode, mode)
    return packed, count


@pytest.mark.parametrize(
    "device",
    ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required"))],
)
def test_ernie_packed_logits_and_interleaved_generation(ernie_packed, device, tmp_path):
    path, count = ernie_packed
    check_packed_moe(path, tmp_path, device, count)


@pytest.mark.parametrize("ernie_source", ["ernie4_5_moe"], indirect=True)
def test_released_router_names_and_draft_payload(ernie_source, tmp_path):
    from datashoal import SafeTensors

    from gptqmodel_torch import load_checkpoint
    from gptqmodel_torch.checkpoint import checkpoint_tensors, quantize_checkpoint

    _, source = ernie_source
    legacy = tmp_path / "legacy"
    legacy.mkdir()
    (legacy / "config.json").write_bytes((source / "config.json").read_bytes())
    tensors = {}
    for name, tensor in checkpoint_tensors(source):
        name = name.replace(".mlp.router.", ".mlp.gate.")
        tensors[name.replace(".mlp.gate.moe_statics.", ".mlp.moe_statics.")] = tensor
    draft = "model.mtp_linear_proj.0.weight"
    tensors[draft] = torch.full((64, 128), 0.25, dtype=torch.float16)
    SafeTensors.save(legacy / "model.safetensors", tensors)
    packed = quantize_checkpoint(legacy, tmp_path / "packed", group_size=32)
    saved = dict(checkpoint_tensors(packed))
    torch.testing.assert_close(saved[draft], tensors[draft], atol=0, rtol=0)
    model = load_checkpoint(packed)
    for layer in (0, 2):
        prefix = f"model.layers.{layer}.mlp."
        router = model.model.layers[layer].mlp.router
        assert router.weight.dtype == router.moe_statics.e_score_correction_bias.dtype == torch.float32
        torch.testing.assert_close(router.weight, tensors[prefix + "gate.weight"], atol=0, rtol=0)
        torch.testing.assert_close(
            router.moe_statics.e_score_correction_bias, tensors[prefix + "moe_statics.e_score_correction_bias"],
            atol=0, rtol=0,
        )
