# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
import pytest
import torch

from gptqmodel import SaveConfig, ShardConfig
from tests.test_standalone_falcon_h1 import compare_hybrid_checkpoint
from tests.test_standalone_llama import convert_sharded


@pytest.fixture(scope="module", params=[
    ("convert", [1]), ("convert_gptq_v2", [1]), ("convert", []), ("convert", [0, 1, 2]),
], ids=["hybrid_awq", "hybrid_gptq", "recurrent", "attention"])
def packed(request, tmp_path_factory):
    from tokenizers import Tokenizer, models

    from gptqmodel.models.ports.bamba import BambaConfig, BambaForCausalLM
    from gptqmodel.models.ports.runtime import TokenizersBackend

    mode, attention_layers = request.param
    root = tmp_path_factory.mktemp("bamba")
    cfg = BambaConfig(
        vocab_size=96,
        hidden_size=64,
        intermediate_size=96,
        num_hidden_layers=3,
        num_attention_heads=4,
        num_key_value_heads=2,
        attn_layer_indices=attention_layers,
        mamba_n_heads=8,
        mamba_d_head=16,
        mamba_n_groups=2,
        mamba_d_state=8,
        mamba_chunk_size=4,
        mamba_conv_bias=True,
        mamba_proj_bias=True,
        attention_bias=True,
        mlp_bias=True,
        time_step_limit=(0.01, 0.4),
    )
    torch.manual_seed(315)
    BambaForCausalLM(cfg).half().save(root / "dense", config=SaveConfig(shard=ShardConfig(layout="flat", max_shard_size="32KB")))
    TokenizersBackend(
        tokenizer_object=Tokenizer(models.WordLevel({str(i): i for i in range(96)}, unk_token="0")),
        unk_token="0",
        pad_token="0",
        bos_token="1",
        eos_token="2",
    ).save(root / "dense")
    return convert_sharded(root / "dense", root / "packed", mode)


@pytest.mark.parametrize(
    "device",
    ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required"))],
)
def test_bamba_hybrid_checkpoint(packed, device, tmp_path):
    compare_hybrid_checkpoint(packed, device, tmp_path)
    from safetensors.torch import load_file

    result = load_file(tmp_path / "standalone.safetensors")
    torch.testing.assert_close(result["streamed"], result["logits"], atol=1e-3, rtol=3e-3)


@pytest.mark.parametrize("family", ["bamba", "granitemoehybrid"])
def test_mixer_wire_schema_and_family_head_dimensions(family, tmp_path):
    from gptqmodel.models.ports.bamba import BambaConfig
    from gptqmodel.models.ports.native.granitemoehybrid.configuration_granitemoehybrid import GraniteMoeHybridConfig
    from gptqmodel_torch.dimensions import checkpoint_dimensions, model_dimensions
    from gptqmodel_torch.hybrid_config import bamba_config, granite_moe_hybrid_config

    cls = BambaConfig if family == "bamba" else GraniteMoeHybridConfig
    hidden_size = 256 if family == "bamba" else 512
    source = {"model_type": family, "hidden_size": hidden_size, "num_hidden_layers": 2, "mamba_n_heads": 8,
              "mamba_n_groups": 2, "mamba_d_state": 12, "intermediate_size": 768}
    cfg = cls.from_dict(source)
    assert cfg.mixer.state_channels == 24
    cfg.mamba_n_groups = 3
    cfg.mamba_n_heads = 12
    assert cfg.mixer.heads == 12 and cfg.mixer.groups == 3
    cfg = cls.from_dict(source, mixer={"state_size": 16})
    cfg.save(tmp_path)
    restored = cls.load(tmp_path)
    assert restored.mixer.state_size == 16 and restored.to_dict()["mamba_d_state"] == 16
    normalized = model_dimensions(source)
    assert checkpoint_dimensions(normalized, source=source) == source
    if family == "bamba":
        settings = bamba_config(normalized)
    else:
        settings = granite_moe_hybrid_config(normalized)
    assert settings["intermediate_size"] == 768
    assert settings["mamba_settings"]["intermediate_size"] == 2 * hidden_size
    assert settings["mamba_settings"]["head_dim"] == (64 if family == "bamba" else 128)
    assert "layers_hidden" not in settings["mamba_settings"]
