# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
import json

import pytest
import torch
from safetensors.torch import save_file

from tests.test_standalone_llama import _worker, compare_decoding


_VARIANTS = ("openai", "neo", "bigcode_mqa", "bigcode_mha", "codegen_4", "codegen_8", "ctrl")


@pytest.fixture(scope="module", params=[*_VARIANTS, *(f"calibrated-{variant}" for variant in _VARIANTS)])
def packed_classic(request, tmp_path_factory):
    from tokenizers import Tokenizer, models
    from transformers import AutoConfig, AutoModelForCausalLM, PreTrainedTokenizerFast

    variant = request.param.removeprefix("calibrated-")
    folder = tmp_path_factory.mktemp(variant)
    dense = folder / "dense"
    kwargs = {"vocab_size": 96, "pad_token_id": 0, "eos_token_id": 2, "bos_token_id": 1}
    if variant == "openai":
        family = "openai-gpt"
        kwargs.update(n_embd=64, n_head=4, n_layer=2, n_positions=128, afn="gelu")
    elif variant == "ctrl":
        family = "ctrl"
        kwargs.update(n_embd=64, n_head=4, n_layer=2, n_positions=128, dff=96)
    elif variant == "neo":
        family = "gpt_neo"
        kwargs.update(
            hidden_size=64,
            num_layers=2,
            num_heads=4,
            max_position_embeddings=128,
            attention_types=[[["global", "local"], 1]],
            window_size=3,
            intermediate_size=96,
        )
    else:
        family = "gpt_bigcode" if variant.startswith("bigcode") else "codegen"
        kwargs.update(n_embd=64, n_head=8, n_layer=2, n_positions=128, n_inner=96)
        if family == "codegen":
            kwargs.update(rotary_dim=4)
        else:
            kwargs.update(multi_query=variant.endswith("mqa"), scale_attn_weights=variant.endswith("mqa"))
    torch.manual_seed(4839)
    if family == "ctrl":
        from gptqmodel.models.ports.ctrl import CTRLConfig, CTRLLMHeadModel

        model = CTRLLMHeadModel(CTRLConfig(**kwargs))
    else:
        model = AutoModelForCausalLM.from_config(AutoConfig.for_model(family, **kwargs))
    with torch.no_grad():
        for name, param in model.named_parameters():
            if name.endswith(".bias"):
                param.uniform_(-0.1, 0.1)
    model.half().save_pretrained(dense, max_shard_size="54KB")
    if variant == "neo":
        # The GPT-Neo 125M release stores a global mask and scalar sentinels
        # in both global and local layers.
        prefix = "transformer.h.{}.attn.attention."
        historical = {prefix.format(i) + "masked_bias": torch.tensor(-1e9) for i in range(2)}
        historical[prefix.format(0) + "bias"] = torch.ones(1, 1, 128, 128, dtype=torch.uint8).tril()
        save_file(historical, dense / "historical.safetensors")
        path = dense / "model.safetensors.index.json"
        index = json.loads(path.read_text())
        index["weight_map"].update(dict.fromkeys(historical, "historical.safetensors"))
        path.write_text(json.dumps(index))
    if variant == "codegen_8":
        path = dense / "config.json"
        config = json.loads(path.read_text())
        config["head_dim"] = 8
        path.write_text(json.dumps(config))
    PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(models.WordLevel({str(i): i for i in range(96)}, unk_token="0")),
        unk_token="0",
        eos_token="2",
        bos_token="1",
        pad_token="0",
    ).save_pretrained(dense)
    conversion = {"codegen_8": "convert_gptq_v2", "bigcode_mha": "convert_gptq"}.get(variant, "convert")
    if request.param.startswith("calibrated-"):
        conversion = "calibrate_gptq_v2"
    _worker(conversion, dense, "cpu", folder / "packed")
    return folder / "packed"


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param("cuda:0", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")),
    ],
)
def test_classic_checkpoint_matches_production(packed_classic, device, tmp_path):
    compare_decoding(packed_classic, tmp_path, device)


@pytest.mark.parametrize("family", ["openai-gpt", "codegen", "gpt_neo", "gpt_bigcode"])
def test_classic_release_default_schema(family):
    from transformers import AutoConfig, AutoModelForCausalLM

    from gptqmodel_torch.checkpoint import _source_shapes
    from gptqmodel_torch.llama import decoder_class

    config = AutoConfig.for_model(family)
    settings = {"model_type": family, "quantization_config": {"bits": 4, "group_size": -1, "quant_method": "awq"}}
    with torch.device("meta"):
        oracle = AutoModelForCausalLM.from_config(config)
        model = decoder_class(settings)(settings)
    shapes, projections = _source_shapes(model)
    expected = {k: tuple(v.shape) for k, v in oracle.state_dict().items()}
    from gptqmodel_torch.attention_keys import canonicalize_attention_key
    from gptqmodel_torch.checkpoint_keys import canonicalize_checkpoint_leaf, canonicalize_container_key

    expected = {
        canonicalize_checkpoint_leaf(canonicalize_attention_key(canonicalize_container_key(k))): v
        for k, v in expected.items()
    }
    if family == "openai-gpt":
        for key in projections:
            canonical = canonicalize_checkpoint_leaf(canonicalize_attention_key(canonicalize_container_key(key)))
            expected[canonical] = expected[canonical][::-1]
    assert shapes == expected


@pytest.mark.parametrize(
    "overrides",
    [
        {"head_dim": None},
        {"head_dim": 7},
        {"qkv_layout": "qkv_4"},
        {"qkv_layout": "qvk_8", "n_head": 4},
        {"rotary_dim": 7},
    ],
)
def test_codegen_rejects_ambiguous_layout(overrides):
    from gptqmodel_torch.classic_gpt import StandaloneCodeGen

    with pytest.raises(ValueError, match="CodeGen"):
        StandaloneCodeGen({"model_type": "codegen", "n_embd": 64, "n_head": 8, **overrides})


@pytest.mark.parametrize(
    "corruption", [None, "shape", "dtype", "future", "local_window", "sentinel", "sentinel_dtype", "sentinel_shape"]
)
def test_neo_validates_historical_attention_buffers(tmp_path, corruption):
    from gptqmodel_torch.checkpoint import _checkpoint_index
    from gptqmodel_torch.classic_gpt import StandaloneGPTNeo

    config = {
        "model_type": "gpt_neo",
        "hidden_size": 32,
        "num_heads": 2,
        "num_layers": 1,
        "max_position_embeddings": 8,
        "attention_types": [[["local"], 1]],
        "window_size": 3,
        "quantization_config": {"bits": 4, "group_size": 32, "quant_method": "awq"},
    }
    with torch.device("meta"):
        model = StandaloneGPTNeo(config)
    prefix = "transformer.h.0.attn.attention."
    mask = torch.tensor([[int(0 <= q - k < 3) for k in range(8)] for q in range(8)], dtype=torch.uint8)[None, None]
    sentinel = torch.tensor(-1e9)
    if corruption == "shape":
        mask = mask.squeeze(0)
    elif corruption == "dtype":
        mask = mask.float()
    elif corruption == "future":
        mask[0, 0, 1, 2] = 1
    elif corruption == "local_window":
        mask[0, 0, 3, 0] = 1
    elif corruption == "sentinel":
        sentinel = torch.tensor(-1.0)
    elif corruption == "sentinel_shape":
        sentinel = sentinel.reshape(1)
    elif corruption == "sentinel_dtype":
        sentinel = sentinel.double()
    learned = prefix + "out_proj.bias"
    unknown = "transformer.h.1.attn.attention.bias"
    save_file(
        {prefix + "bias": mask, prefix + "masked_bias": sentinel, learned: torch.zeros(32), unknown: torch.zeros(1)},
        tmp_path / "model.safetensors",
    )
    index = _checkpoint_index(tmp_path)
    if corruption:
        with pytest.raises(ValueError, match="Invalid historical GPT-Neo"):
            model.normalize_checkpoint_index(index)
    else:
        assert set(model.normalize_checkpoint_index(index).keys()) == {learned, unknown}


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize("mask_kind", ["none", "additive", "bool"])
def test_standalone_gpt_neo_attention_matches_reference(dtype, mask_kind):
    from transformers import GPTNeoConfig
    from transformers.models.gpt_neo.modeling_gpt_neo import GPTNeoAttention

    from gptqmodel_torch.classic_gpt import _NeoAttention

    torch.manual_seed(17)
    width, heads, batch, length = 32, 4, 2, 7
    config = GPTNeoConfig(
        hidden_size=width,
        num_heads=heads,
        num_layers=1,
        max_position_embeddings=32,
        attention_types=[[["global"], 1]],
        attention_layers=["global"],
        window_size=8,
        vocab_size=41,
        intermediate_size=64,
        attention_dropout=0.0,
        resid_dropout=0.0,
        embed_dropout=0.0,
        bos_token_id=1,
        eos_token_id=2,
        pad_token_id=0,
    )
    config._attn_implementation = "eager"
    reference = GPTNeoAttention(config, 0).eval()
    local = _NeoAttention(
        {"hidden_size": width, "attention_heads": heads, "scale_attn_weights": True, "model_type": "gpt_neo"},
        0,
        None,
    ).eval()
    with torch.no_grad():
        local.attention.q.weight.copy_(reference.attention.q_proj.weight)
        local.attention.k.weight.copy_(reference.attention.k_proj.weight)
        local.attention.v.weight.copy_(reference.attention.v_proj.weight)
        local.attention.out.weight.copy_(reference.attention.out_proj.weight)
        local.attention.out.bias.copy_(reference.attention.out_proj.bias)

    reference = reference.to(dtype)
    local = local.to(dtype)
    hidden = torch.randn(batch, length, width, dtype=dtype)
    causal = torch.ones(length, length, dtype=torch.bool).tril()[None, None]
    if mask_kind == "none":
        reference_mask = local_mask = None
    elif mask_kind == "additive":
        mask = torch.zeros(1, 1, length, length, dtype=torch.float32)
        mask = mask.masked_fill(~causal, torch.finfo(torch.float32).min).to(dtype)
        reference_mask = local_mask = mask
    else:
        local_mask = causal.expand(batch, 1, length, length)
        reference_mask = torch.zeros(batch, 1, length, length, dtype=torch.float32)
        reference_mask = reference_mask.masked_fill(~local_mask, torch.finfo(torch.float32).min).to(dtype)

    with torch.inference_mode():
        expected, _ = reference(hidden, attention_mask=reference_mask, output_attentions=True)
        actual = local(hidden, local_mask, None)
    torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-5)
