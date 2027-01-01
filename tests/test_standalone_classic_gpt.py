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
    if family == "ctrl":
        from gptqmodel import SaveConfig, ShardConfig

        model.half().save(dense, config=SaveConfig(shard=ShardConfig(layout="flat", max_shard_size="54KB")))
    else:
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
    from gptqmodel_torch.attention_keys import canonicalize_attn_key
    from gptqmodel_torch.checkpoint_keys import canonicalize_checkpoint_leaf, canonicalize_container_key

    expected = {
        canonicalize_checkpoint_leaf(canonicalize_attn_key(canonicalize_container_key(k))): v
        for k, v in expected.items()
    }
    if family == "openai-gpt":
        for key in projections:
            canonical = canonicalize_checkpoint_leaf(canonicalize_attn_key(canonicalize_container_key(key)))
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

    from gptqmodel_torch.classic_gpt import _NeoAttn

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
    local = _NeoAttn(
        {"hidden_size": width, "attn_heads": heads, "scale_attn_weights": True, "model_type": "gpt_neo"},
        0,
        None,
    ).eval()
    with torch.no_grad():
        local.attn.q.weight.copy_(reference.attention.q_proj.weight)
        local.attn.k.weight.copy_(reference.attention.k_proj.weight)
        local.attn.v.weight.copy_(reference.attention.v_proj.weight)
        local.attn.out.weight.copy_(reference.attention.out_proj.weight)
        local.attn.out.bias.copy_(reference.attention.out_proj.bias)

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


def _classic_attn_pair(family, *, attn_pdrop=0.0, resid_pdrop=0.0):
    from transformers import CodeGenConfig, GPTBigCodeConfig
    from transformers.models.codegen.modeling_codegen import CodeGenAttention, CodeGenRotaryEmbedding
    from transformers.models.gpt_bigcode.modeling_gpt_bigcode import GPTBigCodeAttention

    from gptqmodel_torch.classic_gpt import _BigCodeAttn, _CodeGenAttn

    torch.manual_seed(17)
    width, heads, batch, length = 32, 4, 2, 7
    mask = torch.zeros(batch, 1, length, length, dtype=torch.float32)
    mask = mask.masked_fill(torch.ones(length, length, dtype=torch.bool).triu(1), torch.finfo(torch.float32).min)
    hidden = torch.randn(batch, length, width)
    if family == "codegen":
        rotary_dim = 8
        config = CodeGenConfig(
            n_embd=width,
            n_head=heads,
            n_layer=1,
            rotary_dim=rotary_dim,
            n_positions=32,
            n_inner=64,
            vocab_size=41,
            attn_pdrop=attn_pdrop,
            resid_pdrop=resid_pdrop,
            embd_pdrop=0.0,
            attn_implementation="eager",
        )
        reference = CodeGenAttention(config, 0)
        local = _CodeGenAttn(
            {
                "hidden_size": width,
                "attn_heads": heads,
                "partitions": 4,
                "rotary_dim": rotary_dim,
                "attn_pdrop": attn_pdrop,
                "attn_implementation": "eager",
            },
            0,
            None,
        )
        with torch.no_grad():
            local.fused_qkv.weight.copy_(reference.qkv_proj.weight)
            local.out.weight.copy_(reference.out_proj.weight)
        rotary = CodeGenRotaryEmbedding(config)
        positions = torch.arange(length).unsqueeze(0).expand(batch, -1)
        sin, cos = rotary(hidden, positions)
        sin_full = torch.cat((sin, sin), dim=-1).unsqueeze(1)
        cos_full = torch.cat((cos, cos), dim=-1).unsqueeze(1)
        return reference, local, hidden, mask, (sin, cos), (cos_full, sin_full)

    kv_width = width // heads
    config = GPTBigCodeConfig(
        hidden_size=width,
        num_attention_heads=heads,
        num_hidden_layers=1,
        vocab_size=41,
        attn_pdrop=attn_pdrop,
        resid_pdrop=resid_pdrop,
        embd_pdrop=0.0,
        multi_query=True,
        attention_softmax_in_fp32=True,
        scale_attention_softmax_in_fp32=True,
        attn_implementation="eager",
    )
    reference = GPTBigCodeAttention(config, layer_idx=0)
    local = _BigCodeAttn(
        {
            "hidden_size": width,
            "attn_heads": heads,
            "multi_query": True,
            "scale_attn_weights": True,
            "attn_pdrop": attn_pdrop,
            "attn_implementation": "eager",
        },
        0,
        None,
    )
    with torch.no_grad():
        weight = reference.c_attn.weight
        local.fused_qkv.weight.copy_(torch.cat((weight[:width], weight[width : width + kv_width], weight[width + kv_width :]), dim=0))
        local.fused_qkv.bias.copy_(reference.c_attn.bias)
        local.out.weight.copy_(reference.c_proj.weight)
        local.out.bias.copy_(reference.c_proj.bias)
    return reference, local, hidden, mask, None, None


@pytest.mark.parametrize("family", ["codegen", "gpt_bigcode"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_standalone_classic_eager_attention_matches_reference(family, dtype):
    reference, local, hidden, mask, reference_rotary, local_rotary = _classic_attn_pair(family)
    reference = reference.to(dtype).eval()
    local = local.to(dtype).eval()
    hidden = hidden.to(dtype)
    mask = mask.to(dtype)
    with torch.inference_mode():
        if family == "codegen":
            expected, _ = reference(hidden, reference_rotary, attention_mask=mask)
            actual = local(hidden, local_rotary, mask, None)
        else:
            expected, _ = reference(hidden, attention_mask=mask, use_cache=False, output_attentions=True)
            actual = local(hidden, mask, None)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize("family", ["codegen", "gpt_bigcode"])
def test_standalone_classic_attention_dropout_matches_reference(family):
    reference, local, hidden, mask, reference_rotary, local_rotary = _classic_attn_pair(
        family, attn_pdrop=0.5
    )
    reference = reference.half().train()
    local = local.half().train()
    hidden = hidden.half()
    mask = mask.half()
    torch.manual_seed(99)
    if family == "codegen":
        expected, weights = reference(hidden, reference_rotary, attention_mask=mask)
    else:
        expected, weights = reference(hidden, attention_mask=mask, use_cache=False, output_attentions=True)
    torch.manual_seed(99)
    if family == "codegen":
        actual = local(hidden, local_rotary, mask, None)
    else:
        actual = local(hidden, mask, None)
    assert (weights == 0).sum().item() == 285
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def _openai_gpt_attn_pair(dtype, *, attn_pdrop=0.0, resid_pdrop=0.0):
    from transformers import OpenAIGPTConfig
    from transformers.models.openai.modeling_openai import Attention

    from gptqmodel_torch.gpt2 import _Attn

    torch.manual_seed(17)
    width, heads, batch, length = 32, 4, 2, 7
    config = OpenAIGPTConfig(
        n_embd=width,
        n_head=heads,
        n_layer=1,
        n_positions=32,
        vocab_size=41,
        attn_pdrop=attn_pdrop,
        resid_pdrop=resid_pdrop,
        embd_pdrop=0.0,
    )
    reference = Attention(width, 32, config, scale=True)
    local = _Attn(
        {
            "hidden_size": width,
            "attn_heads": heads,
            "scale_attn_weights": True,
            "attn_pdrop": attn_pdrop,
            "resid_pdrop": resid_pdrop,
            "attn_implementation": "eager",
            "_divide_attention_scale": True,
        },
        0,
        None,
    )
    with torch.no_grad():
        local.fused_qkv.weight.copy_(reference.c_attn.weight.T)
        local.fused_qkv.bias.copy_(reference.c_attn.bias)
        local.out.weight.copy_(reference.c_proj.weight.T)
        local.out.bias.copy_(reference.c_proj.bias)
    mask = torch.zeros(batch, 1, length, length, dtype=torch.float32)
    mask = mask.masked_fill(torch.ones(length, length, dtype=torch.bool).triu(1), torch.finfo(torch.float32).min)
    hidden = torch.randn(batch, length, width)
    return reference.to(dtype), local.to(dtype), hidden.to(dtype), mask.to(dtype)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_standalone_openai_gpt_attention_matches_reference(dtype):
    reference, local, hidden, mask = _openai_gpt_attn_pair(dtype)
    reference.eval()
    local.eval()
    with torch.inference_mode():
        expected = reference(hidden, attention_mask=mask)[0]
        actual = local(hidden, mask, None)
    torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_standalone_openai_gpt_causal_attention_without_mask_matches_reference(dtype):
    reference, local, hidden, _ = _openai_gpt_attn_pair(dtype)
    reference.eval()
    local.eval()
    with torch.inference_mode():
        expected = reference(hidden, attention_mask=None)[0]
        actual = local(hidden, None, None)
    torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)


def test_standalone_openai_gpt_attention_dropout_matches_reference():
    reference, local, hidden, mask = _openai_gpt_attn_pair(
        torch.float16, attn_pdrop=0.5, resid_pdrop=0.5
    )
    reference.train()
    local.train()
    torch.manual_seed(99)
    expected = reference(hidden, attention_mask=mask)[0]
    torch.manual_seed(99)
    actual = local(hidden, mask, None)
    torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)


def test_standalone_openai_gpt_uses_reference_eager_attention():
    from gptqmodel_torch.classic_gpt import StandaloneOpenAIGPT

    model = StandaloneOpenAIGPT(
        {
            "model_type": "openai-gpt",
            "architectures": ["OpenAIGPTLMHeadModel"],
            "n_embd": 32,
            "attn_heads": 4,
            "layers_hidden": 1,
            "n_positions": 32,
            "vocab": 41,
            "afn": "gelu",
            "quantization_config": {"bits": 4, "group_size": -1, "quant_method": "awq"},
        }
    )
    assert model.transformer.h[0].self_attn.eager
