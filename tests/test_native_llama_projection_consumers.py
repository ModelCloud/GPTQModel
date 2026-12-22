# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Regression coverage for consumers of the package-native Llama module names.

The native port registers ``self_attn.q/k/v/out``, ``mlp.gate/up/down`` and
``model.token_embedding``. These tests exercise the three consumers that used
to hardcode the legacy Hugging Face spellings and failed before doing any work.
"""

import torch


def _native_llama():
    from gptqmodel.models.ports.native.llama.configuration_llama import LlamaConfig
    from gptqmodel.models.ports.native.llama.modeling_llama import LlamaForCausalLM

    return LlamaForCausalLM(
        LlamaConfig(
            hidden_size=128,
            intermediate_size=256,
            num_attention_heads=1,
            num_key_value_heads=1,
            num_hidden_layers=1,
            vocab_size=256,
        )
    )


def test_staged_gsq_defaults_follow_native_llama_projection_names():
    from gptqmodel.looper.gsq_training_model import quantize_llama_gsq_model

    model = _native_llama().eval()
    run = quantize_llama_gsq_model(
        model, [{"input_ids": [1, 2, 3, 4]}], bits=4, group_size=32
    )

    assert run["state"] == "complete"
    for name in (
        "self_attn.q",
        "self_attn.k",
        "self_attn.v",
        "self_attn.out",
        "mlp.gate",
        "mlp.up",
        "mlp.down",
    ):
        assert not isinstance(model.model.layers[0].get_submodule(name), torch.nn.Linear)


def test_ost_state_builds_on_native_llama_projection_names():
    from gptqmodel.models.definitions.llama import LlamaQModel
    from gptqmodel.quantization.config import OstQuantConfig
    from gptqmodel.quantization.ost.state import build_ost_state

    model = _native_llama()
    owner = LlamaQModel(model, quantized=False, quantize_config=OstQuantConfig())
    state = build_ost_state(
        owner,
        device=torch.device("cpu"),
        dtype=torch.float32,
        seed=0,
        womi=False,
        bits=4,
        group_size=-1,
        sym=True,
        lm_head=False,
    )

    layer = state.layers[0]
    assert layer.q_weight_name == "model.layers.0.self_attn.q.weight"
    assert layer.o_weight_name == "model.layers.0.self_attn.out.weight"
    assert layer.gate_weight_name == "model.layers.0.mlp.gate.weight"
    assert layer.down_weight_name == "model.layers.0.mlp.down.weight"


def test_w4a_replay_installs_on_native_llama_projection_names():
    from gptqmodel.nn_modules.qlinear.w4a_llama_replay import install_w4a_llama_replay
    from gptqmodel.quantization.config import QuantizeConfig

    model = _native_llama()
    policy = QuantizeConfig(
        bits=4,
        group_size=128,
        desc_act=False,
        sym=True,
        rotation="hadamard",
        activation={"mode": "w4a_nvfp4"},
    )

    install_w4a_llama_replay(model, policy)

    layer = model.model.layers[0]
    assert layer.self_attn.q._w4a_stream_replay_mode == "w4a_nvfp4"
    assert layer.mlp.down._w4a_rotation_preapplied is True
    assert model._w4a_replay_mode == "w4a_nvfp4"


def test_w4a_replay_accepts_legacy_producer_scales_on_native_llama():
    from gptqmodel.nn_modules.qlinear.w4a_llama_replay import install_w4a_llama_replay
    from gptqmodel.quantization.config import QuantizeConfig

    model = _native_llama()
    legacy_scales = {
        "model.layers.0.input": 0.5,
        "model.layers.0.self_attn.o_proj.input": 0.25,
        "model.layers.0.post_attention_residual": 0.5,
        "model.layers.0.mlp.down_proj.input": 0.75,
        "model.layers.0.output": 0.5,
    }
    policy = QuantizeConfig(
        bits=4,
        group_size=128,
        desc_act=False,
        sym=True,
        rotation=None,
        activation={
            "mode": "w4a_nvfp4",
            "recipe": "least_squares",
            "global_scales": legacy_scales,
        },
    )
    install_w4a_llama_replay(model, policy)
    assert model._w4a_replay_global_scales == {
        "model.layers.0.input": 0.5,
        "model.layers.0.self_attn.out.input": 0.25,
        "model.layers.0.post_attention_residual": 0.5,
        "model.layers.0.mlp.down.input": 0.75,
        "model.layers.0.output": 0.5,
    }


def test_w4a_boundaries_follow_native_and_stock_projection_names():
    from transformers import LlamaConfig as StockLlamaConfig
    from transformers import LlamaForCausalLM as StockLlamaForCausalLM

    from gptqmodel.nn_modules.qlinear.w4a_boundary import llama_nvfp4_boundaries

    native_keys = [
        key for _, _, key in llama_nvfp4_boundaries(_native_llama().model.layers, [True])
    ]
    assert native_keys == [
        "model.layers.0.input",
        "model.layers.0.self_attn.out.input",
        "model.layers.0.post_attention_residual",
        "model.layers.0.mlp.down.input",
        "model.layers.0.output",
    ]

    stock = StockLlamaForCausalLM(StockLlamaConfig(
        hidden_size=128,
        intermediate_size=256,
        num_attention_heads=1,
        num_key_value_heads=1,
        num_hidden_layers=1,
        vocab_size=256,
    ))
    stock_keys = [
        key for _, _, key in llama_nvfp4_boundaries(stock.model.layers, [True])
    ]
    assert stock_keys == [
        "model.layers.0.input",
        "model.layers.0.self_attn.o_proj.input",
        "model.layers.0.post_attention_residual",
        "model.layers.0.mlp.down_proj.input",
        "model.layers.0.output",
    ]


def test_w4a_replay_forwards_on_native_llama_projection_names():
    from gptqmodel.nn_modules.qlinear.w4a_llama_replay import install_w4a_llama_replay
    from gptqmodel.quantization.config import QuantizeConfig

    model = _native_llama().to(dtype=torch.bfloat16).eval()
    policy = QuantizeConfig(
        bits=4,
        group_size=128,
        desc_act=False,
        sym=True,
        rotation=None,
        activation={"mode": "w4afp8"},
    )
    install_w4a_llama_replay(model, policy)

    layer = model.model.layers[0]
    seen = {}

    def capture(role):
        def hook(_module, args):
            seen[role] = args[0].detach().clone()

        return hook

    handles = [
        layer.self_attn.q.register_forward_pre_hook(capture("q")),
        layer.mlp.down.register_forward_pre_hook(capture("down")),
    ]
    try:
        with torch.no_grad():
            output = model(input_ids=torch.arange(8)[None], use_cache=False)
    finally:
        for handle in handles:
            handle.remove()
    assert torch.isfinite(output.logits).all()
    assert seen["q"].dtype == torch.float32
    assert seen["down"].dtype == torch.float32


def test_w4a_producer_scales_translate_between_checkpoint_and_runtime_names():
    from transformers import LlamaConfig as StockLlamaConfig
    from transformers import LlamaForCausalLM as StockLlamaForCausalLM

    from gptqmodel.nn_modules.qlinear.w4a_boundary import normalize_producer_scales

    native = _native_llama()
    legacy_scales = {
        "model.layers.0.input": 0.5,
        "model.layers.0.self_attn.o_proj.input": 0.25,
        "model.layers.0.post_attention_residual": 0.5,
        "model.layers.0.mlp.down_proj.input": 0.75,
        "model.layers.0.output": 0.5,
    }
    assert normalize_producer_scales(native.model.layers, legacy_scales) == {
        "model.layers.0.input": 0.5,
        "model.layers.0.self_attn.out.input": 0.25,
        "model.layers.0.post_attention_residual": 0.5,
        "model.layers.0.mlp.down.input": 0.75,
        "model.layers.0.output": 0.5,
    }

    stock = StockLlamaForCausalLM(StockLlamaConfig(
        hidden_size=128,
        intermediate_size=256,
        num_attention_heads=1,
        num_key_value_heads=1,
        num_hidden_layers=1,
        vocab_size=256,
    ))
    canonical_scales = {
        "model.layers.0.input": 0.5,
        "model.layers.0.self_attn.out.input": 0.25,
        "model.layers.0.post_attention_residual": 0.5,
        "model.layers.0.mlp.down.input": 0.75,
        "model.layers.0.output": 0.5,
    }
    assert normalize_producer_scales(stock.model.layers, canonical_scales) == {
        "model.layers.0.input": 0.5,
        "model.layers.0.self_attn.o_proj.input": 0.25,
        "model.layers.0.post_attention_residual": 0.5,
        "model.layers.0.mlp.down_proj.input": 0.75,
        "model.layers.0.output": 0.5,
    }
