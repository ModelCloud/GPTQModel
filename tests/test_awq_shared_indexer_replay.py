# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""AWQ must replay shared-indexer layers one calibration batch at a time.

GLM-MoE-DSA (GLM-5 / GLM-5.1) and GLM5-Next may declare some decoder blocks as
``indexer_types[layer] == "shared"``: those blocks do not run their own DSA
indexer and instead reuse the top-k positions produced by the previous full
layer. AWQ captures only the first decoder layer's kwargs and normally packs
rows from several calibration documents into one ``[1, rows, hidden]`` replay
tensor. The producer's top-k indices are per-batch state -- every value
addresses a position in that batch's own sequence -- so a packed replay either
receives the first layer's ``None`` or a different batch's indices.

The definitions now keep shared-indexer attention modules on the per-batch
aggregation path and reject a residual packed replay with a precise
``NotImplementedError`` instead of crashing (or silently mis-masking) inside
the attention block.
"""

from __future__ import annotations

import json

import pytest
import torch

from gptqmodel import DtypeConfig, GPTQModel, OffloadConfig
from gptqmodel.looper.input_cache import InputCache
from gptqmodel.quantization.config import FORMAT, AWQConfig, CalibrationConfig
from gptqmodel.utils.exl3_router_candidates import RECOVERY_GROUP_POLICY_ATTR, RECOVERY_GROUP_POLICY_CONTRACT
from gptqmodel.utils.load_policy import PlacementConfig
from tests.tiny_remote_models import build_wordlevel_tokenizer


pytestmark = pytest.mark.cpu


def _awq_config():
    return AWQConfig(
        bits=4,
        group_size=16,
        format=FORMAT.GEMM,
        placement=PlacementConfig(device="cpu"),
        offload=OffloadConfig(enabled=False),
    )


def _tiny_glm_moe_dsa_checkpoint(tmp_path, *, n_group=1):
    from transformers.models.glm_moe_dsa.configuration_glm_moe_dsa import (
        GlmMoeDsaConfig,
    )
    from transformers.models.glm_moe_dsa.modeling_glm_moe_dsa import (
        GlmMoeDsaForCausalLM,
    )

    torch.manual_seed(0)
    config = GlmMoeDsaConfig(
        num_hidden_layers=2,
        hidden_size=32,
        intermediate_size=64,
        moe_intermediate_size=16,
        num_attention_heads=2,
        num_key_value_heads=2,
        q_lora_rank=16,
        kv_lora_rank=16,
        qk_rope_head_dim=8,
        qk_nope_head_dim=8,
        v_head_dim=8,
        index_head_dim=8,
        index_n_heads=1,
        index_topk=4,
        n_routed_experts=4,
        n_shared_experts=1,
        num_experts_per_tok=2,
        n_group=n_group,
        topk_group=1,
        vocab_size=128,
        max_position_embeddings=64,
        first_k_dense_replace=1,
        mlp_layer_types=["dense", "sparse"],
        indexer_types=["full", "shared"],
        rope_parameters={"rope_theta": 10000.0, "rope_type": "default"},
        pad_token_id=0,
        bos_token_id=1,
        eos_token_id=2,
    )
    model_dir = tmp_path / "tiny_glm_moe_dsa"
    model_dir.mkdir()
    GlmMoeDsaForCausalLM(config).to(torch.float16).eval().save_pretrained(model_dir)
    build_wordlevel_tokenizer(128).save(model_dir)
    return model_dir


def _tiny_glm5_next_checkpoint(tmp_path, *, n_group=1):
    from gptqmodel.models.definitions.glm5_next import _attach_glm5_next_mtp
    from gptqmodel.models.ports.native.glm5_next.configuration_glm5_next import (
        Glm5NextConfig,
        Glm5NextTextConfig,
        Glm5NextVisionConfig,
    )
    from gptqmodel.models.ports.native.glm5_next.modeling_glm5_next import (
        Glm5NextForConditionalGeneration,
    )

    torch.manual_seed(0)
    layers = 45
    text_config = Glm5NextTextConfig(
        vocab_size=128,
        hidden_size=32,
        intermediate_size=64,
        moe_intermediate_size=16,
        num_hidden_layers=layers,
        num_attention_heads=2,
        num_key_value_heads=2,
        n_routed_experts=4,
        n_shared_experts=1,
        num_experts_per_tok=2,
        n_group=n_group,
        topk_group=1,
        q_lora_rank=16,
        kv_lora_rank=16,
        qk_nope_head_dim=16,
        qk_rope_head_dim=0,
        v_head_dim=16,
        index_topk=4,
        index_kpool=2,
        index_head_dim=16,
        index_n_heads=1,
        linear_head_dim=16,
        linear_num_heads=2,
        hc_mult=1,
        hc_sinkhorn_iters=1,
        max_position_embeddings=64,
        # Consecutive DSA blocks keep the producer -> consumer handoff local.
        layer_types=["indexed_attention"] * layers,
        mlp_layer_types=["dense"] * 3 + ["sparse"] * (layers - 3),
        indexer_types=["full", "shared"] * 22 + ["full"],
        pad_token_id=0,
        bos_token_id=1,
        eos_token_id=2,
    )
    vision_config = Glm5NextVisionConfig(
        depth=1,
        hidden_size=16,
        intermediate_size=32,
        num_heads=2,
        out_hidden_size=32,
    )
    config = Glm5NextConfig(text_config=text_config, vision_config=vision_config)
    model_dir = tmp_path / "tiny_glm5_next"
    model_dir.mkdir()
    model = Glm5NextForConditionalGeneration(config)
    _attach_glm5_next_mtp(model)
    model.to(torch.float16).eval().save(model_dir)
    build_wordlevel_tokenizer(128).save(model_dir)
    # The multimodal processor is required at load time even for text-only use.
    json.dump(
        {
            "image_processor_type": "Glm5NextImageProcessor",
            "patch_size": 14,
            "temporal_patch_size": 2,
            "merge_size": 2,
            "patch_expand_factor": 1,
            "min_image_tokens": 16,
            "max_image_tokens": 8000,
        },
        open(model_dir / "preprocessor_config.json", "w", encoding="utf-8"),
        indent=2,
    )
    json.dump(
        {
            "video_processor_type": "Glm5NextVideoProcessor",
            "patch_size": 14,
            "temporal_patch_size": 2,
            "merge_size": 2,
            "patch_expand_factor": 1,
            "min_image_tokens": 16,
            "max_image_tokens": 240000,
        },
        open(model_dir / "video_preprocessor_config.json", "w", encoding="utf-8"),
        indent=2,
    )
    return model_dir


def _load(model_dir):
    return GPTQModel.load(
        str(model_dir),
        quantization=_awq_config(),
        dtypes=DtypeConfig(compute=torch.float32),
    )


def _capture_consumer_inputs(hf_model, consumer, *, batches, seq_len):
    """Capture one shared-indexer attention input and kwargs per batch."""

    attn_inputs = []
    decoder_kwargs = []

    def attn_hook(module, args, kwargs):
        hidden_states = args[0] if args else kwargs["hidden_states"]
        attn_inputs.append(hidden_states.detach().clone())

    def layer_hook(module, args, kwargs):
        decoder_kwargs.append(
            {
                key: value.detach().clone() if torch.is_tensor(value) else value
                for key, value in kwargs.items()
            }
        )

    handles = [
        consumer.self_attn.register_forward_pre_hook(
            attn_hook, with_kwargs=True
        ),
        consumer.register_forward_pre_hook(layer_hook, with_kwargs=True),
    ]
    generator = torch.Generator().manual_seed(3)
    try:
        for batch in range(batches):
            input_ids = torch.randint(5, 128, (2, seq_len), generator=generator)
            attention_mask = torch.ones_like(input_ids)
            attention_mask[1, :1 + batch % 3] = 0
            with torch.no_grad():
                hf_model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    use_cache=False,
                )
    finally:
        for handle in handles:
            handle.remove()

    assert len(attn_inputs) == batches
    assert len(decoder_kwargs) == batches
    return attn_inputs, decoder_kwargs


def _replay_shared_attn(qmodel, hf_model, consumer, feature_name, capture):
    """Run the consumer attention through the real AWQ feature assembly."""

    from gptqmodel.looper.awq_processor import AWQProcessor, _AWQLayerState

    attn_inputs, decoder_kwargs = capture
    layer_input_kwargs = [
        {
            key: value
            for key, value in kwargs.items()
            if key not in ("hidden_states", "attention_mask", "position_ids")
        }
        for kwargs in decoder_kwargs
    ]
    cache = InputCache(
        layer_inputs=[[tensor] for tensor in attn_inputs],
        layer_input_kwargs=layer_input_kwargs,
        position_ids=[kwargs.get("position_ids") for kwargs in decoder_kwargs],
        attention_masks=[kwargs["attention_mask"] for kwargs in decoder_kwargs],
    )

    processor = AWQProcessor(
        tokenizer=None,
        qcfg=_awq_config(),
        calibration=CalibrationConfig(),
        gptq_model=qmodel,
        model=hf_model,
        calculate_w_wq_diff=False,
    )
    processor.inputs_cache = cache
    processor.tasks = {
        feature_name: {
            "inputs": list(attn_inputs),
            "batch_indices": list(range(len(attn_inputs))),
        }
    }
    processor._module_forward_kwargs = dict(cache.layer_input_kwargs[-1])

    state = _AWQLayerState(
        modules={feature_name: consumer.self_attn},
        layer_module=consumer,
    )
    features = processor._layer_input_features(state)
    x = features[feature_name]
    module_kwargs = {
        key: value
        for key, value in processor._module_forward_kwargs.items()
        if not key.startswith("_")
    }
    module_kwargs.update(processor._awq_feature_kwargs[feature_name])
    module_kwargs = processor._sanitize_kwargs(module_kwargs, consumer.self_attn)
    module_kwargs = processor._align_module_kwargs_to_input(x, module_kwargs)
    prepared_x, prepared_kwargs = processor._prepare_module_forward(
        x, consumer.self_attn, module_kwargs
    )
    with torch.inference_mode():
        output = consumer.self_attn(prepared_x, **prepared_kwargs)
    return x, prepared_kwargs, output[0]


def _reference_attn_output(consumer, capture):
    attn_inputs, decoder_kwargs = capture
    outputs = []
    for x, kwargs in zip(attn_inputs, decoder_kwargs):
        replay_kwargs = {
            key: value
            for key, value in kwargs.items()
            if key not in ("hidden_states",)
        }
        with torch.inference_mode():
            outputs.append(consumer.self_attn(x, **replay_kwargs)[0])
    return torch.cat(outputs, dim=0)


@pytest.mark.parametrize(("builder", "router_path"), [
    (_tiny_glm_moe_dsa_checkpoint, "model.layers.1.mlp.router"),
    (_tiny_glm5_next_checkpoint, "model.language_model.layers.3.mlp.router"),
], ids=["glm-moe-dsa", "glm5-next"])
def test_glm_checkpoint_load_binds_router_geometry(tmp_path, builder, router_path):
    model = _load(builder(tmp_path, n_group=2)).model
    router = model.get_submodule(router_path)
    config = model.config.get_text_config()
    assert router.top_k == config.num_experts_per_tok
    assert (router.num_group, router.topk_group) == (2, 1)
    assert getattr(router, RECOVERY_GROUP_POLICY_ATTR) == {
        "contract": RECOVERY_GROUP_POLICY_CONTRACT,
        "num_groups": 2,
        "topk_groups": 1,
    }


def test_glm_moe_dsa_shared_indexer_replay_is_per_batch(tmp_path):
    gptq_model = _load(_tiny_glm_moe_dsa_checkpoint(tmp_path))
    hf_model = gptq_model.model
    producer, consumer = hf_model.model.layers[0], hf_model.model.layers[1]
    assert hf_model.config.indexer_types == ["full", "shared"]
    assert consumer.self_attn.skip_topk is True
    assert not hasattr(consumer.self_attn, "indexer")
    assert producer.self_attn.skip_topk is False

    capture = _capture_consumer_inputs(hf_model, consumer, batches=16, seq_len=8)
    x, kwargs, output = _replay_shared_attn(
        gptq_model,
        hf_model,
        consumer,
        "model.layers.1.self_attn.q_a_proj",
        capture,
    )

    # Packed token rows would replay [1, rows, hidden] against one batch's
    # top-k indices; the per-batch path keeps both aligned.
    assert x.shape[0] == 32
    assert kwargs["prev_topk_indices"].shape[:2] == x.shape[:2]
    assert output.shape == x.shape
    assert torch.isfinite(output).all()

    reference = _reference_attn_output(consumer, capture)
    torch.testing.assert_close(output.float(), reference.float(), atol=1e-3, rtol=1e-3)


def test_glm5_next_shared_indexer_replay_is_per_batch(tmp_path):
    gptq_model = _load(_tiny_glm5_next_checkpoint(tmp_path))
    hf_model = gptq_model.model
    layers = hf_model.model.language_model.layers
    producer, consumer = layers[0], layers[1]
    text_config = hf_model.config.text_config
    assert text_config.indexer_types[:2] == ["full", "shared"]
    assert consumer.self_attn.skip_topk is True
    assert not hasattr(consumer.self_attn, "indexer")
    assert producer.self_attn.skip_topk is False

    capture = _capture_consumer_inputs(hf_model, consumer, batches=16, seq_len=8)
    x, kwargs, output = _replay_shared_attn(
        gptq_model,
        hf_model,
        consumer,
        "model.language_model.layers.1.self_attn.q_b_proj",
        capture,
    )

    assert x.shape[0] == 32
    assert kwargs["prev_topk_indices"].shape[:2] == x.shape[:2]
    assert output.shape == x.shape
    assert torch.isfinite(output).all()

    reference = _reference_attn_output(consumer, capture)
    torch.testing.assert_close(output.float(), reference.float(), atol=1e-3, rtol=1e-3)


def test_shared_indexer_policy_leaves_full_layers_packed(tmp_path):
    gptq_model = _load(_tiny_glm_moe_dsa_checkpoint(tmp_path))
    policy = gptq_model.awq_input_feature_aggregation

    assert policy("model.layers.1.self_attn.q_a_proj") == {"mode": "batch"}
    assert policy("model.layers.0.self_attn.q_a_proj") == {"mode": "token_rows"}
    assert policy("model.layers.1.mlp.gate") == {"mode": "token_rows"}


@pytest.mark.parametrize(
    "builder, layer_prefix, feature_suffix",
    [
        (_tiny_glm_moe_dsa_checkpoint, "model.layers", "self_attn.q_a_proj"),
        (
            _tiny_glm5_next_checkpoint,
            "model.language_model.layers",
            "self_attn.q_b_proj",
        ),
    ],
)
def test_shared_indexer_replay_without_producer_indices_fails_closed(
    tmp_path, builder, layer_prefix, feature_suffix
):
    gptq_model = _load(builder(tmp_path))
    hf_model = gptq_model.model
    if layer_prefix.startswith("model.language_model"):
        consumer = hf_model.model.language_model.layers[1]
    else:
        consumer = hf_model.model.layers[1]

    x = torch.zeros(32, 8, 32)
    module_kwargs = {
        "prev_topk_indices": None,
        "attention_mask": torch.ones(32, 8, dtype=torch.bool),
        "position_ids": torch.arange(8).unsqueeze(0).expand(32, -1),
    }

    with pytest.raises(NotImplementedError, match="per calibration batch"):
        gptq_model.awq_module_replay_inputs(consumer.self_attn, x, module_kwargs)

    # A row-aligned producer tensor is accepted unchanged.
    producer_indices = torch.zeros(32, 8, 4, dtype=torch.long)
    module_kwargs["prev_topk_indices"] = producer_indices
    new_x, new_kwargs = gptq_model.awq_module_replay_inputs(
        consumer.self_attn, x, module_kwargs
    )
    assert new_x is x
    assert new_kwargs["prev_topk_indices"] is producer_indices
