# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Independent numerical references, release layouts, and public quantized checkpoint tests."""
import json

import pytest
import torch
from safetensors.torch import save_file
from tokenizers import Tokenizer, models
from transformers import DoryConfig as ReferenceDoryConfig
from transformers import DoryForCausalLM as ReferenceDory
from transformers import ErgoConfig as ReferenceErgoConfig
from transformers import ErgoForCausalLM as ReferenceErgo
from transformers import PreTrainedTokenizerFast

from gptqmodel import OffloadConfig
from gptqmodel.models.definitions.dory import DoryQModel
from gptqmodel.models.definitions.ergo import ErgoQModel
from gptqmodel.models.ports.dory import DoryConfig
from gptqmodel.models.ports.dory.checkpoint import release_names
from gptqmodel.models.ports.ergo import ErgoConfig
from gptqmodel_torch.checkpoint_keys import canonicalize_checkpoint_key


def config(family, **kwargs):
    values = {"hidden_size": 32, "vocab_size": 64, "num_attention_heads": 4, "num_key_value_heads": 2,
              "use_cache": True, "sliding_window": 3, "bos_token_id": 1, "eos_token_id": 2, "pad_token_id": 0}
    if family == "dory":
        values.update(num_hidden_layers=3, intermediate_size=32, head_dim=8, n_input_layers=1,
                      n_output_layers=1, layer_types=["sliding_attention", "full_attention", "sliding_attention"])
        return DoryConfig(**(values | kwargs))
    values.update(num_hidden_layers=2, first_dense_intermediate_size=32, shared_intermediate_size=32,
                  moe_intermediate_size=32, num_experts=3, num_experts_per_tok=2, global_attention_every_n_layers=2)
    return ErgoConfig(**(values | kwargs))


def models_for(c, backend, dtype=torch.float32):
    definition, oracle, reference = ((DoryQModel, ReferenceDory, ReferenceDoryConfig) if c.model_type == "dory"
                                     else (ErgoQModel, ReferenceErgo, ReferenceErgoConfig))
    original = oracle._from_config(reference.from_dict(c.to_dict()), attn_implementation=backend, dtype=dtype).eval()
    candidate = definition.loader.build(c, attn_implementation=backend, dtype=dtype).eval()
    # Exercise trained, per-channel scaling (constant initializers conceal wrong RoPE/scale order).
    with torch.no_grad():
        for name, weight in original.named_parameters():
            if any(tag in name for tag in ("s_gate", "sqk", "lambda_", "residual_gate", "suv_", "logit_scale")):
                weight.add_(torch.linspace(-0.03, 0.03, weight.numel(), dtype=weight.dtype))
    # The released reference uses HF spellings; the vendored runtime uses the
    # canonical vocabulary.
    candidate.load_state_dict(
        {canonicalize_checkpoint_key(name): value for name, value in original.state_dict().items()},
        strict=True,
    )
    return original, candidate


def test_layer_rotary_skips_null_rope_and_falls_back_to_head_dim():
    from gptqmodel.models.ports.layer_rotary import LayerRotaryEmbedding

    c = config("ergo")
    assert c.rope_parameters["full_attention"] is None
    expected_head_dim = c.hidden_size // c.num_attention_heads
    # ErgoConfig normalizes the field the shared gemma3 rotary embedding reads.
    assert c.head_dim == expected_head_dim
    rotary = LayerRotaryEmbedding(c)
    assert set(rotary.rope_type) == {"sliding_attention"}
    assert rotary.sliding_attention_inv_freq.numel() == expected_head_dim // 2
    rotary.reset_frequencies()


@pytest.mark.parametrize("backend", ["eager", "sdpa"])
@pytest.mark.parametrize("variant", ["per_loop", "last_loop", "ergo"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_cached_tokens_and_generation_match_upstream(backend, variant, dtype):
    torch.manual_seed(73)
    c = config("ergo") if variant == "ergo" else config("dory", recurrent_kv_cache_mode=variant)
    original, candidate = models_for(c, backend, dtype)
    ids = torch.tensor([[3, 8, 4, 2, 6, 5], [0, 0, 5, 7, 6, 9]])
    mask = ids.ne(0)
    atol = 0.006 if dtype == torch.bfloat16 else 2e-6
    caches = [None, None]
    with torch.inference_mode():
        for start, end in [(0, 3), (3, 4), (4, 6)]:
            outs = [model(ids[:, start:end], attention_mask=mask[:, :end], cache=past, use_cache=True)
                    for model, past in zip((original, candidate), caches, strict=True)]
            torch.testing.assert_close(outs[1].logits[mask[:, start:end]], outs[0].logits[mask[:, start:end]],
                                       atol=atol, rtol=0.04 if dtype == torch.bfloat16 else 1e-5)
            caches = [out.cache for out in outs]
            assert caches[0].get_seq_length() == caches[1].get_seq_length() == end
        if dtype == torch.float32:
            kwargs = {"attention_mask": mask, "max_new_tokens": 3, "do_sample": False, "num_beams": 2}
            torch.testing.assert_close(candidate.generate(ids, **kwargs), original.generate(ids, **kwargs))


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_dory_scaling_matches_reference(dtype):
    torch.manual_seed(73)
    original, candidate = models_for(config("dory"), "eager", dtype)
    ids = torch.tensor([[3, 8, 4, 2, 6, 5], [0, 0, 5, 7, 6, 9]])
    mask = ids.ne(0)
    with torch.inference_mode():
        expected = original(ids, attention_mask=mask, use_cache=False).logits
        actual = candidate(ids, attention_mask=mask, use_cache=False).logits
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def save_release(path, family, **settings):
    c = config(family, **settings)
    ref, _ = models_for(c, "eager")
    if family == "ergo":
        # Upstream can write Amazon's names and transposed matrices directly.
        ref.save_pretrained(path, save_original_format=True)
    else:
        path.mkdir()
        state = ref.state_dict()
        names = release_names(c)
        save_file({names.get(k, k): v for k, v in state.items()}, path / "model.safetensors", metadata={"format": "pt"})
        data = c.to_dict()
        data["layer_types"] = [half for kind in c.layer_types for half in (kind, "mlp")]
        for key in ("num_hidden_layers", "n_input_layers", "n_recurrent_layers", "n_output_layers"):
            data[key] *= 2
        (path / "config.json").write_text(json.dumps(data))
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=Tokenizer(models.WordLevel({str(i): i for i in range(64)}, unk_token="0")),
                                        bos_token="1", pad_token="0", eos_token="2")
    tokenizer.save_pretrained(path)
    return ref


@pytest.mark.parametrize("family,definition", [("dory", DoryQModel), ("ergo", ErgoQModel)])
def test_release_schema_and_two_roundtrips(tmp_path, family, definition):
    ref = save_release(tmp_path / "source", family)
    # The reference model keeps the published spellings; the port registers the
    # canonical vocabulary. Compare the same logical slot after translation.
    reference_state = {
        canonicalize_checkpoint_key(name): value for name, value in ref.state_dict().items()
    }
    folder = tmp_path / "source"
    for i in range(2):
        model, info = definition.loader.load(
            folder, attn_implementation="eager", output_loading_info=True
        )
        model = model.eval()
        assert not info["missing_keys"], info["missing_keys"]
        assert not info["unexpected_keys"], info["unexpected_keys"]
        for key, weight in model.state_dict().items():
            torch.testing.assert_close(weight, reference_state[key], rtol=0, atol=0)
        ids = torch.tensor([[3, 5, 4]])
        with torch.inference_mode():
            torch.testing.assert_close(model(ids).logits, ref(ids).logits, atol=2e-6, rtol=1e-5)
        folder = tmp_path / f"roundtrip-{i}"
        model.save(folder)


@pytest.mark.parametrize("device", ["cpu", "cuda:1"])
def test_mxfp4_experts_decode_signed_nibbles_and_scales(device):
    if device == "cuda:1" and torch.cuda.device_count() < 2:
        pytest.skip("requires a non-current GPU")
    from gptqmodel.models.ports.ergo.modeling_ergo import ErgoExperts

    c = config("ergo", expert_format="mxfp4")
    layer = ErgoExperts(c).to(device)
    layer.up.fill_(0xDC)
    layer.up_scale.fill_(128)
    layer.up[1, 0, 0] = 0x17
    layer.up_scale[1, 0, 0] = 126
    layer.up_scale[1, 2, 0] = 0
    layer.up_scale[1, 3, 0] = 255
    if device == "cuda:1":
        with torch.cuda.device(0):
            w = layer._matrix("up", 1, torch.float32)
            assert torch.cuda.current_device() == 0
    else:
        w = layer._matrix("up", 1, torch.float32)
    assert w.device == layer.up.device
    torch.testing.assert_close(w[:4, 0].cpu(), torch.tensor([3., 0.25, -1., -1.5]))
    torch.testing.assert_close(w[:4, 1].cpu(), torch.tensor([-4., -6., -4., -6.]))
    torch.testing.assert_close(
        w[:2, 2].cpu(), torch.tensor([-2.0, -3.0]) * 2.0**-127, rtol=0, atol=0,
    )
    assert torch.isnan(w[:, 3]).all()


@pytest.mark.parametrize("offload", [False, True])
@pytest.mark.parametrize("family", ["dory", "ergo"])
def test_plain_awq_public_pack_and_reload(tmp_path, family, offload):
    from gptqmodel import (
        BACKEND,
        CalibrationConfig,
        DtypeConfig,
        EagerAttn,
        GPTQModel,
        PlacementConfig,
        QuantizeConfig,
    )
    from gptqmodel.nn_modules.qlinear import BaseQuantLinear
    from gptqmodel.quantization import FORMAT, METHOD

    source = tmp_path / "source"
    reference = save_release(source, family)
    reference_state = {
        canonicalize_checkpoint_key(name): value for name, value in reference.state_dict().items()
    }
    settings = QuantizeConfig(bits=4, group_size=16, placement=PlacementConfig(device="cpu"), desc_act=False, method=METHOD.AWQ,
                              format=FORMAT.GEMM, fallback=None, offload=OffloadConfig(enabled=offload, path=str(tmp_path / 'offload')))
    wrapper = GPTQModel.load(str(source), quantization=settings, backend=BACKEND.TORCH,
                             attn=EagerAttn(), dtypes=DtypeConfig(compute=torch.float16))
    if offload:
        from gptqmodel.weight_loader.source import materialize_all_meta_from_source

        materialize_all_meta_from_source(wrapper.model, wrapper.checkpoint_source)
        for name, weight in wrapper.model.state_dict().items():
            torch.testing.assert_close(weight, reference_state[name].to(weight), atol=0, rtol=0)
    plan = wrapper.module_plan()
    for layer in wrapper.model.model.layers:
        for name, _ in layer.named_parameters():
            assert plan.find(name.removesuffix(".weight")) is not None
        assert not wrapper.awq_fold_declarations(layer)
    inputs = [{"input_ids": [1, 4, 6, 9, 7, 3, 5, 8] * 4, "attention_mask": [1] * 32},
              {"input_ids": [3, 4, 8, 2, 9, 6, 7, 4] * 4, "attention_mask": [1] * 32}]
    expected = {name for name, module in wrapper.model.named_modules() if isinstance(module, torch.nn.Linear)
                and name.startswith("model.layers.")
                and not name.endswith((".gate.linear", ".router.linear"))}
    wrapper.quantize(CalibrationConfig(dataset=inputs, concat_size=None, min_length=1, batch_size=1),
                     backend=BACKEND.TORCH)
    packed = {n for n, module in wrapper.model.named_modules() if isinstance(module, BaseQuantLinear)}
    assert packed == expected
    ids = torch.tensor([[1, 4, 5]])
    with torch.inference_mode():
        expected_logits = wrapper.model(ids, use_cache=False).logits
    wrapper.save(str(tmp_path / "packed"))
    restored = GPTQModel.load(str(tmp_path / "packed"), backend=BACKEND.AWQ_TORCH, placement=PlacementConfig(device="cpu"),
                              dtypes=DtypeConfig(compute=torch.float16), attn=EagerAttn())
    with torch.inference_mode():
        torch.testing.assert_close(restored.model(ids, use_cache=False).logits, expected_logits, atol=0.002, rtol=0.01)


def test_sparse_outputs_and_public_mxfp4_checkpoint(tmp_path):
    from gptqmodel.models.ports.ergo.checkpoint import release_weights

    torch.manual_seed(408)
    c = config("ergo", expert_format="mxfp4")
    packed = ErgoQModel.loader.build(c, attn_implementation="eager").eval()
    experts = packed.model.layers[1].mlp.experts
    for direction in ("up", "down"):
        getattr(experts, direction).random_(0, 256)
        getattr(experts, direction + "_scale").random_(118, 122)
    state = packed.state_dict()
    release = {key: state[name].T.contiguous() if transpose else state[name]
               for name, key, transpose in release_weights(c)}
    save_file(release, tmp_path / "model.safetensors")
    cfg = c.to_dict()
    cfg.pop("expert_format")
    cfg["quantization_config"] = {"quant_method": "mxfp4"}
    (tmp_path / "config.json").write_text(json.dumps(cfg))
    restored = ErgoQModel.loader.load(tmp_path, attn_implementation="eager").eval()
    # Compare against a float model after expanding the original block representation
    # with a scalar E2M1 lookup, independently of the port's per-expert reader.
    ref = ReferenceErgo(ReferenceErgoConfig.from_dict(config("ergo").to_dict(), attn_implementation="eager")).eval()
    # ``state`` is canonical; the reference model keeps the released spellings.
    dense = {canonicalize_checkpoint_key(name): value for name, value in state.items()}
    levels = torch.tensor([0., 0.5, 1., 1.5, 2., 3., 4., 6., -0., -0.5, -1., -1.5, -2., -3., -4., -6.])
    for direction in ("up", "down"):
        key = "model.layers.1.mlp.experts." + direction
        data, scale = dense[key], dense.pop(key + "_scale")
        channels = torch.arange(data.size(-1) * 2)
        nibble = ((data[..., channels // 2] >> (4 * (channels % 2))) & 15).long()
        dense[key] = (levels[nibble] * 2.0 ** (scale[..., channels // 32].int() - 127)).transpose(1, 2)
    ref.load_state_dict(
        {name: dense[canonicalize_checkpoint_key(name)] for name in ref.state_dict()},
        strict=True,
    )
    ids = torch.tensor([[4, 2, 5, 7]])
    with torch.inference_mode():
        got = restored(ids, output_router_logits=True, labels=ids)
        expected = ref(ids, output_router_logits=True, labels=ids)
        torch.testing.assert_close(got.logits, expected.logits, atol=2e-6, rtol=1e-5)
        torch.testing.assert_close(got.router_logits[0], expected.router_logits[0], atol=1e-6, rtol=1e-5)
        torch.testing.assert_close(got.loss, expected.loss)


def test_dory_publisher_layout_matches_meta_weight_inventory():
    cfg = DoryConfig(vocab_size=131072, hidden_size=2560, num_hidden_layers=72, n_input_layers=16,
                     n_recurrent_layers=40, n_output_layers=16,
                     layer_types=[x for i in range(36)
                                  for x in ("full_attention" if i % 4 == 3 else "sliding_attention", "mlp")])
    with torch.device("meta"):
        model = DoryQModel.loader.build(cfg)
    mapping = release_names(cfg)
    names = {mapping.get(name, name): tuple(value.shape) for name, value in model.state_dict().items()}
    assert names["backbone.layers.16.mixer.q_proj.weight"] == (4096, 2560)
    assert names["backbone.layers.71.mixer.down_proj.weight"] == (2560, 7168)
    assert names["backbone.layers.70.attn_alpha"] == names["backbone.layers.71.mlp_alpha"] == (2560,)
    assert names["lm_head.logit_scale"] == (131072,)
    assert len(names) == 36 * 14 + 3


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_ergo_router_and_moe_match_reference(dtype):
    from transformers.models.ergo.modeling_ergo import ErgoMoE as ReferenceMoE
    from transformers.models.ergo.modeling_ergo import ErgoTopkRouter as ReferenceRouter

    from gptqmodel.models.ports.ergo.modeling_ergo import ErgoMoE, ErgoTopkRouter

    settings = config("ergo")
    reference_config = ReferenceErgoConfig.from_dict(settings.to_dict())
    torch.manual_seed(0)
    router = ErgoTopkRouter(settings)
    reference_router = ReferenceRouter(reference_config)
    with torch.no_grad():
        router.linear.weight.normal_(0, 0.1)
        router.e_score_correction_bias.normal_(0, 0.1)
        reference_router.linear.weight.copy_(router.linear.weight)
        reference_router.e_score_correction_bias.copy_(router.e_score_correction_bias)
    hidden = torch.randn(4, settings.hidden_size, generator=torch.Generator().manual_seed(2), dtype=dtype)
    with torch.inference_mode():
        logits, weights, selected = router(hidden)
        reference_logits, reference_weights, reference_selected = reference_router(hidden)
    torch.testing.assert_close(logits, reference_logits, atol=0, rtol=0)
    torch.testing.assert_close(weights, reference_weights, atol=0, rtol=0)
    assert torch.equal(selected, reference_selected)

    torch.manual_seed(1)
    moe = ErgoMoE(settings)
    reference_moe = ReferenceMoE(reference_config)
    with torch.no_grad():
        for parameter in moe.parameters():
            parameter.normal_(0, 0.1)
        reference_moe.gate.linear.weight.copy_(moe.router.linear.weight)
        reference_moe.gate.e_score_correction_bias.copy_(moe.router.e_score_correction_bias)
        reference_moe.experts.up_proj.copy_(moe.experts.up)
        reference_moe.experts.down_proj.copy_(moe.experts.down)
        reference_moe.experts.post_expert_norm.weight.copy_(moe.experts.post_expert_norm.weight)
        reference_moe.shared_experts.up_proj.weight.copy_(moe.shared_experts.up.weight)
        reference_moe.shared_experts.down_proj.weight.copy_(moe.shared_experts.down.weight)
        reference_moe.shared_experts.norm.weight.copy_(moe.shared_experts.norm.weight)
    moe, reference_moe = moe.to(dtype), reference_moe.to(dtype)
    hidden = torch.randn(2, 5, settings.hidden_size, generator=torch.Generator().manual_seed(3), dtype=dtype)
    with torch.inference_mode():
        expected = reference_moe(hidden)
        actual = moe(hidden)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)


@pytest.mark.parametrize("backend", ["eager", "sdpa"])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_ergo_half_precision_logits_match_reference(backend, dtype):
    torch.manual_seed(73)
    original, candidate = models_for(config("ergo"), backend, dtype)
    ids = torch.tensor([[3, 8, 4, 2, 6, 5], [0, 0, 5, 7, 6, 9]])
    mask = ids.ne(0)
    with torch.inference_mode():
        expected = original(ids, attention_mask=mask, use_cache=False).logits
        actual = candidate(ids, attention_mask=mask, use_cache=False).logits
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
