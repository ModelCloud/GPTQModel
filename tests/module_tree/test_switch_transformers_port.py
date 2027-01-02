# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import hashlib
import json
from pathlib import Path

import pytest
import torch

from gptqmodel import (
    AWQConfig,
    CalibrationConfig,
    DtypeConfig,
    EagerAttn,
    GPTQConfig,
    GPTQModel,
    HubConfig,
    OffloadConfig,
    PlacementConfig,
)
from gptqmodel.models.definitions.switch_transformers import SwitchTransformersFeaturesQModel, SwitchTransformersQModel
from gptqmodel.models.module_plan import ModulePlan
from gptqmodel.models.ports.switch_transformers.checkpoint import checkpoint_key
from gptqmodel.models.ports.switch_transformers.configuration import SwitchTransformersConfig
from gptqmodel.models.ports.switch_transformers.modeling import (
    SwitchRouter,
    SwitchSparseMLP,
    SwitchTransformersForConditionalGeneration,
    SwitchTransformersModel,
)
from gptqmodel.utils.backend import BACKEND
from gptqmodel_torch.tokenization.legacy_t5 import T5Tokenizer


RELEASE = Path(__file__).resolve().parents[1] / "fixtures/ports/switch_transformers/config.json"
SETTINGS = {
    "vocab_size": 64, "d_model": 32, "d_ff": 48, "d_kv": 8, "num_heads": 4,
    "num_layers": 2, "num_decoder_layers": 2, "num_sparse_encoder_layers": 1,
    "num_sparse_decoder_layers": 1, "num_experts": 2, "expert_capacity": 16, "dropout_rate": 0.0,
    "decoder_start_token_id": 0, "router_bias": True,
}
ATTN = {f"{kind}.{projection}" for kind in ("self_attn", "cross_attn") for projection in ("q", "k", "v", "out")}


@pytest.mark.parametrize("model_class, definition", [
    (SwitchTransformersModel, SwitchTransformersFeaturesQModel),
    (SwitchTransformersForConditionalGeneration, SwitchTransformersQModel),
])
def test_released_switch_module_plan(model_class, definition):
    config = SwitchTransformersConfig.from_dict(json.loads(RELEASE.read_text()))
    with torch.device("meta"):
        model = model_class(config)
    # The released ZIP contains 440 entries, including two token embedding
    # aliases. The standalone feature checkpoint also omits the vocabulary head.
    owners = {key: list(value.shape) for key, value in model.state_dict().items()}
    digest = hashlib.sha256(json.dumps(owners, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    if model_class is SwitchTransformersModel:
        assert len(owners) == 437 and model.get_output_embeddings() is None
        assert digest == "2a843639821101c9a4fb5ae29e700e2f21a0898f4ddab6624e24f043985a7666"
    else:
        assert len(owners) == 438
        assert digest == "a25ab76d15de10b4959eea0a3a75be43d98a5add3af0b9b6579c19af130a309d"
    for stack in (model.encoder, model.decoder):
        assert [i for i, layer in enumerate(stack.layers) if isinstance(layer.mlp, SwitchSparseMLP)] == list(
            range(1, 12, 2)
        )
    wrapper = object.__new__(definition)
    plan = ModulePlan.from_tree(wrapper.module_tree)
    for index, layer in enumerate(model.decoder.layers):
        leaves = {name.rpartition(".")[0] for name in layer.state_dict()}
        assert all(plan.find(name) is not None for name in leaves)
        observed = {name for name in leaves if plan.find(name).quantize}
        mlp = ({"mlp.up", "mlp.down"} if index % 2 == 0 else {
            f"mlp.experts.{expert}.{projection}" for expert in range(8) for projection in ("up", "down")
        })
        assert observed == ATTN | mlp
        assert wrapper.awq_fold_declarations(layer) == []
    assert plan.find("mlp.experts.0.downstream") is None


@torch.inference_mode()
def test_routing_capacity_is_per_sequence_and_ties_go_to_first_expert():
    config = SwitchTransformersConfig(**{**SETTINGS, "expert_capacity": 1})
    router = SwitchRouter(config.decoder).eval()
    states = torch.zeros(2, 4, 32)
    states[:, 0, 0] = states[:, 1, 0] = 3
    states[:, 3, 0] = -3
    router.weight.zero_()
    router.weight[0, 0], router.weight[1, 0] = 1, -1
    router.bias.zero_()
    experts, confidence = router(states.to(torch.bfloat16))
    assert experts.tolist() == [[0, -1, -1, 1], [0, -1, -1, 1]]
    torch.testing.assert_close(confidence[:, 2], torch.full((2,), 0.5, dtype=torch.bfloat16))
    assert confidence[:, 0].min() > confidence[:, 2].max()


@pytest.mark.parametrize("model_class, field", [
    (SwitchTransformersModel, "last_hidden_state"),
    (SwitchTransformersForConditionalGeneration, "logits"),
])
@torch.inference_mode()
def test_switch_matches_independent_reference(model_class, field):
    transformers = pytest.importorskip("transformers", minversion="5.26.0")
    reference_config = transformers.SwitchTransformersConfig(**{**SETTINGS, "expert_capacity": 2})
    reference_config._attn_implementation = "eager"
    reference = getattr(transformers, model_class.__name__)(reference_config).eval()
    config = SwitchTransformersConfig(**{**SETTINGS, "expert_capacity": 2}, attn_implementation="eager")
    model = model_class(config).eval()
    model.load_state_dict({checkpoint_key(key): value for key, value in reference.state_dict().items()}, strict=True)
    source = torch.tensor([[8, 13, 25, 1], [15, 36, 1, 0]])
    target = torch.tensor([[0, 25, 26, 27], [0, 36, 21, 1]])
    arguments = {"input_ids": source, "attention_mask": source.ne(0), "decoder_input_ids": target}
    expected = reference(**arguments, use_cache=False)
    observed = model(**arguments, use_cache=False)
    torch.testing.assert_close(observed[field], expected[field], atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(observed.encoder_last_hidden_state, expected.encoder_last_hidden_state)
    prefix = model(**{**arguments, "decoder_input_ids": target[:, :2]}, use_cache=True)
    cached_args = {**arguments, "decoder_input_ids": target[:, 2:3]}
    cached = model(**cached_args, cache=prefix.cache, use_cache=True)
    reference_memory = reference.encoder(input_ids=source, attention_mask=source.ne(0))
    ref_args = {"encoder_outputs": reference_memory, "attention_mask": source.ne(0)}
    ref_prefix = reference(**ref_args, decoder_input_ids=target[:, :2], use_cache=True)
    ref_cached = reference(
        **ref_args, decoder_input_ids=target[:, 2:3], past_key_values=ref_prefix.past_key_values, use_cache=True
    )
    torch.testing.assert_close(cached[field], ref_cached[field], atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("method", [GPTQConfig, AWQConfig])
@pytest.mark.parametrize("model_class", [SwitchTransformersModel, SwitchTransformersForConditionalGeneration])
def test_switch_native_experts_pack_and_reload(tmp_path, method, model_class):
    with torch.random.fork_rng():
        torch.manual_seed(3)
        dense = model_class(SwitchTransformersConfig(**SETTINGS)).eval()
    source = tmp_path / "assets/model"
    pieces = ["<pad>", "</s>", "<unk>", "▁", *"abcdefghijklmnopqrstuvwxyz"]
    T5Tokenizer(vocab=[(piece, -float(index)) for index, piece in enumerate(pieces)], extra_ids=0).save(source)
    state = dense.state_dict()
    for legacy, canonical in {
        "shared.weight": "encoder.token_embedding.weight",
        "encoder.block.1.layer.1.mlp.experts.expert_1.wi.weight": "encoder.layers.1.mlp.experts.1.up.weight",
        "decoder.block.1.layer.2.mlp.router.classifier.weight": "decoder.layers.1.mlp.router.weight",
    }.items():
        assert checkpoint_key(legacy) == canonical
        state[legacy] = state.pop(canonical)
    # Tied head is recoverable from the shared source key.
    if model_class is SwitchTransformersForConditionalGeneration:
        state.pop("lm_head.weight")
    dense.save(source, state_dict=state)
    options = {'dtypes': DtypeConfig(compute=torch.bfloat16), 'backend': BACKEND.TORCH, 'attn': EagerAttn()}
    quant = method(bits=4, group_size=16, placement=PlacementConfig(device="cpu"), fallback=None, offload=OffloadConfig(enabled=method is GPTQConfig))
    wrapper = GPTQModel.load(tmp_path, quantization=quant, hub=HubConfig(subfolder="assets/model", offline=True), **options)
    rng = torch.Generator().manual_seed(40)
    rows = []
    for _ in range(8):
        source_ids = torch.randint(2, SETTINGS["vocab_size"], (1, 10), generator=rng)
        target_ids = torch.randint(2, SETTINGS["vocab_size"], (1, 10), generator=rng)
        rows.append({"input_ids": source_ids, "attention_mask": torch.ones_like(source_ids), "labels": target_ids})
    wrapper.quantize(CalibrationConfig(dataset=rows, batch_size=1, min_length=1), backend=BACKEND.TORCH)
    destination = tmp_path / "packed"
    wrapper.save(destination)
    restored = GPTQModel.load(destination, placement=PlacementConfig(device="cpu"), hub=HubConfig(offline=True), **options)
    assert type(restored.model) is model_class
    if model_class is SwitchTransformersModel:
        assert not hasattr(restored.model, "lm_head")
    else:
        assert restored.model.lm_head.weight is restored.model.encoder.token_embedding.weight
    expected = {f"decoder.layers.{layer}.{leaf}" for layer in range(2) for leaf in ATTN}
    expected |= {"decoder.layers.0.mlp.up", "decoder.layers.0.mlp.down"}
    expected |= {f"decoder.layers.1.mlp.experts.{expert}.{leaf}"
                 for expert in range(2) for leaf in ("up", "down")}
    names = {name for name, module in restored.model.named_modules() if hasattr(module, "qweight")}
    assert names == expected
    assert isinstance(restored.model.decoder.layers[1].mlp.router, SwitchRouter)
    with torch.inference_mode():
        actual = restored(**rows[0], use_cache=False)
        live = wrapper(**rows[0], use_cache=False)
        field = "last_hidden_state" if model_class is SwitchTransformersModel else "logits"
        assert torch.isfinite(actual[field]).all()
        torch.testing.assert_close(actual[field], live[field], atol=0, rtol=0)
        torch.testing.assert_close(actual.encoder_last_hidden_state, live.encoder_last_hidden_state, atol=0, rtol=0)
