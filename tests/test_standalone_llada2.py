# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import hashlib

import pytest
import torch
from safetensors.torch import save_file

from gptqmodel_torch import BatchingConfig, load_checkpoint
from gptqmodel_torch.checkpoint import checkpoint_tensors, quantize_checkpoint
from gptqmodel_torch.dispatch import _BatchCache
from gptqmodel_torch.llada import StandaloneLlada2
from tests.test_llada2_local_port import AUDITS, VERSIONS, tiny_model
from tests.test_standalone_beam import unpack_weights


_AWQ = {"quant_method": "awq", "bits": 4, "version": "gemm", "group_size": 128}


def _audited_key(name):
    """Map the canonical runtime attention slot to the audited inventory spelling."""
    return (
        name.replace(".mlp.router.", ".mlp.gate.")
        .replace(".self_attn.fused_qkv.", ".attention.qkv.")
        .replace(".self_attn.out.", ".attention.out.")
        .replace(".self_attn.", ".attention.")
    )


@pytest.mark.parametrize("name", AUDITS)
def test_released_packed_projection_layout(name):
    audit = AUDITS[name]
    config = {**audit["config"], "llada_version": audit["llada_version"], "quantization_config": _AWQ}
    with torch.device("meta"):
        model = StandaloneLlada2(config)
    state = model.state_dict()
    source = {key for key in state if not key.endswith((".scales", ".qzeros"))}
    source = {key.removesuffix(".qweight") + ".weight" if key.endswith(".qweight") else key for key in source}
    source = {_audited_key(key) for key in source}
    assert len(source) == audit["key_count"]
    assert hashlib.sha256("\n".join(sorted(source)).encode()).hexdigest() == audit["keys_sha256"]
    layers = model.text_backbone.layers
    assert layers[0].self_attn.fused_qkv.in_features == config["hidden_size"]
    assert layers[0].self_attn.fused_qkv.out_features == config["head_dim"] * (
        config["num_attention_heads"] + 2 * config["num_key_value_heads"]
    )


@pytest.mark.parametrize("version", VERSIONS)
@pytest.mark.parametrize("kind", ["gemm", "gptq_v2"])
@torch.inference_mode()
def test_packed_generation_parity_and_committed_prefix(tmp_path, version, kind):
    reference = tiny_model(version, mask_token_id=35).eval()
    reference.config._attn_implementation = "sdpa"
    source = tmp_path / "source"
    source.mkdir()
    state = reference.state_dict()
    save_file(state, source / "model.safetensors")
    reference.config.to_json_file(source / "config.json")
    packed = tmp_path / "packed"
    rows = [[1, 5, 35, 7, 3, 35], [1, 35, 5, 35, 7, 3]] if kind == "gptq_v2" else None
    quantize_checkpoint(source, packed, group_size=16, checkpoint_format=kind, calibration_data=rows, desc_act=bool(rows))
    tensors = dict(checkpoint_tensors(packed))
    assert sum(name.endswith(".qweight") for name in tensors) == 22
    assert torch.equal(
        tensors["model.layers.1.mlp.router.expert_bias"], state["model.layers.1.mlp.router.expert_bias"],
    )
    from tests.test_standalone_llama import released_state_dict

    reference.load_state_dict(
        released_state_dict(reference, unpack_weights(tensors, kind, 16, torch.float32)), strict=True,
    )
    model = load_checkpoint(packed, dtype=torch.float32)
    ids = torch.tensor([[3, 7, 2, 9, 35, 35]])
    positions = torch.arange(6)[None]
    block_positions = positions // 2
    mask = block_positions[:, None, :, None] >= block_positions[:, None, None, :]
    oracle = reference(ids, attention_mask=mask, use_cache=False).logits
    torch.testing.assert_close(model(ids, attention_mask=mask).logits, oracle, rtol=2e-5, atol=2e-6)

    refiner = model.generation_runner(2, 2)
    active = refiner.block_logits(ids, positions, 4)
    assert refiner.cache.get_seq_length() == 4
    saved = [layer.keys.clone() for layer in refiner.cache.layers]
    changed = ids.clone()
    changed[:, -1] = 8
    changed_oracle = reference(changed, attention_mask=mask, use_cache=False).logits[:, -2:]
    revised = refiner.block_logits(changed, positions, 4)
    assert not torch.equal(active, revised)
    torch.testing.assert_close(revised, changed_oracle, rtol=2e-5, atol=2e-6)
    assert all(torch.equal(layer.keys, keys) for layer, keys in zip(refiner.cache.layers, saved, strict=True))

    options = {"steps": 2, "block_length": 2, "mask_id": 35, "top_k": 1}
    if version == "2.2":
        options["editing_threshold"] = 1.0
    prompts = {"first": [2, 3, 4], "second": [7, 3], "third": [9, 10, 11, 12]}
    expected = {}
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(18)
        for label, prompt in prompts.items():
            value = reference.generate(torch.tensor([prompt]), gen_length=3, eos_id=None, **options)
            expected[label] = value[0, -3:].tolist()
        engine = model.continuous_dispatch(page_size=2, batching=BatchingConfig(max_batch_size=3), generation_kwargs=options)
        engine.submit("first", prompts["first"], max_new_tokens=3)
        engine.submit("second", prompts["second"], max_new_tokens=3)
        assert engine.step() == []
        assert engine.cancel("second")
        engine.submit("second", prompts["second"], max_new_tokens=3)
        engine.submit("third", prompts["third"], max_new_tokens=3)
        events = []
        for _ in range(32):
            events.extend(engine.step())
        assert {label: [token for key, token, _ in events if key == label] for label in prompts} == expected
        assert sum(done for _, _, done in events) == len(prompts)

    if kind == "gptq_v2":
        _assert_radix_prefix(model, options)

    if version == "2.2":
        # The editor can draw RNG even at zero temperature when escaping a loop.
        options.update(editing_threshold=0.0, max_steps_per_block=32)
        generator = torch.Generator().manual_seed(18)
        state_before = generator.get_state()
        expected, edited = {}, False
        for label, prompt in prompts.items():
            local = generator.clone_state()
            expected[label] = model.generate(
                torch.tensor([prompt]), gen_length=3, eos_id=None, generator=local, **options,
            )[0].tolist()
            edited |= not torch.equal(local.get_state(), state_before)
        assert edited
        engine = model.continuous_dispatch(
            page_size=2, batching=BatchingConfig(max_batch_size=3), generation_kwargs={**options, "generator": generator},
        )
        for label, prompt in reversed(prompts.items()):
            engine.submit(label, prompt, max_new_tokens=3)
        events = [event for _ in range(96) for event in engine.step()]
        assert {label: [token for key, token, _ in events if key == label] for label in prompts} == expected
        assert torch.equal(generator.get_state(), state_before)


def _assert_radix_prefix(model, options):
    original = [2, 3, 4, 5, 6]
    multi_block = model.config["llada_version"] == "2.2"
    width = 4 if multi_block else 2
    engine = model.continuous_dispatch(
        page_size=width - 1, batching=BatchingConfig(max_batch_size=1), max_prefix_pages=8, generation_kwargs=options,
    )
    engine.submit("warm", original, max_new_tokens=width + 1)
    assert engine.step() == []
    # The initial prompt has two full blocks. The first draft has already
    # changed, but the active block and its masks must stay out of the index.
    assert [tokens[1:] for _, tokens in engine._prefix] == [
        tuple(original[start:start + width]) for start in range(0, 4, width)
    ]
    for _ in range(32):
        if len(engine._prefix) == 4 // width + 1:
            break
        assert engine.step() == []
    assert engine.cancel("warm")
    page_keys = [tokens[1:] for _, tokens in engine._prefix]
    assert len(page_keys) == 4 // width + 1
    assert page_keys[-1][0] == 6 and options["mask_id"] not in page_keys[-1]

    committed = [token for page in page_keys for token in page]
    frozen = {page: {name: kv.clone() for name, kv in page.layers.items()} for page in engine._prefix.values()}
    observed = []

    def record(_, args, kwargs):
        if isinstance(kwargs.get("cache"), _BatchCache):
            observed.extend(args[0].tolist())

    for prefix, budget, commits in [
        (committed + [7], 5, []),
        ([2, 3, 4, 8, 7], 4, [[2, 3, 4, 8]] if multi_block else [[4, 8]]),
    ]:
        expected = model.generate(torch.tensor([prefix]), gen_length=budget, eos_id=None, **options)[0, -budget:]
        observed.clear()
        engine.submit("reuse", prefix, max_new_tokens=budget)
        with model.register_forward_pre_hook(record, with_kwargs=True):
            assert engine.step() == []
        assert observed == commits
        outputs = [token for _ in range(32) for _, token, _ in engine.step()]
        assert outputs == expected.tolist()
    assert all(torch.equal(page.layers[name], kv) for page, values in frozen.items() for name, kv in values.items())

    if multi_block:
        # Same token IDs and physical page size, with different block attention.
        engine.options["block_length"] = 4
        observed.clear()
        engine.submit("different-blocks", original, max_new_tokens=4)
        with model.register_forward_pre_hook(record, with_kwargs=True):
            assert engine.step() == []
        assert observed == [[2, 3, 4, 5]]
