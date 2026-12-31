# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import json
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

import pytest
import torch
from safetensors.torch import save_file

from gptqmodel.adapter.adapter import Lora
from gptqmodel.adapter.manager import AdapterManager
from gptqmodel.models.base import BaseQModel
from gptqmodel.nn_modules.qlinear.torch import TorchLinear
from gptqmodel.nn_modules.qlinear.torch_awq import AwqTorchLinear
from gptqmodel_torch import BatchingConfig, KVCacheConfig, RadixConfig


def _linear(width=32, *, bias=False):
    module = TorchLinear(4, 32, False, True, 32, width, bias=bias, compile=False)
    module.scales.fill_(1)
    module.qweight.zero_()
    module.qzeros.zero_()
    return module.eval()


def _awq_linear(width=32, *, bias=False):
    module = AwqTorchLinear(bits=4, group_size=32, desc_act=False, sym=False,
                            in_features=32, out_features=width, bias=bias,
                            dtype=torch.float16, register_buffers=True)
    module.scales.fill_(0.125)
    module.qweight.fill_(0x22222222)
    module.qzeros.fill_(0x11111111)
    module.post_init()
    return module.eval()


def _lora(value):
    return Lora(rank=1, lora_A=torch.ones(32, 1), lora_B=torch.full((1, 32), float(value)))


def test_concurrent_scopes_and_nested_restore():
    model = torch.nn.Sequential(_linear())
    manager = AdapterManager(model)
    x = torch.ones(2, 32)
    base = model(x)
    for name in ("1", "2"):
        manager.register(name, {"0": _lora(int(name))}, dtype=x.dtype)
    barrier = Barrier(2, timeout=10)

    def run(name):
        with manager.use(name):
            barrier.wait()
            with manager.use(None):
                torch.testing.assert_close(model(x), base)
            with pytest.raises(RuntimeError), manager.use("1"):
                raise RuntimeError("cancelled")
            torch.testing.assert_close(model(x), base + 32 * int(name))
        assert model[0].adapter is None

    with ThreadPoolExecutor(2) as executor:
        list(executor.map(run, ("1", "2")))
    torch.testing.assert_close(model(x), base)


def test_registration_checks_every_target_before_binding():
    model = torch.nn.Sequential(_linear(), _linear())
    manager = AdapterManager(model)
    bad = _lora(1)
    bad.lora_B = torch.zeros(1, 31)
    with pytest.raises(ValueError, match="lora_B"):
        manager.register("a", {"0": _lora(1), "1": bad}, dtype=torch.float32)
    assert vars(model[0])["adapter"] is None
    good = _lora(1)
    manager.register("a", {"0": good}, dtype=torch.float32)
    good.lora_B.zero_()
    with manager.use("a"):
        manager.unload("a")
        assert model[0].adapter.lora_B.sum().item() == 32
    with pytest.raises(KeyError), manager.use("a"):
        pytest.fail("unexpected selection")


def test_generate_scopes_loaded_peft_without_double_scaling(tmp_path):
    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.self_attn = torch.nn.Module()
            self.self_attn.q = _linear()

        def generate(self, inputs, **kwargs):
            assert "adapters" not in kwargs
            return self.self_attn.q(inputs)

    model = BaseQModel.__new__(BaseQModel)
    torch.nn.Module.__init__(model)
    model.model = Model()
    model.tokenizer = None
    (tmp_path / "adapter_config.json").write_text(json.dumps({
        "r": 1, "lora_alpha": 3, "target_modules": ["q_proj"],
    }))
    save_file({
        "base_model.model.self_attn.q_proj.lora_A.weight": torch.ones(1, 32),
        "base_model.model.self_attn.q_proj.lora_B.weight": torch.ones(32, 1),
    }, str(tmp_path / "adapter_model.safetensors"))
    model.adapters.load("a", str(tmp_path), targets=["self_attn.q"], dtype=torch.float32)
    x = torch.ones(2, 32)
    base = model.model.self_attn.q(x)
    torch.testing.assert_close(model.generate(x, adapters="a"), base + 96)
    torch.testing.assert_close(model.generate(x, adapters={"a": -0.25}), base - 24)
    torch.testing.assert_close(model.generate(x), base)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires a GPU"))])
@pytest.mark.parametrize("linear", [_linear, _awq_linear])
def test_segmented_projection_matches_independent_requests_and_restores_scope(device, linear):
    model = torch.nn.Sequential(linear()).to(device)
    manager = AdapterManager(model)
    for name, value in (("left", 1), ("right", -2)):
        manager.register(name, {"0": _lora(value)}, dtype=torch.float32)
    x = torch.arange(5 * 32, device=device, dtype=torch.float32).reshape(5, 32) / 16
    base = model(x)
    segments = [("left", 1), ("left", 1), (None, 1), ("right", 1), ("left", 1)]
    gains = x.new_tensor([1, 1, 0, -2, 1])[:, None]
    with manager.use("right"):
        output = manager.project_segments("0", x, segments)
        torch.testing.assert_close(output, base + x.sum(-1, keepdim=True) * gains)
        with pytest.raises(ValueError, match="row count"):
            manager.project_segments("0", x, segments[:-1])
        torch.testing.assert_close(model(x), base - 2 * x.sum(-1, keepdim=True))
    torch.testing.assert_close(model(x), base)


def test_binding_rejects_a_different_locked_activation_dtype():
    model = torch.nn.Sequential(_linear())
    model(torch.ones(1, 32))
    manager = AdapterManager(model)
    with pytest.raises(ValueError, match="locked"):
        manager.register("bad", {"0": _lora(1)}, dtype=torch.float16)
    assert vars(model[0])["adapter"] is None


def _adapter_dispatch(capacity=4, device="cpu", **kwargs):
    from types import SimpleNamespace

    from gptqmodel_torch.dispatch import ContinuousDispatch

    model = torch.nn.Sequential(_linear()).to(device)
    model[0].scales.zero_()
    manager = AdapterManager(model)
    for name, value in (("left", 1), ("right", 2)):
        manager.register(name, {"0": _lora(value)}, dtype=torch.float32)
    calls = []

    def forward(input_ids, attention_mask, cache, **unused):
        calls.append(tuple(input_ids.shape))
        # Each token contributes its ID plus the selected adapter gain.
        unit = torch.nn.functional.one_hot(torch.zeros_like(input_ids), 32).float()
        values = (input_ids + model(unit)[..., 0])[:, None, :, None]
        _, history = cache.update(values, values, 0)
        if attention_mask.ndim == 4:
            history = history.masked_fill(attention_mask.transpose(-1, -2) < 0, 0)
        score = history.sum((1, 2, 3))
        return SimpleNamespace(logits=torch.nn.functional.one_hot(score.long() % 32, 32)[:, None])

    engine = ContinuousDispatch(
        forward, device=device, dtype=torch.float32, batching=BatchingConfig(max_batch_size=4), kv=KVCacheConfig(backend="paged", tokens_per_page=2, attn="gather", radix=RadixConfig(max_pages=capacity)),
         adapter_manager=manager, **kwargs,
    )
    return engine, manager, calls


@pytest.mark.parametrize("capacity", [0, 1, 8])
def test_adapter_cohorts_and_radix_keys(capacity):
    engine, manager, calls = _adapter_dispatch(capacity)
    prompt = [1, 2, 3]
    with manager.use("right"):
        for ident, name in enumerate(("left", "right", None, "left")):
            engine.submit(ident, prompt, max_new_tokens=1, adapters=name)
        assert engine.step() == []
        assert calls == [(2, 1), (1, 1), (1, 1)]
        assert engine.step() == []
        assert engine.step() == [(0, 9, True), (1, 12, True), (2, 6, True), (3, 9, True)]
    assert engine.cache_stats().prefix_pages <= capacity
    if capacity == 8:
        engine.submit(4, [1, 2, 9], max_new_tokens=1, adapters="right")
        assert engine.step() == [(4, 18, True)]
        assert engine.cache_stats().reused_tokens == 2
        manager.unload("right")
        manager.register("right", {"0": _lora(3)}, dtype=torch.float32)
        engine.submit(5, prompt, max_new_tokens=1, adapters="right")
        assert engine.step() == []
        assert engine.step() == []
        assert engine.step() == [(5, 15, True)]
        assert engine.cache_stats().reused_tokens == 2


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires a GPU"))])
def test_batcher_snapshots_registration_before_worker_admission(device):
    from gptqmodel_torch.dispatch import ContinuousBatcher

    engine, manager, _ = _adapter_dispatch(device=device)
    with ContinuousBatcher(engine) as batcher:
        with engine._lock:
            old = batcher.submit([1, 2, 3], max_new_tokens=2, adapters="left")
            manager.unload("left")
            manager.register("left", {"0": _lora(3)}, dtype=torch.float32)
            new = batcher.submit([1, 2, 3], max_new_tokens=2, adapters="left")
        assert old.result(timeout=10) == [9, 19]
        assert new.result(timeout=10) == [15, 1]
        assert batcher.submit([1, 2, 3], max_new_tokens=1, adapters="left").result(timeout=10) == [15]


def test_reject_unknown_or_unsupported_adapter_before_admission():
    from gptqmodel_torch.dispatch import ContinuousDispatch

    bare = ContinuousDispatch(None, device="cpu", dtype=torch.float32)
    with pytest.raises(ValueError, match="adapter manager"):
        bare.submit(1, [1], max_new_tokens=1, adapters="left")
    engine, _, _ = _adapter_dispatch()
    with pytest.raises(KeyError):
        engine.submit(1, [1], max_new_tokens=1, adapters="unknown")
    with pytest.raises(ValueError, match="text-only"):
        engine.submit(1, [1], max_new_tokens=1, adapters="left", processor_inputs={})
    assert engine.step() == []


def test_exact_prefill_and_partial_root_are_private_to_registration():
    engine, _, calls = _adapter_dispatch(exact_text_prefill=True, model_masks=True)
    for ident, name in enumerate(("left", "right", "left", None)):
        engine.submit(ident, [1, 2, 3], max_new_tokens=1, adapters=name)
    assert engine.step() == [(0, 9, True), (1, 12, True), (2, 9, True), (3, 6, True)]
    assert calls == [(1, 3)] * 3

    engine, _, _ = _adapter_dispatch()
    engine.submit(0, [1, 2], max_new_tokens=1, adapters="left")
    assert engine.step() == []
    assert engine.step() == [(0, 5, True)]
    engine.submit(1, [1, 3], max_new_tokens=1, adapters="right")
    engine.submit(2, [1, 3], max_new_tokens=1, adapters="left")
    assert engine.step() == [(2, 6, True)]
    assert engine.step() == [(1, 8, True)]
    assert engine.cache_stats().reused_tokens == 1


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires a GPU"))])
def test_weighted_mixed_rank_cancels_before_narrowing(device):
    model = torch.nn.Sequential(_linear(), _linear()).to(device)
    manager = AdapterManager(model)
    first = _lora(2048)
    first._lora_scale_folded = False
    first.lora_scale = 2.0
    second = Lora(rank=2, lora_A=torch.ones(32, 2), lora_B=torch.full((2, 32), 1024.0))
    manager.register("a", {"0": first, "1": _lora(1)}, dtype=torch.float16)
    manager.register("b", {"0": second}, dtype=torch.float16)
    x = torch.ones(3, 32, device=device, dtype=torch.float16)
    base = model[0](x)
    other = model[1](x)
    weights = {"b": -2, "a": 1}
    with manager.use(weights):
        torch.testing.assert_close(model[0](x), base)
        torch.testing.assert_close(model[1](x), other + 32)
        with manager.use({"a": 0.25, "b": -0.25}):
            torch.testing.assert_close(model[0](x), (base.float() + 16384).half())
            torch.testing.assert_close(model[1](x), other + 8)
    torch.testing.assert_close(model[0](x), base)
    out = manager.project_segments("0", x, [(weights, 2), ({"a": 0.125}, 1)])
    torch.testing.assert_close(out[:2], base[:2])
    torch.testing.assert_close(out[2:], (base[2:].float() + 16384).half())


def test_weighted_adapter_identity_and_bad_inputs():
    engine, manager, _ = _adapter_dispatch()
    assert manager.snapshot({"left": 1, "right": 0}) is manager.snapshot("left")
    assert manager.snapshot({"left": 0}) is manager.snapshot(None)
    for weights in (
        {}, {0: 1}, {"left": True}, {"left": float("inf")}, {"left": float("nan")},
        {"left": "0.1"}, {"left": 10**400}, {"left": 1e-50},
    ):
        with pytest.raises(ValueError):
            engine.submit(1, [0], max_new_tokens=1, adapters=weights)
    with pytest.raises(KeyError):
        manager.snapshot({"unknown": 0})
    assert engine.step() == []


def test_weighted_registrations_group_and_reuse_only_matching_prefixes():
    engine, manager, calls = _adapter_dispatch(capacity=8)
    weights = {"left": 0.5, "right": 0.75}
    for ident, selection in enumerate((weights, dict(reversed(weights.items())), {"left": 1, "right": 1})):
        engine.submit(ident, [1, 2, 3], max_new_tokens=1, adapters=selection)
    weights.clear()
    assert engine.step() == []
    assert calls == [(2, 1), (1, 1)]
    assert engine.step() == []
    assert engine.step() == [(0, 12, True), (1, 12, True), (2, 15, True)]
    same = {"left": 0.5, "right": 0.75}
    engine.submit(3, [1, 2, 4], max_new_tokens=1, adapters=same)
    assert engine.step() == [(3, 13, True)]
    assert engine.cache_stats().reused_tokens == 2
    manager.unload("right")
    manager.register("right", {"0": _lora(6)}, dtype=torch.float32)
    engine.submit(4, [1, 2, 3], max_new_tokens=1, adapters=same)
    assert engine.step() == []
    assert engine.step() == []
    assert engine.step() == [(4, 21, True)]
    assert engine.cache_stats().reused_tokens == 2


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires a GPU"))])
def test_weighted_worker_pins_each_registration(device):
    from gptqmodel_torch.dispatch import ContinuousBatcher

    engine, manager, _ = _adapter_dispatch(device=device)
    with ContinuousBatcher(engine) as batcher:
        mix = {"left": 0.5, "right": 0.75}
        with engine._lock:
            old = batcher.submit([1, 2, 3], max_new_tokens=2, adapters=mix)
            manager.unload("right")
            manager.register("right", {"0": _lora(6)}, dtype=torch.float32)
            new = batcher.submit([1, 2, 3], max_new_tokens=2, adapters=mix)
            mix.clear()
        assert old.result(timeout=10) == [12, 26]
        assert new.result(timeout=10) == [21, 15]


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires a GPU"))])
@pytest.mark.parametrize("linear", [_linear, _awq_linear])
@pytest.mark.parametrize("family", ["gemma", "llama", "mistral", "qwen2", "qwen3"])
@torch.no_grad()
def test_mixed_lora_single_forward_and_independent_radix_roots(device, family, linear):
    from types import SimpleNamespace

    from gptqmodel.models.ports.native.gemma.modeling_gemma import GemmaConfig, GemmaForCausalLM
    from gptqmodel.models.ports.native.llama.modeling_llama import LlamaConfig, LlamaForCausalLM
    from gptqmodel.models.ports.native.mistral.modeling_mistral import MistralConfig, MistralForCausalLM
    from gptqmodel.models.ports.native.qwen2.modeling_qwen2 import Qwen2Config, Qwen2ForCausalLM
    from gptqmodel.models.ports.native.qwen3.modeling_qwen3 import Qwen3Config, Qwen3ForCausalLM

    torch.manual_seed(77)
    config_cls, model_cls = {
        "gemma": (GemmaConfig, GemmaForCausalLM),
        "llama": (LlamaConfig, LlamaForCausalLM),
        "mistral": (MistralConfig, MistralForCausalLM),
        "qwen2": (Qwen2Config, Qwen2ForCausalLM),
        "qwen3": (Qwen3Config, Qwen3ForCausalLM),
    }[family]
    config = config_cls(vocab_size=64, hidden_size=32, num_hidden_layers=1, intermediate_size=32,
                        num_attention_heads=4, num_key_value_heads=2, head_dim=8)
    config._attn_implementation = "eager"
    model = model_cls(config).eval()
    block = model.model.layers[0]
    # GQA has fewer KV channels, and Qwen2 also has a projection bias.
    block.self_attn.v = linear(16, bias=block.self_attn.v.bias is not None)
    if block.self_attn.v.bias is not None:
        block.self_attn.v.bias.copy_(torch.linspace(-0.2, 0.2, 16))
    block.mlp.down = linear()
    model.to(device)
    manager = AdapterManager(model)
    wrapper = SimpleNamespace(model=model, forward=model, adapters=manager, kv_config=None)
    for name, path in (("a", "self_attn.v"), ("b", "mlp.down")):
        width = block.get_submodule(path).out_features
        adapter = Lora(rank=2, lora_A=torch.randn(32, 2) / 8, lora_B=torch.randn(2, width) / 8)
        manager.register(name, {f"model.layers.0.{path}": adapter}, dtype=torch.float32)
    prompt = [1, 2, 3]
    selections = ("a", None, "b", {"a": -1, "b": 0.5})
    references = []
    for selection in selections:
        with manager.use(selection):
            references.append(model(input_ids=torch.tensor([prompt], device=device)).logits[0, -1])
    expected = torch.stack(references)
    assert not torch.allclose(expected[0], expected[1])
    assert not torch.allclose(expected[2], expected[1])
    calls = []
    hook = model.register_forward_hook(lambda _, args, output: calls.append(output.logits[:, -1].clone()))
    engine = BaseQModel.continuous_dispatch(wrapper, kv=KVCacheConfig(backend="paged", tokens_per_page=2, radix=RadixConfig()), group_adapters=True)
    for ident, selection in enumerate(selections):
        engine.submit(ident, prompt, adapters=selection, max_new_tokens=1)
    assert engine.step() == []
    assert engine.step() == []
    result = engine.step()
    assert len(calls) == 3
    torch.testing.assert_close(calls[-1], expected, rtol=1e-4, atol=1e-5)
    assert [token for _, token, _ in result] == expected.argmax(-1).tolist()
    assert engine.cache_stats().prefix_pages == 8  # one complete page and one partial tail per registration
    for ident, selection in enumerate(reversed(selections)):
        engine.submit(ident, prompt, adapters=selection, max_new_tokens=2)
    assert len(engine.step()) == 4
    assert len(calls) == 4
    torch.testing.assert_close(calls[-1], expected.flip(0), rtol=1e-4, atol=1e-5)
    assert engine.cache_stats().reused_tokens == 8
    assert len(engine.step()) == 4
    stats = engine.cache_stats()
    assert stats.text_forwards == stats.mixed_adapter_forwards == len(calls) == 5
    assert stats.mixed_adapter_rows == 5 * len(selections)
    hook.remove()
    for row, selection in enumerate(reversed(selections)):
        with manager.use(selection):
            tokens = prompt + [expected.flip(0)[row].argmax().item()]
            logits = model(input_ids=torch.tensor([tokens], device=device)).logits[0, -1]
        torch.testing.assert_close(calls[-1][row], logits, rtol=1e-4, atol=1e-5)


def test_mixed_adapter_opt_in_unverified_model_falls_back_to_registration_groups():
    engine, _, calls = _adapter_dispatch(group_adapters=True)
    for name in ("left", "right"):
        engine.submit(name, [1], adapters=name, max_new_tokens=1)
    assert engine.step() == [("left", 2, True), ("right", 3, True)]
    assert calls == [(1, 1), (1, 1)]
    stats = engine.cache_stats()
    assert stats.text_forwards == len(calls)
    assert stats.mixed_adapter_forwards == stats.mixed_adapter_rows == 0


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires a GPU"))])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_awq_segmented_bias_rounds_before_lora(device, dtype):
    layer = _awq_linear(bias=True).to(device)
    # A base of four plus half an ULP rounds to four before the update.
    layer.bias = torch.full((32,), 2 * torch.finfo(dtype).eps, device=device, dtype=torch.float32)
    manager = AdapterManager(torch.nn.Sequential(layer))
    manager.register("cancel", {"0": _lora(-0.125)}, dtype=dtype)
    x = torch.ones(3, 32, dtype=dtype, device=device)
    result = manager.project_segments("0", x, [(None, 1), ("cancel", 1), ({"cancel": 0.5}, 1)])
    expected = x.new_tensor([4, 0, 2])[:, None].expand_as(x)
    torch.testing.assert_close(result, expected, rtol=0, atol=0)
