# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""SqueezeLLM per-weight diagonal Fisher collection tests."""

from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from gptqmodel import OffloadConfig
from gptqmodel import PlacementConfig
from gptqmodel.quantization.squeezellm_grad import (
    SqueezeLLMGradientError,
    collect_model_squeezellm_fishers,
    collect_squeezellm_fishers,
)
from gptqmodel_torch.conv1d import Conv1D


class LinearToyLM(nn.Module):
    def __init__(self, vocab=7, hidden=5, out=4):
        super().__init__()
        self.emb = nn.Embedding(vocab, hidden)
        self.proj = nn.Linear(hidden, out, bias=False)
        self.head = nn.Linear(out, vocab, bias=False)

    def get_input_embeddings(self):
        return self.emb

    def forward(self, input_ids, use_cache=False, **kwargs):
        del use_cache, kwargs
        hidden = self.proj(self.emb(input_ids))
        return SimpleNamespace(logits=self.head(hidden))


class Conv1DToyLM(nn.Module):
    def __init__(self, vocab=7, hidden=5, out=4):
        super().__init__()
        self.emb = nn.Embedding(vocab, hidden)
        self.proj = Conv1D(nf=out, nx=hidden)
        self.head = nn.Linear(out, vocab, bias=False)

    def get_input_embeddings(self):
        return self.emb

    def forward(self, input_ids, use_cache=False, **kwargs):
        del use_cache, kwargs
        hidden = self.proj(self.emb(input_ids))
        return SimpleNamespace(logits=self.head(hidden))


class NestedToyLM(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = nn.Embedding(7, 5)
        self.layers = nn.ModuleList([nn.Module()])
        self.layers[0].proj = nn.Linear(5, 4, bias=False)
        self.lm_head = nn.Linear(4, 7, bias=False)
        self.config = SimpleNamespace()
        self.device = torch.device("cpu")

    def get_input_embeddings(self):
        return self.emb

    def forward(self, input_ids, use_cache=False, **kwargs):
        del use_cache, kwargs
        hidden = self.proj_layer(self.emb(input_ids))
        return SimpleNamespace(logits=self.lm_head(hidden))

    def proj_layer(self, hidden):
        return self.layers[0].proj(hidden)


class FakeQModel:
    def __init__(self, model, config):
        self.model = model
        self.quantize_config = config
        self.lm_head = "lm_head"

    def simple_layer_modules(self, model_config, config):
        del model_config, config
        return [["proj"]]

    def extract_layers_node(self):
        return ["layers"]

    def should_quantize_layer(self, layer, path, index, config):
        del layer, path, index, config
        return True

    def should_quantize_module(self, model, name, module, config):
        del model, module, config
        return name in {"layers.0.proj", "lm_head"}


def _init_weights(model, seed):
    generator = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.normal_(0.0, 0.3, generator=generator)


def _batch(ids, mask=None):
    ids = torch.as_tensor(ids, dtype=torch.long)
    if ids.ndim == 1:
        ids = ids.unsqueeze(0)
    batch = {"input_ids": ids}
    if mask is not None:
        mask = torch.as_tensor(mask, dtype=torch.long)
        if mask.ndim == 1:
            mask = mask.unsqueeze(0)
        batch["attention_mask"] = mask
    return batch


def _oracle_linear_gradient(model, tokens, exclude=()):
    tokens = torch.as_tensor(tokens, dtype=torch.long)
    labels = tokens[1:]
    keep = torch.ones_like(labels, dtype=torch.bool)
    for token_id in exclude:
        keep &= labels != token_id

    emb = model.emb.weight.detach()
    head = model.head.weight.detach()
    weight = model.proj.weight.detach().clone().requires_grad_(True)
    projected = F.linear(emb[tokens], weight)
    logits = F.linear(projected, head)
    loss = F.cross_entropy(
        logits[:-1][keep],
        labels[keep],
        reduction="mean",
    )
    (grad,) = torch.autograd.grad(loss, weight)
    return grad.square()


def _oracle_conv1d_gradient(model, tokens):
    tokens = torch.as_tensor(tokens, dtype=torch.long)
    emb = model.emb.weight.detach()
    head = model.head.weight.detach()
    bias = model.proj.bias.detach()
    weight = model.proj.weight.detach().clone().requires_grad_(True)
    projected = torch.addmm(bias, emb[tokens], weight)
    logits = F.linear(projected, head)
    loss = F.cross_entropy(logits[:-1], tokens[1:], reduction="mean")
    (grad,) = torch.autograd.grad(loss, weight)
    return grad.transpose(0, 1).square()


def test_collect_fisher_matches_independent_autograd_on_padded_sequences():
    model = LinearToyLM()
    _init_weights(model, seed=1)
    model.train()
    model.proj.eval()
    training_before = [(module, module.training) for module in model.modules()]
    requires_grad_before = [param.requires_grad for param in model.parameters()]
    batch = {
        "input_ids": torch.tensor(
            [[1, 2, 3, 4, 0, 0], [2, 3, 4, 1, 5, 6]],
            dtype=torch.long,
        ),
        "attention_mask": torch.tensor(
            [[1, 1, 1, 1, 0, 0], [1, 1, 1, 1, 1, 1]],
            dtype=torch.long,
        ),
    }
    expected = (
        _oracle_linear_gradient(model, [1, 2, 3, 4]) + _oracle_linear_gradient(model, [2, 3, 4, 1, 5, 6])
    ) / 2.0

    fishers = collect_squeezellm_fishers(
        model,
        {"proj": model.proj},
        [batch],
        device="cpu",
    )
    got = fishers["proj"]
    assert set(fishers) == {"proj"}
    assert got.shape == (model.proj.out_features, model.proj.in_features)
    assert got.dtype == torch.float32
    assert got.device.type == "cpu"
    torch.testing.assert_close(got, expected, rtol=1e-5, atol=1e-6)
    assert bool((got >= 0).all())
    assert all(param.grad is None for param in model.parameters())
    assert [param.requires_grad for param in model.parameters()] == requires_grad_before
    assert all(module.training == was_training for module, was_training in training_before)



@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param("cuda", marks=pytest.mark.skipif(
            not torch.cuda.is_available(), reason="accelerator unavailable",
        )),
    ],
)
def test_collect_fisher_ignores_ambient_autocast(device):
    model = LinearToyLM()
    _init_weights(model, seed=17)
    tokens = [1, 4, 3, 6]
    expected = _oracle_linear_gradient(model, tokens)
    model.to(device)

    with torch.autocast(device_type=device, dtype=torch.bfloat16):
        actual = collect_squeezellm_fishers(
            model, {"proj": model.proj}, [_batch(tokens)], device=device,
        )
        assert torch.is_autocast_enabled(device)

    torch.testing.assert_close(actual["proj"], expected, rtol=1e-5, atol=1e-8)


def test_collect_fisher_counts_unrouted_sequences_as_zero():
    class RoutedToyLM(LinearToyLM):
        def forward(self, input_ids, use_cache=False, **kwargs):
            if input_ids[0, 0] == 1:
                return super().forward(input_ids, use_cache=use_cache, **kwargs)
            hidden = self.emb(input_ids)[..., :self.proj.out_features]
            return SimpleNamespace(logits=self.head(hidden))

    model = RoutedToyLM()
    _init_weights(model, seed=19)
    routed = [1, 4, 3, 6]
    bypassed = [2, 4, 3, 6]
    expected = _oracle_linear_gradient(model, routed)
    assert bool(expected.any())
    control = collect_squeezellm_fishers(
        model, {"proj": model.proj}, [_batch(routed)], device="cpu",
    )
    actual = collect_squeezellm_fishers(
        model, {"proj": model.proj}, [_batch([routed, bypassed])], device="cpu",
    )

    torch.testing.assert_close(control["proj"], expected, rtol=1e-5, atol=1e-8)
    torch.testing.assert_close(actual["proj"], expected / 2, rtol=1e-5, atol=1e-8)


def test_collect_fisher_supports_conv1d():
    model = Conv1DToyLM()
    _init_weights(model, seed=2)
    tokens = [1, 2, 3, 4, 5, 6]
    expected = _oracle_conv1d_gradient(model, tokens)
    fishers = collect_squeezellm_fishers(
        model,
        {"proj": model.proj},
        [_batch(tokens)],
        device="cpu",
    )
    got = fishers["proj"]
    assert got.shape == (model.proj.nf, model.proj.nx)
    assert got.dtype == torch.float32
    assert got.device.type == "cpu"
    torch.testing.assert_close(got, expected, rtol=1e-5, atol=1e-6)


def test_excluded_targets_skip_sequences_and_reject_invalid_sequences():
    model = LinearToyLM()
    _init_weights(model, seed=3)
    padded = {
        "input_ids": torch.tensor(
            [[1, 2, 2, 0], [1, 2, 3, 4]],
            dtype=torch.long,
        ),
        "attention_mask": torch.tensor(
            [[1, 1, 1, 0], [1, 1, 1, 1]],
            dtype=torch.long,
        ),
    }
    got = collect_squeezellm_fishers(
        model,
        {"proj": model.proj},
        [padded],
        device="cpu",
        exclude_token_ids=(2,),
    )["proj"]
    expected = _oracle_linear_gradient(model, [1, 2, 3, 4], exclude=(2,))
    torch.testing.assert_close(got, expected, rtol=1e-5, atol=1e-6)

    with pytest.raises(SqueezeLLMGradientError, match="nonempty"):
        collect_squeezellm_fishers(
            model,
            {"proj": model.proj},
            [_batch([1, 2, 2])],
            device="cpu",
            exclude_token_ids=(2,),
        )
    with pytest.raises(SqueezeLLMGradientError, match="nonempty"):
        collect_squeezellm_fishers(
            model,
            {"proj": model.proj},
            [],
            device="cpu",
        )
    with pytest.raises(SqueezeLLMGradientError, match="empty batch"):
        collect_squeezellm_fishers(
            model,
            {"proj": model.proj},
            [{"input_ids": torch.empty((0, 3), dtype=torch.long)}],
            device="cpu",
        )
    with pytest.raises(SqueezeLLMGradientError, match="two tokens"):
        collect_squeezellm_fishers(
            model,
            {"proj": model.proj},
            [_batch([1])],
            device="cpu",
        )
    fully_padded = {
        "input_ids": torch.tensor([[1, 2, 3]], dtype=torch.long),
        "attention_mask": torch.zeros((1, 3), dtype=torch.long),
    }
    with pytest.raises(SqueezeLLMGradientError, match="two tokens"):
        collect_squeezellm_fishers(
            model,
            {"proj": model.proj},
            [fully_padded],
            device="cpu",
        )


def test_per_sample_fisher_has_no_cross_sample_terms():
    class OppositeGradientLM(nn.Module):
        def __init__(self):
            super().__init__()
            self.emb = nn.Embedding(2, 1)
            self.proj = nn.Linear(1, 1, bias=False)
            self.head = nn.Linear(1, 2, bias=False)
            with torch.no_grad():
                self.emb.weight.copy_(torch.tensor([[1.0], [0.0]]))
                self.proj.weight.zero_()
                self.head.weight.copy_(torch.tensor([[1.0], [-1.0]]))

        def get_input_embeddings(self):
            return self.emb

        def forward(self, input_ids, use_cache=False, **kwargs):
            del use_cache, kwargs
            hidden = self.proj(self.emb(input_ids))
            return SimpleNamespace(logits=self.head(hidden))

    model = OppositeGradientLM()
    got = collect_squeezellm_fishers(
        model,
        {"proj": model.proj},
        [_batch([[0, 0], [0, 1]])],
        device="cpu",
    )["proj"]
    per_sample = torch.tensor([-1.0, 1.0])
    mean_of_squares = per_sample.square().mean()
    square_of_mean = per_sample.mean().square()
    assert mean_of_squares > square_of_mean
    assert square_of_mean == 0.0
    torch.testing.assert_close(
        got,
        torch.tensor([[1.0]], dtype=torch.float32),
        rtol=1e-6,
        atol=1e-6,
    )


def test_state_and_hooks_are_restored_after_error():
    model = LinearToyLM()
    _init_weights(model, seed=5)
    model.train()
    model.proj.eval()
    model.head.weight.requires_grad_(False)
    training_before = [(module, module.training) for module in model.modules()]
    requires_grad_before = [param.requires_grad for param in model.parameters()]
    with torch.no_grad():
        model.head.weight[0, 0] = float("nan")

    with pytest.raises(SqueezeLLMGradientError, match="non-finite"):
        collect_squeezellm_fishers(
            model,
            {"proj": model.proj},
            [_batch([1, 2, 3])],
            device="cpu",
        )

    assert all(module.training == was_training for module, was_training in training_before)
    assert [param.requires_grad for param in model.parameters()] == requires_grad_before
    assert all(param.grad is None for param in model.parameters())
    assert not model.proj._forward_hooks
    assert not model.emb._forward_hooks


def test_unsupported_projection_is_rejected():
    model = LinearToyLM()
    with pytest.raises(SqueezeLLMGradientError, match="Linear or Conv1D"):
        collect_squeezellm_fishers(
            model,
            {"emb": model.emb},
            [_batch([1, 2])],
            device="cpu",
        )


def test_model_collection_traverses_quantizable_projections():
    model = NestedToyLM()
    _init_weights(model, seed=6)
    config = SimpleNamespace(
        placement=PlacementConfig(device="cpu"),
        lm_head=True,
        dynamic_get=lambda **kwargs: None,
    )
    fishers = collect_model_squeezellm_fishers(
        FakeQModel(model, config),
        [_batch([1, 2, 3, 4, 5])],
    )
    assert set(fishers) == {"layers.0.proj", "lm_head"}
    assert fishers["layers.0.proj"].shape == (4, 5)
    assert fishers["lm_head"].shape == (7, 4)
    for tensor in fishers.values():
        assert tensor.dtype == torch.float32
        assert tensor.device.type == "cpu"
        assert bool(torch.isfinite(tensor).all())
        assert bool((tensor >= 0).all())


def test_model_collection_uses_bounded_fisher_budget(tmp_path):
    model = NestedToyLM()
    _init_weights(model, seed=7)
    config = SimpleNamespace(
        placement=PlacementConfig(device="cpu"),
        lm_head=True,
        dynamic_get=lambda **kwargs: None,
        fisher_accumulator_bytes=128,
        offload=OffloadConfig(path=str(tmp_path)),
    )
    fishers = collect_model_squeezellm_fishers(
        FakeQModel(model, config),
        [_batch([1, 2, 3, 4, 5])],
    )
    assert set(fishers) == {"layers.0.proj", "lm_head"}
    assert fishers["layers.0.proj"].shape == (4, 5)
    assert fishers["lm_head"].shape == (7, 4)
    assert any(tmp_path.iterdir())
    fishers.clear()
    assert list(tmp_path.iterdir()) == []


def test_default_fisher_budget_accommodates_a_larger_projection(tmp_path, monkeypatch):
    from gptqmodel.quantization import squeezellm_grad

    monkeypatch.setattr(squeezellm_grad, "DEFAULT_FISHER_ACCUMULATOR_BYTES", 80)
    model = NestedToyLM()
    _init_weights(model, seed=7)
    config = SimpleNamespace(
        placement=PlacementConfig(device="cpu"),
        lm_head=True,
        dynamic_get=lambda **kwargs: None,
        fisher_accumulator_bytes=None,
        offload=OffloadConfig(path=str(tmp_path)),
    )
    qmodel = FakeQModel(model, config)
    batches = [_batch([1, 2, 3, 4, 5])]
    fishers = collect_model_squeezellm_fishers(qmodel, batches)
    try:
        assert len(list(tmp_path.glob("*/*.safetensors"))) == 2
        config.fisher_accumulator_bytes = 192
        expected = collect_model_squeezellm_fishers(qmodel, batches)
        for name in expected:
            assert torch.equal(fishers[name], expected[name]), name
    finally:
        fishers.clear()
    assert list(tmp_path.iterdir()) == []

    config.fisher_accumulator_bytes = 80
    with pytest.raises(SqueezeLLMGradientError, match="largest projection"):
        collect_model_squeezellm_fishers(qmodel, batches)


def test_grouped_fisher_replays_batches_from_reused_input_buffers(tmp_path):
    model = LinearToyLM()
    _init_weights(model, seed=7)
    projections = {"proj": model.proj, "head": model.head}
    sequences = ([1, 2, 3], [3, 5, 6, 4])

    def batches():
        batch = _batch([0, 0, 0, 0], [0, 0, 0, 0])
        for tokens in sequences:
            batch["input_ids"][0, :len(tokens)] = torch.tensor(tokens)
            batch["attention_mask"][0, :len(tokens)] = 1
            yield batch

    expected = torch.stack([_oracle_linear_gradient(model, tokens) for tokens in sequences]).mean(0)
    control = collect_squeezellm_fishers(
        model, projections, batches(), device="cpu", accumulator_budget_bytes=192,
    )
    torch.testing.assert_close(control["proj"], expected, atol=1e-8, rtol=1e-5)

    fishers = collect_squeezellm_fishers(
        model, projections, batches(), device="cpu", accumulator_budget_bytes=112, storage_dir=tmp_path,
    )
    try:
        for name in control:
            assert torch.equal(fishers[name], control[name]), name
    finally:
        fishers.clear()


def test_grouped_fisher_restarts_dynamic_rope_at_the_same_state(tmp_path):
    from gptqmodel.models.ports.native.llama.modeling_llama import LlamaConfig, LlamaForCausalLM

    def build_model():
        model = LlamaForCausalLM(LlamaConfig(
            vocab_size=16,
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=1,
            num_attention_heads=2,
            num_key_value_heads=2,
            max_position_embeddings=4,
            rope_parameters={"rope_type": "dynamic", "rope_theta": 100.0, "factor": 8.0},
        ))
        _init_weights(model, seed=19)
        attn = model.model.layers[0].self_attn
        return model, {"q": attn.q, "k": attn.k}

    batches = [_batch([1, 2, 3, 4, 5, 6]), _batch([1, 3, 4, 5, 6, 7, 9, 10, 11, 12])]
    model, projections = build_model()
    control = collect_squeezellm_fishers(
        model, projections, batches, device="cpu", accumulator_budget_bytes=2048,
    )
    assert model.model.rotary_emb.max_seq_len_cached == 4
    with torch.no_grad():
        control_logits = model(**batches[0], use_cache=False).logits

    model, projections = build_model()
    original_inv_freq = model.model.rotary_emb.inv_freq
    fishers = collect_squeezellm_fishers(
        model, projections, batches, device="cpu", accumulator_budget_bytes=1024, storage_dir=tmp_path,
    )
    try:
        for name in control:
            assert torch.equal(fishers[name], control[name]), name
        assert model.model.rotary_emb.inv_freq is original_inv_freq
        assert model.model.rotary_emb.max_seq_len_cached == 4
        with torch.no_grad():
            assert torch.equal(model(**batches[0], use_cache=False).logits, control_logits)
    finally:
        fishers.clear()


def test_model_collection_rejects_cpu_offload_hooks(monkeypatch):
    import gptqmodel.utils.model as model_utils

    monkeypatch.setattr(model_utils, "has_cpu_offload_hooks", lambda model: True)
    qmodel = SimpleNamespace(
        model=nn.Linear(4, 4),
        quantize_config=SimpleNamespace(),
    )
    with pytest.raises(SqueezeLLMGradientError, match="offload"):
        collect_model_squeezellm_fishers(qmodel, [])


def test_collect_fisher_with_detached_projection_input():
    class DetachedLM(LinearToyLM):
        def forward(self, input_ids, use_cache=False):
            hidden = self.proj(self.emb(input_ids).detach())
            return SimpleNamespace(logits=self.head(hidden))

    model = DetachedLM()
    _init_weights(model, seed=21)
    tokens = [1, 4, 3, 6]
    expected = _oracle_linear_gradient(model, tokens)
    actual = collect_squeezellm_fishers(
        model, {"proj": model.proj}, [_batch(tokens)], device="cpu",
    )
    torch.testing.assert_close(actual["proj"], expected)
