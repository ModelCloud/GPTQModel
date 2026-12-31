# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""KronQ Fisher-sampled output-gradient diagonal precomputation."""

import weakref
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from gptqmodel.quantization.kronq_grad import (
    KronQGradientError,
    collect_kronq_gradients,
    collect_model_kronq_gradients,
)


class ToyLM(nn.Module):
    def __init__(self, vocab=6, hidden=4, out=3):
        super().__init__()
        self.emb = nn.Embedding(vocab, hidden)
        self.proj = nn.Linear(hidden, out, bias=False)
        self.head = nn.Linear(out, vocab, bias=True)
        # Make label 5 overwhelmingly likely for deterministic Fisher samples.
        with torch.no_grad():
            self.head.weight.zero_()
            self.head.bias.fill_(-20.0)
            self.head.bias[5] = 20.0

    def get_input_embeddings(self):
        return self.emb

    def forward(self, input_ids, use_cache=False, **kwargs):
        del use_cache, kwargs
        h = self.emb(input_ids)
        h = self.proj(h)
        return SimpleNamespace(logits=self.head(h))


def _batch(tokens, mask=None):
    ids = torch.tensor([tokens], dtype=torch.long)
    if mask is None:
        mask = torch.ones_like(ids)
    else:
        mask = torch.tensor([mask], dtype=torch.long)
    return {"input_ids": ids, "attention_mask": mask}


def _oracle_grads(model, token_rows):
    """Independent gradient Gram for each projection via autograd.grad."""
    labels = torch.full((1, len(token_rows) - 1), 5, dtype=torch.long)
    ids = torch.tensor([token_rows], dtype=torch.long)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    emb_out = model.emb(ids).detach().requires_grad_(True)
    h = model.proj(emb_out)
    logits = model.head(h)
    shift_logits = logits[:, :-1, :].float()
    loss = F.cross_entropy(
        shift_logits.reshape(-1, shift_logits.shape[-1]),
        labels.reshape(-1),
        reduction="mean",
    )
    grad_h, = torch.autograd.grad(loss, h, retain_graph=True)
    grad_logits, = torch.autograd.grad(loss, logits, retain_graph=True)
    seq_len = len(token_rows)
    scale = (2.0 / seq_len) ** 0.5
    gh = grad_h[0] * scale
    gl = grad_logits[0] * scale
    return gh.T @ gh, gl.T @ gl


def _oracle_sampled_grads(
    model,
    token_rows,
    *,
    seed,
    samples,
    exclude_token_ids=(),
):
    """Independent sampled-label and projection gradient-Gram reference."""
    device = next(model.parameters()).device
    ids = torch.tensor([token_rows], dtype=torch.long, device=device)
    with torch.no_grad():
        logits = model(input_ids=ids, use_cache=False).logits
    shift_logits = logits[:, :-1, :]
    probs = shift_logits.float().softmax(dim=-1)
    flat_probs = probs.reshape(-1, probs.shape[-1])
    rng = torch.Generator(device=device).manual_seed(seed)
    labels = [
        torch.multinomial(flat_probs, 1, generator=rng).reshape(shift_logits.shape[:2])
        for _ in range(samples)
    ]
    excluded = {int(token_id) for token_id in exclude_token_ids}
    keep = None
    if excluded:
        keep = torch.ones(ids.shape[1], dtype=torch.bool, device=device)
        for token_id in excluded:
            keep &= ids[0] != token_id
        if bool(keep.all()):
            keep = None

    expected = {
        "proj": torch.zeros(model.proj.out_features, dtype=torch.float32),
        "head": torch.zeros(model.head.out_features, dtype=torch.float32),
    }
    for sampled in labels:
        emb_out = model.emb(ids).detach().requires_grad_(True)
        hidden = model.proj(emb_out)
        full_logits = model.head(hidden)
        shift = full_logits[:, :-1, :].float()
        loss = F.cross_entropy(
            shift.reshape(-1, shift.shape[-1]),
            sampled.reshape(-1),
            reduction="mean",
        )
        grad_hidden, = torch.autograd.grad(loss, hidden, retain_graph=True)
        grad_logits, = torch.autograd.grad(
            loss, full_logits, retain_graph=True
        )
        for name, gradient in (("proj", grad_hidden[0]), ("head", grad_logits[0])):
            rows = gradient
            if keep is not None:
                rows = rows[keep.to(rows.device)]
            rows = rows.float() * (2.0 / rows.shape[0]) ** 0.5
            expected[name].add_(rows.square().sum(dim=0).to("cpu"))
    for name in expected:
        expected[name].div_(samples)
    return labels, expected


def test_collect_kronq_gradients_matches_independent_autograd():
    torch.manual_seed(4)
    model = ToyLM()
    projections = {"proj": model.proj, "head": model.head}
    seq = [1, 2, 3, 4, 2]
    batches = [_batch(seq)]
    grads = collect_kronq_gradients(
        model, projections, batches, device="cpu", seed=7, fisher_samples=1
    )
    gh, gl = _oracle_grads(model, seq)
    assert set(grads) == {"proj", "head"}
    for name, expected in (("proj", gh.diagonal()), ("head", gl.diagonal())):
        assert grads[name].dtype == torch.float32
        assert grads[name].device.type == "cpu"
        assert grads[name].shape == expected.shape
        torch.testing.assert_close(
            grads[name], expected.float(), rtol=1e-5, atol=1e-6
        )
        assert bool((grads[name] >= 0).all())


def test_gradient_gram_is_deterministic_and_seed_sensitive():
    torch.manual_seed(8)
    model = ToyLM()
    # Make logits non-degenerate so the sampled label depends on the seed.
    with torch.no_grad():
        model.head.weight.normal_(0.0, 0.5)
        model.head.bias.zero_()
    projections = {"proj": model.proj}
    batches = [_batch([1, 2, 3, 4, 2, 1])]
    a = collect_kronq_gradients(
        model, projections, batches, device="cpu", seed=11, fisher_samples=1
    )
    b = collect_kronq_gradients(
        model, projections, batches, device="cpu", seed=11, fisher_samples=1
    )
    assert torch.equal(a["proj"], b["proj"])
    # Different seeds draw different sampled labels on this non-degenerate model.
    seeds = [
        collect_kronq_gradients(
            model, projections, batches, device="cpu", seed=s, fisher_samples=1
        )["proj"]
        for s in range(6)
    ]
    assert any(not torch.equal(seeds[0], other) for other in seeds[1:])


def test_padding_is_stripped_and_excluded_tokens_are_skipped():
    torch.manual_seed(12)
    model = ToyLM()
    projections = {"proj": model.proj, "head": model.head}
    padded = [
        {
            "input_ids": torch.tensor([[1, 2, 3, 4, 0], [2, 3, 4, 1, 2]]),
            "attention_mask": torch.tensor([[1, 1, 1, 1, 0], [1, 1, 1, 1, 1]]),
        }
    ]
    padded_grads = collect_kronq_gradients(
        model, projections, padded, device="cpu", seed=5, fisher_samples=1
    )
    separate = [_batch([1, 2, 3, 4]), _batch([2, 3, 4, 1, 2])]
    separate_grads = collect_kronq_gradients(
        model, projections, separate, device="cpu", seed=5, fisher_samples=1
    )
    for name in projections:
        torch.testing.assert_close(
            padded_grads[name], separate_grads[name], rtol=1e-6, atol=1e-7
        )

    # Excluding token 3 drops its gradient row and renormalizes by kept rows.
    excluded = collect_kronq_gradients(
        model, projections, [_batch([1, 2, 3, 4])], device="cpu",
        seed=5, fisher_samples=1, exclude_token_ids=(3,),
    )
    # Independent oracle: keep rows 0,1,3 (row 2 has token id 3).
    ids = torch.tensor([[1, 2, 3, 4]], dtype=torch.long)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    emb_out = model.emb(ids).detach().requires_grad_(True)
    h = model.proj(emb_out)
    logits = model.head(h)
    labels = torch.full((1, 3), 5, dtype=torch.long)
    shift_logits = logits[:, :-1, :].float()
    loss = F.cross_entropy(
        shift_logits.reshape(-1, shift_logits.shape[-1]),
        labels.reshape(-1),
        reduction="mean",
    )
    grad_h, = torch.autograd.grad(loss, h, retain_graph=True)
    kept = torch.tensor([True, True, False, True])
    rows = grad_h[0][kept]
    scale = (2.0 / kept.sum().item()) ** 0.5
    rows = rows * scale
    expected = rows.T @ rows
    torch.testing.assert_close(
        excluded["proj"], expected.diagonal().float(), rtol=1e-5, atol=1e-6
    )


def test_fisher_samples_average_multiple_backwards():
    torch.manual_seed(21)
    model = ToyLM()
    with torch.no_grad():
        model.head.weight.normal_(0.0, 1.0)
        model.head.bias.zero_()
    projections = {"proj": model.proj}
    batches = [_batch([1, 2, 3, 4, 2])]
    one = collect_kronq_gradients(model, projections, batches, device="cpu", seed=3, fisher_samples=1)
    many = collect_kronq_gradients(
        model, projections, batches, device="cpu", seed=3, fisher_samples=4
    )
    assert not torch.equal(one["proj"], many["proj"])
    assert torch.isfinite(many["proj"]).all()


@pytest.mark.parametrize(
    "device", ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
)
def test_sampling_probabilities_released_before_loss_and_backward(device, monkeypatch):
    import gptqmodel.quantization.kronq_grad as kronq_grad

    torch.manual_seed(17)
    model = ToyLM().to(device)
    with torch.no_grad():
        model.head.weight.normal_(0.0, 0.5)
        model.head.bias.zero_()
    projections = {"proj": model.proj}
    batches = [_batch([1, 2, 3, 4, 2])]

    for fisher_samples in (1, 4):
        references = []
        alive_at_loss = []
        alive_at_backward = []
        real_multinomial = torch.multinomial
        real_cross_entropy = kronq_grad.cross_entropy

        def tracked_multinomial(
            input, num_samples, replacement=False, *, generator=None, out=None
        ):
            references.append(weakref.ref(input))
            return real_multinomial(
                input, num_samples, replacement, generator=generator, out=out
            )

        def tracked_cross_entropy(input, target, reduction="mean"):
            alive_at_loss.append(
                any(reference() is not None for reference in references)
            )
            loss = real_cross_entropy(input, target, reduction=reduction)
            loss.register_hook(
                lambda _grad: alive_at_backward.append(
                    any(reference() is not None for reference in references)
                )
            )
            return loss

        monkeypatch.setattr(torch, "multinomial", tracked_multinomial)
        monkeypatch.setattr(kronq_grad, "cross_entropy", tracked_cross_entropy)
        try:
            collect_kronq_gradients(
                model,
                projections,
                batches,
                device=device,
                seed=9,
                fisher_samples=fisher_samples,
            )
        finally:
            monkeypatch.undo()

        assert len(references) == fisher_samples
        assert alive_at_loss == [False] * fisher_samples
        assert alive_at_backward == [False] * fisher_samples
        assert all(reference() is None for reference in references)


@pytest.mark.parametrize(
    "device", ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
)
@pytest.mark.parametrize("fisher_samples", [1, 2, 4])
def test_sampled_labels_and_gradients_match_oracle(
    device, fisher_samples, monkeypatch
):
    torch.manual_seed(23)
    model = ToyLM().to(device)
    with torch.no_grad():
        model.head.weight.normal_(0.0, 1.0)
        model.head.bias.zero_()
    seq = [1, 2, 3, 4, 2]
    expected_labels, expected = _oracle_sampled_grads(
        model, seq, seed=13, samples=fisher_samples
    )

    observed_labels = []
    real_multinomial = torch.multinomial

    def tracked_multinomial(
        input, num_samples, replacement=False, *, generator=None, out=None
    ):
        result = real_multinomial(
            input, num_samples, replacement, generator=generator, out=out
        )
        observed_labels.append(result.clone())
        return result

    monkeypatch.setattr(torch, "multinomial", tracked_multinomial)
    grads = collect_kronq_gradients(
        model,
        {"proj": model.proj, "head": model.head},
        [_batch(seq)],
        device=device,
        seed=13,
        fisher_samples=fisher_samples,
    )
    assert len(observed_labels) == fisher_samples
    for observed, expected_label in zip(
        observed_labels, expected_labels, strict=True
    ):
        assert torch.equal(observed.reshape(-1), expected_label.reshape(-1))
    for name in ("proj", "head"):
        torch.testing.assert_close(
            grads[name], expected[name], rtol=1e-5, atol=1e-6
        )


@pytest.mark.parametrize(
    "device", ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
)
@pytest.mark.parametrize("fisher_samples", [1, 2, 4])
def test_multisample_padding_and_exclusion_match_oracle(device, fisher_samples):
    torch.manual_seed(29)
    model = ToyLM().to(device)
    with torch.no_grad():
        model.head.weight.normal_(0.0, 1.0)
        model.head.bias.zero_()
    projections = {"proj": model.proj}
    padded = [
        {
            "input_ids": torch.tensor(
                [[1, 2, 3, 4], [2, 3, 4, 0]], dtype=torch.long
            ),
            "attention_mask": torch.tensor(
                [[1, 1, 1, 1], [1, 1, 1, 0]], dtype=torch.long
            ),
        }
    ]
    separate = [_batch([1, 2, 3, 4]), _batch([2, 3, 4])]
    padded_grads = collect_kronq_gradients(
        model, projections, padded, device=device, seed=5, fisher_samples=fisher_samples
    )
    separate_grads = collect_kronq_gradients(
        model, projections, separate, device=device, seed=5, fisher_samples=fisher_samples
    )
    torch.testing.assert_close(
        padded_grads["proj"], separate_grads["proj"], rtol=1e-5, atol=1e-6
    )

    excluded = collect_kronq_gradients(
        model,
        projections,
        [_batch([1, 2, 3, 4])],
        device=device,
        seed=5,
        fisher_samples=fisher_samples,
        exclude_token_ids=(2,),
    )
    _, expected = _oracle_sampled_grads(
        model,
        [1, 2, 3, 4],
        seed=5,
        samples=fisher_samples,
        exclude_token_ids=(2,),
    )
    torch.testing.assert_close(
        excluded["proj"], expected["proj"], rtol=1e-5, atol=1e-6
    )


@pytest.mark.parametrize("fisher_samples", [1, 2, 4])
def test_failure_cleanup_with_multiple_samples(fisher_samples, monkeypatch):
    import gptqmodel.quantization.kronq_grad as kronq_grad

    model = ToyLM().train()
    for parameter in model.parameters():
        parameter.requires_grad_(True)
    calls = 0
    real_cross_entropy = kronq_grad.cross_entropy

    def failing_cross_entropy(input, target, reduction="mean"):
        nonlocal calls
        calls += 1
        if calls == fisher_samples:
            return torch.full((), float("nan"), device=input.device, dtype=input.dtype)
        return real_cross_entropy(input, target, reduction=reduction)

    monkeypatch.setattr(kronq_grad, "cross_entropy", failing_cross_entropy)
    with pytest.raises(KronQGradientError, match="non-finite loss"):
        collect_kronq_gradients(
            model,
            {"proj": model.proj},
            [_batch([1, 2, 3])],
            device="cpu",
            fisher_samples=fisher_samples,
        )
    assert model.training
    assert all(parameter.requires_grad for parameter in model.parameters())
    assert not model.proj._forward_hooks
    assert not model.emb._forward_hooks


def test_state_restored_and_errors_reported():
    model = ToyLM()
    model.train()
    model.proj.eval()
    for p in model.parameters():
        p.requires_grad_(True)
    projections = {"proj": model.proj}
    collect_kronq_gradients(model, projections, [_batch([1, 2, 3])], device="cpu", seed=1)
    assert model.training
    assert not model.proj.training
    assert all(p.requires_grad for p in model.parameters())

    with pytest.raises(KronQGradientError):
        collect_kronq_gradients(model, projections, [], device="cpu", seed=1)
    with pytest.raises(KronQGradientError):
        collect_kronq_gradients(model, projections, [_batch([1])], device="cpu", seed=1)
    # A requested projection that never receives a gradient is an error.
    extra = nn.Linear(3, 2)
    with pytest.raises(KronQGradientError, match="gradient|observed"):
        collect_kronq_gradients(
            model, {"p": extra}, [_batch([1, 2, 3])], device="cpu"
        )

    bad = {
        "input_ids": torch.tensor([[1, 2, 3]]),
        "attention_mask": torch.tensor([[1, 0, 0]]),
    }
    with pytest.raises(KronQGradientError):
        collect_kronq_gradients(
            model, {"p": model.proj}, [bad], device="cpu"
        )
    assert model.training
    assert not model.proj.training


def test_routed_projection_uses_its_own_row_count():
    class RoutedLM(ToyLM):
        def forward(self, input_ids, use_cache=False):
            hidden = self.emb(input_ids)
            routed = self.proj(hidden[:, :2, :])
            rest = routed.new_zeros((1, hidden.shape[1] - 2, routed.shape[-1]))
            return SimpleNamespace(logits=self.head(torch.cat((routed, rest), dim=1)))

    model = RoutedLM()
    with torch.no_grad():
        model.head.weight[5].fill_(1)
        model.head.bias.zero_()
    batches = [_batch([1, 2, 3, 4])]
    projections = {"proj": model.proj}
    diagonal = collect_kronq_gradients(model, projections, batches, device="cpu")["proj"]
    assert diagonal.shape == (model.proj.out_features,)
    assert (diagonal > 0).all()
    with pytest.raises(KronQGradientError, match="projection gradient rows differ"):
        collect_kronq_gradients(
            model, projections, batches, device="cpu", exclude_token_ids=(3,),
        )


def test_model_collection_rejects_cpu_offload_hooks(monkeypatch):
    import gptqmodel.utils.model as model_utils

    monkeypatch.setattr(model_utils, "has_cpu_offload_hooks", lambda model: True)
    qmodel = SimpleNamespace(model=nn.Linear(4, 4), quantize_config=SimpleNamespace())
    with pytest.raises(KronQGradientError, match="offload"):
        collect_model_kronq_gradients(qmodel, [])


@pytest.mark.parametrize("device", ["cpu"] + (["cuda"] if torch.cuda.is_available() else []))
def test_invalid_fisher_probabilities_restore_model(device):
    model = ToyLM().to(device).train()
    with torch.no_grad():
        model.head.bias[0] = torch.nan
    with pytest.raises(KronQGradientError, match="non-finite sampling probabilities"):
        collect_kronq_gradients(model, {"proj": model.proj}, [_batch([1, 2, 3])], device=device)
    assert model.training
    assert all(param.requires_grad for param in model.parameters())
    assert not model.proj._forward_hooks
    assert not model.emb._forward_hooks
