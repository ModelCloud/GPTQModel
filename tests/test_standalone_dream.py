# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Standalone packed Dream with bidirectional logits and isolated refinement cohorts."""

import json

import pytest
import torch
from safetensors.torch import save_file
from torch.nn import functional as F

from gptqmodel.models.ports.dream.modeling_dream import DreamModel
from gptqmodel_torch import BatchingConfig, load_checkpoint
from gptqmodel_torch.checkpoint import checkpoint_tensors, quantize_checkpoint
from tests.test_dream_local_port import oracle, tiny_config
from tests.test_standalone_beam import unpack_weights


@pytest.mark.parametrize("packed_format", ["gemm", "gptq_v2"])
@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires CUDA",
))])
@torch.inference_mode()
def test_packed_dream_recomputes_bidirectional_canvas_and_interleaves_requests(tmp_path, packed_format, device):
    torch.manual_seed(14)
    source = tmp_path / "dense"
    source.mkdir()
    config = tiny_config(use_cache=True, architectures=["DreamModel"])
    config._attn_implementation = "sdpa"
    reference = DreamModel(config).eval()
    save_file(reference.state_dict(), source / "model.safetensors")
    config.to_json_file(source / "config.json")
    (source / "generation_config.json").write_text(json.dumps({"steps": 3, "alg": "entropy", "mask_token_id": None}))
    packed = tmp_path / "packed"
    rows = [[1, 5, 30, 7, 3, 30], [1, 30, 5, 30, 7, 3]] if packed_format == "gptq_v2" else None
    quantize_checkpoint(source, packed, group_size=16, checkpoint_format=packed_format, calibration_data=rows, desc_act=bool(rows))
    tensors = dict(checkpoint_tensors(packed))
    assert sum(name.endswith(".qweight") for name in tensors) == 14
    reference.load_state_dict(unpack_weights(tensors, packed_format, 16, torch.float32))
    model = load_checkpoint(packed, dtype=torch.float32, device=device)
    ids = torch.tensor([[0, 4, 5, 6], [7, 8, 9, 10]])
    mask = ids.ne(0)
    positions = torch.tensor([[1, 0, 1, 2], [0, 1, 2, 3]])
    keep = mask[:, None, None, :]
    for tokens in (ids, ids.flip(0)):
        want, _ = oracle(reference, tokens, keep, positions)
        got = model(tokens.to(device), attention_mask=mask.to(device), position_ids=positions.to(device)).logits
        torch.testing.assert_close(got.cpu(), want, rtol=3e-5, atol=3e-6)
    revised = ids.clone()
    revised[:, -1] = 17
    first = model(ids.to(device)).logits[:, 0]
    assert (model(revised.to(device)).logits[:, 0] - first).abs().max() > 1e-4
    with pytest.raises(ValueError, match="fresh attention"):
        model(ids.to(device), use_cache=True)

    # A single refinement step copies the previous physical position's logits.
    # Positions for left padding are compressed before the bidirectional mask.
    budget = 3
    canvas = F.pad(ids, (0, budget), value=config.mask_token_id)
    canvas_keep = F.pad(mask, (0, budget), value=True)
    canvas_positions = (canvas_keep.long().cumsum(-1) - 1).masked_fill(~canvas_keep, 1)
    want, _ = oracle(reference, canvas, canvas_keep[:, None, :, None] & canvas_keep[:, None, None, :], canvas_positions)
    expected = want[:, ids.size(1) - 1:-1].argmax(-1)
    got = model.generate(ids.to(device), attention_mask=mask.to(device), max_new_tokens=budget, steps=1)
    torch.testing.assert_close(got[:, -budget:].cpu(), expected, atol=0, rtol=0)

    prompts = {"first": [1, 3, 4], "second": [2, 7, 5], "third": [8, 9]}
    expected = {
        name: model.diffusion_generate(
            torch.tensor([prompt], device=device), max_new_tokens=budget, return_dict_in_generate=True, output_history=True,
        )
        for name, prompt in prompts.items()
    }
    assert all(len(output.history) == 3 for output in expected.values())
    engine = model.continuous_dispatch(batching=BatchingConfig(max_batch_size=3))
    engine.submit("first", prompts["first"], max_new_tokens=budget)
    engine.submit("second", prompts["second"], max_new_tokens=budget)
    assert engine.step() == []
    engine.submit("third", prompts["third"], max_new_tokens=budget)
    assert engine.step() == []
    first_events = engine.step()
    assert [key for key, _, _ in first_events] == ["first"] * 3 + ["second"] * 3
    events = first_events + engine.step()
    for name, prediction in expected.items():
        observed = [(token, finished) for key, token, finished in events if key == name]
        assert observed == list(zip(prediction.sequences[0, -budget:].tolist(), [False, False, True], strict=True))


def test_dream_refinement_keeps_known_tokens_when_rows_have_different_mask_counts():
    from types import SimpleNamespace

    from gptqmodel_torch.dream_sampling import dream_refinement

    # Padding shares the mask ID in row zero. Only the unpadded fill slots may
    # be selected, and the original prompt cells are left as given.
    ids = torch.tensor([[6, 2], [3, 6]])
    keep = torch.tensor([[0, 1], [1, 1]])
    settings = SimpleNamespace(
        mask_token_id=6, max_length=5, steps=2, eps=0.001,
        temperature=0.0, top_k=None, top_p=None, alg="entropy", alg_temp=0.7,
    )

    def forward(tokens, attention_mask, positions, *, use_cache):
        scores = torch.zeros(*tokens.shape, 7)
        scores[..., 4] = 11
        return SimpleNamespace(logits=scores)

    snapshots = []
    for canvas, complete in dream_refinement(forward, ids, keep, settings, history=snapshots):
        pass
    assert complete
    assert snapshots[0][0, :2].tolist() == [6, 2]
    assert snapshots[0][1, 0].item() == 3
    assert canvas.tolist() == [[6, 2, 4, 4, 4], [3, 4, 4, 4, 4]]


def test_dream_fp16_entropy_stays_finite_for_top_k_zero_probabilities():
    from gptqmodel_torch.dream_sampling import sample_tokens

    scores = torch.tensor([[9, 6, 5]], dtype=torch.float16)
    confidence, token = sample_tokens(scores, neg_entropy=True, top_k=2)
    probabilities = scores[:, :2].softmax(dim=-1).float()
    torch.testing.assert_close(confidence, (probabilities * probabilities.log()).sum(-1))
    assert token.item() == 0
