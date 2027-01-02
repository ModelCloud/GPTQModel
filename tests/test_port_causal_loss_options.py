# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Verify native causal heads preserve the loss contract during gradient accumulation."""

import inspect
from collections.abc import Mapping

import pytest
import torch
from torch.nn import functional as F

from gptqmodel.models.ports.molmo2.configuration import Molmo2Config
from gptqmodel.models.ports.molmo2.modeling import (
    Molmo2ForConditionalGeneration,
    Molmo2Model,
    Molmo2TextModel,
    Molmo2VisionModel,
)
from gptqmodel.models.ports.recurrent_gemma import RecurrentGemmaConfig, RecurrentGemmaForCausalLM
from gptqmodel.models.ports.reformer import ReformerConfig, ReformerModelWithLMHead
from gptqmodel.models.ports.runtime.loss import ForCausalLMLoss, score_causal_loss
from gptqmodel.models.ports.rwkv import RwkvConfig, RwkvForCausalLM
from gptqmodel.models.ports.step5.modeling_step5 import Step5ForConditionalGeneration, Step5Model
from gptqmodel.models.ports.xlstm import xLSTMConfig, xLSTMForCausalLM
from tests.module_tree import test_molmo2_port as molmo2
from tests.module_tree import test_step5_plan as step5
from tests.module_tree import test_step_robotics_plan as robotics
from tests.module_tree import test_video_llama_3_port as video
from tests.module_tree import test_voxtral_realtime_port as vox
from tests.test_paligemma_local import model as paligemma_model  # noqa: F401
from tests.test_qwen3_asr_local import tiny_model
from tests.test_qwen4_released_ports import Qwen4ForCausalLM, text_config


def _ce_sum(logits: torch.Tensor, targets: torch.Tensor, ignore_index: int = -100) -> torch.Tensor:
    flat = logits.reshape(-1, logits.shape[-1])
    return F.cross_entropy(flat, targets.reshape(-1), ignore_index=ignore_index, reduction="sum")


def _check_loss(model, *, ids=None, **kwargs):
    if hasattr(model, "accepts_loss_kwargs"):
        assert model.accepts_loss_kwargs is True
    else:
        params = inspect.signature(model.forward).parameters.values()
        assert any(param.kind == inspect.Parameter.VAR_KEYWORD for param in params)
    model = model.eval()
    ids = torch.tensor([[1, 4, 5, 2]]) if ids is None else ids
    labels, aligned = torch.tensor([[1, 4, 5, 2]]), torch.tensor([[3, 2, 1, 4]])
    unlabeled = model(input_ids=ids, use_cache=False, **kwargs)
    assert unlabeled.loss is None
    full_logits = unlabeled.logits.float()
    assert (full_logits.max(dim=-1).values - full_logits.min(dim=-1).values > 1e-4).all()

    expected_default = _ce_sum(full_logits[:, :-1], labels[:, 1:]) / 3
    torch.testing.assert_close(model(input_ids=ids, labels=labels, use_cache=False, **kwargs).loss, expected_default)

    for opt, expected in (
        ({"shift_labels": aligned}, _ce_sum(full_logits, aligned) / 4),
        ({"ignore_index": 5}, _ce_sum(full_logits[:, :-1], labels[:, 1:], ignore_index=5) / 2),
        ({"num_items_in_batch": torch.tensor(7)}, _ce_sum(full_logits[:, :-1], labels[:, 1:]) / 7),
    ):
        assert not torch.allclose(expected, expected_default)
        torch.testing.assert_close(model(input_ids=ids, labels=labels, use_cache=False, **opt, **kwargs).loss, expected)

    full_opts = {"shift_labels": torch.tensor([[3, 5, 1, 2]]), "ignore_index": 5, "num_items_in_batch": torch.tensor(7)}
    full_loss = model(input_ids=ids, labels=labels, use_cache=False, **full_opts, **kwargs).loss
    torch.testing.assert_close(full_loss, _ce_sum(full_logits, full_opts["shift_labels"], ignore_index=5) / 7)
    for dropped in full_opts:
        reduced = {key: val for key, val in full_opts.items() if key != dropped}
        assert not torch.allclose(model(input_ids=ids, labels=labels, use_cache=False, **reduced, **kwargs).loss, full_loss)
    return full_logits


def _check_policy_and_microbatches(model, *, policy, ids=None, batch_ids=None, batch_kwargs=None, micro=None, **kwargs):
    assert "accepts_loss_kwargs" in type(model).__dict__ and model.accepts_loss_kwargs is True
    full_logits = _check_loss(model, ids=ids, **kwargs)
    ids = torch.tensor([[1, 4, 5, 2]]) if ids is None else ids
    labels, keep = torch.tensor([[1, 4, 5, 2]]), (3 if policy == "selected" else 2)
    projected: list[int] = []
    hook = model.lm_head.register_forward_pre_hook(lambda _m, args: projected.append(int(args[0].shape[1])))
    try:
        unlabeled_keep = model(input_ids=ids, logits_to_keep=keep, use_cache=False, **kwargs)
        assert unlabeled_keep.loss is None and projected == [keep]
        torch.testing.assert_close(unlabeled_keep.logits.float(), full_logits[:, -keep:, :])
        projected.clear()
        targets, ign = (torch.tensor([[3, 5, 1]]), 5) if policy == "selected" else (torch.tensor([[3, 2, -7, 1]]), -7)
        labeled_keep = model(
            input_ids=ids, labels=labels, shift_labels=targets, ignore_index=ign,
            logits_to_keep=keep, num_items_in_batch=torch.tensor(5), use_cache=False, **kwargs,
        )
        assert projected == ([keep] if policy == "selected" else [ids.shape[1]])
        scored = full_logits[:, -keep:, :] if policy == "selected" else full_logits
        expected_keep = _ce_sum(scored, targets, ignore_index=ign) / 5
        if policy != "selected":
            sliced_ce = _ce_sum(full_logits[:, -keep:, :], targets[:, -keep:], ignore_index=ign) / 5
            assert not torch.allclose(expected_keep, sliced_ce)
        torch.testing.assert_close(labeled_keep.logits.float(), full_logits[:, -keep:, :])
        torch.testing.assert_close(labeled_keep.loss, expected_keep)
    finally:
        hook.remove()

    batch_ids = torch.tensor([[1, 4, 5, 2], [2, 3, 1, 4]]) if batch_ids is None else batch_ids
    batch_labels, count = torch.tensor([[1, 4, 5, 2], [2, 3, -100, -100]]), torch.tensor(4)
    micro = (kwargs, kwargs) if micro is None else micro
    combined = model(input_ids=batch_ids, labels=batch_labels, use_cache=False, **(batch_kwargs or {}))
    part0 = model(input_ids=batch_ids[:1], labels=batch_labels[:1], num_items_in_batch=count, use_cache=False, **micro[0])
    part1 = model(input_ids=batch_ids[1:], labels=batch_labels[1:], num_items_in_batch=count, use_cache=False, **micro[1])
    torch.testing.assert_close(part0.loss + part1.loss, combined.loss, atol=1e-5, rtol=1e-5)


class _SingleReadMap(Mapping):
    def __init__(self, data: dict[str, object]):
        self._data, self.reads = data, {}

    def __getitem__(self, key: str) -> object:
        self.reads[key] = self.reads.get(key, 0) + 1
        return self._data[key]

    def __iter__(self):
        return iter(self._data)

    def __len__(self) -> int:
        return len(self._data)


def test_score_causal_loss_contract_and_migrated_policies():
    torch.manual_seed(11)
    molmo_cfg = Molmo2Config(**molmo2.tiny_config())
    model = Molmo2ForConditionalGeneration(molmo_cfg).eval()
    for bb in (Molmo2Model(molmo_cfg), model.model.language_model, model.model.vision_tower, Step5Model(step5._tiny_text_model()[0])):
        assert isinstance(bb, (Molmo2Model, Molmo2TextModel, Molmo2VisionModel, Step5Model)) and bb.accepts_loss_kwargs is False
    logits, labels = torch.randn(1, 4, model.vocab), torch.tensor([[1, 4, 5, 2]])
    for fn, lbl, kw in ((model.loss_function, None, {"loss_kwargs": None}), (None, None, {"loss_kwargs": {}}), *((model.loss_function, labels, {"loss_kwargs": {k: 8}}) for k in ("logits", "labels", "vocab_size"))):
        with pytest.raises(TypeError):
            score_causal_loss(fn, logits, lbl, model.vocab, **kw)
    for bad_call in (lambda: score_causal_loss(model.loss_function, logits, labels, model.vocab), lambda: setattr(model, "loss_function", "bad")):
        with pytest.raises(TypeError):
            bad_call()
    assert score_causal_loss(model.loss_function, logits, None, model.vocab, loss_kwargs={}) is None
    min_loss = score_causal_loss(lambda a, b, c: ForCausalLMLoss(a, b, c), logits, labels, model.vocab, loss_kwargs={})
    torch.testing.assert_close(min_loss, ForCausalLMLoss(logits, labels, model.vocab))
    spy = _SingleReadMap({"shift_labels": labels, "ignore_index": 5, "num_items_in_batch": torch.tensor(6)})
    score_causal_loss(model.loss_function, logits, labels, model.vocab, loss_kwargs=spy)
    assert spy.reads == {"shift_labels": 1, "ignore_index": 1, "num_items_in_batch": 1}

    class _ModuleLoss(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.scale = torch.nn.Parameter(torch.tensor(2.0))

        def forward(self, lg, lb, vs, **_kw):
            return self.scale * ForCausalLMLoss(lg, lb, vs)

    base_state_keys = set(model.state_dict())
    model.loss_function = _ModuleLoss()
    assert not ({"loss_function", "_loss_function"} & set(model._modules)) and set(model.state_dict()) == base_state_keys
    ref_logits = model(input_ids=labels, use_cache=False).logits
    torch.testing.assert_close(model(input_ids=labels, labels=labels, use_cache=False).loss, 2.0 * ForCausalLMLoss(ref_logits, labels, model.vocab))

    seen: list[tuple[object, int, object, float]] = []

    def custom_loss(lg, lb, vs, num_items_in_batch=9, ignore_index=-99, shift_labels=labels, z_loss=0.0, **_extra):
        seen.append((num_items_in_batch, ignore_index, shift_labels, z_loss))
        return ForCausalLMLoss(lg, lb, vs, num_items_in_batch, ignore_index, shift_labels) + z_loss * lg.float().square().mean()

    model.loss_function = custom_loss
    before_keys, opts = set(model.__dict__), {"z_loss": 0.25}
    out = model(input_ids=labels, labels=labels, use_cache=False, **opts)
    assert opts == {"z_loss": 0.25} and set(model.__dict__) == before_keys and seen == [(9, -99, labels, 0.25)]
    torch.testing.assert_close(out.loss, custom_loss(out.logits, labels, model.vocab, **opts))
    for use_del in (False, True):
        model.loss_function = custom_loss
        delattr(model, "loss_function") if use_del else setattr(model, "loss_function", None)
        assert "_loss_function" not in model.__dict__ and model.loss_function is ForCausalLMLoss

    _check_policy_and_microbatches(model, policy="selected")
    pix_a, pix_b = torch.linspace(-0.5, 0.5, 4 * 48).reshape(1, 4, 48), torch.linspace(0.5, -0.5, 4 * 48).reshape(1, 4, 48)
    pool, grid = torch.tensor([[0, 1, 2, 3]]), torch.tensor([[1, 1, 0, 0]])
    mm_a = {"pixel_values": pix_a, "image_token_pooling": pool, "image_grids": grid}
    mm_b = {"pixel_values": pix_b, "image_token_pooling": pool, "image_grids": grid}
    mm_batch = {
        "pixel_values": torch.cat((pix_a, pix_b)), "image_token_pooling": torch.cat((pool, pool)),
        "image_grids": torch.cat((grid, grid)), "image_num_crops": torch.tensor([1, 1]),
    }
    _check_policy_and_microbatches(
        model, policy="selected", ids=torch.tensor([[67, 4, 5, 2]]),
        batch_ids=torch.tensor([[67, 4, 5, 2], [67, 3, 1, 4]]), batch_kwargs=mm_batch, micro=(mm_a, mm_b), **mm_a,
    )
    _check_policy_and_microbatches(step5._tiny_text_model()[1], policy="full")
    step_vl_cfg, _ = step5._tiny_vl_model()
    step_vl_cfg.image_token_len = 1
    step_vl = Step5ForConditionalGeneration(step_vl_cfg).eval()
    _check_policy_and_microbatches(step_vl, policy="full")
    img_a, img_b = torch.linspace(-0.5, 0.5, 3 * 16 * 16).reshape(1, 3, 16, 16), torch.linspace(0.5, -0.5, 3 * 16 * 16).reshape(1, 3, 16, 16)
    _check_policy_and_microbatches(
        step_vl, policy="full", ids=torch.tensor([[60, 4, 5, 2]]), batch_ids=torch.tensor([[60, 4, 5, 2], [60, 3, 1, 4]]),
        batch_kwargs={"pixel_values": torch.cat((img_a, img_b))}, micro=({"pixel_values": img_a}, {"pixel_values": img_b}), pixel_values=img_a,
    )


def test_paligemma_loss_options(paligemma_model):  # noqa: F811
    _check_loss(paligemma_model)


def test_voxtral_realtime_loss_options():
    torch.manual_seed(7)
    model = vox.VoxtralRealtimeForConditionalGeneration(vox.VoxtralRealtimeConfig(**vox.tiny_fields()))
    _check_loss(model, input_features=torch.linspace(-1, 1, 8 * 32).reshape(1, 8, 32), num_delay_tokens=6)


@pytest.mark.parametrize(
    "build",
    [
        pytest.param(lambda: Molmo2ForConditionalGeneration(Molmo2Config(**molmo2.tiny_config())), id="molmo2"),
        pytest.param(tiny_model, id="qwen3_asr"),
        pytest.param(lambda: Qwen4ForCausalLM(text_config(False)), id="qwen4"),
        pytest.param(lambda: step5._tiny_text_model()[1], id="step5_text"),
        pytest.param(lambda: step5._tiny_vl_model()[1], id="step5_vl"),
        pytest.param(lambda: robotics.Step3VL10BForCausalLM(robotics._tiny_config()), id="step_robotics"),
        pytest.param(
            lambda: video.VideoLlama3ForConditionalGeneration(video.VideoLlama3Config(**video.tiny_options())),
            id="video_llama_3",
        ),
        pytest.param(
            lambda: RwkvForCausalLM(RwkvConfig(vocab_size=64, hidden_size=32, num_hidden_layers=4, rescale_every=2)),
            id="rwkv",
        ),
        pytest.param(
            lambda: xLSTMForCausalLM(
                xLSTMConfig(
                    vocab_size=64,
                    hidden_size=64,
                    embedding_dim=64,
                    num_heads=4,
                    num_blocks=2,
                    num_hidden_layers=2,
                    qk_dim_factor=1.0,
                    v_dim_factor=1.0,
                )
            ),
            id="xlstm",
        ),
        pytest.param(
            lambda: ReformerModelWithLMHead(
                ReformerConfig(
                    is_decoder=True,
                    vocab_size=64,
                    hidden_size=32,
                    feed_forward_size=64,
                    attn_layers=["local", "lsh"],
                    num_attention_heads=4,
                    attention_head_size=8,
                    local_attn_chunk_length=4,
                    lsh_attn_chunk_length=4,
                    hash_seed=17,
                    num_hashes=2,
                    num_buckets=[2, 4],
                    axial_pos_shape=[4, 8],
                    axial_pos_embds_dim=[16, 16],
                    max_position_embeddings=32,
                    axial_pos_embds=False,
                )
            ),
            id="reformer",
        ),
        pytest.param(
            lambda: RecurrentGemmaForCausalLM(
                RecurrentGemmaConfig(
                    hidden_size=32,
                    vocab_size=64,
                    intermediate_size=64,
                    num_hidden_layers=2,
                    num_attention_heads=4,
                    num_key_value_heads=2,
                    block_types=["recurrent", "attention"],
                    attention_window_size=4,
                )
            ),
            id="recurrent_gemma",
        ),
    ],
)
def test_causal_loss_options(build):
    torch.manual_seed(7)
    _check_loss(build())
