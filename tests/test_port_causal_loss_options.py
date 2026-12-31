# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Verify native causal heads preserve the loss contract during gradient accumulation."""

import pytest
import torch
from torch.nn import functional as F

from gptqmodel.models.ports.recurrent_gemma import RecurrentGemmaConfig, RecurrentGemmaForCausalLM
from gptqmodel.models.ports.reformer import ReformerConfig, ReformerModelWithLMHead
from gptqmodel.models.ports.rwkv import RwkvConfig, RwkvForCausalLM
from gptqmodel.models.ports.xlstm import xLSTMConfig, xLSTMForCausalLM
from tests.module_tree import test_step5_plan as step5
from tests.module_tree import test_step_robotics_plan as robotics
from tests.module_tree import test_video_llama_3_port as video
from tests.module_tree import test_voxtral_realtime_port as vox
from tests.test_paligemma_local import model as paligemma_model  # noqa: F401
from tests.test_qwen3_asr_local import tiny_model
from tests.test_qwen4_released_ports import Qwen4ForCausalLM, text_config


def _check_loss(model, **kwargs):
    ids = torch.tensor([[1, 4, 5, 2]])
    targets = torch.tensor([[3, 2, -7, 1]])
    output = model.eval()(
        input_ids=ids,
        labels=ids,
        use_cache=False,
        shift_labels=targets,
        num_items_in_batch=6,
        ignore_index=-7,
        **kwargs,
    )
    expected = F.cross_entropy(output.logits.float().transpose(1, 2), targets, ignore_index=-7, reduction="sum") / 6
    torch.testing.assert_close(output.loss, expected)


def test_paligemma_loss_options(paligemma_model):  # noqa: F811
    _check_loss(paligemma_model)


def test_voxtral_realtime_loss_options():
    model = vox.VoxtralRealtimeForConditionalGeneration(vox.VoxtralRealtimeConfig(**vox.tiny_fields()))
    _check_loss(model, input_features=torch.linspace(-1, 1, 8 * 32).reshape(1, 8, 32), num_delay_tokens=6)


@pytest.mark.parametrize(
    "build",
    [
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
    _check_loss(build())
