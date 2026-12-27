# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import torch

from gptqmodel.models.definitions.ernie4_5_moe import Ernie4_5_MoeQModel
from gptqmodel.models.ports.native.ernie4_5_moe.modeling_ernie4_5_moe import (
    Ernie4_5_MoeConfig,
    Ernie4_5_MoeForCausalLM,
)
from gptqmodel.utils.looper_helpers import forward_batch_worker


class _Processor:
    def _set_current_batch_index(self, index):
        pass

    def calibration_keep_mask(self, keep, **kwargs):
        return keep


def test_ernie_eager_replay_preserves_captured_causality_without_batching():
    config = Ernie4_5_MoeConfig(
        vocab_size=32, hidden_size=16, intermediate_size=24, num_hidden_layers=3,
        num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=64,
        moe_intermediate_size=12, moe_k=2, moe_num_experts=3, moe_num_shared_experts=1,
        moe_layer_start_index=1,
    )
    config._attn_implementation = "eager"
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        model = Ernie4_5_MoeForCausalLM(config).eval()
    layer = model.model.layers[0]
    captured = {}

    def save(_layer, args, kwargs, output):
        captured.update(args=args, kwargs=kwargs, output=output)

    hook = layer.register_forward_hook(save, with_kwargs=True)
    try:
        with torch.inference_mode():
            model(torch.tensor([[2, 7, 3, 11, 19]]), use_cache=False)
    finally:
        hook.remove()

    kwargs = dict(captured["kwargs"])
    mask = kwargs.pop("attention_mask")
    positions = kwargs.pop("position_ids")
    assert mask is not None
    _, actual, _ = forward_batch_worker(
        layer, _Processor(), 0, list(captured["args"]), kwargs, mask, positions,
        support_batch_quantize=Ernie4_5_MoeQModel.support_batch_quantize,
        is_lm_head_module=False, need_output=True, reuse_kv=False, prev_kv=None,
    )
    torch.testing.assert_close(actual, captured["output"], rtol=0, atol=0)
