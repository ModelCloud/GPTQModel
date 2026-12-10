# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

from gptqmodel_torch import load_checkpoint
from gptqmodel_torch.checkpoint import checkpoint_tensors, quantize_checkpoint
from tests.test_nemotron_labs_diffusion_local_port import Model, tiny_model
from tests.test_standalone_beam import unpack_weights
from tests.test_torch_diffusion_dispatch import _drain


@pytest.fixture(scope="module", params=[8.0, 0.25], ids=["extended-yarn", "shortened-yarn"])
def source(request, tmp_path_factory):
    directory = tmp_path_factory.mktemp("nemotron-labs-source")
    model = tiny_model(
        hidden_size=32, intermediate_size=64,
        rope_parameters={
            "rope_type": "yarn", "rope_theta": 10000.0, "factor": request.param,
            "mscale": 1.0, "mscale_all_dim": 1.0,
            "original_max_position_embeddings": 8, "llama_4_scaling_beta": 0.1,
        },
    )
    model.save_pretrained(directory)
    return directory, model.config


@pytest.mark.parametrize("fmt", ["gemm", "gptq_v2"])
@pytest.mark.parametrize("device", [
    "cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")),
])
@torch.inference_mode()
def test_packed_nemotron_labs_diffusion_matches_encoder_and_sampler(source, tmp_path, fmt, device):
    directory, config = source
    packed = quantize_checkpoint(directory, tmp_path / fmt, group_size=16, checkpoint_format=fmt)
    model = load_checkpoint(packed, device=device, dtype=torch.float32)
    tensors = dict(checkpoint_tensors(packed))
    assert "diffusion_head.weight" in tensors
    assert "encoder.layers.1.self_attn.q_proj.qweight" in tensors
    assert model.encoder.embed_tokens.weight is not model.diffusion_head.weight
    reference = Model(config).eval().to(device)
    reference.load_state_dict(unpack_weights(tensors, fmt, 16, torch.float32))

    ids = torch.tensor([[4, 6, 8, 5, 10, 13, 9], [10, 4, 3, 7, 6, 8, 9]], device=device)
    position = torch.arange(7, 14, device=device)[None]
    for diffusion in (False, True):
        actual = model(ids, position_ids=position, diffusion_lm=diffusion).logits
        expected = reference(ids, position_ids=position, diffusion_lm=diffusion).logits
        torch.testing.assert_close(actual, expected, atol=3e-5, rtol=2e-5)

    prefix, draft = ids[:, :4], ids[:, 4:]
    own = model(prefix, use_cache=True, diffusion_lm=False).cache
    oracle = reference(prefix, use_cache=True, diffusion_lm=False).past_key_values
    expected = reference(draft, cache=oracle, use_cache=False, diffusion_lm=True).logits
    committed = [(layer.keys.clone(), layer.values.clone()) for layer in own.layers]
    torch.testing.assert_close(model(draft, cache=own, diffusion_lm=True).logits, expected, atol=3e-5, rtol=2e-5)
    assert own.get_seq_length() == prefix.size(1)
    for actual, (keys, values) in zip(own.layers, committed, strict=True):
        torch.testing.assert_close(actual.keys, keys, atol=0, rtol=0)
        torch.testing.assert_close(actual.values, values, atol=0, rtol=0)

    assert torch.equal(model.ar_generate(ids, max_new_tokens=8)[0], reference.ar_generate(ids, max_new_tokens=8)[0])
    for causal, threshold, temperature in ((True, None, 0.0), (False, 0.1, 0.15)):
        settings = {"block_length": 4, "causal_context": causal, "threshold": threshold, "temperature": temperature}
        torch.manual_seed(115)
        expected, nfe = reference.generate(ids, max_new_tokens=8, **settings)
        torch.manual_seed(115)
        actual, packed_nfe = model.generate(ids, max_new_tokens=8, **settings)
        assert torch.equal(actual, expected)
        assert packed_nfe == nfe
        torch.manual_seed(115)
        engine = model.continuous_dispatch(page_size=2, generation_kwargs=settings)
        for i, row in enumerate(ids):
            engine.submit(i, row, max_new_tokens=8)
        events = _drain(engine, len(ids))
        for i in range(len(ids)):
            assert [token for key, token, _ in events if key == i] == expected[i, ids.size(1):].tolist()

    engine = model.continuous_dispatch(page_size=2, generation_kwargs={"block_length": 4})
    first = reference.generate(ids[:1], max_new_tokens=4, block_length=4)[0][0, ids.size(1)].item()
    engine.submit("reuse", ids[0], max_new_tokens=4)
    assert engine.step() == []
    assert engine.cancel("reuse")
    engine.submit("reuse", ids[0], max_new_tokens=4, eos_token_ids=[first, (first + 1) % config.vocab_size])
    assert _drain(engine, 1) == [("reuse", first, True)]
