# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
import json
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from gptqmodel_torch.calibration import _inverse_factor, _quantize_projection
from gptqmodel_torch.gptq import GPTQLinear, quantize_gptq_weight


def test_error_feedback_reduces_activation_weighted_error():
    torch.manual_seed(77)
    weight = torch.randn(24, 32)
    mix = torch.randn(3, 32)
    inputs = torch.randn(128, 3) @ mix + .02 * torch.randn(128, 32)
    holdout = torch.randn(128, 3) @ mix + .02 * torch.randn(128, 32)
    gram = inputs.T @ inputs / len(inputs)
    factor, order, dead = _inverse_factor(gram, .01, True)
    calibrated = _quantize_projection(weight, factor, order, dead, 16, "gptq_v2")
    rtn = quantize_gptq_weight(weight, group_size=16)
    projection = GPTQLinear(32, 24, 16, False, checkpoint_format="gptq_v2")
    errors = []
    for packed in (calibrated, rtn):
        projection.load_state_dict(packed)
        errors.append((projection(holdout) - holdout @ weight.T).square().mean())
    assert errors[0] < errors[1] * .4
    assert calibrated["g_idx"].unique().tolist() == [0, 1]
    assert not calibrated["g_idx"].equal(rtn["g_idx"])


def test_blocked_sharded_calibration_and_reload(tmp_path):
    from safetensors.torch import save_file

    from tests.test_standalone_checkpoint_io import _dense

    torch.manual_seed(74)
    directory, state = _dense(tmp_path)
    keys = sorted(state)
    shard_map = {}
    for part in range(2):
        filename = f"model-{part}.safetensors"
        shard = {name: state[name] for name in keys[part::2]}
        shard_map.update(dict.fromkeys(shard, filename))
        save_file(shard, directory / filename)
    (directory / "model.safetensors.index.json").write_text(json.dumps({"weight_map": shard_map}))
    program = """
import sys
from pathlib import Path
import torch
from tests.test_standalone_llama import _block_model_dependencies
_block_model_dependencies()
from gptqmodel_torch import load_checkpoint
from gptqmodel_torch.checkpoint import quantize_checkpoint
torch.set_num_threads(1)
root = Path(sys.argv[1])
data = [[1, 3, 2, 4, 5], [3, 5, 2, 6], [4, 4, 9, 9, 2, 5]]
paths = []
for i, samples in enumerate([data, [[7, 8, 7, 2], [4, 9, 11, 1]]]):
    out = root / str(i)
    quantize_checkpoint(root / 'dense', out, group_size=16, checkpoint_format='gptq_v2',
                        calibration_data=iter(samples), desc_act=True)
    paths.append(out)
models = [load_checkpoint(p) for p in paths]
assert any(not dict(models[0].named_buffers())[name].equal(t) for name,t in models[1].named_buffers()
           if name.endswith('.qweight'))
ids = torch.tensor([[1, 3, 2, 4]])
for device in (['cpu', 'cuda'] if torch.cuda.is_available() else ['cpu']):
    model = models[0].to(device)
    logits = model(ids.to(device)).logits
    assert torch.isfinite(logits).all()
    dispatch = model.continuous_dispatch()
    dispatch.submit('a', ids[0].tolist(), max_new_tokens=1)
    while not (events := dispatch.step()):
        pass
    assert events == [('a', logits[0,-1].argmax().item(), True)]
"""
    subprocess.run([sys.executable, "-c", program, str(tmp_path)], check=True,
                   cwd=Path(__file__).resolve().parents[1], timeout=120)


@pytest.mark.parametrize("bad", [[], [[-1, 1]], [[False, True]]])
def test_invalid_calibration_never_publishes(tmp_path, bad):
    from safetensors.torch import save_file

    from gptqmodel_torch.checkpoint import quantize_checkpoint
    from tests.test_standalone_checkpoint_io import _dense

    source, state = _dense(tmp_path)
    save_file(state, source / "model.safetensors")
    output = tmp_path / "out"
    with pytest.raises(ValueError):
        quantize_checkpoint(source, output, checkpoint_format="gptq_v2", group_size=16, calibration_data=bad)
    assert not output.exists()


def test_calibrated_llama_reduces_heldout_logit_error(tmp_path):
    from transformers import LlamaConfig, LlamaForCausalLM

    from gptqmodel_torch import load_checkpoint
    from gptqmodel_torch.checkpoint import quantize_checkpoint

    torch.manual_seed(503)
    config = LlamaConfig(vocab_size=40, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                         num_attention_heads=4, num_key_value_heads=2, tie_word_embeddings=False)
    dense = LlamaForCausalLM(config).eval()
    # Token embeddings share a low-dimensional subspace; unseen sequences still
    # exercise the dominant feature correlations seen in the calibration corpus.
    with torch.no_grad():
        dense.model.embed_tokens.weight.copy_(torch.randn(40, 4) @ torch.randn(4, 32) * .025)
    dense.save_pretrained(tmp_path / "source")
    samples = torch.randint(40, (16, 12))
    holdout = torch.randint(40, (8, 12))
    with torch.inference_mode():
        expected = dense(input_ids=holdout).logits
        losses = []
        for name, calibration in (("rtn", None), ("calibrated", [samples])):
            dest = tmp_path / name
            quantize_checkpoint(tmp_path / "source", dest, checkpoint_format="gptq_v2", group_size=16,
                                calibration_data=calibration)
            logits = load_checkpoint(dest)(holdout).logits
            losses.append((logits - expected).square().mean())
    assert losses[1] < losses[0]


def test_mixed_source_replays_in_embedding_dtype_and_retains_scale_dtype(tmp_path):
    from safetensors.torch import load_file, save_file

    from gptqmodel_torch import load_checkpoint
    from gptqmodel_torch.checkpoint import quantize_checkpoint
    from tests.test_standalone_checkpoint_io import _dense

    source, state = _dense(tmp_path)
    state["model.embed_tokens.weight"] = state["model.embed_tokens.weight"].bfloat16()
    state["model.layers.0.self_attn.k_proj.weight"] = state["model.layers.0.self_attn.k_proj.weight"].half()
    save_file(state, source / "model.safetensors")
    target = tmp_path / "mixed"
    quantize_checkpoint(source, target, checkpoint_format="gptq", group_size=16,
                        calibration_data=[[1, 3, 4, 5], [5, 7, 1, 3]], desc_act=True)
    saved = load_file(target / "model.safetensors")
    assert saved["model.layers.0.self_attn.k_proj.scales"].dtype == torch.float16
    assert saved["model.layers.0.self_attn.q_proj.scales"].dtype == torch.float32
    out = load_checkpoint(target)(torch.tensor([[1, 2, 3]])).logits
    assert out.isfinite().all() and out.dtype == torch.bfloat16
