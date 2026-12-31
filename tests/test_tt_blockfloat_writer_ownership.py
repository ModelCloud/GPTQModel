# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""Native TT checkpoints preserve the dense state alongside packed projections."""

import pytest
import torch
from safetensors.torch import load_file, save_file

from gptqmodel import BACKEND, DtypeConfig, GPTQModel, PlacementConfig
from gptqmodel.models.ports.native.gemma4_unified.configuration_gemma4_unified import Gemma4UnifiedTextConfig
from gptqmodel.models.ports.native.gemma4_unified.modeling_gemma4_unified import Gemma4UnifiedForCausalLM
from gptqmodel.nn_modules.qlinear.tt_blockfloat import TTBlockfloatLinear
from gptqmodel.utils.tt_blockfloat_quant import save_blockfloat_model
from tests.test_tt_blockfloat_reload_bias_5650 import _packed_attn
from tests.tiny_remote_models import build_wordlevel_tokenizer


def test_save_keeps_persistent_native_decoder_buffers(tmp_path):
    config = Gemma4UnifiedTextConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=16,
        global_head_dim=16,
        num_global_key_value_heads=1,
        layer_types=["sliding_attention", "full_attention"],
        sliding_window=4,
        num_kv_shared_layers=0,
        attention_k_eq_v=False,
        tie_word_embeddings=False,
        attn_implementation="eager",
    )
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        model = Gemma4UnifiedForCausalLM(config).eval()
    for name, linear in list(model.named_modules()):
        if isinstance(linear, torch.nn.Linear) and name != "lm_head":
            packed = TTBlockfloatLinear(
                bits=4,
                in_features=linear.in_features,
                out_features=linear.out_features,
                bias=linear.bias is not None,
                backend=BACKEND.TT_BLOCKFLOAT,
                dtype=torch.float32,
            ).pack(linear)
            model.set_submodule(name, packed)

    scalar_names = ["model.layers.0.layer_scalar", "model.layers.1.layer_scalar"]
    for name, value in zip(scalar_names, (1.375, 0.625)):
        model.get_buffer(name).fill_(value)

    path = tmp_path / "saved"
    save_blockfloat_model(model, str(path), tokenizer=build_wordlevel_tokenizer(64))
    tensors = load_file(path / "model.safetensors")
    for name in scalar_names:
        torch.testing.assert_close(tensors[name], model.get_buffer(name), rtol=0, atol=0)
    assert not any(name.endswith("inv_freq") for name in tensors)

    reloaded = GPTQModel.load(str(path), backend=BACKEND.TT_BLOCKFLOAT, placement=PlacementConfig(device="cpu"), dtypes=DtypeConfig(compute=torch.float32))
    ids = torch.tensor([[5, 6, 7]])
    with torch.inference_mode():
        expected = model(ids, use_cache=False).logits
        actual = reloaded.model(ids, use_cache=False).logits
    assert torch.isfinite(expected).all()
    torch.testing.assert_close(actual, expected, rtol=0, atol=3e-7)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16], ids=["bf16", "fp16"])
def test_resave_off_grid_dense_weight_keeps_storage_dtype(tmp_path, dtype):
    released = "model.layers.0.mlp.down_proj.weight"
    runtime = "model.layers.0.mlp.down.weight"
    model, _ = _packed_attn()
    source = tmp_path / "source"
    save_blockfloat_model(model, str(source), tokenizer=build_wordlevel_tokenizer(32))

    # Make the source checkpoint own the real dense tensor at its original
    # precision, independently of the writer under test.
    archive = source / "model.safetensors"
    state = load_file(archive)
    dense = model.get_parameter(released).detach().to(dtype, copy=True)
    dense[0, 0] = 1.0
    dense[0, 1] = 0.133
    state[released] = dense
    save_file(state, archive, metadata={"format": "pt"})

    reloaded = GPTQModel.load(str(source), backend=BACKEND.TT_BLOCKFLOAT, placement=PlacementConfig(device="cpu"), dtypes=DtypeConfig(compute=dtype))
    torch.testing.assert_close(reloaded.model.get_parameter(runtime), dense, rtol=0, atol=0)
    output = tmp_path / "resaved"
    reloaded.save(str(output))
    saved = load_file(output / "model.safetensors")[runtime]
    assert saved.dtype == dtype
    assert torch.equal(saved.view(torch.uint8), dense.view(torch.uint8))
