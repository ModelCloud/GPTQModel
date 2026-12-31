# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
import pytest
import torch
from test_llama_local_port import save_tokenizer
from test_seq_decoders_local_port import FAMILIES
from transformers import AutoConfig, AutoModelForCausalLM

from gptqmodel import BACKEND, CalibrationConfig, DtypeConfig, EagerAttn, GPTQModel, OffloadConfig, PlacementConfig
from gptqmodel.models.auto import MODEL_MAP
from gptqmodel.nn_modules.qlinear import BaseQuantLinear
from gptqmodel.quantization.config import AWQConfig, GPTQConfig


@pytest.mark.parametrize("family", FAMILIES + ("bart", "whisper", "xglm", "prophetnet", "xlm"))
@pytest.mark.parametrize("recipe", [GPTQConfig, AWQConfig])
def test_decoder_quantization_reload(family, recipe, tmp_path):
    options = {"d_model": 32, "vocab_size": 64, "decoder_layers": 1, "decoder_attention_heads": 4,
                   "encoder_attention_heads": 4, "decoder_ffn_dim": 64, "pad_token_id": 1, "bos_token_id": 0,
                   "eos_token_id": 2, "decoder_start_token_id": 2, "max_position_embeddings": 64, "attn_implementation": "eager"}
    if family == "xglm":
        options.update(num_layers=1, attn_heads=4, ffn_dim=64)
    if family == "xlm":
        options = {"vocab_size": 64, "emb_dim": 32, "n_layers": 1, "n_heads": 4, "causal": True}
    if family == "prophetnet":
        for key in ("d_model", "decoder_layers", "decoder_attention_heads", "encoder_attention_heads"):
            del options[key]
        options.update(hidden_size=32, num_decoder_layers=1, num_decoder_attention_heads=4, num_encoder_attention_heads=4)
    source = AutoModelForCausalLM.from_config(AutoConfig.for_model(family, **options))
    path = tmp_path / "original"
    source.save_pretrained(path)
    save_tokenizer(path)
    config = recipe(placement=PlacementConfig(device="cpu"), bits=4, group_size=16, offload=OffloadConfig(enabled=True, path=str(tmp_path / 'offload')))
    model = GPTQModel.load(str(path), quantization=config, backend=BACKEND.TORCH, dtypes=DtypeConfig(compute=torch.float16),
                           attn=EagerAttn())
    assert type(model) is MODEL_MAP[family]
    ids = torch.tensor([[3, 10, 21, 7, 3, 10, 21, 7]])
    samples = [{"input_ids": x, "attention_mask": torch.ones_like(x)} for x in (ids, ids.flip(-1))]
    model.quantize(CalibrationConfig(dataset=samples, min_length=1, batch_size=1), backend=BACKEND.TORCH)
    prefix = "model.layers.0." if family == "xglm" else "model.decoder.layers.0."
    # Canonical runtime leaves (`q`/`k`/`v`/`out`); `_proj` spellings exist only
    # at the checkpoint boundary.
    packed = {prefix + name for name in ("up", "down", "self_attn.q", "self_attn.k",
                                          "self_attn.v", "self_attn.out")}
    if family == "prophetnet":
        packed = {"prophetnet.decoder.layers.0." + n for n in ("self_attn.query_proj", "self_attn.key_proj",
                  "self_attn.value_proj", "self_attn.out", "self_attn.relative_pos_embeddings",
                  "mlp.intermediate", "mlp.output")}
    if family == "xlm":
        # Canonical runtime leaves; the released `q_lin`/`lin1` spellings only
        # exist at the checkpoint boundary.
        packed = {"transformer.layers.0." + n for n in ("self_attn.q", "self_attn.k", "self_attn.v",
                                                        "self_attn.out", "ffns.up", "ffns.down")}
    assert {n for n, m in model.model.named_modules() if isinstance(m, BaseQuantLinear)} == packed
    with torch.inference_mode():
        before = model.model(ids, use_cache=False).logits
    output = tmp_path / "packed"
    model.save(str(output))
    reloaded = GPTQModel.load(str(output), backend=BACKEND.TORCH, placement=PlacementConfig(device="cpu"), dtypes=DtypeConfig(compute=torch.float16),
                              attn=EagerAttn())
    with torch.inference_mode():
        after = reloaded.model(ids, use_cache=False).logits
    assert torch.isfinite(after).all()
    torch.testing.assert_close(before, after, atol=0, rtol=0)
