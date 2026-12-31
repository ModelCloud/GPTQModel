# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""GPTQ solve onto the Tenstorrent block-float grid with exponent blocks along out_features.

A Tenstorrent device stores the weight operand of ``ttnn.linear(x, W^T)`` as
``[in_features, out_features]`` and shares one block-float exponent per 16
values of the *last* dim.  The default ``block_axis="in"`` solve blocks along
in_features, so uploading its result as ``W^T`` re-quantizes it on the host.
``block_axis="out"`` produces weights that are exactly on the grid of ``W^T``.
"""

from __future__ import annotations

import pytest
import torch

from gptqmodel import SaveConfig, ShardConfig
from gptqmodel.utils import tt_blockfloat_quant as bq


def _problem(out_features=64, in_features=128, tokens=512, seed=0):
    g = torch.Generator().manual_seed(seed)
    # Correlated activations with per-channel scale spread, so error feedback
    # and column ordering both matter.
    x = torch.randn(tokens, 32, generator=g) @ torch.randn(32, in_features, generator=g)
    x = x * torch.logspace(-1, 1, in_features)[torch.randperm(in_features, generator=g)]
    w = torch.randn(out_features, in_features, generator=g) * 0.02
    return x, w, x.T @ x


def _out_err(x, w, wq):
    ref = x @ w.T
    return float((ref - x @ wq.T).abs().sum() / ref.abs().sum())


@pytest.mark.parametrize("bits", [4, 8])
@pytest.mark.parametrize("act_order", [False, True])
def test_out_axis_solve_is_on_transposed_grid(bits, act_order):
    x, w, h = _problem()
    q = bq.gptq_solve_blockfloat(w, h, bits=bits, block_axis="out", act_order=act_order)
    assert q.shape == w.shape
    # On the grid of W^T (blocks along out_features) ...
    assert bq.is_on_blockfloat_grid(q, bits, block_axis="out")
    qt = q.T.contiguous()
    assert torch.equal(bq.quantize_blockfloat(qt, bits)[0], qt)
    # ... and therefore W^T round-trips exactly through the checkpoint code format.
    codes, exps = bq.decompose_blockfloat(qt, bits=bits)
    assert torch.equal(bq.recompose_blockfloat(codes, exps, bits=bits), qt)
    packed = bq._pack_codes(codes.to(torch.int64), bits)
    assert torch.equal(bq._unpack_codes(packed, bits, tuple(qt.shape)), codes)


@pytest.mark.parametrize("bits", [4, 8])
def test_out_axis_solve_beats_rounding(bits):
    x, w, h = _problem()
    rtn = bq.quantize_blockfloat(w.T.contiguous(), bits)[0].T
    for act_order in (False, True):
        q = bq.gptq_solve_blockfloat(w, h, bits=bits, block_axis="out", act_order=act_order)
        assert _out_err(x, w, q) < _out_err(x, w, rtn)


def test_act_order_helps_out_axis_bf4():
    x, w, h = _problem(seed=3)
    plain = bq.gptq_solve_blockfloat(w, h, bits=4, block_axis="out", act_order=False)
    ordered = bq.gptq_solve_blockfloat(w, h, bits=4, block_axis="out", act_order=True)
    assert _out_err(x, w, ordered) < _out_err(x, w, plain)


def test_in_axis_result_is_not_on_transposed_grid():
    """The historical layout is what forces a device-side re-quantization."""

    x, w, h = _problem()
    q = bq.gptq_solve_blockfloat(w, h, bits=4)
    assert bq.is_on_blockfloat_grid(q, 4, block_axis="in")
    assert not bq.is_on_blockfloat_grid(q, 4, block_axis="out")


def test_lazy_batch_matches_unbatched_update():
    """The lazy-batch tail GEMM is an exact reordering of the rank-1 updates."""

    x, w, h = _problem(out_features=32, in_features=96)
    a = bq._gptq_solve_blockfloat_out(
        w, h, bits=8, damp=0.01, block=16, grid="blockfloat", act_order=False, lazy_block=128
    )
    b = bq._gptq_solve_blockfloat_out(
        w, h, bits=8, damp=0.01, block=16, grid="blockfloat", act_order=False, lazy_block=1
    )
    # Same grid decisions; only float32 summation order differs.
    assert float((a - b).abs().max()) <= float(a.abs().max()) * 2 ** -6


def test_column_quantizer_matches_matrix_quantizer():
    g = torch.Generator().manual_seed(1)
    col = torch.randn(64, generator=g) * torch.logspace(-3, 0, 64)
    for bits in (4, 8):
        expect = bq.quantize_blockfloat(col.reshape(4, 16), bits)[0].reshape(-1)
        assert torch.equal(bq.quantize_blockfloat_column(col, bits), expect)


def test_argument_validation():
    x, w, h = _problem(out_features=32, in_features=32)
    with pytest.raises(ValueError, match="block_axis"):
        bq.gptq_solve_blockfloat(w, h, block_axis="rows")
    with pytest.raises(ValueError, match="act_order"):
        bq.gptq_solve_blockfloat(w, h, act_order=True)  # in-axis + act_order
    with pytest.raises(ValueError, match="out_features"):
        bq.gptq_solve_blockfloat(w[:24], h, block_axis="out")
    with pytest.raises(ValueError, match="grid"):
        bq.gptq_solve_blockfloat(w, h, block_axis="out", grid="uniform")


def test_quantize_model_out_axis_embedding_and_layers():
    transformers = pytest.importorskip("transformers")
    cfg = transformers.LlamaConfig(
        vocab_size=256, hidden_size=64, intermediate_size=128, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2, tie_word_embeddings=True,
    )
    torch.manual_seed(0)
    model = transformers.LlamaForCausalLM(cfg).eval()

    class _Tok:
        def __call__(self, text, return_tensors=None, **_):
            ids = torch.tensor([[ord(c) % 256 for c in text]])
            return type("E", (), {"input_ids": ids})()

    report = bq.quantize_model_blockfloat(
        model, _Tok(), bits={"*": 4, "o_proj": 8}, nsamples=2,
        text=["the quick brown fox jumps over the lazy dog " * 20] * 4,
        embed_bits=8, block_axis="out", act_order=True,
    )
    assert report and all(v["on_grid"] for v in report.values())
    for name, module in model.named_modules():
        if isinstance(module, torch.nn.Linear) and ".layers." in f".{name}":
            bits = 8 if name.endswith("o_proj") else 4
            assert bq.is_on_blockfloat_grid(module.weight, bits, block_axis="out"), name
    assert bq.is_on_blockfloat_grid(model.model.embed_tokens.weight, 8, block_axis="out")


# --- checkpoint / module format -------------------------------------------------


def _tiny_llama():
    transformers = pytest.importorskip("transformers")
    cfg = transformers.LlamaConfig(
        vocab_size=256, hidden_size=64, intermediate_size=128, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2, tie_word_embeddings=True,
    )
    torch.manual_seed(0)
    return transformers.LlamaForCausalLM(cfg).eval()


class _Tok:
    def __call__(self, text, return_tensors=None, **_):
        ids = torch.tensor([[ord(c) % 256 for c in text]])
        return type("E", (), {"input_ids": ids})()

    def save(self, *_args, **_kwargs):
        return None


@pytest.mark.parametrize("bits", [4, 8])
def test_linear_module_out_axis_stores_transpose(bits):
    from gptqmodel.nn_modules.qlinear.tt_blockfloat import TTBlockfloatLinear
    from gptqmodel.utils.backend import BACKEND

    torch.manual_seed(1)
    lin = torch.nn.Linear(48, 32, bias=True)
    mod = TTBlockfloatLinear(bits=bits, in_features=48, out_features=32, bias=True,
                             backend=BACKEND.TT_BLOCKFLOAT, dtype=torch.float32, block_axis="out")
    mod.pack(lin)
    assert [int(v) for v in mod.code_shape] == [48, 32]
    assert tuple(mod.exponents.shape) == (48, 2)
    w = mod.dequantize()
    assert w.shape == (32, 48)
    assert bq.is_on_blockfloat_grid(w, bits, block_axis="out")
    expect = bq.quantize_blockfloat(lin.weight.detach().T.contiguous(), bits)[0].T
    assert torch.equal(w, expect)
    x = torch.randn(3, 48)
    torch.testing.assert_close(mod(x), torch.nn.functional.linear(x, expect, lin.bias.detach()))


def test_out_axis_needs_out_features_multiple_of_block():
    from gptqmodel.nn_modules.qlinear.tt_blockfloat import TTBlockfloatLinear
    from gptqmodel.utils.backend import BACKEND

    with pytest.raises(ValueError, match="out_features"):
        TTBlockfloatLinear(bits=4, in_features=32, out_features=24, bias=False,
                           backend=BACKEND.TT_BLOCKFLOAT, block_axis="out")


def test_out_axis_checkpoint_round_trip(tmp_path):
    import json

    model = _tiny_llama()
    bq.quantize_model_blockfloat(
        model, _Tok(), bits={"*": 4, "o_proj": 8}, nsamples=2,
        text=["the quick brown fox jumps over the lazy dog " * 20] * 4,
        embed_bits=8, block_axis="out", act_order=True,
    )
    ids = torch.tensor([[1, 5, 9, 33, 77, 120]])
    with torch.no_grad():
        before = model(ids).logits
    info = bq.save_blockfloat_model(model, str(tmp_path), bits={"*": 4, "o_proj": 8},
                                    embed_bits=8, block_axis="out")
    qcfg = json.load(open(tmp_path / "config.json"))["quantization_config"]
    assert qcfg["block_axis"] == "out"
    assert info["layers"] == 2 * 7 + 1
    state = bq.load_hf_state_dict(src=str(tmp_path))
    assert [int(v) for v in state["model.layers.0.mlp.down_proj.code_shape"]] == [128, 64]
    assert [int(v) for v in state["model.embed_tokens.code_shape"]] == [64, 256]

    reloaded, restored, _ = bq.build_blockfloat_model(src=str(tmp_path), dtype=torch.float32)
    assert len(restored) == 15
    assert reloaded.model.layers[0].mlp.down.block_axis == "out"
    assert reloaded.lm_head.embedding is reloaded.model.token_embedding
    for legacy, runtime in (
        ("model.embed_tokens", reloaded.model.token_embedding),
        ("model.layers.0.self_attn.q_proj", reloaded.model.layers[0].self_attn.q),
        ("model.layers.0.mlp.down_proj", reloaded.model.layers[0].mlp.down),
    ):
        for leaf in ("codes", "exponents", "code_shape"):
            assert torch.equal(state[f"{legacy}.{leaf}"], getattr(runtime, leaf))
    with torch.no_grad():
        after = reloaded(ids).logits
    assert torch.equal(before, after)

    # Re-saving the loaded model keeps the axis and the bytes.
    again = tmp_path / "again"
    bq.save_blockfloat_model(reloaded, str(again))
    assert json.load(open(again / "config.json"))["quantization_config"]["block_axis"] == "out"
    state2 = bq.load_hf_state_dict(src=str(again))
    canonical, canonical_restored, _ = bq.build_blockfloat_model(src=str(again), dtype=torch.float32)
    assert canonical_restored == restored
    assert set(state2) == set(canonical.state_dict())
    for name, value in canonical.state_dict().items():
        assert torch.equal(value, state2[name]), name
    with torch.no_grad():
        assert torch.equal(canonical(ids).logits, after)


def test_in_axis_checkpoint_config_unchanged(tmp_path):
    import json

    model = _tiny_llama()
    bq.quantize_model_blockfloat(model, _Tok(), bits=4, nsamples=2,
                                 text=["hello world " * 50] * 4, embed_bits=8)
    bq.save_blockfloat_model(model, str(tmp_path), bits=4, embed_bits=8)
    assert "block_axis" not in json.load(open(tmp_path / "config.json"))["quantization_config"]


def test_out_axis_checkpoint_rejects_swapped_code_shape(tmp_path):
    from safetensors.torch import load_file, save_file

    model = _tiny_llama()
    bq.quantize_model_blockfloat(model, _Tok(), bits=4, nsamples=2,
                                 text=["hello world " * 50] * 4, embed_bits=8,
                                 block_axis="out")
    bq.save_blockfloat_model(model, str(tmp_path), bits=4, embed_bits=8, block_axis="out")
    shard = next(p for p in tmp_path.glob("*.safetensors"))
    tensors = load_file(str(shard))
    key = next(k for k in tensors if k.endswith("down_proj.code_shape"))
    tensors[key] = tensors[key].flip(0)
    save_file(tensors, str(shard), metadata={"format": "pt"})
    with pytest.raises(ValueError, match="code_shape"):
        bq.build_blockfloat_model(src=str(tmp_path), dtype=torch.float32)


def test_writer_rejects_axis_contradicting_packed_modules(tmp_path):
    model = _tiny_llama()
    bq.quantize_model_blockfloat(model, _Tok(), bits=4, nsamples=2,
                                 text=["hello world " * 50] * 4, embed_bits=8,
                                 block_axis="out")
    bq.save_blockfloat_model(model, str(tmp_path / "a"), bits=4, embed_bits=8, block_axis="out")
    reloaded, _, _ = bq.build_blockfloat_model(src=str(tmp_path / "a"), dtype=torch.float32)
    with pytest.raises(ValueError, match="contradicts"):
        bq.save_blockfloat_model(reloaded, str(tmp_path / "b"), block_axis="in")


# --- sequential calibration -------------------------------------------------


@pytest.mark.parametrize("block_axis", ["in", "out"])
def test_sequential_first_block_matches_one_pass_and_later_blocks_differ(block_axis):
    text = [("the quick brown fox jumps over the lazy dog %d " % i) * 12 for i in range(8)]
    one_pass, seq = _tiny_llama(), _tiny_llama()
    kw = {"bits": 4, "nsamples": 4, "text": text, "embed_bits": 8, "block_axis": block_axis,
          "act_order": block_axis == "out", "seqlen": 64}
    r1 = bq.quantize_model_blockfloat(one_pass, _Tok(), **kw)
    r2 = bq.quantize_model_blockfloat(seq, _Tok(), sequential=True, **kw)
    assert set(r1) == set(r2) and all(v["on_grid"] for v in r2.values())
    b0a, b0b = one_pass.model.layers[0], seq.model.layers[0]
    for (name, a), (_, b) in zip(b0a.named_parameters(), b0b.named_parameters()):
        # Same inputs reach block 0 in both modes; only Hessian scaling differs,
        # which GPTQ's relative damping makes irrelevant.
        torch.testing.assert_close(a, b, atol=0, rtol=0, msg=name)
    w1 = one_pass.model.layers[1].mlp.down_proj.weight
    w2 = seq.model.layers[1].mlp.down_proj.weight
    assert not torch.equal(w1, w2)


def test_sequential_beats_one_pass_on_calibration_loss():
    text = [("alpha beta gamma delta %d epsilon zeta eta theta " % i) * 8 for i in range(16)]
    dense = _tiny_llama()
    ids = torch.tensor([[ord(c) % 256 for c in text[3][:128]]])
    with torch.no_grad():
        ref = dense(ids).logits
    errs = {}
    for sequential in (False, True):
        m = _tiny_llama()
        bq.quantize_model_blockfloat(m, _Tok(), bits=4, nsamples=8, text=text, embed_bits=None,
                                     block_axis="out", act_order=True, sequential=sequential, seqlen=64)
        with torch.no_grad():
            errs[sequential] = float((m(ids).logits - ref).pow(2).mean())
    assert errs[True] <= errs[False] * 1.05, errs


def test_native_llama_embed_bits_rounds_packs_and_reloads_input_embedding(tmp_path):
    from gptqmodel.models.ports.native.llama.modeling_llama import LlamaConfig, LlamaForCausalLM

    torch.manual_seed(55)
    model = LlamaForCausalLM(LlamaConfig(
        vocab_size=256, hidden_size=32, intermediate_size=64, num_hidden_layers=1,
        num_attention_heads=4, num_key_value_heads=2, tie_word_embeddings=True,
    )).eval()
    path = "model.token_embedding"
    original = model.get_input_embeddings().weight.detach().clone()
    expected = bq.quantize_blockfloat(original, 8)[0]
    assert not torch.equal(expected, original)
    report = bq.quantize_model_blockfloat(
        model, _Tok(), bits=4, nsamples=2, seqlen=32,
        text=["through the passage " * 10] * 4, embed_bits=8,
    )
    assert report[path]["on_grid"]
    torch.testing.assert_close(model.get_input_embeddings().weight, expected, rtol=0, atol=0)

    bq.save_blockfloat_model(model, str(tmp_path), bits=4, embed_bits=8)
    state = bq.load_hf_state_dict(src=str(tmp_path))
    assert f"{path}.weight" not in state
    assert state[f"{path}.codes"].numel() == original.numel()
    loaded, _, info = bq.build_blockfloat_model(src=str(tmp_path), dtype=torch.float32)
    assert info["quantization_config"]["bits_per_layer"][path] == 8
    table = loaded.get_input_embeddings()
    assert table is loaded.lm_head.embedding
    ids = torch.tensor([[0, 31, 128, 255]])
    torch.testing.assert_close(table(ids), expected[ids], rtol=0, atol=0)
    with torch.no_grad():
        torch.testing.assert_close(loaded(ids).logits, model(ids).logits, rtol=0, atol=0)


def test_out_axis_checkpoint_reloads_odd_input_width_at_exact_packed_values(tmp_path):
    from transformers import LlamaConfig, LlamaForCausalLM

    from gptqmodel.nn_modules.qlinear.tt_blockfloat import TTBlockfloatLinear
    from gptqmodel.utils.backend import BACKEND

    model = LlamaForCausalLM(LlamaConfig(
        vocab_size=64, hidden_size=32, intermediate_size=49, num_hidden_layers=1,
        num_attention_heads=4, num_key_value_heads=2, tie_word_embeddings=True,
    )).eval()
    source = model.model.layers[0].mlp.down_proj
    with torch.no_grad():
        source.weight.fill_(1.0)
    bq.save_blockfloat_model(model, str(tmp_path), bits=4, block_axis="out")
    state = bq.load_hf_state_dict(src=str(tmp_path))
    key = "model.layers.0.mlp.down_proj"
    assert state[f"{key}.code_shape"].tolist() == [49, 32]
    assert state[f"{key}.exponents"].shape == (49, 2)

    target, _, _ = bq.build_blockfloat_model(src=str(tmp_path), dtype=torch.float32)
    loaded = target.model.layers[0].mlp.down
    assert loaded.block_axis == "out"
    assert torch.equal(loaded.codes, state[f"{key}.codes"])
    assert torch.equal(loaded.exponents, state[f"{key}.exponents"])
    x = torch.arange(49, dtype=torch.float32).reshape(1, 49)
    torch.testing.assert_close(loaded(x), torch.full((1, 32), 1176.0), rtol=0, atol=0)

    with pytest.raises(NotImplementedError, match="in_features"):
        TTBlockfloatLinear(bits=4, in_features=49, out_features=32, bias=False,
                           backend=BACKEND.TT_BLOCKFLOAT, block_axis="in")


def test_tt_blockfloat_save_honors_layer_layout_and_validates_options(tmp_path):
    from gptqmodel import GPTQModel, PlacementConfig
    from tests.test_tt_llama_decode import _checkpoint, _config

    path, _ = _checkpoint(tmp_path, _config())
    model = GPTQModel.load(path, placement=PlacementConfig(device="cpu"))
    rejected = tmp_path / "bad"
    with pytest.raises(ValueError, match="Unsupported shard layout"):
        model.save(str(rejected), config=SaveConfig(shard=ShardConfig(layout="unknown-layout")))
    assert not rejected.exists()

    output = tmp_path / "split"
    model.save(str(output), config=SaveConfig(shard=ShardConfig(layout="per_layer", max_shard_size="24KB")))
    assert list((output / "model.layers.0").glob("*.safetensors"))
    assert list((output / "model.layers.1").glob("*.safetensors"))
    reread = GPTQModel.load(str(output), placement=PlacementConfig(device="cpu"))
    expected = model.model.state_dict()
    actual = reread.model.state_dict()
    assert actual.keys() == expected.keys()
    for name in actual:
        torch.testing.assert_close(actual[name], expected[name], rtol=0, atol=0)


def test_tt_blockfloat_save_retires_obsolete_flat_checkpoint(tmp_path):
    from gptqmodel import GPTQModel, PlacementConfig
    from gptqmodel.weight_loader import read_checkpoint
    from tests.test_tt_llama_decode import _checkpoint, _config

    path, _ = _checkpoint(tmp_path, _config())
    model = GPTQModel.load(path, placement=PlacementConfig(device="cpu"))
    output = tmp_path / "published"
    model.save(str(output), config=SaveConfig(shard=ShardConfig(layout="single")))
    assert (output / "model.safetensors").is_file()

    with torch.no_grad():
        model.model.model.norm.weight.fill_(2)
    model.save(str(output), config=SaveConfig(shard=ShardConfig(layout="flat", max_shard_size="24KB")))
    key = "model.norm.weight"
    expected = model.model.model.norm.weight.detach()
    actual_weights = read_checkpoint(output, [key])
    torch.testing.assert_close(actual_weights[key], expected, rtol=0, atol=0)
    assert not (output / "model.safetensors").exists()
    assert list(output.glob("model-*-of-*.safetensors"))

    model.save(str(output), config=SaveConfig(shard=ShardConfig(layout="single")))
    assert set(output.rglob("*.safetensors")) == {output / "model.safetensors"}
    torch.testing.assert_close(read_checkpoint(output, [key])[key], expected, rtol=0, atol=0)
