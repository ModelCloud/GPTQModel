# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import json
import shutil
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from safetensors import safe_open
from safetensors.torch import save_file
from tokenizers import Tokenizer
from tokenizers.models import WordLevel

from gptqmodel import (
    DtypeConfig,
    GPTQModel,
    HubConfig,
    OffloadConfig,
    PlacementConfig,
    RemoteCodeConfig,
    SaveConfig,
    ShardConfig,
)
from gptqmodel.models.definitions.deepseek_v41_flash import DeepSeekV41FlashQModel
from gptqmodel.models.ports.deepseek_v41_flash.attention import V41AttnState
from gptqmodel.models.ports.deepseek_v41_flash.modeling import DeepSeekV41FlashForCausalLM
from gptqmodel.models.ports.runtime import TokenizersBackend
from gptqmodel.utils.kernel import KernelConfig, configure_kernel, get_kernel_config
from gptqmodel.utils.loading import INTERNAL_CHECKPOINT_SELECTION_KWARG, CheckpointSelection
from gptqmodel.weight_loader import Placement


@pytest.fixture
def v41_checkpoint(tmp_path, request):
    width = getattr(request, "param", 32)
    # Layers 0, 1, 2, 3, 4, 5 have the roles of published layers 1, 14, 15, 20, 21, 24.
    text = {
        "model_type": "deepseek_v41_text", "vocab_size": 32, "hidden_size": width,
        "moe_intermediate_size": width, "num_hidden_layers": 6,
        "num_attention_heads": 2, "num_key_value_heads": 1, "head_dim": width, "qk_rope_head_dim": 8,
        "q_lora_rank": width, "o_lora_rank": width, "o_groups": 2, "rms_norm_eps": 1e-20,
        "n_routed_experts": 3, "n_shared_experts": 1, "num_experts_per_tok": 2,
        "scoring_func": "sqrtsoftplus", "norm_topk_prob": True, "routed_scaling_factor": 1.5,
        "swiglu_limit": 10.0, "sliding_window": 4, "compress_ratios": [0, 2, 2, 1, 1, 1, 0, 0],
        "kv_source_layer_ids": [1, 3], "index_source_layer_ids": [1, 3, 5],
        "compress_rope_theta": 160000, "index_n_heads": 2, "index_head_dim": 32, "index_topk": 3,
        "candidate_source_layer_id": 3, "candidate_topk_blocks": 1, "candidate_block_size": 2,
        "hc_mult": 2, "hc_sinkhorn_iters": 4, "hc_eps": 1e-6,
        "engram_layer_ids": [0, 1], "engram_num_embeddings": [48, 102],
        "engram_max_ngram_size": 3, "engram_vocab_size": 7, "engram_n_heads": 2, "engram_head_dim": 32,
        "engram_pad_token_id": 2, "engram_compressed_vocab_size": 32,
        "num_nextn_predict_layers": 2, "dspark_target_layer_ids": [4, 5],
        "dspark_block_size": 3, "dspark_noise_token_id": 30, "dspark_markov_rank": 8,
        "dspark_n_routed_experts": 2, "dspark_num_experts_per_tok": 1,
    }
    config = {
        "architectures": ["DeepseekV41ForCausalLM"], "model_type": "deepseek_v41", "dtype": "bfloat16",
        "bos_token_id": 0, "eos_token_id": 1, "pad_token_id": 2, "image_token_id": 31,
        "text_config": text,
        "vision_config": {
            "model_type": "deepseek_v41_vision", "num_hidden_layers": 1, "hidden_size": 8,
            "num_attention_heads": 2, "intermediate_size": 16, "patch_size": 2,
            "downsample_ratio": 2, "rope_theta": 10000,
        },
        "quantization_config": {
            "quant_method": "fp8", "weight_block_size": [32, 32], "scale_fmt": "ue8m0",
            "activation_scheme": "dynamic", "expert_dtype": "fp4",
        },
    }
    (tmp_path / "config.json").write_text(json.dumps(config), encoding="utf-8")

    generator = torch.Generator().manual_seed(723)
    tensors = {}

    def dense(name, shape, *, dtype=torch.bfloat16, offset=0):
        tensors[name] = (torch.randn(shape, generator=generator) * 0.07 + offset).to(dtype)

    def packed(name, rows, cols, *, fp4=False):
        if fp4:
            weight = torch.randint(0, 256, (rows, cols // 2), dtype=torch.uint8, generator=generator).view(torch.int8)
        else:
            weight = (torch.randn((rows, cols), generator=generator) * 2).to(torch.float8_e4m3fn)
        scales = torch.randint(-7, -4, (rows if fp4 else rows // 32, cols // 32), generator=generator)
        tensors[name + ".weight"] = weight
        tensors[name + ".scale"] = scales.exp2().to(torch.float8_e8m0fnu)

    dense("embed.weight", (32, width))
    dense("head.weight", (32, width))
    dense("norm.weight", (width,), offset=1)
    def decoder(prefix, experts):
        for name in ("attn_norm", "ffn_norm", "attn.q_norm", "attn.kv_norm"):
            dense(prefix + name + ".weight", (width,), offset=1)
        for branch in ("attn", "ffn"):
            dense(prefix + f"hc_{branch}_fn", (8, 2 * width), dtype=torch.float32)
            dense(prefix + f"hc_{branch}_base", (8,), dtype=torch.float32)
            dense(prefix + f"hc_{branch}_scale", (3,), dtype=torch.float32, offset=1)
        dense(prefix + "attn.attn_sink", (2,), dtype=torch.float32)
        for name, rows, cols in (("wq_a", width, width), ("wq_b", 2 * width, width), ("wkv", width, width),
                                 ("wo_a", 2 * width, width), ("wo_b", width, 2 * width)):
            packed(prefix + "attn." + name, rows, cols)
        dense(prefix + "ffn.gate.weight", (experts, width))
        tensors[prefix + "ffn.gate.bias"] = torch.tensor([1.0, 0.0, -1.0])[:experts].clone()
        tensors[prefix + "ffn.gate.bias_vl"] = torch.tensor([-1.0, 0.0, 1.0])[:experts].clone()
        for projection in ("w1", "w2", "w3"):
            packed(prefix + "ffn.shared_experts." + projection, width, width)
            for expert in range(experts):
                packed(prefix + f"ffn.experts.{expert}.{projection}", width, width, fp4=True)

    for layer in range(6):
        prefix = f"layers.{layer}."
        decoder(prefix, 3)
        if layer in (1, 3, 5):
            packed(prefix + "attn.indexer.wq_b", 64, width)
            dense(prefix + "attn.indexer.weights_proj.weight", (2, width))
        if layer in (1, 3):
            dense(prefix + "attn.compressor.norm.weight", (width,), offset=1)
            dense(prefix + "attn.indexer.k_norm.weight", (32,), offset=1)
            dense(prefix + "attn.compressor.wkv.weight", (width, width))
            dense(prefix + "attn.indexer.wk.weight", (32, width))
        if layer == 1:
            dense(prefix + "attn.compressor.wgate.weight", (width, width))

    for layer, rows in enumerate(text["engram_num_embeddings"]):
        prefix = f"layers.{layer}.engram."
        table = torch.randn((rows, 32), generator=generator).to(torch.float8_e4m3fn)
        tensors[prefix + "embed.weight"] = table
        tensors[prefix + "embed.scale"] = torch.full((rows, 1), 0.0625).to(torch.float8_e8m0fnu)
        for name in ("q_weight", "k_weight"):
            dense(prefix + name, (2, width), offset=1)
        packed(prefix + "wkv", 3 * width, 128)

    for layer in range(2):
        decoder(f"mtp.{layer}.", 2)
    packed("mtp.0.main_proj", width, width * 2)
    dense("mtp.0.main_norm.weight", (width,), offset=1)
    dense("mtp.1.norm.weight", (width,), offset=1)
    dense("mtp.1.markov_head.embed.weight", (32, 8))
    dense("mtp.1.markov_head.head.weight", (32, 8))
    dense("mtp.1.confidence_head.proj.weight", (1, width + 8))

    for name in ("image_start", "image_end", "image_newline"):
        dense(name, (width,))
    for name, rows, cols in (
        ("vision.patch_embed.proj", 8, 12), ("vision.blocks.0.attn.wqkv", 24, 8),
        ("vision.blocks.0.attn.wo", 8, 8), ("aligner.w1", width, 32), ("aligner.w2", width, width),
    ):
        dense(name + ".weight", (rows, cols))
        dense(name + ".bias", (rows,))
    for name, rows, cols in (("w1", 32, 8), ("w2", 8, 16)):
        dense(f"vision.blocks.0.mlp.{name}.weight", (rows, cols))
    for name in ("norm", "blocks.0.norm1", "blocks.0.norm2"):
        dense("vision." + name + ".weight", (8,), offset=1)

    shard = "main.safetensors"
    weight_map = dict.fromkeys(tensors, shard)
    for filename, names in (
        ("draft.safetensors", [name for name in tensors if name.startswith("mtp.") and "mtp.1.norm" not in name]),
        ("embeddings.safetensors", ["layers.0.engram.embed.weight", "layers.1.engram.embed.weight"]),
    ):
        save_file({name: tensors.pop(name) for name in names}, tmp_path / filename)
        weight_map.update(dict.fromkeys(names, filename))
    # Exercise repacking when only one operand is available from the first shard.
    if width != 32:
        separate = "additional.safetensors"
        projections = ("layers.1.attn.wq_a.scale", "layers.1.ffn.experts.0.w1.weight")
        save_file({name: tensors.pop(name) for name in projections}, tmp_path / separate)
        weight_map.update(dict.fromkeys(projections, separate))
    save_file(tensors, tmp_path / shard)
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": weight_map}), encoding="utf-8",
    )

    vocab = {"<s>": 0, "</s>": 1, "<pad>": 2, "<unk>": 3}
    vocab.update({f"t{i}": i for i in range(4, 32)})
    tokenizer = Tokenizer(WordLevel(vocab, unk_token="<unk>"))
    TokenizersBackend(
        tokenizer_object=tokenizer, bos_token="<s>", eos_token="</s>", pad_token="<pad>", unk_token="<unk>",
    ).save(tmp_path)
    return tmp_path


@pytest.fixture
def model(v41_checkpoint):
    return GPTQModel.load(v41_checkpoint, placement=PlacementConfig(device="cpu"))


def test_v41_dtype_policy_preserves_packed_storage(v41_checkpoint):
    model = GPTQModel.load(v41_checkpoint, placement=PlacementConfig(device="cpu"), dtypes=DtypeConfig(compute=torch.bfloat16))
    assert model.dtypes.compute == torch.bfloat16
    assert model.dtypes.for_module("layers.0.mlp.experts.0.gate") == torch.int8
    assert model.dtypes.for_module("layers.0.self_attn.wq_a") == torch.float8_e4m3fn
    assert model.dtypes.for_tensor("layers.0.self_attn.wq_a.scale") == torch.float8_e8m0fnu
    with pytest.raises(ValueError, match="own weight storage"):
        GPTQModel.load(v41_checkpoint, placement=PlacementConfig(device="cpu"), dtypes=DtypeConfig(weights=torch.float16))


def test_v41_public_load_uses_package_classes(v41_checkpoint, monkeypatch):
    config_path = v41_checkpoint / "config.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    config["auto_map"] = {"AutoConfig": "checkpoint.Config", "AutoModelForCausalLM": "checkpoint.Model"}
    config_path.write_text(json.dumps(config), encoding="utf-8")
    monkeypatch.setenv("GPTQ_BYPASS_SAFETY_CHECKS", "1")

    model = GPTQModel.load(v41_checkpoint, placement=PlacementConfig(device="cpu"), remote=RemoteCodeConfig(model=True, tokenizer=True, revision="unused"))

    assert isinstance(model, DeepSeekV41FlashQModel)
    assert type(model.model) is DeepSeekV41FlashForCausalLM
    assert type(model.model.config) is DeepSeekV41FlashForCausalLM.config_class


def test_v41_load_accepts_an_explicit_tokenizer(v41_checkpoint):
    """#6403: the strict load-argument check must consume ``tokenizer=``.

    ``DeepSeekV41FlashQModel._load_quantized`` rejects every kwarg it does not
    read, so the ``tokenizer=`` override added by #6361 has to be popped before
    that check. A supplied tokenizer replaces the checkpoint's own.
    """
    checkpoint_tokenizer = TokenizersBackend.load(str(v41_checkpoint))
    assert checkpoint_tokenizer.pad_token_id == 2

    explicit = TokenizersBackend.load(str(v41_checkpoint))
    explicit.pad_token = "t20"
    assert explicit.pad_token_id == 20

    model = GPTQModel.load(v41_checkpoint, placement=PlacementConfig(device="cpu"), tokenizer=explicit)

    assert isinstance(model, DeepSeekV41FlashQModel)
    # The checkpoint tokenizer pads with id 2; only the supplied tokenizer
    # pads with 20, so this proves the override was honoured, not ignored.
    assert model.model.tokenizer.pad_token_id == 20
    assert model.model.tokenizer.pad_token == "t20"


def test_v41_load_reuses_the_public_checkpoint_selection(v41_checkpoint, tmp_path_factory):
    """The definition must consume the loader's immutable selection hand-off.

    The public entry points resolve one `CheckpointSelection` and pass it to
    the definition under an internal kwarg. Rejecting that kwarg broke every
    V4.1 load; ignoring the record would read the parent directory instead of
    the selected nested checkpoint. Both directories hold a valid checkpoint,
    but only the nested one carries the marker asserted below.
    """
    parent = tmp_path_factory.mktemp("v41_nested")
    shutil.copytree(v41_checkpoint, parent, dirs_exist_ok=True)
    root_config = json.loads((parent / "config.json").read_text(encoding="utf-8"))
    root_config["text_config"]["rms_norm_eps"] = 1e-19
    (parent / "config.json").write_text(json.dumps(root_config), encoding="utf-8")
    shutil.copytree(v41_checkpoint, parent / "nested")

    model = GPTQModel.load(str(parent), hub=HubConfig(subfolder="nested"), placement=PlacementConfig(device="cpu"))

    assert isinstance(model, DeepSeekV41FlashQModel)
    assert model.model_local_path == str(parent / "nested")
    assert model.model.config.text_config.rms_norm_eps == pytest.approx(1e-20)

    # The record, not the forwarded kwargs, is the source of truth: this call
    # names the nested directory only through the hand-off.
    selection = CheckpointSelection.from_selection_kwargs(
        str(parent), {"subfolder": "nested"},
    ).materialize(parent)
    direct = DeepSeekV41FlashQModel._load_quantized(
        str(parent), device="cpu", **{INTERNAL_CHECKPOINT_SELECTION_KWARG: selection},
    )
    assert direct.model_local_path == str(parent / "nested")
    assert direct.model.config.text_config.rms_norm_eps == pytest.approx(1e-20)


def test_v41_module_plan_accounts_for_loaded_decoder_weights(model):
    assert isinstance(model, DeepSeekV41FlashQModel)
    plan = model.module_plan()
    assert model.extract_layers_node() == ["layers"]
    assert len(model.model.mtp) == model.model.config.text_config.num_nextn_predict_layers == 2
    assert model.model.config.text_config.engram_layer_ids == [0, 1]
    for layer in model.model.layers:
        for key, value in layer.state_dict().items():
            owner = key.rsplit(".", 1)[0]
            spec = plan.find(owner)
            assert spec is not None, key
            assert not value.is_meta
    for path in ("engram.embed", "engram.wkv", "engram"):
        assert "!" in plan.find(path).flags
    assert all(not value.is_meta for value in model.model.mtp.state_dict().values())

    assert plan.expert_root("mlp.experts.2.gate") == "mlp.experts.2"
    assert "!" not in plan.find("self_attn.wq_a").flags
    assert plan.shared_expert_containers() == ("mlp.shared_experts",)
    assert plan.find("mlp.experts.2.gate.undeclared") is None
    assert plan.find("self_attn.compressor_extra.wkv") is None
    assert model.model.layers[0].mlp.experts[0].gate.weight.dtype == torch.int8
    assert model.model.layers[0].self_attn.wq_a.weight.dtype == torch.float8_e4m3fn


def test_v41_attention_variants_and_chunked_cache(model):
    layers = model.model.layers
    assert [(attn.ratio, attn.compressor is not None, attn.indexer is not None)
            for attn in (layer.self_attn for layer in layers)] == [
        (0, False, False), (2, True, True), (2, False, False),
        (1, True, True), (1, False, False), (1, False, True),
    ]
    assert layers[1].self_attn.compressor.wgate is not None
    assert layers[3].self_attn.compressor.wgate is None

    tokens = torch.tensor([[4, 7, 9, 13, 16, 5, 6], [6, 5, 16, 13, 9, 7, 4]])
    full = model(tokens, use_cache=False).logits
    cache = model(tokens[:, :1]).cache
    assert cache.layers[1].compressed.length == 0
    assert cache.layers[1].pool_tail.size(1) == 1
    second = model(tokens[:, 1:5], cache=cache)
    assert second.cache is cache
    assert cache.get_seq_length() == 5
    assert cache.layers[1].compressed.length == 2
    assert cache.layers[3].index_keys.length == 5
    assert cache.layers[5].compressed.length == 0
    assert all(layer.window.size(1) == 3 for layer in cache.layers)
    estimate = model.kv_cache_estimate(dtype=torch.bfloat16)
    assert estimate.kv_bytes_per_token == 384
    # Peak across chunk sizes: four groups followed by one grow to eight slots.
    assert estimate.kv_bytes_for(5) == 6 * 3 * 32 * 2 + (2 + 8) * 64 * 2 + 2 * 32 * 4
    split_cache = model(tokens[:, :4]).cache
    model(tokens[:, 4:5], cache=split_cache)
    assert split_cache.layers[3].compressed.storage.size(1) == 8
    assert split_cache.layers[3].index_keys.storage.size(1) == 8
    final = model(tokens[:, 5:], cache=cache)
    assert final.cache.get_seq_length() == 7
    assert torch.isfinite(full).all()
    torch.testing.assert_close(second.logits, full[:, 1:5], atol=0.012, rtol=0.015)
    torch.testing.assert_close(final.logits, full[:, 5:], atol=0.012, rtol=0.015)
    # A different request gets independent storage and cannot expose future inputs.
    prefix = model(tokens[:, :4]).logits
    torch.testing.assert_close(prefix, full[:, :4], atol=0.012, rtol=0.015)


def test_v41_engram_hash_uses_request_history_and_stops_at_images(model):
    net = model.model
    ids = torch.tensor([[4, 7, 31, 9, 13, 16]])
    image_mask = ids == 31
    digest = net.engram_hash
    context, _ = digest.prepare(ids, None, image_mask)
    row = ids.flatten().tolist()
    for layer, primes in ((0, (7, 11, 13, 17)), (1, (19, 23, 29, 31))):
        limit = (torch.iinfo(torch.int64).max // 32) // 2
        factors = (np.random.default_rng(layer * 10007).integers(limit, size=3) * 2 + 1).tolist()
        expected = []
        for index in range(len(row)):
            history = []
            for previous in reversed(row[:index + 1]):
                if previous == 31 or len(history) == 3:
                    break
                history.append(previous)
            history += [2] * (3 - len(history))
            one, two, three = [token_id * factor for token_id, factor in zip(history, factors)]
            offsets = [0, *np.cumsum(primes[:-1]).tolist()]
            expected.append([
                value % prime + offset
                for value, prime, offset in zip((one ^ two,) * 2 + (one ^ two ^ three,) * 2, primes, offsets)
            ])
        assert digest(context, layer).tolist() == [expected]
        prefix, tail = digest.prepare(ids[:, :4], None, image_mask[:, :4])
        suffix, _ = digest.prepare(ids[:, 4:], tail, None)
        torch.testing.assert_close(torch.cat((digest(prefix, layer), digest(suffix, layer)), dim=1), digest(context, layer))

    hidden = net.embed(ids).unsqueeze(-2).expand(-1, -1, 2, -1)
    engram = net.layers[0].engram
    output = engram(hidden, digest(context, 0), image_mask)
    torch.testing.assert_close(output[image_mask], hidden[image_mask], atol=0, rtol=0)
    assert not torch.equal(output[~image_mask], hidden[~image_mask])

    tokens = torch.tensor([[4, 7, 9]])
    result = net(tokens)
    tail = result.cache.engram_tail
    assert tail.tolist() == [[7, 9]]
    assert not list(engram.embed.parameters()) and not list(engram.embed.buffers())
    torch.testing.assert_close(
        net(inputs_embeds=net.embed(tokens), engram_input_ids=tokens).logits, result.logits, atol=0, rtol=0,
    )


def test_v41_mtp_forward_is_explicit_and_disabled_during_calibration(model):
    net = model.model
    prefix = torch.tensor([[4, 7, 9]])
    next_token = torch.tensor([[11]])
    plain = net(prefix)
    assert plain.mtp_features is None
    assert plain.cache.draft_windows == ()
    prompt = net(prefix, output_mtp_features=True)
    cache = prompt.cache
    assert prompt.mtp_features.shape == (1, 3, 64)
    assert net.forward_spec(next_token[:, 0], prompt.mtp_features, cache=cache) is None
    assert cache.draft_length == 3 and len(cache.draft_windows) == len(net.mtp)
    continuation = net(next_token, cache=cache, output_mtp_features=True)
    with net.calibration():
        assert net(prefix, output_mtp_features=True).mtp_features is None
        with pytest.raises(RuntimeError, match="draft execution is disabled"):
            net.forward_spec(next_token[:, 0], continuation.mtp_features, start_pos=3, cache=cache)
    assert cache.draft_length == 3

    tokens, logits, confidence = net.forward_spec(
        next_token[:, 0], continuation.mtp_features, start_pos=3, cache=cache,
    )
    assert cache.draft_length == 4 and all(window.size(1) == 4 for window in cache.draft_windows)
    assert tokens.shape == (1, 4) and logits.shape == (1, 3, 32) and confidence.shape == (1, 3)
    assert torch.isfinite(logits).all() and torch.isfinite(confidence).all()
    torch.testing.assert_close(tokens[:, :1], next_token)
    torch.testing.assert_close(tokens[:, 1:], logits.argmax(dim=-1))


def test_v41_sparse_attention_uses_only_the_window_and_selected_values(model):
    attn = model.model.layers[2].self_attn
    query = torch.arange(2 * 2 * 32).reshape(1, 2, 2, 32).float() / 100
    window = torch.arange(5 * 32).reshape(1, 5, 32).float() / 100
    compressed = -window[:, :3].clone()
    state = V41AttnState(kv=compressed, selected=torch.tensor([[[1, -1], [0, 2]]]))
    actual = attn._attend(query, window, 3, state)

    expected = []
    for token, chosen in enumerate(([1], [0, 2])):
        values = torch.cat((window[0, token:token + 4], compressed[0, chosen]))
        scores = query[0, token] @ values.T / 32**0.5
        scores = torch.cat((scores, attn.attn_sink[:, None]), dim=-1)
        expected.append(scores.softmax(-1)[:, :-1] @ values)
    torch.testing.assert_close(actual[0], torch.stack(expected))


def test_v41_vision_uses_published_alignment_and_routing(model):
    model = model.model
    patches = torch.linspace(-1, 1, 9 * 12).reshape(9, 12)
    grid = torch.tensor([[1, 3, 3]])
    features = model.get_image_features(patches, grid)[0]
    assert features.shape == (8, 32)  # Two rows of two patches and a newline, plus the delimiters.
    torch.testing.assert_close(features[0], model.image_start)
    torch.testing.assert_close(features[3], model.image_newline)
    torch.testing.assert_close(features[6], model.image_newline)
    torch.testing.assert_close(features[7], model.image_end)
    router = model.layers[0].mlp.router
    indices, _ = router(torch.zeros(2, 32, dtype=torch.bfloat16), torch.tensor([[False, True]]))
    assert indices.tolist() == [[0, 1], [2, 1]]
    logits = model(
        input_ids=torch.tensor([[4, *([31] * 8), 6]]),
        pixel_values=patches, image_grid_thw=grid,
    ).logits
    assert logits.shape == (1, 10, 32) and torch.isfinite(logits).all()


def test_v41_load_reports_missing_source_projection(v41_checkpoint):
    path = v41_checkpoint / "model.safetensors.index.json"
    index = json.loads(path.read_text(encoding="utf-8"))
    del index["weight_map"]["layers.3.attn.indexer.wq_b.scale"]
    path.write_text(json.dumps(index), encoding="utf-8")
    with pytest.raises(ValueError, match=r"Missing DeepSeek V4.1 checkpoint tensor layers\.3\.self_attn\.indexer\.wq_b\.scale"):
        GPTQModel.load(str(v41_checkpoint), placement=PlacementConfig(device="cpu"))


def test_v41_partial_forward_does_not_advance_cache(model):
    tokens = torch.tensor([[4, 7, 9, 13, 16, 5]])
    cache = model(tokens[:, :3]).cache
    tail = cache.engram_tail.clone()

    def fail(*args):
        raise RuntimeError("after compression")

    handle = model.model.layers[4].register_forward_pre_hook(fail)
    try:
        with pytest.raises(RuntimeError, match="after compression"):
            model(tokens[:, 3:], cache=cache)
    finally:
        handle.remove()
    assert cache.get_seq_length() == 3
    assert cache.layers[1].compressed.length == 1
    assert cache.layers[1].pool_tail.size(1) == 1
    assert cache.layers[3].compressed.length == 3
    torch.testing.assert_close(cache.engram_tail, tail)

    retried = model(tokens[:, 3:], cache=cache).logits
    fresh_cache = model(tokens[:, :3]).cache
    expected = model(tokens[:, 3:], cache=fresh_cache).logits
    torch.testing.assert_close(retried, expected, rtol=0, atol=0)


def test_v41_generation_uses_its_cache(model):
    tokens = torch.tensor([[4, 7, 9, 13]])
    next_token = model(tokens, use_cache=False).logits[:, -1].argmax(dim=-1)
    generated = model.generate(tokens, max_new_tokens=2, eos_token_id=None, do_sample=False)
    assert generated.shape == (1, 6)
    torch.testing.assert_close(generated[:, :4], tokens)
    torch.testing.assert_close(generated[:, 4], next_token)


def test_v41_packed_projection_matches_independent_weights_and_retains_packed_storage(model):
    layer = model.model.layers[0]
    x = torch.tensor([-2.0, -1.0, 0.0, 0.5] * 8, dtype=torch.bfloat16).unsqueeze(0)
    for projection in (layer.mlp.experts[0].gate, layer.self_attn.wq_a):
        raw = projection.weight
        if raw.dtype == torch.int8:
            levels = [0, 0.5, 1, 1.5, 2, 3, 4, 6, 0, -0.5, -1, -1.5, -2, -3, -4, -6]
            rows = [[levels[code] for byte in row for code in (byte % 16, byte // 16)]
                    for row in raw.view(torch.uint8).tolist()]
            weight = torch.tensor(rows) * projection.scale.float()
        else:
            weight = raw.float() * projection.scale.float().item()
        expected = (x.float() @ weight.T).bfloat16()
        for _ in range(2):
            torch.testing.assert_close(projection(x), expected, atol=0, rtol=0)
            assert projection.weight is raw
            assert tuple(dict(projection.named_buffers())) == ("scale", "weight")


@pytest.mark.cuda
@pytest.mark.parametrize("v41_checkpoint", [128], indirect=True)
def test_v41_cuda_load_runs_packed_projections(v41_checkpoint, monkeypatch):
    from gptqmodel.models._const import DEVICE, normalize_device
    from gptqmodel.models.ports.deepseek_v41_flash import layers
    from gptqmodel.utils.macaq_triton import TRITON_AVAILABLE
    from gptqmodel.utils.marlin import marlin_runtime_available, marlin_runtime_error

    device = torch.device("cuda", torch.cuda.device_count() - 1) if torch.cuda.is_available() else torch.device("cpu")
    if normalize_device(device) != DEVICE.CUDA or torch.cuda.get_device_capability(device) < (8, 0):
        pytest.skip("NVIDIA CUDA compute capability 8.0 or later is required")
    native_mx = torch.cuda.get_device_capability(device)[0] in (10, 11, 12)
    if native_mx and not TRITON_AVAILABLE:
        pytest.skip("Triton is required for native MX")
    if not native_mx and not marlin_runtime_available(torch.bfloat16):
        pytest.skip(marlin_runtime_error(torch.bfloat16))

    source = GPTQModel.load(v41_checkpoint, placement=PlacementConfig(device="cpu")).model
    loaded = GPTQModel.load(v41_checkpoint, placement=PlacementConfig(plan=Placement.budget({str(device): "1GiB"}))).model
    reference = GPTQModel.load(v41_checkpoint, placement=PlacementConfig(device=device), backend="torch").model
    assert isinstance(reference.layers[1].self_attn.wq_a, layers.V41PackedLinear)
    assert torch.equal(
        reference.layers[1].self_attn.wq_a.weight.cpu().view(torch.uint8),
        source.layers[1].self_attn.wq_a.weight.view(torch.uint8),
    )

    def dense_decode(*args, **kwargs):
        pytest.fail("A CUDA projection decoded the entire packed weight")

    from gptqmodel_torch.deepseek_v41 import layers as torch_layers

    monkeypatch.setattr(torch_layers, "decode_weight", dense_decode)
    names = ("self_attn.wq_a", "self_attn.wo_a", "self_attn.indexer.wq_b", "mlp.experts.0.gate")
    generator = torch.Generator().manual_seed(13)
    fp4_levels = torch.tensor([0, .5, 1, 1.5, 2, 3, 4, 6, 0, -.5, -1, -1.5, -2, -3, -4, -6]).double()
    for name in names:
        raw = source.layers[1].get_submodule(name)
        projection = loaded.layers[1].get_submodule(name)
        exponents = raw.scale.view(torch.uint8).double() - 127
        scales = exponents.exp2().repeat_interleave(32, dim=1)
        if raw.fp4:
            unsigned = raw.weight.view(torch.uint8).long()
            codes = torch.stack((unsigned & 15, unsigned >> 4), dim=-1).flatten(1)
            weight = fp4_levels[codes] * scales
        else:
            weight = raw.weight.double() * scales.repeat_interleave(32, dim=0)

        buffers = tuple(projection.buffers())
        assert not list(projection.parameters())
        projection.to(dtype=torch.bfloat16)
        if native_mx:
            assert isinstance(projection, layers.V41NativeMXLinear)
            assert torch.equal(projection.weight.cpu().view(torch.uint8), raw.weight.view(torch.uint8))
            assert torch.equal(projection.scale.cpu(), raw.scale.view(torch.uint8))
        else:
            assert isinstance(projection, layers.V41MarlinLinear)
            assert projection.qweight.dtype == torch.int32 and projection.qweight.nbytes == raw.weight.nbytes
            assert projection.scales.dtype == torch.uint8
            assert projection.scales.nbytes == raw.scale.nbytes * (1 if raw.fp4 else 32)
        for tokens in (1, 17):
            shape = (2, tokens, raw.groups, weight.size(1)) if raw.groups > 1 else (tokens, weight.size(1))
            x = torch.randn(shape, generator=generator).bfloat16()
            blocks = x.double().unflatten(-1, (-1, 32))
            scale = torch.exp2(torch.ceil(torch.log2(blocks.abs().amax(-1, keepdim=True).clamp_min(1e-4) / 448)))
            quantized = ((blocks / scale).to(torch.float8_e4m3fn).double() * scale).flatten(-2)
            if raw.groups > 1:
                expected = torch.einsum("bsgd,grd->bsgr", quantized, weight.unflatten(0, (raw.groups, -1)))
            else:
                expected = quantized @ weight.T
            actual = projection(x.to(device)).cpu()
            torch.testing.assert_close(actual, expected.bfloat16(), atol=2e-3, rtol=2e-3)
            assert all(a is b for a, b in zip(projection.buffers(), buffers, strict=True))
            assert all(t.device == device for t in buffers)


def test_v41_candidate_order_does_not_depend_on_masked_tail():
    from gptqmodel.models.ports.deepseek_v41_flash.attention import _candidate_blocks, _rank_entries

    scores = torch.tensor([[[3.0, 3.0, 3.0, 1.0, 1.0, -torch.inf, -torch.inf, -torch.inf]]])
    torch.testing.assert_close(_rank_entries(scores, 2), torch.tensor([[[0, 1]]], dtype=torch.int32))
    short = _rank_entries(scores[..., :5], 2)
    torch.testing.assert_close(_rank_entries(scores, 2), short)
    visible = torch.tensor([[5]])
    blocks = _candidate_blocks(scores, visible, block_size=2, topk=2)
    torch.testing.assert_close(blocks, torch.tensor([[[2, 0]]], dtype=torch.int32))


def test_v41_gptq_export_preserves_engram_and_mtp(v41_checkpoint, tmp_path):
    from gptqmodel.quantization.config import CalibrationConfig, QuantizeConfig

    wrapped = GPTQModel.load(
        v41_checkpoint, placement=PlacementConfig(device="cpu"),
        quantization=QuantizeConfig(bits=4, group_size=32, desc_act=False, act_group_aware=False),
    )
    calibration = CalibrationConfig(dataset=[[4, 7, 8, 9, 11, 12], [21, 20, 16, 15, 10, 13]], min_length=0)
    for projection in ("layers.0.engram.wkv", "mtp.0.self_attn.wq_a"):
        with pytest.raises(ValueError, match="preserves the published weights"):
            wrapped.quantize(calibration, projections=[projection])

    seen = []
    def observe_engram(*_):
        seen.append(True)
    def fail_mtp(*_):
        pytest.fail("The draft path ran during calibration")
    handles = [wrapped.model.layers[0].engram.register_forward_pre_hook(observe_engram)]
    handles.extend(block.register_forward_pre_hook(fail_mtp) for block in wrapped.model.mtp)
    try:
        report = wrapped.quantize(calibration, projections=["layers.0.self_attn.wq_a", "layers.1.self_attn.wo_a"])
    finally:
        for handle in handles:
            handle.remove()
    assert seen
    assert wrapped.quantized and len(report["gptq"]) == 3
    # The port installs fresh projection kernels, which start in training mode.
    # Leave them in the eval state the loader produces: their training-mode
    # decode rounds differently, so an in-session forward would no longer match
    # the saved checkpoint's logits.
    assert not wrapped.model.training
    for path in ("layers.0.self_attn.wq_a", "layers.1.self_attn.wo_a"):
        for projection in wrapped.model.get_submodule(path).projections:
            assert not projection.training, path

    output = tmp_path / "gptq"
    wrapped.save(output, config=SaveConfig(shard=ShardConfig(layout="flat", max_shard_size=11000)))
    source_map = json.loads((v41_checkpoint / "model.safetensors.index.json").read_text())["weight_map"]
    saved_map = json.loads((output / "model.safetensors.index.json").read_text())["weight_map"]
    for name in source_map:
        if not (name.startswith("mtp.") or ".engram." in name):
            continue
        with safe_open(v41_checkpoint / source_map[name], framework="pt") as src, safe_open(
            output / saved_map[name], framework="pt",
        ) as dst:
            a, b = src.get_tensor(name), dst.get_tensor(name)
            assert (a.dtype, a.shape) == (b.dtype, b.shape)
            assert torch.equal(a.reshape(-1).view(torch.uint8), b.reshape(-1).view(torch.uint8)), name
    assert "layers.0.self_attn.wq_a.weight" not in saved_map
    assert "layers.0.self_attn.wq_a.projections.0.qweight" in saved_map
    reloaded = GPTQModel.load(output, placement=PlacementConfig(device="cpu"))
    tokens = torch.tensor([[4, 11, 9]])
    assert reloaded.quantized and len(reloaded.model.mtp) == 2
    assert reloaded.model.config.text_config.engram_layer_ids == [0, 1]
    torch.testing.assert_close(reloaded(tokens).logits, wrapped(tokens).logits, atol=0, rtol=0)


def test_v41_q4nx_rejects_shared_expert_projection(v41_checkpoint):
    from gptqmodel.quantization.config import CalibrationConfig, EXL3Config

    config = EXL3Config(bits=3, codebook="q4nx", offload=OffloadConfig(enabled=False))
    wrapped = GPTQModel.load(v41_checkpoint, placement=PlacementConfig(device="cpu"), quantization=config)
    path = "layers.0.mlp.shared_experts.gate"
    source = wrapped.model.get_submodule(path)
    calibration = CalibrationConfig(dataset=[[4, 7, 8]], min_length=0)
    with pytest.raises(ValueError, match=r"Q4NX supports routed expert projections"):
        wrapped.quantize(calibration, projections=[path])
    assert not wrapped.quantized
    assert wrapped.model.get_submodule(path) is source


@pytest.mark.cuda
@pytest.mark.parametrize("v41_checkpoint", [128], indirect=True)
def test_v41_q4nx_selected_projection_quantization(v41_checkpoint, tmp_path, monkeypatch):
    from gptqmodel.exllamav3.modules.quant.exl3_lib import quantize
    from gptqmodel.quantization.config import CalibrationConfig, EXL3Config
    from tests.accelerator_gates import requires_nvidia_cuda
    from tests.test_exllamav3_torch_padding import _oracle_weight

    if not requires_nvidia_cuda():
        pytest.skip("Q4NX encoding requires NVIDIA CUDA")

    paths = {
        f"layers.1.mlp.experts.0.{name}": bits
        for name, bits in (("gate", 2.5), ("down", 3), ("up", 3.5))
    }
    config = EXL3Config(
        bits=3.5, codebook="q4nx", placement=PlacementConfig(device="cuda:0"), offload=OffloadConfig(enabled=False),
        dynamic={path: {"bits": bits} for path, bits in paths.items()},
    )
    wrapped = GPTQModel.load(v41_checkpoint, placement=PlacementConfig(device="cpu"), quantization=config)
    tokens = torch.tensor([[4, 11, 9]])
    assert torch.isfinite(wrapped(tokens).logits).all()
    untouched = wrapped.model.layers[1].mlp.experts[1].gate
    original = {path: wrapped.model.get_submodule(path) for path in paths}
    observed = {path: [] for path in paths}

    def observe(_module, args, *, path):
        observed[path].append(args[0].detach().cpu().double())

    captured = []
    encode = quantize.quantize_exl3

    def record(weight, hessian, args, **kwargs):
        captured.append((hessian["count"], hessian["H"].detach().cpu().double(), args["K"]))
        assert weight.is_cuda and hessian["H"].is_cuda and args["q4nx"] is True
        return encode(weight, hessian, args, **kwargs)

    monkeypatch.setattr(quantize, "quantize_exl3", record)
    handles = [
        module.register_forward_pre_hook(lambda module, args, path=path: observe(module, args, path=path))
        for path, module in original.items()
    ]
    rows = [[4, 7, 8, 9, 11, 12], [21, 20, 16, 15, 10, 13]]
    previous_policy = get_kernel_config()
    configure_kernel(KernelConfig(exl3_exact_decode=True))
    try:
        report = wrapped.quantize(CalibrationConfig(dataset=rows, min_length=0), projections=list(paths))
    finally:
        configure_kernel(previous_policy)
        for handle in handles:
            handle.remove()

    assert wrapped.quantized and len(report["exl3"]) == len(paths)
    assert wrapped.model.layers[1].mlp._q4nx_exact_decode is False
    assert wrapped.model.layers[1].mlp.experts[1].gate is untouched
    assert wrapped.model.config.gptqmodel_v41_projections == {
        path: {"bits": bits, "codebook": "q4nx"} for path, bits in paths.items()
    }
    assert [entry["module"] for entry in report["exl3"]] == list(paths)
    for (path, bits), (count, hessian, rate), result in zip(paths.items(), captured, report["exl3"], strict=True):
        raw = torch.cat(observed[path], dim=0)
        assert rate == bits and count == result["samples"] == raw.shape[0] > 0
        assert result["error_metrics"]["quantizer_path"] == "hessian_ldlq"
        torch.testing.assert_close(hessian, raw.T @ raw, rtol=2e-6, atol=1e-6)
        layer = wrapped.model.get_submodule(path)
        assert layer is not original[path]
        assert not list(layer.parameters())
        packed = layer.state_dict()
        assert set(packed) == {"trellis", "suh", "svh", "q4nx"}
        assert packed["trellis"].shape == (8, 8, int(16 * bits))
        x = raw[:3].bfloat16()
        expected = (x.double() @ _oracle_weight(packed).double()).bfloat16()
        torch.testing.assert_close(layer(x), expected, atol=2e-3, rtol=2e-3)

    output = tmp_path / "exl3"
    wrapped.save(output, config=SaveConfig(shard=ShardConfig(layout="flat", max_shard_size=30000)))
    serialized = json.loads((output / "model.safetensors.index.json").read_text(encoding="utf-8"))["weight_map"]
    reloaded = GPTQModel.load(output, placement=PlacementConfig(device="cpu"))
    assert reloaded.quantized and reloaded.quantize_config.codebook == "q4nx"
    for path in paths:
        packed = wrapped.model.get_submodule(path).state_dict()
        assert {key.removeprefix(f"{path}.") for key in serialized if key.startswith(f"{path}.")} == set(packed)
        restored = reloaded.model.get_submodule(path).state_dict()
        for name, tensor in packed.items():
            assert torch.equal(restored[name], tensor)
    torch.testing.assert_close(reloaded(tokens).logits, wrapped(tokens).logits, atol=0, rtol=0)


def test_v41_marlin_backend_requires_cuda(v41_checkpoint):
    with pytest.raises(ValueError, match="Marlin requires NVIDIA CUDA"):
        GPTQModel.load(v41_checkpoint, placement=PlacementConfig(device="cpu"), backend="marlin")


def test_v41_accepts_canonical_gptq_torch_backend_9492(monkeypatch):
    from gptqmodel.models.ports.deepseek_v41_flash import checkpoint
    from gptqmodel.utils.backend import BACKEND

    observed = []

    class _ReachedCheckpoint(Exception):
        pass

    def stop_at_checkpoint(_checkpoint, *, backend, **_kwargs):
        observed.append(backend)
        raise _ReachedCheckpoint

    monkeypatch.setattr(checkpoint, "load_checkpoint", stop_at_checkpoint)

    for backend in (BACKEND.TORCH, BACKEND.GPTQ_TORCH):
        with pytest.raises(_ReachedCheckpoint):
            DeepSeekV41FlashQModel._load_quantized(".", backend=backend)

    assert observed == [BACKEND.TORCH, BACKEND.TORCH]


def test_v41_auto_prefers_native_mx_on_blackwell(monkeypatch):
    from gptqmodel.models._const import DEVICE
    from gptqmodel.models.ports.deepseek_v41_flash import checkpoint
    from gptqmodel.utils.backend import BACKEND

    ampere = torch.device("cuda:1")
    blackwell = torch.device("cuda:3")
    monkeypatch.setattr(checkpoint, "normalize_device", lambda device: DEVICE.CUDA)
    capability = {ampere: (8, 0), blackwell: (12, 0)}
    monkeypatch.setattr(torch.cuda, "get_device_capability", capability.__getitem__)
    assert checkpoint._device_projection_backend(ampere, BACKEND.AUTO) == BACKEND.MARLIN
    assert checkpoint._device_projection_backend(blackwell, BACKEND.AUTO) == BACKEND.TRITON
    assert checkpoint._device_projection_backend(blackwell, BACKEND.MARLIN) == BACKEND.MARLIN
    assert checkpoint._device_projection_backend(blackwell, BACKEND.TORCH) == BACKEND.TORCH
    monkeypatch.setattr(checkpoint, "TRITON_AVAILABLE", True)
    monkeypatch.setattr(checkpoint, "marlin_runtime_available", lambda _: pytest.fail("Marlin was loaded on Blackwell"))
    with torch.device("meta"):
        model = torch.nn.Sequential(checkpoint.V41PackedLinear(128, 128))
    classes = checkpoint._configure_projection_backends(model, {"0.weight": blackwell}, BACKEND.AUTO)
    assert classes == {"0": checkpoint.V41NativeMXLinear}
    monkeypatch.setattr(checkpoint, "normalize_device", lambda device: DEVICE.ROCM)
    assert checkpoint._device_projection_backend(blackwell, BACKEND.AUTO) == BACKEND.TORCH


def test_v41_hyper_connection_normalizes_before_rounding():
    from gptqmodel.models.ports.deepseek_v41_flash.layers import V41HyperConnection

    config = SimpleNamespace(hc_mult=2, hc_eps=1e-6, rms_norm_eps=1e-20, hc_sinkhorn_iters=4, hidden_size=32)
    generator = torch.Generator().manual_seed(609)
    connection = V41HyperConnection(config)
    with torch.no_grad():
        connection.fn.copy_(torch.randn(connection.fn.shape, generator=generator) / 8)
        connection.base.zero_()
        connection.scale.fill_(1)
    residual = torch.randn((2, 13, 2, config.hidden_size), generator=generator).bfloat16()
    rows = residual.double().flatten(-2)
    dot = (rows.unsqueeze(-2) * connection.fn[:config.hc_mult].double()).sum(-1)
    rms = (rows.square().mean(-1, keepdim=True) + config.rms_norm_eps).sqrt()
    expected = (dot / rms).float().sigmoid() + config.hc_eps
    torch.testing.assert_close(connection(residual)[0], expected, atol=0, rtol=0)


def test_v41_hyper_connection_mixes_input_streams_into_each_output():
    from gptqmodel.models.ports.deepseek_v41_flash.layers import expand_streams

    residual = torch.tensor([[[[1.0, 2.0], [3.0, 4.0]]]])
    hidden = torch.tensor([[[10.0, 20.0]]])
    post_mix = torch.tensor([[[0.5, 1.5]]])
    residual_mix = torch.tensor([[[[0.25, 0.75], [0.5, 0.5]]]])
    expected = torch.tensor([[[[6.75, 12.5], [17.25, 33.5]]]])
    torch.testing.assert_close(expand_streams(hidden, residual, post_mix, residual_mix), expected)


def _replace_v41_experts(checkpoint, *, bits, all_experts=False, codebook="q4nx"):
    from gptqmodel.exllamav3.q4nx import Q4NX_MULTIPLIER
    from gptqmodel.quantization.config import EXL3Config

    config_path = checkpoint / "config.json"
    index_path = checkpoint / "model.safetensors.index.json"
    config = json.loads(config_path.read_text())
    index = json.loads(index_path.read_text())
    width = config["text_config"]["hidden_size"]
    published = ["layers.0.ffn.experts.0.w1"]
    if all_experts:
        published = [f"layers.0.ffn.experts.{i}.w{j}" for i in range(3) for j in (1, 2, 3)]
    names = [
        name.replace(".ffn.", ".mlp.").replace(".w1", ".gate").replace(".w3", ".up").replace(".w2", ".down")
        for name in published
    ]
    config["gptqmodel_v41_source_quantization"] = config["quantization_config"]
    config["quantization_config"] = EXL3Config(bits=bits, codebook=codebook).to_dict()
    config["gptqmodel_v41_projections"] = {name: {"bits": bits, "codebook": codebook} for name in names}
    markers = {
        "q4nx": Q4NX_MULTIPLIER - (1 << 32), "mcg": 0xCBAC1FED - (1 << 32), "mul1": 0x83DCD12D - (1 << 32),
    }
    generator = torch.Generator().manual_seed(97)
    tensors = {}
    for name, source in zip(names, published, strict=True):
        for suffix in ("weight", "scale"):
            index["weight_map"].pop(f"{source}.{suffix}")
        tensors.update({
            f"{source}.trellis": torch.randint(
                -32768, 32768, (width // 16, width // 16, int(bits * 16)),
                dtype=torch.int16, generator=generator,
            ),
            f"{source}.suh": (2 * torch.randint(2, (width,), generator=generator) - 1).half(),
            f"{source}.svh": (torch.rand(width, generator=generator) * 0.07 + 0.01).half(),
        })
        if codebook in markers:
            tensors[f"{source}.{codebook}"] = torch.tensor(markers[codebook], dtype=torch.int32)
    save_file(tensors, checkpoint / "experts-q4nx.safetensors")
    index["weight_map"].update(dict.fromkeys(tensors, "experts-q4nx.safetensors"))
    config_path.write_text(json.dumps(config))
    index_path.write_text(json.dumps(index))
    return tensors


@pytest.mark.parametrize("v41_checkpoint", [128], indirect=True)
def test_v41_q4nx_indexed_projection_load_save(v41_checkpoint, tmp_path):
    from gptqmodel.nn_modules.exllamav3_torch import ExllamaV3TorchLinear

    tensors = _replace_v41_experts(v41_checkpoint, bits=3.0)
    model = GPTQModel.load(v41_checkpoint, placement=PlacementConfig(device="cpu"), backend="exl3_torch")
    assert model.quantized and model.quantize_config.codebook == "q4nx"
    mlp = model.model.layers[0].mlp
    assert isinstance(mlp.experts[0].gate, ExllamaV3TorchLinear)
    assert mlp.experts[0].up.fp4
    output = tmp_path / "q4nx"
    model.save(output, config=SaveConfig(shard=ShardConfig(layout="flat", max_shard_size=11000)))
    restored = GPTQModel.load(output, placement=PlacementConfig(device="cpu"), backend="exl3_torch")
    for name, source in tensors.items():
        module, _, leaf = name.rpartition(".")
        module = module.replace(".ffn.", ".mlp.").replace(".w1", ".gate").replace(".w3", ".up").replace(".w2", ".down")
        torch.testing.assert_close(getattr(restored.model.get_submodule(module), leaf), source, atol=0, rtol=0)
    tokens = torch.tensor([[4, 11, 9]])
    torch.testing.assert_close(restored(tokens).logits, model(tokens).logits, atol=0, rtol=0)


@pytest.mark.parametrize("v41_checkpoint", [128], indirect=True)
def test_v41_q4nx_index_requires_marker_in_payload(v41_checkpoint):
    tensors = _replace_v41_experts(v41_checkpoint, bits=3.0)
    tensors.pop("layers.0.ffn.experts.0.w1.q4nx")
    missing = "layers.0.mlp.experts.0.gate.q4nx"
    save_file(tensors, v41_checkpoint / "experts-q4nx.safetensors")
    with pytest.raises(ValueError, match=missing):
        GPTQModel.load(v41_checkpoint, placement=PlacementConfig(device="cpu"))


@pytest.mark.parametrize("v41_checkpoint", [128], indirect=True)
@pytest.mark.parametrize("bits", [2.5, 3.0, 3.5])
def test_v41_q4nx_native_routing_matches_expert_order(v41_checkpoint, bits):
    if not torch.cuda.is_available() or torch.version.hip or torch.cuda.get_device_capability() < (8, 0):
        pytest.skip("DeepSeek V4.1 Q4NX routing requires NVIDIA SM80+")
    from gptqmodel.exllamav3.modules.quant.exl3_lib.quantize import reconstruct_exl3_tensors
    from gptqmodel.models.ports.deepseek_v41_flash.exl3 import routed_q4nx

    tensors = _replace_v41_experts(v41_checkpoint, bits=bits, all_experts=True)
    model = GPTQModel.load(v41_checkpoint, placement=PlacementConfig(device="cuda"), backend="exl3_exllama_v3")
    layer = model.model.layers[0].mlp
    generator = torch.Generator(device="cuda").manual_seed(1)
    packed_weights = [
        [
            reconstruct_exl3_tensors(
                {leaf: tensors[f"layers.0.ffn.experts.{expert}.w{index}.{leaf}"]
                 for leaf in ("trellis", "suh", "svh", "q4nx")},
                device="cuda", dtype=torch.float32,
            ).double()
            for index in (1, 3, 2)
        ]
        for expert in range(3)
    ]

    def reference(hidden):
        x = hidden.flatten(0, 1)
        sel, rw = layer.router(x, None)
        result = torch.zeros_like(x, dtype=torch.float32)
        for expert, (gate, up, down) in enumerate(packed_weights):
            rows, slots = torch.where(sel == expert)
            values = x[rows].double()
            limit = layer.experts[expert].limit
            g = (values @ gate).bfloat16().float().clamp(max=limit)
            u = (values @ up).bfloat16().float().clamp(-limit, limit)
            activation = (torch.nn.functional.silu(g) * u * rw[rows, slots, None]).bfloat16()
            result.index_add_(0, rows, (activation.double() @ down).bfloat16().float())
        return (result + layer.shared_experts(x)).bfloat16().reshape_as(hidden)

    with torch.inference_mode():
        for rows in (1, 7, 129) if bits == 3.5 else (1, 7):
            x = (0.4 * torch.randn((1, rows, 128), generator=generator, device="cuda")).bfloat16()
            expected = reference(x)
            actual = layer(x, None)
            torch.testing.assert_close(actual, expected, rtol=2e-3, atol=2e-3)
            assert layer._q4nx_tables
        expected = reference(x.neg())
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            replay = layer(x, None)
        x.neg_()
        graph.replay()
        torch.testing.assert_close(replay, expected, rtol=2e-3, atol=2e-3)
        previous_tables = layer._q4nx_tables
        projection = layer.experts[0].gate
        projection.svh = projection.svh.neg()
        assert layer._q4nx_tables is None
        packed_weights[0][0].neg_()
        torch.testing.assert_close(layer(x, None), reference(x), rtol=2e-3, atol=2e-3)
        assert layer._q4nx_tables is not previous_tables

        if bits == 3.5:
            # Input scales participate in the FP16 range checks. An in-place
            # edit to a versioned scale must rebuild the existing tables.
            with torch.inference_mode(False):
                projection.suh = projection.suh.clone()
            layer(x, None)
            previous_tables = layer._q4nx_tables
            projection.suh.mul_(2)
            packed_weights[0][0].mul_(2)
            torch.testing.assert_close(layer(x, None), reference(x), rtol=2e-3, atol=2e-3)
            assert layer._q4nx_tables.input_bound == previous_tables.input_bound / 2

            layer.experts[1].limit = 0.25
            values = x.flatten(0, 1)
            ids, rw = layer.router(values, None)
            assert routed_q4nx(layer, values, ids, rw) is None
            torch.testing.assert_close(layer(x, None), reference(x), rtol=2e-3, atol=2e-3)
            for expert in layer.experts:
                expert.limit = 1e-4
            layer.router.scale = 2**36
            ids, rw = layer.router(values, None)
            assert routed_q4nx(layer, values, ids, rw) is None
            assert torch.isfinite(layer(x, None)).all()


@pytest.mark.parametrize("v41_checkpoint", [128], indirect=True)
def test_v41_cpu_budget_placement_loads_packed_checkpoint(v41_checkpoint):
    """A ``Placement.budget`` sizes the int8/uint8 packed V4.1 tensors and loads."""

    reference = GPTQModel.load(v41_checkpoint, placement=PlacementConfig(device="cpu")).model
    loaded = GPTQModel.load(v41_checkpoint, placement=PlacementConfig(plan=Placement.budget({"cpu": "1GiB"}))).model

    packed = loaded.layers[1].self_attn.wq_a
    assert packed.weight.dtype in (torch.int8, torch.uint8, torch.float8_e4m3fn)
    assert {tensor.device.type for tensor in loaded.state_dict().values()} == {"cpu"}
    for name, tensor in reference.state_dict().items():
        assert torch.equal(loaded.state_dict()[name].view(torch.uint8), tensor.view(torch.uint8)), name


@pytest.mark.parametrize("v41_checkpoint", [128], indirect=True)
def test_v41_budget_that_cannot_hold_a_unit_raises_the_fit_error(v41_checkpoint):
    with pytest.raises(ValueError, match="does not fit"):
        GPTQModel.load(v41_checkpoint, placement=PlacementConfig(plan=Placement.budget({"cpu": "1KiB"})))


@pytest.mark.parametrize("metadata", [{}, {"quantization_config": None, "gptqmodel_v41_projections": None}])
def test_v41_absent_checkpoint_metadata_round_trip(tmp_path, metadata):
    from gptqmodel.models.ports.deepseek_v41_flash.configuration import DeepSeekV41FlashConfig

    config = DeepSeekV41FlashConfig.from_dict(metadata)
    assert config.checkpoint_quantization == {}
    assert config.gptqmodel_v41_projections == {}
    assert "quantization_config" not in config.to_dict()
    config.save(tmp_path)
    restored = DeepSeekV41FlashConfig.load(tmp_path)
    assert restored.checkpoint_quantization == {}
    assert restored.gptqmodel_v41_projections == {}


def test_engram_config_group_preserves_checkpoint_schema(tmp_path):
    from gptqmodel.models.ports.deepseek_v41_flash.configuration import DeepSeekV41TextConfig
    from gptqmodel_torch.dimensions import checkpoint_dimensions, model_dimensions

    feature = DeepSeekV41TextConfig.EngramConfig(
        layer_ids=[0, 1], table_rows=[48, 102], max_ngram_size=3, vocab=7,
        heads=2, head_dim=32, pad_token_id=2, compressed_vocab=32,
    )
    assert DeepSeekV41TextConfig().to_dict()["engram_layer_ids"] == []
    assert DeepSeekV41TextConfig(engram_layer_ids=(2,)).to_dict()["engram_layer_ids"] == [2]
    legacy = feature.to_checkpoint()
    grouped = DeepSeekV41TextConfig(engram=feature)
    assert grouped.engram == DeepSeekV41TextConfig(**legacy).engram == feature
    assert legacy.keys().isdisjoint(vars(grouped))
    grouped.save(tmp_path)
    saved = json.loads((tmp_path / "config.json").read_text())
    assert "engram" not in saved
    assert {key: saved[key] for key in legacy} == legacy
    assert DeepSeekV41TextConfig.load(tmp_path).engram == feature

    with pytest.raises(ValueError, match="engram_n_heads"):
        DeepSeekV41TextConfig(engram={"heads": 2}, engram_n_heads=1)
    for text in ({}, {"engram_n_heads": 2}, {"engram": {"heads": 2}}):
        source = {"model_type": "deepseek_v41", "text_config": text}
        normalized = model_dimensions(source)
        assert normalized["text_config"]["engram"].heads == (2 if text else 0)
        assert checkpoint_dimensions(normalized, source=source)["text_config"] == ({"engram_n_heads": 2} if text else {})


@pytest.mark.parametrize("source_layer,expected", [(-1, None), (None, None), (0, 0), (2, 2)])
def test_candidate_selection_config_boundaries(source_layer, expected, tmp_path):
    from gptqmodel.models.ports.deepseek_v41_flash.configuration import DeepSeekV41TextConfig
    from gptqmodel_torch.dimensions import checkpoint_dimensions, model_dimensions

    nested = {"source_layer_id": source_layer, "block_size": 4, "topk_blocks": 3}
    wire = {"candidate_" + member: value for member, value in nested.items()}
    config = DeepSeekV41TextConfig(**wire)
    group = config.candidate_selection
    assert group.source_layer_id == expected
    assert group == DeepSeekV41TextConfig(candidate_selection=nested).candidate_selection
    assert wire.keys().isdisjoint(vars(config))
    config.save(tmp_path)
    assert DeepSeekV41TextConfig.load(tmp_path).candidate_selection == group
    for text in (wire, {"candidate_selection": nested}):
        source = {"model_type": "deepseek_v41", "text_config": text}
        normalized = model_dimensions(source)
        assert normalized["text_config"]["candidate_selection"] == group
        assert checkpoint_dimensions(normalized, source=source)["text_config"] == group.to_checkpoint()


def test_dspark_config_resolves_draft_overrides_and_round_trips(tmp_path):
    from gptqmodel.models.ports.deepseek_v41_flash.configuration import DeepSeekV41TextConfig
    from gptqmodel_torch.deepseek_v41.dspark_config import draft_config
    from gptqmodel_torch.dimensions import checkpoint_dimensions, model_dimensions

    settings = DeepSeekV41TextConfig.DSparkConfig(
        target_layer_ids=[0, 2], block_size=3, noise_token_id=30, markov_rank=8,
    )
    wire = settings.to_checkpoint()
    config = DeepSeekV41TextConfig(
        dspark=settings, layers_hidden=3, vocab=32, n_routed_experts=4, experts_per_token=2,
        compress_ratios=[0] * 4, nextn_predict_layers=1,
    )
    assert wire.keys().isdisjoint(vars(config))
    assert config.dspark == DeepSeekV41TextConfig(**wire).dspark == settings
    assert draft_config(config).experts_per_token == 2
    config.dspark_n_routed_experts, config.dspark_num_experts_per_tok = 2, 1
    draft = draft_config(config)
    assert (draft.n_routed_experts, draft.experts_per_token) == (2, 1)
    assert (config.n_routed_experts, config.experts_per_token) == (4, 2)
    config.save(tmp_path)
    payload = json.loads((tmp_path / "config.json").read_text())
    assert "dspark" not in payload and payload["dspark_num_experts_per_tok"] == 1
    assert DeepSeekV41TextConfig.load(tmp_path).dspark == config.dspark
    for text in ({}, {"dspark_block_size": 3}, {"dspark": {"block_size": 3}}):
        source = {"model_type": "deepseek_v41", "text_config": text}
        normalized = model_dimensions(source)
        assert normalized["text_config"]["dspark"].block_size == (3 if text else 0)
        assert checkpoint_dimensions(normalized, source=source)["text_config"] == ({"dspark_block_size": 3} if text else {})
    with pytest.raises(ValueError, match="Conflicting dspark_block_size"):
        DeepSeekV41TextConfig(dspark={"block_size": 4}, dspark_block_size=2)


@pytest.mark.parametrize("v41_checkpoint", [256], indirect=True)
@pytest.mark.parametrize("bits,codebook", [(2, "mcg"), (3, "mul1"), (2, "3inst")])
@pytest.mark.parametrize("exact", [False, True])
def test_v41_exl3_grouped_routing_matches_expert_order(v41_checkpoint, bits, codebook, exact):
    if not torch.cuda.is_available() or torch.version.hip or torch.cuda.get_device_capability() < (8, 0):
        pytest.skip("DeepSeek V4.1 grouped EXL3 routing requires NVIDIA SM80+")
    from gptqmodel.exllamav3.modules.quant.exl3_lib.quantize import reconstruct_exl3_tensors
    from gptqmodel.models.ports.deepseek_v41_flash.exl3 import _GroupedTables

    tensors = _replace_v41_experts(v41_checkpoint, bits=bits, all_experts=True, codebook=codebook)
    from gptqmodel import EXL3CUDAConfig

    model = GPTQModel.load(v41_checkpoint, placement=PlacementConfig(device="cuda"),
                           backend=EXL3CUDAConfig(exact_decode=exact))
    assert model.quantize_config.codebook == codebook
    layer = model.model.layers[0].mlp
    leaves = ("trellis", "suh", "svh", codebook)
    packed_weights = [
        [
            reconstruct_exl3_tensors(
                {leaf: tensors[f"layers.0.ffn.experts.{expert}.w{index}.{leaf}"]
                 for leaf in leaves if f"layers.0.ffn.experts.{expert}.w{index}.{leaf}" in tensors},
                device="cuda", dtype=torch.float32,
            ).double()
            for index in (1, 3, 2)
        ]
        for expert in range(3)
    ]

    def reference(hidden):
        x = hidden.flatten(0, 1)
        sel, rw = layer.router(x, None)
        result = torch.zeros_like(x, dtype=torch.float32)
        for expert, (gate, up, down) in enumerate(packed_weights):
            rows, slots = torch.where(sel == expert)
            values = x[rows].double()
            limit = layer.experts[expert].limit
            g = (values @ gate).bfloat16().float().clamp(max=limit)
            u = (values @ up).bfloat16().float().clamp(-limit, limit)
            activation = (torch.nn.functional.silu(g) * u * rw[rows, slots, None]).bfloat16()
            result.index_add_(0, rows, (activation.double() @ down).bfloat16().float())
        return (result + layer.shared_experts(x)).bfloat16().reshape_as(hidden)

    def rel(a, b):
        return ((a.float() - b.float()).norm() / b.float().norm()).item()

    generator = torch.Generator(device="cuda").manual_seed(3)
    with torch.inference_mode():
        # 1-4 rows run the grouped decode GEMV; 40 rows (80 routed pairs) the prefill GEMM.
        for rows in (1, 4, 40):
            x = (0.4 * torch.randn((1, rows, 256), generator=generator, device="cuda")).bfloat16()
            actual = layer(x, None)
            assert isinstance(layer._q4nx_tables, _GroupedTables)
            assert layer._q4nx_tables.exact is exact
            # One-ulp BF16 flips of the rounded projection outputs bound the difference.
            assert rel(actual, reference(x)) <= 1e-2
        previous_tables = layer._q4nx_tables
        projection = layer.experts[0].gate
        projection.svh = projection.svh.neg()
        assert layer._q4nx_tables is None
        packed_weights[0][0].neg_()
        assert rel(layer(x, None), reference(x)) <= 1e-2
        assert layer._q4nx_tables is not previous_tables
