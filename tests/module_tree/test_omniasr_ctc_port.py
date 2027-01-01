# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import json

import pytest
import torch
from safetensors.torch import save_file
from tokenizers import Tokenizer, decoders, models

from gptqmodel import (
    BACKEND,
    AWQConfig,
    CalibrationConfig,
    DtypeConfig,
    EagerAttn,
    GPTQConfig,
    GPTQModel,
    HubConfig,
    OffloadConfig,
    PlacementConfig,
)
from gptqmodel.models.definitions.omniasr import OmniASRCTCQModel
from gptqmodel.models.module_plan import ModulePlan
from gptqmodel.models.ports.omniasr import OmniASRCTCConfig, OmniASRForCTC
from gptqmodel.nn_modules.qlinear import BaseQuantLinear
from gptqmodel_torch.checkpoint_inspection import inspect_checkpoint


PROJECTIONS = {"self_attn.q", "self_attn.k", "self_attn.v", "self_attn.out", "mlp.up", "mlp.down"}


def test_omniasr_ctc_released_module_plan():
    with torch.device("meta"):
        model = OmniASRForCTC(OmniASRCTCConfig())
    plan = ModulePlan.from_tree(OmniASRCTCQModel.module_tree)
    layers = model.model.audio_tower.layers
    assert len(layers) == 24
    for layer in layers:
        owners = {name.rsplit(".", 1)[0] for name in layer.state_dict()}
        specs = {name: plan.find(name) for name in owners}
        assert all(spec is not None and (spec.quantize or "!" in spec.flags) for spec in specs.values())
        assert {name for name, spec in specs.items() if spec.quantize} == PROJECTIONS
        assert OmniASRCTCQModel.awq_fold_declarations(None, layer) == []
    assert plan.find("self_attn.output") is None
    assert plan.find("mlp.up_aux") is None
    assert model.get_output_embeddings() is model.ctc_head


def write_processor(path, pieces, *, normalize):
    vocabulary = ["<s>", "<pad>", "</s>", "<unk>", *pieces]
    tokenizer = Tokenizer(models.Unigram([(piece, 0.0) for piece in vocabulary], unk_id=3))
    tokenizer.decoder = decoders.Fuse()
    tokenizer.add_special_tokens(vocabulary[:4])
    tokenizer.save(str(path / "tokenizer.json"))
    (path / "tokenizer_config.json").write_text(json.dumps({
        "tokenizer_class": "ParakeetTokenizer",
        "bos_token": "<s>", "pad_token": "<pad>", "eos_token": "</s>", "unk_token": "<unk>",
    }))
    (path / "processor_config.json").write_text(json.dumps({
        "processor_class": "OmniASRCTCProcessor",
        "feature_extractor": {"feature_extractor_type": "OmniASRFeatureExtractor", "do_normalize": normalize},
    }))


@pytest.fixture
def native_snapshot(tmp_path):
    root = tmp_path / "snapshot"
    folder = "published/variant"
    target = root / folder
    target.mkdir(parents=True)
    write_processor(root, ["b", "a", " "], normalize=False)
    write_processor(target, ["a", "b", " "], normalize=True)

    config = OmniASRCTCConfig(
        architectures=["OmniASRForCTC"], vocab_size=7, audio_config={
            "hidden_size": 32, "intermediate_size": 64, "num_hidden_layers": 2, "num_attention_heads": 4,
            "conv_dim": [16, 16], "conv_kernel": [3, 2], "conv_stride": [2, 2],
            "num_conv_pos_embeddings": 4, "num_conv_pos_embedding_groups": 2, "layerdrop": 0.0,
        },
    )
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(234)
        model = OmniASRForCTC(config).eval()
    config.save(target)
    released_segments = {
        ".self_attn.q.": ".attention.q_proj.", ".self_attn.k.": ".attention.k_proj.",
        ".self_attn.v.": ".attention.v_proj.", ".self_attn.out.": ".attention.out_proj.",
        ".mlp.up.": ".feed_forward.intermediate_dense.", ".mlp.down.": ".feed_forward.output_dense.",
        ".final_layernorm.": ".final_layer_norm.",
    }
    state = {}
    for name, tensor in model.state_dict().items():
        for original, released in released_segments.items():
            name = name.replace(original, released)
        state[name] = tensor.contiguous()
    save_file(state, target / "model.safetensors")
    return root, folder


def test_nested_omniasr_ctc_processor_labels_and_greedy_padding(native_snapshot):
    root, folder = native_snapshot
    wrapper = GPTQModel.load(root, hub=HubConfig(subfolder=folder, offline=True), dtypes=DtypeConfig(compute=torch.float32), placement=PlacementConfig(device="cpu"))
    processor = wrapper.processor
    assert processor.tokenizer.encode("ab") == [4, 5]
    assert wrapper.tokenizer.encode("ab") == [4, 5]
    repeats = [[0, 4, 4, 0, 4, 5, 5, 1]]
    assert processor.batch_decode(repeats, skip_special_tokens=True) == ["aab"]
    assert processor.decode(repeats[0], skip_special_tokens=True, group_tokens=False) == "aaabb"
    assert processor.model_input_names == ["input_values", "padding_mask", "labels"]

    waves = [torch.arange(201).float().sin(), torch.arange(113).float().cos()]
    inputs = processor(waves, text=["ab", "a"], sampling_rate=16_000, padding=True, return_tensors="pt")
    assert inputs.labels.tolist() == [[4, 5], [4, -100]]
    assert inputs.input_values[0].var(unbiased=False).item() == pytest.approx(1.0, abs=3e-5)
    assert torch.isfinite(wrapper(**inputs).loss)
    del inputs["labels"]
    actual = wrapper.generate(inputs, return_dict_in_generate=True)
    lengths = [50, 28]
    keep = torch.arange(actual.logits.size(1))[None, :] < torch.tensor(lengths)[:, None]
    assert torch.equal(actual.sequences[keep], actual.logits.argmax(-1)[keep])
    assert (actual.sequences[~keep] == 1).all()
    assert torch.equal(wrapper.generate(inputs.input_values, padding_mask=inputs.padding_mask), actual.sequences)
    with pytest.raises(ValueError, match="exactly once"):
        wrapper.generate()


@pytest.mark.parametrize("method", [GPTQConfig, AWQConfig])
def test_omniasr_ctc_quantization_and_offline_reload(tmp_path, native_snapshot, method):
    root, folder = native_snapshot
    common = {'backend': BACKEND.TORCH, 'dtypes': DtypeConfig(compute=torch.bfloat16), 'attn': EagerAttn()}
    dense = GPTQModel.load(root, hub=HubConfig(subfolder=folder, offline=True), placement=PlacementConfig(device="cpu"), **common)
    norms = {name: param.detach().clone() for name, param in dense.model.named_parameters()
             if ".layer_norm." in name or ".final_layernorm." in name}
    quant = method(bits=4, group_size=16, placement=PlacementConfig(device="cpu"), offload=OffloadConfig(enabled=method is GPTQConfig), fallback=None,
                   sym=method is GPTQConfig)
    model = GPTQModel.load(root, hub=HubConfig(subfolder=folder, offline=True), quantization=quant, **common)
    if method is GPTQConfig:
        assert model.checkpoint_source.resolve_tensor_source("model.audio_tower.layers.0.self_attn.q", "weight")[0] == (
            "model.audio_tower.layers.0.attention.q_proj.weight"
        )
        assert model.checkpoint_source.resolve_tensor_source("model.audio_tower.layers.1.mlp.down", "weight")[0] == (
            "model.audio_tower.layers.1.feed_forward.output_dense.weight"
        )
    waves = [torch.arange(218).float().sin(), torch.arange(143).float().cos()]
    rows = [model.processor(wave, sampling_rate=16_000, padding="max_length", max_length=256) for wave in waves]
    model.quantize(CalibrationConfig(dataset=rows, batch_size=1, min_length=1), backend=BACKEND.TORCH)
    destination = tmp_path / "packed"
    model.save(destination)
    packed = GPTQModel.load(destination, placement=PlacementConfig(device="cpu"), hub=HubConfig(offline=True), **common)
    names = {name for name, module in packed.model.named_modules() if isinstance(module, BaseQuantLinear)}
    assert names == {f"model.audio_tower.layers.{index}.{leaf}" for index in range(2) for leaf in PROJECTIONS}
    assert inspect_checkpoint(src=destination).packed_projections == len(names)
    for name, parameter in packed.model.named_parameters():
        if name in norms:
            torch.testing.assert_close(parameter, norms[name], atol=0, rtol=0)
    batch = packed.processor(waves, sampling_rate=16_000)
    output = packed.generate(**batch, return_dict_in_generate=True)
    assert torch.isfinite(output.logits).all()
    assert output.sequences.shape == (2, 54)
    assert (output.sequences[1, 35:] == 1).all()
    assert packed.processor.decode([4, 4, 0, 5, 5, 1], skip_special_tokens=True) == "ab"
