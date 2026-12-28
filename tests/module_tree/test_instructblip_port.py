# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Exercise instruction-conditioned queries and released FLAN-T5 topology."""

import hashlib
import json
from pathlib import Path

import pytest
import torch

from gptqmodel import BACKEND, AWQConfig, CalibrationConfig, GPTQConfig, GPTQModel
from gptqmodel.models.definitions.instructblip import InstructBlipQModel
from gptqmodel.models.module_plan import ModulePlan
from gptqmodel.models.ports.blip2.processing import Blip2ImageProcessor
from gptqmodel.models.ports.instructblip import InstructBlipConfig, InstructBlipForConditionalGeneration
from gptqmodel.models.ports.instructblip.checkpoint import checkpoint_key
from gptqmodel.models.ports.native.auto import NativeTokenizer


def _settings():
    return {
        "architectures": ["InstructBlipForConditionalGeneration"],
        "num_query_tokens": 3,
        "image_token_index": 18,
        "vision_config": {
            "hidden_size": 32, "intermediate_size": 64, "image_size": 16, "patch_size": 8,
            "num_attention_heads": 4, "num_hidden_layers": 2,
        },
        "qformer_config": {
            "vocab_size": 48, "max_position_embeddings": 32,
            "hidden_size": 48, "intermediate_size": 64, "num_attention_heads": 2, "num_hidden_layers": 2,
        },
        "text_config": {
            "model_type": "t5", "vocab_size": 64, "d_model": 64, "d_ff": 64, "d_kv": 16,
            "num_heads": 4, "num_layers": 2, "feed_forward_proj": "gated-gelu", "dense_act_fn": "gelu",
            "pad_token_id": 0, "eos_token_id": 1, "decoder_start_token_id": 0,
            "tie_word_embeddings": False,
        },
        "tie_word_embeddings": False,
    }


def test_released_checkpoint_inventory_and_plan():
    fixture = Path(__file__).resolve().parents[1] / "fixtures/ports/instructblip/flan_t5_xl_config.json"
    config = InstructBlipConfig.from_dict(json.loads(fixture.read_text()))
    with torch.device("meta"):
        model = InstructBlipForConditionalGeneration(config)
    shapes = {name: list(weight.shape) for name, weight in model.state_dict().items()}
    assert len(shapes) == 1363
    digest = hashlib.sha256(json.dumps(shapes, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    assert digest == "491a05f6a1142efffac838d40e7266cb67955e7576da53ba12d9577c8b1e5ae4"
    plan = ModulePlan.from_tree(InstructBlipQModel._resolve_effective_module_tree(model, None))
    for layer in model.language_model.decoder.layers:
        owners = {key.rsplit(".", 1)[0] for key in layer.state_dict()}
        specs = [plan.find(owner) for owner in owners]
        assert all(spec is not None and (spec.quantize or "!" in spec.flags) for spec in specs)
        assert sum(spec.quantize for spec in specs) == 11
        assert InstructBlipQModel.awq_fold_declarations(None, layer) == ()
    assert model.get_decoder() is model.language_model.decoder
    assert model.get_input_embeddings().weight is not model.get_output_embeddings().weight


@torch.no_grad()
def test_padded_prompts_logits_loss_and_cached_generation_match_reference():
    transformers = pytest.importorskip("transformers")
    options = {**_settings(), "attn_implementation": "eager"}
    reference = transformers.InstructBlipForConditionalGeneration(transformers.InstructBlipConfig(**options)).eval()
    reference.query_tokens.copy_(torch.linspace(-0.31, 0.21, reference.query_tokens.numel()).view_as(reference.query_tokens))
    model = InstructBlipForConditionalGeneration(InstructBlipConfig(**options)).eval()
    model.load_state_dict({checkpoint_key(name): value for name, value in reference.state_dict().items()}, strict=True)
    pixels = torch.linspace(-1, 1, 2 * 3 * 16 * 24).reshape(2, 3, 16, 24)
    ids = torch.tensor([[18, 18, 18, 4, 7, 1], [18, 18, 18, 5, 1, 0]])
    query_ids = torch.tensor([[11, 7, 5, 19], [11, 8, 19, 0]])
    targets = torch.tensor([[10, 11, 12, 1], [9, 1, -100, -100]])
    inputs = {"pixel_values": pixels, "input_ids": ids, "attention_mask": ids.ne(0),
                  "qformer_input_ids": query_ids, "qformer_attention_mask": query_ids.ne(0), "interpolate_pos_encoding": True}
    expected = reference(**inputs, labels=targets)
    actual = model(**inputs, labels=targets)
    torch.testing.assert_close(actual.qformer_outputs.last_hidden_state, expected.qformer_outputs.last_hidden_state)
    torch.testing.assert_close(actual.logits, expected.logits)
    torch.testing.assert_close(actual.loss, expected.loss)
    updated = query_ids.clone()
    updated[0, 1] = 20
    assert not torch.equal(model(**{**inputs, "qformer_input_ids": updated}, labels=targets).logits, actual.logits)
    generation = {"max_new_tokens": 4, "num_beams": 2, "return_dict_in_generate": True,
                  "output_scores": True, "use_cache": True}
    answer = model.generate(**inputs, **generation)
    reference_answer = reference.generate(**inputs, **generation)
    assert torch.equal(answer.sequences, reference_answer.sequences)
    torch.testing.assert_close(answer.scores, reference_answer.scores)


def _tokenizer_assets(path, prompt_id, image=False):
    from tokenizers import Tokenizer, models, pre_tokenizers, processors

    path.mkdir(parents=True, exist_ok=True)
    vocab = {"<pad>": 0, "</s>": 1, "<unk>": 2, "birds": prompt_id, "two": 7}
    if image:
        vocab["<image>"] = 18
    tokenizer = Tokenizer(models.WordLevel(vocab, unk_token="<unk>"))
    tokenizer.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tokenizer.post_processor = processors.TemplateProcessing(single="$A </s>", special_tokens=[("</s>", 1)])
    if image:
        tokenizer.add_special_tokens(["<image>"])
    tokenizer.save(str(path / "tokenizer.json"))
    (path / "tokenizer_config.json").write_text(json.dumps({
        "tokenizer_class": "TokenizersBackend", "eos_token": "</s>", "pad_token": "<pad>", "unk_token": "<unk>",
    }))


@pytest.fixture
def checkpoint(tmp_path):
    source = tmp_path / "release"
    _tokenizer_assets(source, 8, image=True)
    _tokenizer_assets(source / "qformer_tokenizer", 10)
    Blip2ImageProcessor(size={"height": 16, "width": 16}).save(source)
    with torch.random.fork_rng():
        torch.manual_seed(197)
        model = InstructBlipForConditionalGeneration(InstructBlipConfig(**_settings())).eval()
    tensors = model.state_dict()
    text_mlp = "qformer.layers.0.text_mlp.up.weight"
    tensors["qformer.encoder.layer.0.intermediate.dense.weight"] = tensors.pop(text_mlp)
    model.save(source, state_dict=tensors)
    return source


def test_nested_qformer_and_language_assets(checkpoint, tmp_path, monkeypatch):
    from PIL import Image

    from gptqmodel.models.ports.instructblip import InstructBlipProcessor

    _tokenizer_assets(tmp_path, 20, image=True)
    _tokenizer_assets(tmp_path / "qformer_tokenizer", 21)
    options = {"auth": "fixture-marker", "revision": "test-revision", "local_files_only": True}
    source = str(tmp_path)
    subfolder = checkpoint.name
    direct = NativeTokenizer.load(source, subfolder=f"{subfolder}/qformer_tokenizer", **options)
    calls = []
    load = NativeTokenizer.load

    def track_load(src, **kwargs):
        calls.append((src, {key: kwargs.get(key) for key in ("auth", "revision", "local_files_only", "subfolder")}))
        return load(src, **kwargs)

    monkeypatch.setattr(NativeTokenizer, "load", track_load)
    loaded = InstructBlipQModel.loader.load_processor(source, subfolder=subfolder, **options)
    assert calls == [
        (source, {**options, "subfolder": subfolder}),
        (source, {**options, "subfolder": f"{subfolder}/qformer_tokenizer"}),
    ]
    inputs = loaded(images=Image.new("RGB", (20, 16)), text="birds", return_tensors="pt")
    assert inputs.input_ids.tolist() == [[18, 18, 18, 8, 1]]
    assert inputs.qformer_input_ids.tolist() == [[10, 1]]
    assert inputs.qformer_input_ids.tolist() == direct("birds", return_tensors="pt").input_ids.tolist()
    saved = tmp_path / "saved-assets"
    loaded.save(saved)
    assert "fixture-marker" not in (saved / "qformer_tokenizer/tokenizer_config.json").read_text()
    for auth in (True, " "):
        with pytest.raises((TypeError, ValueError)):
            InstructBlipProcessor.load(source, subfolder=subfolder, auth=auth, local_files_only=True)


@pytest.mark.parametrize("quantizer", [GPTQConfig, AWQConfig])
def test_pack_save_and_reload_with_two_tokenizers(checkpoint, tmp_path, quantizer):
    from PIL import Image

    quant = quantizer(bits=4, group_size=16, device="cpu", offload_to_disk=quantizer is GPTQConfig, fallback=None)
    wrapper = GPTQModel.load(checkpoint, quant=quant, dtype=torch.bfloat16, backend=BACKEND.TORCH)
    image = Image.new("RGB", (28, 19), "blue")
    inputs = wrapper.processor(images=image, text="birds", return_tensors="pt")
    rows = [{**inputs, "labels": torch.tensor([[7, 8, 1]])}]
    wrapper.quantize(CalibrationConfig(dataset=rows, batch_size=1, min_length=1), backend=BACKEND.TORCH)
    dst = tmp_path / "packed"
    wrapper.save(dst)
    assert (dst / "qformer_tokenizer/tokenizer.json").is_file()
    packed = GPTQModel.load(dst, dtype=torch.bfloat16, device="cpu", backend=BACKEND.TORCH)
    processed = packed.processor(images=image, text="birds", return_tensors="pt")
    assert processed.qformer_input_ids.tolist() == [[10, 1]]
    assert processed.input_ids.tolist() == [[18, 18, 18, 8, 1]]
    text = packed.model.language_model
    assert sum(hasattr(module, "qweight") for module in text.decoder.modules()) == 22
    assert not any(hasattr(module, "qweight") for module in packed.model.qformer.modules())
    assert not any(hasattr(module, "qweight") for module in text.encoder.modules())
    with torch.inference_mode():
        tokens = packed.generate(**processed, max_new_tokens=3)
    assert tokens.shape[0] == 1 and tokens.shape[-1] > 1
