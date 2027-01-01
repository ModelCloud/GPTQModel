# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import hashlib
import json
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file
from tokenizers import AddedToken, Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace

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
from gptqmodel.models.definitions.fun_asr_nano import FunAsrNanoQModel
from gptqmodel.models.module_plan import ModulePlan
from gptqmodel.models.ports.fun_asr_nano.checkpoint import checkpoint_key
from gptqmodel.models.ports.fun_asr_nano.configuration import FunAsrNanoConfig
from gptqmodel.models.ports.fun_asr_nano.modeling import FunAsrNanoForConditionalGeneration
from gptqmodel.models.ports.fun_asr_nano.processing import FunAsrNanoFeatureExtractor, FunAsrNanoProcessor
from gptqmodel.models.ports.native.auto import NativeForSpeechSeq2Seq, NativeProcessor
from gptqmodel.nn_modules.qlinear import BaseQuantLinear
from gptqmodel_torch.checkpoint_inspection import inspect_checkpoint


RELEASE = Path(__file__).resolve().parents[1] / "fixtures/ports/fun_asr_nano/config.json"
AUDIO_TOKEN = "<|audio|>"
PROJECTIONS = ("self_attn.q", "self_attn.k", "self_attn.v", "self_attn.out", "mlp.gate", "mlp.up", "mlp.down")


def tiny_config(tied=True):
    return {
        "model_type": "fun_asr_nano",
        "architectures": ["FunAsrNanoForConditionalGeneration"],
        "audio_token_id": 3,
        "pad_token_id": 0,
        "bos_token_id": 1,
        "eos_token_id": 2,
        "tie_word_embeddings": tied,
        "audio_config": {
            "hidden_size": 16, "intermediate_size": 32, "num_attention_heads": 2, "num_hidden_layers": 3,
            "num_timestamp_prediction_layers": 1, "num_mel_bins": 8, "num_stacked_frames": 3, "fsmn_kernel_size": 3,
            "max_position_embeddings": 128,
        },
        "adaptor_config": {
            "model_type": "", "hidden_size": 32, "intermediate_size": 8, "num_attention_heads": 4,
            "num_hidden_layers": 1, "projector_hidden_size": 24,
        },
        "text_config": {
            "model_type": "qwen3", "vocab_size": 16, "hidden_size": 32, "intermediate_size": 48,
            "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 8, "num_hidden_layers": 2,
            "tie_word_embeddings": tied, "pad_token_id": 0, "bos_token_id": 1, "eos_token_id": 2,
        },
    }


def test_released_tensor_inventory_and_quantization_plan():
    config = FunAsrNanoConfig.from_dict(json.loads(RELEASE.read_text()))
    with torch.device("meta"):
        model = FunAsrNanoForConditionalGeneration(config)
    weights = {name: list(tensor.shape) for name, tensor in model.state_dict().items()
               if name not in model._tied_weights_keys}
    assert len(weights) == 1540
    # Keep the original reference digest across the runtime norm rename.
    from gptqmodel_torch.checkpoint_keys import canonicalize_checkpoint_leaf

    reference = {k.replace(".post_attn_layernorm.", ".post_attention_layernorm."): shape
                 for k, shape in weights.items()}
    for name, shape in reference.items():
        if ".post_attention_layernorm." in name:
            assert weights[canonicalize_checkpoint_leaf(name)] == shape
    assert hashlib.sha256(json.dumps(reference, sort_keys=True).encode()).hexdigest() == "5712c3a481373c932e9eb49614df6e41d2b1fe63f181246856ce965113c40b53"
    assert model.lm_head.weight is model.get_input_embeddings().weight
    assert checkpoint_key("model.audio_tower.layers.0.self_attn.fsmn.conv.weight") in weights
    assert checkpoint_key("model.multi_modal_projector.linear_2.bias") in weights

    plan = ModulePlan.from_tree(FunAsrNanoQModel.module_tree)
    for layer in model.model.language_model.layers:
        owners = {key.rpartition(".")[0] for key in layer.state_dict()}
        assert {owner for owner in owners if plan.find(owner).quantize} == set(PROJECTIONS)
        assert all("!" in plan.find(owner).flags for owner in owners - set(PROJECTIONS))
        assert FunAsrNanoQModel.awq_fold_declarations(None, layer) == []


@pytest.mark.parametrize("tied", [True, False])
def test_padded_san_m_adaptor_and_cached_logits_match_oracle(tied):
    from transformers import FunAsrNanoConfig as ReferenceConfig
    from transformers import FunAsrNanoForConditionalGeneration as ReferenceModel

    with torch.random.fork_rng():
        torch.manual_seed(121)
        expected = ReferenceModel(ReferenceConfig(**tiny_config(tied), attn_implementation="eager")).eval()
    model = FunAsrNanoForConditionalGeneration(FunAsrNanoConfig(**tiny_config(tied), attn_implementation="eager")).eval()
    model.load_state_dict({checkpoint_key(k): v for k, v in expected.state_dict().items()}, strict=True)
    assert (model.lm_head.weight is model.get_input_embeddings().weight) == tied
    x = torch.linspace(-1, 1, 2 * 5 * 24).reshape(2, 5, 24).cos()
    feature_mask = torch.arange(5) < torch.tensor([[5], [2]])
    tokens = torch.tensor([[1, 3, 3, 3, 3, 3, 6], [0, 0, 0, 1, 3, 3, 5]])
    batch = {"input_ids": tokens, "attention_mask": tokens.ne(0), "input_features": x, "input_features_mask": feature_mask}
    with torch.inference_mode():
        oracle_audio = expected.get_audio_features(x, feature_mask)
        native_audio = model.get_audio_features(x, feature_mask)
        torch.testing.assert_close(native_audio.last_hidden_state[feature_mask], oracle_audio.last_hidden_state[feature_mask])
        torch.testing.assert_close(native_audio.pooler_output, oracle_audio.pooler_output)
        tuple_logits, _ = model(**batch, use_cache=False, return_dict=False)
        prefill = model(**batch, use_cache=True)
        oracle = expected(**batch, use_cache=True)
        torch.testing.assert_close(tuple_logits, prefill.logits)
        torch.testing.assert_close(prefill.logits[batch["attention_mask"]], oracle.logits[batch["attention_mask"]])
        for step in range(2):
            next_ids = prefill.logits[:, -1].argmax(-1, keepdim=True)
            assert next_ids.equal(oracle.logits[:, -1].argmax(-1, keepdim=True))
            mask = torch.nn.functional.pad(batch["attention_mask"], (0, 1 + step), value=True)
            position_ids = mask.long().sum(-1, keepdim=True) - 1
            prefill = model(next_ids, attention_mask=mask, position_ids=position_ids, cache=prefill.cache, use_cache=True)
            oracle = expected(next_ids, attention_mask=mask, position_ids=position_ids, past_key_values=oracle.past_key_values, use_cache=True)
            torch.testing.assert_close(prefill.logits, oracle.logits)
        with pytest.raises(ValueError, match="Each audio placeholder count"):
            model(**{**batch, "input_ids": tokens.flip(0)})
        with pytest.raises(ValueError, match="at least one valid frame"):
            model.get_audio_features(x, feature_mask & False)


@pytest.mark.parametrize("implementation", ["eager", "sdpa"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_attention_backend_matches_reference(implementation, dtype):
    from transformers import FunAsrNanoConfig as ReferenceConfig
    from transformers import FunAsrNanoForConditionalGeneration as ReferenceModel

    with torch.random.fork_rng():
        torch.manual_seed(121)
        expected = ReferenceModel(
            ReferenceConfig(**tiny_config(), attn_implementation=implementation)
        ).eval().to(dtype)
    config = FunAsrNanoConfig(**tiny_config(), attn_implementation=implementation)
    model = FunAsrNanoForConditionalGeneration(config).eval().to(dtype)
    model.load_state_dict({checkpoint_key(k): v for k, v in expected.state_dict().items()}, strict=True)
    assert model._supports_sdpa and model._supports_attention_backend
    assert config._attn_implementation == implementation
    assert config.audio_config._attn_implementation == implementation == config.adaptor_config._attn_implementation

    x = torch.linspace(-1, 1, 2 * 5 * 24, dtype=dtype).reshape(2, 5, 24).cos()
    feature_mask = torch.arange(5) < torch.tensor([[5], [2]])
    tokens = torch.tensor([[1, 3, 3, 3, 3, 3, 6], [0, 0, 0, 1, 3, 3, 5]])
    batch = {"input_ids": tokens, "attention_mask": tokens.ne(0), "input_features": x, "input_features_mask": feature_mask}
    with torch.inference_mode():
        oracle_audio = expected.get_audio_features(x, feature_mask)
        native_audio = model.get_audio_features(x, feature_mask)
        oracle_logits = expected(**batch, use_cache=False).logits
        native_logits = model(**batch, use_cache=False).logits
    tolerance = {torch.float32: 1e-6, torch.float16: 1e-4, torch.bfloat16: 2e-4}[dtype]
    torch.testing.assert_close(
        native_audio.last_hidden_state[feature_mask], oracle_audio.last_hidden_state[feature_mask],
        atol=tolerance, rtol=tolerance,
    )
    torch.testing.assert_close(native_audio.pooler_output, oracle_audio.pooler_output, atol=tolerance, rtol=tolerance)
    torch.testing.assert_close(
        native_logits[batch["attention_mask"]], oracle_logits[batch["attention_mask"]],
        atol=tolerance, rtol=tolerance,
    )


def test_default_attention_backend_propagates_to_audio_components():
    config = FunAsrNanoConfig(**tiny_config())
    model = FunAsrNanoForConditionalGeneration(config)
    assert model._supports_sdpa and model._supports_attention_backend
    assert config._attn_implementation == "sdpa"
    assert config.audio_config._attn_implementation == "sdpa"
    assert config.adaptor_config._attn_implementation == "sdpa"


def test_waveform_padding_and_low_frame_rate_match_kaldi_oracle():
    pytest.importorskip("torchaudio")
    from transformers import FunAsrNanoFeatureExtractor as ReferenceExtractor

    options = {"feature_size": 8, "num_frames_lfr": 3, "stride_lfr": 2}
    native = FunAsrNanoFeatureExtractor(**options)
    expected = ReferenceExtractor(**options)
    audio = [torch.linspace(0, 8, 1911).sin(), torch.linspace(0, 13, 703).cos(), torch.zeros(400)]
    args = {"sampling_rate": 16000, "pad_to_multiple_of": 8}
    torch.testing.assert_close(dict(native(audio, **args)), dict(expected(audio, **args)), atol=2e-6, rtol=0)
    with pytest.raises(ValueError, match="at least 400"):
        native(torch.zeros(399))


def write_processor(root):
    special = ["<pad>", "<s>", "</s>", AUDIO_TOKEN]
    vocab = {token: idx for idx, token in enumerate(special + ["write", "hello", *[f"w{i}" for i in range(6, 16)]])}
    tokenizer = Tokenizer(WordLevel(vocab=vocab, unk_token="<pad>"))
    tokenizer.pre_tokenizer = Whitespace()
    tokenizer.add_special_tokens([AddedToken(token, special=True) for token in special])
    tokenizer.save(str(root / "tokenizer.json"))
    assets = {
        "tokenizer_config.json": {"tokenizer_class": "Qwen2Tokenizer", "pad_token": "<pad>",
                                  "bos_token": "<s>", "eos_token": "</s>", "unk_token": "<pad>"},
        "processor_config.json": {"processor_class": "FunAsrNanoProcessor", "audio_token": AUDIO_TOKEN,
                                  "feature_extractor": FunAsrNanoFeatureExtractor(
                                      feature_size=8, num_frames_lfr=3, stride_lfr=2,
                                  ).to_dict()},
    }
    for name, value in assets.items():
        (root / name).write_text(json.dumps(value))
    (root / "chat_template.jinja").write_text(
        "{% for item in messages[0]['content'] %}"
        "{% if item['type'] == 'audio' %}write <|audio|> hello"
        "{% elif item['type'] == 'text' %} {{ item['text'] }}{% endif %}"
        "{% endfor %}"
    )


@pytest.fixture
def nested_checkpoint(tmp_path):
    root = tmp_path / "snapshot"
    folder = "published/variant"
    checkpoint = root / folder
    checkpoint.mkdir(parents=True)
    config = FunAsrNanoConfig(**tiny_config())
    with torch.random.fork_rng():
        torch.manual_seed(17)
        model = FunAsrNanoForConditionalGeneration(config)
    config.save(checkpoint)
    weights = model.state_dict()
    weights.pop("lm_head.weight")
    weights["model.audio_tower.layers.0.self_attn.fsmn.conv.weight"] = weights.pop(
        "model.audio_tower.layers.0.self_attn.memory.weight"
    )
    weights["model.language_model.layers.0.self_attn.q_proj.weight"] = weights.pop(
        "model.language_model.layers.0.self_attn.q.weight"
    )
    save_file(weights, checkpoint / "model.safetensors", metadata={"format": "pt"})
    write_processor(checkpoint)
    return root, folder


def test_native_speech_loader_restores_publisher_keys(nested_checkpoint):
    root, subfolder = nested_checkpoint
    model, report = NativeForSpeechSeq2Seq.load(root, subfolder=subfolder, local_files_only=True,
                                               dtype=torch.float32, output_loading_info=True)
    assert isinstance(model, FunAsrNanoForConditionalGeneration)
    assert not report["missing_keys"] and not report["unexpected_keys"] and not report["mismatched_keys"]
    assert model.lm_head.weight is model.get_input_embeddings().weight


@pytest.mark.parametrize("method", [GPTQConfig, AWQConfig])
def test_nested_assets_and_packed_decoder_round_trip(tmp_path, nested_checkpoint, method):
    root, subfolder = nested_checkpoint
    quant = method(bits=4, group_size=16, sym=method is GPTQConfig, placement=PlacementConfig(device="cpu"),
                   offload=OffloadConfig(enabled=method is GPTQConfig), fallback=None)
    args = {'backend': BACKEND.TORCH, 'dtypes': DtypeConfig(compute=torch.bfloat16), 'attn': EagerAttn()}
    source = GPTQModel.load(root, hub=HubConfig(subfolder=subfolder, offline=True), quantization=quant, **args)
    if source.checkpoint_source is not None:
        assert source.checkpoint_source.resolve_tensor_source("model.language_model.layers.0.self_attn.q", "weight")[0] == (
            "model.language_model.layers.0.self_attn.q_proj.weight"
        )
    processor = NativeProcessor.load(root, subfolder=subfolder, local_files_only=True)
    assert isinstance(processor, FunAsrNanoProcessor)
    clips = [torch.linspace(0, 13, 1911).sin(), torch.linspace(0, 9, 703).cos()]
    inputs = processor.apply_transcription_request(clips, prompt=["hello", None])
    assert torch.equal(inputs.input_ids.eq(3).sum(-1), inputs.input_features_mask.sum(-1))
    torch.testing.assert_close(dict(source.processor.apply_transcription_request(clips, prompt=["hello", None])), dict(inputs))
    rows = [dict(processor.apply_transcription_request(clip)) for clip in clips]
    source.quantize(CalibrationConfig(dataset=rows, batch_size=1, min_length=1), backend=BACKEND.TORCH)
    path = tmp_path / "packed"
    source.save(path)
    report = inspect_checkpoint(path)
    assert report.model_type == "fun_asr_nano"
    assert report.packed_projections == 14
    packed = GPTQModel.load(path, placement=PlacementConfig(device="cpu"), hub=HubConfig(offline=True), **args)
    assert packed.model.lm_head.weight is packed.model.get_input_embeddings().weight
    leaves = {name for name, module in packed.model.named_modules() if isinstance(module, BaseQuantLinear)}
    assert leaves == {f"model.language_model.layers.{layer}.{leaf}" for layer in range(2) for leaf in PROJECTIONS}
    assert (path / "chat_template.jinja").read_text() == processor.chat_template
    torch.testing.assert_close(dict(packed.processor.apply_transcription_request(clips, prompt=["hello", None])), dict(inputs))
    result = packed.generate(**inputs, max_new_tokens=2, do_sample=False, return_dict_in_generate=True, output_scores=True)
    assert all(torch.isfinite(scores).all() for scores in result.scores)
    assert torch.equal(result.sequences[:, :inputs.input_ids.size(1)], inputs.input_ids)


def test_audio_norm_checkpoint_alias():
    prefix = "model.audio_tower.layers.0."
    for suffix in ("bias", "weight"):
        name = prefix + "post_attn_layernorm." + suffix
        assert checkpoint_key(prefix + "post_attention_layernorm." + suffix) == name
        assert checkpoint_key(name) == name


@pytest.mark.parametrize("keep", [0, 2])
def test_fun_asr_loss_respects_aligned_targets_and_accumulation_count(keep):
    model = FunAsrNanoForConditionalGeneration(FunAsrNanoConfig(**tiny_config())).eval()
    ids = torch.tensor([[1, 4, 5, 2]])
    targets = torch.tensor([[4, 5, 2, -100]])[:, -keep:]
    output = model(ids, labels=ids, shift_labels=targets, logits_to_keep=keep, num_items_in_batch=6)
    expected = torch.nn.functional.cross_entropy(output.logits.transpose(1, 2), targets, reduction="sum") / 6
    torch.testing.assert_close(output.loss, expected)


@torch.inference_mode()
def test_precomputed_audio_respects_per_prompt_frame_mask():
    model = FunAsrNanoForConditionalGeneration(FunAsrNanoConfig(**tiny_config())).eval()
    frames = torch.linspace(-1, 1, 2 * 5 * 24).reshape(2, 5, 24)
    frame_mask = torch.arange(5) < torch.tensor([[5], [2]])
    ids = torch.tensor([[1, 3, 3, 3, 3, 3, 6], [0, 0, 0, 1, 3, 3, 5]])
    audio = model.get_audio_features(frames, frame_mask)
    batch = {"input_ids": ids, "attention_mask": ids.ne(0), "input_features_mask": frame_mask, "use_cache": False}
    expected = model(**batch, input_features=frames)
    cached = model(**batch, mm_encoder_outputs={"audio": audio})
    torch.testing.assert_close(cached.logits, expected.logits)
    # Same total of seven frames, but three would leak from the first clip to the second.
    swapped = ids.flip(0)
    with pytest.raises(ValueError, match="Each audio placeholder count"):
        model(input_ids=swapped, attention_mask=swapped.ne(0), input_features_mask=frame_mask,
              mm_encoder_outputs={"audio": audio}, use_cache=False)
