import json
import math
import os
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from tokenizers import Tokenizer, models
from torch import nn
from transformers import AutoConfig, PreTrainedTokenizerFast

from gptqmodel import BACKEND, DtypeConfig, GPTQModel, OffloadConfig, PlacementConfig, QuantizeConfig
from gptqmodel.models import auto
from gptqmodel.models.definitions.gemma4 import Gemma4ForConditionalGenerationGPTQ, Gemma4TextQModel
from gptqmodel.models.ports.native.diffusion_gemma.configuration_diffusion_gemma import DiffusionGemmaTextConfig
from gptqmodel.models.ports.native.gemma4.configuration_gemma4 import Gemma4TextConfig
from gptqmodel.models.ports.native.gemma4_unified.configuration_gemma4_unified import Gemma4UnifiedTextConfig
from gptqmodel.quantization.config import AutoDtypeCast, CalibrationConfig


GEMMA4_VARIANTS = [
    "/monster/data/model/gemma-4-E2B",
    "/monster/data/model/gemma-4-E4B-it",
    "/monster/data/model/gemma-4-31B-it",
]


@pytest.mark.parametrize("model_path", GEMMA4_VARIANTS)
def test_gemma4_local_variants_select_multimodal_definition(model_path):
    config = AutoConfig.from_pretrained(model_path)

    assert config.model_type == "gemma4"
    assert auto.check_and_get_model_definition(model_path) is Gemma4ForConditionalGenerationGPTQ


@pytest.mark.parametrize("config_class", [Gemma4TextConfig, Gemma4UnifiedTextConfig, DiffusionGemmaTextConfig])
@pytest.mark.parametrize("window", [64, 65])
def test_gemma4_bidirectional_window_roundtrips(config_class, window, tmp_path):
    config = config_class(use_bidirectional_attention="all", sliding_window=window)
    assert config.sliding_window == window // 2 + 1
    assert not config.is_causal
    config.save(tmp_path)
    saved = json.loads((tmp_path / "config.json").read_text())

    assert saved["sliding_window"] == window
    restored = config_class.from_dict(saved)
    assert restored.sliding_window == config.sliding_window
    assert restored.to_dict() == config.to_dict()


@pytest.mark.parametrize("config_class", [Gemma4TextConfig, Gemma4UnifiedTextConfig, DiffusionGemmaTextConfig])
def test_gemma4_text_config_owns_normalized_schedule(config_class):
    layer_types = ["sliding_attention"] * 2
    config = config_class(num_hidden_layers=2, layer_types=layer_types)

    assert config.layer_types == ["sliding_attention", "full_attention"]
    assert layer_types == ["sliding_attention"] * 2


def test_gemma4_text_model_type_selects_text_definition(tmp_path):
    _tiny_gemma4_causal_lm(num_kv_shared_layers=0).config.save(tmp_path)

    assert auto.check_and_get_model_definition(str(tmp_path)) is Gemma4TextQModel


def test_gemma4_module_tree_keeps_optional_variant_paths_non_strict():
    layer_modules = Gemma4TextQModel.simple_layer_modules(
        model_config=SimpleNamespace(num_experts=None),
        quantization=SimpleNamespace(dynamic=None),
    )
    flat_modules = {name for block in layer_modules for name in block}

    assert Gemma4TextQModel.layer_modules_strict is False
    assert "self_attn.q" in flat_modules
    assert "self_attn.k" in flat_modules
    assert "self_attn.v" in flat_modules
    assert "self_attn.out" in flat_modules
    assert "per_layer_input_gate" in flat_modules
    assert "per_layer_projection" in flat_modules


def test_gemma4_multimodal_base_modules_include_per_layer_helpers():
    class _LanguageModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = nn.ModuleList([nn.Identity()])
            self.token_embedding = nn.Embedding(4, 4)
            self.embed_tokens_per_layer = nn.Embedding(4, 4)
            self.per_layer_model_projection = nn.Linear(4, 4, bias=False)
            self.per_layer_projection_norm = nn.LayerNorm(4)
            self.norm = nn.LayerNorm(4)
            self.rotary_emb = nn.Identity()

    class _Gemma4Core(nn.Module):
        def __init__(self):
            super().__init__()
            self.language_model = _LanguageModel()
            self.vision_tower = nn.Identity()
            self.embed_vision = nn.Identity()
            self.audio_tower = nn.Identity()
            self.embed_audio = nn.Identity()

    class _Gemma4Wrapper(nn.Module):
        def __init__(self):
            super().__init__()
            self.model = _Gemma4Core()
            self.lm_head = nn.Linear(4, 4, bias=False)

    model = _Gemma4Wrapper()
    base_modules = set(Gemma4ForConditionalGenerationGPTQ.get_base_modules(model))

    assert Gemma4ForConditionalGenerationGPTQ.extract_layers_node() == ["model.language_model.layers"]
    assert "model.vision_tower" in base_modules
    assert "model.embed_vision" in base_modules
    assert "model.audio_tower" in base_modules
    assert "model.embed_audio" in base_modules
    assert "model.language_model.token_embedding" in base_modules
    assert "model.language_model.embed_tokens_per_layer" in base_modules
    assert "model.language_model.per_layer_model_projection" in base_modules
    assert "model.language_model.per_layer_projection_norm" in base_modules


def test_gemma4_capture_preserves_per_layer_input():
    model_def = object.__new__(Gemma4ForConditionalGenerationGPTQ)
    hidden_states = torch.randn(1, 4, 8)
    per_layer_input = torch.randn(1, 4, 2)

    captured = model_def.capture_first_layer_positional_inputs(
        args=(hidden_states, per_layer_input),
        kwargs={},
        batch_device=torch.device("cpu"),
    )

    assert len(captured) == 2
    assert torch.equal(captured[0], hidden_states)
    assert torch.equal(captured[1], per_layer_input)


def test_gemma4_replay_kwargs_refresh_position_embeddings():
    class _FakeRotary(nn.Module):
        def forward(self, x, position_ids, layer_type=None):
            marker = 7.0 if layer_type == "full_attention" else 3.0
            shape = (position_ids.shape[0], position_ids.shape[1], 1)
            value = torch.full(shape, marker, dtype=x.dtype, device=x.device)
            return value, value + 1

    class _LanguageModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.rotary_emb = _FakeRotary()

    class _Gemma4Core(nn.Module):
        def __init__(self):
            super().__init__()
            self.language_model = _LanguageModel()

    class _Gemma4Wrapper(nn.Module):
        def __init__(self):
            super().__init__()
            self.model = _Gemma4Core()

    model_def = object.__new__(Gemma4ForConditionalGenerationGPTQ)
    nn.Module.__init__(model_def)
    model_def.model = _Gemma4Wrapper()

    layer = SimpleNamespace(self_attn=SimpleNamespace(layer_type="full_attention"))
    hidden_states = torch.randn(1, 4, 8)
    refreshed = model_def.prepare_layer_replay_kwargs(
        layer=layer,
        layer_input=[hidden_states],
        additional_inputs={
            "position_ids": torch.arange(4).unsqueeze(0),
            "position_embeddings": ("stale",),
        },
        target_device=torch.device("cpu"),
    )

    cos, sin = refreshed["position_embeddings"]
    assert cos.shape == (1, 4, 1)
    assert sin.shape == (1, 4, 1)
    assert torch.all(cos == 7)
    assert torch.all(sin == 8)


def test_gemma4_capture_kwargs_preserve_all_per_layer_inputs():
    class _LanguageModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.rotary_emb = nn.Identity()
            self._gptqmodel_cached_all_per_layer_inputs = torch.randn(1, 4, 3, 2)

    class _Gemma4Core(nn.Module):
        def __init__(self):
            super().__init__()
            self.language_model = _LanguageModel()

    class _Gemma4Wrapper(nn.Module):
        def __init__(self):
            super().__init__()
            self.model = _Gemma4Core()

    model_def = object.__new__(Gemma4ForConditionalGenerationGPTQ)
    nn.Module.__init__(model_def)
    model_def.model = _Gemma4Wrapper()

    captured = model_def.capture_first_layer_input_kwargs(
        args=(),
        kwargs={},
        batch_device=torch.device("cpu"),
        layer_input_kwargs={},
    )

    assert "__gptqmodel_gemma4_all_per_layer_inputs" in captured
    assert captured["__gptqmodel_gemma4_all_per_layer_inputs"].shape == (1, 4, 3, 2)


def _tiny_gemma4_causal_lm(num_kv_shared_layers):
    from gptqmodel.models.ports.native.gemma4.configuration_gemma4 import Gemma4TextConfig
    from gptqmodel.models.ports.native.gemma4.modeling_gemma4 import Gemma4ForCausalLM

    config = Gemma4TextConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=4,
        num_attention_heads=2,
        num_key_value_heads=1,
        num_global_key_value_heads=1,
        head_dim=16,
        global_head_dim=16,
        layer_types=["sliding_attention", "full_attention", "sliding_attention", "full_attention"],
        sliding_window=4,
        num_kv_shared_layers=num_kv_shared_layers,
        hidden_size_per_layer_input=0,
    )
    return Gemma4ForCausalLM(config).eval()


def _store_flags(model):
    return [layer.self_attn.store_full_length_kv for layer in model.model.layers]


def _text_model_def(model):
    model_def = object.__new__(Gemma4TextQModel)
    nn.Module.__init__(model_def)
    model_def.model = model
    return model_def


def test_gemma4_without_kv_shared_tail_never_stores_full_length_kv():
    # Cached replay keeps one captured shared_kv_states dict per calibration
    # batch. Without a shared tail, remove the producer flags before capture.
    model = _tiny_gemma4_causal_lm(num_kv_shared_layers=0)
    input_ids = torch.randint(0, model.config.vocab_size, (1, 6))

    # The 5.26 port marks the last layer of each attention type as a producer.
    assert model.config.kv_sharing_modes == [None, None, "store", "store"]
    assert not any(layer.self_attn.is_kv_shared_layer for layer in model.model.layers)
    assert _store_flags(model) == [False, False, True, True]

    _text_model_def(model).pre_quantize_generate_hook_start()

    assert _store_flags(model) == [False, False, False, False]

    captured = {}
    with torch.no_grad():
        reference = model(input_ids=input_ids, use_cache=False).logits
        replayed = model(input_ids=input_ids, shared_kv_states=captured, use_cache=False).logits
    assert captured == {}
    assert torch.equal(reference, replayed)


def test_gemma4_kv_shared_variants_store_producer_kv():
    # Layers 2-3 read the K/V stored by layers 0-1, so the store must stay enabled.
    model = _tiny_gemma4_causal_lm(num_kv_shared_layers=2)

    assert model.config.kv_sharing_modes == ["store", "store", "reuse", "reuse"]
    assert _store_flags(model) == [True, True, False, False]
    assert [layer.self_attn.is_kv_shared_layer for layer in model.model.layers] == [False, False, True, True]

    _text_model_def(model).pre_quantize_generate_hook_start()

    assert _store_flags(model) == [True, True, False, False]


def _tiny_gemma4_conditional_generation():
    from gptqmodel.models.ports.native.gemma4.configuration_gemma4 import (
        Gemma4AudioConfig,
        Gemma4Config,
        Gemma4TextConfig,
    )
    from gptqmodel.models.ports.native.gemma4.modeling_gemma4 import Gemma4ForConditionalGeneration

    fixture = json.loads(
        (Path(__file__).resolve().parent / "fixtures" / "ports" / "native_parity" / "gemma4.json").read_text()
    )
    text_payload = dict(fixture["config"]["text_config"])
    text_payload.update(
        num_hidden_layers=2,
        layer_types=["sliding_attention", "full_attention"],
        num_kv_shared_layers=0,
        enable_moe_block=False,
        num_experts=None,
        hidden_size=32,
        intermediate_size=32,
        num_attention_heads=2,
        num_key_value_heads=2,
        head_dim=16,
        per_layer_config={},
        max_position_embeddings=64,
        sliding_window=16,
    )
    audio_payload = dict(fixture["config"]["audio_config"])
    audio_payload.update(
        num_hidden_layers=1,
        hidden_size=32,
        num_attention_heads=2,
        output_proj_dims=32,
        subsampling_conv_channels=[16, 8],
        conv_kernel_size=3,
        attention_chunk_size=4,
        attention_context_left=5,
    )
    config = Gemma4Config(
        text_config=Gemma4TextConfig.from_dict(text_payload),
        audio_config=Gemma4AudioConfig.from_dict(audio_payload),
        vision_config=None,
    )
    config._attn_implementation = "eager"
    torch.manual_seed(0)
    return Gemma4ForConditionalGeneration(config).eval()


def _write_tiny_gemma4_tokenizer(path):
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(
            models.WordLevel({f"w{index}": index for index in range(99)}, unk_token="w0")
        ),
        pad_token="w0",
        unk_token="w0",
    )
    tokenizer.save_pretrained(path)


def test_gemma4_composite_default_offload_quantize_materializes_audio_tower(tmp_path):
    """#6184: the default disk-offload run must finish with a complete audio tower.

    Defuser's generic experts pass consumes the audio tower's 3-D
    ``inv_timescales`` buffer as if it were a fused expert projection, and the
    lazy shell starts it on ``meta``. The base-module restore then saw a
    partially materialized ``model.audio_tower`` and raised after every decoder
    layer had been quantized.
    """

    source = tmp_path / "source"
    _tiny_gemma4_conditional_generation().save(source)
    _write_tiny_gemma4_tokenizer(source)

    qmodel = GPTQModel.load(
        str(source),
        quantization=QuantizeConfig(
            bits=4,
            group_size=16,
            desc_act=False,
            placement=PlacementConfig(device="cpu"),
            offload=OffloadConfig(enabled=True),
            auto_dtype_cast=AutoDtypeCast.OFF,
        ),
        dtypes=DtypeConfig(compute=torch.float32),
    )
    qmodel.quantize(
        CalibrationConfig(
            dataset=[{"input_ids": [2, 3, 4, 5, 6, 7, 8, 9], "attention_mask": [1] * 8}],
            batch_size=1,
            min_length=1,
        ),
        backend=BACKEND.GPTQ_TORCH,
    )

    audio_tower = qmodel.model.get_submodule("model.audio_tower")
    assert not any(parameter.is_meta for parameter in audio_tower.parameters())
    assert not any(buffer.is_meta for buffer in audio_tower.buffers())

    rel_pos_enc = audio_tower.rel_pos_enc
    assert not list(rel_pos_enc.children())
    num_timescales = audio_tower.config.hidden_size // 2
    increment = math.log(10000.0) / max(num_timescales - 1, 1)
    expected = torch.exp(torch.arange(num_timescales, dtype=torch.float32) * -increment)
    assert torch.allclose(rel_pos_enc.inv_timescales.reshape(-1), expected)

    with torch.inference_mode():
        logits = qmodel.model(
            input_ids=torch.tensor([[2, 3, 4, 5]]),
            attention_mask=torch.ones(1, 4, dtype=torch.long),
        ).logits
    assert logits.shape == (1, 4, 99)
    assert torch.isfinite(logits).all()

    qmodel.save(tmp_path / "quantized")
    assert (tmp_path / "quantized" / "config.json").is_file()

    # The repaired module is what the checkpoint validates on reload; Defuser
    # must not recreate the bogus expert container before that guard runs.
    reloaded = GPTQModel.load(str(tmp_path / "quantized"), placement=PlacementConfig(device="cpu"))
    reloaded_audio = reloaded.model.get_submodule("model.audio_tower")
    assert not any(parameter.is_meta for parameter in reloaded_audio.parameters())
    assert not any(buffer.is_meta for buffer in reloaded_audio.buffers())
    assert not list(reloaded_audio.rel_pos_enc.children())


def _write_tiny_gemma4_multimodal_checkpoint(root, *, unified):
    """Write a tiny Gemma 4 composite with the source processor configuration."""

    import json

    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    from transformers import PreTrainedTokenizerFast

    root = str(root)
    os.makedirs(root, exist_ok=True)
    vocab = {"[PAD]": 0, "[UNK]": 1, "[EOS]": 2, "[BOS]": 3}
    vocab.update({f"w{index}": index for index in range(4, 64)})
    backend = Tokenizer(WordLevel(vocab, unk_token="[UNK]"))
    backend.pre_tokenizer = Whitespace()
    PreTrainedTokenizerFast(
        tokenizer_object=backend,
        pad_token="[PAD]",
        unk_token="[UNK]",
        eos_token="[EOS]",
        bos_token="[BOS]",
    ).save_pretrained(root)

    if unified:
        from gptqmodel.models.ports.native.gemma4_unified.configuration_gemma4_unified import (
            Gemma4UnifiedAudioConfig,
            Gemma4UnifiedConfig,
            Gemma4UnifiedTextConfig,
            Gemma4UnifiedVisionConfig,
        )
        from gptqmodel.models.ports.native.gemma4_unified.modeling_gemma4_unified import (
            Gemma4UnifiedForConditionalGeneration,
        )

        text_config = Gemma4UnifiedTextConfig(
            vocab_size=64,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=1,
            num_attention_heads=2,
            num_key_value_heads=1,
            head_dim=16,
            layer_types=["full_attention"],
            sliding_window=8,
            max_position_embeddings=64,
        )
        config = Gemma4UnifiedConfig(
            text_config=text_config,
            vision_config=Gemma4UnifiedVisionConfig(
                patch_size=2,
                pooling_kernel_size=1,
                mm_embed_dim=8,
                mm_posemb_size=8,
                output_proj_dims=8,
            ),
            audio_config=Gemma4UnifiedAudioConfig(audio_embed_dim=8),
        )
        model_class = Gemma4UnifiedForConditionalGeneration
        processor_class = "Gemma4UnifiedProcessor"
    else:
        from gptqmodel.models.ports.native.gemma4.configuration_gemma4 import (
            Gemma4AudioConfig,
            Gemma4Config,
            Gemma4TextConfig,
            Gemma4VisionConfig,
        )
        from gptqmodel.models.ports.native.gemma4.modeling_gemma4 import (
            Gemma4ForConditionalGeneration,
        )

        text_config = Gemma4TextConfig(
            vocab_size=64,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=1,
            num_attention_heads=2,
            num_key_value_heads=1,
            num_global_key_value_heads=1,
            head_dim=16,
            global_head_dim=16,
            layer_types=["full_attention"],
            sliding_window=8,
            hidden_size_per_layer_input=0,
            max_position_embeddings=64,
        )
        config = Gemma4Config(
            text_config=text_config,
            vision_config=Gemma4VisionConfig(
                hidden_size=16,
                intermediate_size=32,
                num_hidden_layers=1,
                num_attention_heads=2,
                num_key_value_heads=2,
                head_dim=8,
                patch_size=16,
                pooling_kernel_size=3,
                position_embedding_size=64,
                max_position_embeddings=64,
            ),
            audio_config=Gemma4AudioConfig(
                hidden_size=16,
                num_hidden_layers=1,
                num_attention_heads=2,
                output_proj_dims=16,
                subsampling_conv_channels=[8, 8],
            ),
        )
        model_class = Gemma4ForConditionalGeneration
        processor_class = "Gemma4Processor"

    torch.manual_seed(0)
    model_class(config).save(root)
    with open(os.path.join(root, "processor_config.json"), "w", encoding="utf-8") as handle:
        json.dump(
            {
                "processor_class": processor_class,
                "image_processor": {
                    "image_processor_type": f"{processor_class.removesuffix('Processor')}ImageProcessor",
                    "patch_size": 2,
                    "pooling_kernel_size": 1,
                },
                "feature_extractor": {
                    "feature_extractor_type": f"{processor_class.removesuffix('Processor')}AudioFeatureExtractor",
                },
            },
            handle,
            indent=2,
        )
    return root


@pytest.mark.parametrize("unified", [False, True], ids=["gemma4", "gemma4_unified"])
def test_gemma4_quantized_save_keeps_processor_config(tmp_path, unified):
    """Issue #6185: a quantized Gemma 4 checkpoint keeps the source processor configuration."""

    from gptqmodel import CalibrationConfig, DtypeConfig, GPTQModel, PlacementConfig, QuantizeConfig

    source = _write_tiny_gemma4_multimodal_checkpoint(tmp_path / "source", unified=unified)
    source_processor_config = os.path.join(source, "processor_config.json")
    assert os.path.isfile(source_processor_config)

    model = GPTQModel.load(
        source,
        quantization=QuantizeConfig(bits=4, group_size=16, offload=OffloadConfig(enabled=False)),
        placement=PlacementConfig(device="cpu"),
        dtypes=DtypeConfig(compute=torch.float32),
    )
    texts = [" ".join(f"w{index}" for index in range(4, 16))] * 4
    model.quantize(CalibrationConfig(dataset=texts, batch_size=1))

    saved = tmp_path / "saved"
    model.save(str(saved))

    saved_processor_config = saved / "processor_config.json"
    assert saved_processor_config.is_file()
    assert saved_processor_config.read_text(encoding="utf-8") == (
        tmp_path / "source" / "processor_config.json"
    ).read_text(encoding="utf-8")
