# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace

import pcre
import pytest
import torch
from safetensors.torch import load_file, save_file
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from torch import nn

from gptqmodel import BACKEND, GPTQModel, OffloadConfig, QuantizeConfig
from gptqmodel.models import auto
from gptqmodel.models.definitions.apertus import Apertus1p5QModel, Apertus1p5TextQModel
from gptqmodel.models.local import LocalModelLoader
from gptqmodel.models.ports.apertus.configuration_apertus1p5 import (
    Apertus1p5Config,
    Apertus1p5VisionTokenizerConfig,
)
from gptqmodel.models.ports.apertus.modeling_apertus1p5 import (
    Apertus1p5ForConditionalGeneration,
    Apertus1p5VisionTokenizerModel,
)
from gptqmodel.models.ports.runtime import TokenizersBackend
from gptqmodel.utils.load_policy import PlacementConfig
from gptqmodel.utils.offload import materialize_remaining_meta_modules
from gptqmodel.weight_loader.hooks import AlignDevicesHook, add_hook_to_module
from gptqmodel.weight_loader.translate import CheckpointTranslator


class _FakeApertus1p5LanguageModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.token_embedding = nn.Embedding(16, 4)
        self.layers = nn.ModuleList([nn.Identity()])
        self.norm = nn.Identity()
        self.rotary_emb = nn.Identity()


class _FakeApertus1p5Core(nn.Module):
    def __init__(self):
        super().__init__()
        self.language_model = _FakeApertus1p5LanguageModel()
        self.vision_tokenizer = nn.Identity()
        self.audio_tokenizer = nn.Identity()


class _FakeApertus1p5Wrapper(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = _FakeApertus1p5Core()
        self.lm_head = nn.Linear(4, 16, bias=False)


def _select_definition(monkeypatch, model_type):
    fake_config = SimpleNamespace(model_type=model_type)
    monkeypatch.setattr(auto, "resolve_trust_remote_code", lambda path, trust_remote_code=False: trust_remote_code)
    monkeypatch.setattr(auto, "load_model_config", lambda *args, **kwargs: fake_config)
    return auto.check_and_get_model_definition(f"/tmp/{model_type}")


def test_apertus_v15_model_types_select_definitions(monkeypatch):
    assert _select_definition(monkeypatch, "apertus1p5") is Apertus1p5QModel
    assert _select_definition(monkeypatch, "apertus1p5_text") is Apertus1p5TextQModel


def test_apertus_v15_module_tree_matches_multimodal_checkpoint_layout():
    layer_modules = Apertus1p5QModel.simple_layer_modules(
        model_config=SimpleNamespace(),
        quantization=SimpleNamespace(dynamic=None),
    )
    flat_modules = {name for block in layer_modules for name in block}

    # The 1.5 layout is definition-owned: the loader builds the packaged
    # config/model/processor classes instead of a checkpoint `auto_map` or a
    # native Transformers shell.
    assert isinstance(Apertus1p5QModel.loader, LocalModelLoader)
    assert Apertus1p5QModel.loader.model_class == (
        "gptqmodel.models.ports.apertus.modeling_apertus1p5.Apertus1p5ForConditionalGeneration"
    )
    assert Apertus1p5QModel.require_load_processor is True
    assert Apertus1p5QModel.extract_layers_node() == ["model.language_model.layers"]
    assert Apertus1p5QModel.pre_lm_head_norm_module == "model.language_model.norm"
    assert Apertus1p5QModel.rotary_embedding == "model.language_model.rotary_emb"
    assert flat_modules == {
        "self_attn.q",
        "self_attn.k",
        "self_attn.v",
        "self_attn.out",
        "mlp.up",
        "mlp.down",
    }


def test_apertus_v15_base_modules_preserve_bundled_tokenizers():
    base_modules = set(Apertus1p5QModel.get_base_modules(_FakeApertus1p5Wrapper()))

    assert base_modules == {
        "model.vision_tokenizer",
        "model.audio_tokenizer",
        "model.language_model.token_embedding",
        "model.language_model.norm",
        "model.language_model.rotary_emb",
    }


def test_apertus_v15_calibration_uses_native_multimodal_processor():
    class RecordingProcessor:
        def __init__(self):
            self.calls = []

        def apply_chat_template(self, conversations, **kwargs):
            self.calls.append((conversations, kwargs))
            return {"input_ids": [[1, 2, 3]], "pixel_values": [[0.0]]}

    model = object.__new__(Apertus1p5QModel)
    nn.Module.__init__(model)
    processor = RecordingProcessor()
    model.processor = processor
    conversations = [
        [{"role": "user", "content": [{"type": "image", "url": "image.jpg"}]}],
        [{"role": "user", "content": "describe the image"}],
    ]

    prepared = model.prepare_dataset(conversations, batch_size=2)

    assert prepared == [{"input_ids": [[1, 2, 3]], "pixel_values": [[0.0]]}]
    assert processor.calls == [
        (
            conversations,
            {
                "add_generation_prompt": False,
                "tokenize": True,
                "return_dict": True,
                "return_tensors": "pt",
                "processor_kwargs": {"padding": True},
            },
        )
    ]


def _tiny_vision_tokenizer_config():
    # Two encoder stages, one residual block each, attention only in the second
    # stage, so the fixture covers every checkpoint-rename branch.
    return Apertus1p5VisionTokenizerConfig(
        base_channels=32,
        channel_multiplier=[1, 2],
        num_res_blocks=1,
        latent_channels=32,
        embed_dim=32,
        codebook_size=16,
        in_channels=3,
        attn_resolutions=[128],
        resolution=256,
    )


def _tiny_apertus1p5_config():
    return Apertus1p5Config(
        text_config={
            "vocab_size": 64,
            "hidden_size": 16,
            "intermediate_size": 32,
            "num_hidden_layers": 1,
            "num_attention_heads": 2,
            "num_key_value_heads": 2,
            "tie_word_embeddings": False,
        },
        vision_config=_tiny_vision_tokenizer_config().to_dict(),
        audio_config={
            "hidden_size": 8,
            "codebook_dim": 8,
            "codebook_size": 16,
            "num_filters": 4,
            "upsampling_ratios": [2],
            "num_lstm_layers": 1,
            "num_residual_layers": 1,
            "decoder_hidden_size": 8,
            "decoder_attention_num_groups": 1,
            "model_type": "wavtokenizer_encoder",
        },
        image_token_id=60,
        audio_token_id=61,
        image_token_offset=32,
        audio_token_offset=48,
    )


@torch.inference_mode()
def test_apertus_v15_image_encoder_with_offloaded_input_convolution():
    tokenizer = Apertus1p5VisionTokenizerModel(_tiny_vision_tokenizer_config()).eval()
    pixels = torch.randn(1, 3, 8, 8, dtype=torch.float64)
    expected = tokenizer.encode(pixels).image_tokens
    convolution = tokenizer.encoder.conv_in
    add_hook_to_module(convolution, AlignDevicesHook(execution_device="cpu", offload=True))

    assert convolution.weight.is_meta
    torch.testing.assert_close(tokenizer.encode(pixels).image_tokens, expected)
    assert convolution.weight.is_meta


def test_apertus_v15_vision_encoder_keys_map_to_the_checkpoint_layout():
    """Every `stages/layers/resnet` key must resolve to the released `down/block` layout.

    The port exposes the EMU3.5 encoder as
    `encoder.stages.{s}.layers.{b}.resnet.*` while the checkpoint stores
    `encoder.down.{s}.block.{b}.*` (and `attn.{b}` for the attention block).
    Without this map CheckpointSource resolves no stage tensor at all.
    """

    vision_tokenizer = Apertus1p5VisionTokenizerModel(_tiny_vision_tokenizer_config())
    runtime_keys = [
        f"model.vision_tokenizer.{name}"
        for name in vision_tokenizer.state_dict()
        if "encoder.stages." in name
    ]
    assert runtime_keys

    mapping = Apertus1p5QModel.CHECKPOINT_MAP
    for runtime_key in runtime_keys:
        checkpoint_key = CheckpointTranslator.convert_checkpoint_key(runtime_key, mapping)
        assert checkpoint_key != runtime_key
        assert ".stages." not in checkpoint_key
        assert CheckpointTranslator.convert_checkpoint_key(
            checkpoint_key, mapping, to_runtime=True
        ) == runtime_key

    assert CheckpointTranslator.convert_checkpoint_key(
        "model.vision_tokenizer.encoder.stages.1.layers.0.resnet.norm1.weight", mapping
    ) == "model.vision_tokenizer.encoder.down.1.block.0.norm1.weight"
    assert CheckpointTranslator.convert_checkpoint_key(
        "model.vision_tokenizer.encoder.stages.1.layers.0.self_attn.q.weight", mapping
    ) == "model.vision_tokenizer.encoder.down.1.attn.0.q.weight"
    assert CheckpointTranslator.convert_checkpoint_key(
        "model.vision_tokenizer.encoder.stages.0.downsample.conv.weight", mapping
    ) == "model.vision_tokenizer.encoder.down.0.downsample.conv.weight"


@pytest.fixture
def tiny_apertus1p5_checkpoint(tmp_path, monkeypatch):
    """A random tiny Apertus 1.5 checkpoint that follows the released key layout.

    `save` writes the port's runtime names, so the vision tokenizer
    encoder tensors are renamed to the EMU3.5/U-ViT layout the released
    `swiss-ai/Apertus-v1.5-8B` checkpoint uses.
    """

    # The released processor files are not available for a random tiny model
    # and the quantization below never builds the multimodal calibration set.
    monkeypatch.setattr(Apertus1p5QModel, "require_load_processor", False)

    native = tmp_path / "native"
    torch.manual_seed(6073)
    Apertus1p5ForConditionalGeneration(_tiny_apertus1p5_config()).eval().save(native)
    checkpoint = native / "model.safetensors"
    save_file(
        {
            _released_vision_encoder_key(name): tensor
            for name, tensor in load_file(str(checkpoint)).items()
        },
        str(checkpoint),
    )
    TokenizersBackend(
        tokenizer_object=Tokenizer(
            WordLevel({f"tok{i}": i for i in range(64)}, unk_token="tok0")
        ),
        pad_token="tok0",
        bos_token="tok1",
        eos_token="tok2",
        unk_token="tok0",
    ).save(native)
    return native


def _released_vision_encoder_key(name: str) -> str:
    """Map a runtime vision-encoder key to the released `down/block` layout."""

    patterns = (
        (
            r"model\.vision_tokenizer\.encoder\.stages\.(\d+)\.layers\.(\d+)\.resnet\.(.+)",
            r"model.vision_tokenizer.encoder.down.\1.block.\2.\3",
        ),
        (
            r"model\.vision_tokenizer\.encoder\.stages\.(\d+)\.layers\.(\d+)\.attention\.(.+)",
            r"model.vision_tokenizer.encoder.down.\1.attn.\2.\3",
        ),
        (
            r"model\.vision_tokenizer\.encoder\.stages\.(\d+)\.downsample\.(.+)",
            r"model.vision_tokenizer.encoder.down.\1.downsample.\2",
        ),
    )
    for pattern, replacement in patterns:
        match = pcre.fullmatch(pattern, name)
        if match is not None:
            return match.expand(replacement)
    return name


def test_apertus_v15_lazy_load_materializes_the_vision_encoder(tiny_apertus1p5_checkpoint):
    """The offloaded shell must hand both tokenizers real tensors, not `meta`.

    On the unfixed definition every `encoder.stages.*` tensor stayed on `meta`
    because its checkpoint key did not resolve; the first `resnet.norm1` then
    raised ``Tensor on device meta is not on the expected device`` and the
    post-quantization offload failed on the same tensors. The audio tokenizer's
    init-only `WavTokenizerConv1d` buffers had the same symptom once the vision
    tower was fixed, so the same test also pins them.
    """

    quantize_config = QuantizeConfig(
        bits=4,
        group_size=32,
        desc_act=False,
        lm_head=False,
        placement=PlacementConfig(device="cpu"),
        offload=OffloadConfig(enabled=True),
    )
    model = GPTQModel.load(
        str(tiny_apertus1p5_checkpoint),
        quantization=quantize_config,
        backend=BACKEND.TORCH,
    )
    vision_tokenizer = model.model.model.vision_tokenizer
    audio_tokenizer = model.model.model.audio_tokenizer

    model.pre_quantize_generate_hook_start()
    try:
        meta_names = [
            name for name, parameter in vision_tokenizer.named_parameters() if parameter.is_meta
        ]
        assert meta_names == [], f"vision tokenizer parameters left on meta: {meta_names[:4]}"
        assert all(
            parameter.device.type == "cpu"
            for parameter in vision_tokenizer.parameters()
        )
        assert not [
            name
            for name, tensor in audio_tokenizer.named_parameters()
            if tensor.is_meta
        ]
        assert not [
            name for name, tensor in audio_tokenizer.named_buffers() if tensor.is_meta
        ]

        with torch.no_grad():
            image_tokens = vision_tokenizer.encode(torch.zeros(1, 3, 64, 64)).image_tokens
        assert image_tokens.shape == (1, 32, 32)
    finally:
        model.pre_quantize_generate_hook_end()

    # The post-quantization finalizer restores every disk-offloaded module from
    # the checkpoint; this is where the real test used to raise
    # "modules remain on the meta device after quantization".
    materialize_remaining_meta_modules(model, device=torch.device("cpu"))
    for tokenizer in (vision_tokenizer, audio_tokenizer):
        assert not [
            name for name, tensor in tokenizer.named_parameters() if tensor.is_meta
        ]
        assert not [
            name for name, tensor in tokenizer.named_buffers() if tensor.is_meta
        ]
