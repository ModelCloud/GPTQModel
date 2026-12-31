# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
import hashlib
import json

import pytest
import torch
from safetensors.torch import save_file
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import PI0ImageProcessor, PreTrainedTokenizerFast
from transformers import PI05Config as ReferenceConfig
from transformers import PI05ForConditionalGeneration as ReferenceModel
from transformers import PI05Processor as ReferenceProcessor

from gptqmodel.models.ports.pi05 import PI05Config, PI05ForConditionalGeneration, PI05Processor
from gptqmodel.models.ports.pi05.processing_pi05 import PI05ImageProcessor
from gptqmodel.models.ports.runtime import TokenizersBackend
from gptqmodel_torch.checkpoint_keys import canonicalize_checkpoint_key


def tiny_config():
    text = {
        "model_type": "gemma",
        "vocab_size": 32,
        "hidden_size": 16,
        "intermediate_size": 24,
        "num_hidden_layers": 2,
        "num_attention_heads": 2,
        "num_key_value_heads": 1,
        "head_dim": 8,
    }
    vision = {
        "model_type": "siglip_vision_model",
        "hidden_size": 12,
        "intermediate_size": 18,
        "num_hidden_layers": 1,
        "num_attention_heads": 3,
        "image_size": 8,
        "patch_size": 4,
        "vision_use_head": False,
    }
    return {
        "vlm_config": {
            "vision_config": vision,
            "text_config": text,
            "hidden_size": 16,
            "projection_dim": 16,
            "image_token_index": 32,
        },
        "dit_config": {**text, "hidden_size": 12},
        "chunk_size": 3,
        "max_action_dim": 4,
    }


@pytest.mark.parametrize("implementation", ["sdpa", "eager"])
@pytest.mark.parametrize("masked", [True, False])
def test_action_velocity_loss_and_euler_trajectory(implementation, masked):
    torch.manual_seed(123)
    setup = {**tiny_config(), "attn_implementation": implementation}
    oracle = ReferenceModel(ReferenceConfig(**setup)).eval()
    local = PI05ForConditionalGeneration(PI05Config(**setup)).eval()
    with torch.no_grad():
        # Adaptive residual gates start at zero. Exercise the learned cross-modal path.
        for parameter in oracle.parameters():
            parameter.uniform_(-0.25, 0.25)
    local.load_state_dict(
        {canonicalize_checkpoint_key(key): value for key, value in oracle.state_dict().items()},
        strict=True,
    )
    ids = torch.tensor([[32] * 4 + [2, 20] + [0] * 4, [32] * 8 + [2, 9]])
    camera_mask = torch.tensor([[False, True], [True, True]])
    inputs = {
        "input_ids": ids,
        "pixel_values": torch.randn(2, 2, 3, 8, 8),
        "pixel_attention_mask": camera_mask,
        "noise": torch.randn(2, 3, 4),
    }
    if masked:
        inputs["attention_mask"] = ids.ne(0)
    actions = torch.randn_like(inputs["noise"])
    timestep = torch.tensor([0.125, 0.72])
    with torch.no_grad():
        actual = local(**inputs, actions=actions, timestep=timestep)
        expected = oracle(**inputs, actions=actions, timestep=timestep)
        assert actual.logits.shape == (2, 3, 4)
        torch.testing.assert_close(actual.logits, expected.logits, atol=8e-7, rtol=1e-5)
        torch.testing.assert_close(actual.loss, expected.loss)
        for left, right in zip(actual.cache.layers, expected.cache.layers, strict=True):
            torch.testing.assert_close(left.keys, right.keys)
            torch.testing.assert_close(left.values, right.values)
        torch.testing.assert_close(
            local.sample_actions(**inputs, num_steps=3),
            oracle.sample_actions(**inputs, num_steps=3),
            atol=8e-7,
            rtol=1e-5,
        )


def release_key(key):
    if key == "model.vlm.language_model.token_embedding.weight":
        return "paligemma_with_expert.paligemma.lm_head.weight"
    return (
        key.removeprefix("embed_action_time.")
        .replace("model.vlm.", "paligemma_with_expert.paligemma.model.")
        .replace("vision_tower.", "vision_tower.vision_model.")
        .replace("model.dit.", "paligemma_with_expert.gemma_expert.model.")
    )


@pytest.mark.parametrize("wrapped", [False, True])
def test_lerobot_checkpoint_and_native_resave(tmp_path, wrapped):
    model = PI05ForConditionalGeneration(PI05Config(**tiny_config())).eval()
    model.config.save(tmp_path)
    config_file = tmp_path / "config.json"
    cfg = json.loads(config_file.read_text())
    cfg["auto_map"] = {"AutoModel": "malicious.Model"}
    config_file.write_text(json.dumps(cfg))
    weights = {("model." if wrapped else "") + release_key(key): value for key, value in model.state_dict().items()}
    save_file(weights, tmp_path / "model.safetensors")
    loaded = PI05ForConditionalGeneration.load(tmp_path)
    folder = tmp_path / "native"
    loaded.save(folder)
    native = PI05ForConditionalGeneration.load(folder)
    for key, tensor in native.state_dict().items():
        torch.testing.assert_close(tensor, model.state_dict()[key], atol=0, rtol=0)


def test_base_policy_meta_inventory_matches_published_checkpoint():
    # lerobot/pi05_base@22c30e5b34f9e7ab738b1b34fc2fc5ecfe2d28f0
    # Model tensor names and shapes from its safetensors header, expressed in local names.
    # The release also stores a vocabulary head for the action expert; flow inference never reads it.
    with torch.device("meta"):
        policy = PI05ForConditionalGeneration(PI05Config())
    actual = {key: list(tensor.shape) for key, tensor in policy.state_dict().items()}
    assert len(actual) == 811
    payload = json.dumps(actual, sort_keys=True, separators=(",", ":")).encode()
    assert hashlib.sha256(payload).hexdigest() == "96deac9eb78440fcb2a548a4ebffec41a71b99c60185508d0cf8558a4c6d03ce"


def test_processor_camera_padding_state_bins_action_scaling_and_reload(tmp_path):
    vocab = {
        word: i
        for i, word in enumerate(
            [
                "<pad>",
                "<bos>",
                "<unk>",
                "<image>",
                "Task",
                "State",
                "Action",
                ":",
                ";",
                ",",
                "close",
                "gripper",
                "-1",
                "0",
                "128",
                "192",
                "255",
            ]
        )
    }
    source = Tokenizer(models.WordLevel(vocab, unk_token="<unk>"))
    source.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=source,
        pad_token="<pad>",
        bos_token="<bos>",
        unk_token="<unk>",
        additional_special_tokens=["<image>"],
    )
    image_options = {
        "image_seq_length": 4,
        "size": {"max_height": 8, "max_width": 8},
        "pad_size": {"height": 8, "width": 8},
    }
    stats = {
        "state_q01": [-1.0, -1.0],
        "state_q99": [1.0, 1.0],
        "actions_mean": [1.0, 2.0],
        "actions_std": [2.0, 3.0],
        "max_state_dim": 4,
        "chunk_size": 3,
    }
    reference = ReferenceProcessor(PI0ImageProcessor(**image_options), tokenizer, **stats)
    tokenizer.save_pretrained(tmp_path)
    local = PI05Processor(PI05ImageProcessor(**image_options), TokenizersBackend.load(src=tmp_path), **stats)
    image = torch.arange(3 * 6 * 4, dtype=torch.uint8).reshape(3, 6, 4)
    inputs = {
        "images": [[image], [image.transpose(1, 2), 255 - image]],
        "text": ["close_gripper", "close gripper"],
        "state": [[0.0, 0.5], [-1.0, 1.0]],
        "actions": torch.rand(2, 3, 2),
        "return_tensors": "pt",
    }
    expected = reference(**inputs)
    local.save(tmp_path)
    for processor in [local, PI05Processor.load(tmp_path)]:
        actual = processor(**inputs)
        for key, value in expected.items():
            torch.testing.assert_close(actual[key], value, rtol=0, atol=0)


def test_base_and_action_factories_accept_instantiated_subconfigs(tmp_path):
    from transformers import PI05Model as ReferenceBase

    from gptqmodel.models.ports.native.auto import NativeForImageTextToText, NativeModel
    from gptqmodel.models.ports.pi05 import PI05Model

    reference_config = ReferenceConfig(**tiny_config())
    config = PI05Config(
        vlm_config=reference_config.vlm_config, dit_config=reference_config.dit_config, max_action_dim=4, chunk_size=3
    )
    assert type(config.vlm_config).__module__.startswith("gptqmodel.")
    assert type(config.vlm_config.text_config).__module__.startswith("gptqmodel.")
    assert type(config.dit_config).__module__.startswith("gptqmodel.")
    assert config.dit_config.vocab_size == reference_config.dit_config.vocab_size
    base = NativeModel.build(config).eval()
    assert type(base) is PI05Model
    oracle = ReferenceBase(reference_config).eval()
    base.load_state_dict(
        {canonicalize_checkpoint_key(key): value for key, value in oracle.state_dict().items()},
        strict=True,
    )
    with torch.no_grad():
        kwargs = {
            "input_ids": torch.tensor([[4, 7]]),
            "pixel_values": torch.randn(1, 1, 3, 8, 8),
            "pixel_attention_mask": torch.ones(1, 1, dtype=torch.bool),
            "action_embeds": torch.randn(1, 3, 12),
            "timestep_embeds": torch.randn(1, 12),
        }
        torch.testing.assert_close(base(**kwargs).last_hidden_state, oracle(**kwargs).last_hidden_state)
    base.save(tmp_path / "base")
    assert isinstance(NativeModel.load(tmp_path / "base"), PI05Model)
    action = NativeForImageTextToText.build(config)
    action.save(tmp_path / "policy")
    assert isinstance(NativeForImageTextToText.load(tmp_path / "policy"), PI05ForConditionalGeneration)


def test_pi05_config_preserves_owned_subconfigs_and_converts_transformers_nested_configs():
    import subprocess
    import sys

    from gptqmodel.models.ports.configuration import ModelingConfig
    from gptqmodel.models.ports.native.gemma.configuration_gemma import GemmaConfig
    from gptqmodel.models.ports.pi05.configuration_pi05 import PI05VisionLanguageConfig

    reference = ReferenceConfig(**tiny_config())
    vlm = PI05VisionLanguageConfig(
        text_config=reference.vlm_config.text_config,
        vision_config=reference.vlm_config.vision_config,
        image_token_id=reference.vlm_config.image_token_index,
        projection_dim=reference.vlm_config.projection_dim,
        hidden_size=reference.vlm_config.hidden_size,
        vocab_size=reference.vlm_config.vocab_size,
    )
    assert type(vlm.text_config).__module__.startswith("gptqmodel.")
    assert type(vlm.vision_config).__module__.startswith("gptqmodel.")
    assert vlm.image_token_id == reference.vlm_config.image_token_index

    dit = GemmaConfig(**reference.dit_config.to_dict())
    owned = PI05Config(
        vlm_config=vlm,
        dit_config=dit,
        max_action_dim=4,
        chunk_size=3,
        attn_implementation="eager",
    )
    assert owned.vlm_config is vlm
    assert owned.dit_config is dit
    assert owned.vlm_config._attn_implementation == "eager"
    assert owned.dit_config._attn_implementation == "eager"

    class _ParentWithDefaults(ModelingConfig):
        model_type = "dummy_parent"
        sub_configs_defaults = {"child": GemmaConfig}

        def __init__(self, child=None, **kwargs):
            self.child = GemmaConfig(**child) if isinstance(child, dict) else child
            super().__init__(**kwargs)
            self.derived_vocab = self.child.vocab_size

    direct = _ParentWithDefaults(child=reference.dit_config)
    assert type(direct.child) is GemmaConfig
    assert direct.derived_vocab == reference.dit_config.vocab_size

    overridden = _ParentWithDefaults.from_dict(
        {"child": reference.dit_config},
        child={"vocab_size": 99},
    )
    assert type(overridden.child) is GemmaConfig
    assert overridden.child.vocab_size == 99
    assert overridden.derived_vocab == 99

    subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys, transformers; "
                "from gptqmodel.models.ports.configuration import _is_external_pretrained_config; "
                "assert not _is_external_pretrained_config({'a': 1}); "
                "assert 'transformers.configuration_utils' not in sys.modules"
            ),
        ],
        check=True,
    )


def test_sparse_and_default_subconfigs_reproduce_published_dimensions():
    for kwargs in (
        {},
        {"vlm_config": {}},
        {
            "vlm_config": {
                "image_token_id": 123,
                "text_config": {"vocab_size": 256},
                "vision_config": {"image_size": 32, "patch_size": 4},
            },
            "dit_config": {},
        },
    ):
        ref, local = ReferenceConfig(**kwargs), PI05Config(**kwargs)
        assert ref.vlm_config.image_token_id == local.vlm_config.image_token_id
        assert ref.vlm_config.vision_config.intermediate_size == local.vlm_config.vision_config.intermediate_size
        assert ref.vlm_config.vision_config.vision_use_head == local.vlm_config.vision_config.vision_use_head
        assert ref.vlm_config.text_config.num_image_tokens == local.vlm_config.text_config.num_image_tokens
        assert ref.dit_config.vocab_size == local.dit_config.vocab_size


def test_lerobot_processor_external_tokenizer_and_explicit_override(tmp_path):
    # lerobot/pi05_base's release stores a preprocessing recipe rather than a processor_config.json.
    policy = tmp_path / "policy"
    folder = policy / "robot"
    folder.mkdir(parents=True)
    (folder / "config.json").write_text(
        json.dumps(
            {
                "type": "pi05",
                "image_resolution": [224, 224],
                "max_state_dim": 12,
                "chunk_size": 20,
            }
        )
    )
    recipe = folder / "policy_preprocessor.json"

    def write_recipe(source):
        recipe.write_text(
            json.dumps(
                {
                    "steps": [
                        {
                            "registry_name": "tokenizer_processor",
                            "config": {"tokenizer_name": source, "max_length": 200},
                        },
                    ]
                }
            )
        )

    write_recipe("google/paligemma-3b-pt-224")
    repo_revision = "35e4f46485b4d07967e7e9935bc3786aad50687c"
    cache = tmp_path / "cache"
    selector = {"auth": "fixture-credential", "subfolder": "robot", "cache_dir": cache, "local_files_only": True}
    with pytest.raises(OSError, match="google/paligemma-3b-pt-224.*tokenizer="):
        PI05Processor.load(policy, **selector)
    source = Tokenizer(models.WordLevel({"<bos>": 0, "<unk>": 1}, unk_token="<unk>"))
    tokenizer = TokenizersBackend(tokenizer_object=source, bos_token="<bos>", unk_token="<unk>")
    # Simulate an authorized snapshot available in an isolated Hub cache. No network or auth needed.
    snapshot = cache / "models--google--paligemma-3b-pt-224" / "snapshots" / repo_revision
    tokenizer.save(dst=snapshot)
    from gptqmodel import Processor

    loaded = Processor.load(src=policy, **selector)
    assert (loaded.max_state_dim, loaded.chunk_size, loaded.image_seq_length) == (12, 20, 256)
    for processor in (loaded, PI05Processor.load(policy, tokenizer=tokenizer, **selector)):
        assert processor.image_token_id != processor.tokenizer.unk_token_id
        assert processor.tokenizer.convert_tokens_to_ids("<seg127>") != processor.tokenizer.unk_token_id
    write_recipe("example/untrusted")
    with pytest.raises(ValueError, match="Pass tokenizer="):
        PI05Processor.load(policy, **selector)
    assert PI05Processor.load(policy, tokenizer=tokenizer, **selector).tokenizer is tokenizer
    tokenizer.save(dst=folder)
    assert PI05Processor.load(policy, **selector).image_token_id == tokenizer.convert_tokens_to_ids(
        "<image>"
    )


def test_loaded_adaptive_norm_weights_survive_post_init(tmp_path):
    model = PI05ForConditionalGeneration(PI05Config(**tiny_config()))
    weight_sentinel = 0.123
    bias_sentinel = -0.456
    with torch.no_grad():
        for layer in model.model.dit.layers:
            for norm in (layer.input_layernorm, layer.post_attn_layernorm):
                norm.dense.weight.fill_(weight_sentinel)
                norm.dense.bias.fill_(bias_sentinel)

    model.save(tmp_path)
    loaded = PI05ForConditionalGeneration.load(tmp_path)

    for layer in loaded.model.dit.layers:
        for norm in (layer.input_layernorm, layer.post_attn_layernorm):
            torch.testing.assert_close(norm.dense.weight, torch.full_like(norm.dense.weight, weight_sentinel))
            torch.testing.assert_close(norm.dense.bias, torch.full_like(norm.dense.bias, bias_sentinel))


def test_attn_implementation_propagates_to_subconfigs_and_models():
    from gptqmodel.models.ports.pi05.modeling_pi05 import PI05Model

    for implementation in ("eager", "sdpa"):
        config = PI05Config(**{**tiny_config(), "attn_implementation": implementation})
        assert config.vlm_config._attn_implementation == implementation
        assert config.vlm_config.text_config._attn_implementation == implementation
        assert config.vlm_config.vision_config._attn_implementation == implementation
        assert config.dit_config._attn_implementation == implementation
        model = PI05Model(config)
        assert model.vlm.vision_tower.config._attn_implementation == implementation
        assert model.vlm.language_model.config._attn_implementation == implementation
        assert model.config.dit_config._attn_implementation == implementation


@pytest.mark.parametrize(
    "dtype",
    [
        torch.float32,
        pytest.param(torch.float16, marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")),
        pytest.param(torch.bfloat16, marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")),
    ],
)
def test_adaptive_norm_matches_reference(dtype):
    from types import SimpleNamespace

    from transformers.models.pi05.modeling_pi05 import PI05AdaptiveRMSNorm as ReferenceNorm

    from gptqmodel.models.ports.pi05.modeling_pi05 import PI05AdaptiveNorm

    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(21)
    reference = ReferenceNorm(16, 1e-6).to(device)
    local = PI05AdaptiveNorm(SimpleNamespace(hidden_size=16, rms_norm_eps=1e-6)).to(device)
    local.load_state_dict(reference.state_dict(), strict=True)
    reference = reference.to(dtype)
    local = local.to(dtype)
    hidden = (torch.randn(2, 5, 16, device=device) * 2).to(dtype)
    condition = (torch.randn(2, 16, device=device) * 2).to(dtype)
    with torch.no_grad():
        expected_output, expected_gate = reference(hidden, condition)
        actual_output, actual_gate = local(hidden, condition)
    assert actual_output.dtype == expected_output.dtype == dtype
    assert actual_gate.dtype == expected_gate.dtype == dtype
    torch.testing.assert_close(actual_output, expected_output, atol=0, rtol=0)
    torch.testing.assert_close(actual_gate, expected_gate, atol=0, rtol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA autocast required")
def test_adaptive_norm_matches_reference_under_autocast():
    from types import SimpleNamespace

    from transformers.models.pi05.modeling_pi05 import PI05AdaptiveRMSNorm as ReferenceNorm

    from gptqmodel.models.ports.pi05.modeling_pi05 import PI05AdaptiveNorm

    torch.manual_seed(22)
    reference = ReferenceNorm(16, 1e-6).cuda()
    local = PI05AdaptiveNorm(SimpleNamespace(hidden_size=16, rms_norm_eps=1e-6)).cuda()
    local.load_state_dict(reference.state_dict(), strict=True)
    hidden = torch.randn(2, 5, 16, device="cuda") * 2
    condition = torch.randn(2, 16, device="cuda") * 2
    with torch.autocast("cuda", dtype=torch.bfloat16), torch.no_grad():
        expected_output, expected_gate = reference(hidden, condition)
        actual_output, actual_gate = local(hidden, condition)
    torch.testing.assert_close(actual_output, expected_output, atol=0, rtol=0)
    torch.testing.assert_close(actual_gate, expected_gate, atol=0, rtol=0)


@pytest.mark.parametrize(
    "dtype",
    [
        torch.float32,
        pytest.param(torch.float16, marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")),
        pytest.param(torch.bfloat16, marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")),
    ],
)
def test_action_time_embedding_matches_reference(dtype):
    from types import SimpleNamespace

    from transformers.models.pi05.modeling_pi05 import PI05ActionTimeEmbedding as ReferenceEmbedding

    from gptqmodel.models.ports.pi05.modeling_pi05 import PI05ActionTimeEmbedding

    device = "cuda" if torch.cuda.is_available() else "cpu"
    config = SimpleNamespace(
        min_period=0.1, max_period=10.0, max_action_dim=4, dit_config=SimpleNamespace(hidden_size=32)
    )
    torch.manual_seed(23)
    reference = ReferenceEmbedding(config).to(device)
    local = PI05ActionTimeEmbedding(config).to(device)
    local.load_state_dict(reference.state_dict(), strict=True)
    reference = reference.to(dtype)
    local = local.to(dtype)
    assert local.sinusoid_freq.dtype == dtype
    assert "sinusoid_freq" not in local.state_dict()
    noise = (torch.randn(2, 4, device=device) * 2).to(dtype)
    timestep = torch.tensor([0.125, 0.72], device=device, dtype=dtype)
    with torch.no_grad():
        expected_action, expected_time = reference(noise, timestep)
        actual_action, actual_time = local(noise, timestep)
    assert actual_action.dtype == expected_action.dtype == dtype
    assert actual_time.dtype == expected_time.dtype == dtype
    torch.testing.assert_close(actual_action, expected_action, atol=0, rtol=0)
    torch.testing.assert_close(actual_time, expected_time, atol=0, rtol=0)


@pytest.mark.parametrize("implementation", ["eager", "sdpa"])
@pytest.mark.parametrize(
    "dtype",
    [
        pytest.param(torch.float16, marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")),
        pytest.param(torch.bfloat16, marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")),
    ],
)
def test_half_precision_forward_and_sampling_match_reference(implementation, dtype):
    torch.manual_seed(124)
    setup = {**tiny_config(), "attn_implementation": implementation}
    reference = ReferenceModel(ReferenceConfig(**setup)).eval()
    local = PI05ForConditionalGeneration(PI05Config(**setup)).eval()
    with torch.no_grad():
        for parameter in reference.parameters():
            parameter.uniform_(-0.25, 0.25)
    local.load_state_dict(
        {canonicalize_checkpoint_key(key): value for key, value in reference.state_dict().items()},
        strict=True,
    )
    reference = reference.to("cuda", dtype=dtype)
    local = local.to("cuda", dtype=dtype)
    ids = torch.tensor([[32] * 4 + [2, 20] + [0] * 4, [32] * 8 + [2, 9]], device="cuda")
    camera_mask = torch.tensor([[False, True], [True, True]], device="cuda")
    inputs = {
        "input_ids": ids,
        "pixel_values": torch.randn(2, 2, 3, 8, 8, device="cuda", dtype=dtype),
        "pixel_attention_mask": camera_mask,
        "noise": torch.randn(2, 3, 4, device="cuda", dtype=dtype),
    }
    actions = torch.randn(2, 3, 4, device="cuda", dtype=dtype)
    timestep = torch.tensor([0.125, 0.72], device="cuda", dtype=dtype)
    with torch.no_grad():
        expected = reference(**inputs, actions=actions, timestep=timestep)
        actual = local(**inputs, actions=actions, timestep=timestep)
        expected_sample = reference.sample_actions(**inputs, num_steps=3)
        actual_sample = local.sample_actions(**inputs, num_steps=3)
    assert actual.logits.dtype == expected.logits.dtype == dtype
    assert actual.loss.dtype == expected.loss.dtype == dtype
    torch.testing.assert_close(actual.logits, expected.logits, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(actual.loss, expected.loss, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(actual_sample, expected_sample, atol=1e-5, rtol=1e-5)
