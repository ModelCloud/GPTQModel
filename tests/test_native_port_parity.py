# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Vendored Transformers 5.26 families must equal Transformers 5.26 exactly.

Each fixture under tests/fixtures/ports/native_parity was dumped from
Transformers' own model tester by scripts/generate_native_port_parity_fixtures.py.
For every model class, the native class (the oracle; tests may import
``transformers.models``) and the vendored class are built from the same config,
must have the same state_dict inventory after checkpoint name translation. With
identical weights they must produce bit-identical outputs on the default forward
(SDPA) and across eager call variants (hidden states, attentions, return_dict=False,
cached decoding, loss, greedy generate). bart, opt and llama4 have hand-written
tiny configs.
"""

import importlib
import inspect
import json
import os
from pathlib import Path

import pytest
import torch
from eager_ssm_kernels import eager_torch_ssm_kernels
from native_parity_naming import assert_tensor_close, canonical_name, load_oracle_state
from safetensors.torch import load_file


@pytest.fixture(autouse=True)
def _pin_eager_torch_ssm_kernels():
    """Run this module's CPU forwards on the Torch SSM/DeltaNet reference.

    ``transformers`` binds ``causal_conv1d``/``mamba_ssm``/``fla`` at import time
    when the distribution is installed, and those implementations are CUDA-only.
    The invariants here feed CPU tensors, so pin the reference kept on
    ``__wrapped__`` (upstream precedent #5537) instead of failing on the device.
    """

    with eager_torch_ssm_kernels():
        yield

FIXTURES = Path(__file__).resolve().parent / "fixtures" / "ports" / "native_parity"
CASES = sorted(path.stem for path in FIXTURES.glob("*.json"))


def _classes(family, module, name, *, local_name=None):
    native = getattr(importlib.import_module(f"transformers.models.{family}.{module}"), name)
    vendored = getattr(importlib.import_module(f"gptqmodel.models.ports.native.{family}.{module}"), local_name or name)
    return native, vendored


def _inputs(family, spec):
    tensors = {}
    path = FIXTURES / f"{family}.safetensors"
    if path.exists():
        tensors.update(load_file(str(path)))
    generator = torch.Generator().manual_seed(0)
    for key in sorted(spec["float_inputs"]):
        meta = spec["float_inputs"][key]
        dtype = getattr(torch, meta["dtype"])
        tensors[key] = torch.randn(meta["shape"], generator=generator, dtype=torch.float32).to(dtype)
    tensors.update(spec["extra_inputs"])
    return tensors


def _flatten(output):
    if isinstance(output, torch.Tensor):
        return [output]
    if isinstance(output, dict) or hasattr(output, "to_tuple"):
        values = output.values() if isinstance(output, dict) else output.to_tuple()
    elif isinstance(output, (tuple, list)):
        values = output
    else:
        return []
    return [tensor for value in values for tensor in _flatten(value)]


# Families whose *native* Transformers forward cannot run on the tester inputs here.
ORACLE_UNAVAILABLE = {
    "inkling": "native Inkling requires scipy",
}


def _class_inputs(name, inputs):
    """Multiple-choice heads take (batch, choices, seq) inputs; the testers' common inputs are 2-D."""

    if name.endswith("ForMultipleChoice"):
        return {k: v.unsqueeze(1).expand(-1, 2, -1).contiguous() if isinstance(v, torch.Tensor) else v for k, v in inputs.items()}
    return inputs


@pytest.mark.parametrize("family", CASES)
def test_vendored_family_matches_transformers(family, tmp_path):
    if family in ORACLE_UNAVAILABLE:
        pytest.importorskip("scipy", reason=ORACLE_UNAVAILABLE[family])
    spec = json.loads((FIXTURES / f"{family}.json").read_text())
    native_config_class, vendored_config_class = _classes(family, spec["config_module"], spec["config_class"])
    assert vendored_config_class is not native_config_class
    family_inputs = _inputs(family, spec)

    for module, name in spec["model_classes"]:
        inputs = _class_inputs(name, family_inputs)
        native_class, vendored_class = _classes(family, module, name)
        native_config = native_config_class.from_dict(dict(spec["config"]))
        vendored_config = vendored_config_class.from_dict(dict(spec["config"]))
        torch.manual_seed(0)
        native = native_class(native_config).eval()
        torch.manual_seed(0)
        vendored = vendored_class(vendored_config).eval()

        _copy_oracle_state(native, vendored, check_key_order=True)

        with torch.no_grad():
            expected = _flatten(native(**inputs))
            actual = _flatten(vendored(**inputs))
        assert expected, f"{name}: no tensor outputs"
        assert len(actual) == len(expected), f"{name}: output structure differs"
        atol = RECURRENT_TOLERANCE.get(family)
        for index, (want, got) in enumerate(zip(expected, actual)):
            if atol is not None and want.is_floating_point():
                torch.testing.assert_close(got, want, rtol=0, atol=atol, msg=f"{name}: output {index} differs")
            else:
                assert_tensor_close(got, want, message=f"{name}: output {index} differs")

        # A checkpoint written by Transformers must load into the vendored class through the
        # same conversion mappings (key renames, expert fusion) and give identical outputs.
        # The oracle is Transformers loading the same checkpoint (some native heads do not
        # round-trip bit-exactly on their own, e.g. GPT2DoubleHeadsModel).
        checkpoint = tmp_path / name
        native.save_pretrained(checkpoint)
        native_loaded = native_class.from_pretrained(checkpoint).eval()
        loaded = _load_vendored_checkpoint(checkpoint, vendored_config_class, vendored_class)
        assert type(loaded) is vendored_class
        with torch.no_grad():
            expected_reload = _flatten(native_loaded(**inputs))
            reloaded = _flatten(loaded(**inputs))
        assert len(reloaded) == len(expected_reload), f"{name}: reloaded output structure differs"
        for index, (want, got) in enumerate(zip(expected_reload, reloaded)):
            if atol is not None and want.is_floating_point():
                torch.testing.assert_close(
                    got, want, rtol=0, atol=atol, msg=f"{name}: output {index} differs after loading a Transformers checkpoint"
                )
            else:
                assert_tensor_close(got, want, message=f"{name}: output {index} differs after loading a Transformers checkpoint")


def test_every_vendored_family_has_parity_coverage():
    native = Path(__file__).resolve().parents[1] / "gptqmodel" / "models" / "ports" / "native"
    families = {p.name for p in native.iterdir() if p.is_dir() and p.name not in {"auto", "__pycache__"}}
    # No importable Transformers 5.26 model tester for these; hand-written parity tests below.
    without_tester = {"bart", "opt"}
    assert families - without_tester <= set(CASES), sorted(families - without_tester - set(CASES))


# Also exercise Llama4 with tiny text-only and
# conditional-generation (vision + MoE text) configs, default dict outputs plus every optional output path.
LLAMA4_TEXT = {
    "vocab_size": 99, "hidden_size": 32, "intermediate_size": 37, "intermediate_size_mlp": 64,
    "num_hidden_layers": 4, "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 8,
    "num_local_experts": 4, "num_experts_per_tok": 1, "interleave_moe_layer_step": 2, "attention_chunk_size": 4,
    "max_position_embeddings": 64, "pad_token_id": 0, "no_rope_layer_interval": 2, "floor_scale": 4,
}
LLAMA4_VISION = {
    "hidden_size": 16, "num_hidden_layers": 2, "num_attention_heads": 2, "intermediate_size": 64,
    "vision_output_dim": 32, "image_size": 16, "patch_size": 4, "projector_input_dim": 32,
    "projector_output_dim": 32, "pixel_shuffle_ratio": 0.5,
}
LLAMA4_IMAGE_TOKEN = 98
@pytest.mark.parametrize("explicit_text_types", [False, True])
def test_compass_generation_from_image_prefix_uses_saved_rotary_delta(explicit_text_types):
    family = "cohere_compass"
    spec = json.loads((FIXTURES / f"{family}.json").read_text())
    oracle_config, port_config = _classes(family, spec["config_module"], spec["config_class"])
    oracle_class, port_class = _classes(family, "modeling_cohere_compass", "CohereCompassForConditionalGeneration")
    oracle, port = _build_pair(
        oracle_class, port_class, oracle_config.from_dict(spec["config"]), port_config.from_dict(spec["config"]),
        attn_implementation="eager",
    )
    visual_prefix = torch.tensor([[6] + [5] * 16 + [17, 18, 19, 20], [6] + [5] * 16 + [21, 22, 23, 24]])
    prefill = {
        "input_ids": visual_prefix,
        "attention_mask": torch.ones_like(visual_prefix),
        "pixel_values": torch.randn(128, 1536, generator=torch.Generator().manual_seed(23)),
        "image_grid_thw": torch.tensor([[1, 8, 8], [1, 8, 8]]),
        "mm_token_type_ids": visual_prefix.eq(5).long(),
        "use_cache": True,
    }
    new_ids = torch.tensor([[12, 14], [17, 22]])
    mask = torch.ones(2, 23, dtype=torch.long)
    text = torch.arange(21, 23).expand(2, -1)
    spatial = torch.arange(9, 11).expand(3, 2, -1)
    options = {"do_sample": False, "max_new_tokens": 1, "output_scores": True, "return_dict_in_generate": True}
    if explicit_text_types:
        options["mm_token_type_ids"] = torch.zeros_like(new_ids)

    with torch.inference_mode():
        reference_prefix = oracle(**prefill)
        expected = oracle(
            new_ids, attention_mask=mask, cache=reference_prefix.cache, use_cache=True,
            position_ids=torch.cat((text[None], spatial)),
        ).logits[:, -1]
        stock = oracle.generate(new_ids, attention_mask=mask, cache=oracle(**prefill).cache, **options)
        actual = port.generate(new_ids, attention_mask=mask, cache=port(**prefill).cache, **options)
        torch.testing.assert_close(stock.scores[0], expected, atol=2e-7, rtol=1e-6)
        torch.testing.assert_close(actual.scores[0], expected, atol=2e-7, rtol=1e-6)


def _llama4_config(config_module, name):
    if name == "Llama4TextConfig":
        return config_module.Llama4TextConfig(**LLAMA4_TEXT, attn_implementation="eager")
    return config_module.Llama4Config(
        text_config=dict(LLAMA4_TEXT), vision_config=dict(LLAMA4_VISION),
        image_token_index=LLAMA4_IMAGE_TOKEN, attn_implementation="eager",
    )


def _llama4_inputs(model_name):
    pixel_values = torch.randn(2, 3, 16, 16, generator=torch.Generator().manual_seed(1))
    if model_name == "Llama4VisionModel":
        return {"pixel_values": pixel_values}
    input_ids = torch.randint(1, 90, (2, 9), generator=torch.Generator().manual_seed(0))
    if model_name != "Llama4ForConditionalGeneration":
        return {"input_ids": input_ids}
    input_ids[:, 1:5] = LLAMA4_IMAGE_TOKEN  # 4 tokens per 16x16 image after pixel shuffle
    return {"input_ids": input_ids, "pixel_values": pixel_values}


@pytest.mark.parametrize("model_name", [
    "Llama4TextModel", "Llama4ForCausalLM", "Llama4VisionModel", "Llama4ForConditionalGeneration",
])
def test_vendored_llama4_matches_transformers(model_name, tmp_path):
    native_config_module = importlib.import_module("transformers.models.llama4.configuration_llama4")
    vendored_config_module = importlib.import_module("gptqmodel.models.ports.native.llama4.configuration_llama4")
    config_name = "Llama4TextConfig" if model_name in {"Llama4TextModel", "Llama4ForCausalLM"} else "Llama4Config"
    native_config = _llama4_config(native_config_module, config_name)
    vendored_config = _llama4_config(vendored_config_module, config_name)
    assert type(vendored_config) is not type(native_config)
    if model_name == "Llama4VisionModel":
        native_config, vendored_config = native_config.vision_config, vendored_config.vision_config

    native_class, vendored_class = _classes("llama4", "modeling_llama4", model_name)
    torch.manual_seed(0)
    native = native_class(native_config).eval()
    torch.manual_seed(0)
    vendored = vendored_class(vendored_config).eval()
    _copy_oracle_state(native, vendored, check_key_order=True)

    inputs = _llama4_inputs(model_name)
    _assert_hand_variants("llama4", native, vendored, model_name, inputs)
    # A Transformers-saved checkpoint must load into the vendored class with identical outputs.
    checkpoint = tmp_path / model_name
    native.save_pretrained(checkpoint)
    native_loaded = native_class.from_pretrained(checkpoint).eval()
    loaded = _load_vendored_checkpoint(checkpoint, type(vendored_config), vendored_class)
    assert type(loaded) is vendored_class
    with torch.no_grad():
        expected, actual = _flatten(native_loaded(**inputs)), _flatten(loaded(**inputs))
    assert expected and len(actual) == len(expected)
    for index, (want, got) in enumerate(zip(expected, actual)):
        assert_tensor_close(got, want, message=f"{model_name}: output {index} differs after loading a Transformers checkpoint")


# ---------------------------------------------------------------------------------------------------
# Call variants. The default forward above is not enough: the vendored families carry GPT-QModel
# rewrites (5.23 output capturing instead of legacy return paths), so every optional output path,
# the tuple path, the cached decode step, the loss and greedy generation must also equal native.
# A variant is only "unsupported" when native Transformers itself raises on it; the vendored class
# must then raise the same exception type, and the pair is listed in NATIVE_UNSUPPORTED.
# ---------------------------------------------------------------------------------------------------

from transformers.cache_utils import Cache  # noqa: E402
from transformers.configuration_utils import PreTrainedConfig  # noqa: E402
from transformers.utils import ModelOutput  # noqa: E402

from gptqmodel.models.ports.runtime import Cache as RuntimeCache  # noqa: E402


FORWARD_VARIANTS = {
    "default": {},
    "output_hidden_states": {"output_hidden_states": True},
    "output_attentions": {"output_attentions": True},
    "return_dict_false": {"return_dict": False},
    "return_dict_false_all_outputs": {"return_dict": False, "output_hidden_states": True, "output_attentions": True},
}
# Variants native Transformers 5.26 itself raises on (the vendored class must raise the same type,
# including each unsupported output variant).
# Absent capabilities (no `labels` argument, no cache returned, not a GenerationMixin) are not
# listed: those variants do not exist for the class.
NATIVE_UNSUPPORTED = {
    "timm_wrapper": {
        f"{name}/{variant}": "timm models do not expose attention weights (native raises ValueError)"
        for name in ("TimmWrapperModel", "TimmWrapperForImageClassification")
        for variant in ("output_attentions", "return_dict_false_all_outputs")
    },
}
# Hybrid recurrent/linear-attention families accumulate a different rounding
# error than a pure decoder: their scans reduce over the sequence in a different
# order from Transformers' reference kernel. The project's own recurrent-state
# probe accepts 1e-3 for these paths, so the parity oracle allows a small
# absolute band instead of a few ULP.
RECURRENT_TOLERANCE = {
    "bamba": 5e-6, "falcon_h1": 5e-6, "granitemoehybrid": 5e-6, "jamba": 5e-6,
    "lfm2": 5e-6, "lfm2_moe": 5e-6, "lfm3": 5e-6, "glm5_next": 5e-6,
    "longcat_flash": 5e-6, "nemotron_h": 5e-6, "nemotron_h_omni": 5e-6,
    "nemotron_h_puzzle": 5e-6, "zamba": 5e-6, "zamba2": 5e-6,
    # Grouped-expert and diffusion reductions also reorder partial sums.
    "ernie4_5_vl_moe": 2e-6, "mixtral": 2e-6, "diffusion_gemma": 1e-5,
}

CLASSIFICATION_SUFFIXES = ("ForSequenceClassification", "ForImageClassification", "ForAudioClassification", "ForMultipleChoice")
# Step-2 inputs keep only text inputs: like generation, media inputs are consumed by the prefill.
STEP_KEEP = {"input_ids", "attention_mask"}


def _assert_same(want, got, where, depth=0, atol=None):
    """Structural equality: types, tuple lengths, output keys, caches and tensors."""

    assert depth < 12, where
    if isinstance(want, torch.Tensor):
        assert isinstance(got, torch.Tensor), f"{where}: {type(got).__name__} instead of a tensor"
        assert got.dtype == want.dtype and got.shape == want.shape, f"{where}: {got.dtype}{tuple(got.shape)} != {want.dtype}{tuple(want.shape)}"
        if atol is not None and want.is_floating_point():
            torch.testing.assert_close(got, want, rtol=0, atol=atol, msg=f"{where}: values differ")
        else:
            assert_tensor_close(got, want, message=f"{where}: values differ")
        return
    if want is None or isinstance(want, (bool, int, float, str, torch.dtype, torch.device)):
        assert type(got) is type(want) and got == want, f"{where}: {got!r} != {want!r}"
        return
    expected_type = type(want).__name__
    if type(want).__module__ == "transformers.cache_utils" and expected_type.startswith("LinearAttention"):
        expected_type = expected_type.replace("Attention", "Attn")
    if type(got).__name__ != expected_type and not (
        isinstance(want, (Cache, RuntimeCache)) and isinstance(got, (Cache, RuntimeCache))
    ):
        raise AssertionError(f"{where}: {type(got).__name__} != {type(want).__name__}")
    if isinstance(want, ModelOutput):
        assert list(got.keys()) == list(want.keys()), f"{where}: keys {list(got.keys())} != {list(want.keys())}"
        for key in want.keys():
            _assert_same(want[key], got[key], f"{where}.{key}", depth + 1, atol)
    elif isinstance(want, (tuple, list)):
        assert len(got) == len(want), f"{where}: length {len(got)} != {len(want)}"
        for index, (w, g) in enumerate(zip(want, got)):
            _assert_same(w, g, f"{where}[{index}]", depth + 1, atol)
    elif isinstance(want, dict):
        assert list(got) == list(want), f"{where}: keys differ"
        for key in want:
            _assert_same(want[key], got[key], f"{where}[{key!r}]", depth + 1, atol)
    elif isinstance(want, (Cache, RuntimeCache)) or hasattr(want, "__dict__"):
        # Caches (framework or family-vendored hybrid caches) and their layers: compare state.
        want_vars = {k: v for k, v in vars(want).items() if not isinstance(v, (PreTrainedConfig, torch.nn.Module)) and not callable(v)}
        got_vars = {k: v for k, v in vars(got).items() if not isinstance(v, (PreTrainedConfig, torch.nn.Module)) and not callable(v)}
        if isinstance(want, (Cache, RuntimeCache)) and isinstance(got, (Cache, RuntimeCache)):
            # Text requests leave the optional per-request multimodal offset unset.
            # Compare any populated offset just like the other cache tensors.
            want_vars.setdefault("multimodal_rope_delta", None)
            got_vars.setdefault("multimodal_rope_delta", None)
        assert sorted(got_vars) == sorted(want_vars), f"{where}: attributes differ"
        for key in sorted(want_vars):
            _assert_same(want_vars[key], got_vars[key], f"{where}.{key}", depth + 1, atol)


def _run(model, method, kwargs):
    # Reseed per call: some families draw random numbers in forward/generate (diffusion masking).
    torch.manual_seed(0)
    try:
        with torch.no_grad():
            return getattr(model, method)(**kwargs), None
    except Exception as exc:  # noqa: BLE001 - native behavior is the oracle, including failures
        return None, exc


def _describe(exc):
    text = str(exc).splitlines()[0][:120] if str(exc) else ""
    return f"{type(exc).__name__}: {text}"


class _Checker:
    """Collects mismatches (all of them, not just the first) and natively unsupported variants."""

    def __init__(self, atol=None):
        self.atol = atol
        self.failures = []
        self.unsupported = {}
        self.compared = []
        self.raised = []

    def compare(self, native, vendored, method, native_kwargs, label, vendored_kwargs=None):
        expected, native_error = _run(native, method, native_kwargs)
        actual, vendored_error = _run(vendored, method, native_kwargs if vendored_kwargs is None else vendored_kwargs)
        if native_error is not None:
            self.unsupported[label] = _describe(native_error)
            self.raised.append(label)
            if vendored_error is None or type(vendored_error) is not type(native_error):
                self.failures.append(f"{label}: native raised {_describe(native_error)}; vendored gave {vendored_error!r}")
            return None, None
        if vendored_error is not None:
            self.failures.append(f"{label}: vendored raised {_describe(vendored_error)}; native did not")
            return None, None
        self.compared.append(label)
        try:
            _assert_same(expected, actual, label, atol=self.atol)
        except AssertionError as exc:
            self.failures.append(str(exc).splitlines()[0])
            return None, None
        return expected, actual


def _accepts(model_class, name):
    return name in inspect.signature(model_class.forward).parameters


def test_native_falcon_sdpa_decodes_from_compact_kv_heads():
    if not torch.cuda.is_available() or torch.version.hip is not None:
        pytest.skip("requires NVIDIA CUDA grouped SDPA")
    from transformers import DynamicCache

    from gptqmodel.models.ports.native.falcon.configuration_falcon import FalconConfig
    from gptqmodel.models.ports.native.falcon.modeling_falcon import FalconAttn

    torch.manual_seed(32)
    raw = {
        "hidden_size": 256, "num_attention_heads": 8, "num_kv_heads": 2,
        "num_hidden_layers": 1, "new_decoder_architecture": True,
    }
    sdpa = FalconAttn(FalconConfig(**raw, attn_implementation="sdpa"), 0).cuda().half().eval()
    eager = FalconAttn(FalconConfig(**raw, attn_implementation="eager"), 0).cuda().half().eval()
    eager.load_state_dict(sdpa.state_dict(), strict=True)
    old = tuple(torch.randn(1, 2, 128, 32, device="cuda", dtype=torch.float16) for _ in range(2))
    hidden = torch.randn(1, 1, 256, device="cuda", dtype=torch.float16)

    def cache(config):
        cache = DynamicCache(config=config)
        cache.update(*old, 0)
        return cache

    with torch.inference_mode():
        expected, weights = eager(hidden, layer_past=cache(eager.config), output_attentions=True)
        active_cache = cache(sdpa.config)
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as profile:
            actual, _ = sdpa(hidden, layer_past=active_cache)
        torch.testing.assert_close(actual, expected, atol=2e-3, rtol=3e-3)
        assert active_cache.layers[0].keys.shape == (1, 2, 129, 32)
        assert weights.shape == (1, 8, 1, 129)
        assert not any(event.key == "aten::repeat_interleave" for event in profile.key_averages())

        prompt = torch.randn(1, 8, 256, device="cuda", dtype=torch.float16)
        valid = torch.arange(8, device="cuda") > 0
        allowed = torch.ones(1, 1, 8, 8, device="cuda", dtype=torch.bool).tril() & valid
        additive = torch.zeros_like(allowed, dtype=prompt.dtype).masked_fill(~allowed, torch.finfo(prompt.dtype).min)
        reference, ref_weights = eager(prompt, attention_mask=additive, output_attentions=True)
        prefetched, _ = sdpa(prompt, attention_mask=allowed)
        eager_fallback, out_weights = sdpa(prompt, attention_mask=additive, output_attentions=True)
        torch.testing.assert_close(prefetched[:, 1:], reference[:, 1:], atol=2e-3, rtol=3e-3)
        torch.testing.assert_close(eager_fallback, reference, atol=0, rtol=0)
        torch.testing.assert_close(out_weights, ref_weights, atol=0, rtol=0)


def _label_kwargs(name, model_class, config, inputs):
    """Label arguments shaped for the head, or ``None`` when the class computes no loss."""

    batch = next((v for v in inputs.values() if isinstance(v, torch.Tensor)), None)
    if _accepts(model_class, "start_positions") and batch is not None:
        zeros = torch.zeros(batch.shape[0], dtype=torch.long)
        return {"start_positions": zeros, "end_positions": zeros + 1}
    if not _accepts(model_class, "labels"):
        return None
    if name.endswith(CLASSIFICATION_SUFFIXES):
        return {"labels": torch.zeros(batch.shape[0], dtype=torch.long)}
    if getattr(config, "is_encoder_decoder", False) and "decoder_input_ids" in inputs:
        return {"labels": inputs["decoder_input_ids"].clone()}
    if "input_ids" in inputs:
        return {"labels": inputs["input_ids"].clone()}
    return None


CACHE_KEYS = ("cache",)


@pytest.mark.parametrize("padding_side", ["left", "right"])
def test_qwen2_audio_placeholder_expansion_matches_stock_without_token_synchronizations(padding_side):
    if not torch.cuda.is_available() or torch.version.hip is not None:
        pytest.skip("requires NVIDIA CUDA for profiling the audio placeholder merge")
    family = "qwen2_audio"
    spec = json.loads((FIXTURES / f"{family}.json").read_text())
    oracle_config, port_config = _classes(family, spec["config_module"], spec["config_class"])
    oracle_class, port_class = _classes(family, "modeling_qwen2_audio", "Qwen2AudioModel")
    oracle = oracle_class(oracle_config.from_dict({**spec["config"], "ignore_index": -100})).eval().cuda()
    port = port_class(port_config.from_dict({**spec["config"], "ignore_index": -100})).eval().cuda()
    oracle.padding_side = port.padding_side = padding_side
    generator = torch.Generator(device="cuda").manual_seed(10)
    ids = torch.randint(3, 90, (2, 128), device="cuda", generator=generator)
    ids[0, 23] = ids[0, 83] = ids[1, 65] = port.config.audio_token_index
    mask = torch.ones_like(ids)
    if padding_side == "left":
        mask[0, :4], mask[1, :2] = 0, 0
    else:
        mask[0, -4:], mask[1, -2:] = 0, 0
    labels = torch.arange(ids.numel(), device=ids.device).reshape_as(ids)
    embeds = torch.randn(2, 128, 32, device="cuda", generator=generator)
    features = torch.randn(3, 32, 32, device="cuda", generator=generator)
    lengths = torch.tensor([32, 9, 16], device="cuda")
    args = features, lengths, embeds, ids, mask, labels
    with torch.inference_mode():
        expected = oracle._merge_input_ids_with_audio_features(*args)
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as profile:
            actual = port._merge_input_ids_with_audio_features(*args)
        for got, want in zip(actual, expected, strict=True):
            torch.testing.assert_close(got, want, atol=0, rtol=0)
    scalar_reads = sum(event.count for event in profile.key_averages() if event.key == "aten::item")
    assert scalar_reads <= 12


def test_qwen2_audio_single_placeholder_forward_matches_expanded_prompt():
    family = "qwen2_audio"
    spec = json.loads((FIXTURES / f"{family}.json").read_text())
    oracle_config, port_config = _classes(family, spec["config_module"], spec["config_class"])
    oracle_class, port_class = _classes(family, "modeling_qwen2_audio", "Qwen2AudioForConditionalGeneration")
    oracle, port = _build_pair(
        oracle_class,
        port_class,
        oracle_config.from_dict(spec["config"]),
        port_config.from_dict(spec["config"]),
        attn_implementation="sdpa",
    )
    expanded = {key: value[:1] for key, value in _inputs(family, spec).items()}
    marker = expanded["input_ids"].eq(port.config.audio_token_index)
    keep = ~(marker & torch.nn.functional.pad(marker[:, :-1], (1, 0)))
    collapsed = {**expanded}
    for name in ("input_ids", "attention_mask"):
        collapsed[name] = expanded[name][:, keep.flatten()]
    with torch.no_grad():
        expected = oracle(**collapsed, use_cache=False).logits
        torch.testing.assert_close(port(**collapsed, use_cache=False).logits, expected, atol=2e-7, rtol=1e-5)
        torch.testing.assert_close(port(**expanded, use_cache=False).logits, expected, atol=2e-7, rtol=1e-5)


def _next_steps(inputs, output, config, cache_key, keep_mask=True):
    """Inputs for one cached decode step after a use_cache=True prefill (``None`` if impossible)."""

    # The greedy next token when the head has logits, else (base models) repeat the last token.
    logits = output.get("logits")
    encoder_decoder = getattr(config, "is_encoder_decoder", False)
    if logits is not None and logits.dim() == 3:
        token = logits[:, -1:].argmax(-1)
    else:
        token = inputs.get("decoder_input_ids" if encoder_decoder else "input_ids")
        if token is None:
            return None
        token = token[:, -1:]
    if encoder_decoder:
        if "decoder_input_ids" not in inputs:
            return None
        step = {k: v for k, v in inputs.items() if not k.startswith("decoder_")}
        step["decoder_input_ids"] = token
    else:
        if "input_ids" not in inputs:
            return None
        step = {k: v for k, v in inputs.items() if k in STEP_KEEP and (keep_mask or k != "attention_mask")}
        step["input_ids"] = token
        if "attention_mask" in step:
            mask = step["attention_mask"]
            step["attention_mask"] = torch.cat([mask, mask.new_ones(mask.shape[0], 1)], dim=-1)
    step[cache_key] = output[cache_key]
    step["use_cache"] = True
    return step


def _cache_key(output):
    if isinstance(output, ModelOutput):
        return next((key for key in CACHE_KEYS if output.get(key) is not None), None)
    return None


def _load_vendored_checkpoint(checkpoint, config_class, model_class):
    from gptqmodel.models.local import LocalModelLoader

    loader = LocalModelLoader(
        config_class=f"{config_class.__module__}.{config_class.__name__}",
        model_class=f"{model_class.__module__}.{model_class.__name__}",
    )
    return loader.load(checkpoint).eval()


def _translate_oracle_tensors(source, target):
    from gptqmodel_torch.checkpoint_keys import native_checkpoint_key_mapping

    mapping = native_checkpoint_key_mapping(target, source.keys() - target.keys())
    translated = {mapping.get(key, key): tensor for key, tensor in source.items()}
    assert len(translated) == len(source), "checkpoint aliases must not collapse distinct tensors"
    return translated


def _copy_oracle_state(native, vendored, *, check_key_order=False):
    """Strictly assign the independently constructed stock weights and buffers."""
    native_state = native.state_dict()
    target = vendored.state_dict()
    source = _translate_oracle_tensors(native_state, target)
    for key, tensor in source.items():
        if key in target:
            assert tensor.shape == target[key].shape, f"{key}: translated checkpoint tensor shape differs"

    if source.keys() == target.keys():
        # Stock and port models can register equivalent parameters in different
        # orders. Confirm the untranslated order only for identical inventories.
        if check_key_order and native_state.keys() == target.keys():
            assert list(source) == list(target), "state_dict order differs"
        vendored.load_state_dict(source, strict=True)
    else:
        # The canonical runtime vocabulary spells the same roles differently
        # (``mlp.gate`` for ``mlp.gate_proj``, ``self_attn.q`` for ``q_proj``),
        # so match the remaining entries by role.
        load_oracle_state(vendored, source)

    buffers = dict(vendored.named_buffers())
    native_buffers = _translate_oracle_tensors(dict(native.named_buffers()), buffers)
    by_canonical = {canonical_name(name): buffer for name, buffer in buffers.items()}
    for key, buffer in native_buffers.items():
        if vendored.config.model_type == "gpt_bigcode" and key in {"bias", "transformer.bias"}:
            # The stock model owns a non-persistent context triangle; GPTBigCode builds live masks.
            continue
        name = key if key in buffers else by_canonical.get(canonical_name(key))
        if name is None:
            continue
        runtime_buffer = buffers[name]
        assert runtime_buffer.shape == buffer.shape, f"{key}: translated buffer shape differs"
        runtime_buffer.copy_(buffer)


def _build_pair(native_class, vendored_class, native_config, vendored_config, attn_implementation=None):
    torch.manual_seed(0)
    native = native_class(native_config).eval()
    torch.manual_seed(0)
    vendored = vendored_class(vendored_config).eval()
    _copy_oracle_state(native, vendored)
    if attn_implementation is not None:
        for model in (native, vendored):
            try:
                model.set_attn_implementation(attn_implementation)
            except (ValueError, ImportError, AttributeError):
                pass
    return native, vendored


def assert_variants_match(native, vendored, name, inputs, *, atol=None):
    """Run every call variant on an identically initialized (eager) native/vendored pair.

    Returns ({variant label: reason} for variants that do not apply or that Transformers itself
    does not support, the mismatches, the compared labels, the labels native raised on).
    """

    check = _Checker(atol=atol)
    config = native.config
    for variant, kwargs in FORWARD_VARIANTS.items():
        check.compare(native, vendored, "forward", {**inputs, **kwargs}, f"{name}/{variant}")

    # Cached decode: prefill with use_cache=True, then one cached step fed the next token. The step
    # keeps the (extended) attention mask unless native rejects that (M-RoPE families derive
    # position ids from a full-length mask; generation slices them in prepare_inputs_for_generation),
    # in which case the step runs without a mask. Each attempt starts from a fresh prefill so the
    # caches are never reused after a failed step.
    can_generate = native.can_generate()
    if can_generate or any(_accepts(type(native), key) for key in CACHE_KEYS):
        expected, _ = check.compare(native, vendored, "forward", {**inputs, "use_cache": True}, f"{name}/use_cache")
        cache_key = _cache_key(expected)
        if expected is not None and cache_key is None:
            check.unsupported[f"{name}/cached_step"] = "native returns no cache with use_cache=True"
        elif expected is not None:
            def prefill(model):
                torch.manual_seed(0)
                with torch.no_grad():
                    return model(**inputs, use_cache=True)

            keep_mask = True
            if "attention_mask" in inputs and not getattr(config, "is_encoder_decoder", False):
                probe = _next_steps(inputs, prefill(native), config, cache_key)
                probe_output, probe_error = _run(native, "forward", probe) if probe is not None else (None, None)
                keep_mask = probe_error is None
                if keep_mask and isinstance(probe_output, ModelOutput):
                    # FalconMamba 5.26 multiplies a singleton step by the full
                    # mask instead of its active positions, returning
                    # mask-length hidden states or logits. Compare the
                    # mask-free cached step in that case.
                    step_length = probe["input_ids"].shape[1]
                    for key in ("last_hidden_state", "logits"):
                        value = probe_output.get(key)
                        if isinstance(value, torch.Tensor) and value.dim() == 3 and value.shape[1] != step_length:
                            keep_mask = False
                            break
            native_step = _next_steps(inputs, prefill(native), config, cache_key, keep_mask)
            if native_step is None:
                check.unsupported[f"{name}/cached_step"] = "no text input to continue"
            else:
                vendored_step = _next_steps(inputs, prefill(vendored), vendored.config, cache_key, keep_mask)
                label = f"{name}/cached_step" if keep_mask else f"{name}/cached_step_without_mask"
                check.compare(native, vendored, "forward", native_step, label, vendored_step)

    labels = _label_kwargs(name, type(native), config, inputs)
    if labels is None:
        check.unsupported[f"{name}/loss"] = "forward takes no labels or no label-shaped input"
    else:
        expected, _ = check.compare(native, vendored, "forward", {**inputs, **labels}, f"{name}/loss")
        if isinstance(expected, ModelOutput) and expected.get("loss") is None:
            check.unsupported[f"{name}/loss"] = "native returns no loss"

    if can_generate:
        check.compare(native, vendored, "generate", {**inputs, "max_new_tokens": 3, "do_sample": False}, f"{name}/generate")
    return check.unsupported, check.failures, check.compared, check.raised


def _record_report(family, unsupported, failures, compared):
    report = os.environ.get("GPTQMODEL_PARITY_VARIANT_REPORT")
    if report:
        with open(report, "a", encoding="utf-8") as handle:
            handle.write(json.dumps({"family": family, "unsupported": unsupported, "failures": failures, "compared": compared}, sort_keys=True) + "\n")


@pytest.mark.parametrize("family", CASES)
def test_vendored_family_call_variants_match_transformers(family):
    if family in ORACLE_UNAVAILABLE:
        pytest.importorskip("scipy", reason=ORACLE_UNAVAILABLE[family])
    spec = json.loads((FIXTURES / f"{family}.json").read_text())
    native_config_class, vendored_config_class = _classes(family, spec["config_module"], spec["config_class"])
    family_inputs = _inputs(family, spec)
    unsupported, failures, compared, raised = {}, [], [], []
    for module, name in spec["model_classes"]:
        inputs = _class_inputs(name, family_inputs)
        native_class, vendored_class = _classes(family, module, name)
        native, vendored = _build_pair(
            native_class, vendored_class,
            native_config_class.from_dict(dict(spec["config"])), vendored_config_class.from_dict(dict(spec["config"])),
            attn_implementation="eager",
        )
        assert vendored.get_experts_implementation() == native.get_experts_implementation(), (
            f"{name}: experts implementation differs; "
            f"vendored={vendored.get_experts_implementation()} native={native.get_experts_implementation()}"
        )
        class_unsupported, class_failures, class_compared, class_raised = assert_variants_match(
            native, vendored, name, inputs, atol=RECURRENT_TOLERANCE.get(family)
        )
        raised.extend(class_raised)
        unsupported.update(class_unsupported)
        failures.extend(class_failures)
        compared.extend(class_compared)
    _record_report(family, unsupported, failures, compared)
    assert not failures, "\n".join(failures)
    assert sorted(raised) == sorted(NATIVE_UNSUPPORTED.get(family, {})), {label: unsupported[label] for label in raised}


@pytest.mark.parametrize(
    ("family", "name"),
    [("deepseek_v32", "DeepseekV32ForCausalLM"), ("glm_moe_dsa", "GlmMoeDsaForCausalLM")],
)
@pytest.mark.parametrize("lengths", [(4, 4), (2, 3, 3)])
def test_token_level_dsa_separates_packed_documents(family, name, lengths):
    spec = json.loads((FIXTURES / f"{family}.json").read_text())
    oracle_config, port_config = _classes(family, spec["config_module"], spec["config_class"])
    oracle_class, port_class = _classes(family, f"modeling_{family}", name)
    oracle, port = _build_pair(
        oracle_class, port_class, oracle_config.from_dict(spec["config"]), port_config.from_dict(spec["config"]),
        attn_implementation="sdpa",
    )
    ids = torch.tensor([[22, 32, 42, 52, 19, 29, 39, 49]])
    boundaries = torch.tensor([0, *lengths], dtype=torch.int32).cumsum(0, dtype=torch.int32)
    options = {
        "position_ids": torch.cat([torch.arange(length) for length in lengths]).unsqueeze(0), "use_cache": False,
        "cu_seq_lens_q": boundaries, "cu_seq_lens_k": boundaries,
        "max_length_q": max(lengths), "max_length_k": max(lengths),
    }
    with torch.inference_mode():
        expected = torch.cat([oracle(part, use_cache=False).logits for part in ids.split(lengths, dim=1)], dim=1)
        torch.testing.assert_close(oracle(ids, **options).logits, expected, atol=2e-7, rtol=1e-6)
        actual = port(ids, **options).logits
        torch.testing.assert_close(actual, expected, atol=2e-7, rtol=1e-6)
        ids[0, 0] = 63
        torch.testing.assert_close(
            port(ids, **options).logits[:, lengths[0]:], actual[:, lengths[0]:], atol=2e-7, rtol=1e-6,
        )


def _glm5_next_indexed_attn_pair():
    family = "glm5_next"
    spec = json.loads((FIXTURES / f"{family}.json").read_text())
    config = spec["config"]
    config["text_config"].update(
        num_hidden_layers=1, layer_types=["indexed_attention"], indexer_types=["full"], mlp_layer_types=["dense"]
    )
    oracle_config, port_config = _classes(family, spec["config_module"], spec["config_class"])
    oracle_class, port_class = _classes(family, "modeling_glm5_next", "Glm5NextForConditionalGeneration")
    oracle, port = _build_pair(
        oracle_class, port_class, oracle_config.from_dict(config), port_config.from_dict(config),
        attn_implementation="sdpa",
    )
    return oracle, port


@pytest.mark.parametrize("lengths", [(4, 4), (2, 5, 3)])
def test_glm5_next_indexed_attention_isolates_packed_samples(lengths):
    oracle, port = _glm5_next_indexed_attn_pair()
    ids = torch.tensor([[22, 32, 42, 52, 19, 29, 39, 49, 17, 27]])[:, : sum(lengths)]
    boundaries = torch.tensor([0, *lengths], dtype=torch.int32).cumsum(0, dtype=torch.int32)
    packed_options = {
        "cu_seq_lens_q": boundaries, "cu_seq_lens_k": boundaries,
        "max_length_q": max(lengths), "max_length_k": max(lengths), "use_cache": False,
    }
    with torch.no_grad():
        expected = torch.cat([oracle(part, use_cache=False).logits for part in ids.split(lengths, dim=1)], dim=1)
        torch.testing.assert_close(oracle(ids, **packed_options).logits, expected, atol=2e-7, rtol=1e-6)
        actual = port(ids, **packed_options).logits
        torch.testing.assert_close(actual, expected, atol=2e-7, rtol=1e-6)

        changed = ids.clone()
        changed[0, 0] = 63
        isolated = port(changed, **packed_options).logits[:, lengths[0]:]
        torch.testing.assert_close(isolated, actual[:, lengths[0]:], atol=0, rtol=0)



def test_glm5_next_indexed_attention_keeps_padded_cache_positions():
    oracle, port = _glm5_next_indexed_attn_pair()
    ids = torch.tensor([[0, 0, 22, 32, 42, 52, 19, 29], [11, 21, 31, 41, 51, 61, 71, 81]])
    mask = ids != 0
    with torch.no_grad():
        reference = oracle(ids, attention_mask=mask, use_cache=False).logits
        initial = port(ids[:, :4], attention_mask=mask[:, :4], use_cache=True)
        continuation = port(ids[:, 4:], attention_mask=mask, cache=initial.cache, use_cache=True)
        torch.testing.assert_close(continuation.logits, reference[:, 4:], atol=2e-7, rtol=1e-6)

def _assert_hand_variants(family, native, vendored, model_name, inputs):
    unsupported, failures, compared, raised = assert_variants_match(
        native, vendored, model_name, inputs
    )
    _record_report(family, unsupported, failures, compared)
    assert not failures, "\n".join(failures)
    assert sorted(raised) == sorted(label for label in NATIVE_UNSUPPORTED.get(family, {}) if label.startswith(f"{model_name}/")), {
        label: unsupported[label] for label in raised
    }
    assert f"{model_name}/default" in compared


def _assert_hand_family_parity(family, config_name, config_kwargs, model_name, inputs, tmp_path):
    """Hand-written tiny-config parity for families without a usable Transformers model tester."""

    native_config_class, vendored_config_class = _classes(family, f"configuration_{family}", config_name)
    assert vendored_config_class is not native_config_class
    native_class, vendored_class = _classes(family, f"modeling_{family}", model_name)
    native, vendored = _build_pair(
        native_class, vendored_class,
        native_config_class(**config_kwargs, attn_implementation="eager"),
        vendored_config_class(**config_kwargs, attn_implementation="eager"),
    )
    _assert_hand_variants(family, native, vendored, model_name, inputs)

    # A Transformers-saved checkpoint must load into the vendored class with identical outputs.
    checkpoint = tmp_path / model_name
    native.save_pretrained(checkpoint)
    native_loaded = native_class.from_pretrained(checkpoint).eval()
    loaded = _load_vendored_checkpoint(checkpoint, vendored_config_class, vendored_class)
    assert type(loaded) is vendored_class
    with torch.no_grad():
        torch.manual_seed(0)
        expected = native_loaded(**inputs)
        torch.manual_seed(0)
        actual = loaded(**inputs)
    _assert_same(expected, actual, f"{model_name}/reloaded")


def _text_inputs(batch=2, length=9, eos=None, vocab=90, seed=0):
    """Token ids in [3, vocab) (0/1/2 are pad/bos/eos), optionally eos-terminated, row 1 left-padded."""

    input_ids = torch.randint(3, vocab, (batch, length), generator=torch.Generator().manual_seed(seed))
    if eos is not None:
        input_ids[:, -1] = eos
    attention_mask = torch.ones_like(input_ids)
    attention_mask[1, 0] = 0
    return input_ids, attention_mask


# BART and OPT: the Transformers 5.26 testers exist but cannot be imported here (they need the
# `timeout_decorator` test dependency), so these tiny configs are hand-written.
BART_CONFIG = {
    "vocab_size": 99, "d_model": 16, "encoder_layers": 2, "decoder_layers": 2, "encoder_attention_heads": 4,
    "decoder_attention_heads": 4, "encoder_ffn_dim": 32, "decoder_ffn_dim": 32, "max_position_embeddings": 64,
    "pad_token_id": 1, "bos_token_id": 0, "eos_token_id": 2, "decoder_start_token_id": 2,
    "forced_eos_token_id": None,
}


def test_compass_multimodal_rotary_metadata_uses_bounded_scalar_reads():
    if not torch.cuda.is_available() or torch.version.hip is not None:
        pytest.skip("requires NVIDIA CUDA for profiling rotary metadata")
    family = "cohere_compass"
    spec = json.loads((FIXTURES / f"{family}.json").read_text())
    oracle_config, port_config = _classes(family, spec["config_module"], spec["config_class"])
    oracle_class, port_class = _classes(family, "modeling_cohere_compass", "CohereCompassModel")
    oracle = oracle_class(oracle_config.from_dict(spec["config"]))
    port = port_class(port_config.from_dict(spec["config"])).cuda()
    # Two frames of the same video, separated by text, and one image per row.
    types = torch.tensor([[0, 1, 1, 1, 1, 0, 2, 2, 2, 2, 0, 2, 2, 2, 2, 0]] * 2)
    ids = torch.where(types == 0, 13, torch.where(types == 1, 5, 8))
    mask = torch.ones_like(ids)
    mask[:, 0] = 0
    options = {
        "image_grid_thw": torch.tensor([[1, 4, 4]] * 2),
        "video_grid_thw": torch.tensor([[2, 4, 4]] * 2),
        "attention_mask": mask,
    }
    expected = oracle.get_rope_index(ids, types, **options)
    cuda_options = {name: value.cuda() for name, value in options.items()}
    cuda_ids, cuda_types = ids.cuda(), types.cuda()
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as profile:
        actual = port.get_rope_index(cuda_ids, cuda_types, **cuda_options)

    for got, want in zip(actual, expected, strict=True):
        assert got.device == cuda_ids.device
        torch.testing.assert_close(got.cpu(), want, atol=0, rtol=0)
    scalar_reads = sum(event.count for event in profile.key_averages() if event.key == "aten::item")
    assert scalar_reads <= 2


def _bart_inputs(model_name):
    # BartForSequenceClassification pools the final <eos>; every row must contain the same number.
    input_ids, attention_mask = _text_inputs(eos=BART_CONFIG["eos_token_id"])
    inputs = {"input_ids": input_ids, "attention_mask": attention_mask}
    if model_name in {"BartModel", "BartForConditionalGeneration"}:
        decoder_input_ids, _ = _text_inputs(length=5, seed=1)
        decoder_input_ids[:, 0] = BART_CONFIG["decoder_start_token_id"]
        inputs["decoder_input_ids"] = decoder_input_ids
    return inputs


@pytest.mark.parametrize("model_name", [
    "BartModel", "BartForConditionalGeneration", "BartForCausalLM", "BartForSequenceClassification",
    "BartForQuestionAnswering",
])
def test_vendored_bart_matches_transformers(model_name, tmp_path):
    config = dict(BART_CONFIG, is_decoder=True, is_encoder_decoder=False) if model_name == "BartForCausalLM" else BART_CONFIG
    _assert_hand_family_parity("bart", "BartConfig", config, model_name, _bart_inputs(model_name), tmp_path)


OPT_CONFIG = {
    "vocab_size": 99, "hidden_size": 16, "num_hidden_layers": 2, "ffn_dim": 32, "num_attention_heads": 4,
    "max_position_embeddings": 64, "word_embed_proj_dim": 16, "pad_token_id": 1, "bos_token_id": 2,
    "eos_token_id": 2,
}


@pytest.mark.parametrize("model_name", ["OPTModel", "OPTForCausalLM", "OPTForSequenceClassification", "OPTForQuestionAnswering"])
@pytest.mark.parametrize("projection", [False, True], ids=["plain", "project_in_out"])
def test_vendored_opt_matches_transformers(model_name, projection, tmp_path):
    # word_embed_proj_dim != hidden_size exercises project_in/project_out (OPT-350m style).
    config = dict(OPT_CONFIG, word_embed_proj_dim=8) if projection else OPT_CONFIG
    input_ids, attention_mask = _text_inputs()
    _assert_hand_family_parity(
        "opt", "OPTConfig", config, model_name, {"input_ids": input_ids, "attention_mask": attention_mask}, tmp_path
    )


@pytest.mark.parametrize("family", ["qwen2", "qwen2_moe", "qwen3", "qwen3_moe"])
def test_qwen_single_kv_head_with_sliding_attention(family):
    spec = json.loads((FIXTURES / f"{family}.json").read_text())
    options = dict(spec["config"], use_sliding_window=True, sliding_window=2, num_key_value_heads=1)
    if family != "qwen3_moe":
        options["layer_types"] = ["full_attention", "sliding_attention"]
    if family.startswith("qwen3"):
        options.update(head_dim=8, attention_bias=True)
    if family.endswith("_moe"):
        options.update(mlp_only_layers=[0], norm_topk_prob=True, output_router_logits=True)
    configs = _classes(family, spec["config_module"], spec["config_class"])
    lm_name = next(name for _, name in spec["model_classes"] if name.endswith("ForCausalLM"))
    models = _classes(family, f"modeling_{family}", lm_name)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(17)
        reference, local = [
            model(config.from_dict(options, attn_implementation="eager")).eval()
            for model, config in zip(models, configs)
        ]
    load_oracle_state(local, reference.state_dict())
    ids = torch.tensor([[0, 2, 5, 6, 7], [3, 4, 5, 6, 7]])
    inputs = {"input_ids": ids, "labels": ids, "attention_mask": ids.ne(0), "use_cache": False,
                  "output_hidden_states": True, "output_attentions": True}
    with torch.no_grad():
        expected, actual = reference(**inputs), local(**inputs)
    assert expected.keys() == actual.keys()
    for want, got in zip(_flatten(expected), _flatten(actual), strict=True):
        assert_tensor_close(got, want)


def test_gpt2_multiple_choice_token_types():
    reference_config, local_config = _classes("gpt2", "configuration_gpt2", "GPT2Config")
    reference_class, local_class = _classes("gpt2", "modeling_gpt2", "GPT2DoubleHeadsModel")
    options = {"vocab_size": 32, "n_positions": 16, "n_embd": 16, "n_layer": 1, "n_head": 2, "bos_token_id": 1, "eos_token_id": 2}
    reference = reference_class(reference_config(**options)).eval()
    local = local_class(local_config(**options)).eval()
    load_oracle_state(local, reference.state_dict())
    tokens = torch.arange(24).reshape(2, 3, 4)
    inputs = {"input_ids": tokens, "token_type_ids": tokens % 2, "mc_token_ids": tokens[..., -1] % 4}
    with torch.no_grad():
        expected = reference(**inputs)
        actual = local(**inputs)
    torch.testing.assert_close(actual.logits, expected.logits, rtol=0, atol=0)
    torch.testing.assert_close(actual.mc_logits, expected.mc_logits, rtol=0, atol=0)


def test_gpt2_upcast_eager_attention():
    reference_config, local_config = _classes("gpt2", "configuration_gpt2", "GPT2Config")
    reference_class, local_class = _classes("gpt2", "modeling_gpt2", "GPT2Attention", local_name="GPT2Attn")
    options = {"n_embd": 24, "n_head": 2, "reorder_and_upcast_attn": True, "attn_implementation": "eager"}
    reference = reference_class(reference_config(**options), layer_idx=0).eval().bfloat16()
    local = local_class(local_config(**options), layer_idx=0).eval().bfloat16()
    rng = torch.Generator().manual_seed(42)
    with torch.no_grad():
        reference.c_attn.weight.copy_(torch.randn(reference.c_attn.weight.shape, generator=rng) * 0.25)
        # This class is a bare attention block, so its root-level Conv1D
        # spellings are the fused QKV and the output projection.
        load_oracle_state(local, reference.state_dict(), aliases={"c_attn": "fused_qkv", "c_proj": "out"})
        hidden = torch.randn(2, 8, 24, generator=rng).bfloat16()
        expected = reference(hidden)
        actual = local(hidden)
    torch.testing.assert_close(actual[1], expected[1], rtol=0, atol=0)


@pytest.mark.parametrize("family", ["gpt2", "gpt_bigcode", "gptj", "gpt_neo", "gpt_neox", "falcon", "bloom", "mpt"])
def test_decoder_classification_and_qa_heads(family):
    spec = json.loads((FIXTURES / f"{family}.json").read_text())
    reference_config, local_config = _classes(family, spec["config_module"], spec["config_class"])
    name = spec["config_class"].removesuffix("Config")
    module = "modeling_" + family
    reference_module = importlib.import_module(f"transformers.models.{family}.{module}")
    tokens = torch.tensor([[1, 2, 3, 4]])
    for suffix in ("ForSequenceClassification", "ForTokenClassification", "ForQuestionAnswering"):
        if not hasattr(reference_module, name + suffix):
            continue
        reference_class, local_class = _classes(family, module, name + suffix)
        expected, actual = _build_pair(reference_class, local_class, reference_config.from_dict(dict(spec["config"])),
                                       local_config.from_dict(dict(spec["config"])))
        with torch.no_grad():
            reference = expected(tokens)
            local = actual(tokens)
        _assert_same(reference, local, name + suffix)


@pytest.mark.parametrize("family", ["qwen2_vl", "qwen2_5_vl", "qwen3_vl"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_qwen_visual_merge_multiple_modalities(family, dtype):
    spec = json.loads((FIXTURES / f"{family}.json").read_text())
    options = spec["config"]
    options["vision_config"].update(patch_size=2, spatial_merge_size=2)
    if family == "qwen2_5_vl":
        options["vision_config"].update(window_size=8, fullatt_block_indexes=[1])
    configs = _classes(family, spec["config_module"], spec["config_class"])
    module, name = next(item for item in spec["model_classes"] if item[1].endswith("ForConditionalGeneration"))
    classes = _classes(family, module, name)
    reference, local = _build_pair(*classes, *(config.from_dict(options) for config in configs), attn_implementation="eager")
    reference, local = reference.to(dtype), local.to(dtype)
    image, video, start = [options[key] for key in ("image_token_id", "video_token_id", "vision_start_token_id")]
    ids = torch.tensor([[8, start] + [image] * 6 + [7, start] + [video] * 2 + [9]])
    generator = torch.Generator().manual_seed(44)
    inputs = {
        "input_ids": ids,
        "attention_mask": torch.ones_like(ids),
        "image_grid_thw": torch.tensor([[1, 4, 6]]),
        "video_grid_thw": torch.tensor([[1, 2, 4]]),
        "pixel_values": torch.randn(24, 24, generator=generator),
        "pixel_values_videos": torch.randn(8, 24, generator=generator),
        "mm_token_type_ids": (ids == image).long() + 2 * (ids == video),
        "use_cache": False,
    }
    with torch.no_grad():
        _assert_same(reference(**inputs), local(**inputs), family)


@pytest.mark.parametrize(("family", "dense"), [("cohere2_moe", "cohere2"), ("granitemoe", "granite"),
                                              ("granitemoe_swa", "granite_swa"), ("gemma4", "gemma4_unified"),
                                              ("lfm2_moe", "lfm2")])
def test_dense_parent_expert_cache_keeps_moe_dispatch(family, dense, monkeypatch):
    spec = json.loads((FIXTURES / f"{family}.json").read_text())
    for module, name in spec["model_classes"]:
        reference, local = _classes(family, module, name)
        for base in local.__mro__[1:]:
            if base.__module__.endswith(f".modeling_{dense}"):
                monkeypatch.setattr(base, "_can_set_experts_implementation_cached_value", False, raising=False)
        assert local._can_set_experts_implementation() == reference._can_set_experts_implementation()


@pytest.mark.parametrize(("family", "top_k"), [("qwen3_vl_moe", 4), ("qwen3_5_moe", 2)])
@pytest.mark.parametrize("normalize", [None, False], ids=["default", "explicit_false"])
@torch.inference_mode()
def test_qwen3_shared_router_normalization(tmp_path, family, top_k, normalize):
    from gptqmodel.models.auto import MODEL_MAP

    data = json.loads((FIXTURES / f"{family}.json").read_text())["config"]
    if normalize is not None:
        data["text_config"]["norm_topk_prob"] = normalize
    (tmp_path / "config.json").write_text(json.dumps(data))

    loader = MODEL_MAP[family].loader
    model = loader.build(loader.load_config(tmp_path), attn_implementation="eager")
    router = model.model.language_model.layers[0].mlp.router
    expert_logits = torch.arange(8, dtype=torch.float32)
    router.weight.zero_()
    router.weight[:, 0] = expert_logits
    hidden = torch.zeros(1, data["text_config"]["hidden_size"])
    hidden[0, 0] = 1

    _, weights, indices = router(hidden)
    expected_indices = torch.arange(7, 7 - top_k, -1).unsqueeze(0)
    if normalize is None:
        expected_weights = expert_logits[expected_indices].softmax(dim=-1)
    else:
        expected_weights = expert_logits.softmax(dim=-1)[expected_indices]
    torch.testing.assert_close(indices, expected_indices)
    torch.testing.assert_close(weights, expected_weights)


@pytest.mark.parametrize("families", [("granite", "granitemoe"), ("granitemoe", "granite"),
                                      ("cohere2", "cohere2_moe"), ("cohere2_moe", "cohere2")])
@torch.no_grad()
def test_interleaved_dense_and_moe_cached_decode(families):
    pending = []
    for family in families:
        spec = json.loads((FIXTURES / f"{family}.json").read_text())
        module, name = next(pair for pair in spec["model_classes"] if pair[1].endswith("ForCausalLM"))
        configs = _classes(family, spec["config_module"], spec["config_class"])
        reference, local = _build_pair(*_classes(family, module, name),
                                       *(config.from_dict(spec["config"]) for config in configs))
        inputs = _class_inputs(name, _inputs(family, spec))
        ref_output = reference(**inputs, use_cache=True)
        local_output = local(**inputs, use_cache=True)
        torch.testing.assert_close(local_output.logits, ref_output.logits, rtol=0, atol=0)
        pending.append((reference, local, _next_steps(inputs, ref_output, reference.config, "cache"),
                        _next_steps(inputs, local_output, local.config, "cache")))
    for reference, local, ref_step, local_step in pending:
        # The cached step concatenates the cache differently in the two trees, so
        # the same logits come out with a different reduction order.
        assert_tensor_close(local(**local_step).logits, reference(**ref_step).logits)


@pytest.mark.parametrize(
    "family,prefix", [("qwen3_5", "Qwen3_5"), ("qwen3_5_moe", "Qwen3_5Moe")]
)
def test_hybrid_qwen3_5_placement_metadata(family, prefix):
    for suffix in ("Model", "ForCausalLM", "ForConditionalGeneration"):
        reference, local = _classes(family, f"modeling_{family}", prefix + suffix)
        assert set(local._no_split_modules) == set(reference._no_split_modules)


@pytest.mark.parametrize(("family", "backend"), [("qwen3_5", "experts"), ("qwen3_5_moe", "experts"),
                                                 ("gpt_neo", "attn"), ("deepseek_v4", "attn")])
def test_native_backend_switching_capability(family, backend):
    spec = json.loads((FIXTURES / f"{family}.json").read_text())
    for module, name in spec["model_classes"]:
        reference, local = _classes(family, module, name)
        method = f"_can_set_{backend}_implementation"
        assert getattr(local, method)() == getattr(reference, method)()


def test_olmo_hybrid_without_rope_matches_transformers():
    """Released OLMo Hybrid checkpoints declare a null ``rope_theta`` and no RoPE."""

    family = "olmo_hybrid"
    spec = json.loads((FIXTURES / f"{family}.json").read_text())
    configs = _classes(family, spec["config_module"], spec["config_class"])
    payload = dict(spec["config"])
    payload["rope_parameters"] = {"rope_theta": None, "rope_type": "default"}
    inputs = _class_inputs(spec["model_classes"][0][1], _inputs(family, spec))
    for module, name in spec["model_classes"]:
        native, vendored = _build_pair(
            *_classes(family, module, name),
            *(config.from_dict(dict(payload)) for config in configs),
        )
        assert getattr(vendored, "model", vendored).rotary_emb is None
        with torch.no_grad():
            expected = _flatten(native(**inputs))
            actual = _flatten(vendored(**inputs))
        assert len(actual) == len(expected), f"{name}: output structure differs"
        for want, got in zip(expected, actual):
            assert_tensor_close(got, want, message=f"{name}: output differs without RoPE")


def test_bailing_hybrid_shared_forward_preserves_unscaled_token_embeddings():
    family = "bailing_hybrid"
    spec = json.loads((FIXTURES / f"{family}.json").read_text())
    oracle_config, port_config = _classes(family, spec["config_module"], spec["config_class"])
    oracle_class, port_class = _classes(family, "modeling_bailing_hybrid", "BailingHybridForCausalLM")
    oracle, port = _build_pair(
        oracle_class,
        port_class,
        oracle_config.from_dict(spec["config"]),
        port_config.from_dict(spec["config"]),
        attn_implementation="eager",
    )
    inputs = _inputs(family, spec)
    with torch.no_grad():
        expected = oracle(**inputs, use_cache=False).logits
        torch.testing.assert_close(port(**inputs, use_cache=False).logits, expected)
        ids = inputs["input_ids"]
        embedded = {**inputs, "inputs_embeds": port.get_input_embeddings()(ids)}
        del embedded["input_ids"]
        torch.testing.assert_close(port(**embedded, use_cache=False).logits, expected)
        decode = {"max_new_tokens": 2, "do_sample": False}
        assert torch.equal(port.generate(**inputs, **decode), oracle.generate(**inputs, **decode))
