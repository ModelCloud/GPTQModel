# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Exercise converted checkpoints through independent production and Torch-only processes."""

import json
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from gptqmodel_torch import BatchingConfig, KVCacheConfig, RadixConfig


_ROOT = Path(__file__).resolve().parents[1]
_PROMPTS = {"first": [1, 11, 9, 22, 7], "second": [1, 11, 9, 22, 18, 6, 17]}
_NEW_TOKENS = 5
_CALIBRATION_IDS = [[1, 7, 4, 6], [1, 9, 6, 3, 7, 5], [2, 5, 9, 8, 7]]


def released_key_map(target, weights):
    """Map each released target key onto the canonical runtime name it resolves to.

    ``weights`` is keyed by canonical runtime names (``self_attn.q``,
    ``mlp.gate``, ``mlp.router``, ...). Each key of ``target.state_dict()`` is
    canonicalized in the same order the loader applies its aliases, and the
    first candidate present in ``weights`` wins. Keys with no runtime
    counterpart are omitted.
    """
    from gptqmodel_torch.attention_keys import canonicalize_attn_key
    from gptqmodel_torch.checkpoint_keys import (
        canonicalize_checkpoint_leaf,
        canonicalize_container_key,
        canonicalize_moe_router,
    )

    module_paths = set()
    for name in weights:
        parts = name.split(".")
        for index in range(1, len(parts)):
            module_paths.add(".".join(parts[:index]))

    def canonical(name):
        # Container canonicalization only renames a container that exists in
        # the runtime tree (``attn`` -> ``self_attn``, ``mlp`` -> ``feed_forward``).
        container = canonicalize_container_key(name, exists=module_paths.__contains__)
        attn = canonicalize_attn_key(container)
        for candidate in (
            canonicalize_moe_router(canonicalize_checkpoint_leaf(attn)),
            canonicalize_checkpoint_leaf(attn),
            attn,
            container,
            name,
        ):
            if candidate in weights:
                return candidate
        return None

    return {
        name: canonical(name)
        for name in target.state_dict()
        if canonical(name) is not None
    }


def released_state_dict(target, weights):
    """Map canonical runtime weights onto a released target model's state dict."""
    return {name: weights[key] for name, key in released_key_map(target, weights).items()}


def _worker(mode, checkpoint, device, destination, *, state_atol=None):
    command = [sys.executable, "-m", "tests.test_standalone_llama", mode, str(checkpoint), device, str(destination)]
    if state_atol is not None:
        command.append(repr(state_atol))
    subprocess.run(command, cwd=_ROOT, check=True, timeout=180)


def _run_workers(tasks):
    """Run independent worker subprocesses concurrently.

    Each worker pays a full interpreter and import cost. Reference and
    standalone runs are independent, so overlapping them roughly halves the
    wall time of a parity test.
    """
    from concurrent.futures import ThreadPoolExecutor

    if len(tasks) == 1:
        _worker(*tasks[0])
        return
    with ThreadPoolExecutor(max_workers=len(tasks)) as pool:
        for future in [pool.submit(_worker, *task) for task in tasks]:
            future.result()


def convert_sharded(dense, packed, mode):
    _worker(f"sharded_{mode}", dense, "cpu", packed)
    assert (dense / "model.safetensors.index.json").is_file()
    assert (packed / "model.safetensors.index.json").is_file()
    return packed


@pytest.fixture(
    scope="module",
    params=[
        "default",
        "llama3_tied",
        "mistral_full",
        "mistral_window_3",
        "qwen2_full",
        "qwen2_mixed",
        "qwen2_explicit_mixed",
        "qwen2_explicit_sliding",
    ],
)
def packed_checkpoint(request, tmp_path_factory):
    from tokenizers import Tokenizer, models
    from transformers import (
        LlamaConfig,
        LlamaForCausalLM,
        MistralConfig,
        MistralForCausalLM,
        PreTrainedTokenizerFast,
        Qwen2Config,
        Qwen2ForCausalLM,
        Qwen2Tokenizer,
    )

    folder = tmp_path_factory.mktemp(request.param)
    tied = request.param == "llama3_tied"
    rope = {"rope_type": "default", "rope_theta": 10000.0}
    if tied:
        rope.update(
            rope_type="llama3",
            factor=8.0,
            low_freq_factor=1.0,
            high_freq_factor=4.0,
            original_max_position_embeddings=16,
        )
    if request.param == "qwen2_explicit_mixed":
        rope.update(rope_type="yarn", factor=8.0, original_max_position_embeddings=16)
    model_options = {}
    if request.param.startswith("qwen2"):
        config_class, model_class = Qwen2Config, Qwen2ForCausalLM
        model_options.update(use_sliding_window=request.param != "qwen2_full", sliding_window=3, max_window_layers=1)
        if request.param == "qwen2_explicit_mixed":
            model_options["layer_types"] = ["sliding_attention", "full_attention"]
        if request.param == "qwen2_explicit_sliding":
            model_options["layer_types"] = ["sliding_attention", "sliding_attention"]
    elif request.param.startswith("mistral"):
        config_class, model_class = MistralConfig, MistralForCausalLM
        model_options["sliding_window"] = 3 if request.param == "mistral_window_3" else None
    else:
        config_class, model_class = LlamaConfig, LlamaForCausalLM
    config = config_class(
        vocab_size=96,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=128,
        tie_word_embeddings=tied,
        rope_parameters=rope,
        bos_token_id=1,
        eos_token_id=2,
        pad_token_id=0,
        **model_options,
    )
    torch.manual_seed(412)
    model = model_class(config)
    if config.model_type == "qwen2":
        with torch.no_grad():
            for layer_index, layer in enumerate(model.model.layers):
                for projection_index, name in enumerate(("q_proj", "k_proj", "v_proj")):
                    bias = getattr(layer.self_attn, name).bias
                    bias.copy_(_qwen2_bias(bias, layer_index, projection_index))
    model.half().save_pretrained(folder / "dense", max_shard_size="40KB")
    if request.param in {"qwen2_full", "qwen2_mixed"}:
        # Legacy checkpoints express the layer split using max_window_layers.
        path = folder / "dense" / "config.json"
        source_config = json.loads(path.read_text())
        del source_config["layer_types"]
        path.write_text(json.dumps(source_config))
    if config.model_type == "qwen2":
        vocab = {"<pad>": 0, "<s>": 1, "</s>": 2, "<unk>": 3}
        vocab.update({chr(i + 32): i for i in range(4, config.vocab_size)})
        tokenizer = Qwen2Tokenizer(
            vocab=vocab, merges=[], pad_token="<pad>", bos_token="<s>", eos_token="</s>", unk_token="<unk>"
        )
    else:
        vocab = {str(i): i for i in range(config.vocab_size)}
        tokenizer = PreTrainedTokenizerFast(
            tokenizer_object=Tokenizer(models.WordLevel(vocab, unk_token="0")),
            unk_token="0",
            pad_token="0",
            bos_token="1",
            eos_token="2",
        )
    tokenizer.save_pretrained(folder / "dense")
    _worker("convert", folder / "dense", "cpu", folder / "packed")
    return folder / "packed"


def _qwen2_bias(bias, layer_index, projection_index):
    return torch.linspace(-0.125, 0.25, bias.numel()) * (projection_index + 1) + layer_index / 8


def _block_model_dependencies():
    # ``tokenicer`` is a declared base dependency of the standalone wheel (see
    # ``scripts/standalone-wheel.toml``); the guard only keeps the heavy model
    # and tokenizer frameworks out of the torch-only worker.
    forbidden = {"gptqmodel", "sentencepiece", "tiktoken", "transformers"}
    assert forbidden.isdisjoint(name.partition(".")[0] for name in sys.modules)

    class BlockModelDependencies:
        def find_spec(self, fullname, path=None, target=None):
            if fullname.partition(".")[0] in forbidden:
                raise AssertionError(f"Torch-only execution attempted to import {fullname}")
            return None

    sys.meta_path.insert(0, BlockModelDependencies())


@torch.inference_mode()
def _run(mode, checkpoint, device, destination, state_atol=None):
    from safetensors.torch import save_file

    torch.set_num_threads(1)
    conversions = {
        "convert": "gemm",
        "convert_gptq": "gptq",
        "convert_gptq_v2": "gptq_v2",
        "calibrate_gptq_v2": "gptq_v2",
    }
    sharded = mode.startswith("sharded_")
    mode = mode.removeprefix("sharded_")
    if mode in conversions or mode == "standalone":
        _block_model_dependencies()
    metadata = json.loads((checkpoint / "config.json").read_text())
    family = metadata["model_type"]
    if mode in conversions:
        if sharded:
            from gptqmodel_torch import checkpoint as checkpoint_io

            checkpoint_io._SHARD_BYTES = 16 * 1024
        if family == "llama" and mode == "convert":
            from gptqmodel_torch.checkpoint import quantize_llama_checkpoint

            quantize_llama_checkpoint(checkpoint, destination, group_size=32)
        else:
            from gptqmodel_torch.checkpoint import quantize_checkpoint

            calibration = (
                {"calibration_data": _CALIBRATION_IDS, "desc_act": True}
                if mode == "calibrate_gptq_v2" else {}
            )
            quantize_checkpoint(checkpoint, destination, group_size=32, checkpoint_format=conversions[mode], **calibration)
        return
    if mode == "reference":
        from gptqmodel import BACKEND, AttnConfig, DtypeConfig, GPTQModel, PlacementConfig
        from gptqmodel.nn_modules.qlinear import BaseQuantLinear

        attn = "sdpa" if family in ("youtu", "telechat", "nanbeige", "doge", "lfm3") else "eager"
        wrapped = GPTQModel.load(
            str(checkpoint), backend=BACKEND.TORCH, placement=PlacementConfig(device=device),
            dtypes=DtypeConfig(compute=torch.float16),
            attn=None if family in ("mamba", "mamba2", "falcon_mamba") else AttnConfig(attn),
        )
        model = wrapped.model.eval()
        from safetensors import safe_open

        from gptqmodel.models.loader import _checkpoint_key_converter

        to_runtime = _checkpoint_key_converter(type(wrapped), model, to_runtime=True)
        packed_names = set()
        for shard in checkpoint.glob("*.safetensors"):
            with safe_open(shard, framework="pt") as tensors:
                for name in tensors.keys():
                    if name.endswith(".qweight"):
                        if to_runtime is not None:
                            name = to_runtime(name)
                        packed_names.add(name.removesuffix(".qweight"))
        assert packed_names
        assert {name for name, module in model.named_modules() if isinstance(module, BaseQuantLinear)} == packed_names
    else:
        if family != "llama":
            from gptqmodel_torch import load_checkpoint as load
        else:
            from gptqmodel_torch import load_llama_checkpoint as load

        model = load(checkpoint, device=device, dtype=torch.float16).eval()

    if family == "qwen2":
        # Both the standalone runtime and the integrated loader register the
        # canonical attention slots.
        slots = ("q", "k", "v")
        out_slot = "out"
        for layer_index, layer in enumerate(model.model.layers):
            for projection_index, name in enumerate(slots):
                projection = getattr(layer.self_attn, name)
                assert projection.qweight.dtype == torch.int32
                expected = _qwen2_bias(projection.bias, layer_index, projection_index).half()
                torch.testing.assert_close(projection.bias.cpu(), expected, atol=0, rtol=0)
            assert getattr(layer.self_attn, out_slot).bias is None

    # A longer distinct prompt exercises the scaled frequencies past the original
    # context of the Llama 3 fixture. Retain logits at every position and token.
    direct = torch.tensor([[1] + [(7 * i + 13) % 95 for i in range(37)]], device=device)
    if family == "internlm":
        direct = torch.cat((direct, direct.roll(2, dims=-1)), dim=0)
    # Transformers cannot infer an attention mask size from a cache containing only recurrent layers.
    # The native Bamba API accepts a per-layer mask dictionary directly.
    recurrent_only = family == "bamba" and mode == "reference" and not model.config.attn_layer_indices
    native_masks = {"attention_mask": {"linear_attention": None}} if recurrent_only else {}
    result = model(input_ids=direct, **native_masks)
    if mode == "standalone":
        assert result["logits"] is result[0] is result.logits
        assert tuple(result) == ("logits",)
    logits = result.logits.float().cpu().contiguous()
    assert torch.isfinite(logits).all()
    outputs = {"logits": logits}
    if family in ("ctrl", "gpt_pangu"):
        typed = model(input_ids=direct, token_type_ids=direct.roll(2, dims=1), use_cache=False).logits
        assert not torch.equal(typed, result.logits)
        outputs["typed"] = typed.float().cpu().contiguous()
    # Indexed attention can rank tied groups differently when the query
    # chunk changes. Exercise the production cache with matching chunk widths.
    qwen4 = family in {"qwen4_text", "qwen4_dense_text", "qwen4_exp_text", "qwen4_moe_text"}
    # For RoBERTa the physical cache length affects position IDs following padding.
    padding_positions = family in {
        "roberta-prelayernorm", "roberta", "camembert", "xlm-roberta", "xlm-roberta-xl", "data2vec-text",
    }
    cached_reference = padding_positions or family in (
        "phimoe", "internlm", "internlm2", "baichuan", "deci", "nemotron-nas", "telechat", "mobilellm",
        "nanbeige", "xverse", "doge", "gpt_pangu",
    )
    lfm = family in {"lfm2", "lfm2_moe", "lfm3"}
    conv_hybrid = lfm or family in {
        "falcon_h1", "bamba", "jamba", "zamba", "nemotron_h", "nemotron_h_puzzle", "granitemoehybrid",
    }
    stream_reference = qwen4 or cached_reference or conv_hybrid or family in {
        "mamba2", "modernbert-decoder", "roformer", "electra", "megatron-bert", "rembert", "roc_bert", "youtu",
        "big_bird", "nanochat", "ctrl", "dory", "flint",
    }
    if (family != "llama" and mode == "standalone") or (stream_reference and mode == "reference"):
        # Decode past multiple windows with chunks both wider and narrower
        # than the short window, then compare every position to a dense prefix.
        streamed = []
        cache = None
        offset = 0
        for chunk in direct.split([7, 1, 4, 1, 25], dim=1):
            positions = {}
            if family == "bamba" and mode == "reference":
                positions["position_ids"] = torch.arange(offset, offset + chunk.size(1), device=device)[None]
            if family == "internlm":
                start = torch.arange(offset, offset + chunk.size(1), device=device)
                positions["position_ids"] = torch.stack((start + 4, 2 * start))
            if family == "xverse":
                # The 256K variant scales by cache length, independently of explicit positions.
                positions["position_ids"] = torch.arange(31 + offset, 31 + offset + chunk.size(1), device=device)[None]
            if family == "gpt_pangu":
                positions["position_ids"] = torch.arange(11 + offset, 11 + offset + chunk.size(1), device=device)[None]
            result = model(input_ids=chunk, cache=cache, use_cache=True, **positions, **native_masks)
            offset += chunk.size(1)
            if mode == "standalone":
                assert result["cache"] is result[1] is result.cache
            streamed.append(result.logits.float().cpu())
            cache = result.cache
        outputs["streamed"] = torch.cat(streamed, dim=1)
        if family in ("mobilellm", "nanbeige"):
            layers = metadata.get("num_physical_layers", metadata["num_hidden_layers"])
            repeats = metadata.get("num_loops", 1) if family == "nanbeige" else (1 + metadata.get("layer_sharing", False))
            uses = layers * repeats
            assert len(cache.layers) == uses
            for index in range(uses):
                layer = cache.layers[index]
                key, value = layer if mode == "standalone" else (layer.keys, layer.values)
                assert key.size(-2) == value.size(-2) == direct.size(1)
                outputs[f"k{index}"] = key.float().cpu().contiguous()
                outputs[f"v{index}"] = value.float().cpu().contiguous()
        if conv_hybrid:
            for i, layer in enumerate(model.model.layers):
                block_type = getattr(layer, "block_type", None)
                if hasattr(layer, "self_attn") or hasattr(layer, "mamba_decoder") or block_type in ("attention", "full_attention"):
                    k, v = cache.layers[i] if mode == "standalone" else (cache.layers[i].keys, cache.layers[i].values)
                    outputs[f"k{i}"] = k.float().cpu().contiguous()
                    outputs[f"v{i}"] = v.float().cpu().contiguous()
                if getattr(layer, "mamba", None) is not None or hasattr(layer, "mamba_decoder") or block_type in ("mamba", "linear_attention"):
                    outputs[f"conv{i}"] = cache.get_conv_state(i).float().cpu().contiguous()
                    outputs[f"ssm{i}"] = cache.get_recurrent_state(i).float().cpu().contiguous()
                if lfm and hasattr(layer, "conv"):
                    outputs[f"conv{i}"] = cache.get_conv_state(i).float().cpu().contiguous()
    if conv_hybrid:
        from tests.test_standalone_falcon_h1 import compare_request_state, padding_probe

        outputs.update(padding_probe(
            model, device, absolute_positions=family == "bamba" and mode == "reference", recurrent_only=recurrent_only,
            prefix=1 if lfm else 3,
        ))
        if mode == "standalone":
            state_tolerance = {"atol": 5e-3, "rtol": 1e-2} if family == "lfm3" else {}
            if family == "nemotron_h" and device == "cpu" and model.dtype == torch.float16:
                # Match the dispatcher's one-token partitions when checking page storage.
                state_tolerance = {"reference_chunk_size": 1, "atol": 0, "rtol": 0}
            elif state_atol is not None:
                state_tolerance["atol"] = state_atol
            compare_request_state(model, device, **state_tolerance)
    if family == "roc_bert":
        from tests.test_standalone_bert import conditioned_rocbert_probe

        outputs.update(conditioned_rocbert_probe(model, mode, device))
    save_file(outputs, str(destination.with_suffix(".safetensors")))
    prompts = _PROMPTS
    nas_sinks = family == "nemotron-nas" and any(
        block["attention"].get("num_sink_tokens") for block in metadata["block_configs"]
    )
    rotary = metadata.get("rope_parameters") or metadata.get("rope_scaling") or {}
    dynamic_ntk = family in ("deci", "internlm2") and rotary.get("rope_type", rotary.get("type")) == "dynamic"
    if nas_sinks or dynamic_ntk:
        # Exercise long prefills across the shifted-sink or dynamic-NTK boundary.
        prompts = {name: [*row, *range(25)] for name, row in _PROMPTS.items()}
    elif ((family == "internlm" and metadata["rotary"]["type"] == "dynamic")
          or (family == "xverse" and metadata.get("xverse_rope_type") == "dynamic_256k")):
        # Interleave rows on opposite sides of the frequency transition.
        prompts = {**_PROMPTS, "second": [*_PROMPTS["second"], *range(25)]}
    tokens = {key: [] for key in prompts}
    step_logits = {}
    if mode == "reference":
        for key, prompt in prompts.items():
            ids = torch.tensor([prompt], device=device)
            cache = None
            for _ in range(_NEW_TOKENS):
                if cached_reference:
                    result = model(input_ids=ids if cache is None else ids[:, -1:], cache=cache, use_cache=True)
                    cache = result.cache
                else:
                    result = model(input_ids=ids, use_cache=False)
                last = result.logits[:, -1]
                step_logits.setdefault(key, []).append(last.squeeze(0).float().cpu())
                new = last.argmax(-1, keepdim=True)
                tokens[key].append(new.item())
                ids = torch.cat((ids, new), dim=-1)
    else:
        dispatch = model.continuous_dispatch(kv=KVCacheConfig(backend="paged", tokens_per_page=2, attn="gather", radix=RadixConfig()), batching=BatchingConfig(max_batch_size=2))
        dispatch.submit("first", prompts["first"], max_new_tokens=_NEW_TOKENS)
        events = []
        shared_pages = ()
        reused_pages = False
        for _ in range(64):
            step = dispatch.step()
            if shared_pages and "second" in dispatch._active:
                reused_pages = tuple(dispatch._active["second"].pages[:2]) == shared_pages
            for key, token, done in step:
                tokens[key].append(token)
                assert done == (len(tokens[key]) == _NEW_TOKENS)
                events.append(key)
                if key == "first" and len(tokens[key]) == 1:
                    # A live continuation and a new prefill share two prefix pages.
                    if family in ("mobilellm", "nanbeige"):
                        shared_pages = tuple(dispatch._active["first"].pages[:2])
                        assert len(shared_pages) == 2
                        slots = {(index, value) for index in range(uses) for value in (0, 1)}
                        assert all(page.layers.keys() == slots for page in shared_pages)
                    dispatch.submit("second", prompts["second"], max_new_tokens=_NEW_TOKENS)
            if all(len(row) == _NEW_TOKENS for row in tokens.values()):
                break
        assert set(events) == set(prompts) and len(events) == 2 * _NEW_TOKENS
        assert events.index("second") < max(i for i, key in enumerate(events) if key == "first")
        assert not shared_pages or reused_pages
        assert dispatch.step() == []
    destination.write_text(json.dumps(tokens))
    if mode == "reference":
        # Keep the reference logits that produced each greedy token so the
        # comparison can tell an ambiguous near tie from a real divergence.
        save_file(
            {key: torch.stack(rows) for key, rows in step_logits.items()},
            str(destination.with_suffix(".greedy.safetensors")),
        )


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda:0", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA device unavailable")
        ),
    ],
)
def test_standalone_logits_and_interleaved_greedy(packed_checkpoint, device, tmp_path):
    compare_decoding(packed_checkpoint, tmp_path, device)


def assert_greedy_tokens(actual, reference, step_logits, *, atol=1e-3, rtol=2e-3):
    """Compare greedy token sequences, allowing divergence only at a near tie.

    Both paths compute the same logits within ``atol``/``rtol``, so a greedy
    token is only determined when the reference's top-2 gap exceeds that
    tolerance. When the standalone path picks a different token, the reference
    logit for that token must be within the same tolerance of the reference
    maximum; otherwise the divergence is a real error. Later tokens decode
    from a different prefix and are not comparable, so the check stops at the
    first divergence.
    """
    assert set(actual) == set(reference)
    for key, expected_tokens in reference.items():
        actual_tokens = actual[key]
        assert len(actual_tokens) == len(expected_tokens), (key, actual_tokens, expected_tokens)
        rows = step_logits[key]
        assert len(rows) == len(expected_tokens), (key, len(rows), len(expected_tokens))
        for step, (actual_token, expected_token) in enumerate(zip(actual_tokens, expected_tokens)):
            if actual_token == expected_token:
                continue
            row = rows[step]
            tolerance = atol + rtol * row.max().abs()
            # Each path may differ from the reference by ``tolerance``, so a
            # token swap is consistent with the logit bound while the gap is
            # at most twice that value.
            gap = row.max() - row[actual_token]
            assert gap <= 2 * tolerance, (
                f"{key} step {step}: greedy token {actual_token} diverges from "
                f"{expected_token} with reference logit gap {gap.item():.6g} "
                f"above {2 * tolerance.item():.6g}"
            )
            break


def assert_greedy_decoding(actual, reference, *, atol=1e-3, rtol=2e-3):
    from safetensors.torch import load_file

    actual_path, reference_path = Path(actual), Path(reference)
    assert_greedy_tokens(
        json.loads(actual_path.read_text()),
        json.loads(reference_path.read_text()),
        load_file(str(reference_path.with_suffix(".greedy.safetensors"))),
        atol=atol,
        rtol=rtol,
    )


def compare_decoding(checkpoint, tmp_path, device, *, atol=1e-3, rtol=2e-3):
    from safetensors.torch import load_file

    # Device kernels and reduction order can change logits even for the same
    # checkpoint, so keep one reference per device instead of comparing a CUDA
    # standalone run against a CPU integrated run.
    device_name = str(torch.device(device)).replace(":", "-")
    reference = checkpoint.parent / f"reference-{device_name}.json"
    actual = tmp_path / "actual.json"
    tasks = [] if reference.is_file() else [("reference", checkpoint, device, reference)]
    tasks.append(("standalone", checkpoint, device, actual))
    _run_workers(tasks)
    expected = load_file(reference.with_suffix(".safetensors"))
    for name, actual_logits in load_file(actual.with_suffix(".safetensors")).items():
        torch.testing.assert_close(actual_logits, expected.get(name, expected["logits"]), atol=atol, rtol=rtol)
    assert_greedy_decoding(actual, reference, atol=atol, rtol=rtol)


if __name__ == "__main__":
    mode, checkpoint, device, destination, *state_atol = sys.argv[1:]
    _run(mode, Path(checkpoint), device, Path(destination), float(state_atol[0]) if state_atol else None)
