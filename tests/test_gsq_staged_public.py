# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-FileCopyrightText: 2026 qubitium@modelcloud.ai
# SPDX-License-Identifier: Apache-2.0
# Contact: qubitium@modelcloud.ai, x.com/qubitium

"""Saved model coverage for the public staged scalar GSQ lifecycle."""

import copy
import math
from types import SimpleNamespace

import pytest
import torch

from gptqmodel import OffloadConfig
from gptqmodel.utils.load_policy import PlacementConfig


def _write_checkpoint_marker(path):
    with open(path, "w", encoding="utf-8") as marker:
        marker.write("executed")


class _UntrustedCheckpoint:
    def __init__(self, marker):
        self.marker = str(marker)

    def __reduce__(self):
        return _write_checkpoint_marker, (self.marker,)


def test_staged_export_block_discovery_resolves_mixed_case_model_type(monkeypatch):
    """GSQ block discovery must resolve published model_type casing."""

    from gptqmodel.looper.gsq_training_model import prepare_llama_gsq_export
    from gptqmodel.models.definitions.rw import RwgQModel
    from gptqmodel.quantization import rco

    captured = {}

    def fake_discover_blocks(model, model_definition=None):
        captured["model_definition"] = model_definition
        return []

    monkeypatch.setattr(rco, "discover_blocks", fake_discover_blocks)
    model = SimpleNamespace(config=SimpleNamespace(model_type="RefinedWeb"))

    with pytest.raises(ValueError, match="completed all-layer run"):
        prepare_llama_gsq_export(model, {"state": "incomplete"})

    assert captured["model_definition"] is RwgQModel


def test_staged_llama_uses_separate_gptq_train_and_validation_documents(tmp_path, monkeypatch):
    from transformers import LlamaConfig, LlamaForCausalLM

    from gptqmodel.looper.gsq_training_model import quantize_llama_gsq_model
    from gptqmodel.quantization import GSQTrainingConfig
    from gptqmodel.quantization import gsq_training as gsq_mod

    torch.manual_seed(7)
    config = LlamaConfig(vocab_size=128, hidden_size=64, intermediate_size=128,
                         num_attention_heads=4, num_key_value_heads=4, num_hidden_layers=1)
    config._attn_implementation = "sdpa"
    model = LlamaForCausalLM(config).half().eval()
    observed_initializers = []
    original_initializer = gsq_mod.initialize_llama_gptq

    def check_initializer(layer, batches, **kwargs):
        observed_initializers.append(len(batches))
        return original_initializer(layer, batches, **kwargs)

    monkeypatch.setattr(gsq_mod, "initialize_llama_gptq", check_initializer)
    training = [{"input_ids": list(range(1, 17))}, {"input_ids": list(range(17, 33))}]
    gptq = [{"input_ids": list(range(33, 49))}]
    validation = [{"input_ids": list(range(49, 65))}]
    run = quantize_llama_gsq_model(
        model, training, initialization_documents=gptq, validation_documents=validation,
        bits=3, group_size=32,
        gsq=GSQTrainingConfig(enabled=True, epochs=1, qk_steps=1,
                              batch_size=2, microbatch_size=1),
        offload_capture=True, capture_directory=tmp_path / "capture")
    assert run["state"] == "complete"
    assert (run["training_documents"], run["initialization_documents"],
            run["validation_documents"]) == (2, 1, 1)
    assert observed_initializers == [1, 1]
    for name in ("attention", "mlp"):
        stage = run["blocks"][0]["stages"][name]
        assert len(stage["validation_history"]) == 1
        assert math.isfinite(stage["validation_hard_loss_before"])
        assert math.isfinite(stage["validation_hard_loss_after"])
    assert not (tmp_path / "capture" / "layer-00" / "train").exists()
    assert not (tmp_path / "capture" / "layer-00" / "gptq").exists()
    assert not (tmp_path / "capture" / "layer-00" / "validation").exists()
    assert not list((tmp_path / "capture" / "layer-00").glob("gsq-*-*"))


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_staged_llama_resumes_identical_packed_block(tmp_path, monkeypatch, dtype):
    from gptqmodel.looper import gsq_training_model as staged
    from gptqmodel.models.ports.native.llama.configuration_llama import LlamaConfig
    from gptqmodel.models.ports.native.llama.modeling_llama import LlamaForCausalLM
    from gptqmodel.nn_modules.qlinear.torch import TorchLinear

    torch.manual_seed(7)
    config = LlamaConfig(vocab_size=128, hidden_size=64, intermediate_size=128,
                         num_attention_heads=4, num_key_value_heads=4, num_hidden_layers=1)
    config._attn_implementation = "sdpa"
    original = LlamaForCausalLM(config).to(dtype=dtype).eval()
    resumed = copy.deepcopy(original)
    documents = [{"input_ids": list(range(1, 17))}]
    checkpoint = tmp_path / "checkpoints"
    first = staged.quantize_llama_gsq_model(
        original, documents, bits=3, group_size=32, checkpoint_directory=checkpoint)
    assert first["state"] == "complete"
    assert (checkpoint / "layer-00.pt").is_file()
    payload = torch.load(checkpoint / "layer-00.pt", map_location="cpu", weights_only=True)
    assert isinstance(payload["state_dict"], dict)
    assert not any(isinstance(value, torch.nn.Module) for value in payload.values())

    def fail_if_retrained(*args, **kwargs):
        raise AssertionError("completed GSQ block was retrained")

    monkeypatch.setattr(staged, "quantize_llama_gsq_capture", fail_if_retrained)
    second = staged.quantize_llama_gsq_model(
        resumed, documents, bits=3, group_size=32, checkpoint_directory=checkpoint)
    assert second["blocks"][0]["layer_index"] == first["blocks"][0]["layer_index"]
    assert set(second["blocks"][0]["stages"]) == set(first["blocks"][0]["stages"])
    assert isinstance(resumed.model.layers[0].self_attn.q, TorchLinear)
    for name, expected in payload["state_dict"].items():
        if name.endswith((".scales", ".bias")):
            actual = resumed.model.layers[0].state_dict()[name]
            assert actual.dtype == expected.dtype
            assert torch.equal(actual, expected)
    ids = torch.tensor([[1, 2, 3]])
    with torch.no_grad():
        torch.testing.assert_close(
            resumed(ids, use_cache=False).logits, original(ids, use_cache=False).logits, rtol=0, atol=0
        )


@pytest.mark.parametrize("change", ["documents", "positions", "model", "prefix"])
def test_staged_llama_rejects_checkpoint_for_different_inputs(tmp_path, change):
    from transformers import LlamaConfig, LlamaForCausalLM

    from gptqmodel.looper.gsq_training_model import quantize_llama_gsq_model

    torch.manual_seed(17)
    config = LlamaConfig(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=128,
        num_attention_heads=4,
        num_key_value_heads=4,
        num_hidden_layers=1,
    )
    config._attn_implementation = "sdpa"
    original = LlamaForCausalLM(config).half().eval()
    candidate = copy.deepcopy(original)
    documents = [{"input_ids": list(range(1, 17))}]
    if change == "positions":
        documents[0]["position_ids"] = list(range(16))
    checkpoint = tmp_path / "checkpoints"
    quantize_llama_gsq_model(original, documents, bits=3, group_size=32, checkpoint_directory=checkpoint)

    if change == "documents":
        candidate_documents = [{"input_ids": list(range(2, 18))}]
    elif change == "positions":
        candidate_documents = [{"input_ids": list(range(1, 17)), "position_ids": list(range(7, 23))}]
    elif change == "model":
        candidate_documents = documents
        with torch.no_grad():
            candidate.model.layers[0].self_attn.q_proj.weight[0, 0] += 0.25
    else:
        candidate_documents = documents
        with torch.no_grad():
            candidate.model.embed_tokens.weight[0, 0] += 0.25

    with pytest.raises(ValueError, match="does not match this run"):
        quantize_llama_gsq_model(
            candidate, candidate_documents, bits=3, group_size=32, checkpoint_directory=checkpoint
        )


def test_staged_llama_checkpoint_load_rejects_untrusted_pickle(tmp_path):
    from transformers import LlamaConfig, LlamaForCausalLM

    from gptqmodel.looper.gsq_training_model import quantize_llama_gsq_model

    config = LlamaConfig(vocab_size=128, hidden_size=64, intermediate_size=128,
                         num_attention_heads=4, num_key_value_heads=4, num_hidden_layers=1)
    config._attn_implementation = "sdpa"
    model = LlamaForCausalLM(config).half().eval()
    checkpoint = tmp_path / "checkpoints"
    checkpoint.mkdir()
    marker = tmp_path / "unpickled"
    torch.save(_UntrustedCheckpoint(marker), checkpoint / "layer-00.pt")

    with pytest.raises(Exception):
        quantize_llama_gsq_model(model, [{"input_ids": list(range(1, 17))}],
                                 bits=3, group_size=32, checkpoint_directory=checkpoint)
    assert not marker.exists()


def test_staged_llama_resumes_after_later_block_failure(tmp_path, monkeypatch):
    from gptqmodel.looper import gsq_training_model as staged
    from gptqmodel.models.ports.native.llama.configuration_llama import LlamaConfig
    from gptqmodel.models.ports.native.llama.modeling_llama import LlamaForCausalLM

    torch.manual_seed(13)
    config = LlamaConfig(vocab_size=128, hidden_size=64, intermediate_size=128,
                         num_attention_heads=4, num_key_value_heads=4, num_hidden_layers=2)
    config._attn_implementation = "sdpa"
    interrupted = LlamaForCausalLM(config).half().eval()
    resumed = copy.deepcopy(interrupted)
    documents = [{"input_ids": list(range(1, 17))}]
    checkpoint = tmp_path / "checkpoints"
    quantize = staged.quantize_llama_gsq_capture
    calls = 0

    def interrupt_second(*args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise RuntimeError("simulated interruption")
        return quantize(*args, **kwargs)

    monkeypatch.setattr(staged, "quantize_llama_gsq_capture", interrupt_second)
    with pytest.raises(RuntimeError, match="simulated interruption"):
        staged.quantize_llama_gsq_model(
            interrupted, documents, bits=3, group_size=32,
            checkpoint_directory=checkpoint)
    assert (checkpoint / "layer-00.pt").is_file()
    assert not (checkpoint / "layer-01.pt").exists()

    calls = 0
    second = staged.quantize_llama_gsq_model(
        resumed, documents, bits=3, group_size=32,
        checkpoint_directory=checkpoint)
    assert second["state"] == "complete"
    assert len(second["blocks"]) == 2
    assert calls == 1
    assert (checkpoint / "layer-01.pt").is_file()


@pytest.mark.parametrize("mode", ["attention", "mlp"])
@pytest.mark.parametrize("in_memory", [False, True])
@pytest.mark.parametrize("activation_checkpointing", [False, True])
def test_cached_llama_stage_preserves_loss_and_gradients(mode, tmp_path, in_memory, activation_checkpointing):
    from transformers import LlamaConfig, LlamaForCausalLM

    from gptqmodel.quantization.gsq_batching import CachedLlamaStageBatches
    from gptqmodel.quantization.gsq_training import (
        LlamaGSQAttnStage,
        cache_llama_stage_targets,
        reconstruction_cached_llama_mlp_loss,
        reconstruction_stage_loss,
        reconstruction_stage_student_loss,
    )

    torch.manual_seed(17)
    config = LlamaConfig(vocab_size=128, hidden_size=64, intermediate_size=128,
                         num_attention_heads=4, num_key_value_heads=4, num_hidden_layers=1)
    config._attn_implementation = "sdpa"
    model = LlamaForCausalLM(config).eval()
    pristine = model.model.layers[0]
    fitted = copy.deepcopy(pristine)
    names = ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj")
    teacher_weights = {name + ".weight": pristine.get_submodule(name).weight.detach().clone()
                       for name in names}
    with torch.no_grad():
        for name in names:
            fitted.get_submodule(name).weight.add_(0.01)
    hidden = torch.randn(2, 16, 64)
    positions = torch.arange(16).expand(2, -1)
    kwargs = {"attention_mask": None, "position_ids": positions,
                  "position_embeddings": model.model.rotary_emb(hidden, positions), "use_cache": False}
    original = [[((hidden, kwargs, None), hidden.numel())]]
    if mode == "mlp":
        short_kwargs = {**kwargs, "position_ids": positions[:1],
                        "position_embeddings": tuple(value[:1] for value in kwargs["position_embeddings"])}
        original[0].append(((hidden[:1], short_kwargs, None), hidden[:1].numel()))
    stage = LlamaGSQAttnStage(fitted) if mode == "attention" else fitted
    selected = names[2:] if mode == "attention" else ("mlp.gate_proj", "mlp.up_proj", "mlp.down_proj")

    def weights():
        return {name + ".weight": stage.get_submodule(name).weight.detach().clone().requires_grad_()
                for name in selected}

    old_weights = weights()
    old_loss = reconstruction_stage_loss(stage, (hidden,), kwargs, student_weights=old_weights,
                                         teacher_weights=teacher_weights)
    old_loss.backward()
    paths = cache_llama_stage_targets(stage, original, teacher_weights, mode=mode,
                                      directory=None if in_memory else tmp_path)
    cached = CachedLlamaStageBatches(original, paths, mode=mode, device="cpu")
    if mode == "mlp":
        assert cached[0][1][0][0].shape[0] == 1
    new_weights = weights()
    if mode == "attention":
        inputs, cached_kwargs, mask, teacher = cached[0][0][0]
        new_loss = reconstruction_stage_student_loss(stage, (inputs,), cached_kwargs,
                                                      student_weights=new_weights, teacher=teacher,
                                                      output_mask=mask,
                                                      activation_checkpointing=activation_checkpointing)
    else:
        new_loss = reconstruction_cached_llama_mlp_loss(
            stage, cached[0][0][0], new_weights, activation_checkpointing=activation_checkpointing)
    new_loss.backward()
    torch.testing.assert_close(new_loss, old_loss, rtol=0, atol=0)
    for name in old_weights:
        torch.testing.assert_close(new_weights[name].grad, old_weights[name].grad, rtol=0, atol=0)


def test_cached_mlp_prefetch_preserves_shuffled_optimizer_order(tmp_path):
    from gptqmodel.quantization.gsq_batching import CachedLlamaStageBatches, iter_gsq_training_batches

    source = [[((None, None, None), 8)] for _ in range(3)]
    files = []
    for index in range(3):
        residual = torch.full((1, 2, 4), float(index))
        teacher = residual+1
        path = tmp_path / f"{index}.pt"
        torch.save(torch.stack((residual, teacher)).unsqueeze(0), path)
        files.append(path)
    cached = CachedLlamaStageBatches(source, files, mode="mlp", device="cpu")
    observed = [(index, microbatches[0][0][0][0, 0, 0].item(), microbatches[0][1])
                for index, microbatches in iter_gsq_training_batches(cached, [2, 0, 1])]
    assert observed == [(2, 2., 8), (0, 0., 8), (1, 1., 8)]


def test_cached_mlp_accepts_short_final_microbatch(tmp_path):
    from gptqmodel.quantization.gsq_batching import CachedLlamaStageBatches

    source = [[((None, None, None), 16), ((None, None, None), 8)]]
    complete = torch.zeros(2, 2, 2, 4)
    short = torch.ones(2, 1, 2, 4)
    path = tmp_path / "ragged.pt"
    torch.save((complete, short), path)
    cached = CachedLlamaStageBatches(source, [path], mode="mlp", device="cpu")
    batches = cached[0]
    assert [count for _, count in batches] == [16, 8]
    assert [batch[0].shape[0] for batch, _ in batches] == [2, 1]


@pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="the post_quantize view path only runs for accelerator tensors",
)
def test_staged_awq_gpu_survives_post_quantize_views(tmp_path, monkeypatch):
    """#4561: staged AWQ must not swap ``.data`` across the inference-mode boundary.

    Layer parameters are created under the looper's inference mode, so they are
    inference tensors. Replacing ``.data`` with a normal tensor left a parameter
    without a version counter, and ``post_quantize`` ->
    ``move_module_to_cpu_pinned`` raised ``Inference tensors do not track version
    counter`` when it viewed the weight. The tiny model's tensors are below the
    8 MiB pinned-copy threshold, so force that path to exercise the real staged
    run past layer 0.
    """

    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from transformers import PreTrainedTokenizerFast

    import gptqmodel_torch.host as host_mod
    from gptqmodel import CalibrationConfig
    from gptqmodel.models._const import DEVICE
    from gptqmodel.models.definitions.llama import LlamaQModel
    from gptqmodel.models.ports.native.llama.configuration_llama import LlamaConfig
    from gptqmodel.models.ports.native.llama.modeling_llama import LlamaForCausalLM
    from gptqmodel.quantization import AWQConfig
    from gptqmodel.utils.backend import BACKEND

    torch.manual_seed(7)
    config = LlamaConfig(vocab_size=128, hidden_size=64, intermediate_size=128,
                         num_attention_heads=4, num_key_value_heads=4, num_hidden_layers=2)
    config._attn_implementation = "eager"
    model = LlamaForCausalLM(config).half().eval()
    model.save(tmp_path / "dense")
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(WordLevel({str(i): i for i in range(128)}, unk_token="0")),
        unk_token="0", pad_token="0")

    # The tiny model's tensors are below the normal pinned-copy threshold;
    # force the staged host transfer so the regression path is exercised.
    monkeypatch.setattr(host_mod, "requires_pinned_d2h", lambda device: True)
    training = {"enabled": True, "initializer": "awq", "epochs": 1, "qk_steps": 2,
                "batch_size": 1, "microbatch_size": 1}
    quant_config = AWQConfig(bits=4, group_size=32, sym=False, placement=PlacementConfig(device=DEVICE.CUDA),
                             offload=OffloadConfig(enabled=False), gsq_training=training)
    wrapper = LlamaQModel(model=model, quantized=False, quantize_config=quant_config,
                          tokenizer=tokenizer, model_local_path=str(tmp_path / "dense"))
    wrapper.quantize(
        CalibrationConfig(
            dataset=[{"input_ids": list(range(1, 17))}],
            min_length=1,
        ),
        backend=BACKEND.TORCH,
    )

    assert wrapper.quantized
    # Both layers completed their staged fit and post_quantize.
    assert len(quant_config.meta["gsq_training_runs"]) == 2
    assert all(torch.isfinite(torch.tensor(run["stages"]["attention"]["hard_loss_after"]))
               for run in quant_config.meta["gsq_training_runs"])


@pytest.mark.parametrize("method,bits,initializer", [
    ("gptq", 2, "gptq"), ("gptq", 3, "gptq"), ("gptq", 4, "gptq"),
    ("gptq", 4, "rtn"), ("awq", 4, "awq"),
])
def test_staged_llama_checkpoint_roundtrip(tmp_path, monkeypatch, method, bits, initializer):
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from transformers import PreTrainedTokenizerFast

    from gptqmodel import DtypeConfig, EagerAttn, GPTQModel, PlacementConfig
    from gptqmodel.models._const import DEVICE
    from gptqmodel.models.definitions.llama import LlamaQModel
    from gptqmodel.models.ports.native.llama.configuration_llama import LlamaConfig
    from gptqmodel.models.ports.native.llama.modeling_llama import LlamaForCausalLM
    from gptqmodel.nn_modules.qlinear.torch import TorchLinear
    from gptqmodel.nn_modules.qlinear.torch_awq import AwqTorchLinear
    from gptqmodel.quantization import FORMAT, AWQConfig, GPTQConfig
    from gptqmodel.utils.backend import BACKEND

    torch.manual_seed(7)
    config = LlamaConfig(vocab_size=128, hidden_size=64, intermediate_size=128,
                         num_attention_heads=4, num_key_value_heads=4, num_hidden_layers=2)
    config._attn_implementation = "eager"
    model = LlamaForCausalLM(config).half().eval()
    attention_names = ("self_attn.q", "self_attn.k", "self_attn.v", "self_attn.out")
    dense_attention = [
        {f"{name}.weight": layer.get_submodule(name).weight.detach().clone() for name in attention_names}
        for layer in model.model.layers
    ]
    from gptqmodel import CalibrationConfig
    from gptqmodel.quantization import gsq_training as gsq_mod

    original_loss = gsq_mod.reconstruction_stage_loss
    checked_stages = set()

    def check_dense_teacher(stage, args, kwargs, *, student_weights, teacher_weights=None, output_mask=None):
        stage_name = "attention" if len(student_weights) == 2 else "mlp"
        assert stage_name in ("attention", "mlp")
        assert teacher_weights is not None
        assert set(teacher_weights) == set(dense_attention[0])
        if method == "gptq":
            assert any(all(torch.equal(teacher_weights[name], layer[name]) for name in layer)
                       for layer in dense_attention)
        checked_stages.add(stage_name)
        return original_loss(stage, args, kwargs, student_weights=student_weights,
                             teacher_weights=teacher_weights, output_mask=output_mask)

    monkeypatch.setattr(gsq_mod, "reconstruction_stage_loss", check_dense_teacher)
    model.save(tmp_path / "dense")
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(WordLevel({str(i): i for i in range(128)}, unk_token="0")),
        unk_token="0", pad_token="0")
    training = {"enabled": True, "initializer": initializer, "epochs": 1, "qk_steps": 2,
                    "batch_size": 1, "microbatch_size": 1}
    if method == "gptq":
        quant_config = GPTQConfig(bits=bits, group_size=32, format=FORMAT.GPTQ_V2,
                                  act_group_aware=False, placement=PlacementConfig(device=DEVICE.CPU), offload=OffloadConfig(enabled=False),
                                  gsq_training=training)
    else:
        quant_config = AWQConfig(bits=4, group_size=32, sym=False, placement=PlacementConfig(device=DEVICE.CPU),
                                 offload=OffloadConfig(enabled=False), gsq_training=training)
    wrapper = LlamaQModel(model=model, quantized=False, quantize_config=quant_config,
                          tokenizer=tokenizer, model_local_path=str(tmp_path / "dense"))
    wrapper.quantize(
        CalibrationConfig(
            dataset=[{"input_ids": list(range(1, 17))}],
            min_length=1,
        ),
        backend=BACKEND.TORCH,
    )
    assert checked_stages == {"attention", "mlp"}
    assert wrapper.quantized
    assert wrapper.quantize_config.gsq_training.enabled
    packed_type = TorchLinear if method == "gptq" else AwqTorchLinear
    for layer in wrapper.model.model.layers:
        for name in ("self_attn.q", "self_attn.k", "self_attn.v", "self_attn.out",
                     "mlp.gate", "mlp.up", "mlp.down"):
            assert isinstance(layer.get_submodule(name), packed_type)
    if method == "awq":
        assert len(quant_config.meta["gsq_training_runs"]) == 2
        runs = quant_config.meta["gsq_training_runs"]
    else:
        assert len(wrapper.gsq_training_run["blocks"]) == 2
        runs = wrapper.gsq_training_run["blocks"]
    for block in runs:
        assert set(block["stages"]) == {"self_attn.q", "self_attn.k", "attention", "mlp"}
        for stage in block["stages"].values():
            assert math.isfinite(stage["hard_loss_before"])
            assert math.isfinite(stage["hard_loss_after"])

    ids = torch.tensor([[1, 2, 3]])
    with torch.no_grad():
        before = wrapper.model(ids, use_cache=False).logits
    wrapper.save(str(tmp_path / "quantized"))
    loaded = GPTQModel.load(str(tmp_path / "quantized"), backend=BACKEND.TORCH,
                            placement=PlacementConfig(device="cpu"), dtypes=DtypeConfig(compute=torch.float16), attn=EagerAttn())
    assert loaded.quantize_config.gsq_training.to_dict() == wrapper.quantize_config.gsq_training.to_dict()
    with torch.no_grad():
        after = loaded.model(ids, use_cache=False).logits
    torch.testing.assert_close(after, before, rtol=0, atol=0)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_staged_export_keeps_the_model_dtype(dtype):
    """Export must not cast a model whose packed blocks already ran forwards.

    A BF16 value outside the FP16 range (70000) used to become ``inf`` when
    export forced the whole model to FP16.
    """
    from gptqmodel.looper import gsq_training_model as staged
    from gptqmodel.models.ports.native.llama.configuration_llama import LlamaConfig
    from gptqmodel.models.ports.native.llama.modeling_llama import LlamaForCausalLM

    torch.manual_seed(7)
    config = LlamaConfig(vocab_size=128, hidden_size=64, intermediate_size=128,
                         num_attention_heads=4, num_key_value_heads=4, num_hidden_layers=2)
    config._attn_implementation = "eager"
    model = LlamaForCausalLM(config).to(dtype=dtype).eval()
    if dtype is torch.bfloat16:
        with torch.no_grad():
            model.model.token_embedding.weight[0, 0] = 70000.0
    stored = model.model.token_embedding.weight[0, 0].item()
    run = staged.quantize_llama_gsq_model(model, [{"input_ids": list(range(1, 17))}], bits=4, group_size=32)
    ids = torch.tensor([[1, 2, 3]])
    with torch.no_grad():
        before = model(ids, use_cache=False).logits

    staged.prepare_llama_gsq_export(model, run)

    assert {p.dtype for p in model.parameters()} == {dtype}
    assert model.model.token_embedding.weight[0, 0].item() == stored
    with torch.no_grad():
        after = model(ids, use_cache=False).logits
    assert after.dtype == dtype
    torch.testing.assert_close(after, before, rtol=0, atol=0)
