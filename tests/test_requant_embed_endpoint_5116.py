# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""A requantized embedding must run in-session, on the model device and dtype.

#5116: the requantize loop packs on CPU and a quantized embedding returns the
dtype of its scales (FP16 for GPTQ), so a BF16 model received FP16 embeddings
and the in-session forward failed on a device mismatch before any layer ran.
"""

import tempfile
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from gptqmodel import BACKEND, CalibrationConfig, DtypeConfig, GPTQModel, OffloadConfig, PlacementConfig, QuantizeEmbed
from gptqmodel.models._const import DEVICE
from gptqmodel.models.base import rehome_quantized_kernel
from gptqmodel.nn_modules.qlinear import BaseQuantLinear
from gptqmodel.nn_modules.qlinear._awq_decode import AwqDecodeRangeMixin
from gptqmodel.nn_modules.qlinear.marlin_awq import AwqMarlinLinear
from gptqmodel.nn_modules.qlinear.torch import TorchQuantEmbeddings
from gptqmodel.nn_modules.qlinear.torch_awq import AwqTorchLinear
from gptqmodel.quantization import FORMAT, METHOD
from gptqmodel.quantization.config import AWQConfig, QuantizeConfig
from gptqmodel.utils.device import get_device


IN_FEATURES = 64
OUT_FEATURES = 128
GROUP_SIZE = 32


class _CudaOnlyAwqMarlin(AwqDecodeRangeMixin, AwqMarlinLinear):
    """CPU stand-in for the ``AwqMarlinLinear`` a CUDA load selects.

    The test retags an ``AwqTorchLinear`` module, so its buffers stay in the
    AWQ GEMM checkpoint layout and no Marlin repack has run. The portable
    forward lets the calibration replay execute on this CPU runner; the real
    repacked runtime layout is covered by the refusal test below.
    """

    forward = AwqTorchLinear.forward
    _dequantize_weight_for_inference = AwqTorchLinear._dequantize_weight_for_inference
    _scales_for_compute = AwqTorchLinear._scales_for_compute
    _bias_for_compute = AwqTorchLinear._bias_for_compute


def _packed_embedding(*, force_row_decode: bool = False) -> TorchQuantEmbeddings:
    torch.manual_seed(0)
    module = TorchQuantEmbeddings(
        bits=4,
        group_size=GROUP_SIZE,
        sym=True,
        desc_act=False,
        in_features=IN_FEATURES,
        out_features=OUT_FEATURES,
        bias=False,
        format=FORMAT.GPTQ_V2,
    )
    dense = torch.nn.Linear(IN_FEATURES, OUT_FEATURES, bias=False, dtype=torch.float16)
    groups = IN_FEATURES // GROUP_SIZE
    module.pack(
        dense,
        torch.full((OUT_FEATURES, groups), 1 / 128, dtype=torch.float16),
        torch.full((OUT_FEATURES, groups), 1 << 3, dtype=torch.int32),
        torch.arange(IN_FEATURES, dtype=torch.int32) // GROUP_SIZE,
    )
    module.post_init()
    if force_row_decode:
        # Force the row-decode branch for this small fixture.
        module.EMBEDDING_ROW_DECODE_MIN_TABLE_BYTES = 0
        module.EMBEDDING_ROW_DECODE_VOCAB_DIVISOR = 1
    return module.eval()


@pytest.mark.parametrize("force_row_decode", [False, True], ids=["whole_table", "row_decode"])
def test_embedding_forward_returns_the_recorded_output_dtype(force_row_decode):
    """The embedding emits the model dtype, not the checkpoint scale dtype."""

    module = _packed_embedding(force_row_decode=force_row_decode)
    # One output dtype per module (contracts/kernel/forward-dtype.md): record
    # BF16 on a second module before its first forward.
    converted_module = _packed_embedding(force_row_decode=force_row_decode)
    converted_module.set_embedding_output_dtype(torch.bfloat16)
    ids = torch.randint(0, IN_FEATURES, (2, 8), dtype=torch.int64)
    if force_row_decode:
        assert module._embedding_row_decode_eligible(ids)
        assert converted_module._embedding_row_decode_eligible(ids)

    with torch.inference_mode():
        default = module(ids)
        converted = converted_module(ids)
        empty = converted_module(torch.empty((0, 4), dtype=torch.int64))
    module = converted_module

    with pytest.raises(RuntimeError, match="build a replacement module"):
        converted_module.set_embedding_output_dtype(torch.float16)

    assert default.dtype == torch.float16
    assert module.embedding_output_dtype() is torch.bfloat16
    assert converted.dtype == torch.bfloat16
    # Only the visible dtype changes; the dequantized values are the same.
    assert torch.equal(converted, default.to(torch.bfloat16))
    assert empty.dtype == torch.bfloat16
    assert empty.shape == (0, 4, OUT_FEATURES)


def _tiny_llama_dir() -> str:
    from tokenizers import Tokenizer, models, pre_tokenizers, trainers
    from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

    torch.manual_seed(0)
    path = tempfile.mkdtemp(prefix="requant_embed_5116_")
    LlamaForCausalLM(
        LlamaConfig(
            vocab_size=128,
            hidden_size=64,
            intermediate_size=96,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            max_position_embeddings=128,
        )
    ).save_pretrained(path)

    specials = ["<s>", "</s>", "<unk>", "<pad>"]
    tok = Tokenizer(models.WordLevel(unk_token="<unk>"))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    tok.add_special_tokens(specials)
    tok.train_from_iterator(
        ["the quick brown fox jumps over the lazy dog"] * 20,
        trainer=trainers.WordLevelTrainer(special_tokens=specials, vocab_size=128),
    )
    PreTrainedTokenizerFast(tokenizer_object=tok, pad_token="<pad>").save_pretrained(path)
    return path


def _calibration_texts(count: int = 8):
    return [
        " ".join(["the quick brown fox jumps over the lazy dog"] * (1 + index % 3))
        for index in range(count)
    ]


def _quantized_checkpoint() -> str:
    source = _tiny_llama_dir()
    output = str(Path(tempfile.mkdtemp(prefix="requant_embed_5116_q_")) / "quantized")
    model = GPTQModel.load(source, quantization=QuantizeConfig(bits=4, group_size=32), placement=PlacementConfig(device="cpu"))
    model.quantize(CalibrationConfig(dataset=_calibration_texts(), batch_size=2))
    model.save(output)
    return output


def _awq_quantized_checkpoint() -> str:
    source = _tiny_llama_dir()
    output = str(Path(tempfile.mkdtemp(prefix="requant_embed_5116_awq_")) / "quantized")
    model = GPTQModel.load(
        source,
        quantization=QuantizeConfig(bits=4, group_size=32, method=METHOD.AWQ, format=FORMAT.GEMM),
        placement=PlacementConfig(device="cpu"),
    )
    model.quantize(CalibrationConfig(dataset=_calibration_texts(), batch_size=2))
    model.save(output)
    return output


def _requantize_input(model, *, device):
    _set_endpoint_dynamic(model)
    model.requantize(
        CalibrationConfig(dataset=_calibration_texts(), batch_size=2),
        embed=QuantizeEmbed.INPUT,
    )
    return torch.tensor([[4, 5, 6, 7]], device=device)


def _set_endpoint_dynamic(model):
    dynamic = dict(model.quantize_config.dynamic or {})
    for name in (model.get_input_embeddings_name(), model.get_output_embeddings_name() or model.lm_head):
        dynamic[name] = {"bits": 4, "group_size": 32, "sym": True, "desc_act": False}
    model.quantize_config.dynamic = dynamic


def _prompt_on_model_device(model):
    device = next(iter(model.get_input_embeddings().state_dict().values())).device
    return model.tokenizer("The capital of France is", return_tensors="pt").to(device)


def test_requantize_input_embedding_keeps_bf16_and_runs_in_session():
    """A bf16 model keeps a bf16 residual stream and can forward in-session."""

    checkpoint = _quantized_checkpoint()
    model = GPTQModel.load(checkpoint, placement=PlacementConfig(device="cpu"), dtypes=DtypeConfig(compute=torch.bfloat16))
    ids = _requantize_input(model, device="cpu")

    embedding = model.get_input_embeddings()
    assert isinstance(embedding, TorchQuantEmbeddings)
    assert embedding.embedding_output_dtype() is torch.bfloat16

    with torch.inference_mode():
        embedded = embedding(ids)
        logits = model.model(input_ids=ids).logits
    assert embedded.dtype == torch.bfloat16
    assert logits.dtype == torch.bfloat16
    assert torch.isfinite(logits).all()

    saved = str(Path(tempfile.mkdtemp(prefix="requant_embed_5116_r_")) / "requantized")
    model.save(saved)
    reloaded = GPTQModel.load(saved, placement=PlacementConfig(device="cpu"), dtypes=DtypeConfig(compute=torch.bfloat16))
    with torch.inference_mode():
        reloaded_logits = reloaded.model(input_ids=ids).logits
    assert reloaded_logits.dtype == torch.bfloat16
    assert torch.isfinite(reloaded_logits).all()


def test_requantize_output_rehomes_a_cuda_only_awq_kernel_before_replay():
    """A CPU endpoint must not keep the accelerator kernel a load selected.

    ``GPTQModel.load`` on an accelerator selects ``AwqMarlinLinear``; the
    requantize loop then returns every packed layer to CPU, and the old
    post-loop probe required the loaded kernel to run there. The model was
    restored to its real placement only after that check, so the run failed
    after the whole replay (#6197). Resolve and switch the kernel up front.

    This CPU runner cannot execute the native Marlin kernel, so the loaded
    ``AwqTorchLinear`` module is retagged to the Marlin class with its
    checkpoint-layout buffers and the portable forward. The retagged class
    still declares CUDA only, which is the condition that failed.
    """

    checkpoint = _awq_quantized_checkpoint()
    model = GPTQModel.load(checkpoint, placement=PlacementConfig(device="cpu"), backend=BACKEND.AWQ_TORCH)
    modules = [
        module for module in model.model.modules() if isinstance(module, BaseQuantLinear)
    ]
    assert modules
    assert all(type(module) is AwqTorchLinear for module in modules)
    for module in modules:
        module.__class__ = _CudaOnlyAwqMarlin
    model.qlinear_kernel = _CudaOnlyAwqMarlin

    model.requantize(
        CalibrationConfig(dataset=_calibration_texts(), batch_size=2),
        embed=QuantizeEmbed.OUTPUT,
    )

    modules = [
        module for module in model.model.modules() if isinstance(module, BaseQuantLinear)
    ]
    assert all(DEVICE.CPU in module.CONSTRAINTS.devices for module in modules)
    assert all(type(module) is AwqTorchLinear for module in modules)
    with torch.inference_mode():
        logits = model.model(input_ids=torch.tensor([[4, 5, 6, 7]])).logits
    assert logits.shape == (1, 4, 128)
    assert torch.isfinite(logits).all()


def test_requantize_uses_the_recorded_placement_not_the_post_loop_probe(monkeypatch):
    """The loop's post-quantize probe is not the model's final placement.

    On the reporter's CUDA model the probe reported CPU after the replay even
    though ``_rehome_requantized_endpoints`` restored CUDA. This CPU runner
    cannot hold CUDA tensors, so the probe is made to report CUDA for a
    CPU-resident model; the recorded placement must still win, otherwise the
    layers are judged against a device the model never occupies (#6197).
    """

    checkpoint = _awq_quantized_checkpoint()
    model = GPTQModel.load(checkpoint, placement=PlacementConfig(device="cpu"), backend=BACKEND.AWQ_TORCH_ATEN)
    modules = [
        module for module in model.model.modules() if isinstance(module, BaseQuantLinear)
    ]
    assert modules
    assert all(DEVICE.CPU in module.CONSTRAINTS.devices for module in modules)
    assert all(DEVICE.CUDA not in module.CONSTRAINTS.devices for module in modules)
    for module in modules:
        monkeypatch.setattr(module, "runtime_device", lambda: torch.device("cuda:0"))

    model.requantize(
        CalibrationConfig(dataset=_calibration_texts(), batch_size=2),
        embed=QuantizeEmbed.OUTPUT,
    )

    with torch.inference_mode():
        logits = model.model(input_ids=torch.tensor([[4, 5, 6, 7]])).logits
    assert logits.shape == (1, 4, 128)
    assert torch.isfinite(logits).all()


def test_rehome_refuses_a_marlin_runtime_layout_module():
    """A repacked Marlin module must not be reinterpreted as Torch AWQ.

    Marlin rewrites its packed buffers into a kernel-private layout. The
    portable kernel reads the checkpoint layout, so switching a repacked
    module would silently produce wrong numbers; requantize must reject it
    instead of doing the replay first.
    """

    module = AwqTorchLinear(
        bits=4,
        group_size=GROUP_SIZE,
        sym=True,
        desc_act=False,
        in_features=IN_FEATURES,
        out_features=OUT_FEATURES,
        bias=False,
        pack_dtype=torch.int32,
        register_buffers=True,
    )
    module.__class__ = _CudaOnlyAwqMarlin
    # The flag Marlin's post_init sets after repacking the buffers.
    module._marlin_repacked = True
    tree = torch.nn.Module()
    tree.proj = module
    fake_model = SimpleNamespace(
        model=tree,
        quantize_config=AWQConfig(
            bits=4, format="gemm", group_size=GROUP_SIZE, offload=OffloadConfig(enabled=False)
        ),
        qlinear_kernel=_CudaOnlyAwqMarlin,
    )

    with pytest.raises(RuntimeError, match="reload the saved checkpoint"):
        rehome_quantized_kernel(fake_model, device=torch.device("cpu"))

    assert type(module) is _CudaOnlyAwqMarlin


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="requires two accelerator ordinals")
@pytest.mark.parametrize("resident_hook", [False, True], ids=["hookless", "resident-hook"])
def test_pre_head_norm_preserves_the_replay_batch_devices(tmp_path, resident_hook):
    from gptqmodel.utils.offload import offload_to_disk
    from gptqmodel.weight_loader import AlignDevicesHook, add_hook_to_module

    model = GPTQModel.load(_quantized_checkpoint(), placement=PlacementConfig(device="cuda:0"), backend=BACKEND.TORCH)
    norm = model.model.model.norm
    weight = norm.weight.detach().cpu().clone()
    expected_dtype = weight.dtype
    devices = (torch.device("cuda:1"), torch.device("cpu"))
    values = torch.arange(1, 3 * weight.numel() + 1, dtype=torch.float32).reshape(1, 3, -1)
    rows = [[(values * (index + 1)).to(device=device, dtype=expected_dtype)] for index, device in enumerate(devices)]
    expected = []
    for batch in rows:
        x = batch[0].cpu().float()
        inverse_rms = (x.square().mean(dim=-1, keepdim=True) + norm.variance_epsilon).rsqrt()
        expected.append(weight * (x * inverse_rms).to(expected_dtype))

    if resident_hook:
        hook = AlignDevicesHook(execution_device=devices[0])
        add_hook_to_module(norm, hook)
        offload_to_disk(model=model.model, module=norm, disk_path=str(tmp_path), module_name="model.norm")
        assert norm.weight.device.type == "cpu"
        assert hook.execution_device == devices[0]

    observed = []

    def record_placement(module, args):
        observed.append((module.weight.device, args[0].device, args[0].dtype))

    handle = norm.register_forward_pre_hook(record_placement)
    try:
        with torch.inference_mode():
            actual = model.lm_head_pre_quantize_generate_hook(rows)
    finally:
        handle.remove()

    for index, batch in enumerate(actual):
        assert batch[0].device == devices[index]
        assert batch[0].dtype == expected_dtype
        torch.testing.assert_close(batch[0].cpu(), expected[index], rtol=0, atol=0)
    assert len(observed) == len(rows)
    assert all(weight_device == (devices[0] if resident_hook else torch.device("cuda:0"))
               for weight_device, _, _ in observed)
    assert all(dtype == expected_dtype for _, _, dtype in observed)
    assert norm.weight.device.type == "cpu"
    assert norm.weight.dtype == expected_dtype
    if resident_hook:
        assert hook.execution_device == devices[0]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="default checkpoint dispatch requires CUDA")
@pytest.mark.parametrize(
    "mode",
    [QuantizeEmbed.OUTPUT, QuantizeEmbed.BOTH],
    ids=["output", "both"],
)
def test_requantize_default_loaded_checkpoint_runs_in_session(tmp_path, mode):
    """A default ``GPTQModel.load(path)`` must rehome the real packed payload.

    The CPU-only ``qzeros_format`` marker is the first buffer, so the old
    ``get_device(module)`` snapshot recorded CPU for a CUDA-resident kernel and
    the post-run rehome left every decoder layer on CPU (#6132).
    """

    checkpoint = _quantized_checkpoint()
    model = GPTQModel.load(checkpoint)
    q_proj = model.model.model.layers[0].self_attn.q

    assert q_proj.qweight.device.type == "cuda"
    marker = q_proj._buffers.get("qzeros_format")
    if marker is not None and marker.device.type == "cpu":
        assert get_device(q_proj).type == "cpu"

    _set_endpoint_dynamic(model)
    model.requantize(
        CalibrationConfig(dataset=_calibration_texts(), batch_size=2),
        embed=mode,
    )

    q_proj = model.model.model.layers[0].self_attn.q
    assert all(buffer.device.type == "cuda" for buffer in q_proj.buffers())
    prompt = _prompt_on_model_device(model)
    generated = model.generate(prompt, max_new_tokens=4, do_sample=False)
    assert generated.shape[0] == 1
    assert generated.shape[-1] > prompt["input_ids"].shape[-1]

    output = tmp_path / f"requantized_{mode.value}"
    model.save(str(output))
    del model
    torch.cuda.empty_cache()

    reloaded = GPTQModel.load(str(output), placement=PlacementConfig(device="cuda:0"))
    prompt = _prompt_on_model_device(reloaded)
    generated = reloaded.generate(prompt, max_new_tokens=4, do_sample=False)
    assert generated.shape[0] == 1
    assert generated.shape[-1] > prompt["input_ids"].shape[-1]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="default checkpoint dispatch requires CUDA")
def test_requantize_keeps_a_resident_dispatch_hook_module_in_place():
    """Input capture must not move a hooked module off its execution device.

    With a layer-wise device map the embedding carries an accelerate hook that
    moves inputs to its execution device. Materializing the embedding on CPU
    split that forward across two devices (#6132).
    """

    from gptqmodel.weight_loader import AlignDevicesHook, add_hook_to_module, remove_hook_from_module

    checkpoint = _quantized_checkpoint()
    model = GPTQModel.load(checkpoint)
    embedding = model.get_input_embeddings()
    execution_device = embedding.weight.device
    add_hook_to_module(
        embedding,
        AlignDevicesHook(
            execution_device,
            io_same_device=True,
            place_submodules=False,
        ),
    )
    try:
        _set_endpoint_dynamic(model)
        model.requantize(
            CalibrationConfig(dataset=_calibration_texts(), batch_size=2),
            embed=QuantizeEmbed.OUTPUT,
        )

        assert embedding.weight.device == execution_device
        prompt = _prompt_on_model_device(model)
        generated = model.generate(prompt, max_new_tokens=4, do_sample=False)
        assert generated.shape[0] == 1
        assert generated.shape[-1] > prompt["input_ids"].shape[-1]
    finally:
        remove_hook_from_module(embedding, recurse=False)


@pytest.mark.parametrize(
    "mode",
    [QuantizeEmbed.INPUT, QuantizeEmbed.OUTPUT, QuantizeEmbed.BOTH],
    ids=["input", "output", "both"],
)
def test_requantized_endpoints_can_be_resaved(mode):
    """A loaded checkpoint with a quantized endpoint must be savable again (#5207).

    Every load pins one kernel: automatic selection may pick a different int4
    kernel on reload (``TorchAtenLinear`` vs ``TorchLinear``), whose
    accumulation order rounds bf16 logits one step apart. With one kernel the
    in-session, reloaded and re-saved models must agree exactly.
    """

    checkpoint = _quantized_checkpoint()
    model = GPTQModel.load(checkpoint, placement=PlacementConfig(device="cpu"), dtypes=DtypeConfig(compute=torch.bfloat16), backend=BACKEND.TORCH)
    dynamic = dict(model.quantize_config.dynamic or {})
    for name in (model.get_input_embeddings_name(), model.get_output_embeddings_name() or model.lm_head):
        dynamic[name] = {"bits": 4, "group_size": 32, "sym": True, "desc_act": False}
    model.quantize_config.dynamic = dynamic
    model.requantize(
        CalibrationConfig(dataset=_calibration_texts(), batch_size=2),
        embed=mode,
    )
    ids = torch.tensor([[4, 5, 6, 7]])

    first = str(Path(tempfile.mkdtemp(prefix="requant_embed_5116_s1_")) / "first")
    model.save(first)
    with torch.inference_mode():
        expected = model.model(input_ids=ids).logits

    reloaded = GPTQModel.load(first, placement=PlacementConfig(device="cpu"), dtypes=DtypeConfig(compute=torch.bfloat16), backend=BACKEND.TORCH)
    # The re-save shell used to rebuild dense endpoints and then fail with
    # "does not provide tensors for model.embed_tokens.weight / lm_head.weight".
    second = str(Path(tempfile.mkdtemp(prefix="requant_embed_5116_s2_")) / "second")
    reloaded.save(second)

    again = GPTQModel.load(second, placement=PlacementConfig(device="cpu"), dtypes=DtypeConfig(compute=torch.bfloat16), backend=BACKEND.TORCH)
    with torch.inference_mode():
        actual = again.model(input_ids=ids).logits
    assert actual.dtype == torch.bfloat16
    assert torch.equal(actual, expected)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required for the placement check")
def test_requantize_restores_the_endpoint_device(tmp_path):
    """The requantized endpoint runs on the device the loaded model occupies."""

    checkpoint = _quantized_checkpoint()
    model = GPTQModel.load(checkpoint, placement=PlacementConfig(plan="cuda:0"), dtypes=DtypeConfig(compute=torch.bfloat16))
    rotary_devices = []

    def check_rotary_device(module, args):
        hidden, positions = args
        rotary_devices.append((hidden.device, positions.device, module.inv_freq.device))

    handle = model.model.model.rotary_emb.register_forward_pre_hook(check_rotary_device)
    try:
        ids = _requantize_input(model, device="cuda:0")
    finally:
        handle.remove()
    assert rotary_devices
    assert all(hidden == position == frequencies == ids.device for hidden, position, frequencies in rotary_devices)

    embedding = model.get_input_embeddings()
    assert isinstance(embedding, TorchQuantEmbeddings)
    assert get_device(embedding).type == "cuda"
    assert embedding.embedding_output_dtype() is torch.bfloat16

    with torch.inference_mode():
        logits = model.model(input_ids=ids).logits
    assert logits.dtype == torch.bfloat16
    assert torch.isfinite(logits).all()

    output = tmp_path / "requantized"
    model.save(output)
    restored = GPTQModel.load(str(output), placement=PlacementConfig(plan="cuda:0"), dtypes=DtypeConfig(compute=torch.bfloat16))
    torch.testing.assert_close(
        restored.get_input_embeddings().state_dict(), embedding.state_dict(), rtol=0, atol=0,
    )
    with torch.inference_mode():
        restored_logits = restored.model(input_ids=ids).logits
    torch.testing.assert_close(restored_logits, logits, rtol=0, atol=0)
