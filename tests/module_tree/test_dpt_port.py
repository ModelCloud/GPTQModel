# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import hashlib
import json
from pathlib import Path

import pytest
import torch
from PIL import Image
from safetensors import safe_open

from gptqmodel import (
    BACKEND,
    AWQConfig,
    CalibrationConfig,
    DtypeConfig,
    EagerAttn,
    GPTQConfig,
    GPTQModel,
    HubConfig,
    PlacementConfig,
    SDPAttn,
)
from gptqmodel.models.auto import select_model_definition
from gptqmodel.models.definitions.dpt import DPTQModel, DPTSegmentationQModel
from gptqmodel.models.local import local_model_loader_for_config
from gptqmodel.models.module_plan import ModulePlan
from gptqmodel.models.ports.dpt.checkpoint import checkpoint_key, normalize_checkpoint_state, segmentation_key
from gptqmodel.models.ports.dpt.configuration import DPTConfig
from gptqmodel.models.ports.dpt.modeling import DPTForDepthEstimation, DPTForSemanticSegmentation
from gptqmodel.models.ports.native.auto import NativeForDepthEstimation, NativeForSemanticSegmentation, NativeProcessor


_FIXTURE = Path(__file__).resolve().parent.parent / "fixtures/ports/dpt"
_PROJECTIONS = {"self_attn.q", "self_attn.k", "self_attn.v", "self_attn.out", "mlp.up", "mlp.down"}
_TINY = {
    "hidden_size": 32, "num_hidden_layers": 4, "num_attention_heads": 4, "intermediate_size": 64,
    "image_size": 64, "patch_size": 16, "backbone_out_indices": [0, 1, 2, 3],
    "neck_hidden_sizes": [8, 8, 12, 16], "fusion_hidden_size": 12,
}


@pytest.mark.parametrize(("folder", "definition", "model_class", "count", "digest"), [
    ("", DPTQModel, DPTForDepthEstimation, 458, "4ba4a5e9a3ac24fc140a30c99aef8e60e381dd98b164a662540f19d60c3c2242"),
    ("ade", DPTSegmentationQModel, DPTForSemanticSegmentation, 524, "4dc12d0744c05254bb1fb23011224167fb88122f77d5fc51301bfcce7ce49e34"),
])
def test_released_inventory_and_vit_plan(folder, definition, model_class, count, digest):
    config = DPTConfig.load(_FIXTURE / folder)
    assert select_model_definition("dpt", config) is definition
    assert local_model_loader_for_config(config.to_dict()) is definition.loader
    with torch.device("meta"):
        model = model_class(config)
    inventory = sorted((key, list(tensor.shape)) for key, tensor in model.state_dict().items())
    # Hash the owner names and shapes from the released safetensors header after checkpoint-key translation.
    assert len(inventory) == count
    assert hashlib.sha256(json.dumps(inventory, separators=(",", ":")).encode()).hexdigest() == digest
    plan = ModulePlan.from_tree(definition.module_tree)
    wrapper = object.__new__(definition)
    assert len(model.vit.encoder.layers) == 24
    for layer in model.vit.encoder.layers:
        owners = {key.rpartition(".")[0] for key in layer.state_dict()}
        assert all(plan.find(owner) is not None for owner in owners)
        assert {owner for owner in owners if plan.find(owner).quantize} == _PROJECTIONS
        assert wrapper.awq_fold_declarations(layer) == []


@pytest.mark.parametrize("implementation", ["eager", "sdpa"])
@torch.inference_mode()
def test_pixels_interpolated_tokens_and_depth_match_reference(implementation):
    oracle = pytest.importorskip("transformers", minversion="5.26.0")
    reference = oracle.AutoModelForDepthEstimation.from_config(
        oracle.DPTConfig(**_TINY), attn_implementation="eager",
    ).eval()
    model = DPTForDepthEstimation(DPTConfig(**_TINY, attn_implementation=implementation)).eval()
    state = normalize_checkpoint_state(reference.state_dict())
    unused = {f"neck.fusion.0.skip_residual.conv{i}.{leaf}" for i in (1, 2) for leaf in ("weight", "bias")}
    assert state.keys() - model.state_dict().keys() == unused
    model.load_state_dict({k: v for k, v in state.items() if k not in unused}, strict=True)

    pixels = torch.randn(2, 3, 96, 96, generator=torch.Generator().manual_seed(21))
    expected = reference(pixels, output_hidden_states=True)
    actual = model(pixels, output_hidden_states=True)
    assert actual.predicted_depth.shape == (2, 96, 96)
    torch.testing.assert_close(actual.predicted_depth, expected.predicted_depth, rtol=3e-5, atol=1e-7)
    for native, external in zip(actual.hidden_states, expected.hidden_states, strict=True):
        torch.testing.assert_close(native, external, rtol=1e-5, atol=1e-6)

    image = Image.new("RGB", (121, 77), (153, 91, 33))
    geometry = {"height": 64, "width": 96}
    processor = oracle.DPTImageProcessor.from_pretrained(_FIXTURE, local_files_only=True)
    native_processor = NativeProcessor.load(_FIXTURE, local_files_only=True)
    torch.testing.assert_close(
        native_processor(image, size=geometry).pixel_values,
        processor(image, size=geometry, return_tensors="pt").pixel_values,
        rtol=0, atol=0,
    )
    restored = native_processor.post_process_depth_estimation(actual, [(17, 19), (1, 4)])
    target = processor.post_process_depth_estimation(expected, [(17, 19), (1, 4)])
    assert restored[1]["predicted_depth"].shape == (1, 4)
    for observed, requested, external in zip(restored, [(17, 19), (1, 4)], target, strict=True):
        torch.testing.assert_close(observed["predicted_depth"], external["predicted_depth"].reshape(requested))


_ADE = dict(_TINY, architectures=["DPTForSemanticSegmentation"], num_labels=5,
            use_batch_norm_in_fusion_residual=True, use_auxiliary_head=True)


@pytest.mark.parametrize("side", [80, 96])
@torch.inference_mode()
def test_segmentation_matches_reference(side):
    oracle = pytest.importorskip("transformers", minversion="5.26.0")
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(82)
        reference = oracle.DPTForSemanticSegmentation(oracle.DPTConfig(**_ADE, attn_implementation="eager")).eval()
        model = DPTForSemanticSegmentation(DPTConfig(**_ADE, attn_implementation="eager")).eval()
        pixels = torch.randn(2, 3, side, side)
    state = normalize_checkpoint_state(reference.state_dict(), translate=segmentation_key)
    skipped = {name for name in state if name.startswith("neck.fusion.0.skip_residual.")}
    assert len(skipped) == 12
    model.load_state_dict({k: v for k, v in state.items() if k not in skipped}, strict=True)
    expected = reference(pixels, output_hidden_states=True)
    actual = model(pixels, output_hidden_states=True)
    assert actual.logits.shape == (2, 5, 96, 96)
    torch.testing.assert_close(actual.logits, expected.logits)
    torch.testing.assert_close(actual.hidden_states, expected.hidden_states)
    sizes = [(45, 27), (37, 41)]
    processor = NativeProcessor.load(_FIXTURE / "ade", local_files_only=True)
    external = oracle.DPTImageProcessor.from_pretrained(_FIXTURE / "ade", local_files_only=True)
    torch.testing.assert_close(
        processor.post_process_semantic_segmentation(actual, sizes),
        external.post_process_semantic_segmentation(expected, sizes),
    )
    with pytest.raises(ValueError, match="requested head"):
        DPTForDepthEstimation(model.config)
    with pytest.raises(ValueError, match="batch"):
        model(pixels[:0])


@pytest.fixture()
def tiny_release(tmp_path, request):
    segmentation = getattr(request, "param", False)
    cls, fields = (DPTForSemanticSegmentation, _ADE) if segmentation else (DPTForDepthEstimation, _TINY)
    source = tmp_path / "bundle/variants/small"
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(444)
        model = cls(DPTConfig(**fields, attn_implementation="eager")).eval().to(torch.bfloat16)
    state = model.state_dict()
    legacy = {
        "dpt.embeddings.patch_embeddings.projection.weight": "vit.embedder.patch_embedding.weight",
        "dpt.encoder.layer.0.attention.attention.query.weight": "vit.encoder.layers.0.self_attn.q.weight",
        "neck.reassemble_stage.readout_projects.2.0.weight": "neck.readouts.2.weight",
    }
    if segmentation:
        legacy.update({
            "neck.fusion_stage.layers.1.residual_layer1.batch_norm1.running_var": "neck.fusion.1.skip_residual.batch_norm1.running_var",
            "head.head.4.weight": "decode_head.classifier.weight",
            "auxiliary_head.head.4.weight": "auxiliary_head.classifier.weight",
        })
    else:
        legacy.update({
            "neck.fusion_stage.layers.1.residual_layer1.convolution1.bias": "neck.fusion.1.skip_residual.conv1.bias",
            "head.head.4.weight": "depth_head.conv3.weight",
        })
    for published, owner in legacy.items():
        assert (segmentation_key if segmentation else checkpoint_key)(published) == owner
        state[published] = state.pop(owner)
    model.save(source, state_dict=state)
    assets = _FIXTURE / "ade" if segmentation else _FIXTURE
    processor = json.loads((assets / "preprocessor_config.json").read_text())
    processor["size"] = {"height": 64, "width": 96}
    (source / "preprocessor_config.json").write_text(json.dumps(processor), encoding="utf-8")
    if segmentation:
        native = NativeForSemanticSegmentation.load(
            tmp_path / "bundle", subfolder="variants/small", local_files_only=True, dtype=torch.bfloat16,
        )
        torch.testing.assert_close(native.state_dict(), model.state_dict(), atol=0, rtol=0)
    return source, model


@torch.inference_mode()
def test_native_nested_processor_and_depth_load(tiny_release):
    source, expected = tiny_release
    bundle, subfolder = source.parents[1], "variants/small"
    proc = NativeProcessor.load(bundle, subfolder=subfolder, local_files_only=True)
    native = NativeForDepthEstimation.load(bundle, subfolder=subfolder, local_files_only=True, dtype=torch.bfloat16, attn_implementation="eager")
    wrapper = GPTQModel.load(bundle, placement=PlacementConfig(device="cpu"), hub=HubConfig(subfolder=subfolder, offline=True), attn=EagerAttn())
    pixels = proc(Image.new("RGB", (38, 29), (13, 119, 76)))
    assert wrapper.tokenizer is None
    assert wrapper.processor.image_processor.size == {"height": 64, "width": 96}
    torch.testing.assert_close(native.state_dict(), expected.state_dict(), rtol=0, atol=0)
    result = expected(**pixels).predicted_depth
    torch.testing.assert_close(native(**pixels).predicted_depth, result, rtol=0, atol=0)
    torch.testing.assert_close(wrapper(**pixels).predicted_depth, result, rtol=0, atol=0)


@pytest.mark.parametrize("tiny_release", [False, True], indirect=True, ids=["depth", "segmentation"])
@pytest.mark.parametrize("recipe", ["gptq", "awq"])
def test_calibration_save_and_reload_preserve_dense_dpt_owners(tiny_release, tmp_path, recipe):
    source, dense = tiny_release
    quant = (
        GPTQConfig(bits=4, group_size=-1, desc_act=False, fallback=None, placement=PlacementConfig(device="cpu"))
        if recipe == "gptq" else AWQConfig(bits=4, group_size=-1, sym=False, placement=PlacementConfig(device="cpu"))
    )
    opts = {"dtypes": DtypeConfig(compute=torch.bfloat16), "backend": BACKEND.TORCH,
            "hub": HubConfig(offline=True), "attn": SDPAttn()}
    working = GPTQModel.load(source, quantization=quant, **opts)
    random = torch.Generator().manual_seed(19)
    examples = [working.processor(torch.randint(0, 256, (3, 80, 106), generator=random, dtype=torch.uint8))
                for _ in range(4)]
    working.quantize(CalibrationConfig(dataset=examples, batch_size=1, min_length=1), backend=BACKEND.TORCH)

    dest = tmp_path / "packed"
    working.save(dest)
    paths = {f"vit.encoder.layers.{index}.{projection}"
             for index in range(4) for projection in _PROJECTIONS}
    with safe_open(dest / "model.safetensors", framework="pt") as tensors:
        assert {name.removesuffix(".qweight") for name in tensors.keys() if name.endswith(".qweight")} == paths
        for key, weight in dense.state_dict().items():
            if key.removesuffix(".weight") not in paths:
                torch.testing.assert_close(tensors.get_tensor(key), weight, rtol=0, atol=0)
    packed = GPTQModel.load(dest, placement=PlacementConfig(device="cpu"), **opts)
    assert packed.processor.image_processor.size == {"height": 64, "width": 96}
    held_out = Image.new("RGB", (92, 61), (15, 216, 143))
    with torch.inference_mode():
        field = "logits" if isinstance(dense, DPTForSemanticSegmentation) else "predicted_depth"
        before = working(**working.processor(held_out))[field]
        after = packed(**packed.processor(held_out))[field]
    assert after.dtype == torch.bfloat16 and after.isfinite().all()
    torch.testing.assert_close(after, before, atol=0, rtol=0)


@pytest.mark.parametrize("recipe", [GPTQConfig, AWQConfig])
def test_dpt_encoder_preserves_rectangular_tokens(tmp_path, recipe):
    from gptqmodel.models.ports.dpt.modeling import DPTModel

    config = DPTConfig(**_TINY, architectures=["DPTModel"], attn_implementation="eager")
    dense = DPTModel(config).eval().bfloat16()
    source = tmp_path / "encoder"
    state = dense.state_dict()
    state["embeddings.patch_embeddings.projection.weight"] = state.pop("embedder.patch_embedding.weight")
    state["dpt.layernorm.weight"] = state.pop("final_layernorm.weight")
    dense.save(source, state_dict=state)
    (source / "preprocessor_config.json").write_bytes((_FIXTURE / "preprocessor_config.json").read_bytes())
    opts = {"dtypes": DtypeConfig(compute=torch.bfloat16), "backend": BACKEND.TORCH,
                "hub": HubConfig(offline=True), "attn": EagerAttn()}
    cpu = PlacementConfig(device="cpu")
    pixels = torch.randn(2, 3, 64, 96, generator=torch.Generator().manual_seed(17)).bfloat16()
    loaded = GPTQModel.load(source, placement=cpu, **opts)
    with torch.inference_mode():
        actual = loaded.model(pixels).last_hidden_state
        assert actual.shape == (2, 25, 32)
        torch.testing.assert_close(actual, dense(pixels).last_hidden_state, atol=0, rtol=0)
    quant = recipe(bits=4, group_size=-1, placement=cpu, fallback=None)
    working = GPTQModel.load(source, quantization=quant, **opts)
    rows = [{"pixel_values": row} for row in pixels.chunk(2)]
    working.quantize(CalibrationConfig(dataset=rows, batch_size=1, min_length=1), backend=BACKEND.TORCH)
    dest = tmp_path / "packed"
    working.save(dest)
    with safe_open(dest / "model.safetensors", framework="pt") as tensors:
        assert {k for k in tensors.keys() if k.endswith(".qweight")} == {
            f"encoder.layers.{index}.{projection}.qweight" for index in range(4) for projection in _PROJECTIONS
        }
    packed = GPTQModel.load(dest, placement=cpu, **opts)
    with torch.inference_mode():
        torch.testing.assert_close(packed.model(pixels).last_hidden_state,
                                   working.model(pixels).last_hidden_state, atol=0, rtol=0)
