# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

import hashlib
import json
from pathlib import Path

import pytest
import torch
from PIL import Image

from gptqmodel import (
    BACKEND,
    AWQConfig,
    CalibrationConfig,
    DtypeConfig,
    GPTQConfig,
    GPTQModel,
    HubConfig,
    OffloadConfig,
    PlacementConfig,
    SDPAttn,
)
from gptqmodel.models.definitions.segformer import (
    SegformerClassificationQModel,
    SegformerFeaturesQModel,
    SegformerQModel,
    segformer_definition,
)
from gptqmodel.models.module_plan import ModulePlan
from gptqmodel.models.ports.native.auto import NativeForSemanticSegmentation, NativeModel
from gptqmodel.models.ports.segformer.checkpoint import checkpoint_key
from gptqmodel.models.ports.segformer.configuration import SegformerConfig
from gptqmodel.models.ports.segformer.modeling import (
    SegformerForImageClassification,
    SegformerForSemanticSegmentation,
    SegformerModel,
)
from gptqmodel.weight_loader import safe_open


_RELEASE = Path(__file__).parents[1] / "fixtures" / "ports" / "segformer"
_TINY = {"hidden_sizes": [8, 16, 32, 64], "num_attention_heads": [1, 2, 4, 4], "depths": [1, 1, 1, 2],
             "decoder_hidden_size": 16, "num_labels": 5}
_TARGETS = {"self_attn.q", "self_attn.k", "self_attn.v", "self_attn.out", "mlp.up", "mlp.down"}


@pytest.mark.parametrize(("release", "architecture", "definition", "count", "digest"), [
    (_RELEASE, SegformerForSemanticSegmentation, SegformerQModel, 208,
     "be26f4b18eb9fafb23999be15e9899e3acdf3d99a0992965314b204f0dd2db33"),
    (_RELEASE / "mit_b0", SegformerForImageClassification, SegformerClassificationQModel, 194,
     "aa293d303651888cd7fa05c3eb799b9be1155f6a600bdbcb8f19e84d0a9f5636"),
    (_RELEASE / "mit_b0", SegformerModel, SegformerFeaturesQModel, 192,
     "bec9de36109a3340b4d23aca27f1295bfad9d39120161f098fc7ac08a821a4b6"),
])
def test_segformer_b0_inventory(release, architecture, definition, count, digest):
    # The MiT fixture replaces the ImageNet label dictionaries with their count.
    config = SegformerConfig.load(release)
    if architecture is SegformerModel:
        config.architectures = ["SegformerModel"]
    assert segformer_definition(config.architectures) is definition
    with torch.device("meta"):
        model = architecture(config)
    owners = {name: list(value.shape) for name, value in model.state_dict().items()}
    assert len(owners) == count
    assert hashlib.sha256(json.dumps(owners, sort_keys=True).encode()).hexdigest() == digest
    plan = ModulePlan.from_tree(definition.module_tree)
    for layer in model.encoder.stages[3].layers:
        paths = {name.rsplit(".", 1)[0] for name in layer.state_dict()}
        assert {name for name in paths if plan.find(name).quantize} == _TARGETS
        assert all(plan.find(name).quantize or "!" in plan.find(name).flags for name in paths)
        assert definition.awq_fold_declarations(None, layer) == []


def test_segformer_rejects_ambiguous_heads():
    assert segformer_definition(None) is SegformerQModel
    with pytest.raises(ValueError, match="Unsupported SegFormer"):
        segformer_definition(["SegformerForImageClassification", "SegformerForSemanticSegmentation"])


@pytest.mark.parametrize("architecture", [SegformerForSemanticSegmentation, SegformerForImageClassification, SegformerModel])
@torch.inference_mode()
def test_rectangular_images_and_feature_maps(architecture):
    reference = pytest.importorskip("transformers", minversion="5.26.0")
    with torch.random.fork_rng():
        torch.manual_seed(61)
        oracle = getattr(reference, architecture.__name__)(
            reference.SegformerConfig(**_TINY, attn_implementation="eager"),
        ).eval()
        model = architecture(SegformerConfig(**_TINY, attn_implementation="eager")).eval()
        pixels = torch.randn(2, 3, 61, 95)
    model.load_state_dict({checkpoint_key(key): tensor for key, tensor in oracle.state_dict().items()}, strict=True)
    expected = oracle(pixels, output_hidden_states=True)
    result = model(pixels, output_hidden_states=True)
    torch.testing.assert_close(result.hidden_states, expected.hidden_states)
    if architecture is SegformerModel:
        torch.testing.assert_close(result.last_hidden_state, expected.last_hidden_state)
        assert result.last_hidden_state is result.hidden_states[-1]
        assert model(pixels).hidden_states is None
        torch.testing.assert_close(model(pixels, return_dict=False), (result.last_hidden_state,))
    else:
        torch.testing.assert_close(result.logits, expected.logits)
    with pytest.raises(ValueError, match="nonempty"):
        model(pixels[:0])


@pytest.mark.parametrize("method", [GPTQConfig, AWQConfig])
@pytest.mark.parametrize("architecture", [SegformerForSemanticSegmentation, SegformerForImageClassification, SegformerModel])
def test_segformer_native_and_packed_heads(tmp_path, method, architecture):
    segmentation = architecture is SegformerForSemanticSegmentation
    folder = "vision/segments"
    source = tmp_path / folder
    source.mkdir(parents=True)
    release = _RELEASE if segmentation else _RELEASE / "mit_b0"
    processor = json.loads((release / "preprocessor_config.json").read_text())
    processor["size"] = 64
    (source / "preprocessor_config.json").write_text(json.dumps(processor))
    with torch.random.fork_rng():
        torch.manual_seed(15)
        model = architecture(SegformerConfig(**_TINY)).eval()
    state = model.state_dict()
    renamed = [
        ("segformer.encoder.block.3.0.attention.self.query.weight", "encoder.stages.3.layers.0.self_attn.q.weight"),
        ("segformer.encoder.block.0.0.attention.self.sr.weight", "encoder.stages.0.layers.0.self_attn.reduction.weight"),
    ]
    if architecture is SegformerModel:
        renamed.append(("stages.1.patch_embeddings.proj.weight", "encoder.stages.1.patch_embedding.weight"))
    if segmentation:
        renamed.append(("decode_head.linear_c.1.proj.weight", "decode_head.projections.1.weight"))
    for original, owner in renamed:
        state[original] = state.pop(owner)
    if architecture is SegformerModel:
        # A MiT classifier release can also supply just the encoder.
        state.update({"classifier.weight": torch.randn(5, 64), "classifier.bias": torch.randn(5)})
    model.save(source, state_dict=state)
    if architecture is not SegformerForImageClassification:
        loader = NativeForSemanticSegmentation if segmentation else NativeModel
        native = loader.load(tmp_path, subfolder=folder, local_files_only=True)
        torch.testing.assert_close(native.state_dict(), model.state_dict(), atol=0, rtol=0)
    options = {"backend": BACKEND.TORCH, "dtypes": DtypeConfig(compute=torch.bfloat16), "attn": SDPAttn()}
    quant = method(bits=4, group_size=32, placement=PlacementConfig(device="cpu"), offload=OffloadConfig(enabled=method is GPTQConfig), fallback=None)
    wrapped = GPTQModel.load(tmp_path, quantization=quant, hub=HubConfig(subfolder=folder, offline=True), **options)
    assert isinstance(wrapped.model, architecture)
    retained = {
        SegformerForSemanticSegmentation: "decode_head.classifier.weight",
        SegformerForImageClassification: "classifier.weight",
        SegformerModel: "encoder.stages.3.norm.weight",
    }[architecture]
    rows = [wrapped.processor(Image.new("RGB", (84, 52), color)) for color in ("red", "gray", "cyan")]
    wrapped.quantize(CalibrationConfig(dataset=rows, batch_size=1, min_length=1), backend=BACKEND.TORCH)
    packed = tmp_path / "packed"
    wrapped.save(packed)
    with safe_open(packed / "model.safetensors", framework="pt") as checkpoint:
        assert {name for name in checkpoint.keys() if name.endswith(".qweight")} == {
            f"encoder.stages.3.layers.{index}.{leaf}.qweight" for index in range(2) for leaf in _TARGETS
        }
        if architecture is SegformerModel:
            assert not any(key.startswith(("classifier.", "decode_head.")) for key in checkpoint.keys())
        for name in ("encoder.stages.3.layers.0.mlp.depthwise.weight", retained):
            torch.testing.assert_close(checkpoint.get_tensor(name), model.state_dict()[name].bfloat16(), atol=0, rtol=0)
    loaded = GPTQModel.load(packed, placement=PlacementConfig(device="cpu"), hub=HubConfig(offline=True), **options)
    batch = loaded.processor(Image.new("RGB", (74, 45), "orange")).to(dtype=torch.bfloat16)
    with torch.inference_mode():
        output = loaded(**batch)
        if architecture is SegformerModel:
            assert output.last_hidden_state.shape == (1, 64, 2, 2)
            torch.testing.assert_close(output.last_hidden_state, wrapped(**batch).last_hidden_state, atol=0, rtol=0)
            assert not any(name.startswith(("classifier.", "decode_head.")) for name in loaded.model.state_dict())
            return
        torch.testing.assert_close(output.logits, wrapped(**batch).logits, atol=0, rtol=0)
    if architecture is SegformerForImageClassification:
        assert output.logits.shape == (1, 5)
        return
    masks = loaded.processor.post_process_semantic_segmentation(output, [(45, 74)])
    assert masks[0].shape == (45, 74)
