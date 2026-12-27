# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Read and convert V4.1's indexed mixed-precision checkpoint without changing its auxiliary tensors."""

import ctypes
import json
import shutil
import struct
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from torch import nn

from ..dimensions import checkpoint_dimensions
from .. import checkpoint
from ..gptq import GPTQLinear
from ..mx import decode_weight
from .layers import V41PackedLinear
from .model import StandaloneDeepseekV41


_VISION_RENAMES = (
    (".attn.wqkv.", ".self_attn.fused_qkv."),
    (".attn.wo.", ".self_attn.out."),
    (".mlp.w1.", ".mlp.fused_gate_up."),
    (".mlp.w2.", ".mlp.down."),
    (".norm1.", ".input_layernorm."),
    (".norm2.", ".post_attention_layernorm."),
)


def runtime_key(name):
    if name.startswith("vision."):
        if name == "vision.norm.weight":
            return "vision.final_layernorm.weight"
        for published, canonical in _VISION_RENAMES:
            if published in name:
                return name.replace(published, canonical)
        return name.replace(".attn.", ".self_attn.")
    if name.startswith(("layers.", "mtp.")):
        layer, index, leaf = name.split(".", 2)
        if leaf.startswith("attn."):
            return f"{layer}.{index}.self_attn.{leaf[len('attn.'):]}"
        for branch in ("attn", "ffn"):
            prefix = f"hc_{branch}_"
            if leaf.startswith(prefix):
                return f"{layer}.{index}.{branch}_hc.{leaf[len(prefix):]}"
        if leaf.startswith("ffn."):
            leaf = "mlp." + leaf[len("ffn."):]
            if leaf.startswith("mlp.gate."):
                leaf = "mlp.router." + leaf[len("mlp.gate."):]
            elif leaf.startswith(("mlp.experts.", "mlp.shared_experts.")):
                for published, canonical in ((".w1.", ".gate."), (".w3.", ".up."), (".w2.", ".down.")):
                    if published in leaf:
                        leaf = leaf.replace(published, canonical)
            return f"{layer}.{index}.{leaf}"
    return name


def _inventory(model, index):
    params = model.state_dict(keep_vars=True)
    tables = {
        f"layers.{i}.engram.embed": model.layers[i].engram.embed for i in model.config.text_config.engram.layer_ids
    }
    expected = set(params) | {f"{prefix}.{leaf}" for prefix in tables for leaf in ("weight", "scale")}
    found = {runtime_key(key): ref for key, ref in index.refs.items()}
    if set(found) != expected or len(found) != len(index.refs):
        raise ValueError(
            f"Invalid DeepSeek V4.1 checkpoint keys: missing {expected - set(found)}, unexpected {set(found) - expected}"
        )
    for key, slot in params.items():
        ref = found[key]
        if ref.shape != tuple(slot.shape):
            raise ValueError(f"Invalid DeepSeek V4.1 tensor shape for {key}")
        if ref.dtype != slot.dtype and not (
            slot.dtype in (torch.float32, torch.bfloat16)
            and ref.dtype in (torch.float32, torch.bfloat16)
            or slot.dtype == torch.float8_e8m0fnu
            and ref.dtype == torch.uint8
            or slot.dtype == torch.int8
            and ref.wire.dtype == "F4"
        ):
            raise ValueError(f"Unexpected DeepSeek V4.1 tensor dtype for {key}")
    return found, params, tables


@torch.no_grad()
def load(config, directory, index, device, dtype):
    if dtype not in (None, torch.bfloat16):
        raise ValueError("DeepSeek V4.1 requires bfloat16 compute")
    with torch.device("meta"):
        model = StandaloneDeepseekV41(config)
    found, params, tables = _inventory(model, index)
    for prefix, table in tables.items():
        table.bind(found[prefix + ".weight"].path, found[prefix + ".scale"].path, prefix)
    for name, slot in params.items():
        value = found[name].load()
        owner, _, leaf = name.rpartition(".")
        module = model.get_submodule(owner)
        if leaf == "scales" and isinstance(module, GPTQLinear):
            module.set_scales(value, device=device)
            continue
        if (
            slot.dtype == torch.float8_e8m0fnu
            and value.dtype == torch.uint8
            or slot.dtype == torch.int8
            and found[name].wire.dtype == "F4"
        ):
            value = value.view(slot.dtype)
        if (
            leaf == "g_idx"
            and isinstance(module, GPTQLinear)
            and (value.amin() < 0 or value.amax() >= module.scales.size(0))
        ):
            raise ValueError(f"Invalid group map for {name}")
        if leaf == "qzeros_format" and value.item() != 2:
            raise ValueError(f"Expected GPTQ v2 zero-point convention for {name}")
        value = value.to(device=device, dtype=slot.dtype)
        setattr(module, leaf, nn.Parameter(value, requires_grad=False) if isinstance(slot, nn.Parameter) else value)
    if tables:
        from tokenizers import Tokenizer

        tokenizer = Tokenizer.from_file(str(checkpoint._source_file(directory, "tokenizer.json")))

        class Vocabulary:
            backend_tokenizer = tokenizer

            def __len__(self):
                return tokenizer.get_vocab_size(with_added_tokens=True)

        model.initialize_engram(Vocabulary())
    return model.eval()


def _copy_tensors(directory, remaining, weight_map):
    # Keep large Engram tables on disk throughout conversion. Validate each row range through datashoal.
    by_shard = {}
    for name, ref in remaining.items():
        by_shard.setdefault(ref.path, []).append((name, ref))
    for i, entries in enumerate(by_shard.values()):
        filename = f"source-{i + 1:05d}.safetensors"
        offset = 0
        header = {"__metadata__": {"format": "pt"}}
        for name, ref in entries:
            header[name] = {
                "dtype": ref.wire.dtype,
                "shape": ref.wire.shape,
                "data_offsets": [offset, offset + ref.wire.nbytes],
            }
            offset += ref.wire.nbytes
            weight_map[name] = filename
        encoded = json.dumps(header, separators=(",", ":")).encode()
        encoded += b" " * (-len(encoded) % 8)
        with (directory / filename).open("wb") as writer:
            writer.write(struct.pack("<Q", len(encoded)))
            writer.write(encoded)
            for _, ref in entries:
                if not ref.shape:
                    data = ref.load()
                    writer.write(ctypes.string_at(data.data_ptr(), ref.wire.nbytes))
                    continue
                rows = ref.shape[0]
                step = max(1, checkpoint._TILE_BYTES // max(1, ref.wire.nbytes // max(1, rows)))
                for start in range(0, rows, step):
                    data = ref.load(rows=(start, min(rows, start + step)))
                    writer.write(ctypes.string_at(data.data_ptr(), data.numel() * data.element_size()))


class _DecodedRows:
    """Expose one grouped MX matrix as bounded BF16 row tiles to the shared converter."""

    def __init__(self, weight, scale, module, group):
        self.weight = weight
        self.scale = scale
        self.fp4 = module.fp4
        self.shape = (module.out_features // module.groups, module.in_features)
        self.first = group * self.shape[0]

    def load(self, *, rows=None):
        lo, hi = rows or (0, self.shape[0])
        lo, hi = self.first + lo, self.first + hi
        block_height = 1 if self.fp4 else 32
        first_block, end_block = lo // block_height, (hi + block_height - 1) // block_height
        start = first_block * block_height
        codes = self.weight.load(rows=(start, end_block * block_height))
        scale = self.scale.load(rows=(first_block, end_block))
        if scale.dtype == torch.uint8:
            scale = scale.view(torch.float8_e8m0fnu)
        return decode_weight(codes, scale, fp4=self.fp4, dtype=torch.bfloat16)[lo - start : hi - start]


def convert(config, source, destination, group_size, checkpoint_format, calibration_data, *, source_config=None):
    if checkpoint_format != "gptq_v2" or calibration_data is not None:
        raise ValueError("DeepSeek V4.1 mixed-precision conversion requires RTN and checkpoint_format='gptq_v2'")
    if config.get("gptqmodel_v41_projections"):
        raise ValueError("DeepSeek V4.1 source already contains GPTQ projections")
    index = checkpoint._checkpoint_index(source)
    with torch.device("meta"):
        model = StandaloneDeepseekV41(config)
    found, _, _ = _inventory(model, index)
    spec = {"bits": 4, "group_size": group_size, "sym": False, "desc_act": False, "pack_dtype": "int32"}
    paths = {
        name: mod
        for name, mod in model.named_modules()
        if name.startswith("layers.") and ".engram." not in name and isinstance(mod, V41PackedLinear)
    }
    if not paths:
        raise ValueError("DeepSeek V4.1 checkpoint contains no convertible projections")
    removed = {name + "." + leaf for name in paths for leaf in ("weight", "scale")}
    remaining = {name: ref for name, ref in index.refs.items() if runtime_key(name) not in removed}
    quant = dict(
        spec, quant_method="gptq", method="gptq", checkpoint_format="gptq_v2", format="gptq_v2", lm_head=False
    )

    def weights():
        for name, mod in paths.items():
            codes, scales = found[name + ".weight"], found[name + ".scale"]
            for group in range(mod.groups):
                source_matrix = _DecodedRows(codes, scales, mod, group)
                packed = checkpoint._pack_projection(
                    source_matrix, group_size, "gptq_v2", row_bytes=2 * mod.in_features
                )
                packed["scales"] = packed["scales"].half()
                if not torch.isfinite(packed["scales"]).all() or (packed["scales"] <= 0).any():
                    raise ValueError(f"DeepSeek V4.1 GPTQ scales for {name} cannot be represented in float16")
                for leaf, value in packed.items():
                    yield f"{name}.projections.{group}.{leaf}", value
                yield f"{name}.projections.{group}.qzeros_format", torch.tensor(2, dtype=torch.int64)

    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as temp:
        stage = Path(temp) / "checkpoint"
        stage.mkdir()
        checkpoint._write_shards(stage, weights())
        manifest = stage / "model.safetensors.index.json"
        written = checkpoint._checkpoint_index(stage)
        mapping = {name: Path(ref.path).name for name, ref in written.refs.items()}
        _copy_tensors(stage, remaining, mapping)
        total = sum(ref.wire.nbytes for ref in (*written.refs.values(), *remaining.values()))
        manifest.write_text(json.dumps({"weight_map": mapping, "metadata": {"total_size": total}}))
        config = dict(
            config,
            gptqmodel_v41_source_quantization=config["quantization_config"],
            quantization_config=quant,
            gptqmodel_v41_projections=dict.fromkeys(paths, spec),
        )
        (stage / "config.json").write_text(json.dumps(checkpoint_dimensions(config, source=source_config), indent=2) + "\n")
        (stage / "quantize_config.json").write_text(json.dumps(quant, indent=2) + "\n")
        for name in checkpoint._AUXILIARY:
            path = checkpoint._source_file(source, name)
            if path.is_file():
                shutil.copyfile(path, stage / name)
        checkpoint._publish(stage, destination)
    return destination
