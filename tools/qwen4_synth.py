#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0
"""Build a random-weight Qwen4 checkpoint for GPT-QModel tests.

Qwen4-35B-A3B's real BF16 checkpoint is ~105 GB and not public. This tool
materializes the leaked topology with random weights so the loader, module
tree and quantizer can be exercised end to end.

    # fast topology-faithful fixture (3 GDN + 1 QSA, PLE at layer 2)
    python tools/qwen4_synth.py --output /tmp/qwen4-tiny

    # print the exact leaked 40-layer / 256-expert config without weights
    python tools/qwen4_synth.py --preset leaked --dry-run

    # materialize the exact shape (needs ~105 GB RAM and disk)
    python tools/qwen4_synth.py --preset leaked --allow-large --output /tmp/qwen4-35b
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch


sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


TINY_DEFAULTS = {
    "hidden_size": 64,
    "num_hidden_layers": 4,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "head_dim": 16,
    "moe_intermediate_size": 16,
    "shared_expert_intermediate_size": 16,
    "num_experts": 8,
    "num_experts_per_tok": 2,
    "vocab_size": 128,
    "max_position_embeddings": 64,
    "linear_num_key_heads": 2,
    "linear_num_value_heads": 4,
    "linear_key_head_dim": 8,
    "linear_value_head_dim": 8,
    "linear_conv_kernel_dim": 2,
    "hc_count": 2,
    "hc_lowrank": 8,
    "ple_layer_ids": [2],
    "ple_embed_dim": 16,
    "ple_conv_kernel_size": 2,
    "ngram_size": 3,
    "heads_per_ngram": 2,
    "ngram_vocab_size_base": 128,
    "make_ngram_vocab_size_divisible_by": 8,
    "split_ngram_parts": 1,
    "indexer_n_heads": 2,
    "indexer_kv_heads": 1,
    "indexer_head_dim": 8,
    "indexer_budget": 8,
    "indexer_compress_ratio": 2,
    "eos_token_id": 2,
}


def _parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="checkpoint directory to write")
    parser.add_argument("--preset", choices=("tiny", "leaked"), default="tiny")
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--dtype", choices=("float32", "bfloat16", "float16"), default="bfloat16")
    parser.add_argument("--dry-run", action="store_true", help="print the config and parameter estimate")
    parser.add_argument("--allow-large", action="store_true", help="allow materializing the leaked 105 GB shape")
    parser.add_argument("--no-tokenizer", action="store_true", help="write only the model and config")
    return parser.parse_args()


def _build_config(preset: str):
    from gptqmodel.models.definitions.qwen4 import qwen4_35b_text_config

    if preset == "leaked":
        return qwen4_35b_text_config()
    return qwen4_35b_text_config(**TINY_DEFAULTS)


def _save_tokenizer(path: Path):
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    from tokenizers.trainers import WordLevelTrainer
    from transformers import PreTrainedTokenizerFast

    texts = [
        "qwen four synthetic calibration text with enough tokens for a tiny fixture",
        "another random weight sample that exercises the sparse expert routing path",
        "per layer embeddings and qwen sparse attention are both active here",
    ]
    tokenizer = Tokenizer(WordLevel(unk_token="[UNK]"))
    tokenizer.pre_tokenizer = Whitespace()
    tokenizer.train_from_iterator(
        texts,
        trainer=WordLevelTrainer(special_tokens=["[PAD]", "[UNK]", "[BOS]", "[EOS]"]),
    )
    PreTrainedTokenizerFast(
        tokenizer_object=tokenizer,
        bos_token="[BOS]",
        eos_token="[EOS]",
        unk_token="[UNK]",
        pad_token="[PAD]",
    ).save_pretrained(path)


def main():
    args = _parse_args()
    if args.output is None and not args.dry_run:
        raise SystemExit("--output is required unless --dry-run is set")

    from gptqmodel.models.ports.native.qwen4_exp.modeling_qwen4_exp import Qwen4ExpForCausalLM

    config = _build_config(args.preset)
    if args.dry_run:
        print(json.dumps(config.to_dict(), indent=2, default=str))
        print(
            f"hidden={config.hidden_size} layers={config.num_hidden_layers} "
            f"experts={config.num_experts} top_k={config.num_experts_per_tok} "
            f"vocab={config.vocab_size}"
        )
        return

    torch.manual_seed(args.seed)
    dtype = getattr(torch, args.dtype)
    model = Qwen4ExpForCausalLM(config).to(dtype)
    if args.preset == "leaked" and not args.allow_large:
        raise SystemExit("the leaked preset is a ~105 GB BF16 checkpoint; pass --allow-large to materialize it")
    args.output.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(args.output)
    if not args.no_tokenizer:
        _save_tokenizer(args.output)
    print(f"wrote {args.output} ({sum(p.numel() for p in model.parameters()):,} parameters, {args.dtype})")


if __name__ == "__main__":
    main()
