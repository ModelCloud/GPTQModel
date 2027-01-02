# SPDX-FileCopyrightText: 2026 ModelCloud.ai
# SPDX-License-Identifier: Apache-2.0

"""Docs must stay copy-runnable and their `file:line` contract refs must resolve.

The reference pages under `docs/` are the logic-flow contract (see
`AGENTS.md`), so a block a reader copies must import and call the shipped API,
and a `path.py:N` citation must point at the symbol it names. Both rot
silently: an example keeps its shape after an API change and a line number
drifts after any unrelated edit above it.

This guard runs every fenced Python block on every page under `docs/`:

* every block is compiled, so a syntax error cannot hide in an unguarded page;
* blocks that import `gptqmodel` are executed in an isolated subprocess with
  `CUDA_VISIBLE_DEVICES=""` and the Hub offline, so an example cannot quietly
  need a GPU or a download to pass;
* blocks that cannot be a standalone program (a function-body fragment, a
  config-key excerpt, a continuation that uses variables defined in the prose)
  are skipped through the reviewed `ILLUSTRATIVE_BLOCKS` /
  `NOT_EXECUTED_BLOCKS` allow-lists. Each entry is keyed by the page and a
  digest of the block and carries a one-line reason. Editing the block
  invalidates the skip, so the entry has to be reviewed again instead of
  silently staying skipped. Inserting or moving other blocks on the page does
  not, so entries never point at a block by its position.

The block runner is bounded: each example gets `BLOCK_TIMEOUT_SECONDS`, and
the whole execution phase stops at `EXECUTION_BUDGET_SECONDS` of wall time.
Each example still runs in its own subprocess, but up to `DOC_BLOCK_WORKERS`
run at once: a fresh `import gptqmodel` costs seconds, so one after another
the examples outgrew the budget.
"""

import ast
import concurrent.futures
import dataclasses
import hashlib
import importlib
import inspect
import os
import subprocess
import sys
import time
from pathlib import Path

import pcre
import pytest

import gptqmodel
from gptqmodel.models.base import BaseQModel
from gptqmodel.quantization.config import CalibrationConfig, QuantizeConfig


REPO_ROOT = Path(__file__).resolve().parents[1]

# Every reference page under `docs/`. New pages are picked up automatically, so
# a fenced block cannot escape the runner by living on a page nobody listed.
DOC_FILES = tuple(
    sorted(str(path.relative_to(REPO_ROOT)) for path in (REPO_ROOT / "docs").rglob("*.md"))
)

# `(doc, source path, symbol, cited)`. `cited` is either a line number, where the
# doc must cite `path:N` and the source must define `symbol` within
# `LINE_WINDOW` of `N`, or the string `"symbol"`, where the doc must cite
# `path::symbol` instead. Use the symbol form for any citation into a file that
# keeps growing (`models/base.py` has broken this guard in three separate
# rounds); a symbol cannot drift when unrelated code moves above it.
LINE_WINDOW = 8
SYMBOL_CITATION = "symbol"
CONTRACT_REFS = (
    ("docs/adapter-rank-pattern-matching.md", "gptqmodel/quantization/config.py",
     "extract_adapter_rank_patterns", SYMBOL_CITATION),
    ("docs/awq-scale-folding.md", "gptqmodel/models/base.py", "_select_prev_op", SYMBOL_CITATION),
    ("docs/calibration-replay.md", "gptqmodel/models/base.py",
     "capture_layer_type_replay_kwargs", SYMBOL_CITATION),
    ("docs/calibration-replay.md", "gptqmodel/models/base.py",
     "_build_layer_type_position_embeddings", SYMBOL_CITATION),
    ("docs/fp8-scale-semantics.md", "gptqmodel/models/base.py",
     "_decoder_fp8_scale_semantics", SYMBOL_CITATION),
    ("docs/fusion-planner.md", "gptqmodel/models/fusion.py", "_share_operands", SYMBOL_CITATION),
    ("docs/gguf-config-resolution.md", "gptqmodel/quantization/config.py",
     "_normalize_gguf_config", SYMBOL_CITATION),
    ("docs/gguf-config-resolution.md", "gptqmodel/quantization/config.py",
     "_gguf_bits_spec_from_format_value", SYMBOL_CITATION),
    ("docs/gguf-config-resolution.md", "gptqmodel/quantization/config.py",
     "_gguf_bits_from_components", SYMBOL_CITATION),
    # `protocol.py` keeps growing (the #6201 no-grad/chunked fold check added
    # ~74 lines above this symbol), so cite it by name.
    ("docs/gguf-config-resolution.md", "gptqmodel/quantization/protocol.py",
     "_resolve_gguf_public_format", SYMBOL_CITATION),
    # `awq_processor.py` keeps growing (the #4880 replay packing added ~70
    # lines above this symbol), so cite it by name.
    ("docs/layer-type-replay-masks.md", "gptqmodel/looper/awq_processor.py",
     "_rotary_layer_type_kwargs", SYMBOL_CITATION),
    ("docs/layer-type-replay-masks.md", "gptqmodel/models/definitions/olmo3.py",
     "Olmo3QModel", 53),
    # `utils/torch.py` keeps growing (the #5020 compile-release helpers added
    # ~40 lines above this symbol), so cite it by name.
    ("docs/multi_gpu_quantization.md", "gptqmodel/utils/torch.py", "torch_sync", SYMBOL_CITATION),
    # `writer.py` keeps growing (the #5029 passthrough ownership scope added
    # ~70 lines above the class), so cite the symbol instead of a line.
    ("docs/native-checkpoint-export.md", "gptqmodel/models/writer.py",
     "ModelWriter", SYMBOL_CITATION),
    ("docs/openai-server-exposure.md", "gptqmodel/utils/openai_server.py",
     "_validate_bind", None),
    ("docs/openai-server-exposure.md", "gptqmodel/utils/openai_server.py",
     "BodySizeLimitMiddleware", None),
    ("docs/quantize-run-summary.md", "gptqmodel/models/base.py",
     "_quantize_summary_counts", SYMBOL_CITATION),
    ("docs/quantize-run-summary.md", "gptqmodel/models/base.py",
     "_log_quantize_summary", None),
    ("docs/rocm-default-environment.md", "gptqmodel/quantization/gptq.py",
     "compute_hessian_xtx", SYMBOL_CITATION),
    # `gptq.py` keeps growing (#5325): the line drifted 2121 -> 2202 in one
    # merge, so cite the symbol instead.
    ("docs/rocm-default-environment.md", "gptqmodel/quantization/gptq.py",
     "hessian_inverse", SYMBOL_CITATION),
    # `calibration.py` grew a 70-line payload normalizer above
    # `prepare_calibration_dataset` (#4934); these three citations are symbol
    # anchored so an unrelated edit cannot drift them again.
    ("docs/decision-transformer-calibration.md", "gptqmodel/utils/calibration.py",
     "_CALIBRATION_COLUMNS", SYMBOL_CITATION),
    ("docs/decision-transformer-calibration.md", "gptqmodel/utils/calibration.py",
     "prepare_calibration_dataset", SYMBOL_CITATION),
    ("docs/decision-transformer-calibration.md", "gptqmodel/utils/calibration.py",
     "_is_tensor_kwargs_row", SYMBOL_CITATION),
    # `base.py` keeps growing (nearly every fix PR moves something above it), so
    # every citation into it is symbol-anchored: a symbol cannot drift when
    # unrelated code moves. `test_models_base_citations_use_the_symbol_form`
    # enforces that for the whole registry.
    ("docs/generate-cpu-offload-autograd.md", "gptqmodel/models/base.py",
     "generate", SYMBOL_CITATION),
    ("docs/generate-cpu-offload-autograd.md", "gptqmodel/utils/model.py",
     "has_cpu_offload_hooks", SYMBOL_CITATION),
    ("docs/generate-cpu-offload-autograd.md", "gptqmodel/utils/model.py",
     "simple_dispatch_model", SYMBOL_CITATION),
    ("docs/generate-cpu-offload-autograd.md", "gptqmodel/nn_modules/qlinear/torch.py",
     "_gptq_gemm_uniform_group_for_current_g_idx", SYMBOL_CITATION),
    # Symbol-form citations from pages outside the old five-page `DOC_FILES`
    # tuple. These are the contract anchors the pages name in prose; the
    # generic `test_every_documented_source_symbol_citation_resolves` below
    # also resolves any new `gptqmodel/...py::symbol` citation automatically.
    ("docs/cancelled-run-contract.md", "gptqmodel/looper/module_looper.py",
     "ModuleLooper", SYMBOL_CITATION),
    ("docs/cancelled-run-contract.md", "gptqmodel/looper/stage_subset.py",
     "_release_capture_hooks", SYMBOL_CITATION),
    ("docs/cancelled-run-contract.md", "gptqmodel/utils/offload.py",
     "ensure_version_counters", SYMBOL_CITATION),
    ("docs/cancelled-run-contract.md", "gptqmodel/weight_loader/source.py",
     "_copy_checkpoint_tensors_into_submodule", SYMBOL_CITATION),
    ("docs/cancelled-run-contract.md", "gptqmodel/weight_loader/source.py",
     "_publish_checkpoint_param_", SYMBOL_CITATION),
    ("docs/gguf-kernel-selection.md", "gptqmodel/looper/weight_only_processor.py",
     "submodule_finalize", SYMBOL_CITATION),
    ("docs/gguf-kernel-selection.md", "gptqmodel/nn_modules/qlinear/__init__.py",
     "BaseQuantLinear", SYMBOL_CITATION),
    ("docs/gguf-kernel-selection.md", "gptqmodel/nn_modules/qlinear/gguf_triton.py",
     "GGUFTritonKernel", SYMBOL_CITATION),
    ("docs/gguf-kernel-selection.md", "gptqmodel/utils/importer.py",
     "select_quant_linear", SYMBOL_CITATION),
    ("docs/gguf-kernel-selection.md", "gptqmodel/utils/model.py",
     "create_quant_layer", SYMBOL_CITATION),
    ("docs/moe-awq-calibration.md", "gptqmodel/utils/attn_mask.py",
     "align_single_head_capture", SYMBOL_CITATION),
    ("docs/native-checkpoint-export.md", "gptqmodel/models/writer.py",
     "_build_exllamav3_checkpoint_passthrough_state_dict", SYMBOL_CITATION),
    ("docs/native-checkpoint-export.md", "gptqmodel/models/writer.py",
     "_exllamav3_checkpoint_passthrough_plan", SYMBOL_CITATION),
    ("docs/qqq-activation-grid.md", "gptqmodel/nn_modules/qlinear/qqq.py",
     "QQQLinear", SYMBOL_CITATION),
    ("docs/qqq-activation-grid.md", "gptqmodel/nn_modules/qlinear/qqq_cuda.py",
     "dynamic_quant", SYMBOL_CITATION),
    ("docs/qqq-activation-grid.md", "gptqmodel/quantization/gsq_qqq.py",
     "qqq_calibration_moments", SYMBOL_CITATION),
    ("docs/qqq-activation-grid.md", "gptqmodel/quantization/gsq_qqq.py",
     "refine_qqq_codes", SYMBOL_CITATION),
    ("docs/qqq-activation-grid.md", "gptqmodel/quantization/qqq_activation.py",
     "qqq_activation_quantize", SYMBOL_CITATION),
    ("docs/rocm-default-environment.md", "gptqmodel/models/base.py",
     "_DETERMINISTIC_BLAS_PROCESSOR_STEPS", SYMBOL_CITATION),
    ("docs/rocm-default-environment.md", "gptqmodel/models/base.py",
     "_needs_deterministic_hessian", SYMBOL_CITATION),
    ("docs/vptq.md", "gptqmodel/quantization/vptq.py", "_chunked_assign",
     SYMBOL_CITATION),
)

# `(doc, sha256(block)[:12])` -> reason. A block in this mapping is
# not compiled because it is not a Python program: it is a fragment, a
# pseudo-code sketch or a transcript. The digest is the block text, so editing
# the block invalidates the entry and forces another review.
ILLUSTRATIVE_BLOCKS = {
    ("docs/benchmark-methodology.md", "9fbd4658e4ff"):
        "function body shown without its `def`; not a standalone program",
    ("docs/calibration-replay.md", "f452878c379e"):
        "upstream Transformers excerpt with `...`; illustrative, not a GPT-QModel example",
    ("docs/gptq-w4a-accuracy-notes.md", "15ff92e98a8c"):
        "`elif` branch fragment; not a standalone program",
    ("docs/gptq-w4a-gb10.md", "39b13fc0596f"):
        "one-key JSON object fragment used to illustrate a config value",
    ("docs/gptq-w4a-gb10.md", "64c73dfe0441"):
        "one-key JSON object fragment used to illustrate a config value",
    ("docs/gptq-w4a-gb10.md", "f86fd4f0cc56"):
        "one-key JSON object fragment used to illustrate a config value",
    ("docs/parallel-module-trees.md", "c38e8e9e1c2d"):
        "pseudo-code module tree with a `{...text leaves...}` placeholder",
    ("docs/torch-runtime-safety-gate.md", "b2702727fb5a"):
        "doctest transcript (`>>>` plus output), not a Python program",
}

# `(doc, sha256(block)[:12])` -> reason. These blocks compile but
# cannot run in the CI sandbox: they download a checkpoint, need a CUDA device,
# need an optional runtime, or continue an example whose inputs are defined in
# the prose. Keep the reason specific; "does not run" is not a reason.
NOT_EXECUTED_BLOCKS = {
    ("docs/distributed-inference.md", "138f27114d4d"):
        "requires eight CUDA ranks launched by torchrun and a local checkpoint path in argv",
    ("docs/distributed-inference.md", "20ab115020c0"):
        "requires the live distributed engine from the eight-rank launch example",
    ("docs/admmq.md", "e9bc207b9a7a"):
        "needs a CUDA device and downloads `Qwen/Qwen2.5-0.5B-Instruct`; `calibration_texts` comes from the prose",
    ("docs/duquant.md", "4a6264d87200"):
        "downloads `Qwen/Qwen2.5-0.5B-Instruct` and `calibration` comes from the prose",
    ("docs/aqlm.md", "807314ec1e24"):
        "downloads `Qwen/Qwen3-0.6B` and quantizes on CUDA; `texts` comes from the prose",
    ("docs/backend-selection.md", "51ce4bbd4fc6"):
        "loads placeholder Hub ids (`org/model`); no checkpoint is available in CI",
    ("docs/calibration-config.md", "61a4bb44dec4"):
        "downloads `Qwen/Qwen3-0.6B`; `calibration_texts` comes from the prose",
    ("docs/cptc.md", "bc53e0a7b00b"):
        "uses placeholder `path/to/...` checkpoint paths and CUDA",
    ("docs/cptc.md", "a4416e7bd022"):
        "uses placeholder `path/to/...` checkpoint paths and CUDA",
    ("docs/feed.md", "dec025ae878e"):
        "downloads `Qwen/Qwen3-30B-A3B`; `calibration_config` comes from the prose",
    ("docs/fitq.md", "6b5dc16e0643"):
        "downloads a model and quantizes it; `calibration` comes from the prose",
    ("docs/deepseek-v41-module-inventory.md", "a6385da2321f"):
        "downloads the 101B `deepseek-ai/DeepSeek-V4.1-Flash` checkpoint",
    ("docs/deepseek-v41-module-inventory.md", "5ce5e4e5839c"):
        "downloads the 101B `deepseek-ai/DeepSeek-V4.1-Flash` checkpoint",
    ("docs/deepseek-v41-module-inventory.md", "a4f942b56374"):
        "downloads the 101B `deepseek-ai/DeepSeek-V4.1-Flash` checkpoint",
    ("docs/eora/README.md", "91cd9300bacb"):
        "downloads a Hub model and adapter",
    ("docs/exl3-native-decode.md", "501612685b0a"):
        "continuation snippet: `checkpoint` is defined in the prose",
    ("docs/fusion-planner.md", "b16b030c3df5"):
        "placeholder `/path/to/quantized-llama` checkpoint",
    ("docs/fusion-planner.md", "40c7e422c6e2"):
        "placeholder `/path/to/Llama-3.2-1B-Instruct` checkpoint and CUDA",
    ("docs/ftq.md", "421f9ba3bb2c"):
        "downloads `unsloth/Llama-3.2-1B` and needs CUDA",
    ("docs/g2ptq.md", "a68bb345dd03"):
        "placeholder `model-path` and undefined `calibration`",
    ("docs/gguf-cpp-activation-quantization.md", "fd3b3c8f892d"):
        "requires the optional llama-cpp-python package",
    ("docs/gguf-package.md", "c0a3fecb007d"):
        "requires an existing local package directory",
    ("docs/gptq-w4a-gb10.md", "fe84a02ba70c"):
        "continuation snippet: `model_path`, `calibration_data`, and `output_path` are defined in the prose; CUDA",
    ("docs/hf_packing_api.md", "1f0f998865c6"):
        "continuation snippet: `linear`, `scales`, `zeros`, and `g_idx` are defined in the prose",
    ("docs/hf_packing_api.md", "8df2db12455d"):
        "continuation snippet: `gptq_module` is defined in the prose; CUDA",
    ("docs/hf_packing_api.md", "de9b147c4c97"):
        "continuation snippet: `source` is defined in the prose; CUDA",
    ("docs/humming.md", "01137521ad4b"):
        "requires the optional `humming-kernels` package and a Hub model",
    ("docs/jointq.md", "03432d107794"):
        "downloads `Qwen/Qwen3-0.6B`; `calibration` comes from the prose",
    ("docs/kernel-config.md", "d5623001b152"):
        "downloads placeholder Hub ids (`org/model`)",
    ("docs/kernel-config.md", "aa68aa353d1c"):
        "downloads placeholder Hub ids (`org/model`)",
    ("docs/quantize-api.md", "0331b7472d35"):
        "downloads `Qwen/Qwen3-0.6B`; `texts` comes from the prose",
    ("docs/quantize-api.md", "27ca565624cf"):
        "downloads `Qwen/Qwen3-0.6B`; `texts` comes from the prose",
    ("docs/quantize-api.md", "bed505e00361"):
        "continuation snippet: `texts` comes from the prose",
    ("docs/quantease.md", "795dfa83a820"):
        "uses placeholder `/path/to/model` checkpoint paths",
    ("docs/signround.md", "34485cc7004f"):
        "uses placeholder `/path/to/model` checkpoint paths",
    ("docs/leapquant.md", "29780ae58fef"):
        "downloads `Kimi/Kimi-K3`; the prompt is the literal `...`",
    ("docs/turboquant.md", "097151933d9b"):
        "downloads `meta-llama/Llama-3.1-8B-Instruct`; the prompt is the literal `...`",
    ("docs/turboquant.md", "9556b98cd06c"):
        "continuation snippet: `model` is defined in the prose",
    ("docs/turboquant.md", "55c9a4545426"):
        "requires a supplied checkpoint path for SealKV generation",
    ("docs/looper-checkpoint-redesign.md", "282a7298280f"):
        "continuation snippet: `model_id` and `calibration` are defined in the prose",
    ("docs/macaq.md", "a12bc8ef6a58"):
        "downloads `meta-llama/Llama-3.2-1B-Instruct` and needs CUDA",
    ("docs/marlin_scratch.md", "baa187c82d60"):
        "requires a CUDA device; `model` and `inputs` are defined in the prose",
    ("docs/measurement.md", "a014a9ce9b73"):
        "downloads two Hub models and needs CUDA; `texts` comes from the prose",
    ("docs/measurement.md", "a11e98262e31"):
        "continuation snippet: `tokenizer` and `texts` are defined in the prose",
    ("docs/measurement.md", "e564a2d98dc7"):
        "continuation snippet: `texts`, `tokenizer`, `reference_model` and the candidates are defined in the prose",
    ("docs/mlx-runtime.md", "136bf6ff6927"):
        "requires the optional `mlx` package; its inputs are defined in the prose",
    ("docs/moequant.md", "417b82bff39d"):
        "downloads the 30B `Qwen/Qwen3-30B-A3B` checkpoint",
    ("docs/multi_gpu_quantization.md", "679df289faee"):
        "placeholder model id and undefined `calibration_dataset`; CUDA",
    ("docs/multi_gpu_quantization.md", "79b7fcb33602"):
        "placeholder `/path/to/quantized` checkpoint",
    ("docs/nf12-tenstorrent.md", "ee6b147e6d6e"):
        "requires the optional Tenstorrent TTNN runtime; `model` is defined in the prose",
    ("docs/onecompression-ptq.md", "dc99722f3715"):
        "uses placeholder `your-llama-checkpoint`; `calibration_rows` comes from the prose",
    ("docs/onecompression-ptq.md", "c0b7085d3060"):
        "uses placeholder `your-dense-checkpoint` checkpoint path",
    ("docs/parallel-module-trees.md", "412997e62f48"):
        "placeholder `path-or-repo` model id and CUDA",
    ("docs/prism-bonsai-gguf.md", "9c7432c16093"):
        "downloads `prism-ml/Bonsai-1.7B-gguf`",
    ("docs/protocol-actions.md", "b78266788c2c"):
        "continuation snippet: `model` and `input_ids` are defined in the prose",
    # Same block text as `protocol-actions.md:0`; both pages show the same plan.
    ("docs/quantization_protocol.md", "b78266788c2c"):
        "continuation snippet: `model` and `input_ids` are defined in the prose",
    # `quantization-guide.md` block 0 is the full end-to-end run; blocks 2 and
    # 5-13 are config-only recipes and do run.
    ("docs/quantization-guide.md", "3187454b723a"):
        "downloads C4 and `Qwen/Qwen3-0.6B`; needs CUDA",
    ("docs/quantization-guide.md", "4ed125bcaa4c"):
        "`reshard` needs an existing `Qwen3-0.6B-GPTQ-W4A16` checkpoint",
    ("docs/quantization-grid-bounds.md", "1b91a59aca84"):
        "continuation snippet: `module`, `quantizer`, and `block` are defined in the prose",
    ("docs/quantization-lifecycle-contracts.md", "5c79cdce55da"):
        "continuation snippet: `model_id` and `calibration` are defined in the prose",
    ("docs/quantization-lifecycle-contracts.md", "08200ddba4e1"):
        "continuation snippet: `config` and `snapshot` are defined in the prose",
    ("docs/quantization-lifecycle-contracts.md", "77ac43b6fe65"):
        "continuation snippet: `extensions`, `model`, `processors`, and `looper` are defined in the prose; `run_layer_stage(...)` is a literal placeholder",
    ("docs/rocm-rdna4.md", "9e816f3f452d"):
        "downloads placeholder Hub id (`org/model`); `calibration_dataset` comes from the prose",
    ("docs/sealkv-k2v2-research.md", "89e4efb28518"):
        "requires a supplied Hub model id and the MLX runtime",
    ("docs/sinq.md", "5bd720a1a196"):
        "downloads `Qwen/Qwen3-0.6B` and needs CUDA",
    ("docs/sinq.md", "83f945546a10"):
        "downloads `Qwen/Qwen2.5-0.5B-Instruct` and needs accelerator calibration",
    ("docs/rescomp.md", "d8de1e91bc8d"):
        "downloads `Qwen/Qwen3-0.6B`; `calibration` comes from the prose",
    ("docs/supported-models.md", "da509f634181"):
        "requires a local MusicGen decoder checkpoint and calibration_batches",
    ("docs/supported-models.md", "3f955cd7bdee"):
        "downloads `microsoft/kosmos-2-patch14-224`; `image` comes from the prose",
    ("docs/supported-models.md", "bb146cb88a26"):
        "downloads `florence-community/Florence-2-base-ft`; reads reader-supplied `photo.png`; needs CUDA",
    ("docs/supported-models.md", "8ee4afc16f99"):
        "downloads `microsoft/udop-large`; reads reader-supplied `invoice.png`; `words`, `boxes` come from the prose; needs CUDA",
    ("docs/supported-models.md", "632e41dd3b57"):
        "downloads `microsoft/kosmos-2.5`; `image` comes from the prose",
    ("docs/supported-models.md", "3580dc9102b1"):
        "downloads `Salesforce/blip-image-captioning-large`; reads reader-supplied `photo.jpg`; needs CUDA",
    ("docs/supported-models.md", "934b61f65eba"):
        "downloads `deepseek-community/deepseek-vl-7b-chat`; reads reader-supplied `photo.jpg`; needs CUDA",
    ("docs/supported-models.md", "9737b651b2e6"):
        "downloads `deepseek-community/Janus-Pro-1B`; reads reader-supplied `photo.jpg`; needs CUDA",
    ("docs/supported-models.md", "b15b86ccc812"):
        "downloads `KamilaMila/FastVLM-0.5B`; reads reader-supplied `scene.jpg`; needs CUDA",
    ("docs/supported-models.md", "bb58754ffbb0"):
        "downloads `openbmb/MiniCPM-V-4.7-1B`; reads reader-supplied `photo.png`; needs CUDA",
    ("docs/supported-models.md", "f012134ca6a0"):
        "downloads `openbmb/MiniCPM-OCR-1.0`; reads reader-supplied `document.png`; needs CUDA",
    ("docs/supported-models.md", "d059f5b623cc"):
        "downloads `PaddlePaddle/PP-Chart2Table_safetensors`; reads reader-supplied `chart.png`; needs CUDA",
    ("docs/supported-models.md", "be7939c458b9"):
        "downloads `PaddlePaddle/PP-FormulaNet_plus-L_safetensors`; reads reader-supplied `equation.png`; needs CUDA",
    ("docs/supported-models.md", "23cc1fdd17d9"):
        "downloads `facebook/dinov2-small`; `image` comes from the prose",
    ("docs/supported-models.md", "38e79081472a"):
        "downloads `facebook/vit-msn-small`; `image` comes from the prose",
    ("docs/supported-models.md", "44820ea4f03e"):
        "downloads `facebook/deit-tiny-distilled-patch16-224`; reads reader-supplied `photo.jpg`",
    ("docs/supported-models.md", "25037d49d186"):
        "downloads `MCG-NJU/videomae-base-finetuned-kinetics`; `frames` comes from the prose",
    ("docs/supported-models.md", "10d90426e228"):
        "downloads `google/vit-base-patch16-224`; reads reader-supplied `photo.jpg`",
    ("docs/supported-models.md", "22c44345edaf"):
        "downloads `nvidia/segformer-b0-finetuned-ade-512-512`; reads reader-supplied `photo.jpg`",
    ("docs/supported-models.md", "fef0b8758d82"):
        "downloads `depth-anything/Depth-Anything-V2-Small-hf`; reads reader-supplied `scene.jpg`",
    ("docs/supported-models.md", "cee8992a076d"):
        "downloads `hustvl/yolos-tiny`; `image` comes from the prose",
    ("docs/supported-models.md", "63a7347ba39c"):
        "downloads `ustc-community/dfine-nano-coco`; reads reader-supplied `scene.jpg`",
    ("docs/supported-models.md", "fe8127b99a32"):
        "downloads `PekingU/rtdetr_v2_r18vd`; reads reader-supplied `photo.jpg`",
    ("docs/supported-models.md", "aec576d2f735"):
        "downloads `PaddlePaddle/PP-OCRv5_mobile_rec_safetensors`; reads reader-supplied `text-line.png`; needs CUDA",
    ("docs/supported-models.md", "2e7364ab19ba"):
        "downloads `PaddlePaddle/PP-OCRv5_server_rec_safetensors`; reads reader-supplied `text-line.png`",
    ("docs/supported-models.md", "bb3b02235278"):
        "downloads `PaddlePaddle/PP-OCRv6_small_rec_safetensors`; reads reader-supplied `text-line.png`",
    ("docs/supported-models.md", "f0720e107516"):
        "downloads `microsoft/trocr-base-printed`; reads reader-supplied `line.png`; needs CUDA",
    ("docs/supported-models.md", "e74bfc4011da"):
        "downloads `IDEA-Research/grounding-dino-tiny`; reads reader-supplied `garden.jpg`",
    ("docs/supported-models.md", "083e5f570c77"):
        "downloads `naver-clova-ix/donut-base-finetuned-docvqa`; reads reader-supplied `invoice.png`",
    ("docs/supported-models.md", "659013972da9"):
        "downloads `facebook/nougat-small`; reads reader-supplied `paper-page.png`",
    ("docs/supported-models.md", "d5409005172a"):
        "downloads `google/pix2struct-docvqa-base`; reads reader-supplied `invoice.png`",
    ("docs/supported-models.md", "c29ffcd365cb"):
        "downloads `Salesforce/blip2-opt-2.7b`; reads reader-supplied `photo.jpg`; needs CUDA",
    ("docs/supported-models.md", "2af3615b25b3"):
        "downloads `Salesforce/blip2-flan-t5-xl`; reads reader-supplied `photo.jpg`; needs CUDA",
    ("docs/supported-models.md", "5e9da0ec89c2"):
        "downloads `Salesforce/instructblip-flan-t5-xl`; reads reader-supplied `photo.jpg`; needs CUDA",
    ("docs/supported-models.md", "8a1bee1a9283"):
        "downloads `Salesforce/instructblip-flan-t5-xl`; needs CUDA",
    ("docs/supported-models.md", "f298f117ee9a"):
        "downloads `baidu/Qianfan-OCR`; reads reader-supplied `invoice.png`",
    ("docs/supported-models.md", "3d412f6988fa"):
        "downloads `HuggingFaceM4/idefics-9b-instruct`; reads reader-supplied `birds.png`",
    ("docs/supported-models.md", "d313741cbc5d"):
        "downloads `HuggingFaceM4/idefics2-8b`; reads reader-supplied `page.png`",
    ("docs/supported-models.md", "4e7b4dcdaed0"):
        "downloads `HuggingFaceM4/Idefics3-8B-Llama3`; reads reader-supplied `page.png`",
    ("docs/supported-models.md", "687746853b33"):
        "downloads `nvidia/canary-1b-v2`; `waveform` comes from the prose",
    ("docs/supported-models.md", "853367128c9a"):
        "downloads `facebook/hf-seamless-m4t-medium`; `waveform` comes from the prose",
    ("docs/supported-models.md", "832b4742e95a"):
        "downloads `facebook/seamless-m4t-v2-large`; `waveform` comes from the prose",
    ("docs/supported-models.md", "9c4d44d977c8"):
        "downloads `microsoft/speecht5_asr`; `waveform` comes from the prose",
    ("docs/supported-models.md", "2490757e7d44"):
        "downloads `facebook/wav2vec2-base-960h`; `waveform` comes from the prose",
    ("docs/supported-models.md", "771f57ffb89d"):
        "downloads `samwell/medasr-ghana`; `waveform` comes from the prose",
    ("docs/supported-models.md", "2ff21eaa4481"):
        "downloads `hf-audio/wav2vec2-bert-CV16-en`; `waveform` comes from the prose",
    ("docs/supported-models.md", "7ce1d5d55fdc"):
        "downloads `facebook/wav2vec2-conformer-rope-large-960h-ft`; `waveform` comes from the prose",
    ("docs/supported-models.md", "60d94dc7a1ac"):
        "downloads `facebook/data2vec-audio-base-960h`; `waveform` comes from the prose",
    ("docs/supported-models.md", "277569909321"):
        "downloads `microsoft/unispeech-1350-en-168-es-ft-1h`; `waveform` comes from the prose",
    ("docs/supported-models.md", "db6b23a03dae"):
        "downloads `microsoft/unispeech-sat-base-100h-libri-ft`; `waveform` comes from the prose",
    ("docs/supported-models.md", "74b85e99089d"):
        "downloads `FunAudioLLM/Fun-ASR-Nano-2512-hf`; `waveform` comes from the prose; needs CUDA",
    ("docs/supported-models.md", "546537003a77"):
        "downloads `ibm-granite/granite-speech-5.0-470m-turboctc`; `waveform` comes from the prose; needs CUDA",
    ("docs/supported-models.md", "deb1a7156a86"):
        "downloads `hf-audio/omniasr-ctc-300m-v2`; `waveforms` comes from the prose; needs CUDA",
    ("docs/supported-models.md", "a02be3004070"):
        "downloads `asapp/sew-tiny-100k-ft-ls100h`; `waveform` comes from the prose",
    ("docs/supported-models.md", "b7140401848c"):
        "downloads `asapp/sew-d-tiny-100k-ft-ls100h`; `waveforms` comes from the prose",
    ("docs/supported-models.md", "9d923940a1d1"):
        "downloads `patrickvonplaten/wavlm-libri-clean-100h-base-plus`; `waveform` comes from the prose",
    ("docs/supported-models.md", "aa9417008c3c"):
        "downloads `openai/whisper-tiny`; `waveform` comes from the prose",
    ("docs/supported-models.md", "24c0a3e5190a"):
        "downloads `nvidia/parakeet-tdt-0.6b-v3`; `waveform` comes from the prose",
    ("docs/supported-models.md", "d888c6b827a2"):
        "downloads `google/flan-t5-base`",
    ("docs/supported-models.md", "c7c71265ce2e"):
        "downloads `google/switch-base-8`",
    ("docs/supported-models.md", "61f637594913"):
        "downloads `facebook/wmt19-en-de`",
    ("docs/supported-models.md", "5e9a29a6e01a"):
        "downloads `Helsinki-NLP/opus-mt-fr-en`",
    ("docs/supported-models.md", "f58fe654c875"):
        "downloads `allenai/led-base-16384-ms2`; needs CUDA",
    ("docs/supported-models.md", "6d5cc41e8c68"):
        "downloads `google/pegasus-x-base`; needs CUDA",
    ("docs/supported-models.md", "c2c8b857c9f6"):
        "downloads `facebook/mbart-large-50-many-to-many-mmt`",
    ("docs/supported-models.md", "914289aa43d6"):
        "downloads `facebook/nllb-200-distilled-600M`",
    ("docs/supported-models.md", "8de1c72b5a1f"):
        "downloads `kyutai/stt-2.6b-en-trfs`; `waveform_24khz` comes from the prose; needs CUDA",
    ("docs/supported-models.md", "d017d8f5d559"):
        "downloads `nvidia/nemotron-speech-streaming-en-0.6b`; `waveform` comes from the prose",
    ("docs/supported-models.md", "358bd3fc752a"):
        "downloads `MIT/ast-finetuned-audioset-10-10-0.4593`; `waveform` comes from the prose",
    ("docs/supported-models.md", "e4bb5d64d70a"):
        "downloads `nvidia/audio-flamingo-3-hf`; `samples` comes from the prose; needs CUDA",
    ("docs/supported-models.md", "3a7b9676d123"):
        "downloads `nvidia/music-flamingo-2601-hf`; `samples` comes from the prose; needs CUDA",
    ("docs/supported-models.md", "045e72d051fe"):
        "uses placeholder `/path/to/checkpoint` checkpoint path; `waveform` comes from the prose",
    ("docs/supported-models.md", "fb2b167ef4d5"):
        "downloads `microsoft/VibeVoice-ASR-HF`; `waveform` comes from the prose; needs CUDA",
    ("docs/supported-models.md", "f497bcdf6500"):
        "downloads `facebook/mms-tts-eng`",
    ("docs/supported-models.md", "348007180867"):
        "downloads `superb/hubert-base-superb-er`; `waveform` comes from the prose",
    ("docs/tenstorrent.md", "c8803cfe9ce5"):
        "continuation snippet: `chain`, `hidden`, and `mesh` are defined in the prose",
    ("docs/transformers5-model-ports.md", "b0afff1ee645"):
        "downloads the WavTokenizer and PI0.5 checkpoints",
    ("docs/triangular-solve.md", "49bcd99948fe"):
        "requires caller-supplied system and rhs tensors",
    ("docs/weight-loader.md", "e6128ef91ece"):
        "placement map for a two-accelerator host (`accel:0`, `accel:1`); no model is loaded",
    ("docs/weight-loader.md", "8d450e0d398a"):
        "continuation snippet: `model` is defined in the prose; placeholder `/path/to/checkpoint`",
}

PYTHON_BLOCK = pcre.compile(r"```python\n(.*?)```", pcre.S)
GPTQMODEL_IMPORT = pcre.compile(r"(?m)^\s*(?:import gptqmodel|from gptqmodel(?:\.|\s))")
SOURCE_SYMBOL_CITATION = pcre.compile(r"(gptqmodel/[A-Za-z0-9_./-]+\.py)::([A-Za-z_]\w*)")

# A block gets a short leash; the whole execution phase gets a hard budget so a
# broken example cannot turn the suite into a multi-hour job.
BLOCK_TIMEOUT_SECONDS = 30
EXECUTION_BUDGET_SECONDS = 240
# Each example pays a fresh `import gptqmodel` (about 4.5 s on a 2026 Xeon).
# #6296 set the budget for 27 examples; 134 run now, so they run concurrently.
DOC_BLOCK_WORKERS = max(1, min(8, (os.cpu_count() or 2) // 2))

# Modules whose import needs a third-party runtime that is not a test
# dependency. The block itself is still skip-listed in `NOT_EXECUTED_BLOCKS`.
OPTIONAL_MODULE_IMPORTS = {
    "gptqmodel.nn_modules.qlinear.mlx_nf12": "requires the optional `mlx` package",
}

_BLOCK_RUNNER = """\
import sys
try:
    exec(compile(sys.stdin.read(), "<docs block>", "exec"), {"__name__": "__main__"})
except BaseException as exc:
    print(f"{type(exc).__name__}: {exc}", file=sys.stderr)
    raise
"""


def _read(rel: str) -> str:
    return (REPO_ROOT / rel).read_text(encoding="utf-8")


def _python_blocks(rel: str):
    return PYTHON_BLOCK.findall(_read(rel))


def _all_python_blocks():
    for rel in DOC_FILES:
        for index, block in enumerate(_python_blocks(rel)):
            yield rel, index, block


def _block_id(rel: str, index: int) -> str:
    return f"{rel}::{index}"


def _block_digest(block: str) -> str:
    return hashlib.sha256(block.encode("utf-8")).hexdigest()[:12]


def _reviewed_skip(mapping, rel: str, block: str) -> bool:
    # Keyed by content, not position: a block that is edited after review no
    # longer matches its entry, and `test_doc_block_skip_lists_are_current`
    # reports the orphaned entry.
    return (rel, _block_digest(block)) in mapping


def _defines_symbol(source: str, symbol: str) -> bool:
    tree = ast.parse(source)
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            if node.name == symbol:
                return True
        elif isinstance(node, (ast.Assign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            if any(isinstance(target, ast.Name) and target.id == symbol for target in targets):
                return True
    return False


_ALL_BLOCKS = tuple(_all_python_blocks())
_EXECUTABLE_BLOCKS = tuple(
    (rel, index, block)
    for rel, index, block in _ALL_BLOCKS
    if GPTQMODEL_IMPORT.search(block)
    and not _reviewed_skip(ILLUSTRATIVE_BLOCKS, rel, block)
    and not _reviewed_skip(NOT_EXECUTED_BLOCKS, rel, block)
)


def _doc_imports():
    """`(module, name)` for every `gptqmodel` import in the doc blocks.

    `name` is `None` for a plain `import gptqmodel.module` statement.
    """

    found = set()
    for _rel, _index, block in _ALL_BLOCKS:
        try:
            tree = ast.parse(block)
        except SyntaxError:
            # The compile test owns syntax failures; skip them here so one bad
            # fragment does not hide the import results for every other block.
            continue
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module:
                if node.module != "gptqmodel" and not node.module.startswith("gptqmodel."):
                    continue
                if node.module in OPTIONAL_MODULE_IMPORTS:
                    continue
                for alias in node.names:
                    if alias.name != "*":
                        found.add((node.module, alias.name))
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name == "gptqmodel" or alias.name.startswith("gptqmodel."):
                        if alias.name in OPTIONAL_MODULE_IMPORTS:
                            continue
                        found.add((alias.name, None))
    return found


def test_doc_python_blocks_only_import_real_gptqmodel_names():
    imports = _doc_imports()
    assert imports, "no gptqmodel imports found in the checked doc blocks"

    missing = []
    for module, name in sorted(imports, key=lambda item: (item[0], item[1] or "")):
        if module in OPTIONAL_MODULE_IMPORTS:
            continue
        try:
            mod = importlib.import_module(module)
        except Exception as exc:  # pragma: no cover - the failure is reported
            missing.append(f"{module} ({type(exc).__name__}: {exc})")
            continue
        if name is not None and not hasattr(mod, name):
            missing.append(f"{module}.{name}")
    assert not missing, f"doc blocks import names the package does not export: {missing}"


@pytest.mark.parametrize(
    "rel,index,block",
    _ALL_BLOCKS,
    ids=[_block_id(rel, index) for rel, index, _block in _ALL_BLOCKS],
)
def test_every_doc_python_block_compiles(rel, index, block):
    if _reviewed_skip(ILLUSTRATIVE_BLOCKS, rel, block):
        return
    compile(block, f"{rel}:{index}", "exec")


def _doc_block_env() -> dict[str, str]:
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["HF_HUB_OFFLINE"] = "1"
    env["TRANSFORMERS_OFFLINE"] = "1"
    pythonpath = [str(REPO_ROOT)]
    pythonpath.extend(
        entry for entry in env.get("PYTHONPATH", "").split(os.pathsep) if entry
    )
    env["PYTHONPATH"] = os.pathsep.join(pythonpath)
    return env


def _doc_block_cwd(rel: str, index: int, tmp_path: Path) -> Path:
    # Every example gets its own empty working directory: examples write files
    # such as `projection.safetensors`, which would otherwise land in the
    # checkout and race between concurrent examples.
    if not (rel == "docs/loader-quantized-redirect.md" or (rel, index) == ("docs/weight-loader.md", 0)):
        return tmp_path
    # Give each example a real, offline checkpoint and isolate its export.
    from gptqmodel.models.ports.native.llama.configuration_llama import LlamaConfig
    from gptqmodel.models.ports.native.llama.modeling_llama import LlamaForCausalLM
    from tests.tiny_tokenizer import write_tiny_tokenizer

    checkpoint = tmp_path / "checkpoint"
    config = LlamaConfig(vocab_size=128, hidden_size=16, intermediate_size=32,
                         num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=2)
    model = LlamaForCausalLM(config)
    if rel == "docs/weight-loader.md":
        # Exercise the legacy input converter with a trusted local fixture.
        import torch

        config.save(dst=checkpoint)
        torch.save(model.state_dict(), checkpoint / "pytorch_model.bin")
    else:
        model.save(dst=checkpoint)
    write_tiny_tokenizer(checkpoint)
    return tmp_path


@dataclasses.dataclass(frozen=True)
class _DocBlockOutcome:
    kind: str  # "ok", "failed", "timeout" or "budget"
    returncode: int = 0
    detail: str = ""
    timeout: float = 0.0


def _run_doc_blocks(blocks, tmp_path_factory, *, workers: int, budget: float, block_timeout: float):
    """Run each block in its own subprocess, `workers` at a time, within one wall budget."""

    env = _doc_block_env()
    # Fixtures import GPT-QModel in this process, so build them before the pool starts.
    jobs = [
        (rel, index, block, _doc_block_cwd(rel, index, tmp_path_factory.mktemp("docblock")))
        for rel, index, block in blocks
    ]
    deadline = time.monotonic() + budget

    def run(job):
        rel, index, block, cwd = job
        remaining = deadline - time.monotonic()
        if remaining <= 1:
            return (rel, index), _DocBlockOutcome("budget")
        timeout = min(block_timeout, remaining)
        try:
            result = subprocess.run(
                [sys.executable, "-c", _BLOCK_RUNNER],
                input=block,
                text=True,
                capture_output=True,
                cwd=cwd,
                env=env,
                timeout=timeout,
            )
        except subprocess.TimeoutExpired:
            return (rel, index), _DocBlockOutcome("timeout", timeout=timeout)
        if result.returncode != 0:
            detail = (result.stdout + result.stderr).strip()
            return (rel, index), _DocBlockOutcome("failed", result.returncode, detail[-3000:])
        return (rel, index), _DocBlockOutcome("ok")

    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        return dict(pool.map(run, jobs))


@pytest.fixture(scope="module")
def doc_block_outcomes(request, tmp_path_factory):
    # Run only the examples this session selected (`-k`, node ids, xdist split).
    selected = [
        (item.callspec.params["rel"], item.callspec.params["index"], item.callspec.params["block"])
        for item in request.session.items
        if getattr(item, "originalname", None) == "test_doc_python_example_runs"
    ]
    return _run_doc_blocks(
        selected,
        tmp_path_factory,
        workers=DOC_BLOCK_WORKERS,
        budget=EXECUTION_BUDGET_SECONDS,
        block_timeout=BLOCK_TIMEOUT_SECONDS,
    )


@pytest.mark.docs_blocks
@pytest.mark.parametrize(
    "rel,index,block",
    _EXECUTABLE_BLOCKS,
    ids=[_block_id(rel, index) for rel, index, _block in _EXECUTABLE_BLOCKS],
)
def test_doc_python_example_runs(rel, index, block, doc_block_outcomes):
    outcome = doc_block_outcomes[(rel, index)]
    if outcome.kind == "budget":
        pytest.fail(
            f"docs block execution budget ({EXECUTION_BUDGET_SECONDS}s) exhausted "
            f"before {rel}:{index}; an earlier example is too slow or hangs"
        )
    if outcome.kind == "timeout":
        pytest.fail(
            f"{rel}:{index} did not finish within {outcome.timeout:.0f}s; make the "
            "example cheaper or add it to NOT_EXECUTED_BLOCKS as "
            f"{(rel, _block_digest(block))!r} with a reason"
        )
    if outcome.kind == "failed":
        pytest.fail(
            f"{rel}:{index} failed in a CPU-only, Hub-offline subprocess "
            f"(exit {outcome.returncode}). If it cannot run there, add it to "
            f"NOT_EXECUTED_BLOCKS as {(rel, _block_digest(block))!r} with a reason:\n"
            f"{outcome.detail}"
        )
    assert outcome.kind == "ok", outcome


def test_doc_block_runner_reports_failures_timeouts_and_budget(tmp_path_factory):
    blocks = [
        ("docs/a.md", 0, "pass\n"),
        ("docs/a.md", 1, "raise SystemExit(3)\n"),
        ("docs/a.md", 2, "import time\ntime.sleep(30)\n"),
    ]
    outcomes = _run_doc_blocks(blocks, tmp_path_factory, workers=3, budget=60, block_timeout=3)
    assert outcomes[("docs/a.md", 0)].kind == "ok"
    assert (outcomes[("docs/a.md", 1)].kind, outcomes[("docs/a.md", 1)].returncode) == ("failed", 3)
    assert outcomes[("docs/a.md", 2)].kind == "timeout"

    # Blocks that would start after the wall budget are reported, not run.
    late = _run_doc_blocks(blocks[:1], tmp_path_factory, workers=1, budget=0.5, block_timeout=3)
    assert late == {("docs/a.md", 0): _DocBlockOutcome("budget")}


def test_doc_block_skip_lists_are_current():
    present = {(rel, _block_digest(block)) for rel, _index, block in _ALL_BLOCKS}
    stale = []
    for name, mapping in (
        ("ILLUSTRATIVE_BLOCKS", ILLUSTRATIVE_BLOCKS),
        ("NOT_EXECUTED_BLOCKS", NOT_EXECUTED_BLOCKS),
    ):
        for (rel, digest), reason in mapping.items():
            if not reason.strip():
                stale.append(f"{name}[{rel}, {digest}] has an empty reason")
            elif (rel, digest) not in present:
                stale.append(
                    f"{name}[{rel}, {digest}] matches no block on the page; the block "
                    f"was edited or removed ({reason}): re-review it and update the "
                    "digest, make it runnable, or drop the entry"
                )
    assert not stale, "reviewed doc-block skip entries are stale: " + "; ".join(stale)


def test_doc_block_skips_do_not_depend_on_block_position():
    # A port PR inserts an example mid-page; the reviewed skips below it must
    # keep matching the same blocks rather than shift onto their neighbours.
    page = "docs/supported-models.md"
    blocks = _python_blocks(page)
    skipped = [block for block in blocks if _reviewed_skip(NOT_EXECUTED_BLOCKS, page, block)]
    assert skipped, f"{page} has no skip-listed blocks to exercise"
    inserted = 'from gptqmodel import GPTQModel\nGPTQModel.load("org/new-model")\n'
    shifted = blocks[:1] + [inserted] + blocks[1:]
    assert [block for block in shifted if _reviewed_skip(NOT_EXECUTED_BLOCKS, page, block)] == skipped
    # The inserted block is not reviewed, so it is executed (and fails loudly).
    assert not _reviewed_skip(NOT_EXECUTED_BLOCKS, page, inserted)
    # The same content on another page is not covered by this page's review.
    assert not _reviewed_skip(NOT_EXECUTED_BLOCKS, "docs/other.md", skipped[0])


def test_every_gptqmodel_doc_block_is_executed_or_reviewed():
    gptq_blocks = {
        (rel, index)
        for rel, index, block in _ALL_BLOCKS
        if GPTQMODEL_IMPORT.search(block)
    }
    executed = {(rel, index) for rel, index, _block in _EXECUTABLE_BLOCKS}
    skipped = {
        (rel, index)
        for rel, index, block in _ALL_BLOCKS
        if _reviewed_skip(NOT_EXECUTED_BLOCKS, rel, block)
        or _reviewed_skip(ILLUSTRATIVE_BLOCKS, rel, block)
    }
    reviewed = executed | skipped
    assert gptq_blocks <= reviewed, (
        "gptqmodel doc blocks are neither executed nor skip-listed: "
        f"{sorted(gptq_blocks - reviewed)}"
    )


def test_calibration_config_examples_use_the_post_4724_api():
    # One public class: the looper re-export is the same object, not a copy.
    assert CalibrationConfig is gptqmodel.CalibrationConfig
    assert CalibrationConfig is gptqmodel.quantization.CalibrationConfig

    # `prepare_dataset` is `init=False`; only `bind()` sets it.
    with pytest.raises(TypeError):
        CalibrationConfig(dataset=["a"], prepare_dataset=lambda *a, **k: None)
    bound = CalibrationConfig(dataset=["a"], concat_size=16).bind(lambda *a, **k: None)
    assert bound.prepare_dataset is not None

    # No checked block constructs a pre-bound config, and the lifecycle page
    # shows the `bind()` form.
    for rel in DOC_FILES:
        for block in _python_blocks(rel):
            assert not pcre.search(r"CalibrationConfig\([^)]*prepare_dataset\s*=", block), (
                f"{rel}: a CalibrationConfig block passes `prepare_dataset=`; "
                "use `CalibrationConfig(...).bind(model.prepare_dataset)`"
            )
    lifecycle = _read("docs/quantization-lifecycle-contracts.md")
    assert "CalibrationConfig.bind(" in lifecycle or ").bind(model.prepare_dataset)" in lifecycle


def test_rotation_is_a_config_field_not_a_quantize_kwarg():
    assert "rotation" in {f.name for f in dataclasses.fields(QuantizeConfig)}
    assert "rotation" not in inspect.signature(BaseQModel.quantize).parameters

    for rel in DOC_FILES:
        for block in _python_blocks(rel):
            assert not pcre.search(r"quantize\([^)]*\brotation\s*=", block), (
                f"{rel}: rotation is a QuantizeConfig field, not a quantize() kwarg"
            )


def test_eora_generation_saves_where_the_readme_loads():
    generation = _read("docs/eora/eora_generation.py")
    assert "path=eora_path," in generation
    assert "os.path.join(quant_path, eora_path)" not in generation

    readme = _read("docs/eora/README.md")
    save_paths = pcre.findall(r"--eora_save_path\s+(\S+)", readme)
    assert save_paths, "the README no longer documents --eora_save_path"
    load_paths = pcre.findall(r"Lora\([^)]*?\bpath='([^']*)'", readme, pcre.S)
    assert load_paths, "the README inference example no longer sets Lora.path"
    for load in load_paths:
        assert load == load.strip(), f"Lora.path has surrounding whitespace: {load!r}"
        assert load in save_paths, (
            f"README loads the adapter from {load!r} but saves it to {save_paths!r}"
        )


# Accelerate's placement keywords, removed from GPT-QModel's loaders in #6473.
REMOVED_LOADER_KWARGS = ("device_map", "max_memory", "offload_folder", "offload_state_dict", "offload_buffers")


@pytest.mark.parametrize("kwarg", REMOVED_LOADER_KWARGS)
def test_gptqmodel_loaders_reject_accelerate_placement_kwargs(kwarg):
    """The keyword the docs guard below forbids really is rejected (#6507)."""

    from gptqmodel import GPTQModel

    with pytest.raises(TypeError, match=rf"`{kwarg}`.*placement"):
        GPTQModel.load("/nonexistent/checkpoint", **{kwarg: "auto"})


def test_doc_loader_examples_use_placement_not_device_map():
    """No doc example passes a removed placement keyword to a GPT-QModel loader (#6507).

    Skip-listed blocks (checkpoint downloads, CUDA) never execute here, so a
    removed keyword in them would only surface when a reader copies the block.
    This check is static and covers every block, executed or not.
    """

    offenders = []
    for rel in (*DOC_FILES, "README.md"):
        for index, block in enumerate(_python_blocks(rel)):
            try:
                tree = ast.parse(block)
            except SyntaxError:
                continue  # test_every_doc_python_block_compiles reports it
            for node in ast.walk(tree):
                if not (
                    isinstance(node, ast.Call)
                    and isinstance(node.func, ast.Attribute)
                    and node.func.attr == "load"
                    and isinstance(node.func.value, ast.Name)
                    and node.func.value.id == "GPTQModel"
                ):
                    continue
                for keyword in node.keywords:
                    if keyword.arg in (*REMOVED_LOADER_KWARGS, "dtype", "device", "p2p", "kernel", "state"):
                        offenders.append(
                            f"{rel} block {index} line {node.lineno}: GPTQModel.{node.func.attr}({keyword.arg}=...)"
                        )
    assert not offenders, (
        "GPT-QModel loaders take `placement=` (docs/weight-loader.md); these examples raise TypeError:\n"
        + "\n".join(offenders)
    )


def test_eora_scripts_leave_the_allocator_default_to_gptqmodel():
    """The documented EoRA entry points must not force a CUDA-only allocator.

    ``expandable_segments:True`` plus ``torch.cuda.empty_cache()`` corrupts
    ordinary Torch results on ROCm 10.1 / gfx1201, so ROCm defaults to
    ``expandable_segments:False``. The scripts import ``gptqmodel`` before
    Torch, and ``gptqmodel._alloc_conf.apply_default_alloc_conf()`` installs
    the right per-platform default; an unconditional override here silently
    replaced it for every user following ``docs/eora/README.md`` (#5121).
    """

    for rel in (
        "docs/eora/eora_generation.py",
        "docs/eora/post_quant_eora_generation.py",
        "docs/eora/evaluation.py",
        "docs/eora/eora_load_and_inference.py",
    ):
        source = _read(rel)
        assert 'os.environ["PYTORCH_ALLOC_CONF"]' not in source, (
            f"{rel} overrides the allocator default that gptqmodel installs"
        )


@pytest.mark.parametrize("doc, source, symbol, cited", CONTRACT_REFS)
def test_contract_reference_resolves(doc, source, symbol, cited):
    source_path = REPO_ROOT / source
    assert source_path.is_file(), f"{doc} cites a missing file: {source}"

    lines = source_path.read_text(encoding="utf-8").splitlines()
    definition = pcre.compile(
        rf"^\s*(?:async\s+)?(?:def|class)\s+{pcre.escape(symbol)}\b"
        rf"|^\s*{pcre.escape(symbol)}\s*(?::[^=]+)?="
    )
    hits = [index + 1 for index, line in enumerate(lines) if definition.match(line)]
    assert hits, f"{doc} cites `{symbol}`, which is not defined in {source}"

    if cited is None:
        return

    if cited == SYMBOL_CITATION:
        citation = f"{Path(source).name}::{symbol}"
        assert citation in _read(doc), f"{doc} no longer cites {citation}"
        return

    assert f"{Path(source).name}:{cited}" in _read(doc), (
        f"{doc} no longer cites {Path(source).name}:{cited}"
    )
    nearest = min(hits, key=lambda line: abs(line - cited))
    assert abs(nearest - cited) <= LINE_WINDOW, (
        f"{doc} cites `{symbol}` at {source}:{cited}, but it is defined at {hits}"
    )


def test_every_documented_source_symbol_citation_resolves():
    """Any `gptqmodel/...py::symbol` citation must name a real definition.

    `CONTRACT_REFS` is the reviewed list of citations a page's argument depends
    on, but a page can add a symbol citation without updating the tuple. This
    pass resolves every symbol-form citation under `docs/`, so the preferred
    citation form cannot rot on an unlisted page.
    """

    citations = set()
    for rel in DOC_FILES:
        for match in SOURCE_SYMBOL_CITATION.finditer(_read(rel)):
            citations.add((rel, match.group(1), match.group(2)))
    assert citations, "no `gptqmodel/...py::symbol` citations found under docs/"

    missing = []
    for doc, source, symbol in sorted(citations):
        source_path = REPO_ROOT / source
        if not source_path.is_file():
            missing.append(f"{doc}: {source} does not exist")
        elif not _defines_symbol(source_path.read_text(encoding="utf-8"), symbol):
            missing.append(f"{doc}: {source}::{symbol}")
    assert not missing, "documented source symbols no longer resolve: " + "; ".join(missing)


def test_models_base_citations_use_the_symbol_form():
    """Every guarded ``models/base.py`` citation must name its symbol.

    ``base.py`` grows with nearly every fix PR, so a ``base.py:N`` citation
    drifts within a couple of merges and turns ``main`` red (#5201). The symbol
    form resolves against the definition instead of an offset.
    """

    line_citations = [
        (doc, symbol, cited)
        for doc, source, symbol, cited in CONTRACT_REFS
        if source == "gptqmodel/models/base.py" and isinstance(cited, int)
    ]
    assert not line_citations, (
        "cite `gptqmodel/models/base.py` by symbol, not line number: "
        f"{line_citations}"
    )


def test_gptq_citations_use_the_symbol_form():
    """Every guarded ``quantization/gptq.py`` citation must name its symbol.

    ``gptq.py`` keeps growing, and ``hessian_inverse`` moved from line 2121
    within a day of the #5325 triage (#5294), so a ``gptq.py:N`` citation
    drifts within a couple of merges and turns ``main`` red. The symbol form
    resolves against the definition instead of an offset.
    """

    line_citations = [
        (doc, symbol, cited)
        for doc, source, symbol, cited in CONTRACT_REFS
        if source == "gptqmodel/quantization/gptq.py" and isinstance(cited, int)
    ]
    assert not line_citations, (
        "cite `gptqmodel/quantization/gptq.py` by symbol, not line number: "
        f"{line_citations}"
    )
