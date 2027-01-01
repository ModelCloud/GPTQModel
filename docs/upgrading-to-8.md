<!-- SPDX-FileCopyrightText: 2026 ModelCloud.ai
SPDX-License-Identifier: Apache-2.0 -->

# Moving from GPT-QModel 7.15 to 8.0

8.0 is under development. Keep your 7.15 environment and a known-good checkpoint
until you have compared both versions on the same inputs. For the published API,
use the [7.15 README](https://github.com/ModelCloud/GPTQModel/blob/v7.15.0/README.md).

## Configuration ownership

The public constructors reject retired spellings. `QuantizeConfig` also raises
`TypeError` for fields owned by another method, even when set to their defaults.
For example, remove GPTQ options such as `static_groups` and `damp_percent`
when selecting AWQ.
The factory can infer AWQ from `format="gemm"` alone. Specifying
`method="gptq"` alongside that format raises `ValueError`. Use
`QuantizeConfig(method="awq", format="gemm")` for an explicit AWQ recipe.
Read external quantization metadata with `QuantizeConfig.from_quant_config(payload)`.

| Control | Owner |
| --- | --- |
| Quantization method and storage | `method`, `format`, `bits`, `sym` |
| Kernel selection and resource limits | Typed `backend=` and `runtime=RuntimeConfig(...)` |
| Quantization worker pool | `quant.placement = PlacementConfig(device=..., compute_device_filter=..., p2p=...)` |
| Inference placement | `GPTQModel.load(..., placement=PlacementConfig(...))` |
| Scratch storage | `quant.offload = OffloadConfig(enabled=True, path=...)` |
| Calibration capture | `CalibrationConfig(dataset=..., device=...)` |
| Torch linear kernel compilation | `RuntimeConfig(torch_compile=False)` |
| Generation compilation and cache | `model.generate(..., compile=CompileConfig(enabled=False), kv=KVCacheConfig(backend="static", max_cache_len=2048))` |
| Request scheduling | `batching=BatchConfig(...)` on the dispatcher or `ServerConfig(batch=2, queue=4)` for serving |
| Serving | `model.serve(ServerConfig(port=8000))` |
| Checkpoint publication | `model.save(dst, config=SaveConfig(...))` |

Dynamic rules accept fields declared by the selected recipe, including fields
added by subclasses. Keep `placement`, `runtime` and `offload` on the recipe.
For GGUF, choose a quantization type such as `bits="q4_k_m"` and omit the
fixed fields `group_size`, `sym` and `desc_act`.

Native serving always uses [continuous batching](continuous-decoding.md#http-batch-and-queue-limits).
`ServerConfig(batch=2, queue=4)` allows two active requests and four waiting.
Changing `mode` controls how the server starts. Both modes use the same scheduler.

`model.serve()` now runs the server in a background thread by default, with
or without the Python GIL. Omit the old `async_mode=True` argument. Save the
returned handle with `ready = model.serve(ServerConfig(port=8000))`. Use
`await ready` in async code or `ready.result(timeout=30)` in synchronous code.
The handle resolves to `True` once the server is listening and raises on startup
failure. Call `model.serve_shutdown()` when finished. To block until shutdown, use
`model.serve(ServerConfig(mode="sync"))`.

The port must be an integer from 0 to 65535. Port 0 asks the operating system
to choose a free port.

## Start in a separate environment

Use Python 3.11 or later and install a PyTorch build for your hardware
(2.15.0 or later). From the root of an 8.0 source checkout, run
`python -m pip install .` and then `gptqmodel doctor`. Record the checkout
with `git rev-parse HEAD` so you can reproduce the run.

The main package now uses its own model definitions, generation and weight
loader. Transformers is optional for parity tests. Install [PEFT and Optimum](peft.md)
for LoRA interoperability or [Evalution](measurement.md) for task benchmarks.
Check the [model table](supported-models.md) for your exact task, processor
inputs and quantizable components, especially for speech and vision checkpoints.

## Triton dependency removal

For GPTQ checkpoints, replace `BACKEND.GPTQ_TRITON` and `BACKEND.TRITON`
with `BACKEND.GPTQ_TORCH` or use AUTO. Explicit requests for the removed
backend fail. Existing GPTQ checkpoints load without conversion.
Other formats retain their own backend choices.

Remove the `[triton]` extra from `gptqmodel` and `gptqmodel-torch` installs.
Neither package declares a Triton dependency. PyTorch may still install
Triton for its own compiler. The standalone runtime ships no Triton kernels.
For gated delta models, replace `triangular_solver="triton"` with
`triangular_solver="auto"`. See the [solver dispatch table](gated-delta-triangular-solve.md).

For direct decoder calls, import `paro_dequantize` from
`gptqmodel.quantization.paro.modules.dequant` and `awq_dequantize` from
`gptqmodel.quantization.awq.modules.dequant`. Both dispatch to native CUDA
on eligible NVIDIA workloads and retain Triton fallbacks.

The following operations can run without Triton. Native CUDA kernels use
CUDA Python bindings and NVRTC on supported NVIDIA devices. A model may
still use a separate Triton operation in the same forward.

| Operation | Migration | Remaining dependency |
| --- | --- | --- |
| GPTQ INT2/3/4/8 | [Packed weight decoding](triton-dispatch.md) uses CUDA on SM80+. | Wide INT3 FP32 output retains Triton when enabled. |
| MXFP8 | On SM89+, CUDA handles W8A16 through 16 rows with up to 32 MiB of weights, or 17–64 rows with up to 16 MiB. | Larger workloads prefer Triton when installed. |
| W4A FP8 | Token packing, INT4 unpacking and packed grouped FP8 GEMM use CUDA. | NVFP4 has a separate packer. |
| NVFP4 | CUDA handles W4A activation packing, decoding, group accumulation, wide bias and range repair. | [W4A16 on SM89+](nvfp4.md#execution-paths) prefers CUDA through 16 rows, or 32 rows with at most 8 MiB of packed weights. Larger prefills prefer Triton when installed. |
| Jet Nemotron | BF16 chunk-state products use PyTorch batched matrix multiplication with FP32 output on NVIDIA SM80+. | No Triton kernel is required for this operation. |
| FP8 W8A16 | BF16 lean prescale, output repair, block weight decoding and BF16 block overflow repair use CUDA. | Fused block GEMV still uses Triton. |
| QQQ | Token quantization and [checkpoint repacking](qqq-kernel-selection.md#compiled-portable-forward) use CUDA on eligible NVIDIA devices. | The optional W4A8 Triton GEMM remains available. |
| Rank-16 LoRA | [Vector decode](torch-streaming-decode-dtype.md#cuda-and-hip-vector-decode) runs on CUDA for SM89, SM120 and SM121, and through HIPRTC on gfx1201. | The prefill epilogue uses CUDA, HIPRTC or Torch. Ada prefill uses CUDA for supported packed INT4 tiles. ROCm retains Triton for tiled weight decoding. |
| bitsandbytes | [Scale expansion and standalone NF4/FP4 decoding](bitsandbytes-4bit-decode.md) use CUDA or Torch. | The tuned RDNA fused GEMM still uses Triton. |
| TWLA | CUDA performs FP16 narrowing and marks rows requiring repair. | The fused ternary GEMM still uses Triton. |
| LeapQuant | Replace `LeapQuantConfig(use_triton=...)` with `LeapQuantConfig(use_cuda=...)`. | The step and sketch kernels use native CUDA or Torch. |
| Paro | Use `paro_sym_ste_cuda`, `paro_affine_ste_cuda` and `paro_affine_ste_cuda_backward` in place of the corresponding `_triton` settings. | [Native dequantization](paro.md) supports inference. The separate inference GEMM still has a Triton backend. |
| Tetra | Replace `BACKEND.TETRA_TRITON` with `BACKEND.TETRA_CUDA` on NVIDIA. | Use `BACKEND.TETRA_TORCH` for portable execution. |
| LLVQ | CUDA handles ranking, unranking and Golay shortlist selection. | Torch remains the portable implementation. |
| TT blockfloat | Out-axis decode uses CUDA for GEMV and split reduction. | Tiled prefill still uses Triton. |
| FTQ | GB10 uses CUDA for split reduction and gated output. | Beam search and compressed matrix multiplication still use Triton. |
| MACaQ | NVIDIA CUDA decodes W4A16 MXFP4 weights and packs MXFP4 activations. | ROCm keeps the Triton decoder. The W4A4 GEMM and some rotated batches still use Triton. |
| GGUF | SM80+ CUDA handles bias and overflow repair for Q1_0, Q4_K, Q5_K and Q6_K. | The fused product and fallback repair still use Triton. |
| AWQ | Marlin weight decoding and group clipping use CUDA for contiguous supported tensors and bounded Torch operations elsewhere. | GEMV and GEMM still have Triton paths. |
| [Iterative-GPTQ](iterative-gptq.md#native-signed-scales) | Signed W3/W4 G128 loads with Torch on CPU and NVIDIA CUDA. Explicit W4 FP16 Marlin uses the existing CUDA kernel. | Signed checkpoints bypass Triton. |
| NFX | NF28 tile packing, weight decoding, selected prefill and split-K reductions, and NF57 residue and digit conversion use native CUDA on eligible devices. | NF28 projection still has Triton kernels. |

SealKV uses CUDA for scale fitting, single and paired rotations and replay on supported devices. Standalone encoding also runs without Triton. When Triton is installed, large batches and width 256 prefer its encoder. Fused encoding and single-query attention still use Triton.

The full package still has optional Triton backends where a faster CUDA
replacement has yet to be verified for the supported formats and devices.
For example, [MDBF](mdbf-triton-kernel.md) covers additional GPU families
and [AWQ on ROCm](rocm-rdna4.md) has device-specific requirements.
Use automatic selection unless you need a specific backend.

## Port an existing script

| Task | 8.0 call or option |
| --- | --- |
| Open an existing packed checkpoint | `GPTQModel.load(src="./packed")` reads the saved quantization settings. |
| Prepare dense weights for GPTQ | `GPTQModel.load(src="./dense", quantization=GPTQConfig(bits=4))` |
| Supply calibration samples and batching | `model.quantize(CalibrationConfig(dataset=texts, batch_size=1))` |
| Save the result | `model.save(dst="./packed")` uses flat output by default. Set `config=SaveConfig(shard=ShardConfig(layout="single"))` for one weight file. |
| Control placement and precision | Use `placement=` for device placement and `dtypes=` for storage and compute policy. |
| Load a Hub adapter | Supply a `RemoteAdapter` with a pinned revision and SHA-256 digest. |

Import the model and config classes above from `gptqmodel`. Positional source
and destination arguments still work. See the [keyword migration table](loader-quantized-redirect.md)
for old spellings, authentication and processor options, and the
[adapter guide](weight-loader.md#remote-adapters) for verification.

If you reuse a `DtypeConfig`, put specific patterns before broad ones.
The config takes a read-only snapshot of `dynamic`. Editing the original
mapping later has no effect. Use `dataclasses.replace(config, dynamic=new_rules)`
to create an updated policy. See [rule order and equality](loader-quantized-redirect.md#reusing-dtype-rules).

### Check storage after a manual cast

`model.dtypes` describes the tensors at load time. If you later cast a dense
Torch module, take a fresh snapshot of the underlying module. This offline
example shows why an earlier plan can still report FP32 after a cast.

```python
import torch
from gptqmodel import DtypePlan

layer = torch.nn.Linear(4, 2, dtype=torch.float32)
before = DtypePlan.from_model(layer, compute=torch.float32)
layer.to(dtype=torch.bfloat16)
after = DtypePlan.from_model(layer, compute=torch.float32)
assert before.for_tensor("weight") == torch.float32
assert after.for_tensor("weight") == torch.bfloat16
```

The compute argument stays fixed here to isolate the storage change.
For a loaded GPT-QModel wrapper, inspect `model.model` with the intended
compute dtype. See [resolved storage](loader-quantized-redirect.md#inspecting-resolved-storage).

## Preview a mixed recipe offline

This example shows the policy for a mixture-of-experts model before downloading
any weights. It keeps the router in its original precision and assigns three
bits to experts and four to other targeted projections.

```python
from gptqmodel import KEEP, Quantize, RecipeMix

recipe = RecipeMix("gptq:int4", experts="gptq:int3", router=KEEP)
plan = Quantize(recipe, model="org/model", data=["Sample for preview only."])
print(plan.explain())
```

Replace the placeholder model and sample with a supported checkpoint and
representative data before calling `run = plan.Run()`. Inspect `run.log` for
per-module results. Save with `saved = run.save("./packed")` and reopen with
`saved.load()`. The preview describes the rules. Actual target coverage depends
on the model. For a calibration-free first run, try `"rtn:int4"` and omit
`data=`. See [recipe syntax and rule priority](quantize-api.md).

## Validate the upgrade

1. **Check inputs first.** Compare token IDs, prompt formatting and padding
   on a fixed sample. Use boolean or integer 0/1 masks for tokenizer output.
   A standalone all-zero float mask can mean every token is visible.
   See [mask conventions](attention-mask-keep-classification.md).
2. **Compare like with like.** Keep calibration rows, batch size, device,
   backend and generation settings fixed. Start with a dense baseline and
   measure the saved, reloaded checkpoint on the same held-out inputs.
   [Evaluation](measurement.md) covers perplexity and distribution comparisons.
3. **Check the deployment runtime.** A method and its saved format can have
   different names. Verify the [backend and format combination](support-matrix.md)
   before converting a large model. Test prompt processing and token-by-token
   decoding separately. For cache changes, compare against the dense cache
   with the [KV calibration tool](../scripts/calibrate_kv_cache.py).

[8.0 change summary](changelog/recent.md#80-development) · [Documentation index](README.md)
