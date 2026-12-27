# Step-5 Preview clean-room fixtures

These small synthetic fixtures freeze the observable Step-5 Preview text, sparse-indexer
MoE and vision behavior. They are inputs to an independent implementation; they are not
checkpoint or tokenizer data.

## Provenance

- Model: `stepfun-ai/Step-5-Preview-BF16`, immutable revision
  `7734b7ffac118d70d8398bfa3eb0fab007eb45b1`.
- Floating-point reference: the publisher's standalone inference implementation from
  that revision, run on CUDA in BF16. The reference test suite passed 20/20 tests on
  2026-12-25.
- Generation environment: isolated CPython 3.12.15 with PyTorch
  2.13.0+cu132, Triton 3.7.1, Transformers 5.15.0 and safetensors 0.8.0, one thread,
  on an NVIDIA RTX 4090.
- Reference cases were generated twice from fresh processes. Every file in
  `config.json`, `case.json`, released weights, inputs and expected outputs is
  byte-identical between the two runs.
- Canonical weights and `layout.json` were produced deterministically from the released
  state and the documented key bijection. They are not candidate outputs.
- `window/sampling.safetensors` and `window/sampling.json` are a GPT-QModel API fixture,
  not publisher-engine output: they were generated on CPU with the pre-change GPT-QModel
  shared generation implementation, seed 817, temperature 0.8, top-k 5, three new tokens,
  cached decoding, EOS 9999. Two fresh runs produced identical tokens. Sampling RNG is
  device-dependent, so replay this one fixture on CPU.

## Files

Each case directory has:

- `config.json`: released-schema configuration. `rope_scaling` is the released form;
  the canonical config parser must also accept a `rope_parameters` mapping carrying a
  per-layer `rope_theta` list.
- `layout.json`: map from every released tensor name to its canonical runtime name,
  shape and dtype.
- `weights.safetensors`: canonical runtime tensor names, stored dtypes preserved
  (BF16 activations/projections, FP32 protected norms/router/indexer state).
- `inputs.safetensors`: detached CPU tensors in the original dtypes.
- `expected.safetensors`: detached CPU reference outputs. Floating outputs are stored as
  produced: FP32 logits and BF16 vision features.
- `case.json`: fixed seeds and generation lengths.
- `sampling.safetensors` / `sampling.json` (window only): seeded sampling fixture.

All fixture tensors are CPU copies for storage. They do not assert CPU FP32 reference
accuracy.

## Cases

`window`: two sliding-attention layers, window 4, hidden 16, 4 query heads and 2 KV
heads. Inputs include full ids, left-padded and right-padded masks, valid compacted ids,
and one-token continuations. Expected outputs cover full and masked logits, cached and
uncached greedy tokens, reorder and batch-repeat/select logits, and seeded sampling.

`dense`: one full-attention layer with half rotary width and llama3 scaling factor 2.0,
original max 64, high-frequency factor 8. Expected logits and cached/uncached greedy
tokens.

`sparse`: one sparse full-attention layer with 4 routed experts (top-2), an independent
shared expert, 2 provider groups and 2 indexer heads, proxy width 16, indexer rotary 8,
region size 8, top-k 2 and a 34-token sequence. Expected logits and cached/uncached
greedy tokens.

`vision`: two 32x32 overview images, three 16x16 crops with `num_patches=[2,1]`, and a
32-wide text backbone. Expected projected features in crop-before-overview order,
overview-only features, full multimodal logits, overview-only logits, pre-projected
`image_embeds` logits, and cached/uncached greedy tokens for both multimodal forms.

`vision_rect`: a 16x24 image with CLS token, pre and post LayerNorm, disabled layer
scale and no projector bias. Expected features and logits.

## Replay

Replay in the designated GPT-QModel environment (Torch 2.15 / Transformers 5.26 ABI)
on CPU or CUDA. Load `config.json` and `weights.safetensors` strictly by canonical
name, preserving dtypes. The model must return FP32 logits. For `window` sampling,
replay on CPU with the seed and sampling settings in `sampling.json`. For the vision
crop case, pass overview pixels, crop pixels and `num_patches` through the multimodal
API described in `SPEC.md`; the pre-change port did not implement that API.

Comparison rules:

- Token ids, cache lengths, masks and other discrete outputs must match exactly.
- Every floating tensor is accepted when
  `abs(actual - expected) <= 3 * 2^-7 * max(1, abs(expected))` elementwise. This is a
  three-BF16-ulp bound, relative to a unit floor. The `3` factor is retained from the
  pre-change baseline replay and was not widened.
- Check the full case output, not only the largest element.

## Measured replay of the pre-change baseline

The frozen baseline (which predates the corrected vision norm, final residual rounding
and crop/overview API) was replayed against the reference on CPU and CUDA. Maximum
absolute differences on supported paths were:

| Output | CPU | CUDA |
| --- | ---: | ---: |
| window full logits | 0.013916 | 0.009766 |
| window masked valid logits | 0.016846 | 0.011719 |
| window chunked logits | 0.013916 | 0.013916 |
| window crop-tail logits | 0.010742 | 0.007813 |
| window reorder / normal next logits | 0.005859 | 0.004883 |
| dense logits | 0.006714 | 0.006714 |
| sparse logits | 0.015625 | 0.023438 |
| vision overview features | 0.003906 | 0.001953 |
| vision overview logits | 0.017578 | 0.019531 |
| vision_rect features | 0.001953 | 0.001953 |
| vision_rect logits | 0.015625 | 0.011719 |

Every cached and uncached greedy token sequence matched exactly on both devices. The
sampling fixture matched exactly on CPU. The largest tolerance utilization was 1.0
(CUDA sparse logits) and 0.75 on CPU; no disagreement was hidden by widening the bound.
The `vision_rect` baseline run required correcting the known FP32 vision-final-norm
dtype defect in memory; a clean-room implementation must use the vision activation
dtype for that norm.

The pre-change baseline does not implement the crop/overview/`image_embeds` multimodal
API, so full `vision` replay and the corrected `vision_rect` norm remain acceptance
targets for the replacement implementation.
