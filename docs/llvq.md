# LLVQ

Use `LLVQConfig()` to quantize with the native 2-bit
shape–gain codec. Save and reload with `GPTQModel.save` and `GPTQModel.load`.
The serialized method and checkpoint format are both `llvq`.
On NVIDIA GPUs with CUDA Python bindings and NVRTC, the codec runs native
CUDA kernels for stable Golay shortlisting, integer ranking and reconstruction
of all 24 coordinates. The portable Torch implementation handles CPU, ROCm,
compiled graphs and installations without CUDA bindings. On Apple silicon, `backend="mlx"` (or the automatic MPS
selection) uses native Metal kernels that unrank the packed shell indices and
fuse the block dot product for short token batches. The portable Torch decoder
shares `TetraLinear.forward`; its transient scratch and release flow are
documented in [Tetra and LLVQ portable forward scratch](kernel-scratch-lifecycle.md#tetra-and-llvq-portable-forward-scratch).
Packed-word decode batches and quiet-column scaling use bounded word and
column chunks; see [Tetra, LLVQ and SqueezeLLM codec scratch](kernel-scratch-lifecycle.md#tetra-llvq-and-squeezellm-codec-scratch).

To search all eleven shell radii, override the LLVQ codebook search:

```python
from gptqmodel import CodeBookSearchConfig, LLVQConfig

config = LLVQConfig(codebook_search=CodeBookSearchConfig(preset="all_shells"))
```

The presets `fast`, `balanced` (default),
and `all_shells` control the candidate directions considered for each
24-weight block. Gain selection follows direction search.

The codec searches directions on the union of Leech lattice shells using
the extended binary Golay code. Each group of 24 rotated weights occupies
six little-endian bytes in the `shell_codes` tensor. Bit 47 selects one of two gain centroids. The lower
47 bits index integer lattice vectors of squared length at most 192 in
coordinates scaled by sqrt(8). This ball contains 111,043,117,458,001 points
including the origin. Larger indices are reserved. Decode normalizes the
point to unit length (the origin stays zero), then multiplies by the gain
centroid and row scale. Remaining columns are stored as an exact rotated tail.

GPT-QModel defines its own index ordering. Enumerate parity 0 then 1, and
within each parity enumerate the 4096 Golay messages in ascending order.
For each codeword visit its set bits first, then its clear bits, each in
ascending coordinate order. Rank the legal coordinate sequences
lexicographically. Each coordinate has the form p + 2c + 4k and the sum of
the k values has parity p. Integer suffix counts implement ranking and
unranking without storing the shape codebook.

This implements a shape–gain variant of the [LLVQ paper](https://arxiv.org/abs/2603.11021)
with a bounded approximate angular search and native checkpoint indexing.
Tetra uses a different trellis codebook. The methods share the rotation,
row-scale fitting and block Hessian compensation in GPT-QModel.

## CUDA coset lookup

The CUDA decoder uses the high 12 bits of the 47-bit shape index to look up
the first coset in a 16 KiB directory. Each bucket spans at most three coset
boundaries, so two comparisons give the exact coset. The decoder reuses the
selected offsets to compute the remaining rank. The directory contains only
index metadata generated from the existing coset offsets.

| Stage | Original decoder | Native CUDA decoder |
| --- | --- | --- |
| Select coset | Search all 8,192 cosets in thirteen steps | Look up a directory entry and refine it in two steps |
| Unrank coordinates | Search suffix counts and reload the chosen offset | Keep the chosen offset from the search |

```mermaid
flowchart LR
    A["47-bit shape index"] --> B["Look up the first coset in its bucket"]
    B --> C["Compare up to two nearby coset offsets"]
    C --> D["Subtract the selected coset offset"]
    D --> E["Unrank coordinates using the selected suffix counts"]
```

The shortlist kernel assigns one block per row of 4096 FP32 costs. It compares
costs first and column indices second, treating both signed zeros equally.
After each reduction it removes the winning column from subsequent rounds.
The walk kernel uses signed 64-bit ranks and derives each coordinate from
the first symbol of its residue class plus four times its ordinal.

On NVIDIA GB10, CUDA events measured 30 calls after ten warmups in alternating
order. At 2048 points, ranking took 46.30 µs versus 63.09 µs with Triton.
The eight-candidate shortlist took 159.86 µs versus 165.98 µs. At 262144
points the one-warp decode launch took 658.43 µs versus 687.73 µs. Timings
exclude table generation and the surrounding scale and normalization steps.

## Accuracy checks

Quiet-column equalization takes the median over output rows with nonzero
weights. A live row can still contribute a zero in an individual column.
An entirely zero projection uses unit column multipliers.

```mermaid
flowchart LR
    A["Before: every output row"] --> B["Normalize rows and take the column medians"]
    C["Now: live output rows"] --> D["Normalize rows and take the column medians"]
    E["Entirely zero projection"] --> F["Use unit column multipliers"]
```

The one-gain-bit row of Table 8 uses shells 2 through 12. Equation (1)
gives squared norm `2m` on shell `m`, or `16m` in checkpoint coordinates.
The balanced encoder probes radii from shells 12, 11, 9 and 6 and keeps four
Golay candidates per parity at each radius. The `codebook_search=CodeBookSearchConfig(preset="all_shells")` setting probes
all eleven radii and keeps eight candidates. Both select the highest cosine
among legal candidates and choose the gain that minimizes squared error for
that direction. This is a bounded search. The model quantizer fits the two
gain centroids to its weights and uses the Euclidean vector-GPTQ update
from Appendix I. The spherical-GPTQ experiments additionally retract block
norms during error feedback and optionally solve for gains afterward.
[Paper, Table 8 and Appendix I](https://arxiv.org/html/2603.11021v2)

On 4,096 seeded standard Gaussian vectors with independently fitted gains,
the balanced encoder measured 0.07760 per-weight MSE (standard error
0.00037), or 1.844 bits SQNR using Equation (9). The `codebook_search=CodeBookSearchConfig(preset="all_shells")` setting
measured 0.07756 MSE. Table 8 reports 0.078 MSE and 1.843 bits SQNR.
The codec tests also check the cardinality of each shell against the Leech
theta series and the compensated tail against the Hessian normal equations.

The pretrained CPU smoke test quantizes all 56 projections in the pinned
eight-layer TinyStories Llama and checks greedy generation and next-token
loss after reload. It scored 30.93 dense perplexity and 52.15 LLVQ
perplexity on 103 held-out predictions. These figures describe the four
short passages in the test. To reproduce, cache the test's pinned snapshot
or point `GPTQMODEL_LLVQ_TEST_MODEL` at its local directory and run
`pytest tests/models/test_llvq_pretrained.py tests/test_llvq_codec.py`.

### Llama 3.2 1B base with attention-sink exclusion

On the first sixteen nonoverlapping 2,048-token WikiText-2 raw test windows
(32,752 predictions), the base model scored **9.92 BF16 perplexity**.
Before column scaling, the reloaded LLVQ checkpoint scored **1,017.54**.
With column scaling it scored **15.76**. Both runs used the same balanced
2-bit encoder, source revision `9535bd9b1d1dea6acafbdc4813b728796aeb28da`
of `unsloth/Llama-3.2-1B`, and 128 calibration windows of 512 tokens.
Each of the 112 Hessians retained 65,383 positions after excluding 153 BOS
tokens. Reloaded logits matched the packed model exactly on a 32-token prompt.

On two diagnostic windows, restoring just input column 1417 of the second
block's MLP down projection in the original decoded model reduced perplexity
from 1,051.24 to 37.44. Most rows have very small weights in that column.
Rotation spread quantization error into those entries, and large sink
activations amplified that error. LLVQ now scales unusually small columns
before rotation, using row-normalized median weight magnitudes. The matching
inverse scales enter the Hessian and runtime input transform. The existing
`rotation_signs` tensor stores the signed inverse scales with magnitudes from
1/32 through 1. Older checkpoints with unit magnitudes remain readable.
Regenerating a checkpoint from the source weights applies the correction.

The reference median uses columns with positive typical magnitudes. A column
whose typical magnitude is zero can still be amplified if another column
supplies a positive reference and its own finite range allows the scale.

```mermaid
flowchart LR
    A["Before: all column magnitudes"] --> B["Reference median"]
    C["Now: positive column magnitudes"] --> B
    B --> D["Fit quiet-column multipliers"]
    E["No positive column magnitude"] --> F["Use unit multipliers"]
```
