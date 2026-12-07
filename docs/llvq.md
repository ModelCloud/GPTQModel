# LLVQ

Select `QuantizeConfig(method="llvq")` to quantize with the native 2-bit
shape–gain codec. Save and reload with `GPTQModel.save` and `GPTQModel.load`.
The serialized method and checkpoint format are both `llvq`. The portable
Torch backend decodes the indices during inference.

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

## Accuracy checks

The one-gain-bit row of Table 8 uses shells 2 through 12. Equation (1)
gives squared norm `2m` on shell `m`, or `16m` in checkpoint coordinates.
The balanced encoder probes radii from shells 12, 11, 9 and 6 and keeps four
Golay candidates per parity at each radius. The paper search setting probes
all eleven radii and keeps eight candidates. Both select the highest cosine
among legal candidates and choose the gain that minimizes squared error for
that direction. This is a bounded search. The model quantizer fits the two
gain centroids to its weights and uses the Euclidean vector-GPTQ update
from Appendix I. The spherical-GPTQ experiments additionally retract block
norms during error feedback and optionally solve for gains afterward.
[Paper, Table 8 and Appendix I](https://arxiv.org/html/2603.11021v2)

On 4,096 seeded standard Gaussian vectors with independently fitted gains,
the balanced encoder measured 0.07760 per-weight MSE (standard error
0.00037), or 1.844 bits SQNR using Equation (9). The paper search setting
measured 0.07756 MSE. Table 8 reports 0.078 MSE and 1.843 bits SQNR.
The codec tests also check the cardinality of each shell against the Leech
theta series and the compensated tail against the Hessian normal equations.

The pretrained CPU smoke test quantizes all 56 projections in the pinned
eight-layer TinyStories Llama and checks greedy generation and next-token
loss after reload. It scored 30.93 dense perplexity and 47.63 LLVQ
perplexity on 103 held-out predictions. These figures describe the four
short passages in the test. To reproduce, cache the test's pinned snapshot
or point `GPTQMODEL_LLVQ_TEST_MODEL` at its local directory and run
`pytest tests/models/test_llvq_pretrained.py tests/test_llvq_codec.py`.
