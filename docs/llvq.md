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
