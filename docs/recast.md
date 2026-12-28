# ReCast

ReCast is a calibrated weight-only quantization method for decoder blocks. It
optimizes a floating-point copy of the current block together with the fixed
codes and trainable scale/zero grids of the preceding blocks, then rounds the
shaped weights on those grids. The implementation follows the published
algorithm in [ReCast](https://arxiv.org/abs/2612.19368) and is clean-room: no
official implementation was available, so no code was copied.

## Quantization flow

1. Each block captures its input second moments `h_j = sum_t x_tj^2 / T` from
   the quantized prefix stream.
2. For every linear layer, Eq. 12-13 enumerates clipping ratios and zero-point
   candidates and picks the grid minimizing the second-moment-weighted rounding
   error. Signed, asymmetric and ternary grids are supported.
3. The block is shaped with Adam for `steps` iterations. The objective combines
   the squared per-token output error against the pristine block output with a
   grid-attraction penalty on the current block. Earlier blocks in the prefix
   window only update their scale/zero parameters while their codes stay fixed.
4. After shaping, prefix grids are rounded to FP16, the prefix output is
   replayed to refresh the current block input, and every layer is encoded with
   the selected fixed-grid plugin: `gptq` (sequential error feedback on the
   damped calibration Hessian) or `rtn`.
5. Codes are packed into `recast-uniform-v1`, scales and asymmetric zero points
   are stored as FP16, and the module decodes output-row tiles on the fly.

## Storage and decode

`recast_codes` stores row-major uniform codes. Signed and asymmetric modes pack
the `bits`-bit code stream low-bit first with zero padding at the row end.
Ternary mode packs five base-3 trits per byte, lowest digit first, and rejects
invalid full or partial bytes.

`recast_scales` stores one FP16 scale per row group. Signed mode encodes a
mirrored zero candidate `z = z0 - 1` by negating the scale and storing the
complementary code `M - K`, so decoding always uses the fixed zero `z0`. This
preserves the sign without an extra direction bit. Asymmetric mode also stores
`recast_zeros` in FP16. Ternary mode has a fixed zero of one and stores no zero
tensor.

For `out_features = N`, `in_features = K`, and `G` groups, a projection stores
`N * (packed_code_bytes + 2 * G)` bytes for signed or ternary mode, and
`N * (packed_code_bytes + 4 * G)` bytes for asymmetric mode. The signed 2-bit
layout at 4096x4096 with group size 128 is 2.125 bits per weight; asymmetric is
2.25 bits per weight; ternary is 1.7265625 bits per weight. These counts include
FP16 group metadata and code padding but exclude the linear bias, file headers,
and unquantized tensors.

The kernel keeps only the packed buffers and canonical linear bias. Inference
decodes bounded output-row tiles in wide precision, runs the reduction in FP32,
adds the bias once in the wide accumulator, and casts back to the input dtype.
Graph capture, compilation and training are not supported.

## Configuration

`ReCastConfig` defaults to signed 2-bit weights, group size 128, `gptq`
rounding, 1000 shaping steps, prefix width 2, and a micro-batch of 2. Set
`ternary=True` with `bits=2` and `sym=True` for ternary weights, or
`sym=False` for asymmetric weights. `desc_act`, `lm_head` quantization, and
shared calibration options that ReCast does not run are rejected. Prefix
optimization keeps modules resident, so `offload_to_disk` is disabled.
Per-layer `dynamic` overrides may only change `bits`. `layout_version` is fixed
at `recast-uniform-v1`.

The checkpoint layout is native to GPT-QModel and is not readable by
Transformers, vLLM, or SGLang. Load it with `GPTQModel.load`; dense export is
not provided.
