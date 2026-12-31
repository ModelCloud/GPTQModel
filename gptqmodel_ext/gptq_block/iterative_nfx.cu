// SPDX-FileCopyrightText: 2026 ModelCloud.ai
// SPDX-License-Identifier: Apache-2.0
#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_runtime.h>
#include <torch/library.h>

// gptqmodel_nfx.core stores eight values per group: five sign/exponent
// bytes followed by 23 or 52 mantissa bytes. Zero metadata denotes an
// escape, whose first four payload bytes index the raw IEEE side table.
namespace {
namespace nf28 {
using U = unsigned;
__global__ void cutlass_iterative_pack28(const U* x, U* p, U* e, U* ctr, int groups, int base, int cap) {
    int g = blockIdx.x * blockDim.x + threadIdx.x;
    if (g >= groups) return;
    U bits[8], q[8] = {};
    bool ok = true;
#pragma unroll
    for (int j = 0; j < 8; j++) {
        U v = bits[j] = x[g * 8 + j], d = ((v >> 23) & 255) - base;
        ok &= d < 16;
        U meta = __brev((v >> 31) * 16 + (d & 15)) >> 27;
        q[(5 * j) / 32] |= meta << (5 * j % 32);
        if (j == 6) q[1] |= meta >> 2;
    }
    ok &= (q[0] | q[1]) != 0;
    if (!ok) {
        U i = atomicAdd(ctr, 1U);
        if (i >= cap) return;
#pragma unroll
        for (int j = 0; j < 8; j++) {
            e[i * 8 + j] = bits[j];
            q[j] = 0;
        }
        q[1] = i << 8;
        q[2] = i >> 24;
    } else {
#pragma unroll
        for (int j = 0; j < 8; j++) {
            int pos = 40 + 23 * j, s = pos % 32;
            U v = __brev(bits[j]) >> 9;
            q[pos / 32] |= v << s;
            if (s > 9) q[pos / 32 + 1] |= v >> (32 - s);
        }
    }
#pragma unroll
    for (int j = 0; j < 7; j++) p[g * 7 + j] = q[j];
}
template <int mode>
__global__ void cutlass_iterative_read28(const U* p, const U* e, const long long* idx, const signed char* c,
                                         const float* s, void* out, int n, int k, int base, int source_rows,
                                         int cap) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n * k) return;
    long long row = idx ? idx[i / k] : i / k;
    if (row < 0 || row >= source_rows) {
        if (mode == 0)
            ((float*)out)[i] = NAN;
        else
            ((double*)out)[i] = NAN;
        return;
    }
    int loc = row * k + i % k;
    U v;
    {
        int g = loc / 8, j = loc % 8;
        const U* q = p + 7 * g;
        if (!(q[0] | (q[1] & 255))) {
            U esc = (q[1] >> 8) | (q[2] << 24);
            v = esc < cap ? e[esc * 8 + j] : 0x7fc00000u;
        } else {
            int pos = 40 + j * 23, t = pos % 32, u = pos / 32;
            U a = q[u] >> t;
            if (t > 9) a |= q[u + 1] << (32 - t);
            U meta = __brev(j == 7 ? q[1] >> 3 : __funnelshift_r(q[0], q[1], j * 5)) >> 27;
            v = ((meta >> 4) << 31) | ((base + (meta & 15)) << 23) | (__brev(a) >> 9);
        }
    }
    float w = __uint_as_float(v);
    if (mode == 0)
        ((float*)out)[i] = w;
    else if (mode == 1)
        ((double*)out)[i] = w;
    else
        ((double*)out)[i] = double(__fmul_rn(float(c[i]), s[i / 128])) - double(w);
}

}  // namespace nf28
namespace nf57 {
using U = unsigned long long;
using B = unsigned char;
__global__ void cutlass_iterative_pack57(const U* x, B* p, U* e, unsigned* counter, int base, int n,
                                         int maxe) {
    int i = blockIdx.x * 128 + threadIdx.x;
    if (i >= n) return;
    x += 8 * i;
    p += 57LL * i;
    U meta = 0;
    bool ok = true;
    U bits[8];
#pragma unroll
    for (int j = 0; j < 8; j++) {
        U v = x[j];
        int d = ((v >> 52) & 2047) - base;
        ok &= unsigned(d) < 16;
        meta = (meta << 5) | ((v >> 63) << 4) | (d & 15);
        bits[j] = __brevll(v) >> 12;
    }
    if (!ok || !meta) {
        unsigned idx = atomicAdd(counter, 1u);
        if (idx >= maxe) return;
        for (int j = 0; j < 8; j++) e[idx * 8 + j] = x[j];
        for (int j = 0; j < 57; j++) p[j] = 0;
        for (int j = 0; j < 4; j++) p[5 + j] = idx >> (8 * j);
        return;
    }
    meta = __brevll(meta) >> 24;
#pragma unroll
    for (int j = 0; j < 5; j++) p[j] = meta >> (8 * j);
#pragma unroll
    for (int j = 0; j < 4; j++) {
        U a = bits[2 * j] | (bits[2 * j + 1] << 52), b = bits[2 * j + 1] >> 12;
#pragma unroll
        for (int k = 0; k < 13; k++) p[5 + j * 13 + k] = k < 8 ? a >> (8 * k) : b >> (8 * (k - 8));
    }
}
__global__ void cutlass_iterative_dot57(const B* p, const U* e, const signed char* q, const long long* rows,
                                        double* y, int base, int g, int n, int source_rows, int cap) {
    int i = blockIdx.x * 4 + (threadIdx.x >> 5), l = threadIdx.x % 32;
    if (i >= n) return;
    long long row = rows ? rows[i / g] : i / g;
    if (row < 0 || row >= source_rows) {
        if (!l) y[i] = NAN;
        return;
    }
    long long j = row * g + i % g;
    p += 57 * (j * 16 + l / 2);
    U m = 0;
#pragma unroll
    for (int b = 0; b < 5; b++) m |= U(p[b]) << (8 * b);
    m = __brevll(m) >> 24;
    double s = 0;
#pragma unroll
    for (int k = 0; k < 4; k++) {
        int t = (l % 2) * 4 + k;
        U v;
        if (m) {
            U d = (m >> (35 - 5 * t)) & 31;
            const B* h = p + 5 + t * 52 / 8;
            U a = 0;
#pragma unroll
            for (int b = 0; b < 7; b++) a |= U(h[b]) << (8 * b);
            v = (__brevll(a >> (t % 2 * 4)) >> 12) | ((base + (d & 15)) << 52) | ((d >> 4) << 63);
        } else {
            unsigned idx = p[5] | (p[6] << 8) | (p[7] << 16) | (unsigned(p[8]) << 24);
            v = idx < cap ? e[idx * 8 + t] : 0x7ff8000000000000ULL;
        }
        s += __longlong_as_double(v) * q[i * 128 + l * 4 + k];
    }
    for (int o = 16; o; o >>= 1) s += __shfl_down_sync(0xffffffff, s, o);
    if (!l) y[i] = s;
}

}  // namespace nf57
using at::Tensor;
using OptionalTensor = std::optional<Tensor>;

void check(const Tensor& t, const Tensor& ref, at::ScalarType dtype) {
    TORCH_CHECK(t.is_cuda() && t.device() == ref.device() && t.layout() == at::kStrided &&
                    t.is_contiguous() && t.scalar_type() == dtype && !t.is_neg(),
                "Invalid Iterative-GPTQ NFX tensor");
}

void check_base(int64_t base, bool wide) {
    TORCH_CHECK(base >= 0 && base <= (wide ? 2032 : 240) && base % 2 == 0, "Invalid NFX exponent window");
}

std::tuple<Tensor, Tensor, Tensor> pack(const Tensor& x, int64_t base, int64_t capacity) {
    const bool wide = x.scalar_type() == at::kDouble;
    check(x, x, wide ? at::kDouble : at::kFloat);
    check_base(base, wide);
    TORCH_CHECK(x.dim() == 2 && x.size(1) > 0 && x.size(1) % 128 == 0 && x.size(1) <= INT32_MAX &&
                x.numel() <= INT32_MAX);
    const int64_t groups = x.numel() / 8;
    TORCH_CHECK(capacity >= 0 && capacity <= groups);
    const c10::cuda::CUDAGuard guard(x.device());
    auto p = at::empty({x.size(0), x.size(1) / 8 * (wide ? 57 : 28)}, x.options().dtype(at::kByte));
    auto e = at::empty({capacity, 8}, x.options().dtype(wide ? at::kLong : at::kInt));
    auto count = at::zeros({}, x.options().dtype(at::kInt));
    if (groups) {
        auto stream = at::cuda::getCurrentCUDAStream();
        auto* counter = reinterpret_cast<unsigned*>(count.data_ptr());
        if (wide) {
            nf57::cutlass_iterative_pack57<<<(groups + 127) / 128, 128, 0, stream>>>(
                static_cast<const nf57::U*>(x.data_ptr()), p.data_ptr<uint8_t>(),
                static_cast<nf57::U*>(e.data_ptr()), counter, base, groups, capacity);
        } else {
            nf28::cutlass_iterative_pack28<<<(groups + 127) / 128, 128, 0, stream>>>(
                static_cast<const unsigned*>(x.data_ptr()), static_cast<unsigned*>(p.data_ptr()),
                static_cast<unsigned*>(e.data_ptr()), counter, groups, base, capacity);
        }
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    return {p, e, count};
}

Tensor consume(const Tensor& p, const Tensor& e, int64_t base, const OptionalTensor& rows,
               const OptionalTensor& codes, const OptionalTensor& steps, bool wide, bool widen) {
    check(p, p, at::kByte);
    check(e, p, wide ? at::kLong : at::kInt);
    check_base(base, wide);
    int bytes = wide ? 57 : 28;
    TORCH_CHECK(p.dim() == 2 && p.size(1) > 0 && p.size(1) % (16 * bytes) == 0 &&
                p.size(1) / bytes <= INT32_MAX / 8);
    TORCH_CHECK(e.dim() == 2 && e.size(1) == 8 && e.numel() <= INT32_MAX);
    TORCH_CHECK(wide || reinterpret_cast<uintptr_t>(p.data_ptr()) % 4 == 0);
    int64_t width = p.size(1) / bytes * 8;
    if (rows) {
        check(*rows, p, at::kLong);
        TORCH_CHECK(rows->dim() == 1);
    }
    int64_t n = rows ? rows->numel() : p.size(0);
    TORCH_CHECK(n <= INT32_MAX / width && p.size(0) <= INT32_MAX / width);
    TORCH_CHECK(wide ? (codes && !steps && !widen) : (codes.has_value() == steps.has_value()));
    if (codes) {
        check(*codes, p, at::kChar);
        TORCH_CHECK(codes->dim() == 3 && codes->size(0) == n && codes->size(1) == width / 128 &&
                    codes->size(2) == 128);
    }
    if (steps) {
        check(*steps, p, at::kFloat);
        TORCH_CHECK(steps->dim() == 2 && steps->size(0) == n && steps->size(1) == width / 128);
    }
    const c10::cuda::CUDAGuard guard(p.device());
    auto out = at::empty({n, wide ? width / 128 : width},
                         p.options().dtype(wide || widen || steps ? at::kDouble : at::kFloat));
    if (!out.numel()) return out;
    auto stream = at::cuda::getCurrentCUDAStream();
    auto* indices = rows ? static_cast<const long long*>(rows->data_ptr()) : nullptr;
    if (wide) {
        nf57::cutlass_iterative_dot57<<<(out.numel() + 3) / 4, 128, 0, stream>>>(
            p.data_ptr<uint8_t>(), static_cast<const nf57::U*>(e.data_ptr()), codes->data_ptr<int8_t>(),
            indices, out.data_ptr<double>(), base, width / 128, out.numel(), p.size(0), e.size(0));
    } else {
        auto launch = [&](auto mode) {
            nf28::cutlass_iterative_read28<decltype(mode)::value>
                <<<(out.numel() + 255) / 256, 256, 0, stream>>>(
                    static_cast<const unsigned*>(p.data_ptr()), static_cast<const unsigned*>(e.data_ptr()),
                    indices, codes ? codes->data_ptr<int8_t>() : nullptr,
                    steps ? steps->data_ptr<float>() : nullptr, out.data_ptr(), n, width, base, p.size(0),
                    e.size(0));
        };
        if (steps)
            launch(std::integral_constant<int, 2>{});
        else if (widen)
            launch(std::integral_constant<int, 1>{});
        else
            launch(std::integral_constant<int, 0>{});
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}
}  // namespace

TORCH_LIBRARY_FRAGMENT(gptqmodel_iterative, m) {
    m.def("nfx_pack(Tensor x, int base, int capacity) -> (Tensor, Tensor, Tensor)");
    m.def(
        "nfx_consume(Tensor packed, Tensor escapes, int base, Tensor? rows, Tensor? codes, Tensor? steps, "
        "bool wide, bool widen) -> Tensor");
}
TORCH_LIBRARY_IMPL(gptqmodel_iterative, CUDA, m) {
    m.impl("nfx_pack", &pack);
    m.impl("nfx_consume", &consume);
}
