// SPDX-FileCopyrightText: 2026 ModelCloud.ai
// SPDX-License-Identifier: Apache-2.0

// Standalone acceleration for the long-context probe. This follows the
// short-boundary SealKV search and is checked against its packed Torch output.
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <limits>
#include <thread>
#include <vector>

#if defined(__aarch64__)
#include <arm_neon.h>
#endif

namespace {
constexpr int width = 128;
constexpr float infinity = std::numeric_limits<float>::infinity();

template <int bits>
void step(float target, const float* book, const float* prev, float* next, uint8_t* back) {
    constexpr int branches = 1 << bits;
    constexpr int states = 1024 / branches;
#if defined(__aarch64__)
    for (int state = 0; state < states; state += 4) {
        auto best = vdupq_n_f32(infinity);
        auto selected = vdupq_n_u32(0);
        for (int branch = 0; branch < branches; ++branch) {
            const int index = branch * states + state;
            auto delta = vsubq_f32(vld1q_f32(book + index), vdupq_n_f32(target));
            auto score = vaddq_f32(vmulq_f32(delta, delta), vdupq_n_f32(prev[index >> bits]));
            auto better = vcltq_f32(score, best);
            selected = vbslq_u32(better, vdupq_n_u32(branch), selected);
            best = vbslq_f32(better, score, best);
        }
        vst1q_f32(next + state, best);
        if (back != nullptr) {
            auto bytes = vmovn_u16(vcombine_u16(vmovn_u32(selected), vdup_n_u16(0)));
            uint32_t packed = vget_lane_u32(vreinterpret_u32_u8(bytes), 0);
            std::memcpy(back + state, &packed, sizeof(packed));
        }
    }
#else
    for (int state = 0; state < states; ++state) {
        float best = infinity;
        int selected = 0;
        for (int branch = 0; branch < branches; ++branch) {
            const int index = branch * states + state;
            float delta = book[index] - target;
            float score = prev[index >> bits] + delta * delta;
            if (score < best) {
                best = score;
                selected = branch;
            }
        }
        next[state] = best;
        if (back != nullptr) {
            back[state] = static_cast<uint8_t>(selected);
        }
    }
#endif
}

template <int bits>
void encode_rows(const float* rows, const float* book, uint8_t* output, int first, int last) {
    constexpr int states = 1024 >> bits;
    constexpr int out_bytes = width * bits / 8;
    std::array<float, states> costs[2];
    std::array<uint8_t, width * states> back;
    for (int row = first; row < last; ++row) {
        const float* input = rows + static_cast<int64_t>(row) * width;
        uint8_t* packed = output + static_cast<int64_t>(row) * out_bytes;
        int current = 0;
        costs[current].fill(0);
        for (int coord = 10 / bits; coord >= 0; --coord) {
            step<bits>(input[coord], book, costs[current].data(), costs[1 - current].data(), nullptr);
            current = 1 - current;
        }
        const int boundary = std::min_element(costs[current].begin(), costs[current].end()) - costs[current].begin();
        costs[current].fill(infinity);
        costs[current][boundary] = 0;
        for (int coord = width - 1; coord >= 0; --coord) {
            step<bits>(input[coord], book, costs[current].data(), costs[1 - current].data(), back.data() + coord * states);
            current = 1 - current;
        }
        int state = boundary;
        std::fill_n(packed, out_bytes, 0);
        for (int coord = 0; coord < width; ++coord) {
            const int offset = coord * bits;
            const int symbol = state & ((1 << bits) - 1);
            packed[offset / 8] |= static_cast<uint8_t>(symbol << (offset % 8));
            if (offset % 8 + bits > 8) {
                packed[offset / 8 + 1] |= static_cast<uint8_t>(symbol >> (8 - offset % 8));
            }
            state = (back[coord * states + state] * states + state) >> bits;
        }
    }
}
}  // namespace

extern "C" void sealkv_probe_encode(const float* rows, const float* book, uint8_t* output, int count, int bits, int workers) {
    using Encode = void (*)(const float*, const float*, uint8_t*, int, int);
    Encode encode = bits == 2 ? encode_rows<2> : (bits == 3 ? encode_rows<3> : encode_rows<4>);
    workers = std::min(workers, count);
    std::vector<std::thread> threads;
    for (int idx = 0; idx < workers; ++idx) {
        threads.emplace_back(encode, rows, book, output, count * idx / workers, count * (idx + 1) / workers);
    }
    for (auto& worker : threads) {
        worker.join();
    }
}
