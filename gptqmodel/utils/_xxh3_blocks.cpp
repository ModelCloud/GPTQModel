// SPDX-FileCopyrightText: 2026 ModelCloud.ai
// SPDX-License-Identifier: Apache-2.0
// Bulk rounds for the unseeded XXH3-128 manifest hash. Python handles the tail.
#include <array>
#include <cstdint>
#include <string_view>

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

namespace py = pybind11;
using Lanes = std::array<uint64_t, 8>;

static uint64_t little_word(const char* data) {
    uint64_t value = 0;
    for (unsigned i = 0; i < 8; ++i)
        value |= uint64_t(static_cast<unsigned char>(data[i])) << (8 * i);
    return value;
}

static Lanes blocks(Lanes lanes, py::bytes payload, size_t count, py::bytes secret) {
    const std::string_view data = payload;
    const std::string_view key = secret;
    if (count > data.size() / 1024 || key.size() != 192)
        throw py::value_error("invalid XXH3 block span or secret length");

    py::gil_scoped_release release;
    std::array<uint64_t, 24> words;
    for (size_t i = 0; i < words.size(); ++i)
        words[i] = little_word(key.data() + 8 * i);
    const char* cursor = data.data();
    for (size_t block = 0; block < count; ++block) {
        for (unsigned stripe = 0; stripe < 16; ++stripe, cursor += 64) {
            Lanes input;
            for (unsigned i = 0; i < 8; ++i)
                input[i] = little_word(cursor + 8 * i);
            for (unsigned i = 0; i < 8; ++i) {
                const auto mixed = input[i] ^ words[stripe + i];
                lanes[i] += input[i ^ 1] + uint32_t(mixed) * (mixed >> 32);
            }
        }
        for (unsigned i = 0; i < 8; ++i)
            lanes[i] = (lanes[i] ^ (lanes[i] >> 47) ^ words[16 + i]) * 0x9e3779b1u;
    }
    return lanes;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module, py::mod_gil_not_used()) {
    module.def("blocks", &blocks);
}
