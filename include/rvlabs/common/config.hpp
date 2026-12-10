#pragma once

#include <cstddef>

namespace rvlabs::config {

struct CPUConfig {
    std::size_t register_count = 32;
    std::size_t register_width = 64;
    std::size_t address_width = 64;
};

struct GPUConfig {
    std::size_t lane_width = 32;
    std::size_t datapath_width = 128;
    std::size_t address_width = 64;
    std::size_t warp_size = 32;
};

struct SimulationConfig {
    unsigned long long clock_hz = 1'000'000'000ULL;
};

inline constexpr CPUConfig DEFAULT_CPU{};

inline constexpr GPUConfig DEFAULT_GPU{};

inline constexpr SimulationConfig DEFAULT_SIMULATION{};

static_assert(
    DEFAULT_GPU.datapath_width % DEFAULT_GPU.lane_width == 0
);

static_assert(
    DEFAULT_GPU.datapath_width / DEFAULT_GPU.lane_width == 4
);

} // namespace rvlabs::config
