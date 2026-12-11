#pragma once

#include "rvlabs/gpu/instruction.hpp"
#include "rvlabs/gpu/warp.hpp"
#include "rvlabs/common/types.hpp"
#include "rvlabs/memory/memory.hpp"

#include <cstddef>
#include <vector>

namespace rvlabs::gpu {

class GPU {
public:
    struct Statistics {
        u64 instructions = 0;
        u64 active_lane_operations = 0;
        u64 memory_operations = 0;
        u64 memory_transactions = 0;
    };

    explicit GPU(std::size_t warp_count = 1);
    void reset();
    void tick();

    // All resident warps issue the same instruction in lockstep.
    void run(const std::vector<Instruction>& program, cycle_t max_cycles = 0);
    void run(const std::vector<Instruction>& program, memory::Memory& memory,
             cycle_t max_cycles = 0);

    [[nodiscard]] std::size_t warp_count() const noexcept { return warps_.size(); }
    [[nodiscard]] Warp& warp(std::size_t index);
    [[nodiscard]] const Warp& warp(std::size_t index) const;
    [[nodiscard]] cycle_t cycles() const noexcept { return cycles_; }
    [[nodiscard]] const Statistics& statistics() const noexcept { return stats_; }

private:
    std::vector<Warp> warps_;
    cycle_t cycles_ = 0;
    Statistics stats_{};

    void run_impl(const std::vector<Instruction>& program, memory::Memory* memory,
                  cycle_t max_cycles);
};

} // namespace rvlabs::gpu
