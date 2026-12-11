#pragma once

#include "rvlabs/gpu/instruction.hpp"
#include "rvlabs/gpu/warp.hpp"
#include "rvlabs/common/types.hpp"
#include "rvlabs/memory/memory.hpp"
#include "rvlabs/simulation/trace.hpp"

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
        u64 memory_bank_conflicts = 0;
        u64 warp_instructions = 0;
        u64 divergent_branches = 0;
        u64 memory_stall_cycles = 0;
        u64 bank_conflict_stall_cycles = 0;
        u64 cache_stall_cycles = 0;
        u64 cache_reads = 0;
        u64 cache_writes = 0;
        u64 cache_hits = 0;
        u64 cache_misses = 0;
        u64 cache_l1_hits = 0;
        u64 cache_l1_misses = 0;
        u64 cache_l2_hits = 0;
        u64 cache_l2_misses = 0;
        u64 cache_memory_reads = 0;
        u64 cache_memory_writes = 0;
    };

    explicit GPU(std::size_t warp_count = 1);
    void reset();
    void tick();
    void set_trace_recorder(simulation::TraceRecorder* recorder) noexcept { trace_ = recorder; }
    void set_bank_conflict_penalty(cycle_t cycles) noexcept { bank_conflict_penalty_ = cycles; }
    void set_shared_memory_banks(std::size_t banks);
    void set_shared_memory_bank_ports(std::size_t ports);
    void set_warp_issue_width(std::size_t width);

    // Each resident warp issues one instruction per cycle; divergent paths are
    // serialized within a warp and reconverge at explicit post-dominators.
    void run(const std::vector<Instruction>& program, cycle_t max_cycles = 0);
    void run(const std::vector<Instruction>& program, memory::Memory& memory,
             cycle_t max_cycles = 0);
    void run(const std::vector<Instruction>& program, memory::Cache& cache,
             cycle_t max_cycles = 0);
    void run(const std::vector<Instruction>& program, memory::CacheHierarchy& hierarchy,
             std::size_t core_id = 0, cycle_t max_cycles = 0);

    [[nodiscard]] std::size_t warp_count() const noexcept { return warps_.size(); }
    [[nodiscard]] Warp& warp(std::size_t index);
    [[nodiscard]] const Warp& warp(std::size_t index) const;
    [[nodiscard]] cycle_t cycles() const noexcept { return cycles_; }
    [[nodiscard]] const Statistics& statistics() const noexcept { return stats_; }

private:
    std::vector<Warp> warps_;
    cycle_t cycles_ = 0;
    Statistics stats_{};
    simulation::TraceRecorder* trace_ = nullptr;
    cycle_t bank_conflict_penalty_ = 1;
    std::size_t shared_memory_banks_ = 32;
    std::size_t shared_memory_bank_ports_ = 1;
    std::size_t warp_issue_width_ = 0;
    std::size_t next_warp_ = 0;
    std::vector<cycle_t> warp_stall_cycles_;

    void run_impl(const std::vector<Instruction>& program, memory::Memory* memory,
                  memory::Cache* cache, memory::CacheHierarchy* hierarchy,
                  std::size_t core_id, cycle_t max_cycles);
};

} // namespace rvlabs::gpu
