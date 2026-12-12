#pragma once

#include "rvlabs/gpu/instruction.hpp"
#include "rvlabs/gpu/warp.hpp"
#include "rvlabs/common/types.hpp"
#include "rvlabs/memory/cache.hpp"
#include "rvlabs/memory/memory.hpp"
#include "rvlabs/simulation/trace.hpp"

namespace rvlabs::simulation { class Scheduler; }


#include <cstddef>
#include <memory>
#include <utility>
#include <vector>

namespace rvlabs::gpu {

class GPU {
public:
    struct Statistics {
        u64 instructions = 0;
        u64 active_lane_operations = 0;
        u64 memory_operations = 0;
        u64 memory_transactions = 0;
        u64 global_memory_transactions = 0;
        u64 shared_memory_transactions = 0;
        u64 memory_bank_conflicts = 0;
        u64 warp_instructions = 0;
        u64 divergent_branches = 0;
        u64 memory_stall_cycles = 0;
        u64 bank_conflict_stall_cycles = 0;
        u64 memory_latency_stall_cycles = 0;
        u64 memory_queue_stall_cycles = 0;
        u64 memory_requests_issued = 0;
        u64 memory_requests_completed = 0;
        u64 max_memory_queue_depth = 0;
        u64 global_cache_hits = 0;
        u64 global_cache_misses = 0;
        u64 global_cache_evictions = 0;
        u64 resident_warp_cycles = 0;
        u64 compute_unit_active_cycles = 0;
        u64 max_resident_warps = 0;
        u64 warp_launches = 0;
    };

    explicit GPU(std::size_t warp_count = 1);
    void reset();
    void tick();
    void set_trace_recorder(simulation::TraceRecorder* recorder) noexcept { trace_ = recorder; }
    void set_bank_conflict_penalty(cycle_t cycles) noexcept { bank_conflict_penalty_ = cycles; }
    void set_memory_access_latency(cycle_t cycles) noexcept { memory_access_latency_ = cycles; }
    void set_shared_memory_banks(std::size_t banks);
    void set_shared_memory_bank_ports(std::size_t ports);
    void set_warp_issue_width(std::size_t width);
    void set_compute_unit_count(std::size_t count);
    void set_max_resident_warps_per_compute_unit(std::size_t count);
    void set_register_file_registers_per_compute_unit(std::size_t count);
    void set_shared_memory_capacity_per_compute_unit(std::size_t bytes);
    void set_shared_memory_per_warp(std::size_t bytes);
    void set_memory_request_queue_capacity(std::size_t requests);
    void set_memory_request_issue_width(std::size_t requests_per_cycle);
    void enable_global_cache(memory::CacheConfig config = {},
        memory::CachePolicy policy = memory::CachePolicy::SetAssociative,
        memory::ReplacementPolicy replacement = memory::ReplacementPolicy::LRU);
    void disable_global_cache() noexcept { global_cache_enabled_ = false; }

    // Each resident warp issues one instruction per cycle; divergent paths are
    // serialized within a warp and reconverge at explicit post-dominators.
    void run(const std::vector<Instruction>& program, cycle_t max_cycles = 0);
    void run(const std::vector<Instruction>& program, memory::Memory& memory,
             cycle_t max_cycles = 0);
    // Runs the GPU as the master cycle source and advances the shared scheduler
    // once per GPU cycle, allowing CPU pipelines and other clocked components
    // to co-simulate against the same global timebase.
    void run_scheduled(const std::vector<Instruction>& program, memory::Memory& memory,
                       simulation::Scheduler& scheduler, cycle_t max_cycles = 0);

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
    cycle_t memory_access_latency_ = 0;
    std::size_t shared_memory_banks_ = 32;
    std::size_t shared_memory_bank_ports_ = 1;
    std::size_t warp_issue_width_ = 0;
    std::size_t next_warp_ = 0;
    std::vector<cycle_t> warp_stall_cycles_;
    std::size_t compute_unit_count_ = 1;
    std::size_t max_resident_warps_per_compute_unit_ = 8;
    std::size_t register_file_registers_per_compute_unit_ = 65536;
    std::size_t shared_memory_capacity_per_compute_unit_ = 64 * 1024;
    std::size_t shared_memory_per_warp_ = 0;
    std::vector<bool> resident_warps_;
    std::vector<std::size_t> compute_unit_resident_counts_;
    std::vector<std::size_t> next_warp_for_compute_unit_;
    std::size_t memory_request_queue_capacity_ = 16;
    std::size_t memory_request_issue_width_ = 1;
    std::vector<std::pair<cycle_t, std::size_t>> outstanding_memory_requests_;
    bool global_cache_enabled_ = false;
    memory::CacheConfig global_cache_config_{};
    memory::CachePolicy global_cache_policy_ = memory::CachePolicy::SetAssociative;
    memory::ReplacementPolicy global_cache_replacement_ = memory::ReplacementPolicy::LRU;
    [[nodiscard]] std::size_t resident_warp_limit_per_compute_unit() const;
    [[nodiscard]] std::size_t memory_transaction_count(const Warp&, const Instruction&) const;
    void refill_compute_units();

    void run_impl(const std::vector<Instruction>& program, memory::Memory* memory,
                  cycle_t max_cycles, simulation::Scheduler* scheduler = nullptr);
};

} // namespace rvlabs::gpu
