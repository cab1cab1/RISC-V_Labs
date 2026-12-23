#pragma once

#include "rvlabs/gpu/instruction.hpp"
#include "rvlabs/gpu/lane.hpp"
#include "rvlabs/memory/memory.hpp"

#include <array>
#include <bitset>
#include <cstddef>
#include <vector>

namespace rvlabs::memory { class Cache; }

namespace rvlabs::gpu {

class Warp {
public:
    struct StepStatistics {
        u64 active_lane_operations = 0;
        u64 memory_operations = 0;
        u64 memory_transactions = 0;
        u64 global_memory_transactions = 0;
        u64 shared_memory_transactions = 0;
        u64 memory_bank_conflicts = 0;
        u64 divergent_branches = 0;
        cycle_t memory_access_latency = 0;
    };
    static constexpr std::size_t SIZE = 32;
    using ActiveMask = std::bitset<SIZE>;

    Warp();
    void reset() noexcept;

    [[nodiscard]] Lane& lane(std::size_t index);
    [[nodiscard]] const Lane& lane(std::size_t index) const;
    [[nodiscard]] ActiveMask active_mask() const noexcept { return active_mask_; }
    void set_active(std::size_t index, bool active);
    [[nodiscard]] bool complete() const noexcept;
    [[nodiscard]] u32 program_counter() const noexcept { return program_counter_; }
    void begin_program() noexcept;
    [[nodiscard]] bool step(const std::vector<Instruction>& program,
                            memory::Memory* memory, StepStatistics& statistics,
                            std::size_t bank_count = 32, std::size_t bank_ports = 1,
                            memory::Cache* global_cache = nullptr,
                            memory::Memory* shared_memory = nullptr);

    // Executes one warp-synchronous instruction across every active lane.
    [[nodiscard]] u64 execute(const Instruction& instruction);
    [[nodiscard]] u64 execute(const Instruction& instruction, memory::Memory* memory,
                              u64& memory_operations, u64& memory_transactions);
    [[nodiscard]] u64 execute(const Instruction& instruction, memory::Memory* memory,
                              u64& memory_operations, u64& memory_transactions,
                              u64& memory_bank_conflicts, std::size_t bank_count = 32,
                              std::size_t bank_ports = 1);
    [[nodiscard]] u64 execute(const Instruction&, memory::Memory*, u64&, u64&, u64&,
                              std::size_t, std::size_t, memory::Cache*, cycle_t&, memory::Memory*);

private:
    std::array<Lane, SIZE> lanes_{};
    ActiveMask active_mask_{};
    struct DivergenceFrame {
        u32 reconverge_pc = 0;
        u32 alternate_pc = 0;
        ActiveMask original_mask{};
        ActiveMask alternate_mask{};
        bool executing_alternate = false;
    };
    std::vector<DivergenceFrame> divergence_stack_;
    u32 program_counter_ = 0;

    void retire_lanes(const ActiveMask& mask) noexcept;
};

} // namespace rvlabs::gpu
