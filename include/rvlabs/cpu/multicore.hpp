#pragma once

#include "rvlabs/cpu/cpu.hpp"
#include "rvlabs/cpu/pipeline.hpp"
#include "rvlabs/memory/coherence.hpp"

#include <cstddef>
#include <memory>
#include <vector>

namespace rvlabs::cpu {

// Deterministic round-robin multicore functional executor. Each tick grants
// one instruction slot to each runnable core in ascending core-ID order.
// CoherentMemory serializes shared-memory and atomic transactions.
class MulticoreSystem {
public:
    struct Statistics {
        cycle_t cycles = 0;
        u64 instructions = 0;
        u64 core_idle_slots = 0;
    };

    MulticoreSystem(memory::Memory& memory, std::size_t core_count,
                    std::size_t cache_lines_per_core = 64,
                    std::size_t line_size = 64);

    void set_entry_point(std::size_t core_id, address_t pc);
    void tick();
    void run(cycle_t max_cycles = 0);

    [[nodiscard]] std::size_t core_count() const noexcept { return cores_.size(); }
    [[nodiscard]] bool halted() const noexcept;
    [[nodiscard]] CPU& core(std::size_t core_id);
    [[nodiscard]] const CPU& core(std::size_t core_id) const;
    [[nodiscard]] memory::CoherentMemory& coherent_memory() noexcept { return coherent_; }
    [[nodiscard]] const memory::CoherentMemory& coherent_memory() const noexcept { return coherent_; }
    [[nodiscard]] const Statistics& statistics() const noexcept { return stats_; }

private:
    memory::Memory& memory_;
    memory::CoherentMemory coherent_;
    std::vector<std::unique_ptr<CPU>> cores_;
    Statistics stats_{};
};

class MulticorePipelineSystem {
public:
    struct Statistics {
        cycle_t cycles = 0;
        u64 instructions = 0;
        u64 core_idle_slots = 0;
    };

    MulticorePipelineSystem(memory::Memory& memory, std::size_t core_count,
                            std::size_t cache_lines_per_core = 64,
                            std::size_t line_size = 64);
    void set_entry_point(std::size_t core_id, address_t pc);
    void tick();
    void run(cycle_t max_cycles = 0);

    [[nodiscard]] std::size_t core_count() const noexcept { return cores_.size(); }
    [[nodiscard]] bool halted() const noexcept;
    [[nodiscard]] PipelineCPU& core(std::size_t core_id);
    [[nodiscard]] const PipelineCPU& core(std::size_t core_id) const;
    [[nodiscard]] memory::CoherentMemory& coherent_memory() noexcept { return coherent_; }
    [[nodiscard]] const memory::CoherentMemory& coherent_memory() const noexcept { return coherent_; }
    [[nodiscard]] const Statistics& statistics() const noexcept { return stats_; }

private:
    memory::Memory& memory_;
    memory::CoherentMemory coherent_;
    std::vector<std::unique_ptr<PipelineCPU>> cores_;
    Statistics stats_{};
    std::size_t next_core_ = 0;
};


} // namespace rvlabs::cpu
