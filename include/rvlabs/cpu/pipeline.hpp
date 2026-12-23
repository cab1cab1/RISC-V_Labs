#pragma once

#include <array>

#include "rvlabs/common/types.hpp"
#include "rvlabs/cpu/decoder.hpp"
#include "rvlabs/cpu/branch_predictor.hpp"
#include "rvlabs/cpu/csr.hpp"
#include "rvlabs/cpu/registers.hpp"
#include "rvlabs/cpu/rvv.hpp"
#include "rvlabs/memory/memory.hpp"
#include "rvlabs/memory/coherence.hpp"
#include "rvlabs/memory/cache.hpp"
#include "rvlabs/simulation/trace.hpp"

namespace rvlabs::cpu {

// A five-stage, single-issue, in-order pipeline. This first version models
// integer ALU/control-flow instructions plus loads/stores; unsupported decoded
// instructions fault rather than silently behaving as NOPs.
class PipelineCPU {
public:
    struct Statistics {
        cycle_t cycles = 0;
        u64 retired = 0;
        u64 data_stalls = 0;
        u64 control_flushes = 0;
        u64 memory_stall_cycles = 0;
        u64 traps = 0;
    };

    explicit PipelineCPU(memory::Memory& memory);
    PipelineCPU(memory::Memory& memory, memory::Cache& data_cache);
    PipelineCPU(memory::Memory& memory, memory::CacheHierarchy& hierarchy, std::size_t core_id);
    PipelineCPU(memory::Memory& memory, memory::CoherentMemory& coherent, std::size_t core_id);

    void reset();
    void set_entry_point(address_t pc);
    void tick();
    void set_trace_recorder(simulation::TraceRecorder* recorder) noexcept { trace_ = recorder; }
    void run(cycle_t max_cycles = 0);

    [[nodiscard]] u64 read_register(u8 index) const { return registers_.read(index); }
    [[nodiscard]] u64 read_fp_register(u8 index) const;
    void write_fp_register(u8 index, u64 value);
    [[nodiscard]] address_t fetch_pc() const noexcept { return fetch_pc_; }
    [[nodiscard]] bool halted() const noexcept { return halted_; }
    [[nodiscard]] bool drained() const noexcept;
    [[nodiscard]] const Statistics& statistics() const noexcept { return stats_; }
    [[nodiscard]] const BranchPredictor::Statistics& predictor_statistics() const noexcept { return predictor_.statistics(); }
    [[nodiscard]] const RVVUnit& vector_unit() const noexcept { return vector_unit_; }
    [[nodiscard]] RVVUnit& vector_unit() noexcept { return vector_unit_; }
    [[nodiscard]] CSRFile& csrs() noexcept { return csrs_; }
    [[nodiscard]] const CSRFile& csrs() const noexcept { return csrs_; }

private:
    struct Latch {
        bool valid = false;
        Instruction instruction{};
        address_t pc = 0;
        u8 instruction_length = 4;
        u64 lhs = 0;
        u64 rhs = 0;
        u64 result = 0;
        u64 store_value = 0;
        u64 fp_lhs = 0;
        u64 fp_rhs = 0;
        u64 fp_third = 0;
        bool writes_fp = false;
        u8 fp_flags = 0;
        u8 rounding_mode = 0;
        address_t address = 0;
        bool writes_rd = false;
        bool is_load = false;
        bool is_store = false;
        bool is_branch = false;
        bool branch_taken = false;
        address_t branch_target = 0;
        address_t predicted_next_pc = 0;
        bool halt = false;
        bool fault = false;
        TrapCause fault_cause = TrapCause::IllegalInstruction;
        u64 fault_value = 0;
    };

    memory::Memory& memory_;
    memory::Cache* data_cache_ = nullptr;
    memory::CacheHierarchy* data_hierarchy_ = nullptr;
    memory::CoherentMemory* coherent_ = nullptr;
    std::size_t core_id_ = 0;
    Latch pending_mem_wb_{};
    cycle_t memory_wait_cycles_ = 0;
    Registers registers_{};
    std::array<u64, 32> fp_registers_{};
    Decoder decoder_{};
    BranchPredictor predictor_{};
    CSRFile csrs_{};
    RVVUnit vector_unit_{};
    address_t fetch_pc_ = 0;
    bool halted_ = false;
    bool stop_fetch_ = false;
    bool interrupt_draining_ = false;
    Statistics stats_{};
    simulation::TraceRecorder* trace_ = nullptr;
    Latch if_id_{};
    Latch id_ex_{};
    Latch ex_mem_{};
    Latch mem_wb_{};

    [[nodiscard]] static bool uses_rs1(Opcode opcode) noexcept;
    [[nodiscard]] static bool uses_rs2(Opcode opcode) noexcept;
    [[nodiscard]] static bool writes_register(Opcode opcode) noexcept;
    [[nodiscard]] static bool is_load(Opcode opcode) noexcept;
    [[nodiscard]] static bool is_store(Opcode opcode) noexcept;
    [[nodiscard]] u64 writeback_value(const Latch& latch) const;
    [[nodiscard]] memory::CacheRead<u8> read_data8(address_t address);
    [[nodiscard]] memory::CacheRead<u16> read_data16(address_t address);
    [[nodiscard]] memory::CacheRead<u32> read_data32(address_t address);
    [[nodiscard]] memory::CacheRead<u64> read_data64(address_t address);
    [[nodiscard]] cycle_t write_data8(address_t address, u8 value);
    [[nodiscard]] cycle_t write_data16(address_t address, u16 value);
    [[nodiscard]] cycle_t write_data32(address_t address, u32 value);
    [[nodiscard]] cycle_t write_data64(address_t address, u64 value);
    [[nodiscard]] static bool writes_fp_register(Opcode opcode) noexcept;
    [[nodiscard]] static bool uses_fp_rs1(Opcode opcode) noexcept;
    [[nodiscard]] static bool uses_fp_rs2(Opcode opcode) noexcept;
};

} // namespace rvlabs::cpu
