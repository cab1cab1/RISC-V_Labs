#pragma once

#include "rvlabs/common/types.hpp"
#include "rvlabs/memory/memory.hpp"
#include "rvlabs/memory/coherence.hpp"
#include "rvlabs/cpu/csr.hpp"
#include "rvlabs/cpu/rvv.hpp"

#include <array>
#include <cstddef>
#include <deque>
#include <optional>
#include <vector>

namespace rvlabs::cpu {

// A decoded RV64 integer subset for the experimental out-of-order core.
// The static adapter consumes raw 32-bit instructions; unsupported opcodes fault.
enum class OoOpcode : u8 {
    Add, Sub, Mul, MulHigh, MulHighSignedUnsigned, MulHighUnsigned,
    Div, DivUnsigned, Remainder, RemainderUnsigned,
    AddWord, SubWord, MultiplyWord, DivideWord, DivideWordUnsigned,
    RemainderWord, RemainderWordUnsigned,
    ShiftLeftWord, ShiftRightLogicalWord, ShiftRightArithmeticWord,
    AddImmediateWord, ShiftLeftImmediateWord, ShiftRightLogicalImmediateWord,
    ShiftRightArithmeticImmediateWord,
    LoadUpperImmediate, AddUpperImmediate,
    AddImmediate, AndImmediate, OrImmediate, XorImmediate,
    ShiftLeftImmediate, ShiftRightLogicalImmediate, ShiftRightArithmeticImmediate,
    SetLessThanImmediate, SetLessThanUnsignedImmediate,
    And, Or, Xor, ShiftLeft, ShiftRightLogical, ShiftRightArithmetic,
    SetLessThan, SetLessThanUnsigned,
    BranchEqual, BranchNotEqual, BranchLessThan, BranchGreaterEqual,
    BranchLessThanUnsigned, BranchGreaterEqualUnsigned,
    Jump, JumpAndLink, JumpRegister, JumpRegisterAndLink, Halt, Load, Store, Fence, Atomic,
    CsrReadWrite, CsrReadSet, CsrReadClear, CsrReadWriteImmediate,
    CsrReadSetImmediate, CsrReadClearImmediate, Ecall, Mret, Illegal,
    FpAddS, FpSubS, FpMulS, FpDivS, FpMinS, FpMaxS, FpSignInjectS,
    FpSignInjectNegateS, FpSignInjectXorS, FpEqualS, FpLessS, FpLessEqualS,
    FpAddD, FpSubD, FpMulD, FpDivD, FpMinD, FpMaxD, FpSignInjectD,
    FpSignInjectNegateD, FpSignInjectXorD, FpEqualD, FpLessD, FpLessEqualD,
    FpClassS, FpClassD, FpMoveToIntW, FpMoveToIntD, FpMoveFromIntW, FpMoveFromIntD,
    FpConvertToIntWS, FpConvertToIntWUS, FpConvertToIntLS, FpConvertToIntLUS,
    FpConvertToIntWD, FpConvertToIntWUD, FpConvertToIntLD, FpConvertToIntLUD,
    FpConvertFromIntSW, FpConvertFromIntSWU, FpConvertFromIntSL, FpConvertFromIntSLU,
    FpConvertFromIntDW, FpConvertFromIntDWU, FpConvertFromIntDL, FpConvertFromIntDLU,
    FpConvertSD, FpConvertDS,
    FpSqrtS, FpSqrtD,
    FpFmaddS, FpFmsubS, FpFnmsubS, FpFnmaddS,
    FpFmaddD, FpFmsubD, FpFnmsubD, FpFnmaddD, Vector
};

struct OoInstruction {
    OoOpcode opcode = OoOpcode::Halt;
    u8 rd = 0;
    u8 rs1 = 0;
    u8 rs2 = 0;
    i64 immediate = 0;
    u8 memory_width = 0;
    bool unsigned_load = false;
    u64 link_value = 0;
    bool csr_immediate = false;
    bool fp_destination = false;
    bool fp_source1 = false;
    bool fp_source2 = false;
    bool vector_scalar_destination = false;
    bool has_explicit_pc = false;
    bool target_is_byte_address = false;
    bool ialign_16 = false;
    u8 instruction_length = 4;
    u64 pc_bytes = 0;
    u32 raw = 0;
};

enum class OoOTrapCause : u64 {
    InstructionAddressMisaligned = 0,
    InstructionAccessFault = 1,
    IllegalInstruction = 2,
    Breakpoint = 3,
    LoadAddressMisaligned = 4,
    LoadAccessFault = 5,
    StoreAddressMisaligned = 6,
    StoreAccessFault = 7,
    EnvironmentCallFromUser = 8,
    EnvironmentCallFromMachine = 11,
    MachineSoftwareInterrupt = 3,
    MachineTimerInterrupt = 7,
    MachineExternalInterrupt = 11
};

struct OoOTrap {
    bool valid = false;
    u64 pc = 0;
    OoOTrapCause cause = OoOTrapCause::InstructionAccessFault;
    u64 value = 0;
    bool interrupt = false;
    u64 cause_code = 0;
};

struct OoOConfig {
    std::size_t physical_registers = 64;
    std::size_t reorder_buffer_entries = 24;
    std::size_t reservation_station_entries = 12;
    std::size_t dispatch_width = 2;
    std::size_t issue_width = 2;
    std::size_t commit_width = 2;
    cycle_t multiply_latency = 3;
    cycle_t divide_latency = 8;
};

class OoOCore {
public:
    struct Statistics {
        cycle_t cycles = 0;
        u64 dispatched = 0;
        u64 issued = 0;
        u64 completed = 0;
        u64 retired = 0;
        u64 rename_stalls = 0;
        u64 rob_stalls = 0;
        u64 reservation_stalls = 0;
        u64 out_of_order_completions = 0;
        u64 branch_mispredictions = 0;
        u64 squashed_instructions = 0;
        u64 load_queue_stalls = 0;
        u64 store_queue_entries = 0;
        u64 load_forwardings = 0;
        u64 memory_operations_retired = 0;
    };

    explicit OoOCore(std::vector<OoInstruction> program, OoOConfig config = {});
    OoOCore(std::vector<OoInstruction> program, memory::Memory& memory, OoOConfig config = {});
    OoOCore(std::vector<OoInstruction> program, memory::Memory& memory,
            memory::CoherentMemory& coherent, std::size_t core_id, OoOConfig config = {});

    // Decode a raw 32-bit RV64 program into the supported OoO micro-op subset.
    [[nodiscard]] static std::vector<OoInstruction> decode_rv64(const std::vector<u32>& program);
    [[nodiscard]] static std::vector<OoInstruction> decode_rv64c(const std::vector<u16>& halfwords);

    void reset();
    void tick();
    void run(cycle_t max_cycles = 0);

    [[nodiscard]] bool halted() const noexcept { return halted_; }
    [[nodiscard]] bool drained() const noexcept;
    [[nodiscard]] u64 read_register(u8 index) const;
    [[nodiscard]] u64 read_fp_register(u8 index) const;
    void write_fp_register(u8 index, u64 value);
    [[nodiscard]] const Statistics& statistics() const noexcept { return stats_; }
    [[nodiscard]] const OoOTrap& last_trap() const noexcept { return trap_; }
    [[nodiscard]] RVVUnit& vector_unit() noexcept { return vector_unit_; }
    [[nodiscard]] const RVVUnit& vector_unit() const noexcept { return vector_unit_; }
    [[nodiscard]] CSRFile& csrs() noexcept { return csrs_; }
    [[nodiscard]] const CSRFile& csrs() const noexcept { return csrs_; }
    [[nodiscard]] u64 pc() const noexcept { return pc_ < program_.size() ?
        (program_[pc_].has_explicit_pc ? program_[pc_].pc_bytes : static_cast<u64>(pc_) * 4U) : architectural_pc_; }
    [[nodiscard]] std::size_t reorder_buffer_size() const noexcept { return rob_.size(); }
    [[nodiscard]] std::size_t reservation_station_size() const noexcept { return stations_.size(); }

private:
    static constexpr std::size_t architectural_registers = 32;
    static constexpr std::size_t no_register = static_cast<std::size_t>(-1);

    struct PhysicalRegister { u64 value = 0; bool ready = true; };
    struct ReorderEntry {
        std::size_t sequence = 0;
        u64 pc = 0;
        u64 next_pc = 0;
        u32 raw_instruction = 0;
        u8 architectural_destination = 0;
        std::size_t new_physical = no_register;
        std::size_t old_physical = no_register;
        bool complete = false;
        bool halt = false;
        bool branch = false;
        bool store = false;
        bool fence = false;
        bool atomic = false;
        bool destination_fp = false;
        u8 atomic_operation = 0;
        OoOpcode opcode = OoOpcode::Halt;
        u64 csr_source = 0;
        u16 csr_address = 0;
        bool fault = false;
        OoOTrapCause fault_cause = OoOTrapCause::InstructionAccessFault;
        u64 fault_value = 0;
        address_t memory_address = 0;
        u64 store_value = 0;
        u8 memory_width = 0;
        std::array<std::size_t, architectural_registers> rename_checkpoint{};
        std::array<std::size_t, architectural_registers> fp_rename_checkpoint{};
        u64 result = 0;
        u8 fp_flags = 0;
    };
    struct ReservationEntry {
        std::size_t rob_index = 0;
        OoOpcode opcode = OoOpcode::Halt;
        std::size_t destination = no_register;
        std::size_t source1 = no_register;
        std::size_t source2 = no_register;
        u64 value1 = 0;
        u64 value2 = 0;
        i64 immediate = 0;
        u64 link_value = 0;
        bool source1_ready = true;
        bool source2_ready = true;
        bool destination_fp = false;
        bool source1_fp = false;
        bool source2_fp = false;
        bool target_is_byte_address = false;
        u8 rounding_mode = 0;
    };
    struct LoadStoreEntry {
        std::size_t sequence = 0;
        bool store = false;
        bool address_ready = false;
        address_t address = 0;
        u8 width = 0;
        u64 data = 0;
        bool unsigned_load = false;
        bool fp_load = false;
    };
    struct Executing {
        ReservationEntry operation;
        cycle_t remaining = 0;
    };

    std::vector<OoInstruction> program_;
    OoOConfig config_;
    memory::Memory* memory_ = nullptr;
    memory::CoherentMemory* coherent_ = nullptr;
    std::size_t core_id_ = 0;
    std::array<std::size_t, architectural_registers> rename_map_{};
    std::array<std::size_t, architectural_registers> fp_rename_map_{};
    std::vector<PhysicalRegister> physical_;
    std::vector<PhysicalRegister> physical_fp_;
    std::deque<std::size_t> free_physical_;
    std::deque<std::size_t> retired_physical_;
    std::deque<std::size_t> free_fp_physical_;
    std::deque<std::size_t> retired_fp_physical_;
    std::deque<ReorderEntry> rob_;
    std::vector<ReservationEntry> stations_;
    std::vector<Executing> executing_;
    std::deque<LoadStoreEntry> load_store_queue_;
    std::array<u64, architectural_registers> architectural_{};
    std::array<u64, architectural_registers> architectural_fp_{};
    std::size_t pc_ = 0;
    u64 architectural_pc_ = 0;
    bool ialign_16_ = false;
    std::size_t next_sequence_ = 0;
    bool halt_dispatched_ = false;
    bool halted_ = false;
    bool recovery_pending_ = false;
    std::size_t recovery_sequence_ = 0;
    std::size_t recovery_target_ = 0;
    Statistics stats_{};
    OoOTrap trap_{};
    CSRFile csrs_{};
    RVVUnit vector_unit_{};

    [[nodiscard]] cycle_t latency(OoOpcode opcode) const noexcept;
    [[nodiscard]] bool can_dispatch(const OoInstruction& instruction) const noexcept;
    void dispatch();
    void issue();
    void execute();
    void complete(const Executing& item);
    [[nodiscard]] bool memory_issue_allowed(const ReservationEntry& operation) const;
    [[nodiscard]] u64 execute_load(const ReservationEntry& operation);
    void commit_store(const ReorderEntry& entry);
    [[nodiscard]] u64 execute_atomic(const ReorderEntry& entry);
    void retire();
    void take_trap(const ReorderEntry& entry, OoOTrapCause cause, u64 value);
    void take_interrupt(u64 cause);
    void flush_speculation();
    void reclaim_physical_registers();
    void wake_dependents(std::size_t physical, bool fp, u64 value);
    [[nodiscard]] u64 instruction_pc(std::size_t index) const noexcept;
    [[nodiscard]] std::optional<std::size_t> instruction_index(u64 byte_pc) const noexcept;
    void recover_branch();
    [[nodiscard]] static u64 evaluate(OoOpcode opcode, u64 lhs, u64 rhs, i64 immediate,
                                      u8* fp_flags = nullptr, u8 rounding_mode = 0, u64 third = 0);
};

} // namespace rvlabs::cpu
