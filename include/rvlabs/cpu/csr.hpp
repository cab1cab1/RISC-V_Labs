#pragma once

#include "rvlabs/common/types.hpp"

namespace rvlabs::cpu {

enum class PrivilegeLevel : u8 { User = 0, Machine = 3 };

enum class TrapCause : u64 {
    InstructionAddressMisaligned = 0,
    InstructionAccessFault = 1,
    IllegalInstruction = 2,
    Breakpoint = 3,
    LoadAddressMisaligned = 4,
    LoadAccessFault = 5,
    StoreAddressMisaligned = 6,
    StoreAccessFault = 7,
    EnvironmentCallFromUser = 8,
    EnvironmentCallFromMachine = 11
};

struct TrapRecord {
    bool valid = false;
    bool interrupt = false;
    u64 cause = 0;
    address_t pc = 0;
    u64 value = 0;
};

class CSRFile {
public:
    static constexpr u16 MSTATUS = 0x300;
    static constexpr u16 MISA = 0x301;
    static constexpr u16 MIE = 0x304;
    static constexpr u16 MTVEC = 0x305;
    static constexpr u16 MSCRATCH = 0x340;
    static constexpr u16 MEPC = 0x341;
    static constexpr u16 MCAUSE = 0x342;
    static constexpr u16 MTVAL = 0x343;
    static constexpr u16 MIP = 0x344;
    static constexpr u16 CYCLE = 0xC00;
    static constexpr u16 INSTRET = 0xC02;
    static constexpr u16 FFLAGS = 0x001;
    static constexpr u16 FRM = 0x002;
    static constexpr u16 FCSR = 0x003;

    void reset() noexcept;
    [[nodiscard]] u64 read(u16 address) const;
    void write(u16 address, u64 value);
    [[nodiscard]] address_t enter_trap(TrapCause cause, address_t pc, u64 value = 0);
    [[nodiscard]] address_t enter_interrupt(u64 cause, address_t pc);
    [[nodiscard]] address_t return_from_trap();

    void set_counters(u64 cycles, u64 retired) noexcept;
    [[nodiscard]] bool pending_interrupt(u64& cause) const noexcept;
    [[nodiscard]] PrivilegeLevel privilege() const noexcept { return privilege_; }
    void set_privilege(PrivilegeLevel level);
    [[nodiscard]] const TrapRecord& last_trap() const noexcept { return last_trap_; }
    [[nodiscard]] address_t trap_vector(u64 cause, bool interrupt) const noexcept;

private:
    u64 mstatus_ = 0;
    u64 mie_ = 0;
    u64 mtvec_ = 0;
    u64 mscratch_ = 0;
    u64 mepc_ = 0;
    u64 mcause_ = 0;
    u64 mtval_ = 0;
    u64 mip_ = 0;
    u64 cycles_ = 0;
    u64 retired_ = 0;
    u32 fcsr_ = 0;
    PrivilegeLevel privilege_ = PrivilegeLevel::Machine;
    TrapRecord last_trap_{};

    [[nodiscard]] address_t take_trap(u64 cause, address_t pc, u64 value, bool interrupt);
};

} // namespace rvlabs::cpu
