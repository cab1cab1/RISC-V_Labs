#include "rvlabs/cpu/csr.hpp"
#include "rvlabs/common/errors.hpp"

namespace rvlabs::cpu {
namespace {
constexpr u64 MSTATUS_MIE = u64{1} << 3U;
constexpr u64 MSTATUS_MPIE = u64{1} << 7U;
constexpr u64 MSTATUS_MPP_MASK = u64{3} << 11U;
constexpr u64 INTERRUPT_FLAG = u64{1} << 63U;
constexpr u64 MISA_RV64_IMACFD = (u64{2} << 62U) | (u64{1} << 0U) | (u64{1} << 2U) | (u64{1} << 3U) | (u64{1} << 5U) | (u64{1} << 8U) | (u64{1} << 12U);
}

void CSRFile::reset() noexcept {
    mstatus_ = mie_ = mtvec_ = mscratch_ = mepc_ = 0;
    mcause_ = mtval_ = mip_ = cycles_ = retired_ = 0;
    fcsr_ = 0;
    privilege_ = PrivilegeLevel::Machine;
    last_trap_ = {};
}

u64 CSRFile::read(u16 address) const {
    const bool floating_csr = address == FFLAGS || address == FRM || address == FCSR;
    if (privilege_ != PrivilegeLevel::Machine && address != CYCLE && address != INSTRET && !floating_csr)
        throw Error(ErrorCode::IllegalOperation, "Machine CSR read outside machine mode");
    switch (address) {
    case MSTATUS: return mstatus_;
    case MISA: return MISA_RV64_IMACFD;
    case FFLAGS: return fcsr_ & 0x1FU;
    case FRM: return (fcsr_ >> 5U) & 0x7U;
    case FCSR: return fcsr_ & 0xFFU;
    case MIE: return mie_;
    case MTVEC: return mtvec_;
    case MSCRATCH: return mscratch_;
    case MEPC: return mepc_;
    case MCAUSE: return mcause_;
    case MTVAL: return mtval_;
    case MIP: return mip_;
    case CYCLE: return cycles_;
    case INSTRET: return retired_;
    default: throw Error(ErrorCode::IllegalOperation, "Unsupported CSR address");
    }
}

void CSRFile::write(u16 address, u64 value) {
    const bool floating_csr = address == FFLAGS || address == FRM || address == FCSR;
    if (privilege_ != PrivilegeLevel::Machine && !floating_csr)
        throw Error(ErrorCode::IllegalOperation, "Machine CSR access outside machine mode");
    switch (address) {
    case FFLAGS: fcsr_ = (fcsr_ & ~0x1FU) | (static_cast<u32>(value) & 0x1FU); break;
    case FRM: fcsr_ = (fcsr_ & ~(0x7U << 5U)) | ((static_cast<u32>(value) & 0x7U) << 5U); break;
    case FCSR: fcsr_ = static_cast<u32>(value) & 0xFFU; break;
    case MSTATUS: {
        u64 mpp = value & MSTATUS_MPP_MASK;
        // This model implements only U and M privilege levels. Reserved
        // encodings are WARL-coerced to the least-privileged supported mode.
        if (mpp != 0 && mpp != MSTATUS_MPP_MASK) mpp = 0;
        mstatus_ = (value & (MSTATUS_MIE | MSTATUS_MPIE)) | mpp;
        break;
    }
    case MIE: mie_ = value; break;
    case MTVEC: {
        const u64 mode = value & 3U;
        if (mode > 1U) throw Error(ErrorCode::IllegalOperation, "Unsupported mtvec mode");
        mtvec_ = (value & ~u64{3}) | mode;
        break;
    }
    case MSCRATCH: mscratch_ = value; break;
    case MEPC: mepc_ = value & ~u64{1}; break;
    case MCAUSE: mcause_ = value; break;
    case MTVAL: mtval_ = value; break;
    case MIP: mip_ = value; break;
    case MISA: case CYCLE: case INSTRET:
        throw Error(ErrorCode::IllegalOperation, "Attempt to write a read-only CSR");
    default:
        throw Error(ErrorCode::IllegalOperation, "Unsupported CSR address");
    }
}

address_t CSRFile::trap_vector(u64 cause, bool interrupt) const noexcept {
    const address_t base = mtvec_ & ~address_t{3};
    const u64 mode = mtvec_ & 3U;
    if (interrupt && mode == 1U) return base + static_cast<address_t>(cause * 4U);
    return base;
}

address_t CSRFile::take_trap(u64 cause, address_t pc, u64 value, bool interrupt) {
    const u64 old_mie = (mstatus_ & MSTATUS_MIE) != 0 ? 1U : 0U;
    mstatus_ &= ~(MSTATUS_MIE | MSTATUS_MPIE | MSTATUS_MPP_MASK);
    if (old_mie != 0) mstatus_ |= MSTATUS_MPIE;
    mstatus_ |= static_cast<u64>(privilege_) << 11U;
    mepc_ = pc & ~address_t{1};
    mcause_ = (interrupt ? INTERRUPT_FLAG : 0) | cause;
    mtval_ = value;
    privilege_ = PrivilegeLevel::Machine;
    last_trap_ = {true, interrupt, cause, mepc_, value};
    return trap_vector(cause, interrupt);
}

address_t CSRFile::enter_trap(TrapCause cause, address_t pc, u64 value) {
    return take_trap(static_cast<u64>(cause), pc, value, false);
}

address_t CSRFile::enter_interrupt(u64 cause, address_t pc) {
    return take_trap(cause, pc, 0, true);
}

address_t CSRFile::return_from_trap() {
    if (privilege_ != PrivilegeLevel::Machine)
        throw Error(ErrorCode::IllegalOperation, "MRET outside machine mode");
    const auto previous = static_cast<PrivilegeLevel>((mstatus_ & MSTATUS_MPP_MASK) >> 11U);
    privilege_ = previous == PrivilegeLevel::Machine ? PrivilegeLevel::Machine : PrivilegeLevel::User;
    if ((mstatus_ & MSTATUS_MPIE) != 0) mstatus_ |= MSTATUS_MIE;
    else mstatus_ &= ~MSTATUS_MIE;
    mstatus_ |= MSTATUS_MPIE;
    mstatus_ &= ~MSTATUS_MPP_MASK;
    return mepc_;
}

void CSRFile::set_privilege(PrivilegeLevel level) {
    if (level != PrivilegeLevel::User && level != PrivilegeLevel::Machine)
        throw Error(ErrorCode::IllegalOperation, "Unsupported privilege level");
    privilege_ = level;
}

bool CSRFile::pending_interrupt(u64& cause) const noexcept {
    const u64 pending = mie_ & mip_;
    if (privilege_ == PrivilegeLevel::Machine && (mstatus_ & MSTATUS_MIE) == 0)
        return false;
    // The privileged architecture's machine-level priority is external,
    // software, then timer. Only implemented pending/enabled bits participate.
    constexpr u64 machine_external = u64{1} << 11U;
    constexpr u64 machine_software = u64{1} << 3U;
    constexpr u64 machine_timer = u64{1} << 7U;
    if ((pending & machine_external) != 0) { cause = 11; return true; }
    if ((pending & machine_software) != 0) { cause = 3; return true; }
    if ((pending & machine_timer) != 0) { cause = 7; return true; }
    return false;
}

void CSRFile::set_counters(u64 cycles, u64 retired) noexcept {
    cycles_ = cycles;
    retired_ = retired;
}

} // namespace rvlabs::cpu
