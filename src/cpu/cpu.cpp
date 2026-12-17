#include "rvlabs/cpu/cpu.hpp"
#include "rvlabs/cpu/alu.hpp"
#include "rvlabs/cpu/fpu.hpp"
#include "rvlabs/cpu/rv64c.hpp"
#include "rvlabs/common/errors.hpp"

#include <bit>
#include <cstdint>
#include <limits>
#include <stdexcept>

namespace rvlabs::cpu {
namespace {

[[nodiscard]] constexpr i64 sign_extend(u64 value, unsigned width) noexcept {
    const u64 sign = u64{1} << (width - 1U);
    return std::bit_cast<i64>((value ^ sign) - sign);
}

[[nodiscard]] constexpr u64 bits(u32 value, unsigned high, unsigned low) noexcept {
    const unsigned width = high - low + 1U;
    const u32 mask = width == 32U ? 0xFFFF'FFFFU : ((u32{1} << width) - 1U);
    return (value >> low) & mask;
}

[[nodiscard]] constexpr i64 imm_i(u32 raw) noexcept {
    return sign_extend(bits(raw, 31, 20), 12);
}
[[nodiscard]] constexpr i64 imm_s(u32 raw) noexcept {
    return sign_extend((bits(raw, 31, 25) << 5U) | bits(raw, 11, 7), 12);
}
[[nodiscard]] constexpr i64 imm_b(u32 raw) noexcept {
    const u64 value = (bits(raw, 31, 31) << 12U) |
        (bits(raw, 7, 7) << 11U) | (bits(raw, 30, 25) << 5U) |
        (bits(raw, 11, 8) << 1U);
    return sign_extend(value, 13);
}
[[nodiscard]] constexpr i64 imm_u(u32 raw) noexcept {
    return sign_extend(static_cast<u64>(raw & 0xFFFFF000U), 32);
}
[[nodiscard]] constexpr i64 imm_j(u32 raw) noexcept {
    const u64 value = (bits(raw, 31, 31) << 20U) |
        (bits(raw, 19, 12) << 12U) | (bits(raw, 20, 20) << 11U) |
        (bits(raw, 30, 21) << 1U);
    return sign_extend(value, 21);
}

[[nodiscard]] constexpr u64 sext32(u32 value) noexcept {
    return std::bit_cast<u64>(static_cast<i64>(std::bit_cast<std::int32_t>(value)));
}

[[nodiscard]] constexpr bool is_vector_indexed_load(Opcode op) noexcept {
    return op == Opcode::Vle8IndexedUnordered || op == Opcode::Vle16IndexedUnordered ||
        op == Opcode::Vle32IndexedUnordered || op == Opcode::Vle64IndexedUnordered ||
        op == Opcode::Vle8IndexedOrdered || op == Opcode::Vle16IndexedOrdered ||
        op == Opcode::Vle32IndexedOrdered || op == Opcode::Vle64IndexedOrdered;
}
[[nodiscard]] constexpr bool is_vector_indexed_store(Opcode op) noexcept {
    return op == Opcode::Vse8IndexedUnordered || op == Opcode::Vse16IndexedUnordered ||
        op == Opcode::Vse32IndexedUnordered || op == Opcode::Vse64IndexedUnordered ||
        op == Opcode::Vse8IndexedOrdered || op == Opcode::Vse16IndexedOrdered ||
        op == Opcode::Vse32IndexedOrdered || op == Opcode::Vse64IndexedOrdered;
}
[[nodiscard]] constexpr bool is_vector_special_load(Opcode op) noexcept {
    return op == Opcode::VleMask || op == Opcode::VleWhole ||
        op == Opcode::Vle8FF || op == Opcode::Vle16FF || op == Opcode::Vle32FF || op == Opcode::Vle64FF;
}
[[nodiscard]] constexpr bool is_vector_special_store(Opcode op) noexcept {
    return op == Opcode::VseMask || op == Opcode::VseWhole;
}
[[nodiscard]] constexpr bool is_vector_load_opcode(Opcode op) noexcept {
    return op == Opcode::Vle8 || op == Opcode::Vle16 || op == Opcode::Vle32 || op == Opcode::Vle64 ||
        op == Opcode::Vle8Strided || op == Opcode::Vle16Strided ||
        op == Opcode::Vle32Strided || op == Opcode::Vle64Strided ||
        is_vector_indexed_load(op) || is_vector_special_load(op);
}
[[nodiscard]] constexpr bool is_vector_store_opcode(Opcode op) noexcept {
    return op == Opcode::Vse8 || op == Opcode::Vse16 || op == Opcode::Vse32 || op == Opcode::Vse64 ||
        op == Opcode::Vse8Strided || op == Opcode::Vse16Strided ||
        op == Opcode::Vse32Strided || op == Opcode::Vse64Strided ||
        is_vector_indexed_store(op) || is_vector_special_store(op);
}

} // namespace

u64 Registers::read(u8 index) const {
    if (index >= COUNT) throw std::out_of_range("Register index out of range");
    return index == 0 ? 0 : registers_[index];
}

void Registers::write(u8 index, u64 value) {
    if (index >= COUNT) throw std::out_of_range("Register index out of range");
    if (index != 0) registers_[index] = value;
}

void Registers::reset() noexcept {
    registers_.fill(0);
}

u64 CPU::read_fp_register(u8 index) const {
    if (index >= fp_registers_.size()) throw std::out_of_range("Floating-point register index out of range");
    return fp_registers_[index];
}

void CPU::write_fp_register(u8 index, u64 value) {
    if (index >= fp_registers_.size()) throw std::out_of_range("Floating-point register index out of range");
    fp_registers_[index] = value;
}

Instruction Decoder::decode(u32 raw) const {
    Instruction out{};
    out.raw = raw;
    const u32 opcode = raw & 0x7FU;
    out.rd = static_cast<u8>(bits(raw, 11, 7));
    out.funct3 = static_cast<u8>(bits(raw, 14, 12));
    out.rs1 = static_cast<u8>(bits(raw, 19, 15));
    out.rs2 = static_cast<u8>(bits(raw, 24, 20));
    out.funct7 = static_cast<u8>(bits(raw, 31, 25));

    switch (opcode) {
    case 0x37: out.opcode = Opcode::Lui; out.immediate = imm_u(raw); break;
    case 0x17: out.opcode = Opcode::Auipc; out.immediate = imm_u(raw); break;
    case 0x6F: out.opcode = Opcode::Jal; out.immediate = imm_j(raw); break;
    case 0x67:
        if (out.funct3 == 0) { out.opcode = Opcode::Jalr; out.immediate = imm_i(raw); }
        break;
    case 0x63:
        out.immediate = imm_b(raw);
        switch (out.funct3) {
        case 0: out.opcode = Opcode::Beq; break;
        case 1: out.opcode = Opcode::Bne; break;
        case 4: out.opcode = Opcode::Blt; break;
        case 5: out.opcode = Opcode::Bge; break;
        case 6: out.opcode = Opcode::Bltu; break;
        case 7: out.opcode = Opcode::Bgeu; break;
        default: break;
        }
        break;
    case 0x07: {
        out.immediate = imm_i(raw);
        if (out.funct3 == 2) { out.opcode = Opcode::Flw; break; }
        if (out.funct3 == 3) { out.opcode = Opcode::Fld; break; }
        // nf=0, mew=0. mop=00 unit, 10 strided, 01 unordered-indexed,
        // 11 ordered-indexed.
        if (bits(raw, 28, 28) != 0) break;
        const u8 mop = static_cast<u8>(bits(raw, 27, 26));
        const u8 lumop = static_cast<u8>(bits(raw, 24, 20));
        const bool nf_zero = bits(raw, 31, 29) == 0U;
        const bool unit = nf_zero && mop == 0U && lumop == 0U;
        const bool whole = mop == 0U && lumop == 8U;
        const bool mask_load = nf_zero && mop == 0U && lumop == 11U && out.funct3 == 0U;
        const bool fault_first = nf_zero && mop == 0U && lumop == 16U;
        const bool strided = nf_zero && mop == 2U;
        const bool indexed_unordered = nf_zero && mop == 1U;
        const bool indexed_ordered = nf_zero && mop == 3U;
        if (mask_load) { out.opcode = Opcode::VleMask; break; }
        if (whole) { out.opcode = Opcode::VleWhole; break; }
        if (!unit && !strided && !indexed_unordered && !indexed_ordered && !fault_first) break;
        switch (out.funct3) {
        case 0:
            out.opcode = fault_first ? Opcode::Vle8FF : unit ? Opcode::Vle8 : strided ? Opcode::Vle8Strided :
                indexed_unordered ? Opcode::Vle8IndexedUnordered : Opcode::Vle8IndexedOrdered;
            break;
        case 5:
            out.opcode = fault_first ? Opcode::Vle16FF : unit ? Opcode::Vle16 : strided ? Opcode::Vle16Strided :
                indexed_unordered ? Opcode::Vle16IndexedUnordered : Opcode::Vle16IndexedOrdered;
            break;
        case 6:
            out.opcode = fault_first ? Opcode::Vle32FF : unit ? Opcode::Vle32 : strided ? Opcode::Vle32Strided :
                indexed_unordered ? Opcode::Vle32IndexedUnordered : Opcode::Vle32IndexedOrdered;
            break;
        case 7:
            out.opcode = fault_first ? Opcode::Vle64FF : unit ? Opcode::Vle64 : strided ? Opcode::Vle64Strided :
                indexed_unordered ? Opcode::Vle64IndexedUnordered : Opcode::Vle64IndexedOrdered;
            break;
        default: break;
        }
        break;
    }
    case 0x27: {
        out.immediate = imm_s(raw);
        if (out.funct3 == 2) { out.opcode = Opcode::Fsw; break; }
        if (out.funct3 == 3) { out.opcode = Opcode::Fsd; break; }
        if (bits(raw, 28, 28) != 0) break;
        const u8 mop = static_cast<u8>(bits(raw, 27, 26));
        const u8 sumop = static_cast<u8>(bits(raw, 24, 20));
        const bool nf_zero = bits(raw, 31, 29) == 0U;
        const bool unit = nf_zero && mop == 0U && sumop == 0U;
        const bool whole = mop == 0U && sumop == 8U;
        const bool mask_store = nf_zero && mop == 0U && sumop == 11U && out.funct3 == 0U;
        const bool strided = nf_zero && mop == 2U;
        const bool indexed_unordered = nf_zero && mop == 1U;
        const bool indexed_ordered = nf_zero && mop == 3U;
        if (mask_store) { out.opcode = Opcode::VseMask; break; }
        if (whole) { out.opcode = Opcode::VseWhole; break; }
        if (!unit && !strided && !indexed_unordered && !indexed_ordered) break;
        switch (out.funct3) {
        case 0:
            out.opcode = unit ? Opcode::Vse8 : strided ? Opcode::Vse8Strided :
                indexed_unordered ? Opcode::Vse8IndexedUnordered : Opcode::Vse8IndexedOrdered;
            break;
        case 5:
            out.opcode = unit ? Opcode::Vse16 : strided ? Opcode::Vse16Strided :
                indexed_unordered ? Opcode::Vse16IndexedUnordered : Opcode::Vse16IndexedOrdered;
            break;
        case 6:
            out.opcode = unit ? Opcode::Vse32 : strided ? Opcode::Vse32Strided :
                indexed_unordered ? Opcode::Vse32IndexedUnordered : Opcode::Vse32IndexedOrdered;
            break;
        case 7:
            out.opcode = unit ? Opcode::Vse64 : strided ? Opcode::Vse64Strided :
                indexed_unordered ? Opcode::Vse64IndexedUnordered : Opcode::Vse64IndexedOrdered;
            break;
        default: break;
        }
        break;
    }
    case 0x43: case 0x47: case 0x4B: case 0x4F: {
        const u8 fmt = static_cast<u8>(bits(raw, 26, 25));
        if (fmt > 1U) break;
        const bool single = fmt == 0U;
        const u32 family = opcode;
        out.opcode = family == 0x43 ? (single ? Opcode::FmaddS : Opcode::FmaddD) :
            family == 0x47 ? (single ? Opcode::FmsubS : Opcode::FmsubD) :
            family == 0x4B ? (single ? Opcode::FnmsubS : Opcode::FnmsubD) :
                             (single ? Opcode::FnmaddS : Opcode::FnmaddD);
        break;
    }
    case 0x53: {
        if ((out.funct7 == 0x2C || out.funct7 == 0x2D) &&
            out.rs2 == 0 && out.funct3 <= 4U) {
            out.opcode = out.funct7 == 0x2C ? Opcode::FsqrtS : Opcode::FsqrtD;
            break;
        }
        if (out.rs2 == 0) {
            if (out.funct7 == 0x70) {
                if (out.funct3 == 0) out.opcode = Opcode::FmvXW;
                else if (out.funct3 == 1) out.opcode = Opcode::FclassS;
                break;
            }
            if (out.funct7 == 0x71) {
                if (out.funct3 == 0) out.opcode = Opcode::FmvXD;
                else if (out.funct3 == 1) out.opcode = Opcode::FclassD;
                break;
            }
            if (out.funct7 == 0x78 && out.funct3 == 0) {
                out.opcode = Opcode::FmvWX;
                break;
            }
            if (out.funct7 == 0x79 && out.funct3 == 0) {
                out.opcode = Opcode::FmvDX;
                break;
            }
        }
        if ((out.funct3 <= 4 || out.funct3 == 7) && (out.funct7 == 0x60 || out.funct7 == 0x61)) {
            const bool single = out.funct7 == 0x60;
            switch (out.rs2) {
            case 0: out.opcode = single ? Opcode::FcvtWS : Opcode::FcvtWD; break;
            case 1: out.opcode = single ? Opcode::FcvtWUS : Opcode::FcvtWUD; break;
            case 2: out.opcode = single ? Opcode::FcvtLS : Opcode::FcvtLD; break;
            case 3: out.opcode = single ? Opcode::FcvtLUS : Opcode::FcvtLUD; break;
            default: break;
            }
            break;
        }
        if ((out.funct3 <= 4 || out.funct3 == 7) && (out.funct7 == 0x68 || out.funct7 == 0x69)) {
            const bool single = out.funct7 == 0x68;
            switch (out.rs2) {
            case 0: out.opcode = single ? Opcode::FcvtSW : Opcode::FcvtDW; break;
            case 1: out.opcode = single ? Opcode::FcvtSWU : Opcode::FcvtDWU; break;
            case 2: out.opcode = single ? Opcode::FcvtSL : Opcode::FcvtDL; break;
            case 3: out.opcode = single ? Opcode::FcvtSLU : Opcode::FcvtDLU; break;
            default: break;
            }
            break;
        }
        if ((out.funct3 <= 4 || out.funct3 == 7) && out.funct7 == 0x20 && out.rs2 == 1) {
            out.opcode = Opcode::FcvtSD;
            break;
        }
        if ((out.funct3 <= 4 || out.funct3 == 7) && out.funct7 == 0x21 && out.rs2 == 0) {
            out.opcode = Opcode::FcvtDS;
            break;
        }
        const bool is_single = out.funct7 == 0x00 || out.funct7 == 0x04 ||
            out.funct7 == 0x08 || out.funct7 == 0x0C || out.funct7 == 0x10 ||
            out.funct7 == 0x14 || out.funct7 == 0x50;
        const bool is_double = out.funct7 == 0x01 || out.funct7 == 0x05 ||
            out.funct7 == 0x09 || out.funct7 == 0x0D || out.funct7 == 0x11 ||
            out.funct7 == 0x15 || out.funct7 == 0x51;
        if (!is_single && !is_double) break;
        Opcode selected = Opcode::Invalid;
        switch (out.funct7 & 0x7EU) {
        case 0x00: selected = Opcode::FaddS; break;
        case 0x04: selected = Opcode::FsubS; break;
        case 0x08: selected = Opcode::FmulS; break;
        case 0x0C: selected = Opcode::FdivS; break;
        case 0x10:
            selected = out.funct3 == 0 ? Opcode::FsgnjS :
                out.funct3 == 1 ? Opcode::FsgnjnS :
                out.funct3 == 2 ? Opcode::FsgnjxS : Opcode::Invalid;
            break;
        case 0x14:
            selected = out.funct3 == 0 ? Opcode::FminS :
                out.funct3 == 1 ? Opcode::FmaxS : Opcode::Invalid;
            break;
        case 0x50:
            selected = out.funct3 == 2 ? Opcode::FeqS :
                out.funct3 == 1 ? Opcode::FltS :
                out.funct3 == 0 ? Opcode::FleS : Opcode::Invalid;
            break;
        default: break;
        }
        if (is_double && selected != Opcode::Invalid) {
            switch (selected) {
            case Opcode::FaddS: selected = Opcode::FaddD; break;
            case Opcode::FsubS: selected = Opcode::FsubD; break;
            case Opcode::FmulS: selected = Opcode::FmulD; break;
            case Opcode::FdivS: selected = Opcode::FdivD; break;
            case Opcode::FsgnjS: selected = Opcode::FsgnjD; break;
            case Opcode::FsgnjnS: selected = Opcode::FsgnjnD; break;
            case Opcode::FsgnjxS: selected = Opcode::FsgnjxD; break;
            case Opcode::FminS: selected = Opcode::FminD; break;
            case Opcode::FmaxS: selected = Opcode::FmaxD; break;
            case Opcode::FeqS: selected = Opcode::FeqD; break;
            case Opcode::FltS: selected = Opcode::FltD; break;
            case Opcode::FleS: selected = Opcode::FleD; break;
            default: break;
            }
        }
        if ((out.funct7 & 0x7EU) <= 0x0CU && !(out.funct3 <= 4 || out.funct3 == 7))
            selected = Opcode::Invalid;
        out.opcode = selected;
        break;
    }
    case 0x03:
        out.immediate = imm_i(raw);
        switch (out.funct3) {
        case 0: out.opcode = Opcode::Lb; break;
        case 1: out.opcode = Opcode::Lh; break;
        case 2: out.opcode = Opcode::Lw; break;
        case 3: out.opcode = Opcode::Ld; break;
        case 4: out.opcode = Opcode::Lbu; break;
        case 5: out.opcode = Opcode::Lhu; break;
        case 6: out.opcode = Opcode::Lwu; break;
        default: break;
        }
        break;
    case 0x23:
        out.immediate = imm_s(raw);
        switch (out.funct3) {
        case 0: out.opcode = Opcode::Sb; break;
        case 1: out.opcode = Opcode::Sh; break;
        case 2: out.opcode = Opcode::Sw; break;
        case 3: out.opcode = Opcode::Sd; break;
        default: break;
        }
        break;
    case 0x13:
        out.immediate = imm_i(raw);
        switch (out.funct3) {
        case 0: out.opcode = Opcode::Addi; break;
        case 2: out.opcode = Opcode::Slti; break;
        case 3: out.opcode = Opcode::Sltiu; break;
        case 4: out.opcode = Opcode::Xori; break;
        case 6: out.opcode = Opcode::Ori; break;
        case 7: out.opcode = Opcode::Andi; break;
        case 1:
            if (bits(raw, 31, 26) == 0) out.opcode = Opcode::Slli;
            break;
        case 5:
            if (bits(raw, 31, 26) == 0) out.opcode = Opcode::Srli;
            else if (bits(raw, 31, 26) == 0x10) out.opcode = Opcode::Srai;
            break;
        default: break;
        }
        if (out.opcode == Opcode::Slli || out.opcode == Opcode::Srli ||
            out.opcode == Opcode::Srai) out.immediate = static_cast<i64>(bits(raw, 25, 20));
        break;
    case 0x33:
        if (out.funct7 == 1) {
            constexpr Opcode m_ops[] = {Opcode::Mul, Opcode::Mulh, Opcode::Mulhsu, Opcode::Mulhu, Opcode::Div, Opcode::Divu, Opcode::Rem, Opcode::Remu};
            out.opcode = m_ops[out.funct3];
            break;
        }
        switch (out.funct3) {
        case 0:
            if (out.funct7 == 0) out.opcode = Opcode::Add;
            else if (out.funct7 == 0x20) out.opcode = Opcode::Sub;
            break;
        case 1: if (out.funct7 == 0) out.opcode = Opcode::Sll; break;
        case 2: if (out.funct7 == 0) out.opcode = Opcode::Slt; break;
        case 3: if (out.funct7 == 0) out.opcode = Opcode::Sltu; break;
        case 4: if (out.funct7 == 0) out.opcode = Opcode::Xor; break;
        case 5:
            if (out.funct7 == 0) out.opcode = Opcode::Srl;
            else if (out.funct7 == 0x20) out.opcode = Opcode::Sra;
            break;
        case 6: if (out.funct7 == 0) out.opcode = Opcode::Or; break;
        case 7: if (out.funct7 == 0) out.opcode = Opcode::And; break;
        default: break;
        }
        break;
    case 0x1B:
        out.immediate = imm_i(raw);
        switch (out.funct3) {
        case 0: out.opcode = Opcode::Addiw; break;
        case 1:
            if (out.funct7 == 0) out.opcode = Opcode::Slliw;
            break;
        case 5:
            if (out.funct7 == 0) out.opcode = Opcode::Srliw;
            else if (out.funct7 == 0x20) out.opcode = Opcode::Sraiw;
            break;
        default: break;
        }
        if (out.opcode == Opcode::Slliw || out.opcode == Opcode::Srliw ||
            out.opcode == Opcode::Sraiw) {
            if (bits(raw, 25, 25) == 0) out.immediate = static_cast<i64>(bits(raw, 24, 20));
            else out.opcode = Opcode::Invalid;
        }
        break;
    case 0x3B:
        if (out.funct7 == 1) {
            switch (out.funct3) {
            case 0: out.opcode = Opcode::Mulw; break;
            case 4: out.opcode = Opcode::Divw; break;
            case 5: out.opcode = Opcode::Divuw; break;
            case 6: out.opcode = Opcode::Remw; break;
            case 7: out.opcode = Opcode::Remuw; break;
            default: break;
            }
            break;
        }
        switch (out.funct3) {
        case 0:
            if (out.funct7 == 0) out.opcode = Opcode::Addw;
            else if (out.funct7 == 0x20) out.opcode = Opcode::Subw;
            break;
        case 1: if (out.funct7 == 0) out.opcode = Opcode::Sllw; break;
        case 5:
            if (out.funct7 == 0) out.opcode = Opcode::Srlw;
            else if (out.funct7 == 0x20) out.opcode = Opcode::Sraw;
            break;
        default: break;
        }
        break;
    case 0x57: {
        if (out.funct3 == 7) {
            if (bits(raw, 31, 31) == 0) {
                out.opcode = Opcode::Vsetvli;
                out.immediate = static_cast<i64>(bits(raw, 30, 20));
            } else if (bits(raw, 31, 30) == 3U) {
                out.opcode = Opcode::Vsetivli;
                out.immediate = static_cast<i64>(bits(raw, 29, 20));
            } else if (bits(raw, 31, 25) == 0x40U) {
                out.opcode = Opcode::Vsetvl;
            }
            break;
        }
        const u8 funct6 = static_cast<u8>(bits(raw, 31, 26));
        if (out.funct3 == 0) {
            switch (funct6) {
            case 0x00: out.opcode = Opcode::VaddVV; break;
            case 0x02: out.opcode = Opcode::VsubVV; break;
            case 0x04: out.opcode = Opcode::VminuVV; break;
            case 0x05: out.opcode = Opcode::VminVV; break;
            case 0x06: out.opcode = Opcode::VmaxuVV; break;
            case 0x07: out.opcode = Opcode::VmaxVV; break;
            case 0x09: out.opcode = Opcode::VandVV; break;
            case 0x0A: out.opcode = Opcode::VorVV; break;
            case 0x0B: out.opcode = Opcode::VxorVV; break;
            case 0x0C: out.opcode = Opcode::VrgatherVV; break;
            case 0x18: out.opcode = Opcode::VmseqVV; break;
            case 0x19: out.opcode = Opcode::VmsneVV; break;
            case 0x1A: out.opcode = Opcode::VmsltuVV; break;
            case 0x1B: out.opcode = Opcode::VmsltVV; break;
            case 0x1C: out.opcode = Opcode::VmsleuVV; break;
            case 0x1D: out.opcode = Opcode::VmsleVV; break;
            case 0x1E: out.opcode = Opcode::VmsgtuVV; break;
            case 0x1F: out.opcode = Opcode::VmsgtVV; break;
            case 0x25: out.opcode = Opcode::VshiftLeftVV; break;
            case 0x28: out.opcode = Opcode::VshiftRightVV; break;
            case 0x29: out.opcode = Opcode::VshiftRightArithmeticVV; break;
            default: break;
            }
        } else if (out.funct3 == 2) {
            switch (funct6) {
            case 0x00: out.opcode = Opcode::VredsumVS; break;
            case 0x01: out.opcode = Opcode::VredandVS; break;
            case 0x02: out.opcode = Opcode::VredorVS; break;
            case 0x03: out.opcode = Opcode::VredxorVS; break;
            case 0x04: out.opcode = Opcode::VredminuVS; break;
            case 0x05: out.opcode = Opcode::VredminVS; break;
            case 0x06: out.opcode = Opcode::VredmaxuVS; break;
            case 0x07: out.opcode = Opcode::VredmaxVS; break;
            case 0x17:
                if (((raw >> 25U) & 1U) != 0U) out.opcode = Opcode::VcompressVM;
                break;
            case 0x14:
                switch (out.rs1) {
                case 1: out.opcode = Opcode::VmsbfM; break;
                case 2: out.opcode = Opcode::VmsofM; break;
                case 3: out.opcode = Opcode::VmsifM; break;
                case 16: out.opcode = Opcode::ViotaM; break;
                case 17:
                    if (out.rs2 == 0) out.opcode = Opcode::VidV;
                    break;
                default: break;
                }
                break;
            case 0x18: out.opcode = Opcode::VmandnotMM; break;
            case 0x19: out.opcode = Opcode::VmandMM; break;
            case 0x1A: out.opcode = Opcode::VmorMM; break;
            case 0x1B: out.opcode = Opcode::VmxorMM; break;
            case 0x1C: out.opcode = Opcode::VmornotMM; break;
            case 0x1D: out.opcode = Opcode::VmnandMM; break;
            case 0x1E: out.opcode = Opcode::VmnorMM; break;
            case 0x1F: out.opcode = Opcode::VmxnorMM; break;
            case 0x20: out.opcode = Opcode::VdivuVV; break;
            case 0x21: out.opcode = Opcode::VdivVV; break;
            case 0x22: out.opcode = Opcode::VremuVV; break;
            case 0x23: out.opcode = Opcode::VremVV; break;
            case 0x25: out.opcode = Opcode::VmulVV; break;
            default: break;
            }
        } else if (out.funct3 == 3) {
            switch (funct6) {
            case 0x00: out.opcode = Opcode::VaddVI; break;
            case 0x03: out.opcode = Opcode::VrsubVI; break;
            case 0x09: out.opcode = Opcode::VandVI; break;
            case 0x0A: out.opcode = Opcode::VorVI; break;
            case 0x0B: out.opcode = Opcode::VxorVI; break;
            case 0x0C: out.opcode = Opcode::VrgatherVI; break;
            case 0x0E: out.opcode = Opcode::VslideUpVI; break;
            case 0x0F: out.opcode = Opcode::VslideDownVI; break;
            case 0x18: out.opcode = Opcode::VmseqVI; break;
            case 0x19: out.opcode = Opcode::VmsneVI; break;
            case 0x1C: out.opcode = Opcode::VmsleuVI; break;
            case 0x1D: out.opcode = Opcode::VmsleVI; break;
            case 0x1E: out.opcode = Opcode::VmsgtuVI; break;
            case 0x1F: out.opcode = Opcode::VmsgtVI; break;
            case 0x25: out.opcode = Opcode::VshiftLeftVI; break;
            case 0x28: out.opcode = Opcode::VshiftRightVI; break;
            case 0x29: out.opcode = Opcode::VshiftRightArithmeticVI; break;
            default: break;
            }
        } else if (out.funct3 == 4) {
            switch (funct6) {
            case 0x00: out.opcode = Opcode::VaddVX; break;
            case 0x02: out.opcode = Opcode::VsubVX; break;
            case 0x04: out.opcode = Opcode::VminuVX; break;
            case 0x05: out.opcode = Opcode::VminVX; break;
            case 0x06: out.opcode = Opcode::VmaxuVX; break;
            case 0x07: out.opcode = Opcode::VmaxVX; break;
            case 0x09: out.opcode = Opcode::VandVX; break;
            case 0x0A: out.opcode = Opcode::VorVX; break;
            case 0x0B: out.opcode = Opcode::VxorVX; break;
            case 0x0C: out.opcode = Opcode::VrgatherVX; break;
            case 0x0E: out.opcode = Opcode::VslideUpVX; break;
            case 0x0F: out.opcode = Opcode::VslideDownVX; break;
            case 0x18: out.opcode = Opcode::VmseqVX; break;
            case 0x19: out.opcode = Opcode::VmsneVX; break;
            case 0x1A: out.opcode = Opcode::VmsltuVX; break;
            case 0x1B: out.opcode = Opcode::VmsltVX; break;
            case 0x1C: out.opcode = Opcode::VmsleuVX; break;
            case 0x1D: out.opcode = Opcode::VmsleVX; break;
            case 0x1E: out.opcode = Opcode::VmsgtuVX; break;
            case 0x1F: out.opcode = Opcode::VmsgtVX; break;
            case 0x25: out.opcode = Opcode::VshiftLeftVX; break;
            case 0x28: out.opcode = Opcode::VshiftRightVX; break;
            case 0x29: out.opcode = Opcode::VshiftRightArithmeticVX; break;
            default: break;
            }
        } else if (out.funct3 == 6) {
            if (funct6 == 0x0EU) out.opcode = Opcode::Vslide1UpVX;
            else if (funct6 == 0x0FU) out.opcode = Opcode::Vslide1DownVX;
            else if (funct6 == 0x10U && out.rs1 == 16U) out.opcode = Opcode::VcpopM;
            else if (funct6 == 0x10U && out.rs1 == 17U) out.opcode = Opcode::VfirstM;
            else switch (funct6) {
            case 0x20: out.opcode = Opcode::VdivuVX; break;
            case 0x21: out.opcode = Opcode::VdivVX; break;
            case 0x22: out.opcode = Opcode::VremuVX; break;
            case 0x23: out.opcode = Opcode::VremVX; break;
            case 0x25: out.opcode = Opcode::VmulVX; break;
            default: break;
            }
        }
        break;
    }
    case 0x2F: {
        if (out.funct3 != 2 && out.funct3 != 3) break;
        const u8 funct5 = static_cast<u8>(bits(raw, 31, 27));
        if (funct5 == 0b00010 && out.rs2 != 0) break;
        switch (funct5) {
        case 0b00000: case 0b00001: case 0b00010: case 0b00011:
        case 0b00100: case 0b01000: case 0b01100:
        case 0b10000: case 0b10100: case 0b11000: case 0b11100:
            out.opcode = Opcode::Atomic;
            break;
        default: break;
        }
        break;
    }
    case 0x0F:
        if (out.funct3 == 0) out.opcode = Opcode::Fence;
        break;
    case 0x73:
        if (raw == 0x00000073U) out.opcode = Opcode::Ecall;
        else if (raw == 0x00100073U) out.opcode = Opcode::Ebreak;
        else if (raw == 0x30200073U) out.opcode = Opcode::Mret;
        else {
            out.immediate = static_cast<i64>(bits(raw, 31, 20));
            switch (out.funct3) {
            case 1: out.opcode = Opcode::Csrrw; break;
            case 2: out.opcode = Opcode::Csrrs; break;
            case 3: out.opcode = Opcode::Csrrc; break;
            case 5: out.opcode = Opcode::Csrrwi; break;
            case 6: out.opcode = Opcode::Csrrsi; break;
            case 7: out.opcode = Opcode::Csrrci; break;
            default: break;
            }
        }
        break;
    default: break;
    }
    return out;
}

namespace {
[[nodiscard]] constexpr u64 mul_high_u(u64 a, u64 b) noexcept {
    const u64 a0=static_cast<u32>(a), a1=a>>32U, b0=static_cast<u32>(b), b1=b>>32U;
    const u64 p0=a0*b0, p1=a0*b1, p2=a1*b0, p3=a1*b1;
    const u64 carry=(p0>>32U)+static_cast<u32>(p1)+static_cast<u32>(p2);
    return p3+(p1>>32U)+(p2>>32U)+(carry>>32U);
}
[[nodiscard]] constexpr u64 sext_word(u32 x) noexcept {
    return std::bit_cast<u64>(static_cast<i64>(std::bit_cast<i32>(x)));
}
}
u64 ALU::execute(Opcode operation, u64 lhs, u64 rhs) {
    switch (operation) {
    case Opcode::Add: case Opcode::Addi: return lhs + rhs;
    case Opcode::Sub: return lhs - rhs;
    case Opcode::And: case Opcode::Andi: return lhs & rhs;
    case Opcode::Or: case Opcode::Ori: return lhs | rhs;
    case Opcode::Xor: case Opcode::Xori: return lhs ^ rhs;
    case Opcode::Sll: case Opcode::Slli: return lhs << (rhs & 63U);
    case Opcode::Srl: case Opcode::Srli: return lhs >> (rhs & 63U);
    case Opcode::Sra: case Opcode::Srai:
        return std::bit_cast<u64>(std::bit_cast<i64>(lhs) >> (rhs & 63U));
    case Opcode::Slt: case Opcode::Slti:
        return std::bit_cast<i64>(lhs) < std::bit_cast<i64>(rhs) ? 1U : 0U;
    case Opcode::Sltu: case Opcode::Sltiu: return lhs < rhs ? 1U : 0U;
    case Opcode::Mul: return lhs * rhs;
    case Opcode::Mulhu: return mul_high_u(lhs, rhs);
    case Opcode::Mulh: return mul_high_u(lhs,rhs)-((lhs>>63U)?rhs:0U)-((rhs>>63U)?lhs:0U);
    case Opcode::Mulhsu: return mul_high_u(lhs,rhs)-((lhs>>63U)?rhs:0U);
    case Opcode::Div: { const i64 a=std::bit_cast<i64>(lhs), b=std::bit_cast<i64>(rhs); if(!b)return ~u64{0}; if(a==std::numeric_limits<i64>::min()&&b==-1)return lhs; return std::bit_cast<u64>(a/b); }
    case Opcode::Divu: return rhs ? lhs/rhs : ~u64{0};
    case Opcode::Rem: { const i64 a=std::bit_cast<i64>(lhs), b=std::bit_cast<i64>(rhs); if(!b)return lhs; if(a==std::numeric_limits<i64>::min()&&b==-1)return 0; return std::bit_cast<u64>(a%b); }
    case Opcode::Remu: return rhs ? lhs%rhs : lhs;
    case Opcode::Mulw: return sext_word(static_cast<u32>(lhs*rhs));
    case Opcode::Divw: { const i32 a=std::bit_cast<i32>(static_cast<u32>(lhs)), b=std::bit_cast<i32>(static_cast<u32>(rhs)); if(!b)return sext_word(~u32{0}); if(a==std::numeric_limits<i32>::min()&&b==-1)return sext_word(static_cast<u32>(a)); return sext_word(static_cast<u32>(a/b)); }
    case Opcode::Divuw: { const u32 a=static_cast<u32>(lhs), b=static_cast<u32>(rhs); return sext_word(b?a/b:~u32{0}); }
    case Opcode::Remw: { const i32 a=std::bit_cast<i32>(static_cast<u32>(lhs)), b=std::bit_cast<i32>(static_cast<u32>(rhs)); if(!b)return sext_word(static_cast<u32>(a)); if(a==std::numeric_limits<i32>::min()&&b==-1)return 0; return sext_word(static_cast<u32>(a%b)); }
    case Opcode::Remuw: { const u32 a=static_cast<u32>(lhs), b=static_cast<u32>(rhs); return sext_word(b?a%b:a); }
    default: throw DecodeError("Unsupported operation passed to the ALU");
    }
}

CPU::CPU(memory::Memory& memory) : memory_(memory) { reset(); }

CPU::CPU(memory::Memory& memory, memory::CoherentMemory& coherent, std::size_t core_id)
    : memory_(memory), coherent_(&coherent), core_id_(core_id) {
    if (core_id >= coherent.core_count())
        throw std::out_of_range("Coherent-memory core index out of range");
    reset();
}

void CPU::reset() {
    registers_.reset();
    fp_registers_.fill(0);
    vector_unit_.reset();
    csrs_.reset();
    pc_ = 0;
    halted_ = false;
    instructions_executed_ = 0;
}

void CPU::step() {
    if (halted_) return;
    // Sample machine-level interrupts at the architectural instruction boundary.
    // The current instruction has not begun, so mepc records the next instruction
    // that would otherwise have been fetched.
    u64 interrupt_cause = 0;
    if (csrs_.pending_interrupt(interrupt_cause)) {
        pc_ = csrs_.enter_interrupt(interrupt_cause, pc_);
        csrs_.set_counters(instructions_executed_, instructions_executed_);
        return;
    }

    const address_t fault_pc = pc_;
    u32 raw = 0;
    Opcode active_opcode = Opcode::Invalid;
    address_t fault_address = pc_;

    try {
        if ((pc_ & 1U) != 0)
            throw MemoryError(ErrorCode::MemoryAlignmentError,
                "Instruction address is not halfword aligned");

        const u16 first_half = memory_.read16(pc_);
        u8 instruction_length = 4;
        if ((first_half & 3U) != 3U) {
            raw = first_half;
            const auto expanded = RV64CDecompressor::decompress(first_half);
            if (!expanded) throw DecodeError("Reserved or unsupported RV64C instruction");
            raw = *expanded;
            instruction_length = 2;
        } else {
            if (!RV64CDecompressor::is_32bit_prefix(first_half)) {
                // Preserve the low 32 instruction bits in mtval for unsupported
                // longer encodings when those bytes are available.
                raw = memory_.read32(pc_);
                throw DecodeError("Unsupported instruction length prefix");
            }
            raw = memory_.read32(pc_);
        }
        const Instruction ins = decoder_.decode(raw);
        if (!ins.valid()) throw DecodeError("Illegal or unsupported RV64I instruction");
        active_opcode = ins.opcode;

        const u64 a = registers_.read(ins.rs1);
        const u64 b = registers_.read(ins.rs2);
        const u64 next_pc = pc_ + instruction_length;
        u64 result = 0;
        bool write_rd = false;
        bool synchronous_trap = false;
        address_t target = next_pc;

        const auto data_address = [&](std::size_t width) {
            const address_t address = a + std::bit_cast<u64>(ins.immediate);
            fault_address = address;
            if (width > 1U && (address & static_cast<address_t>(width - 1U)) != 0)
                throw MemoryError(ErrorCode::MemoryAlignmentError,
                    "Misaligned data access");
            return address;
        };

        const auto load8 = [&](address_t x) { return coherent_ ? coherent_->read8(core_id_, x) : memory_.read8(x); };
        const auto load16 = [&](address_t x) { return coherent_ ? coherent_->read16(core_id_, x) : memory_.read16(x); };
        const auto load32 = [&](address_t x) { return coherent_ ? coherent_->read32(core_id_, x) : memory_.read32(x); };
        const auto load64 = [&](address_t x) { return coherent_ ? coherent_->read64(core_id_, x) : memory_.read64(x); };
        const auto store8 = [&](address_t x, u8 v) { if (coherent_) coherent_->write8(core_id_, x, v); else memory_.write8(x, v); };
        const auto store16 = [&](address_t x, u16 v) { if (coherent_) coherent_->write16(core_id_, x, v); else memory_.write16(x, v); };
        const auto store32 = [&](address_t x, u32 v) { if (coherent_) coherent_->write32(core_id_, x, v); else memory_.write32(x, v); };
        const auto store64 = [&](address_t x, u64 v) { if (coherent_) coherent_->write64(core_id_, x, v); else memory_.write64(x, v); };

        switch (ins.opcode) {
        case Opcode::Lui: result = std::bit_cast<u64>(ins.immediate); write_rd = true; break;
        case Opcode::Auipc: result = pc_ + std::bit_cast<u64>(ins.immediate); write_rd = true; break;
        case Opcode::Jal:
            result = next_pc; target = pc_ + std::bit_cast<u64>(ins.immediate); write_rd = true;
            fault_address = target;
            break;
        case Opcode::Jalr:
            result = next_pc; target = (a + std::bit_cast<u64>(ins.immediate)) & ~u64{1};
            write_rd = true; fault_address = target;
            break;
        case Opcode::Beq: if (a == b) target = pc_ + std::bit_cast<u64>(ins.immediate); break;
        case Opcode::Bne: if (a != b) target = pc_ + std::bit_cast<u64>(ins.immediate); break;
        case Opcode::Blt: if (std::bit_cast<i64>(a) < std::bit_cast<i64>(b)) target = pc_ + std::bit_cast<u64>(ins.immediate); break;
        case Opcode::Bge: if (std::bit_cast<i64>(a) >= std::bit_cast<i64>(b)) target = pc_ + std::bit_cast<u64>(ins.immediate); break;
        case Opcode::Bltu: if (a < b) target = pc_ + std::bit_cast<u64>(ins.immediate); break;
        case Opcode::Bgeu: if (a >= b) target = pc_ + std::bit_cast<u64>(ins.immediate); break;
        case Opcode::Lb: result = std::bit_cast<u64>(static_cast<i64>(std::bit_cast<std::int8_t>(load8(data_address(1))))); write_rd = true; break;
        case Opcode::Lh: result = std::bit_cast<u64>(static_cast<i64>(std::bit_cast<std::int16_t>(load16(data_address(2))))); write_rd = true; break;
        case Opcode::Lw: result = sext32(load32(data_address(4))); write_rd = true; break;
        case Opcode::Ld: result = load64(data_address(8)); write_rd = true; break;
        case Opcode::Lbu: result = load8(data_address(1)); write_rd = true; break;
        case Opcode::Lhu: result = load16(data_address(2)); write_rd = true; break;
        case Opcode::Lwu: result = load32(data_address(4)); write_rd = true; break;
        case Opcode::Sb: store8(data_address(1), static_cast<u8>(b)); break;
        case Opcode::Sh: store16(data_address(2), static_cast<u16>(b)); break;
        case Opcode::Sw: store32(data_address(4), static_cast<u32>(b)); break;
        case Opcode::Sd: store64(data_address(8), b); break;
        case Opcode::Flw: fp_registers_[ins.rd] = FPU::box_single(load32(data_address(4))); break;
        case Opcode::Fld: fp_registers_[ins.rd] = load64(data_address(8)); break;
        case Opcode::Fsw: store32(data_address(4), static_cast<u32>(fp_registers_[ins.rs2])); break;
        case Opcode::Fsd: store64(data_address(8), fp_registers_[ins.rs2]); break;
        case Opcode::Addi: case Opcode::Slti: case Opcode::Sltiu: case Opcode::Xori:
        case Opcode::Ori: case Opcode::Andi: case Opcode::Slli: case Opcode::Srli:
        case Opcode::Srai:
            result = ALU::execute(ins.opcode, a, std::bit_cast<u64>(ins.immediate)); write_rd = true; break;
        case Opcode::Add: case Opcode::Sub: case Opcode::Sll: case Opcode::Slt:
        case Opcode::Sltu: case Opcode::Xor: case Opcode::Srl: case Opcode::Sra:
        case Opcode::Or: case Opcode::And:
        case Opcode::Mul: case Opcode::Mulh: case Opcode::Mulhsu: case Opcode::Mulhu:
        case Opcode::Div: case Opcode::Divu: case Opcode::Rem: case Opcode::Remu:
        case Opcode::Mulw: case Opcode::Divw: case Opcode::Divuw: case Opcode::Remw: case Opcode::Remuw:
            result = ALU::execute(ins.opcode, a, b); write_rd = true; break;
        case Opcode::Addiw: result = sext32(static_cast<u32>(a + std::bit_cast<u64>(ins.immediate))); write_rd = true; break;
        case Opcode::Slliw: result = sext32(static_cast<u32>(a) << (static_cast<u64>(ins.immediate) & 31U)); write_rd = true; break;
        case Opcode::Srliw: result = sext32(static_cast<u32>(a) >> (static_cast<u64>(ins.immediate) & 31U)); write_rd = true; break;
        case Opcode::Sraiw: result = sext32(std::bit_cast<u32>(std::bit_cast<std::int32_t>(static_cast<u32>(a)) >> (static_cast<u64>(ins.immediate) & 31U))); write_rd = true; break;
        case Opcode::Addw: result = sext32(static_cast<u32>(a + b)); write_rd = true; break;
        case Opcode::Subw: result = sext32(static_cast<u32>(a - b)); write_rd = true; break;
        case Opcode::Sllw: result = sext32(static_cast<u32>(a) << (b & 31U)); write_rd = true; break;
        case Opcode::Srlw: result = sext32(static_cast<u32>(a) >> (b & 31U)); write_rd = true; break;
        case Opcode::Sraw: result = sext32(std::bit_cast<u32>(std::bit_cast<std::int32_t>(static_cast<u32>(a)) >> (b & 31U))); write_rd = true; break;
        case Opcode::FcvtWS: case Opcode::FcvtWUS: case Opcode::FcvtLS: case Opcode::FcvtLUS:
        case Opcode::FcvtWD: case Opcode::FcvtWUD: case Opcode::FcvtLD: case Opcode::FcvtLUD: {
            const bool single = ins.opcode == Opcode::FcvtWS || ins.opcode == Opcode::FcvtWUS ||
                ins.opcode == Opcode::FcvtLS || ins.opcode == Opcode::FcvtLUS;
            const bool unsigned_result = ins.opcode == Opcode::FcvtWUS || ins.opcode == Opcode::FcvtLUS ||
                ins.opcode == Opcode::FcvtWUD || ins.opcode == Opcode::FcvtLUD;
            const unsigned width = (ins.opcode == Opcode::FcvtWS || ins.opcode == Opcode::FcvtWUS ||
                ins.opcode == Opcode::FcvtWD || ins.opcode == Opcode::FcvtWUD) ? 32U : 64U;
            const FpResult converted = FPU::to_integer(fp_registers_[ins.rs1],
                single ? FpFormat::Binary32 : FpFormat::Binary64, unsigned_result, width,
                FPU::resolve_rounding_mode(ins.funct3, static_cast<u8>(csrs_.read(CSRFile::FRM))));
            result = converted.value;
            write_rd = true;
            if (converted.flags != 0)
                csrs_.write(CSRFile::FFLAGS, csrs_.read(CSRFile::FFLAGS) | converted.flags);
            break;
        }
        case Opcode::FcvtSW: case Opcode::FcvtSWU: case Opcode::FcvtSL: case Opcode::FcvtSLU:
        case Opcode::FcvtDW: case Opcode::FcvtDWU: case Opcode::FcvtDL: case Opcode::FcvtDLU: {
            const bool single = ins.opcode == Opcode::FcvtSW || ins.opcode == Opcode::FcvtSWU ||
                ins.opcode == Opcode::FcvtSL || ins.opcode == Opcode::FcvtSLU;
            const bool unsigned_source = ins.opcode == Opcode::FcvtSWU || ins.opcode == Opcode::FcvtSLU ||
                ins.opcode == Opcode::FcvtDWU || ins.opcode == Opcode::FcvtDLU;
            const unsigned width = (ins.opcode == Opcode::FcvtSW || ins.opcode == Opcode::FcvtSWU ||
                ins.opcode == Opcode::FcvtDW || ins.opcode == Opcode::FcvtDWU) ? 32U : 64U;
            const FpResult converted = FPU::from_integer(a,
                single ? FpFormat::Binary32 : FpFormat::Binary64, unsigned_source, width,
                FPU::resolve_rounding_mode(ins.funct3, static_cast<u8>(csrs_.read(CSRFile::FRM))));
            fp_registers_[ins.rd] = converted.value;
            if (converted.flags != 0)
                csrs_.write(CSRFile::FFLAGS, csrs_.read(CSRFile::FFLAGS) | converted.flags);
            break;
        }
        case Opcode::FcvtSD: case Opcode::FcvtDS: {
            const FpResult converted = FPU::convert_format(fp_registers_[ins.rs1],
                ins.opcode == Opcode::FcvtSD ? FpFormat::Binary64 : FpFormat::Binary32,
                ins.opcode == Opcode::FcvtSD ? FpFormat::Binary32 : FpFormat::Binary64,
                FPU::resolve_rounding_mode(ins.funct3, static_cast<u8>(csrs_.read(CSRFile::FRM))));
            fp_registers_[ins.rd] = converted.value;
            if (converted.flags != 0)
                csrs_.write(CSRFile::FFLAGS, csrs_.read(CSRFile::FFLAGS) | converted.flags);
            break;
        }
        case Opcode::FmvXW: result = sext32(static_cast<u32>(fp_registers_[ins.rs1])); write_rd = true; break;
        case Opcode::FmvXD: result = fp_registers_[ins.rs1]; write_rd = true; break;
        case Opcode::FmvWX: fp_registers_[ins.rd] = FPU::box_single(static_cast<u32>(a)); break;
        case Opcode::FmvDX: fp_registers_[ins.rd] = a; break;
        case Opcode::FclassS:
            result = FPU::classify(fp_registers_[ins.rs1], FpFormat::Binary32);
            write_rd = true;
            break;
        case Opcode::FclassD:
            result = FPU::classify(fp_registers_[ins.rs1], FpFormat::Binary64);
            write_rd = true;
            break;
        case Opcode::FaddS: case Opcode::FsubS: case Opcode::FmulS: case Opcode::FdivS:
        case Opcode::FminS: case Opcode::FmaxS: case Opcode::FsgnjS: case Opcode::FsgnjnS:
        case Opcode::FsgnjxS: case Opcode::FeqS: case Opcode::FltS: case Opcode::FleS:
        case Opcode::FaddD: case Opcode::FsubD: case Opcode::FmulD: case Opcode::FdivD:
        case Opcode::FminD: case Opcode::FmaxD: case Opcode::FsgnjD: case Opcode::FsgnjnD:
        case Opcode::FsgnjxD: case Opcode::FeqD: case Opcode::FltD: case Opcode::FleD: {
            const bool single = ins.opcode == Opcode::FaddS || ins.opcode == Opcode::FsubS ||
                ins.opcode == Opcode::FmulS || ins.opcode == Opcode::FdivS ||
                ins.opcode == Opcode::FminS || ins.opcode == Opcode::FmaxS ||
                ins.opcode == Opcode::FsgnjS || ins.opcode == Opcode::FsgnjnS ||
                ins.opcode == Opcode::FsgnjxS || ins.opcode == Opcode::FeqS ||
                ins.opcode == Opcode::FltS || ins.opcode == Opcode::FleS;
            FpOperation operation = FpOperation::Add;
            switch (ins.opcode) {
            case Opcode::FsubS: case Opcode::FsubD: operation = FpOperation::Subtract; break;
            case Opcode::FmulS: case Opcode::FmulD: operation = FpOperation::Multiply; break;
            case Opcode::FdivS: case Opcode::FdivD: operation = FpOperation::Divide; break;
            case Opcode::FminS: case Opcode::FminD: operation = FpOperation::Minimum; break;
            case Opcode::FmaxS: case Opcode::FmaxD: operation = FpOperation::Maximum; break;
            case Opcode::FsgnjS: case Opcode::FsgnjD: operation = FpOperation::SignInject; break;
            case Opcode::FsgnjnS: case Opcode::FsgnjnD: operation = FpOperation::SignInjectNegate; break;
            case Opcode::FsgnjxS: case Opcode::FsgnjxD: operation = FpOperation::SignInjectXor; break;
            case Opcode::FeqS: case Opcode::FeqD: operation = FpOperation::Equal; break;
            case Opcode::FltS: case Opcode::FltD: operation = FpOperation::LessThan; break;
            case Opcode::FleS: case Opcode::FleD: operation = FpOperation::LessEqual; break;
            default: break;
            }
            const FpResult fp_result = FPU::execute_with_flags(operation,
                fp_registers_[ins.rs1], fp_registers_[ins.rs2],
                single ? FpFormat::Binary32 : FpFormat::Binary64,
                FPU::resolve_rounding_mode(ins.funct3, static_cast<u8>(csrs_.read(CSRFile::FRM))));
            result = fp_result.value;
            if (fp_result.flags != 0)
                csrs_.write(CSRFile::FFLAGS, csrs_.read(CSRFile::FFLAGS) | fp_result.flags);
            const bool compare = operation == FpOperation::Equal ||
                operation == FpOperation::LessThan || operation == FpOperation::LessEqual;
            if (compare) write_rd = true;
            else fp_registers_[ins.rd] = result;
            break;
        }
        case Opcode::Csrrw: case Opcode::Csrrs: case Opcode::Csrrc:
        case Opcode::Csrrwi: case Opcode::Csrrsi: case Opcode::Csrrci: {
            const u16 csr = static_cast<u16>(ins.raw >> 20U);
            const bool immediate = ins.opcode == Opcode::Csrrwi ||
                ins.opcode == Opcode::Csrrsi || ins.opcode == Opcode::Csrrci;
            const u64 source = immediate ? ins.rs1 : a;
            const bool vector_csr = csr == RVVUnit::VSTART || csr == RVVUnit::VXSAT ||
                csr == RVVUnit::VXRM || csr == RVVUnit::VCSR || csr == RVVUnit::VL ||
                csr == RVVUnit::VTYPE || csr == RVVUnit::VLENB;
            const u64 old_value = vector_csr ? vector_unit_.read_csr(csr) : csrs_.read(csr);
            bool write_csr = true;
            u64 new_value = source;
            if (ins.opcode == Opcode::Csrrs || ins.opcode == Opcode::Csrrsi) {
                new_value = old_value | source;
                write_csr = source != 0;
            } else if (ins.opcode == Opcode::Csrrc || ins.opcode == Opcode::Csrrci) {
                new_value = old_value & ~source;
                write_csr = source != 0;
            }
            if (write_csr) {
                if (vector_csr) vector_unit_.write_csr(csr, new_value);
                else csrs_.write(csr, new_value);
            }
            result = old_value;
            write_rd = true;
            break;
        }
        case Opcode::Mret: target = csrs_.return_from_trap(); break;
        case Opcode::Ecall:
            target = csrs_.enter_trap(
                csrs_.privilege() == PrivilegeLevel::User
                    ? TrapCause::EnvironmentCallFromUser
                    : TrapCause::EnvironmentCallFromMachine,
                pc_, 0);
            synchronous_trap = true;
            break;
        case Opcode::Atomic: {
            if (!coherent_) throw DecodeError("RV64A requires a coherent-memory attachment");
            const std::size_t width = ins.funct3 == 2 ? 4U : 8U;
            const address_t address = data_address(width);
            const u8 operation = static_cast<u8>((ins.raw >> 27U) & 0x1FU);
            if (operation == 0b00010) {
                result = coherent_->load_reserved(core_id_, address, width);
            } else if (operation == 0b00011) {
                result = coherent_->store_conditional(core_id_, address, b, width);
            } else {
                using Atomic = memory::CoherentMemory::AtomicOp;
                Atomic op = Atomic::Add;
                switch (operation) {
                case 0b00000: op = Atomic::Add; break;
                case 0b00001: op = Atomic::Swap; break;
                case 0b00100: op = Atomic::Xor; break;
                case 0b01000: op = Atomic::Or; break;
                case 0b01100: op = Atomic::And; break;
                case 0b10000: op = Atomic::Min; break;
                case 0b10100: op = Atomic::Max; break;
                case 0b11000: op = Atomic::MinUnsigned; break;
                case 0b11100: op = Atomic::MaxUnsigned; break;
                default: throw DecodeError("Unsupported RV64A operation");
                }
                result = coherent_->atomic_rmw(core_id_, address, b, width, op);
            }
            write_rd = true;
            break;
        }
        case Opcode::Vsetvli:
        case Opcode::Vsetvl: {
            const u64 avl = ins.rs1 == 0
                ? (ins.rd == 0 ? vector_unit_.vl() : std::numeric_limits<u64>::max())
                : a;
            const u16 type = ins.opcode == Opcode::Vsetvl
                ? static_cast<u16>(b) : static_cast<u16>(ins.immediate);
            result = vector_unit_.configure(avl, type);
            write_rd = true;
            break;
        }
        case Opcode::Vsetivli:
            result = vector_unit_.configure(ins.rs1, static_cast<u16>(ins.immediate));
            write_rd = true;
            break;
        case Opcode::VaddVV: case Opcode::VsubVV: case Opcode::VmulVV:
        case Opcode::VdivuVV: case Opcode::VdivVV: case Opcode::VremuVV: case Opcode::VremVV:
        case Opcode::VandVV: case Opcode::VorVV: case Opcode::VxorVV:
        case Opcode::VaddVX: case Opcode::VsubVX: case Opcode::VmulVX:
        case Opcode::VdivuVX: case Opcode::VdivVX: case Opcode::VremuVX: case Opcode::VremVX:
        case Opcode::VandVX: case Opcode::VorVX: case Opcode::VxorVX:
        case Opcode::VaddVI: case Opcode::VrsubVI: case Opcode::VandVI:
        case Opcode::VorVI: case Opcode::VxorVI:
        case Opcode::VminuVV: case Opcode::VminVV: case Opcode::VmaxuVV: case Opcode::VmaxVV:
        case Opcode::VminuVX: case Opcode::VminVX: case Opcode::VmaxuVX: case Opcode::VmaxVX:
        case Opcode::VshiftLeftVV: case Opcode::VshiftRightVV: case Opcode::VshiftRightArithmeticVV:
        case Opcode::VshiftLeftVX: case Opcode::VshiftRightVX: case Opcode::VshiftRightArithmeticVX:
        case Opcode::VshiftLeftVI: case Opcode::VshiftRightVI: case Opcode::VshiftRightArithmeticVI: {
            using Op = RVVUnit::Operation;
            Op operation = Op::Add;
            switch (ins.opcode) {
            case Opcode::VsubVV: case Opcode::VsubVX: operation = Op::Subtract; break;
            case Opcode::VmulVV: case Opcode::VmulVX: operation = Op::Multiply; break;
            case Opcode::VdivuVV: case Opcode::VdivuVX: operation = Op::DivideUnsigned; break;
            case Opcode::VdivVV: case Opcode::VdivVX: operation = Op::DivideSigned; break;
            case Opcode::VremuVV: case Opcode::VremuVX: operation = Op::RemainderUnsigned; break;
            case Opcode::VremVV: case Opcode::VremVX: operation = Op::RemainderSigned; break;
            case Opcode::VandVV: case Opcode::VandVX: case Opcode::VandVI: operation = Op::BitAnd; break;
            case Opcode::VorVV: case Opcode::VorVX: case Opcode::VorVI: operation = Op::BitOr; break;
            case Opcode::VxorVV: case Opcode::VxorVX: case Opcode::VxorVI: operation = Op::BitXor; break;
            case Opcode::VrsubVI: operation = Op::ReverseSubtract; break;
            case Opcode::VminuVV: case Opcode::VminuVX: operation = Op::MinUnsigned; break;
            case Opcode::VminVV: case Opcode::VminVX: operation = Op::MinSigned; break;
            case Opcode::VmaxuVV: case Opcode::VmaxuVX: operation = Op::MaxUnsigned; break;
            case Opcode::VmaxVV: case Opcode::VmaxVX: operation = Op::MaxSigned; break;
            case Opcode::VshiftLeftVV: case Opcode::VshiftLeftVX: case Opcode::VshiftLeftVI: operation = Op::ShiftLeft; break;
            case Opcode::VshiftRightVV: case Opcode::VshiftRightVX: case Opcode::VshiftRightVI: operation = Op::ShiftRightLogical; break;
            case Opcode::VshiftRightArithmeticVV: case Opcode::VshiftRightArithmeticVX:
            case Opcode::VshiftRightArithmeticVI: operation = Op::ShiftRightArithmetic; break;
            default: break;
            }
            const bool vx = ins.opcode == Opcode::VaddVX || ins.opcode == Opcode::VsubVX ||
                ins.opcode == Opcode::VmulVX || ins.opcode == Opcode::VdivuVX ||
                ins.opcode == Opcode::VdivVX || ins.opcode == Opcode::VremuVX ||
                ins.opcode == Opcode::VremVX || ins.opcode == Opcode::VandVX ||
                ins.opcode == Opcode::VorVX || ins.opcode == Opcode::VxorVX ||
                ins.opcode == Opcode::VminuVX || ins.opcode == Opcode::VminVX ||
                ins.opcode == Opcode::VmaxuVX || ins.opcode == Opcode::VmaxVX ||
                ins.opcode == Opcode::VshiftLeftVX || ins.opcode == Opcode::VshiftRightVX ||
                ins.opcode == Opcode::VshiftRightArithmeticVX;
            const bool vi = ins.opcode == Opcode::VaddVI || ins.opcode == Opcode::VrsubVI ||
                ins.opcode == Opcode::VandVI || ins.opcode == Opcode::VorVI ||
                ins.opcode == Opcode::VxorVI || ins.opcode == Opcode::VshiftLeftVI ||
                ins.opcode == Opcode::VshiftRightVI || ins.opcode == Opcode::VshiftRightArithmeticVI;
            if (vx) vector_unit_.execute_scalar(operation, ins.rd, ins.rs2,
                a, ((ins.raw >> 25U) & 1U) != 0);
            else if (vi) {
                i32 immediate = static_cast<i32>(ins.rs1 & 0x1FU);
                if ((immediate & 0x10) != 0) immediate |= ~0x1F;
                vector_unit_.execute_scalar(operation, ins.rd, ins.rs2,
                    static_cast<u64>(static_cast<i64>(immediate)), ((ins.raw >> 25U) & 1U) != 0);
            } else vector_unit_.execute(operation, ins.rd, ins.rs1, ins.rs2,
                ((ins.raw >> 25U) & 1U) != 0);
            break;
        }
        case Opcode::VrgatherVV: case Opcode::VrgatherVX: case Opcode::VrgatherVI:
        case Opcode::VslideUpVX: case Opcode::VslideDownVX:
        case Opcode::VslideUpVI: case Opcode::VslideDownVI:
        case Opcode::Vslide1UpVX: case Opcode::Vslide1DownVX: {
            using Permute = RVVUnit::Permutation;
            Permute operation = Permute::GatherVV;
            switch (ins.opcode) {
            case Opcode::VrgatherVX: operation = Permute::GatherVX; break;
            case Opcode::VrgatherVI: operation = Permute::GatherVI; break;
            case Opcode::VslideUpVX: operation = Permute::SlideUpVX; break;
            case Opcode::VslideDownVX: operation = Permute::SlideDownVX; break;
            case Opcode::VslideUpVI: operation = Permute::SlideUpVI; break;
            case Opcode::VslideDownVI: operation = Permute::SlideDownVI; break;
            case Opcode::Vslide1UpVX: operation = Permute::Slide1UpVX; break;
            case Opcode::Vslide1DownVX: operation = Permute::Slide1DownVX; break;
            default: break;
            }
            const bool immediate = ins.opcode == Opcode::VrgatherVI ||
                ins.opcode == Opcode::VslideUpVI || ins.opcode == Opcode::VslideDownVI;
            const u64 scalar = immediate ? static_cast<u64>(ins.rs1 & 0x1FU) : a;
            vector_unit_.execute_permute(operation, ins.rd, ins.rs2, ins.rs1, scalar,
                ((ins.raw >> 25U) & 1U) != 0);
            break;
        }
        case Opcode::VcompressVM:
            vector_unit_.execute_compress(ins.rd, ins.rs2, ins.rs1,
                ((ins.raw >> 25U) & 1U) != 0);
            break;
        case Opcode::VmsbfM: case Opcode::VmsofM: case Opcode::VmsifM: {
            using Prefix = RVVUnit::MaskPrefix;
            const Prefix operation = ins.opcode == Opcode::VmsbfM ? Prefix::BeforeFirst :
                ins.opcode == Opcode::VmsofM ? Prefix::OnlyFirst : Prefix::ThroughFirst;
            vector_unit_.execute_mask_prefix(operation, ins.rd, ins.rs2,
                ((ins.raw >> 25U) & 1U) != 0);
            break;
        }
        case Opcode::ViotaM:
            vector_unit_.execute_iota(ins.rd, ins.rs2, ((ins.raw >> 25U) & 1U) != 0);
            break;
        case Opcode::VidV:
            vector_unit_.execute_vid(ins.rd, ((ins.raw >> 25U) & 1U) != 0);
            break;
        case Opcode::VmandnotMM: case Opcode::VmandMM: case Opcode::VmorMM: case Opcode::VmxorMM:
        case Opcode::VmornotMM: case Opcode::VmnandMM: case Opcode::VmnorMM: case Opcode::VmxnorMM: {
            using MaskOperation = RVVUnit::MaskOperation;
            MaskOperation operation = MaskOperation::And;
            switch (ins.opcode) {
            case Opcode::VmandnotMM: operation = MaskOperation::AndNot; break;
            case Opcode::VmorMM: operation = MaskOperation::Or; break;
            case Opcode::VmxorMM: operation = MaskOperation::Xor; break;
            case Opcode::VmornotMM: operation = MaskOperation::OrNot; break;
            case Opcode::VmnandMM: operation = MaskOperation::Nand; break;
            case Opcode::VmnorMM: operation = MaskOperation::Nor; break;
            case Opcode::VmxnorMM: operation = MaskOperation::Xnor; break;
            default: break;
            }
            vector_unit_.execute_mask_logical(operation, ins.rd, ins.rs1, ins.rs2);
            break;
        }
        case Opcode::VcpopM: case Opcode::VfirstM:
            result = vector_unit_.count_mask(ins.rs2, ins.opcode == Opcode::VfirstM,
                ((ins.raw >> 25U) & 1U) != 0);
            write_rd = true;
            break;
        case Opcode::VredsumVS: case Opcode::VredandVS: case Opcode::VredorVS:
        case Opcode::VredxorVS: case Opcode::VredminuVS: case Opcode::VredminVS:
        case Opcode::VredmaxuVS: case Opcode::VredmaxVS: {
            using Reduction = RVVUnit::Reduction;
            Reduction operation = Reduction::Sum;
            switch (ins.opcode) {
            case Opcode::VredandVS: operation = Reduction::And; break;
            case Opcode::VredorVS: operation = Reduction::Or; break;
            case Opcode::VredxorVS: operation = Reduction::Xor; break;
            case Opcode::VredminuVS: operation = Reduction::MinUnsigned; break;
            case Opcode::VredminVS: operation = Reduction::MinSigned; break;
            case Opcode::VredmaxuVS: operation = Reduction::MaxUnsigned; break;
            case Opcode::VredmaxVS: operation = Reduction::MaxSigned; break;
            default: break;
            }
            vector_unit_.execute_reduce(operation, ins.rd, ins.rs1, ins.rs2,
                ((ins.raw >> 25U) & 1U) != 0);
            break;
        }
        case Opcode::VmseqVV: case Opcode::VmsneVV: case Opcode::VmsltuVV:
        case Opcode::VmsltVV: case Opcode::VmsleuVV: case Opcode::VmsleVV:
        case Opcode::VmsgtuVV: case Opcode::VmsgtVV:
        case Opcode::VmseqVX: case Opcode::VmsneVX: case Opcode::VmsltuVX:
        case Opcode::VmsltVX: case Opcode::VmsleuVX: case Opcode::VmsleVX:
        case Opcode::VmsgtuVX: case Opcode::VmsgtVX:
        case Opcode::VmseqVI: case Opcode::VmsneVI: case Opcode::VmsleuVI:
        case Opcode::VmsleVI: case Opcode::VmsgtuVI: case Opcode::VmsgtVI: {
            using Compare = RVVUnit::Compare;
            Compare operation = Compare::Equal;
            switch (ins.opcode) {
            case Opcode::VmsneVV: case Opcode::VmsneVX: case Opcode::VmsneVI:
                operation = Compare::NotEqual; break;
            case Opcode::VmsltuVV: case Opcode::VmsltuVX:
                operation = Compare::LessUnsigned; break;
            case Opcode::VmsltVV: case Opcode::VmsltVX:
                operation = Compare::LessSigned; break;
            case Opcode::VmsleuVV: case Opcode::VmsleuVX: case Opcode::VmsleuVI:
                operation = Compare::LessEqualUnsigned; break;
            case Opcode::VmsleVV: case Opcode::VmsleVX: case Opcode::VmsleVI:
                operation = Compare::LessEqualSigned; break;
            case Opcode::VmsgtuVV: case Opcode::VmsgtuVX: case Opcode::VmsgtuVI:
                operation = Compare::GreaterUnsigned; break;
            case Opcode::VmsgtVV: case Opcode::VmsgtVX: case Opcode::VmsgtVI:
                operation = Compare::GreaterSigned; break;
            default: break;
            }
            const bool vx = ins.opcode == Opcode::VmseqVX || ins.opcode == Opcode::VmsneVX ||
                ins.opcode == Opcode::VmsltuVX || ins.opcode == Opcode::VmsltVX ||
                ins.opcode == Opcode::VmsleuVX || ins.opcode == Opcode::VmsleVX ||
                ins.opcode == Opcode::VmsgtuVX || ins.opcode == Opcode::VmsgtVX;
            const bool vi = ins.opcode == Opcode::VmseqVI || ins.opcode == Opcode::VmsneVI ||
                ins.opcode == Opcode::VmsleuVI || ins.opcode == Opcode::VmsleVI ||
                ins.opcode == Opcode::VmsgtuVI || ins.opcode == Opcode::VmsgtVI;
            const bool unmasked = ((ins.raw >> 25U) & 1U) != 0;
            if (vx) {
                vector_unit_.execute_compare_scalar(operation, ins.rd, ins.rs2, a, unmasked);
            } else if (vi) {
                i32 immediate = static_cast<i32>(ins.rs1 & 0x1FU);
                if ((immediate & 0x10) != 0) immediate |= ~0x1F;
                vector_unit_.execute_compare_scalar(operation, ins.rd, ins.rs2,
                    static_cast<u64>(static_cast<i64>(immediate)), unmasked);
            } else {
                vector_unit_.execute_compare(operation, ins.rd, ins.rs2, ins.rs1, unmasked);
            }
            break;
        }
        case Opcode::Vle8: case Opcode::Vle16: case Opcode::Vle32: case Opcode::Vle64:
        case Opcode::Vle8Strided: case Opcode::Vle16Strided:
        case Opcode::Vle32Strided: case Opcode::Vle64Strided:
        case Opcode::Vse8: case Opcode::Vse16: case Opcode::Vse32: case Opcode::Vse64:
        case Opcode::Vse8Strided: case Opcode::Vse16Strided:
        case Opcode::Vse32Strided: case Opcode::Vse64Strided:
        case Opcode::Vle8IndexedUnordered: case Opcode::Vle16IndexedUnordered:
        case Opcode::Vle32IndexedUnordered: case Opcode::Vle64IndexedUnordered:
        case Opcode::Vle8IndexedOrdered: case Opcode::Vle16IndexedOrdered:
        case Opcode::Vle32IndexedOrdered: case Opcode::Vle64IndexedOrdered:
        case Opcode::Vse8IndexedUnordered: case Opcode::Vse16IndexedUnordered:
        case Opcode::Vse32IndexedUnordered: case Opcode::Vse64IndexedUnordered:
        case Opcode::Vse8IndexedOrdered: case Opcode::Vse16IndexedOrdered:
        case Opcode::Vse32IndexedOrdered: case Opcode::Vse64IndexedOrdered:
        case Opcode::VleMask: case Opcode::VseMask: case Opcode::VleWhole: case Opcode::VseWhole:
        case Opcode::Vle8FF: case Opcode::Vle16FF: case Opcode::Vle32FF: case Opcode::Vle64FF: {
            const bool store = is_vector_store_opcode(ins.opcode);
            const bool indexed = is_vector_indexed_load(ins.opcode) || is_vector_indexed_store(ins.opcode);
            const bool whole = ins.opcode == Opcode::VleWhole || ins.opcode == Opcode::VseWhole;
            const bool mask_memory = ins.opcode == Opcode::VleMask || ins.opcode == Opcode::VseMask;
            const bool fault_first = ins.opcode == Opcode::Vle8FF || ins.opcode == Opcode::Vle16FF ||
                ins.opcode == Opcode::Vle32FF || ins.opcode == Opcode::Vle64FF;
            const bool strided = !indexed && (ins.opcode == Opcode::Vle8Strided ||
                ins.opcode == Opcode::Vle16Strided || ins.opcode == Opcode::Vle32Strided ||
                ins.opcode == Opcode::Vle64Strided || ins.opcode == Opcode::Vse8Strided ||
                ins.opcode == Opcode::Vse16Strided || ins.opcode == Opcode::Vse32Strided ||
                ins.opcode == Opcode::Vse64Strided);
            const std::size_t encoded_width = ins.funct3 == 0U ? 1U :
                ins.funct3 == 5U ? 2U : ins.funct3 == 6U ? 4U : 8U;
            const std::size_t data_width = indexed ? vector_unit_.element_bytes() : encoded_width;
            const i64 stride = strided ? std::bit_cast<i64>(b) : static_cast<i64>(data_width);
            if (whole || mask_memory) {
                if (mask_memory) {
                    if (!store) vector_unit_.load_mask(ins.rd, a,
                        [this, &fault_address](address_t address) -> u8 {
                            fault_address = address;
                            return coherent_ ? coherent_->read8(core_id_, address) : memory_.read8(address);
                        });
                    else vector_unit_.store_mask(ins.rd, a,
                        [this, &fault_address](address_t address, u8 value) {
                            fault_address = address;
                            if (coherent_) coherent_->write8(core_id_, address, value);
                            else memory_.write8(address, value);
                        });
                } else {
                    const std::size_t nregs = static_cast<std::size_t>(bits(ins.raw, 31, 29)) + 1U;
                    if (!store) vector_unit_.load_whole_registers(ins.rd, a, nregs, encoded_width,
                        [this, &fault_address](address_t address, std::size_t width) -> u64 {
                            fault_address = address;
                            if (width == 1U) return coherent_ ? coherent_->read8(core_id_, address) : memory_.read8(address);
                            if (width == 2U) return coherent_ ? coherent_->read16(core_id_, address) : memory_.read16(address);
                            if (width == 4U) return coherent_ ? coherent_->read32(core_id_, address) : memory_.read32(address);
                            return coherent_ ? coherent_->read64(core_id_, address) : memory_.read64(address);
                        });
                    else vector_unit_.store_whole_registers(ins.rd, a, nregs, encoded_width,
                        [this, &fault_address](address_t address, u64 value, std::size_t width) {
                            fault_address = address;
                            if (width == 1U) {
                                if (coherent_) coherent_->write8(core_id_, address, static_cast<u8>(value));
                                else memory_.write8(address, static_cast<u8>(value));
                            } else if (width == 2U) {
                                if (coherent_) coherent_->write16(core_id_, address, static_cast<u16>(value));
                                else memory_.write16(address, static_cast<u16>(value));
                            } else if (width == 4U) {
                                if (coherent_) coherent_->write32(core_id_, address, static_cast<u32>(value));
                                else memory_.write32(address, static_cast<u32>(value));
                            } else {
                                if (coherent_) coherent_->write64(core_id_, address, value);
                                else memory_.write64(address, value);
                            }
                        });
                }
                break;
            }
            fault_address = a;
            auto read_element = [this, &fault_address](address_t address, std::size_t element_width) -> u64 {
                fault_address = address;
                if (element_width == 1U) return coherent_ ? coherent_->read8(core_id_, address) : memory_.read8(address);
                if (element_width == 2U) return coherent_ ? coherent_->read16(core_id_, address) : memory_.read16(address);
                if (element_width == 4U) return coherent_ ? coherent_->read32(core_id_, address) : memory_.read32(address);
                return coherent_ ? coherent_->read64(core_id_, address) : memory_.read64(address);
            };
            auto write_element = [this, &fault_address](address_t address, u64 value, std::size_t element_width) {
                fault_address = address;
                if (element_width == 1U) {
                    if (coherent_) coherent_->write8(core_id_, address, static_cast<u8>(value));
                    else memory_.write8(address, static_cast<u8>(value));
                } else if (element_width == 2U) {
                    if (coherent_) coherent_->write16(core_id_, address, static_cast<u16>(value));
                    else memory_.write16(address, static_cast<u16>(value));
                } else if (element_width == 4U) {
                    if (coherent_) coherent_->write32(core_id_, address, static_cast<u32>(value));
                    else memory_.write32(address, static_cast<u32>(value));
                } else {
                    if (coherent_) coherent_->write64(core_id_, address, value);
                    else memory_.write64(address, value);
                }
            };
            const bool unmasked = ((ins.raw >> 25U) & 1U) != 0;
            if (indexed) {
                if (!store) vector_unit_.load_indexed(ins.rd, a, ins.rs2, encoded_width, read_element, unmasked);
                else vector_unit_.store_indexed(ins.rd, a, ins.rs2, encoded_width, write_element, unmasked);
            } else if (fault_first) {
                vector_unit_.load_fault_only_first(ins.rd, a, data_width, read_element, unmasked);
            } else if (!store) {
                vector_unit_.load_elements(ins.rd, a, stride, data_width, read_element, unmasked);
            } else {
                vector_unit_.store_elements(ins.rd, a, stride, data_width, write_element, unmasked);
            }
            break;
        }
        case Opcode::Fence: break;
        case Opcode::Ebreak: halted_ = true; break;
        case Opcode::Invalid: throw DecodeError("Invalid instruction");
        }

        fault_address = target;
        if ((target & 1U) != 0)
            throw MemoryError(ErrorCode::MemoryAlignmentError,
                "Control transfer target is not halfword aligned");

        if (write_rd) registers_.write(ins.rd, result);
        pc_ = target;
        if (!synchronous_trap) ++instructions_executed_;
        csrs_.set_counters(instructions_executed_, instructions_executed_);
    } catch (const Error& error) {
        TrapCause cause = TrapCause::IllegalInstruction;
        u64 trap_value = raw;
        switch (error.code()) {
        case ErrorCode::InvalidInstruction:
        case ErrorCode::IllegalOperation:
            cause = TrapCause::IllegalInstruction;
            break;
        case ErrorCode::MemoryAlignmentError:
            if (active_opcode == Opcode::Lb || active_opcode == Opcode::Lh ||
                active_opcode == Opcode::Lw || active_opcode == Opcode::Ld ||
                active_opcode == Opcode::Lbu || active_opcode == Opcode::Lhu ||
                active_opcode == Opcode::Lwu || active_opcode == Opcode::Flw || active_opcode == Opcode::Fld ||
                is_vector_load_opcode(active_opcode))
                cause = TrapCause::LoadAddressMisaligned;
            else if (active_opcode == Opcode::Sb || active_opcode == Opcode::Sh ||
                     active_opcode == Opcode::Sw || active_opcode == Opcode::Sd || active_opcode == Opcode::Fsw ||
                     active_opcode == Opcode::Fsd || is_vector_store_opcode(active_opcode))
                cause = TrapCause::StoreAddressMisaligned;
            else
                cause = TrapCause::InstructionAddressMisaligned;
            trap_value = fault_address;
            break;
        case ErrorCode::OutOfBounds:
        case ErrorCode::MemoryAccessViolation:
            if (active_opcode == Opcode::Lb || active_opcode == Opcode::Lh ||
                active_opcode == Opcode::Lw || active_opcode == Opcode::Ld ||
                active_opcode == Opcode::Lbu || active_opcode == Opcode::Lhu ||
                active_opcode == Opcode::Lwu || active_opcode == Opcode::Flw || active_opcode == Opcode::Fld ||
                is_vector_load_opcode(active_opcode))
                cause = TrapCause::LoadAccessFault;
            else if (active_opcode == Opcode::Sb || active_opcode == Opcode::Sh ||
                     active_opcode == Opcode::Sw || active_opcode == Opcode::Sd || active_opcode == Opcode::Fsw ||
                     active_opcode == Opcode::Fsd || is_vector_store_opcode(active_opcode))
                cause = TrapCause::StoreAccessFault;
            else
                cause = TrapCause::InstructionAccessFault;
            trap_value = fault_address;
            break;
        default:
            throw;
        }
        pc_ = csrs_.enter_trap(cause, fault_pc, trap_value);
    }
}

void CPU::run(cycle_t max_instructions) {
    cycle_t executed = 0;
    while (!halted_ && (max_instructions == 0 || executed < max_instructions)) {
        step();
        ++executed;
    }
}

} // namespace rvlabs::cpu
