#include "rvlabs/cpu/ooo.hpp"
#include "rvlabs/cpu/decoder.hpp"
#include "rvlabs/cpu/rv64c.hpp"
#include "rvlabs/cpu/fpu.hpp"
#include "rvlabs/common/errors.hpp"

#include <algorithm>
#include <bit>
#include <cstdint>
#include <limits>
#include <iterator>
#include <stdexcept>
#include <utility>

namespace rvlabs::cpu {

namespace {
std::vector<OoInstruction> decode_rv64_stream(const std::vector<u32>& words,
    const std::vector<u32>& original, const std::vector<u64>& pcs,
    const std::vector<u8>& lengths, bool compressed_mode) {
    Decoder decoder;
    std::vector<OoInstruction> decoded;
    decoded.reserve(words.size());
    for (std::size_t pc = 0; pc < words.size(); ++pc) {
        if (words[pc] == 0x0000100FU) {
            OoInstruction fence_i{};
            fence_i.opcode = OoOpcode::Fence;
            fence_i.raw = original[pc];
            fence_i.pc = pcs[pc]; fence_i.instruction_length = lengths[pc];
            fence_i.has_pc = true; fence_i.compressed_mode = compressed_mode;
            decoded.push_back(fence_i); // No modeled I-cache: serializing no-op.
            continue;
        }
        const Instruction ins = decoder.decode(words[pc]);
        OoInstruction out{};
        out.raw = original[pc];
        out.pc = pcs[pc]; out.instruction_length = lengths[pc];
        out.has_pc = true; out.compressed_mode = compressed_mode;
        if (!ins.valid()) {
            out.opcode = OoOpcode::Illegal;
            decoded.push_back(out);
            continue;
        }
        out.rd = ins.rd;
        out.rs1 = ins.rs1;
        out.rs2 = ins.rs2;
        out.immediate = ins.immediate;
        switch (ins.opcode) {
        case Opcode::Jal: {
            const i64 target_bytes = static_cast<i64>(pcs[pc]) + ins.immediate;
            out.opcode = ins.rd == 0 ? OoOpcode::Jump : OoOpcode::JumpAndLink;
            out.immediate = target_bytes;
            out.branch_target_bytes = true;
            out.link_value = pcs[pc] + lengths[pc];
            break;
        }
        case Opcode::Jalr:
            out.opcode = ins.rd == 0 ? OoOpcode::JumpRegister : OoOpcode::JumpRegisterAndLink;
            out.link_value = pcs[pc] + lengths[pc];
            break;
        case Opcode::Lui:
            out.opcode = OoOpcode::LoadUpperImmediate;
            break;
        case Opcode::Auipc:
            out.opcode = OoOpcode::AddUpperImmediate;
            out.immediate = static_cast<i64>(
                pcs[pc] + static_cast<u64>(ins.immediate));
            break;
        case Opcode::Addi: out.opcode = OoOpcode::AddImmediate; break;
        case Opcode::Andi: out.opcode = OoOpcode::AndImmediate; break;
        case Opcode::Ori: out.opcode = OoOpcode::OrImmediate; break;
        case Opcode::Xori: out.opcode = OoOpcode::XorImmediate; break;
        case Opcode::Slli: out.opcode = OoOpcode::ShiftLeftImmediate; break;
        case Opcode::Srli: out.opcode = OoOpcode::ShiftRightLogicalImmediate; break;
        case Opcode::Srai: out.opcode = OoOpcode::ShiftRightArithmeticImmediate; break;
        case Opcode::Slti: out.opcode = OoOpcode::SetLessThanImmediate; break;
        case Opcode::Sltiu: out.opcode = OoOpcode::SetLessThanUnsignedImmediate; break;
        case Opcode::And: out.opcode = OoOpcode::And; break;
        case Opcode::Or: out.opcode = OoOpcode::Or; break;
        case Opcode::Xor: out.opcode = OoOpcode::Xor; break;
        case Opcode::Sll: out.opcode = OoOpcode::ShiftLeft; break;
        case Opcode::Srl: out.opcode = OoOpcode::ShiftRightLogical; break;
        case Opcode::Sra: out.opcode = OoOpcode::ShiftRightArithmetic; break;
        case Opcode::Slt: out.opcode = OoOpcode::SetLessThan; break;
        case Opcode::Sltu: out.opcode = OoOpcode::SetLessThanUnsigned; break;
        case Opcode::Add:
            out.opcode = OoOpcode::Add;
            break;
        case Opcode::Sub:
            out.opcode = OoOpcode::Sub;
            break;
        case Opcode::Mul: out.opcode = OoOpcode::Mul; break;
        case Opcode::Mulh: out.opcode = OoOpcode::MulHigh; break;
        case Opcode::Mulhsu: out.opcode = OoOpcode::MulHighSignedUnsigned; break;
        case Opcode::Mulhu: out.opcode = OoOpcode::MulHighUnsigned; break;
        case Opcode::Div: out.opcode = OoOpcode::Div; break;
        case Opcode::Divu: out.opcode = OoOpcode::DivUnsigned; break;
        case Opcode::Rem: out.opcode = OoOpcode::Remainder; break;
        case Opcode::Remu: out.opcode = OoOpcode::RemainderUnsigned; break;
        case Opcode::Addw: out.opcode = OoOpcode::AddWord; break;
        case Opcode::Subw: out.opcode = OoOpcode::SubWord; break;
        case Opcode::Mulw: out.opcode = OoOpcode::MultiplyWord; break;
        case Opcode::Divw: out.opcode = OoOpcode::DivideWord; break;
        case Opcode::Divuw: out.opcode = OoOpcode::DivideWordUnsigned; break;
        case Opcode::Remw: out.opcode = OoOpcode::RemainderWord; break;
        case Opcode::Remuw: out.opcode = OoOpcode::RemainderWordUnsigned; break;
        case Opcode::Sllw: out.opcode = OoOpcode::ShiftLeftWord; break;
        case Opcode::Srlw: out.opcode = OoOpcode::ShiftRightLogicalWord; break;
        case Opcode::Sraw: out.opcode = OoOpcode::ShiftRightArithmeticWord; break;
        case Opcode::Addiw: out.opcode = OoOpcode::AddImmediateWord; break;
        case Opcode::Slliw: out.opcode = OoOpcode::ShiftLeftImmediateWord; break;
        case Opcode::Srliw: out.opcode = OoOpcode::ShiftRightLogicalImmediateWord; break;
        case Opcode::Sraiw: out.opcode = OoOpcode::ShiftRightArithmeticImmediateWord; break;
        case Opcode::Beq: case Opcode::Bne: case Opcode::Blt: case Opcode::Bge:
        case Opcode::Bltu: case Opcode::Bgeu: {
            const i64 target_bytes = static_cast<i64>(pcs[pc]) + ins.immediate;
            switch (ins.opcode) {
            case Opcode::Beq: out.opcode = OoOpcode::BranchEqual; break;
            case Opcode::Bne: out.opcode = OoOpcode::BranchNotEqual; break;
            case Opcode::Blt: out.opcode = OoOpcode::BranchLessThan; break;
            case Opcode::Bge: out.opcode = OoOpcode::BranchGreaterEqual; break;
            case Opcode::Bltu: out.opcode = OoOpcode::BranchLessThanUnsigned; break;
            case Opcode::Bgeu: out.opcode = OoOpcode::BranchGreaterEqualUnsigned; break;
            default: break;
            }
            out.immediate = target_bytes;
            out.branch_target_bytes = true;
            break;
        }
        case Opcode::Flw: case Opcode::Fld:
            out.opcode = OoOpcode::FpLoad;
            out.memory_width = ins.opcode == Opcode::Flw ? 4U : 8U;
            out.unsigned_load = true;
            out.fp_destination = true;
            break;
        case Opcode::Fsw: case Opcode::Fsd:
            out.opcode = OoOpcode::FpStore;
            out.memory_width = ins.opcode == Opcode::Fsw ? 4U : 8U;
            out.fp_source2 = true;
            break;
        case Opcode::FaddS: case Opcode::FsubS: case Opcode::FmulS: case Opcode::FdivS:
        case Opcode::FminS: case Opcode::FmaxS: case Opcode::FsgnjS: case Opcode::FsgnjnS:
        case Opcode::FsgnjxS: case Opcode::FaddD: case Opcode::FsubD: case Opcode::FmulD:
        case Opcode::FdivD: case Opcode::FminD: case Opcode::FmaxD: case Opcode::FsgnjD:
        case Opcode::FsgnjnD: case Opcode::FsgnjxD: {
            out.opcode = OoOpcode::FpArithmetic;
            out.fp_source1 = out.fp_source2 = out.fp_destination = true;
            const bool single = ins.opcode == Opcode::FaddS || ins.opcode == Opcode::FsubS ||
                ins.opcode == Opcode::FmulS || ins.opcode == Opcode::FdivS ||
                ins.opcode == Opcode::FminS || ins.opcode == Opcode::FmaxS ||
                ins.opcode == Opcode::FsgnjS || ins.opcode == Opcode::FsgnjnS || ins.opcode == Opcode::FsgnjxS;
            out.memory_width = single ? 4U : 8U;
            switch (ins.opcode) {
            case Opcode::FsubS: case Opcode::FsubD: out.immediate = static_cast<i64>(FpOperation::Subtract); break;
            case Opcode::FmulS: case Opcode::FmulD: out.immediate = static_cast<i64>(FpOperation::Multiply); break;
            case Opcode::FdivS: case Opcode::FdivD: out.immediate = static_cast<i64>(FpOperation::Divide); break;
            case Opcode::FminS: case Opcode::FminD: out.immediate = static_cast<i64>(FpOperation::Minimum); break;
            case Opcode::FmaxS: case Opcode::FmaxD: out.immediate = static_cast<i64>(FpOperation::Maximum); break;
            case Opcode::FsgnjS: case Opcode::FsgnjD: out.immediate = static_cast<i64>(FpOperation::SignInject); break;
            case Opcode::FsgnjnS: case Opcode::FsgnjnD: out.immediate = static_cast<i64>(FpOperation::SignInjectNegate); break;
            case Opcode::FsgnjxS: case Opcode::FsgnjxD: out.immediate = static_cast<i64>(FpOperation::SignInjectXor); break;
            default: out.immediate = static_cast<i64>(FpOperation::Add); break;
            }
            break;
        }
        case Opcode::FeqS: case Opcode::FltS: case Opcode::FleS:
        case Opcode::FeqD: case Opcode::FltD: case Opcode::FleD:
            out.opcode = OoOpcode::FpArithmetic;
            out.fp_source1 = out.fp_source2 = true; // Result is an integer register.
            out.memory_width = (ins.opcode == Opcode::FeqS || ins.opcode == Opcode::FltS || ins.opcode == Opcode::FleS) ? 4U : 8U;
            out.immediate = static_cast<i64>(ins.opcode == Opcode::FeqS || ins.opcode == Opcode::FeqD ? FpOperation::Equal :
                ins.opcode == Opcode::FltS || ins.opcode == Opcode::FltD ? FpOperation::LessThan : FpOperation::LessEqual);
            break;
        case Opcode::Csrrw: out.opcode = OoOpcode::CsrReadWrite; break;
        case Opcode::Csrrs: out.opcode = OoOpcode::CsrReadSet; break;
        case Opcode::Csrrc: out.opcode = OoOpcode::CsrReadClear; break;
        case Opcode::Csrrwi: out.opcode = OoOpcode::CsrReadWriteImmediate; out.csr_immediate = true; break;
        case Opcode::Csrrsi: out.opcode = OoOpcode::CsrReadSetImmediate; out.csr_immediate = true; break;
        case Opcode::Csrrci: out.opcode = OoOpcode::CsrReadClearImmediate; out.csr_immediate = true; break;
        case Opcode::Ecall: out.opcode = OoOpcode::Ecall; break;
        case Opcode::Mret: out.opcode = OoOpcode::Mret; break;
        case Opcode::Ebreak:
            out.opcode = OoOpcode::Halt;
            break;
        case Opcode::Lb: case Opcode::Lh: case Opcode::Lw: case Opcode::Ld:
        case Opcode::Lbu: case Opcode::Lhu: case Opcode::Lwu:
            out.opcode = OoOpcode::Load;
            out.memory_width = ins.opcode == Opcode::Lb || ins.opcode == Opcode::Lbu ? 1 :
                ins.opcode == Opcode::Lh || ins.opcode == Opcode::Lhu ? 2 :
                ins.opcode == Opcode::Ld ? 8 : 4;
            out.unsigned_load = ins.opcode == Opcode::Lbu || ins.opcode == Opcode::Lhu || ins.opcode == Opcode::Lwu;
            break;
        case Opcode::Sb: case Opcode::Sh: case Opcode::Sw: case Opcode::Sd:
            out.opcode = OoOpcode::Store;
            out.memory_width = ins.opcode == Opcode::Sb ? 1 : ins.opcode == Opcode::Sh ? 2 :
                ins.opcode == Opcode::Sw ? 4 : 8;
            break;
        case Opcode::Atomic:
            out.opcode = OoOpcode::Atomic;
            out.immediate = static_cast<i64>((ins.raw >> 27U) & 0x1FU);
            out.memory_width = ins.funct3 == 2 ? 4 : 8;
            break;
        case Opcode::Fence:
            out.opcode = OoOpcode::Fence;
            out.rd = 0;
            out.rs1 = 0;
            out.rs2 = 0;
            break;
        default:
            out.opcode = OoOpcode::Illegal;
            break;
        }
        decoded.push_back(out);
    }
    return decoded;
}

} // namespace

std::vector<OoInstruction> OoOCore::decode_rv64(const std::vector<u32>& program) {
    std::vector<u64> pcs(program.size());
    std::vector<u8> lengths(program.size(), 4);
    for (std::size_t i = 0; i < program.size(); ++i) pcs[i] = static_cast<u64>(i) * 4U;
    return decode_rv64_stream(program, program, pcs, lengths, false);
}

std::vector<OoInstruction> OoOCore::decode_rv64c(const std::vector<u8>& image) {
    std::vector<u32> words, original;
    std::vector<u64> pcs;
    std::vector<u8> lengths;
    for (std::size_t offset = 0; offset < image.size();) {
        const u64 pc = static_cast<u64>(offset);
        if (offset + 1U >= image.size()) {
            pcs.push_back(pc); lengths.push_back(2); original.push_back(image[offset]);
            words.push_back(0xFFFFFFFFU); offset += 1U; continue;
        }
        const u16 half = static_cast<u16>(image[offset]) |
            (static_cast<u16>(image[offset + 1U]) << 8U);
        pcs.push_back(pc);
        if (RV64CDecompressor::is_32bit_prefix(half)) {
            if (offset + 3U >= image.size()) {
                lengths.push_back(2); original.push_back(half); words.push_back(0xFFFFFFFFU);
                offset += 2U; continue;
            }
            const u32 raw = static_cast<u32>(half) |
                (static_cast<u32>(image[offset + 2U]) << 16U) |
                (static_cast<u32>(image[offset + 3U]) << 24U);
            lengths.push_back(4); original.push_back(raw); words.push_back(raw); offset += 4U;
        } else if ((half & 0x1FU) == 0x1FU) {
            u8 length = 6U;
            if ((half & 0x3FU) == 0x1FU) length = 6U;
            else if ((half & 0x7FU) == 0x3FU) length = 8U;
            else if ((half & 0x7FU) == 0x7FU) {
                if (offset + 3U < image.size()) {
                    const u16 second = static_cast<u16>(image[offset + 2U]) |
                        (static_cast<u16>(image[offset + 3U]) << 8U);
                    length = static_cast<u8>(10U + (((second >> 12U) & 7U) * 2U));
                } else length = 10U;
            }
            u32 low_word = half;
            if (offset + 3U < image.size())
                low_word |= (static_cast<u32>(image[offset + 2U]) << 16U) |
                    (static_cast<u32>(image[offset + 3U]) << 24U);
            lengths.push_back(length); original.push_back(low_word);
            words.push_back(0xFFFFFFFFU);
            offset = std::min(image.size(), offset + static_cast<std::size_t>(length));
        } else {
            const auto expanded = RV64CDecompressor::decompress(half);
            lengths.push_back(2); original.push_back(half);
            words.push_back(expanded.value_or(0xFFFFFFFFU)); offset += 2U;
        }
    }
    return decode_rv64_stream(words, original, pcs, lengths, true);
}

OoOCore::OoOCore(std::vector<OoInstruction> program, OoOConfig config)
    : program_(std::move(program)), config_(config) {
    if (std::any_of(program_.begin(), program_.end(), [](const OoInstruction& ins) {
        return ins.opcode == OoOpcode::Load || ins.opcode == OoOpcode::Store ||
            ins.opcode == OoOpcode::FpLoad || ins.opcode == OoOpcode::FpStore;
    })) throw Error(ErrorCode::InvalidConfiguration, "Memory instructions require the OoO memory constructor");
    if (config_.physical_registers <= architectural_registers ||
        config_.reorder_buffer_entries == 0 ||
        config_.reservation_station_entries == 0 ||
        config_.dispatch_width == 0 || config_.issue_width == 0 ||
        config_.commit_width == 0 || config_.multiply_latency == 0 ||
        config_.divide_latency == 0) {
        throw Error(ErrorCode::InvalidConfiguration, "Invalid out-of-order core configuration");
    }
    reset();
}

OoOCore::OoOCore(std::vector<OoInstruction> program, memory::Memory& memory, OoOConfig config)
    : program_(std::move(program)), config_(config), memory_(&memory) {
    if (config_.physical_registers <= architectural_registers ||
        config_.reorder_buffer_entries == 0 || config_.reservation_station_entries == 0 ||
        config_.dispatch_width == 0 || config_.issue_width == 0 || config_.commit_width == 0 ||
        config_.multiply_latency == 0 || config_.divide_latency == 0)
        throw Error(ErrorCode::InvalidConfiguration, "Invalid out-of-order core configuration");
    for (const auto& instruction : program_) {
        if ((instruction.opcode == OoOpcode::Load || instruction.opcode == OoOpcode::Store ||
             instruction.opcode == OoOpcode::FpLoad || instruction.opcode == OoOpcode::FpStore) &&
            instruction.memory_width != 1 && instruction.memory_width != 2 &&
            instruction.memory_width != 4 && instruction.memory_width != 8)
            throw Error(ErrorCode::InvalidConfiguration, "Invalid OoO memory access width");
        if ((instruction.opcode == OoOpcode::FpLoad || instruction.opcode == OoOpcode::FpStore) &&
            instruction.memory_width != 4 && instruction.memory_width != 8)
            throw Error(ErrorCode::InvalidConfiguration, "Floating-point memory width must be 4 or 8 bytes");
        if (instruction.opcode == OoOpcode::Atomic)
            throw Error(ErrorCode::InvalidConfiguration,
                "OoO RV64A instructions require the coherent-memory constructor");
    }
    reset();
}

OoOCore::OoOCore(std::vector<OoInstruction> program, memory::Memory& memory,
                 memory::CoherentMemory& coherent, std::size_t core_id, OoOConfig config)
    : program_(std::move(program)), config_(config), memory_(&memory),
      coherent_(&coherent), core_id_(core_id) {
    if (core_id_ >= coherent_->core_count())
        throw Error(ErrorCode::InvalidConfiguration, "OoO coherent-memory core index is out of range");
    if (config_.physical_registers <= architectural_registers ||
        config_.reorder_buffer_entries == 0 || config_.reservation_station_entries == 0 ||
        config_.dispatch_width == 0 || config_.issue_width == 0 || config_.commit_width == 0 ||
        config_.multiply_latency == 0 || config_.divide_latency == 0)
        throw Error(ErrorCode::InvalidConfiguration, "Invalid out-of-order core configuration");
    for (const auto& instruction : program_) {
        if ((instruction.opcode == OoOpcode::Load || instruction.opcode == OoOpcode::Store ||
             instruction.opcode == OoOpcode::FpLoad || instruction.opcode == OoOpcode::FpStore) &&
            instruction.memory_width != 1 && instruction.memory_width != 2 &&
            instruction.memory_width != 4 && instruction.memory_width != 8)
            throw Error(ErrorCode::InvalidConfiguration, "Invalid OoO memory access width");
        if ((instruction.opcode == OoOpcode::FpLoad || instruction.opcode == OoOpcode::FpStore) &&
            instruction.memory_width != 4 && instruction.memory_width != 8)
            throw Error(ErrorCode::InvalidConfiguration, "Floating-point memory width must be 4 or 8 bytes");
        if (instruction.opcode == OoOpcode::Atomic &&
            instruction.memory_width != 4 && instruction.memory_width != 8)
            throw Error(ErrorCode::InvalidConfiguration, "Invalid OoO atomic access width");
    }
    reset();
}

void OoOCore::reset() {
    rename_map_.fill(0);
    physical_.assign(config_.physical_registers, {});
    free_physical_.clear();
    retired_physical_.clear();
    fp_rename_map_.fill(0);
    fp_physical_.assign(config_.physical_registers, {});
    free_fp_physical_.clear();
    retired_fp_physical_.clear();
    rob_.clear();
    stations_.clear();
    executing_.clear();
    load_store_queue_.clear();
    architectural_.fill(0);
    architectural_fp_.fill(0);
    pc_ = 0;
    architectural_pc_ = 0;
    next_sequence_ = 0;
    halt_dispatched_ = false;
    halted_ = false;
    recovery_pending_ = false;
    recovery_sequence_ = 0;
    recovery_target_ = 0;
    stats_ = {};
    trap_ = {};
    csrs_.reset();
    instruction_pcs_.clear();
    instruction_lengths_.clear();
    instruction_pcs_.reserve(program_.size());
    instruction_lengths_.reserve(program_.size());
    instruction_alignment_ = 4;
    for (std::size_t i = 0; i < program_.size(); ++i) {
        const auto& instruction = program_[i];
        const u64 address = instruction.has_pc ? instruction.pc : static_cast<u64>(i) * 4U;
        const u8 length = instruction.has_pc ? instruction.instruction_length : 4U;
        if (length < 2U || (length & 1U) != 0)
            throw Error(ErrorCode::InvalidConfiguration, "OoO instruction length must be an even number of bytes");
        if (!instruction_pcs_.empty() && address <= instruction_pcs_.back())
            throw Error(ErrorCode::InvalidConfiguration, "OoO instruction addresses must be strictly increasing");
        instruction_pcs_.push_back(address);
        instruction_lengths_.push_back(length);
        if (instruction.compressed_mode) instruction_alignment_ = 2;
    }

    // Physical register zero is the immutable architectural x0.
    physical_[0] = {0, true};
    for (std::size_t i = 1; i < architectural_registers; ++i) {
        rename_map_[i] = i;
        physical_[i] = {0, true};
    }
    for (std::size_t i = architectural_registers; i < physical_.size(); ++i)
        free_physical_.push_back(i);
    for (std::size_t i = 0; i < architectural_registers; ++i) {
        fp_rename_map_[i] = i;
        fp_physical_[i] = {architectural_fp_[i], true};
    }
    for (std::size_t i = architectural_registers; i < fp_physical_.size(); ++i)
        free_fp_physical_.push_back(i);
}

bool OoOCore::drained() const noexcept {
    return pc_ >= program_.size() && rob_.empty() && stations_.empty() &&
        executing_.empty() && load_store_queue_.empty();
}

u64 OoOCore::read_register(u8 index) const {
    if (index >= architectural_registers)
        throw std::out_of_range("Architectural register index out of range");
    return index == 0 ? 0 : architectural_[index];
}

u64 OoOCore::read_fp_register(u8 index) const {
    if (index >= architectural_registers)
        throw std::out_of_range("Floating-point register index out of range");
    return architectural_fp_[index];
}

void OoOCore::write_fp_register(u8 index, u64 value) {
    if (index >= architectural_registers)
        throw std::out_of_range("Floating-point register index out of range");
    architectural_fp_[index] = value;
    const auto physical = fp_rename_map_[index];
    fp_physical_[physical].value = value;
    fp_physical_[physical].ready = true;
}

cycle_t OoOCore::latency(OoOpcode opcode, i64 immediate) const noexcept {
    if (opcode == OoOpcode::Mul || opcode == OoOpcode::MulHigh ||
        opcode == OoOpcode::MulHighSignedUnsigned || opcode == OoOpcode::MulHighUnsigned ||
        opcode == OoOpcode::MultiplyWord) return config_.multiply_latency;
    if (opcode == OoOpcode::FpArithmetic && immediate == static_cast<i64>(FpOperation::Multiply))
        return config_.multiply_latency;
    if (opcode == OoOpcode::FpArithmetic && immediate == static_cast<i64>(FpOperation::Divide))
        return config_.divide_latency;
    if (opcode == OoOpcode::Div || opcode == OoOpcode::DivUnsigned ||
        opcode == OoOpcode::Remainder || opcode == OoOpcode::RemainderUnsigned ||
        opcode == OoOpcode::DivideWord || opcode == OoOpcode::DivideWordUnsigned ||
        opcode == OoOpcode::RemainderWord || opcode == OoOpcode::RemainderWordUnsigned)
        return config_.divide_latency;
    return 1;
}

bool OoOCore::can_dispatch(const OoInstruction& instruction) const noexcept {
    if (rob_.size() >= config_.reorder_buffer_entries ||
        stations_.size() >= config_.reservation_station_entries)
        return false;
    const bool writes_fp = instruction.fp_destination;
    const bool writes_rd = !writes_fp && instruction.rd != 0 &&
        instruction.opcode != OoOpcode::Halt && instruction.opcode != OoOpcode::Store &&
        instruction.opcode != OoOpcode::FpStore && instruction.opcode != OoOpcode::Fence &&
        instruction.opcode != OoOpcode::Ecall && instruction.opcode != OoOpcode::Mret &&
        instruction.opcode != OoOpcode::Illegal;
    return (!writes_rd || !free_physical_.empty()) &&
        (!writes_fp || !free_fp_physical_.empty());
}

void OoOCore::dispatch() {
    std::size_t count = 0;
    while (pc_ < program_.size() && count < config_.dispatch_width &&
           !halt_dispatched_) {
        const auto& instruction = program_[pc_];
        if (!can_dispatch(instruction)) {
            if (rob_.size() >= config_.reorder_buffer_entries) ++stats_.rob_stalls;
            else if (stations_.size() >= config_.reservation_station_entries)
                ++stats_.reservation_stalls;
            else ++stats_.rename_stalls;
            break;
        }

        ReorderEntry reorder{};
        reorder.sequence = next_sequence_++;
        reorder.pc = instruction_pcs_[pc_];
        reorder.next_pc = instruction_pcs_[pc_] + instruction_lengths_[pc_];
        reorder.halt = instruction.opcode == OoOpcode::Halt;
        reorder.complete = reorder.halt;
        ReservationEntry station{};
        station.rob_index = reorder.sequence;
        station.opcode = instruction.opcode;
        station.immediate = instruction.immediate;
        station.memory_width = instruction.memory_width;
        station.link_value = instruction.link_value;
        station.branch_target_bytes = instruction.branch_target_bytes;
        station.source1_fp = instruction.fp_source1;
        station.source2_fp = instruction.fp_source2;
        station.destination_fp = instruction.fp_destination;
        reorder.store = instruction.opcode == OoOpcode::Store || instruction.opcode == OoOpcode::FpStore;
        reorder.fence = instruction.opcode == OoOpcode::Fence;
        reorder.atomic = instruction.opcode == OoOpcode::Atomic;
        reorder.opcode = instruction.opcode;
        if (instruction.opcode == OoOpcode::CsrReadWrite || instruction.opcode == OoOpcode::CsrReadSet ||
            instruction.opcode == OoOpcode::CsrReadClear || instruction.opcode == OoOpcode::CsrReadWriteImmediate ||
            instruction.opcode == OoOpcode::CsrReadSetImmediate || instruction.opcode == OoOpcode::CsrReadClearImmediate)
            reorder.csr_address = static_cast<u16>(instruction.immediate);
        reorder.atomic_operation = static_cast<u8>(instruction.immediate);
        if (instruction.opcode == OoOpcode::Load || instruction.opcode == OoOpcode::Store ||
            instruction.opcode == OoOpcode::FpLoad || instruction.opcode == OoOpcode::FpStore ||
            instruction.opcode == OoOpcode::Atomic)
            reorder.memory_width = instruction.memory_width;
        reorder.branch = instruction.opcode == OoOpcode::Jump || instruction.opcode == OoOpcode::JumpAndLink ||
            instruction.opcode == OoOpcode::JumpRegister || instruction.opcode == OoOpcode::JumpRegisterAndLink ||
            instruction.opcode == OoOpcode::BranchEqual || instruction.opcode == OoOpcode::BranchNotEqual ||
            instruction.opcode == OoOpcode::BranchLessThan || instruction.opcode == OoOpcode::BranchGreaterEqual ||
            instruction.opcode == OoOpcode::BranchLessThanUnsigned ||
            instruction.opcode == OoOpcode::BranchGreaterEqualUnsigned;
        if (reorder.branch) {
            reorder.rename_checkpoint = rename_map_;
            reorder.fp_rename_checkpoint = fp_rename_map_;
        }

        if (instruction.opcode != OoOpcode::Halt) {
            if (instruction.rs1 >= architectural_registers ||
                instruction.rs2 >= architectural_registers ||
                instruction.rd >= architectural_registers)
                throw Error(ErrorCode::InvalidInstruction, "Out-of-range architectural register in OoO instruction");

            const bool csr_operation = instruction.opcode == OoOpcode::CsrReadWrite ||
                instruction.opcode == OoOpcode::CsrReadSet || instruction.opcode == OoOpcode::CsrReadClear ||
                instruction.opcode == OoOpcode::CsrReadWriteImmediate ||
                instruction.opcode == OoOpcode::CsrReadSetImmediate ||
                instruction.opcode == OoOpcode::CsrReadClearImmediate;
            if (instruction.fp_source1) {
                station.source1 = fp_rename_map_[instruction.rs1];
                station.source1_ready = fp_physical_[station.source1].ready;
                station.value1 = fp_physical_[station.source1].value;
            } else if (csr_operation && instruction.csr_immediate) {
                station.value1 = instruction.rs1; // zimm is encoded in the rs1 field.
            } else if (instruction.opcode != OoOpcode::Jump && instruction.opcode != OoOpcode::JumpAndLink &&
                instruction.opcode != OoOpcode::LoadUpperImmediate &&
                instruction.opcode != OoOpcode::AddUpperImmediate &&
                instruction.opcode != OoOpcode::Fence && instruction.opcode != OoOpcode::Ecall &&
                instruction.opcode != OoOpcode::Mret && instruction.opcode != OoOpcode::Illegal) {
                station.source1 = rename_map_[instruction.rs1];
                station.source1_ready = physical_[station.source1].ready;
                station.value1 = physical_[station.source1].value;
            }
            if (instruction.fp_source2) {
                station.source2 = fp_rename_map_[instruction.rs2];
                station.source2_ready = fp_physical_[station.source2].ready;
                station.value2 = fp_physical_[station.source2].value;
            } else if (instruction.opcode != OoOpcode::AddImmediate && instruction.opcode != OoOpcode::AndImmediate &&
                instruction.opcode != OoOpcode::OrImmediate && instruction.opcode != OoOpcode::XorImmediate &&
                instruction.opcode != OoOpcode::ShiftLeftImmediate &&
                instruction.opcode != OoOpcode::ShiftRightLogicalImmediate &&
                instruction.opcode != OoOpcode::ShiftRightArithmeticImmediate &&
                instruction.opcode != OoOpcode::SetLessThanImmediate &&
                instruction.opcode != OoOpcode::SetLessThanUnsignedImmediate &&
                instruction.opcode != OoOpcode::AddImmediateWord &&
                instruction.opcode != OoOpcode::ShiftLeftImmediateWord &&
                instruction.opcode != OoOpcode::ShiftRightLogicalImmediateWord &&
                instruction.opcode != OoOpcode::ShiftRightArithmeticImmediateWord &&
                instruction.opcode != OoOpcode::Load && instruction.opcode != OoOpcode::FpLoad && instruction.opcode != OoOpcode::Jump &&
                instruction.opcode != OoOpcode::LoadUpperImmediate &&
                instruction.opcode != OoOpcode::AddUpperImmediate &&
                instruction.opcode != OoOpcode::JumpAndLink && instruction.opcode != OoOpcode::JumpRegister &&
                instruction.opcode != OoOpcode::JumpRegisterAndLink && instruction.opcode != OoOpcode::Fence &&
                !csr_operation && instruction.opcode != OoOpcode::Ecall &&
                instruction.opcode != OoOpcode::Mret && instruction.opcode != OoOpcode::Illegal) {
                station.source2 = rename_map_[instruction.rs2];
                station.source2_ready = physical_[station.source2].ready;
                station.value2 = physical_[station.source2].value;
            }

            if (instruction.opcode == OoOpcode::Load || instruction.opcode == OoOpcode::Store ||
                instruction.opcode == OoOpcode::FpLoad || instruction.opcode == OoOpcode::FpStore) {
                if (!memory_) throw Error(ErrorCode::InvalidConfiguration, "OoO memory instruction has no memory");
                const bool store = instruction.opcode == OoOpcode::Store || instruction.opcode == OoOpcode::FpStore;
                load_store_queue_.push_back({reorder.sequence, store,
                    false, 0, instruction.memory_width, 0, instruction.unsigned_load || instruction.opcode == OoOpcode::FpLoad});
                if (store) ++stats_.store_queue_entries;
            }
            const bool writes_rd = !instruction.fp_destination && instruction.rd != 0 &&
                instruction.opcode != OoOpcode::Store && instruction.opcode != OoOpcode::FpStore &&
                instruction.opcode != OoOpcode::Fence && instruction.opcode != OoOpcode::Ecall &&
                instruction.opcode != OoOpcode::Mret && instruction.opcode != OoOpcode::Illegal;
            if (instruction.fp_destination) {
                reorder.fp_destination = true;
                reorder.architectural_fp_destination = instruction.rd;
                reorder.old_fp_physical = fp_rename_map_[instruction.rd];
                reorder.new_fp_physical = free_fp_physical_.front();
                free_fp_physical_.pop_front();
                fp_rename_map_[instruction.rd] = reorder.new_fp_physical;
                fp_physical_[reorder.new_fp_physical].ready = false;
                fp_physical_[reorder.new_fp_physical].value = 0;
                station.destination = reorder.new_fp_physical;
            } else if (writes_rd) {
                reorder.architectural_destination = instruction.rd;
                reorder.old_physical = rename_map_[instruction.rd];
                reorder.new_physical = free_physical_.front();
                free_physical_.pop_front();
                rename_map_[instruction.rd] = reorder.new_physical;
                physical_[reorder.new_physical].ready = false;
                physical_[reorder.new_physical].value = 0;
                station.destination = reorder.new_physical;
            }
        }

        rob_.push_back(reorder);
        if (!reorder.halt) stations_.push_back(station);
        else halt_dispatched_ = true;
        ++pc_;
        ++count;
        ++stats_.dispatched;
    }
}

void OoOCore::issue() {
    std::size_t issued = 0;
    for (auto it = stations_.begin(); it != stations_.end() &&
         issued < config_.issue_width;) {
        if (!it->source1_ready || !it->source2_ready) { ++it; continue; }
        const auto system_instruction = [](OoOpcode opcode) {
            return opcode == OoOpcode::CsrReadWrite || opcode == OoOpcode::CsrReadSet ||
                opcode == OoOpcode::CsrReadClear || opcode == OoOpcode::CsrReadWriteImmediate ||
                opcode == OoOpcode::CsrReadSetImmediate || opcode == OoOpcode::CsrReadClearImmediate ||
                opcode == OoOpcode::Ecall || opcode == OoOpcode::Mret || opcode == OoOpcode::Illegal;
        };
        const auto system_rob = std::find_if(rob_.begin(), rob_.end(),
            [&](const ReorderEntry& entry) { return entry.sequence == it->rob_index; });
        if (system_rob != rob_.end()) {
            const bool older_system = std::any_of(rob_.begin(), system_rob,
                [&](const ReorderEntry& entry) { return system_instruction(entry.opcode); });
            if (older_system || (system_instruction(it->opcode) && system_rob != rob_.begin())) {
                ++it;
                continue;
            }
        }
        if ((it->opcode == OoOpcode::Load || it->opcode == OoOpcode::Store ||
             it->opcode == OoOpcode::FpLoad || it->opcode == OoOpcode::FpStore || it->opcode == OoOpcode::Fence) &&
            !memory_issue_allowed(*it)) { ++stats_.load_queue_stalls; ++it; continue; }
        const bool is_branch = it->opcode == OoOpcode::BranchEqual || it->opcode == OoOpcode::BranchNotEqual ||
            it->opcode == OoOpcode::BranchLessThan || it->opcode == OoOpcode::BranchGreaterEqual ||
            it->opcode == OoOpcode::BranchLessThanUnsigned ||
            it->opcode == OoOpcode::BranchGreaterEqualUnsigned || it->opcode == OoOpcode::Jump ||
            it->opcode == OoOpcode::JumpAndLink || it->opcode == OoOpcode::JumpRegister ||
            it->opcode == OoOpcode::JumpRegisterAndLink;
        if (is_branch) {
            const auto current = std::find_if(rob_.begin(), rob_.end(),
                [&](const ReorderEntry& entry) { return entry.sequence == it->rob_index; });
            if (current == rob_.end())
                throw Error(ErrorCode::SimulationError, "OoO branch lost its ROB entry before issue");
            const bool older_branch_unresolved = std::any_of(rob_.begin(), current,
                [](const ReorderEntry& entry) { return entry.branch && !entry.complete; });
            if (older_branch_unresolved) { ++it; continue; }
        }
        if (system_instruction(it->opcode)) {
            auto entry = std::find_if(rob_.begin(), rob_.end(),
                [&](const ReorderEntry& candidate) { return candidate.sequence == it->rob_index; });
            if (entry == rob_.end()) throw Error(ErrorCode::SimulationError, "OoO system instruction lost its ROB entry");
            entry->csr_source = it->value1;
            entry->complete = true;
            ++stats_.completed;
            it = stations_.erase(it);
            ++issued;
            ++stats_.issued;
            continue;
        }
        if (it->opcode == OoOpcode::Atomic) {
            auto rob_entry = std::find_if(rob_.begin(), rob_.end(),
                [&](const ReorderEntry& entry) { return entry.sequence == it->rob_index; });
            if (rob_entry == rob_.end())
                throw Error(ErrorCode::SimulationError, "OoO atomic lost its ROB entry");
            // Atomics are serialized at the ROB head. The memory side effect is
            // deferred until retirement, so a squashed path cannot modify memory.
            if (rob_entry != rob_.begin()) { ++it; continue; }
            if (!coherent_)
                throw Error(ErrorCode::InvalidConfiguration,
                    "OoO RV64A instructions require a coherent-memory attachment");
            const address_t address = static_cast<address_t>(it->value1);
            const u8 width = rob_entry->memory_width;
            if ((address & static_cast<address_t>(width - 1U)) != 0) {
                rob_entry->fault = true;
                rob_entry->fault_cause = rob_entry->atomic_operation == 0b00010
                    ? OoOTrapCause::LoadAddressMisaligned
                    : OoOTrapCause::StoreAddressMisaligned;
                rob_entry->fault_value = address;
            }
            rob_entry->memory_address = address;
            rob_entry->store_value = it->value2;
            rob_entry->complete = true;
            ++stats_.completed;
            it = stations_.erase(it);
            ++issued;
            ++stats_.issued;
            continue;
        }
        if (it->opcode == OoOpcode::Load || it->opcode == OoOpcode::Store ||
            it->opcode == OoOpcode::FpLoad || it->opcode == OoOpcode::FpStore) {
            const auto queue = std::find_if(load_store_queue_.begin(), load_store_queue_.end(),
                [&](const LoadStoreEntry& entry) { return entry.sequence == it->rob_index; });
            if (queue == load_store_queue_.end()) throw Error(ErrorCode::SimulationError, "OoO LSQ entry missing");
            queue->address = static_cast<address_t>(it->value1 + static_cast<u64>(it->immediate));
            queue->address_ready = true;
            queue->data = it->value2;
            auto rob_entry = std::find_if(rob_.begin(), rob_.end(),
                [&](const ReorderEntry& entry) { return entry.sequence == it->rob_index; });
            if (rob_entry == rob_.end()) throw Error(ErrorCode::SimulationError, "OoO memory ROB entry missing");
            rob_entry->memory_address = queue->address;
            if (queue->width > 1U &&
                (queue->address & static_cast<address_t>(queue->width - 1U)) != 0) {
                rob_entry->fault = true;
                rob_entry->fault_cause = queue->store
                    ? OoOTrapCause::StoreAddressMisaligned
                    : OoOTrapCause::LoadAddressMisaligned;
                rob_entry->fault_value = queue->address;
                rob_entry->complete = true;
                ++stats_.completed;
                it = stations_.erase(it);
                ++issued;
                ++stats_.issued;
                continue;
            }
            rob_entry->memory_width = queue->width;
            rob_entry->store_value = queue->data;
            if (it->opcode == OoOpcode::Load || it->opcode == OoOpcode::FpLoad) {
                u64 value = 0;
                try {
                    value = execute_load(*it);
                    if (it->opcode == OoOpcode::FpLoad && queue->width == 4U)
                        value = FPU::box_single(static_cast<u32>(value));
                } catch (const Error& error) {
                    if (error.code() != ErrorCode::OutOfBounds) throw;
                    rob_entry->fault = true;
                    rob_entry->fault_cause = OoOTrapCause::LoadAccessFault;
                    rob_entry->fault_value = queue->address;
                    rob_entry->complete = true;
                    ++stats_.completed;
                    it = stations_.erase(it);
                    ++issued;
                    ++stats_.issued;
                    continue;
                }
                if (it->destination != no_register) {
                    auto& destination = it->destination_fp
                        ? fp_physical_[it->destination] : physical_[it->destination];
                    destination.value = value;
                    destination.ready = true;
                }
                rob_entry->result = value;
                rob_entry->complete = true;
                ++stats_.completed;
                for (auto& waiting : stations_) {
                    if (waiting.source1 == it->destination && waiting.source1_fp == it->destination_fp &&
                        it->destination != no_register) {
                        waiting.value1 = value; waiting.source1_ready = true;
                    }
                    if (waiting.source2 == it->destination && waiting.source2_fp == it->destination_fp &&
                        it->destination != no_register) {
                        waiting.value2 = value; waiting.source2_ready = true;
                    }
                }
            } else {
                rob_entry->complete = true;
                ++stats_.completed;
            }
            it = stations_.erase(it);
            ++issued; ++stats_.issued;
            continue;
        }
        if (it->opcode == OoOpcode::Fence) {
            auto rob_entry = std::find_if(rob_.begin(), rob_.end(),
                [&](const ReorderEntry& entry) { return entry.sequence == it->rob_index; });
            if (rob_entry != rob_.end()) rob_entry->complete = true;
            it = stations_.erase(it);
            ++issued; ++stats_.issued;
            continue;
        }
        executing_.push_back({*it, latency(it->opcode, it->immediate)});
        it = stations_.erase(it);
        ++issued;
        ++stats_.issued;
    }
}

bool OoOCore::memory_issue_allowed(const ReservationEntry& operation) const {
    const auto current = std::find_if(load_store_queue_.begin(), load_store_queue_.end(),
        [&](const LoadStoreEntry& entry) { return entry.sequence == operation.rob_index; });
    if (operation.opcode == OoOpcode::Fence) {
        const bool older_memory = std::any_of(load_store_queue_.begin(), load_store_queue_.end(),
            [&](const LoadStoreEntry& entry) { return entry.sequence < operation.rob_index; });
        const auto current_rob = std::find_if(rob_.begin(), rob_.end(),
            [&](const ReorderEntry& entry) { return entry.sequence == operation.rob_index; });
        const bool older_atomic = current_rob != rob_.end() &&
            std::any_of(rob_.begin(), current_rob,
                [](const ReorderEntry& entry) { return entry.atomic; });
        return !older_memory && !older_atomic;
    }
    if (current == load_store_queue_.end()) return false;
    const auto rob_current = std::find_if(rob_.begin(), rob_.end(),
        [&](const ReorderEntry& entry) { return entry.sequence == operation.rob_index; });
    if (rob_current != rob_.end() && std::any_of(rob_.begin(), rob_current,
        [](const ReorderEntry& entry) { return entry.atomic; })) return false;
    for (auto it = load_store_queue_.begin(); it != current; ++it) {
        if (!it->store) continue;
        if (!it->address_ready) return false;
        // Once an older store's address is known, any overlap can be
        // resolved by byte-wise forwarding at load execution. Waiting here
        // would unnecessarily serialize partial-overlap accesses and can
        // prevent the LSQ from modeling common store-to-load forwarding.
    }
    if (rob_current != rob_.end() && std::any_of(rob_.begin(), rob_current,
        [](const ReorderEntry& entry) { return entry.fence || entry.atomic; })) return false;
    return true;
}

u64 OoOCore::execute_load(const ReservationEntry& operation) {
    const auto current = std::find_if(load_store_queue_.begin(), load_store_queue_.end(),
        [&](const LoadStoreEntry& entry) { return entry.sequence == operation.rob_index; });
    if (current == load_store_queue_.end()) throw Error(ErrorCode::SimulationError, "OoO load missing LSQ entry");
    u64 raw = 0;
    switch (current->width) {
    case 1: raw = memory_->read8(current->address); break;
    case 2: raw = memory_->read16(current->address); break;
    case 4: raw = memory_->read32(current->address); break;
    case 8: raw = memory_->read64(current->address); break;
    default: throw Error(ErrorCode::SimulationError, "Invalid OoO load width");
    }

    // Overlay bytes from all older stores in program order. Later older
    // stores overwrite earlier ones, so the youngest matching store wins
    // independently for each byte of a partially-overlapping load.
    bool forwarded = false;
    const u64 load_begin = current->address;
    const u64 load_end = load_begin + current->width;
    for (auto it = load_store_queue_.begin(); it != current; ++it) {
        if (!it->store || !it->address_ready) continue;
        const u64 store_begin = it->address;
        const u64 store_end = store_begin + it->width;
        const u64 overlap_begin = std::max(load_begin, store_begin);
        const u64 overlap_end = std::min(load_end, store_end);
        for (u64 address = overlap_begin; address < overlap_end; ++address) {
            const unsigned store_shift = static_cast<unsigned>((address - store_begin) * 8U);
            const unsigned load_shift = static_cast<unsigned>((address - load_begin) * 8U);
            const u64 byte_value = (it->data >> store_shift) & 0xFFU;
            raw = (raw & ~(u64{0xFF} << load_shift)) | (byte_value << load_shift);
            forwarded = true;
        }
    }
    if (forwarded) ++stats_.load_forwardings;
    if (!current->unsigned_load) {
        if (current->width == 1) return static_cast<u64>(static_cast<i64>(static_cast<std::int8_t>(raw)));
        if (current->width == 2) return static_cast<u64>(static_cast<i64>(static_cast<std::int16_t>(raw)));
        if (current->width == 4) return static_cast<u64>(static_cast<i64>(static_cast<std::int32_t>(raw)));
    }
    return raw;
}

u64 OoOCore::execute_atomic(const ReorderEntry& entry) {
    if (!coherent_)
        throw Error(ErrorCode::InvalidConfiguration,
            "OoO RV64A instructions require a coherent-memory attachment");
    const std::size_t width = entry.memory_width;
    switch (entry.atomic_operation) {
    case 0b00010: // LR.W / LR.D
        return coherent_->load_reserved(core_id_, entry.memory_address, width);
    case 0b00011: // SC.W / SC.D
        return coherent_->store_conditional(core_id_, entry.memory_address,
            entry.store_value, width);
    default: {
        using Atomic = memory::CoherentMemory::AtomicOp;
        Atomic operation{};
        switch (entry.atomic_operation) {
        case 0b00000: operation = Atomic::Add; break;
        case 0b00001: operation = Atomic::Swap; break;
        case 0b00100: operation = Atomic::Xor; break;
        case 0b01000: operation = Atomic::Or; break;
        case 0b01100: operation = Atomic::And; break;
        case 0b10000: operation = Atomic::Min; break;
        case 0b10100: operation = Atomic::Max; break;
        case 0b11000: operation = Atomic::MinUnsigned; break;
        case 0b11100: operation = Atomic::MaxUnsigned; break;
        default: throw Error(ErrorCode::InvalidInstruction, "Unsupported OoO AMO operation");
        }
        return coherent_->atomic_rmw(core_id_, entry.memory_address,
            entry.store_value, width, operation);
    }
    }
}

void OoOCore::commit_store(const ReorderEntry& entry) {
    if (!memory_) throw Error(ErrorCode::SimulationError, "OoO store has no memory");
    switch (entry.memory_width) {
    case 1: memory_->write8(entry.memory_address, static_cast<u8>(entry.store_value)); break;
    case 2: memory_->write16(entry.memory_address, static_cast<u16>(entry.store_value)); break;
    case 4: memory_->write32(entry.memory_address, static_cast<u32>(entry.store_value)); break;
    case 8: memory_->write64(entry.memory_address, entry.store_value); break;
    default: throw Error(ErrorCode::SimulationError, "Invalid OoO store width");
    }
}

u64 OoOCore::evaluate(OoOpcode opcode, u64 lhs, u64 rhs, i64 immediate) {
    const auto sign_extend_word = [](u32 value) -> u64 {
        return std::bit_cast<u64>(static_cast<i64>(std::bit_cast<std::int32_t>(value)));
    };
    const auto high_unsigned = [](u64 a, u64 b) -> u64 {
        const u64 a0 = static_cast<u32>(a), a1 = a >> 32U;
        const u64 b0 = static_cast<u32>(b), b1 = b >> 32U;
        const u64 p0 = a0 * b0, p1 = a0 * b1, p2 = a1 * b0, p3 = a1 * b1;
        const u64 carry = (p0 >> 32U) + static_cast<u32>(p1) + static_cast<u32>(p2);
        return p3 + (p1 >> 32U) + (p2 >> 32U) + (carry >> 32U);
    };
    switch (opcode) {
    case OoOpcode::Add: return lhs + rhs;
    case OoOpcode::Sub: return lhs - rhs;
    case OoOpcode::Mul: return lhs * rhs;
    case OoOpcode::MulHighUnsigned: return high_unsigned(lhs, rhs);
    case OoOpcode::MulHigh: return high_unsigned(lhs, rhs) -
        ((lhs >> 63U) ? rhs : 0U) - ((rhs >> 63U) ? lhs : 0U);
    case OoOpcode::MulHighSignedUnsigned: return high_unsigned(lhs, rhs) -
        ((lhs >> 63U) ? rhs : 0U);
    case OoOpcode::MultiplyWord: return sign_extend_word(static_cast<u32>(lhs * rhs));
    case OoOpcode::DivUnsigned:
        return rhs == 0 ? std::numeric_limits<u64>::max() : lhs / rhs;
    case OoOpcode::Div: {
        const auto signed_lhs = std::bit_cast<std::int64_t>(lhs);
        const auto signed_rhs = std::bit_cast<std::int64_t>(rhs);
        if (rhs == 0) return std::numeric_limits<u64>::max();
        if (signed_lhs == std::numeric_limits<std::int64_t>::min() && signed_rhs == -1)
            return lhs; // RISC-V signed division overflow result.
        return std::bit_cast<u64>(signed_lhs / signed_rhs);
    }
    case OoOpcode::RemainderUnsigned: return rhs == 0 ? lhs : lhs % rhs;
    case OoOpcode::Remainder: {
        const auto a = std::bit_cast<std::int64_t>(lhs);
        const auto b = std::bit_cast<std::int64_t>(rhs);
        if (b == 0) return lhs;
        if (a == std::numeric_limits<std::int64_t>::min() && b == -1) return 0;
        return std::bit_cast<u64>(a % b);
    }
    case OoOpcode::AddWord: return sign_extend_word(static_cast<u32>(lhs + rhs));
    case OoOpcode::SubWord: return sign_extend_word(static_cast<u32>(lhs - rhs));
    case OoOpcode::ShiftLeftWord: return sign_extend_word(static_cast<u32>(lhs) << (rhs & 31U));
    case OoOpcode::ShiftRightLogicalWord: return sign_extend_word(static_cast<u32>(lhs) >> (rhs & 31U));
    case OoOpcode::ShiftRightArithmeticWord:
        return sign_extend_word(static_cast<u32>(std::bit_cast<std::int32_t>(static_cast<u32>(lhs)) >> (rhs & 31U)));
    case OoOpcode::DivideWord: {
        const auto a = std::bit_cast<std::int32_t>(static_cast<u32>(lhs));
        const auto b = std::bit_cast<std::int32_t>(static_cast<u32>(rhs));
        if (b == 0) return sign_extend_word(~u32{0});
        if (a == std::numeric_limits<std::int32_t>::min() && b == -1)
            return sign_extend_word(static_cast<u32>(a));
        return sign_extend_word(static_cast<u32>(a / b));
    }
    case OoOpcode::DivideWordUnsigned: {
        const u32 a = static_cast<u32>(lhs), b = static_cast<u32>(rhs);
        return sign_extend_word(b == 0 ? ~u32{0} : a / b);
    }
    case OoOpcode::RemainderWord: {
        const auto a = std::bit_cast<std::int32_t>(static_cast<u32>(lhs));
        const auto b = std::bit_cast<std::int32_t>(static_cast<u32>(rhs));
        if (b == 0) return sign_extend_word(static_cast<u32>(a));
        if (a == std::numeric_limits<std::int32_t>::min() && b == -1) return 0;
        return sign_extend_word(static_cast<u32>(a % b));
    }
    case OoOpcode::RemainderWordUnsigned: {
        const u32 a = static_cast<u32>(lhs), b = static_cast<u32>(rhs);
        return sign_extend_word(b == 0 ? a : a % b);
    }
    case OoOpcode::AddImmediateWord: return sign_extend_word(static_cast<u32>(lhs + static_cast<u64>(immediate)));
    case OoOpcode::ShiftLeftImmediateWord: return sign_extend_word(static_cast<u32>(lhs) << (static_cast<u64>(immediate) & 31U));
    case OoOpcode::ShiftRightLogicalImmediateWord: return sign_extend_word(static_cast<u32>(lhs) >> (static_cast<u64>(immediate) & 31U));
    case OoOpcode::ShiftRightArithmeticImmediateWord:
        return sign_extend_word(static_cast<u32>(std::bit_cast<std::int32_t>(static_cast<u32>(lhs)) >> (static_cast<u64>(immediate) & 31U)));
    case OoOpcode::LoadUpperImmediate: return static_cast<u64>(immediate);
    case OoOpcode::AddUpperImmediate: return static_cast<u64>(immediate);
    case OoOpcode::AddImmediate: return lhs + static_cast<u64>(immediate);
    case OoOpcode::AndImmediate: return lhs & static_cast<u64>(immediate);
    case OoOpcode::OrImmediate: return lhs | static_cast<u64>(immediate);
    case OoOpcode::XorImmediate: return lhs ^ static_cast<u64>(immediate);
    case OoOpcode::ShiftLeftImmediate: return lhs << (static_cast<u64>(immediate) & 63U);
    case OoOpcode::ShiftRightLogicalImmediate: return lhs >> (static_cast<u64>(immediate) & 63U);
    case OoOpcode::ShiftRightArithmeticImmediate:
        return std::bit_cast<u64>(std::bit_cast<i64>(lhs) >> (static_cast<u64>(immediate) & 63U));
    case OoOpcode::SetLessThanImmediate:
        return std::bit_cast<i64>(lhs) < immediate ? 1U : 0U;
    case OoOpcode::SetLessThanUnsignedImmediate:
        return lhs < static_cast<u64>(immediate) ? 1U : 0U;
    case OoOpcode::And: return lhs & rhs;
    case OoOpcode::Or: return lhs | rhs;
    case OoOpcode::Xor: return lhs ^ rhs;
    case OoOpcode::ShiftLeft: return lhs << (rhs & 63U);
    case OoOpcode::ShiftRightLogical: return lhs >> (rhs & 63U);
    case OoOpcode::ShiftRightArithmetic:
        return std::bit_cast<u64>(std::bit_cast<i64>(lhs) >> (rhs & 63U));
    case OoOpcode::SetLessThan: return std::bit_cast<i64>(lhs) < std::bit_cast<i64>(rhs) ? 1U : 0U;
    case OoOpcode::SetLessThanUnsigned: return lhs < rhs ? 1U : 0U;
    case OoOpcode::BranchEqual: return lhs == rhs ? 1U : 0U;
    case OoOpcode::BranchNotEqual: return lhs != rhs ? 1U : 0U;
    case OoOpcode::BranchLessThan: return std::bit_cast<i64>(lhs) < std::bit_cast<i64>(rhs) ? 1U : 0U;
    case OoOpcode::BranchGreaterEqual: return std::bit_cast<i64>(lhs) >= std::bit_cast<i64>(rhs) ? 1U : 0U;
    case OoOpcode::BranchLessThanUnsigned: return lhs < rhs ? 1U : 0U;
    case OoOpcode::BranchGreaterEqualUnsigned: return lhs >= rhs ? 1U : 0U;
    case OoOpcode::Jump: case OoOpcode::JumpAndLink:
    case OoOpcode::JumpRegister: case OoOpcode::JumpRegisterAndLink: return 1U;
    case OoOpcode::Load: case OoOpcode::Store: case OoOpcode::FpLoad: case OoOpcode::FpStore:
    case OoOpcode::FpArithmetic: case OoOpcode::Fence:
    case OoOpcode::Atomic: case OoOpcode::CsrReadWrite: case OoOpcode::CsrReadSet:
    case OoOpcode::CsrReadClear: case OoOpcode::CsrReadWriteImmediate:
    case OoOpcode::CsrReadSetImmediate: case OoOpcode::CsrReadClearImmediate:
    case OoOpcode::Ecall: case OoOpcode::Mret: case OoOpcode::Illegal:
    case OoOpcode::Halt: return 0;
    }
    return 0;
}

void OoOCore::complete(const Executing& item) {
    u64 result = 0;
    if (item.operation.opcode == OoOpcode::FpArithmetic) {
        result = FPU::execute(static_cast<FpOperation>(item.operation.immediate),
            item.operation.value1, item.operation.value2,
            item.operation.memory_width == 4U ? FpFormat::Binary32 : FpFormat::Binary64);
    } else {
        result = evaluate(item.operation.opcode, item.operation.value1,
            item.operation.value2, item.operation.immediate);
    }
    if (item.operation.opcode == OoOpcode::JumpAndLink ||
        item.operation.opcode == OoOpcode::JumpRegisterAndLink)
        result = item.operation.link_value;
    if (item.operation.destination != no_register) {
        auto& destination = item.operation.destination_fp
            ? fp_physical_[item.operation.destination] : physical_[item.operation.destination];
        destination.value = result;
        destination.ready = true;
    }

    auto entry = std::find_if(rob_.begin(), rob_.end(), [&](const ReorderEntry& e) {
        return e.sequence == item.operation.rob_index;
    });
    if (entry == rob_.end()) throw Error(ErrorCode::SimulationError, "OoO completion lost its ROB entry");
    entry->result = result;
    entry->complete = true;
    ++stats_.completed;
    if (entry->branch && result != 0 &&
        (!recovery_pending_ || entry->sequence < recovery_sequence_)) {
        std::size_t target_index = 0;
        if (item.operation.opcode == OoOpcode::JumpRegister ||
            item.operation.opcode == OoOpcode::JumpRegisterAndLink) {
            const u64 target_bytes = (item.operation.value1 +
                static_cast<u64>(item.operation.immediate)) & ~u64{1};
            const auto target_it = std::lower_bound(instruction_pcs_.begin(), instruction_pcs_.end(), target_bytes);
            if ((target_bytes & static_cast<u64>(instruction_alignment_ - 1U)) != 0 ||
                target_it == instruction_pcs_.end() || *target_it != target_bytes) {
                entry->fault = true;
                entry->fault_cause = (target_bytes & static_cast<u64>(instruction_alignment_ - 1U)) != 0
                    ? OoOTrapCause::InstructionAddressMisaligned
                    : OoOTrapCause::InstructionAccessFault;
                entry->fault_value = target_bytes;
                if (entry->fault_cause == OoOTrapCause::InstructionAccessFault) {
                    entry->fault_pc = target_bytes;
                    entry->has_fault_pc = true;
                }
                return;
            }
            target_index = static_cast<std::size_t>(target_it - instruction_pcs_.begin());
        } else {
            const i64 target_bytes = item.operation.branch_target_bytes
                ? item.operation.immediate : item.operation.immediate * 4;
            if ((static_cast<u64>(target_bytes) & static_cast<u64>(instruction_alignment_ - 1U)) != 0) {
                entry->fault = true;
                entry->fault_cause = OoOTrapCause::InstructionAddressMisaligned;
                entry->fault_value = static_cast<u64>(target_bytes);
                return;
            }
            const auto target_it = target_bytes < 0 ? instruction_pcs_.end() :
                std::lower_bound(instruction_pcs_.begin(), instruction_pcs_.end(), static_cast<u64>(target_bytes));
            if (target_it == instruction_pcs_.end() || *target_it != static_cast<u64>(target_bytes)) {
                entry->fault = true;
                entry->fault_cause = OoOTrapCause::InstructionAccessFault;
                entry->fault_value = static_cast<u64>(target_bytes);
                entry->fault_pc = static_cast<u64>(target_bytes);
                entry->has_fault_pc = true;
                return;
            }
            target_index = static_cast<std::size_t>(target_it - instruction_pcs_.begin());
        }
        entry->next_pc = instruction_pcs_[target_index];
        recovery_pending_ = true;
        recovery_sequence_ = entry->sequence;
        recovery_target_ = target_index;
    }

    // A completed younger operation while an older one remains incomplete is
    // evidence of genuine out-of-order completion.
    if (entry != rob_.begin() &&
        std::any_of(rob_.begin(), entry, [](const ReorderEntry& e) { return !e.complete; }))
        ++stats_.out_of_order_completions;

    // Wake dependent reservation-station operands from the physical register.
    for (auto& station : stations_) {
        if (station.source1 == item.operation.destination &&
            station.source1_fp == item.operation.destination_fp && item.operation.destination != no_register) {
            station.value1 = result;
            station.source1_ready = true;
        }
        if (station.source2 == item.operation.destination &&
            station.source2_fp == item.operation.destination_fp && item.operation.destination != no_register) {
            station.value2 = result;
            station.source2_ready = true;
        }
    }
}

void OoOCore::execute() {
    for (auto it = executing_.begin(); it != executing_.end();) {
        if (it->remaining > 0) --it->remaining;
        if (it->remaining == 0) {
            complete(*it);
            it = executing_.erase(it);
        } else ++it;
    }
}

void OoOCore::flush_speculation() {
    if (rob_.size() > 1) stats_.squashed_instructions += static_cast<u64>(rob_.size() - 1);
    rob_.clear();
    stations_.clear();
    executing_.clear();
    load_store_queue_.clear();
    retired_physical_.clear();
    free_physical_.clear();
    retired_fp_physical_.clear();
    free_fp_physical_.clear();
    rename_map_.fill(0);
    physical_.assign(config_.physical_registers, {});
    physical_[0] = {0, true};
    for (std::size_t i = 1; i < architectural_registers; ++i) {
        rename_map_[i] = i;
        physical_[i] = {architectural_[i], true};
    }
    for (std::size_t i = architectural_registers; i < physical_.size(); ++i)
        free_physical_.push_back(i);
    fp_rename_map_.fill(0);
    fp_physical_.assign(config_.physical_registers, {});
    for (std::size_t i = 0; i < architectural_registers; ++i) {
        fp_rename_map_[i] = i;
        fp_physical_[i] = {architectural_fp_[i], true};
    }
    for (std::size_t i = architectural_registers; i < fp_physical_.size(); ++i)
        free_fp_physical_.push_back(i);
    recovery_pending_ = false;
    recovery_sequence_ = recovery_target_ = 0;
    halt_dispatched_ = false;
}

void OoOCore::take_trap(const ReorderEntry& entry, OoOTrapCause cause, u64 value) {
    const u64 trap_pc = entry.has_fault_pc ? entry.fault_pc : entry.pc;
    trap_ = {true, trap_pc, cause, value};
    TrapCause architectural_cause = TrapCause::IllegalInstruction;
    switch (cause) {
    case OoOTrapCause::InstructionAddressMisaligned: architectural_cause = TrapCause::InstructionAddressMisaligned; break;
    case OoOTrapCause::InstructionAccessFault: architectural_cause = TrapCause::InstructionAccessFault; break;
    case OoOTrapCause::IllegalInstruction: architectural_cause = TrapCause::IllegalInstruction; break;
    case OoOTrapCause::Breakpoint: architectural_cause = TrapCause::Breakpoint; break;
    case OoOTrapCause::LoadAddressMisaligned: architectural_cause = TrapCause::LoadAddressMisaligned; break;
    case OoOTrapCause::LoadAccessFault: architectural_cause = TrapCause::LoadAccessFault; break;
    case OoOTrapCause::StoreAddressMisaligned: architectural_cause = TrapCause::StoreAddressMisaligned; break;
    case OoOTrapCause::StoreAccessFault: architectural_cause = TrapCause::StoreAccessFault; break;
    case OoOTrapCause::EnvironmentCallFromUser: architectural_cause = TrapCause::EnvironmentCallFromUser; break;
    case OoOTrapCause::EnvironmentCallFromMachine: architectural_cause = TrapCause::EnvironmentCallFromMachine; break;
    }
    const address_t target = csrs_.enter_trap(architectural_cause, trap_pc, value);
    flush_speculation();
    const auto target_it = std::lower_bound(instruction_pcs_.begin(), instruction_pcs_.end(), target);
    if ((target & static_cast<u64>(instruction_alignment_ - 1U)) != 0 ||
        target_it == instruction_pcs_.end() || *target_it != target) {
        pc_ = program_.size();
        architectural_pc_ = target;
        halted_ = true;
        return;
    }
    pc_ = static_cast<std::size_t>(target_it - instruction_pcs_.begin());
    architectural_pc_ = target;
}

void OoOCore::retire() {
    const auto raw_instruction_at = [&](u64 address) -> u32 {
        const auto it = std::lower_bound(instruction_pcs_.begin(), instruction_pcs_.end(), address);
        if (it == instruction_pcs_.end() || *it != address) return 0;
        return program_[static_cast<std::size_t>(it - instruction_pcs_.begin())].raw;
    };
    std::size_t count = 0;
    while (!rob_.empty() && count < config_.commit_width && rob_.front().complete) {
        const auto entry = rob_.front();
        if (entry.fault) {
            take_trap(entry, entry.fault_cause, entry.fault_value);
            return;
        }
        if (entry.opcode == OoOpcode::Illegal) {
            take_trap(entry, OoOTrapCause::IllegalInstruction, entry.pc == std::numeric_limits<u64>::max() ? 0 : static_cast<u64>(raw_instruction_at(entry.pc)));
            return;
        }
        if (entry.opcode == OoOpcode::Ecall) {
            const auto cause = csrs_.privilege() == PrivilegeLevel::User
                ? OoOTrapCause::EnvironmentCallFromUser : OoOTrapCause::EnvironmentCallFromMachine;
            take_trap(entry, cause, 0);
            return;
        }
        if (entry.opcode == OoOpcode::Mret) {
            try {
                const u64 target = csrs_.read(CSRFile::MEPC);
                if ((target & static_cast<u64>(instruction_alignment_ - 1U)) != 0) {
                    take_trap(entry, OoOTrapCause::InstructionAddressMisaligned, target);
                    return;
                }
                (void)csrs_.return_from_trap();
                rob_.pop_front();
                ++stats_.retired;
                ++count;
                flush_speculation();
                const auto return_it = std::lower_bound(instruction_pcs_.begin(), instruction_pcs_.end(), target);
                if (return_it == instruction_pcs_.end() || *return_it != target) {
                    trap_ = {true, target, OoOTrapCause::InstructionAccessFault, target};
                    const address_t vector = csrs_.enter_trap(TrapCause::InstructionAccessFault, target, target);
                    const auto vector_it = std::lower_bound(instruction_pcs_.begin(), instruction_pcs_.end(), vector);
                    if ((vector & static_cast<u64>(instruction_alignment_ - 1U)) != 0 ||
                        vector_it == instruction_pcs_.end() || *vector_it != vector) {
                        halted_ = true; pc_ = program_.size(); architectural_pc_ = vector;
                    } else {
                        pc_ = static_cast<std::size_t>(vector_it - instruction_pcs_.begin()); architectural_pc_ = vector;
                    }
                } else {
                    pc_ = static_cast<std::size_t>(return_it - instruction_pcs_.begin());
                    architectural_pc_ = target;
                }
                return;
            } catch (const Error&) {
                take_trap(entry, OoOTrapCause::IllegalInstruction, 0x30200073U);
                return;
            }
        }
        if (entry.opcode == OoOpcode::CsrReadWrite || entry.opcode == OoOpcode::CsrReadSet ||
            entry.opcode == OoOpcode::CsrReadClear || entry.opcode == OoOpcode::CsrReadWriteImmediate ||
            entry.opcode == OoOpcode::CsrReadSetImmediate || entry.opcode == OoOpcode::CsrReadClearImmediate) {
            try {
                csrs_.set_counters(stats_.cycles, stats_.retired);
                const u16 address = entry.csr_address;
                const u64 old_value = csrs_.read(address);
                const u64 source = entry.csr_source;
                u64 new_value = source;
                bool write_csr = true;
                switch (entry.opcode) {
                case OoOpcode::CsrReadWrite: case OoOpcode::CsrReadWriteImmediate: break;
                case OoOpcode::CsrReadSet: case OoOpcode::CsrReadSetImmediate:
                    new_value = old_value | source; write_csr = source != 0; break;
                case OoOpcode::CsrReadClear: case OoOpcode::CsrReadClearImmediate:
                    new_value = old_value & ~source; write_csr = source != 0; break;
                default: break;
                }
                if (write_csr) csrs_.write(address, new_value);
                if (entry.new_physical != no_register) {
                    physical_[entry.new_physical].value = old_value;
                    physical_[entry.new_physical].ready = true;
                    for (auto& waiting : stations_) {
                        if (!waiting.source1_fp && waiting.source1 == entry.new_physical) { waiting.value1 = old_value; waiting.source1_ready = true; }
                        if (!waiting.source2_fp && waiting.source2 == entry.new_physical) { waiting.value2 = old_value; waiting.source2_ready = true; }
                    }
                }
            } catch (const Error&) {
                const u32 raw = raw_instruction_at(entry.pc);
                take_trap(entry, OoOTrapCause::IllegalInstruction, raw);
                return;
            }
        }
        if (entry.atomic) {
            try {
                const u64 value = execute_atomic(entry);
                if (entry.new_physical != no_register) {
                    physical_[entry.new_physical].value = value;
                    physical_[entry.new_physical].ready = true;
                    for (auto& waiting : stations_) {
                        if (!waiting.source1_fp && waiting.source1 == entry.new_physical) { waiting.value1 = value; waiting.source1_ready = true; }
                        if (!waiting.source2_fp && waiting.source2 == entry.new_physical) { waiting.value2 = value; waiting.source2_ready = true; }
                    }
                }
            } catch (const Error& error) {
                if (error.code() != ErrorCode::OutOfBounds) throw;
                const bool load = entry.atomic_operation == 0b00010;
                take_trap(entry, load ? OoOTrapCause::LoadAccessFault : OoOTrapCause::StoreAccessFault,
                    entry.memory_address);
                return;
            }
        }
        if (entry.store) {
            try { commit_store(entry); }
            catch (const Error& error) {
                if (error.code() != ErrorCode::OutOfBounds) throw;
                take_trap(entry, OoOTrapCause::StoreAccessFault, entry.memory_address);
                return;
            }
        }
        rob_.pop_front();
        if (entry.memory_width != 0) {
            load_store_queue_.erase(std::remove_if(load_store_queue_.begin(), load_store_queue_.end(),
                [&](const LoadStoreEntry& item) { return item.sequence == entry.sequence; }), load_store_queue_.end());
            ++stats_.memory_operations_retired;
        }
        if (entry.halt) { halted_ = true; break; }
        if (entry.new_fp_physical != no_register) {
            architectural_fp_[entry.architectural_fp_destination] = fp_physical_[entry.new_fp_physical].value;
            if (entry.old_fp_physical != no_register)
                retired_fp_physical_.push_back(entry.old_fp_physical);
        }
        if (entry.new_physical != no_register) {
            architectural_[entry.architectural_destination] = physical_[entry.new_physical].value;
            if (entry.old_physical != 0) retired_physical_.push_back(entry.old_physical);
        }
        architectural_pc_ = entry.next_pc;
        ++stats_.retired;
        ++count;
        csrs_.set_counters(stats_.cycles, stats_.retired);
        u64 interrupt_cause = 0;
        if (!halted_ && csrs_.pending_interrupt(interrupt_cause)) {
            take_interrupt(interrupt_cause);
            return;
        }
    }
}

void OoOCore::reclaim_physical_registers() {
    for (auto it = retired_physical_.begin(); it != retired_physical_.end();) {
        const auto physical = *it;
        const bool referenced = std::any_of(stations_.begin(), stations_.end(),
            [physical](const ReservationEntry& station) {
                return (!station.source1_fp && station.source1 == physical) ||
                    (!station.source2_fp && station.source2 == physical);
            });
        if (!referenced) { free_physical_.push_back(physical); it = retired_physical_.erase(it); }
        else ++it;
    }
    for (auto it = retired_fp_physical_.begin(); it != retired_fp_physical_.end();) {
        const auto physical = *it;
        const bool referenced = std::any_of(stations_.begin(), stations_.end(),
            [physical](const ReservationEntry& station) {
                return (station.source1_fp && station.source1 == physical) ||
                    (station.source2_fp && station.source2 == physical);
            });
        if (!referenced) { free_fp_physical_.push_back(physical); it = retired_fp_physical_.erase(it); }
        else ++it;
    }
}

void OoOCore::recover_branch() {
    if (!recovery_pending_) return;
    auto branch = std::find_if(rob_.begin(), rob_.end(), [&](const ReorderEntry& entry) {
        return entry.sequence == recovery_sequence_;
    });
    if (branch == rob_.end())
        throw Error(ErrorCode::SimulationError, "OoO branch recovery lost its ROB entry");
    rename_map_ = branch->rename_checkpoint;
    fp_rename_map_ = branch->fp_rename_checkpoint;
    // Link-register writes belong to the branch itself, not the squashed path.
    if (branch->new_physical != no_register)
        rename_map_[branch->architectural_destination] = branch->new_physical;
    if (branch->new_fp_physical != no_register)
        fp_rename_map_[branch->architectural_fp_destination] = branch->new_fp_physical;
    const auto first_younger = std::next(branch);
    for (auto it = first_younger; it != rob_.end(); ++it) {
        if (it->new_physical != no_register)
            free_physical_.push_back(it->new_physical);
        if (it->new_fp_physical != no_register)
            free_fp_physical_.push_back(it->new_fp_physical);
        ++stats_.squashed_instructions;
    }
    rob_.erase(first_younger, rob_.end());
    load_store_queue_.erase(std::remove_if(load_store_queue_.begin(), load_store_queue_.end(),
        [&](const LoadStoreEntry& entry) { return entry.sequence > recovery_sequence_; }), load_store_queue_.end());
    stations_.erase(std::remove_if(stations_.begin(), stations_.end(), [&](const ReservationEntry& station) {
        return station.rob_index > recovery_sequence_;
    }), stations_.end());
    executing_.erase(std::remove_if(executing_.begin(), executing_.end(), [&](const Executing& operation) {
        return operation.operation.rob_index > recovery_sequence_;
    }), executing_.end());
    pc_ = recovery_target_;
    halt_dispatched_ = false;
    ++stats_.branch_mispredictions;
    recovery_pending_ = false;
}

void OoOCore::take_interrupt(u64 cause) {
    const address_t fault_pc = static_cast<address_t>(architectural_pc_);
    const address_t target = csrs_.enter_interrupt(cause, fault_pc);
    OoOTrapCause trap_cause = OoOTrapCause::MachineExternalInterrupt;
    if (cause == 3) trap_cause = OoOTrapCause::MachineSoftwareInterrupt;
    else if (cause == 7) trap_cause = OoOTrapCause::MachineTimerInterrupt;
    trap_ = {true, fault_pc, trap_cause, 0, true, cause};
    flush_speculation();
    const auto target_it = std::lower_bound(instruction_pcs_.begin(), instruction_pcs_.end(), target);
    if ((target & static_cast<u64>(instruction_alignment_ - 1U)) != 0 ||
        target_it == instruction_pcs_.end() || *target_it != target) {
        pc_ = program_.size();
        architectural_pc_ = target;
        halted_ = true;
    } else {
        pc_ = static_cast<std::size_t>(target_it - instruction_pcs_.begin());
        architectural_pc_ = target;
    }
}

void OoOCore::tick() {
    if (halted_) return;
    ++stats_.cycles;
    csrs_.set_counters(stats_.cycles, stats_.retired);
    retire();
    if (halted_) return;
    // Sample pending interrupts at an empty-ROB boundary; retirement also
    // samples after each committed instruction to flush younger speculation.
    if (rob_.empty()) {
        u64 cause = 0;
        if (csrs_.pending_interrupt(cause)) {
            take_interrupt(cause);
            csrs_.set_counters(stats_.cycles, stats_.retired);
            return;
        }
    }
    execute();
    recover_branch();
    issue();
    reclaim_physical_registers();
    dispatch();
    csrs_.set_counters(stats_.cycles, stats_.retired);
    if (halted_) return;
    if (drained()) halted_ = true;
}

void OoOCore::run(cycle_t max_cycles) {
    cycle_t elapsed = 0;
    while (!halted_) {
        if (max_cycles != 0 && elapsed >= max_cycles)
            throw Error(ErrorCode::SimulationError, "Out-of-order core cycle limit exceeded");
        tick();
        ++elapsed;
    }
}

} // namespace rvlabs::cpu
