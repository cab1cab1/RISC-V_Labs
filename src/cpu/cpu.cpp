#include "rvlabs/cpu/cpu.hpp"
#include "rvlabs/cpu/alu.hpp"
#include "rvlabs/common/errors.hpp"
#include <stdexcept>

namespace rvlabs::cpu {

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

Instruction Decoder::decode(u32 raw) const {
    Instruction instruction{};
    instruction.raw = raw;
    return instruction;
}

u64 ALU::execute(Opcode operation, u64 lhs, u64 rhs) {
    switch (operation) {
    case Opcode::Add:
    case Opcode::Addi: return lhs + rhs;
    case Opcode::Sub: return lhs - rhs;
    case Opcode::And:
    case Opcode::Andi: return lhs & rhs;
    case Opcode::Or:
    case Opcode::Ori: return lhs | rhs;
    case Opcode::Xor:
    case Opcode::Xori: return lhs ^ rhs;
    case Opcode::Sll:
    case Opcode::Slli: return lhs << (rhs & 63U);
    case Opcode::Srl:
    case Opcode::Srli: return lhs >> (rhs & 63U);
    case Opcode::Slt:
    case Opcode::Slti: return static_cast<i64>(lhs) < static_cast<i64>(rhs) ? 1U : 0U;
    case Opcode::Sltu:
    case Opcode::Sltiu: return lhs < rhs ? 1U : 0U;
    default: throw DecodeError("Unsupported operation passed to the ALU");
    }
}

CPU::CPU(memory::Memory& memory) : memory_(memory) {
    reset();
}

void CPU::reset() {
    registers_.reset();
    pc_ = 0;
    halted_ = false;
    instructions_executed_ = 0;
}

void CPU::step() {
    if (halted_) return;
    const u32 raw = memory_.read32(pc_);
    const Instruction instruction = decoder_.decode(raw);
    if (!instruction.valid()) {
        throw DecodeError("RV64I instruction decoding is not implemented yet");
    }
    ++instructions_executed_;
    pc_ += 4;
}

void CPU::run(cycle_t max_instructions) {
    cycle_t executed = 0;
    while (!halted_ && (max_instructions == 0 || executed < max_instructions)) {
        step();
        ++executed;
    }
}

} // namespace rvlabs::cpu
