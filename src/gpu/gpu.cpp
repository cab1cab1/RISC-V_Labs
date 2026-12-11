#include "rvlabs/gpu/gpu.hpp"
#include "rvlabs/common/errors.hpp"

#include <bit>
#include <algorithm>
#include <stdexcept>
#include <set>

namespace rvlabs::gpu {

u32 Lane::read_register(u8 index) const {
    if (index >= REGISTER_COUNT) throw std::out_of_range("GPU register index out of range");
    return index == 0 ? 0U : registers[index];
}

void Lane::write_register(u8 index, u32 value) {
    if (index >= REGISTER_COUNT) throw std::out_of_range("GPU register index out of range");
    if (index != 0) registers[index] = value;
}

address_t Lane::read_address_register(u8 index) const {
    if (index >= REGISTER_COUNT) throw std::out_of_range("GPU address register index out of range");
    return index == 0 ? address_t{0} : address_registers[index];
}

void Lane::write_address_register(u8 index, address_t value) {
    if (index >= REGISTER_COUNT) throw std::out_of_range("GPU address register index out of range");
    if (index != 0) address_registers[index] = value;
}

void Lane::reset() noexcept {
    active = true;
    execution_mask = 0;
    predicate = 0;
    registers.fill(0);
    address_registers.fill(0);
}

Warp::Warp() { reset(); }

void Warp::reset() noexcept {
    active_mask_.set();
    for (std::size_t index = 0; index < SIZE; ++index) {
        lanes_[index].id = static_cast<u32>(index);
        lanes_[index].reset();
    }
}

Lane& Warp::lane(std::size_t index) {
    if (index >= SIZE) throw std::out_of_range("Warp lane index out of range");
    return lanes_[index];
}

const Lane& Warp::lane(std::size_t index) const {
    if (index >= SIZE) throw std::out_of_range("Warp lane index out of range");
    return lanes_[index];
}

void Warp::set_active(std::size_t index, bool active) {
    if (index >= SIZE) throw std::out_of_range("Warp lane index out of range");
    lanes_[index].active = active;
    active_mask_.set(index, active);
}

bool Warp::complete() const noexcept {
    return active_mask_.none();
}

u64 Warp::execute(const Instruction& instruction) {
    u64 memory_operations = 0;
    u64 memory_transactions = 0;
    return execute(instruction, nullptr, memory_operations, memory_transactions);
}

u64 Warp::execute(const Instruction& instruction, memory::Memory* memory,
                  u64& memory_operations, u64& memory_transactions) {
    const auto valid_register = [](u8 index) { return index < Lane::REGISTER_COUNT; };
    switch (instruction.opcode) {
    case Opcode::MoveImmediate:
        if (!valid_register(instruction.rd))
            throw DecodeError("Invalid destination register in GPU immediate instruction");
        break;
    case Opcode::AddImmediate:
        if (!valid_register(instruction.rd) || !valid_register(instruction.rs1))
            throw DecodeError("Invalid register in GPU immediate instruction");
        break;
    case Opcode::Add: case Opcode::Subtract: case Opcode::Multiply:
    case Opcode::BitAnd: case Opcode::BitOr: case Opcode::BitXor:
    case Opcode::ShiftLeft: case Opcode::ShiftRightLogical:
    case Opcode::ShiftRightArithmetic: case Opcode::SetLessThanSigned:
    case Opcode::SetLessThanUnsigned:
        if (!valid_register(instruction.rd) || !valid_register(instruction.rs1) ||
            !valid_register(instruction.rs2))
            throw DecodeError("Invalid register in GPU register instruction");
        break;
    case Opcode::Load32:
        if (!valid_register(instruction.rd) || !valid_register(instruction.rs1))
            throw DecodeError("Invalid register in GPU load instruction");
        if (memory == nullptr)
            throw Error(ErrorCode::IllegalOperation, "GPU load requires shared memory");
        break;
    case Opcode::Store32:
        if (!valid_register(instruction.rs1) || !valid_register(instruction.rs2))
            throw DecodeError("Invalid register in GPU store instruction");
        if (memory == nullptr)
            throw Error(ErrorCode::IllegalOperation, "GPU store requires shared memory");
        break;
    case Opcode::Nop: case Opcode::Halt: break;
    default: throw DecodeError("Unknown GPU opcode");
    }

    std::array<address_t, SIZE> addresses{};
    std::set<u64> sectors;
    if (instruction.opcode == Opcode::Load32 || instruction.opcode == Opcode::Store32) {
        for (std::size_t index = 0; index < SIZE; ++index) {
            if (!active_mask_.test(index)) continue;
            const address_t address = lanes_[index].read_address_register(instruction.rs1) +
                static_cast<address_t>(instruction.immediate);
            // Preflight every active lane before mutating memory or registers.
            (void)memory->read32(address);
            addresses[index] = address;
            sectors.insert(address / 128U);
        }
        memory_transactions += static_cast<u64>(sectors.size());
    }

    u64 operations = 0;
    for (std::size_t index = 0; index < SIZE; ++index) {
        if (!active_mask_.test(index)) continue;
        ++operations;
        Lane& current = lanes_[index];
        u32 lhs = 0;
        u32 rhs = 0;
        switch (instruction.opcode) {
        case Opcode::AddImmediate:
            lhs = current.read_register(instruction.rs1);
            break;
        case Opcode::Add: case Opcode::Subtract: case Opcode::Multiply:
        case Opcode::BitAnd: case Opcode::BitOr: case Opcode::BitXor:
        case Opcode::ShiftLeft: case Opcode::ShiftRightLogical:
        case Opcode::ShiftRightArithmetic: case Opcode::SetLessThanSigned:
        case Opcode::SetLessThanUnsigned:
            lhs = current.read_register(instruction.rs1);
            rhs = current.read_register(instruction.rs2);
            break;
        case Opcode::Store32:
            rhs = current.read_register(instruction.rs2);
            break;
        default: break;
        }
        u32 result = 0;
        bool writes_result = true;

        switch (instruction.opcode) {
        case Opcode::Nop: writes_result = false; break;
        case Opcode::MoveImmediate: result = static_cast<u32>(instruction.immediate); break;
        case Opcode::AddImmediate: result = lhs + static_cast<u32>(instruction.immediate); break;
        case Opcode::Add: result = lhs + rhs; break;
        case Opcode::Subtract: result = lhs - rhs; break;
        case Opcode::Multiply: result = lhs * rhs; break;
        case Opcode::BitAnd: result = lhs & rhs; break;
        case Opcode::BitOr: result = lhs | rhs; break;
        case Opcode::BitXor: result = lhs ^ rhs; break;
        case Opcode::ShiftLeft: result = lhs << (rhs & 31U); break;
        case Opcode::ShiftRightLogical: result = lhs >> (rhs & 31U); break;
        case Opcode::ShiftRightArithmetic:
            result = static_cast<u32>(std::bit_cast<i32>(lhs) >> (rhs & 31U));
            break;
        case Opcode::SetLessThanSigned:
            result = std::bit_cast<i32>(lhs) < std::bit_cast<i32>(rhs) ? 1U : 0U;
            break;
        case Opcode::SetLessThanUnsigned: result = lhs < rhs ? 1U : 0U; break;
        case Opcode::Load32:
            result = memory->read32(addresses[index]);
            ++memory_operations;
            break;
        case Opcode::Store32:
            memory->write32(addresses[index], rhs);
            writes_result = false;
            ++memory_operations;
            break;
        case Opcode::Halt:
            writes_result = false;
            set_active(index, false);
            break;
        }
        if (writes_result) current.write_register(instruction.rd, result);
    }
    return operations;
}

GPU::GPU(std::size_t warp_count) : warps_(warp_count) { reset(); }

void GPU::reset() {
    cycles_ = 0;
    stats_ = {};
    for (auto& current_warp : warps_) current_warp.reset();
}

void GPU::tick() { ++cycles_; }

void GPU::run(const std::vector<Instruction>& program, cycle_t max_cycles) {
    run_impl(program, nullptr, max_cycles);
}

void GPU::run(const std::vector<Instruction>& program, memory::Memory& memory,
              cycle_t max_cycles) {
    run_impl(program, &memory, max_cycles);
}

void GPU::run_impl(const std::vector<Instruction>& program, memory::Memory* memory,
                   cycle_t max_cycles) {
    cycles_ = 0;
    stats_ = {};
    for (const Instruction& instruction : program) {
        if (max_cycles != 0 && cycles_ >= max_cycles)
            throw Error(ErrorCode::SimulationError, "GPU cycle limit reached before program completion");
        for (auto& current_warp : warps_) {
            if (!current_warp.complete()) {
                u64 memory_operations = 0;
                u64 memory_transactions = 0;
                stats_.active_lane_operations += current_warp.execute(
                    instruction, memory, memory_operations, memory_transactions);
                stats_.memory_operations += memory_operations;
                stats_.memory_transactions += memory_transactions;
            }
        }
        ++stats_.instructions;
        tick();
        if (!warps_.empty() && std::all_of(warps_.begin(), warps_.end(),
            [](const Warp& current) { return current.complete(); }))
            break;
    }
}

Warp& GPU::warp(std::size_t index) { return warps_.at(index); }
const Warp& GPU::warp(std::size_t index) const { return warps_.at(index); }

} // namespace rvlabs::gpu
