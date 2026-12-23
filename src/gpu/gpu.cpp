#include "rvlabs/gpu/gpu.hpp"
#include "rvlabs/simulation/scheduler.hpp"
#include "rvlabs/common/errors.hpp"
#include "rvlabs/memory/cache.hpp"

#include <bit>
#include <algorithm>
#include <stdexcept>
#include <set>
#include <limits>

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

const Vector128& Lane::read_vector_register(u8 index) const {
    if (index >= REGISTER_COUNT) throw std::out_of_range("GPU vector register index out of range");
    static const Vector128 zero{};
    return index == 0 ? zero : vector_registers[index];
}

void Lane::write_vector_register(u8 index, const Vector128& value) {
    if (index >= REGISTER_COUNT) throw std::out_of_range("GPU vector register index out of range");
    if (index != 0) vector_registers[index] = value;
}

void Lane::reset() noexcept {
    active = true;
    execution_mask = 0;
    predicate = 0;
    registers.fill(0);
    address_registers.fill(0);
    vector_registers.fill(Vector128{});
}

Warp::Warp() { reset(); }

void Warp::reset() noexcept {
    active_mask_.set();
    divergence_stack_.clear();
    program_counter_ = 0;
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
    return active_mask_.none() && divergence_stack_.empty();
}

void Warp::begin_program() noexcept {
    program_counter_ = 0;
    divergence_stack_.clear();
}

void Warp::retire_lanes(const ActiveMask& mask) noexcept {
    const ActiveMask survivors = ~mask;
    for (auto& frame : divergence_stack_) {
        frame.original_mask &= survivors;
        frame.alternate_mask &= survivors;
    }
}

bool Warp::step(const std::vector<Instruction>& program, memory::Memory* memory,
                StepStatistics& statistics, std::size_t bank_count, std::size_t bank_ports,
                memory::Cache* global_cache, memory::Memory* shared_memory) {
    statistics = {};
    if (complete()) return false;

    if (active_mask_.none() && !divergence_stack_.empty())
        program_counter_ = divergence_stack_.back().reconverge_pc;

    while (!divergence_stack_.empty() &&
           program_counter_ == divergence_stack_.back().reconverge_pc) {
        DivergenceFrame& frame = divergence_stack_.back();
        if (!frame.executing_alternate) {
            frame.executing_alternate = true;
            active_mask_ = frame.alternate_mask;
            program_counter_ = frame.alternate_pc;
            if (active_mask_.any()) break;
            program_counter_ = frame.reconverge_pc;
            active_mask_ = frame.original_mask;
            divergence_stack_.pop_back();
        } else {
            active_mask_ = frame.original_mask;
            divergence_stack_.pop_back();
            if (active_mask_.none() && !divergence_stack_.empty())
                program_counter_ = divergence_stack_.back().reconverge_pc;
        }
    }

    if (active_mask_.none()) return false;
    if (program_counter_ >= program.size()) {
        const ActiveMask completed = active_mask_;
        active_mask_.reset();
        for (std::size_t index = 0; index < SIZE; ++index)
            if (completed.test(index)) lanes_[index].active = false;
        retire_lanes(completed);
        if (!divergence_stack_.empty())
            program_counter_ = divergence_stack_.back().reconverge_pc;
        return false;
    }

    const Instruction& instruction = program[program_counter_];
    if (instruction.opcode == Opcode::BranchIfZero ||
        instruction.opcode == Opcode::BranchIfNonZero) {
        if (instruction.rs1 >= Lane::REGISTER_COUNT)
            throw DecodeError("Invalid source register in GPU branch");
        const i64 target_signed = instruction.immediate;
        if (target_signed < 0 || static_cast<u64>(target_signed) >= program.size() ||
            static_cast<u64>(target_signed) >= instruction.reconverge_pc ||
            instruction.reconverge_pc <= program_counter_ ||
            instruction.reconverge_pc > program.size())
            throw DecodeError("Invalid GPU branch target or reconvergence point");

        ActiveMask taken_mask;
        for (std::size_t index = 0; index < SIZE; ++index) {
            if (!active_mask_.test(index)) continue;
            const bool is_zero = lanes_[index].read_register(instruction.rs1) == 0;
            const bool take = instruction.opcode == Opcode::BranchIfZero ? is_zero : !is_zero;
            taken_mask.set(index, take);
        }
        const ActiveMask fallthrough_mask = active_mask_ & ~taken_mask;
        statistics.active_lane_operations = static_cast<u64>(active_mask_.count());
        if (taken_mask.any() && fallthrough_mask.any()) {
            divergence_stack_.push_back({
                instruction.reconverge_pc,
                static_cast<u32>(target_signed),
                active_mask_,
                taken_mask,
                false
            });
            active_mask_ = fallthrough_mask;
            ++statistics.divergent_branches;
            ++program_counter_;
        } else if (taken_mask.any()) {
            program_counter_ = static_cast<u32>(target_signed);
        } else {
            ++program_counter_;
        }
        return true;
    }

    if (instruction.opcode == Opcode::Jump) {
        const i64 target_signed = instruction.immediate;
        if (target_signed < 0 || static_cast<u64>(target_signed) > program.size())
            throw DecodeError("Invalid GPU jump target");
        program_counter_ = static_cast<u32>(target_signed);
        return true;
    }

    const ActiveMask executing_mask = active_mask_;
    statistics.active_lane_operations = execute(
        instruction, memory, statistics.memory_operations,
        statistics.memory_transactions, statistics.memory_bank_conflicts, bank_count, bank_ports,
        global_cache, statistics.memory_access_latency, shared_memory);
    if (instruction.opcode == Opcode::Load32 || instruction.opcode == Opcode::Store32 ||
        instruction.opcode == Opcode::LoadVector128 || instruction.opcode == Opcode::StoreVector128)
        statistics.global_memory_transactions = statistics.memory_transactions;
    else if (instruction.opcode == Opcode::LoadShared32 || instruction.opcode == Opcode::StoreShared32 ||
             instruction.opcode == Opcode::LoadSharedVector128 ||
             instruction.opcode == Opcode::StoreSharedVector128)
        statistics.shared_memory_transactions = statistics.memory_transactions;
    ++program_counter_;
    if (instruction.opcode == Opcode::Halt) {
        retire_lanes(executing_mask);
        if (active_mask_.none() && !divergence_stack_.empty())
            program_counter_ = divergence_stack_.back().reconverge_pc;
    }
    return true;
}

u64 Warp::execute(const Instruction& instruction) {
    u64 memory_operations = 0;
    u64 memory_transactions = 0;
    u64 memory_bank_conflicts = 0;
    return execute(instruction, nullptr, memory_operations, memory_transactions,
        memory_bank_conflicts);
}

u64 Warp::execute(const Instruction& instruction, memory::Memory* memory,
                  u64& memory_operations, u64& memory_transactions) {
    u64 memory_bank_conflicts = 0;
    return execute(instruction, memory, memory_operations, memory_transactions,
        memory_bank_conflicts);
}

u64 Warp::execute(const Instruction& instruction, memory::Memory* memory,
                  u64& memory_operations, u64& memory_transactions,
                  u64& memory_bank_conflicts, std::size_t bank_count, std::size_t bank_ports) {
    cycle_t ignored_latency = 0;
    return execute(instruction, memory, memory_operations, memory_transactions,
        memory_bank_conflicts, bank_count, bank_ports, nullptr, ignored_latency, nullptr);
}

u64 Warp::execute(const Instruction& instruction, memory::Memory* memory,
                  u64& memory_operations, u64& memory_transactions,
                  u64& memory_bank_conflicts, std::size_t bank_count, std::size_t bank_ports,
                  memory::Cache* global_cache, cycle_t& memory_access_latency,
                  memory::Memory* shared_memory) {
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
    case Opcode::VectorAdd: case Opcode::VectorSubtract: case Opcode::VectorMultiply:
    case Opcode::VectorBitAnd: case Opcode::VectorBitOr: case Opcode::VectorBitXor:
    case Opcode::VectorShiftLeft: case Opcode::VectorShiftRightLogical:
    case Opcode::VectorShiftRightArithmetic:
        if (!valid_register(instruction.rd) || !valid_register(instruction.rs1) ||
            !valid_register(instruction.rs2))
            throw DecodeError("Invalid register in GPU vector instruction");
        break;
    case Opcode::Load32:
        if (!valid_register(instruction.rd) || !valid_register(instruction.rs1))
            throw DecodeError("Invalid register in GPU load instruction");
        if (memory == nullptr)
            throw Error(ErrorCode::IllegalOperation, "GPU load requires global memory");
        break;
    case Opcode::Store32:
        if (!valid_register(instruction.rs1) || !valid_register(instruction.rs2))
            throw DecodeError("Invalid register in GPU store instruction");
        if (memory == nullptr)
            throw Error(ErrorCode::IllegalOperation, "GPU store requires shared memory");
        break;
    case Opcode::LoadVector128:
        if (!valid_register(instruction.rd) || !valid_register(instruction.rs1))
            throw DecodeError("Invalid register in GPU vector load instruction");
        if (memory == nullptr)
            throw Error(ErrorCode::IllegalOperation, "GPU vector load requires global memory");
        break;
    case Opcode::StoreVector128:
        if (!valid_register(instruction.rs1) || !valid_register(instruction.rs2))
            throw DecodeError("Invalid register in GPU vector store instruction");
        if (memory == nullptr)
            throw Error(ErrorCode::IllegalOperation, "GPU vector store requires global memory");
        break;
    case Opcode::LoadShared32: case Opcode::LoadSharedVector128:
        if (!valid_register(instruction.rd) || !valid_register(instruction.rs1))
            throw DecodeError("Invalid register in GPU shared-memory load instruction");
        if (shared_memory == nullptr)
            throw Error(ErrorCode::IllegalOperation, "GPU shared-memory load requires a compute-unit scratchpad");
        break;
    case Opcode::StoreShared32: case Opcode::StoreSharedVector128:
        if (!valid_register(instruction.rs1) || !valid_register(instruction.rs2))
            throw DecodeError("Invalid register in GPU shared-memory store instruction");
        if (shared_memory == nullptr)
            throw Error(ErrorCode::IllegalOperation, "GPU shared-memory store requires a compute-unit scratchpad");
        break;
    case Opcode::BranchIfZero: case Opcode::BranchIfNonZero: case Opcode::Jump:
        throw DecodeError("GPU control flow must execute through the warp scheduler");
    case Opcode::Nop: case Opcode::Halt: break;
    default: throw DecodeError("Unknown GPU opcode");
    }

    std::array<address_t, SIZE> addresses{};
    std::set<u64> sectors;
    if (bank_count == 0 || bank_ports == 0)
        throw Error(ErrorCode::InvalidConfiguration, "GPU shared-memory bank count and port count must be non-zero");
    std::vector<std::set<u64>> bank_words(bank_count);
    const bool vector_memory = instruction.opcode == Opcode::LoadVector128 ||
        instruction.opcode == Opcode::StoreVector128 ||
        instruction.opcode == Opcode::LoadSharedVector128 ||
        instruction.opcode == Opcode::StoreSharedVector128;
    const bool shared_memory_access = instruction.opcode == Opcode::LoadShared32 ||
        instruction.opcode == Opcode::StoreShared32 ||
        instruction.opcode == Opcode::LoadSharedVector128 ||
        instruction.opcode == Opcode::StoreSharedVector128;
    const bool memory_access = instruction.opcode == Opcode::Load32 ||
        instruction.opcode == Opcode::Store32 || instruction.opcode == Opcode::LoadShared32 ||
        instruction.opcode == Opcode::StoreShared32 || vector_memory;
    if (memory_access) {
        for (std::size_t index = 0; index < SIZE; ++index) {
            if (!active_mask_.test(index)) continue;
            const address_t base = lanes_[index].read_address_register(instruction.rs1) +
                static_cast<address_t>(instruction.immediate);
            addresses[index] = base;
            const std::size_t words = vector_memory ? Vector128::LANE_COUNT : 1U;
            for (std::size_t element = 0; element < words; ++element) {
                const address_t address = base + static_cast<address_t>(element * sizeof(u32));
                // Validate the complete warp request before mutating memory or registers.
                if (shared_memory_access) (void)shared_memory->read32(address);
                else if (global_cache != nullptr) global_cache->validate(address, sizeof(u32));
                else (void)memory->read32(address);
                sectors.insert(address / 128U);
                bank_words[static_cast<std::size_t>((address / 4U) % bank_count)].insert(address / 4U);
            }
        }
        memory_transactions += static_cast<u64>(sectors.size());
        for (const auto& words : bank_words) {
            if (words.size() > bank_ports)
                memory_bank_conflicts += static_cast<u64>((words.size() - 1U) / bank_ports);
        }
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
        case Opcode::StoreVector128: case Opcode::StoreSharedVector128:
        case Opcode::LoadShared32: case Opcode::LoadSharedVector128:
            break;
        case Opcode::StoreShared32:
            rhs = current.read_register(instruction.rs2);
            break;
        default: break;
        }
        u32 result = 0;
        bool writes_result = true;
        Vector128 vector_result{};
        Vector128 vector_lhs{};
        Vector128 vector_rhs{};
        const bool uses_vector_registers =
            instruction.opcode == Opcode::VectorAdd ||
            instruction.opcode == Opcode::VectorSubtract ||
            instruction.opcode == Opcode::VectorMultiply ||
            instruction.opcode == Opcode::VectorBitAnd ||
            instruction.opcode == Opcode::VectorBitOr ||
            instruction.opcode == Opcode::VectorBitXor ||
            instruction.opcode == Opcode::VectorShiftLeft ||
            instruction.opcode == Opcode::VectorShiftRightLogical ||
            instruction.opcode == Opcode::VectorShiftRightArithmetic ||
            instruction.opcode == Opcode::StoreVector128 ||
            instruction.opcode == Opcode::StoreSharedVector128;
        if (uses_vector_registers) {
            vector_lhs = current.read_vector_register(instruction.rs1);
            vector_rhs = current.read_vector_register(instruction.rs2);
        }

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
        case Opcode::VectorAdd:
        case Opcode::VectorSubtract:
        case Opcode::VectorMultiply:
        case Opcode::VectorBitAnd:
        case Opcode::VectorBitOr:
        case Opcode::VectorBitXor:
        case Opcode::VectorShiftLeft:
        case Opcode::VectorShiftRightLogical:
        case Opcode::VectorShiftRightArithmetic:
            for (std::size_t element = 0; element < Vector128::LANE_COUNT; ++element) {
                const u32 a = vector_lhs[element];
                const u32 b = vector_rhs[element];
                switch (instruction.opcode) {
                case Opcode::VectorAdd: vector_result[element] = a + b; break;
                case Opcode::VectorSubtract: vector_result[element] = a - b; break;
                case Opcode::VectorMultiply: vector_result[element] = a * b; break;
                case Opcode::VectorBitAnd: vector_result[element] = a & b; break;
                case Opcode::VectorBitOr: vector_result[element] = a | b; break;
                case Opcode::VectorBitXor: vector_result[element] = a ^ b; break;
                case Opcode::VectorShiftLeft: vector_result[element] = a << (b & 31U); break;
                case Opcode::VectorShiftRightLogical: vector_result[element] = a >> (b & 31U); break;
                case Opcode::VectorShiftRightArithmetic:
                    vector_result[element] = static_cast<u32>(std::bit_cast<i32>(a) >> (b & 31U));
                    break;
                default: break;
                }
            }
            current.write_vector_register(instruction.rd, vector_result);
            writes_result = false;
            break;
        case Opcode::Load32:
            if (global_cache != nullptr) {
                const auto access = global_cache->read32(addresses[index]);
                result = access.value;
                memory_access_latency = std::max(memory_access_latency, access.latency);
            } else result = memory->read32(addresses[index]);
            ++memory_operations;
            break;
        case Opcode::Store32:
            if (global_cache != nullptr)
                memory_access_latency = std::max(memory_access_latency,
                    global_cache->write32(addresses[index], rhs));
            else memory->write32(addresses[index], rhs);
            writes_result = false;
            ++memory_operations;
            break;
        case Opcode::LoadShared32:
            result = shared_memory->read32(addresses[index]);
            ++memory_operations;
            break;
        case Opcode::StoreShared32:
            shared_memory->write32(addresses[index], rhs);
            writes_result = false;
            ++memory_operations;
            break;
        case Opcode::LoadVector128: case Opcode::LoadSharedVector128: {
            memory::Memory* target_memory = instruction.opcode == Opcode::LoadSharedVector128
                ? shared_memory : memory;
            Vector128 loaded{};
            for (std::size_t element = 0; element < Vector128::LANE_COUNT; ++element) {
                const address_t address = addresses[index] + static_cast<address_t>(element * sizeof(u32));
                if (instruction.opcode == Opcode::LoadSharedVector128)
                    loaded[element] = target_memory->read32(address);
                else if (global_cache != nullptr) {
                    const auto access = global_cache->read32(address);
                    loaded[element] = access.value;
                    memory_access_latency = std::max(memory_access_latency, access.latency);
                } else loaded[element] = target_memory->read32(address);
                ++memory_operations;
            }
            current.write_vector_register(instruction.rd, loaded);
            writes_result = false;
            break;
        }
        case Opcode::StoreVector128: case Opcode::StoreSharedVector128:
            for (std::size_t element = 0; element < Vector128::LANE_COUNT; ++element) {
                const address_t address = addresses[index] + static_cast<address_t>(element * sizeof(u32));
                if (instruction.opcode == Opcode::StoreSharedVector128)
                    shared_memory->write32(address, vector_rhs[element]);
                else if (global_cache != nullptr)
                    memory_access_latency = std::max(memory_access_latency,
                        global_cache->write32(address, vector_rhs[element]));
                else memory->write32(address, vector_rhs[element]);
                ++memory_operations;
            }
            writes_result = false;
            break;
        case Opcode::BranchIfZero: case Opcode::BranchIfNonZero: case Opcode::Jump:
            writes_result = false;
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
    warp_stall_cycles_.assign(warps_.size(), 0);
    resident_warps_.assign(warps_.size(), false);
    compute_unit_resident_counts_.assign(compute_unit_count_, 0);
    next_warp_for_compute_unit_.assign(compute_unit_count_, 0);
    outstanding_memory_requests_.clear();
    next_warp_ = 0;
    for (auto& current_warp : warps_) current_warp.reset();
}

void GPU::set_shared_memory_banks(std::size_t banks) {
    if (banks == 0) throw Error(ErrorCode::InvalidConfiguration, "GPU must have at least one shared-memory bank");
    shared_memory_banks_ = banks;
}
void GPU::set_shared_memory_bank_ports(std::size_t ports) {
    if (ports == 0) throw Error(ErrorCode::InvalidConfiguration, "GPU must have at least one bank port");
    shared_memory_bank_ports_ = ports;
}
void GPU::set_warp_issue_width(std::size_t width) {
    if (width == 0) throw Error(ErrorCode::InvalidConfiguration, "GPU warp issue width must be non-zero");
    warp_issue_width_ = width;
}
void GPU::set_compute_unit_count(std::size_t count) {
    if (count == 0) throw Error(ErrorCode::InvalidConfiguration, "GPU must have at least one compute unit");
    compute_unit_count_ = count;
}
void GPU::set_max_resident_warps_per_compute_unit(std::size_t count) {
    if (count == 0) throw Error(ErrorCode::InvalidConfiguration, "Compute units must support at least one resident warp");
    max_resident_warps_per_compute_unit_ = count;
}
void GPU::set_register_file_registers_per_compute_unit(std::size_t count) {
    if (count < Warp::SIZE * Lane::REGISTER_COUNT)
        throw Error(ErrorCode::InvalidConfiguration, "Register file must hold at least one complete warp");
    register_file_registers_per_compute_unit_ = count;
}
void GPU::set_shared_memory_capacity_per_compute_unit(std::size_t bytes) {
    shared_memory_capacity_per_compute_unit_ = bytes;
    if (shared_memory_per_warp_ > bytes)
        throw Error(ErrorCode::InvalidConfiguration, "Per-warp shared-memory allocation exceeds compute-unit capacity");
}
void GPU::set_shared_memory_per_warp(std::size_t bytes) {
    if (bytes > shared_memory_capacity_per_compute_unit_)
        throw Error(ErrorCode::InvalidConfiguration, "Per-warp shared-memory allocation exceeds compute-unit capacity");
    shared_memory_per_warp_ = bytes;
}
void GPU::set_memory_request_queue_capacity(std::size_t requests) {
    if (requests == 0) throw Error(ErrorCode::InvalidConfiguration, "GPU memory request queue must have non-zero capacity");
    memory_request_queue_capacity_ = requests;
}
void GPU::set_memory_request_issue_width(std::size_t requests_per_cycle) {
    if (requests_per_cycle == 0)
        throw Error(ErrorCode::InvalidConfiguration, "GPU memory request issue width must be non-zero");
    memory_request_issue_width_ = requests_per_cycle;
}
void GPU::enable_global_cache(memory::CacheConfig config, memory::CachePolicy policy,
                              memory::ReplacementPolicy replacement) {
    global_cache_config_ = config;
    global_cache_policy_ = policy;
    global_cache_replacement_ = replacement;
    global_cache_enabled_ = true;
}

std::size_t GPU::resident_warp_limit_per_compute_unit() const {
    constexpr std::size_t registers_per_warp = Warp::SIZE * Lane::REGISTER_COUNT;
    std::size_t limit = std::min(max_resident_warps_per_compute_unit_,
        register_file_registers_per_compute_unit_ / registers_per_warp);
    if (shared_memory_per_warp_ != 0)
        limit = std::min(limit, shared_memory_capacity_per_compute_unit_ / shared_memory_per_warp_);
    return limit;
}

std::size_t GPU::memory_transaction_count(const Warp& current_warp,
                                          const Instruction& instruction) const {
    const bool vector_memory = instruction.opcode == Opcode::LoadVector128 ||
        instruction.opcode == Opcode::StoreVector128;
    if (instruction.opcode != Opcode::Load32 && instruction.opcode != Opcode::Store32 &&
        !vector_memory) return 0;
    std::set<address_t> sectors;
    const auto mask = current_warp.active_mask();
    for (std::size_t lane_index = 0; lane_index < Warp::SIZE; ++lane_index) {
        if (!mask.test(lane_index)) continue;
        const address_t base = current_warp.lane(lane_index).read_address_register(instruction.rs1) +
            static_cast<address_t>(instruction.immediate);
        const std::size_t words = vector_memory ? Vector128::LANE_COUNT : 1U;
        for (std::size_t element = 0; element < words; ++element)
            sectors.insert((base + static_cast<address_t>(element * sizeof(u32))) / 128U);
    }
    return sectors.size();
}

void GPU::refill_compute_units() {
    const std::size_t limit = resident_warp_limit_per_compute_unit();
    for (std::size_t cu = 0; cu < compute_unit_count_; ++cu) {
        for (std::size_t index = cu; index < warps_.size(); index += compute_unit_count_) {
            if (resident_warps_[index] && warps_[index].complete()) {
                resident_warps_[index] = false;
                --compute_unit_resident_counts_[cu];
            }
        }
        while (compute_unit_resident_counts_[cu] < limit &&
               next_warp_for_compute_unit_[cu] < warps_.size()) {
            const std::size_t index = next_warp_for_compute_unit_[cu];
            next_warp_for_compute_unit_[cu] += compute_unit_count_;
            if (warps_[index].complete()) continue;
            resident_warps_[index] = true;
            ++compute_unit_resident_counts_[cu];
            ++stats_.warp_launches;
        }
    }
}

void GPU::tick() { ++cycles_; }

void GPU::run(const std::vector<Instruction>& program, cycle_t max_cycles) {
    run_impl(program, nullptr, max_cycles, nullptr);
}

void GPU::run(const std::vector<Instruction>& program, memory::Memory& memory,
              cycle_t max_cycles) {
    run_impl(program, &memory, max_cycles, nullptr);
}

void GPU::run_scheduled(const std::vector<Instruction>& program, memory::Memory& memory,
                        simulation::Scheduler& scheduler, cycle_t max_cycles) {
    run_impl(program, &memory, max_cycles, &scheduler);
}

void GPU::run_impl(const std::vector<Instruction>& program, memory::Memory* memory,
                   cycle_t max_cycles, simulation::Scheduler* scheduler) {
    cycles_ = 0;
    stats_ = {};
    warp_stall_cycles_.assign(warps_.size(), 0);
    resident_warps_.assign(warps_.size(), false);
    compute_unit_resident_counts_.assign(compute_unit_count_, 0);
    next_warp_for_compute_unit_.assign(compute_unit_count_, 0);
    outstanding_memory_requests_.clear();
    next_warp_ = 0;
    if (resident_warp_limit_per_compute_unit() == 0)
        throw Error(ErrorCode::InvalidConfiguration, "GPU resource configuration cannot admit a resident warp");

    std::unique_ptr<memory::Cache> global_cache;
    if (global_cache_enabled_) {
        if (memory == nullptr)
            throw Error(ErrorCode::IllegalOperation, "GPU global cache requires a backing memory");
        global_cache = std::make_unique<memory::Cache>(*memory, global_cache_config_,
            global_cache_policy_, global_cache_replacement_);
    }

    std::vector<std::unique_ptr<memory::Memory>> shared_memories;
    shared_memories.reserve(compute_unit_count_);
    for (std::size_t cu = 0; cu < compute_unit_count_; ++cu)
        shared_memories.push_back(std::make_unique<memory::Memory>(shared_memory_capacity_per_compute_unit_));

    for (auto& current_warp : warps_) current_warp.begin_program();
    const std::size_t initial_limit = resident_warp_limit_per_compute_unit();
    for (std::size_t cu = 0; cu < compute_unit_count_; ++cu) {
        for (std::size_t slot = 0; slot < initial_limit; ++slot) {
            const std::size_t index = cu + slot * compute_unit_count_;
            if (index >= warps_.size()) break;
            resident_warps_[index] = true;
            ++compute_unit_resident_counts_[cu];
            ++stats_.warp_launches;
        }
        next_warp_for_compute_unit_[cu] = cu + initial_limit * compute_unit_count_;
    }

    while (!warps_.empty() && !std::all_of(warps_.begin(), warps_.end(),
        [](const Warp& current) { return current.complete(); })) {
        if (max_cycles != 0 && cycles_ >= max_cycles)
            throw Error(ErrorCode::SimulationError, "GPU cycle limit reached before program completion");

        refill_compute_units();
        u64 completed_this_cycle = 0;
        outstanding_memory_requests_.erase(
            std::remove_if(outstanding_memory_requests_.begin(), outstanding_memory_requests_.end(),
                [&](const auto& request) {
                    if (request.first > cycles_) return false;
                    ++completed_this_cycle;
                    if (trace_ != nullptr)
                        trace_->record({cycles_, "gpu", "global_memory_complete",
                            std::numeric_limits<u32>::max(), static_cast<u32>(request.second), 0, 0, 1});
                    return true;
                }), outstanding_memory_requests_.end());
        stats_.memory_requests_completed += completed_this_cycle;

        u64 resident_this_cycle = 0;
        u64 active_compute_units = 0;
        for (const std::size_t count : compute_unit_resident_counts_) {
            resident_this_cycle += count;
            if (count != 0) ++active_compute_units;
        }
        stats_.resident_warp_cycles += resident_this_cycle;
        stats_.compute_unit_active_cycles += active_compute_units;
        stats_.max_resident_warps = std::max(stats_.max_resident_warps, resident_this_cycle);

        bool issued_this_cycle = false;
        std::size_t issued_warps = 0;
        std::size_t memory_requests_issued_this_cycle = 0;
        const std::size_t issue_limit = warp_issue_width_ == 0 ? warps_.size() : warp_issue_width_;
        const std::size_t start_warp = next_warp_;
        for (std::size_t offset = 0; offset < warps_.size() && issued_warps < issue_limit; ++offset) {
            const std::size_t warp_index = (start_warp + offset) % warps_.size();
            auto& current_warp = warps_[warp_index];
            if (!resident_warps_[warp_index] || current_warp.complete()) continue;
            if (warp_stall_cycles_[warp_index] != 0) {
                --warp_stall_cycles_[warp_index];
                ++stats_.memory_stall_cycles;
                continue;
            }

            const u32 instruction_pc = current_warp.program_counter();
            std::size_t requested_transactions = 0;
            if (instruction_pc < program.size())
                requested_transactions = memory_transaction_count(current_warp, program[instruction_pc]);
            if (requested_transactions != 0 &&
                (outstanding_memory_requests_.size() >= memory_request_queue_capacity_ ||
                 memory_requests_issued_this_cycle >= memory_request_issue_width_)) {
                ++stats_.memory_queue_stall_cycles;
                continue;
            }

            Warp::StepStatistics step_stats{};
            const bool issued = current_warp.step(program, memory, step_stats,
                shared_memory_banks_, shared_memory_bank_ports_, global_cache.get(),
                shared_memories[warp_index % compute_unit_count_].get());
            if (!issued) continue;
            issued_this_cycle = true;
            ++issued_warps;
            next_warp_ = (warp_index + 1U) % warps_.size();
            ++stats_.warp_instructions;
            stats_.active_lane_operations += step_stats.active_lane_operations;
            stats_.memory_operations += step_stats.memory_operations;
            stats_.memory_transactions += step_stats.memory_transactions;
            stats_.global_memory_transactions += step_stats.global_memory_transactions;
            stats_.shared_memory_transactions += step_stats.shared_memory_transactions;
            stats_.memory_bank_conflicts += step_stats.memory_bank_conflicts;
            stats_.divergent_branches += step_stats.divergent_branches;

            if (trace_ != nullptr) {
                trace_->record({cycles_ + 1U, "gpu", "warp_issue",
                    std::numeric_limits<u32>::max(), static_cast<u32>(warp_index),
                    instruction_pc, 0, step_stats.active_lane_operations});
                if (step_stats.memory_bank_conflicts != 0) {
                    trace_->record({cycles_ + 1U, "gpu", "bank_conflict",
                        std::numeric_limits<u32>::max(), static_cast<u32>(warp_index),
                        instruction_pc, 0, step_stats.memory_bank_conflicts});
                }
            }

            cycle_t memory_delay = 0;
            if (step_stats.global_memory_transactions != 0) {
                if (global_cache != nullptr) {
                    memory_delay = step_stats.memory_access_latency;
                } else if (memory_access_latency_ != 0) {
                    const cycle_t transactions = static_cast<cycle_t>(step_stats.global_memory_transactions);
                    if (memory_access_latency_ > std::numeric_limits<cycle_t>::max() / transactions)
                        throw Error(ErrorCode::InvalidConfiguration,
                            "GPU memory latency overflows the cycle counter");
                    memory_delay = transactions * memory_access_latency_;
                }
            }

            cycle_t bank_delay = 0;
            if (step_stats.memory_bank_conflicts != 0 && bank_conflict_penalty_ != 0) {
                const cycle_t conflicts = static_cast<cycle_t>(step_stats.memory_bank_conflicts);
                if (bank_conflict_penalty_ > std::numeric_limits<cycle_t>::max() / conflicts)
                    throw Error(ErrorCode::InvalidConfiguration,
                        "GPU bank-conflict penalty overflows the cycle counter");
                bank_delay = conflicts * bank_conflict_penalty_;
            }

            if (memory_delay > std::numeric_limits<cycle_t>::max() - bank_delay ||
                memory_delay + bank_delay >
                    std::numeric_limits<cycle_t>::max() - warp_stall_cycles_[warp_index] ||
                memory_delay > std::numeric_limits<cycle_t>::max() -
                    stats_.memory_latency_stall_cycles ||
                bank_delay > std::numeric_limits<cycle_t>::max() -
                    stats_.bank_conflict_stall_cycles) {
                throw Error(ErrorCode::InvalidConfiguration,
                    "GPU memory stall accounting overflows the cycle counter");
            }
            warp_stall_cycles_[warp_index] += memory_delay + bank_delay;
            stats_.memory_latency_stall_cycles += memory_delay;
            stats_.bank_conflict_stall_cycles += bank_delay;

            if (step_stats.global_memory_transactions != 0) {
                const cycle_t request_latency = memory_delay + bank_delay;
                if (request_latency > std::numeric_limits<cycle_t>::max() - cycles_ - 1U)
                    throw Error(ErrorCode::InvalidConfiguration, "GPU request completion cycle overflows");
                outstanding_memory_requests_.push_back({cycles_ + 1U + request_latency, warp_index});
                ++memory_requests_issued_this_cycle;
                ++stats_.memory_requests_issued;
                stats_.max_memory_queue_depth = std::max<u64>(stats_.max_memory_queue_depth,
                    outstanding_memory_requests_.size());
                if (trace_ != nullptr)
                    trace_->record({cycles_ + 1U, "gpu", "global_memory_request",
                        std::numeric_limits<u32>::max(), static_cast<u32>(warp_index),
                        instruction_pc, 0, step_stats.global_memory_transactions, request_latency});
            }
        }
        if (issued_this_cycle) ++stats_.instructions;
        tick();
        if (scheduler != nullptr) scheduler->tick();
    }

    if (global_cache != nullptr) {
        const auto& cache_stats = global_cache->statistics();
        stats_.global_cache_hits = cache_stats.hits;
        stats_.global_cache_misses = cache_stats.misses;
        stats_.global_cache_evictions = cache_stats.evictions;
    }
}

Warp& GPU::warp(std::size_t index) { return warps_.at(index); }
const Warp& GPU::warp(std::size_t index) const { return warps_.at(index); }

} // namespace rvlabs::gpu
