#include "rvlabs/gpu/gpu.hpp"
#include "rvlabs/common/errors.hpp"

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
                memory::Cache* cache, memory::CacheHierarchy* hierarchy, std::size_t core_id) {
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
        cache, &statistics.memory_latency, hierarchy, core_id);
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
                  u64& memory_bank_conflicts, std::size_t bank_count, std::size_t bank_ports,
                  memory::Cache* cache, cycle_t* memory_latency,
                  memory::CacheHierarchy* hierarchy, std::size_t core_id) {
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
        if (memory == nullptr && cache == nullptr && hierarchy == nullptr)
            throw Error(ErrorCode::IllegalOperation, "GPU load requires memory or a cache hierarchy");
        break;
    case Opcode::Store32:
        if (!valid_register(instruction.rs1) || !valid_register(instruction.rs2))
            throw DecodeError("Invalid register in GPU store instruction");
        if (memory == nullptr && cache == nullptr && hierarchy == nullptr)
            throw Error(ErrorCode::IllegalOperation, "GPU store requires memory or a cache hierarchy");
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
    if (instruction.opcode == Opcode::Load32 || instruction.opcode == Opcode::Store32) {
        for (std::size_t index = 0; index < SIZE; ++index) {
            if (!active_mask_.test(index)) continue;
            const address_t address = lanes_[index].read_address_register(instruction.rs1) +
                static_cast<address_t>(instruction.immediate);
            // Preflight every active lane before mutating memory or registers.
            if (hierarchy != nullptr) hierarchy->validate(core_id, address, 4);
            else if (cache != nullptr) cache->validate(address, 4);
            else (void)memory->read32(address);
            addresses[index] = address;
            sectors.insert(address / 128U);
            bank_words[static_cast<std::size_t>((address / 4U) % bank_count)].insert(address / 4U);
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
            if (hierarchy != nullptr) {
                const auto cached = hierarchy->read32(core_id, addresses[index]);
                result = cached.value;
                if (memory_latency != nullptr)
                    *memory_latency = std::max(*memory_latency, cached.latency);
            } else if (cache != nullptr) {
                const auto cached = cache->read32(addresses[index]);
                result = cached.value;
                if (memory_latency != nullptr)
                    *memory_latency = std::max(*memory_latency, cached.latency);
            } else {
                result = memory->read32(addresses[index]);
            }
            ++memory_operations;
            break;
        case Opcode::Store32:
            if (hierarchy != nullptr) {
                const cycle_t latency = hierarchy->write32(core_id, addresses[index], rhs);
                if (memory_latency != nullptr)
                    *memory_latency = std::max(*memory_latency, latency);
            } else if (cache != nullptr) {
                const cycle_t latency = cache->write32(addresses[index], rhs);
                if (memory_latency != nullptr)
                    *memory_latency = std::max(*memory_latency, latency);
            } else {
                memory->write32(addresses[index], rhs);
            }
            writes_result = false;
            ++memory_operations;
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

void GPU::tick() { ++cycles_; }

void GPU::run(const std::vector<Instruction>& program, cycle_t max_cycles) {
    run_impl(program, nullptr, nullptr, nullptr, 0, max_cycles);
}

void GPU::run(const std::vector<Instruction>& program, memory::Memory& memory,
              cycle_t max_cycles) {
    run_impl(program, &memory, nullptr, nullptr, 0, max_cycles);
}

void GPU::run(const std::vector<Instruction>& program, memory::Cache& cache,
              cycle_t max_cycles) {
    run_impl(program, nullptr, &cache, nullptr, 0, max_cycles);
}

void GPU::run(const std::vector<Instruction>& program, memory::CacheHierarchy& hierarchy,
              std::size_t core_id, cycle_t max_cycles) {
    run_impl(program, nullptr, nullptr, &hierarchy, core_id, max_cycles);
}

void GPU::run_impl(const std::vector<Instruction>& program, memory::Memory* memory,
                   memory::Cache* cache, memory::CacheHierarchy* hierarchy,
                   std::size_t core_id, cycle_t max_cycles) {
    cycles_ = 0;
    stats_ = {};
    warp_stall_cycles_.assign(warps_.size(), 0);
    next_warp_ = 0;
    const memory::Cache::Statistics cache_before = cache != nullptr
        ? cache->statistics() : memory::Cache::Statistics{};
    const memory::CacheHierarchy::Statistics hierarchy_before = hierarchy != nullptr
        ? hierarchy->statistics() : memory::CacheHierarchy::Statistics{};
    for (auto& current_warp : warps_) current_warp.begin_program();

    while (!warps_.empty() && !std::all_of(warps_.begin(), warps_.end(),
        [](const Warp& current) { return current.complete(); })) {
        if (max_cycles != 0 && cycles_ >= max_cycles)
            throw Error(ErrorCode::SimulationError, "GPU cycle limit reached before program completion");

        bool issued_this_cycle = false;
        std::size_t issued_warps = 0;
        const std::size_t issue_limit = warp_issue_width_ == 0 ? warps_.size() : warp_issue_width_;
        const std::size_t start_warp = next_warp_;
        for (std::size_t offset = 0; offset < warps_.size() && issued_warps < issue_limit; ++offset) {
            const std::size_t warp_index = (start_warp + offset) % warps_.size();
            auto& current_warp = warps_[warp_index];
            if (current_warp.complete()) continue;
            if (warp_stall_cycles_[warp_index] != 0) {
                --warp_stall_cycles_[warp_index];
                ++stats_.memory_stall_cycles;
                continue;
            }
            const u32 instruction_pc = current_warp.program_counter();
            Warp::StepStatistics step_stats{};
            const bool issued = current_warp.step(program, memory, step_stats,
                shared_memory_banks_, shared_memory_bank_ports_, cache, hierarchy, core_id);
            if (!issued) continue;
            issued_this_cycle = true;
            ++issued_warps;
            next_warp_ = (warp_index + 1U) % warps_.size();
            ++stats_.warp_instructions;
            stats_.active_lane_operations += step_stats.active_lane_operations;
            stats_.memory_operations += step_stats.memory_operations;
            stats_.memory_transactions += step_stats.memory_transactions;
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

            cycle_t bank_stall = 0;
            if (step_stats.memory_bank_conflicts != 0 && bank_conflict_penalty_ != 0) {
                const cycle_t conflicts = step_stats.memory_bank_conflicts;
                if (bank_conflict_penalty_ > std::numeric_limits<cycle_t>::max() / conflicts)
                    throw Error(ErrorCode::InvalidConfiguration,
                        "GPU bank-conflict penalty overflows the cycle counter");
                bank_stall = conflicts * bank_conflict_penalty_;
                stats_.bank_conflict_stall_cycles += bank_stall;
            }
            const cycle_t cache_stall = step_stats.memory_latency > 1
                ? step_stats.memory_latency - 1U : 0U;
            if (cache_stall > std::numeric_limits<cycle_t>::max() - bank_stall)
                throw Error(ErrorCode::InvalidConfiguration, "GPU combined memory stall overflows the cycle counter");
            warp_stall_cycles_[warp_index] = cache_stall + bank_stall;
            stats_.cache_stall_cycles += cache_stall;
            if (cache_stall != 0 && trace_ != nullptr) {
                trace_->record({cycles_ + 1U, "gpu", "cache_stall",
                    std::numeric_limits<u32>::max(), static_cast<u32>(warp_index),
                    instruction_pc, 0, cache_stall});
            }
        }
        if (issued_this_cycle) ++stats_.instructions;
        tick();
    }
    if (cache != nullptr) {
        const auto& after = cache->statistics();
        stats_.cache_reads = after.reads - cache_before.reads;
        stats_.cache_writes = after.writes - cache_before.writes;
        stats_.cache_hits = after.hits - cache_before.hits;
        stats_.cache_misses = after.misses - cache_before.misses;
    } else if (hierarchy != nullptr) {
        const auto& after = hierarchy->statistics();
        stats_.cache_reads = after.reads - hierarchy_before.reads;
        stats_.cache_writes = after.writes - hierarchy_before.writes;
        stats_.cache_l1_hits = after.l1_hits - hierarchy_before.l1_hits;
        stats_.cache_l1_misses = after.l1_misses - hierarchy_before.l1_misses;
        stats_.cache_l2_hits = after.l2_hits - hierarchy_before.l2_hits;
        stats_.cache_l2_misses = after.l2_misses - hierarchy_before.l2_misses;
        stats_.cache_memory_reads = after.memory_reads - hierarchy_before.memory_reads;
        stats_.cache_memory_writes = after.memory_writes - hierarchy_before.memory_writes;
        stats_.cache_hits = stats_.cache_l1_hits + stats_.cache_l2_hits;
        stats_.cache_misses = stats_.cache_l1_misses + stats_.cache_l2_misses;
    }
}

Warp& GPU::warp(std::size_t index) { return warps_.at(index); }
const Warp& GPU::warp(std::size_t index) const { return warps_.at(index); }

} // namespace rvlabs::gpu
