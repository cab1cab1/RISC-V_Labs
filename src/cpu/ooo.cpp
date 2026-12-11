#include "rvlabs/cpu/ooo.hpp"
#include "rvlabs/cpu/decoder.hpp"
#include "rvlabs/common/errors.hpp"

#include <algorithm>
#include <bit>
#include <cstdint>
#include <limits>
#include <iterator>
#include <stdexcept>
#include <utility>

namespace rvlabs::cpu {

std::vector<OoInstruction> OoOCore::decode_rv64(const std::vector<u32>& program) {
    Decoder decoder;
    std::vector<OoInstruction> decoded;
    decoded.reserve(program.size());
    for (std::size_t pc = 0; pc < program.size(); ++pc) {
        const Instruction ins = decoder.decode(program[pc]);
        if (!ins.valid())
            throw Error(ErrorCode::InvalidInstruction, "Unsupported or illegal instruction in OoO input program");
        OoInstruction out{};
        out.rd = ins.rd;
        out.rs1 = ins.rs1;
        out.rs2 = ins.rs2;
        out.immediate = ins.immediate;
        switch (ins.opcode) {
        case Opcode::Addi:
            out.opcode = OoOpcode::AddImmediate;
            break;
        case Opcode::Add:
            out.opcode = OoOpcode::Add;
            break;
        case Opcode::Sub:
            out.opcode = OoOpcode::Sub;
            break;
        case Opcode::Mul:
            out.opcode = OoOpcode::Mul;
            break;
        case Opcode::Div:
            out.opcode = OoOpcode::Div;
            break;
        case Opcode::Divu:
            out.opcode = OoOpcode::DivUnsigned;
            break;
        case Opcode::Beq:
        case Opcode::Bne: {
            const i64 target_bytes = static_cast<i64>(pc * 4U) + ins.immediate;
            if (target_bytes < 0 || (target_bytes & 3) != 0 ||
                static_cast<u64>(target_bytes / 4) >= program.size())
                throw Error(ErrorCode::InvalidInstruction, "OoO branch target is outside the encoded program");
            out.opcode = ins.opcode == Opcode::Beq ? OoOpcode::BranchEqual : OoOpcode::BranchNotEqual;
            out.immediate = target_bytes / 4;
            break;
        }
        case Opcode::Ebreak:
            out.opcode = OoOpcode::Halt;
            break;
        case Opcode::Fence:
            out.opcode = OoOpcode::AddImmediate;
            out.rd = 0;
            out.rs1 = 0;
            out.immediate = 0;
            break;
        default:
            throw Error(ErrorCode::InvalidInstruction, "Instruction is not implemented by the OoO decoder adapter");
        }
        decoded.push_back(out);
    }
    return decoded;
}

OoOCore::OoOCore(std::vector<OoInstruction> program, OoOConfig config)
    : program_(std::move(program)), config_(config) {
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

void OoOCore::reset() {
    rename_map_.fill(0);
    physical_.assign(config_.physical_registers, {});
    free_physical_.clear();
    retired_physical_.clear();
    rob_.clear();
    stations_.clear();
    executing_.clear();
    architectural_.fill(0);
    pc_ = 0;
    next_sequence_ = 0;
    halt_dispatched_ = false;
    halted_ = false;
    recovery_pending_ = false;
    recovery_sequence_ = 0;
    recovery_target_ = 0;
    stats_ = {};

    // Physical register zero is the immutable architectural x0.
    physical_[0] = {0, true};
    for (std::size_t i = 1; i < architectural_registers; ++i) {
        rename_map_[i] = i;
        physical_[i] = {0, true};
    }
    for (std::size_t i = architectural_registers; i < physical_.size(); ++i)
        free_physical_.push_back(i);
}

bool OoOCore::drained() const noexcept {
    return pc_ >= program_.size() && rob_.empty() && stations_.empty() &&
        executing_.empty();
}

u64 OoOCore::read_register(u8 index) const {
    if (index >= architectural_registers)
        throw std::out_of_range("Architectural register index out of range");
    return index == 0 ? 0 : architectural_[index];
}

cycle_t OoOCore::latency(OoOpcode opcode) const noexcept {
    if (opcode == OoOpcode::Mul) return config_.multiply_latency;
    if (opcode == OoOpcode::Div || opcode == OoOpcode::DivUnsigned) return config_.divide_latency;
    return 1;
}

bool OoOCore::can_dispatch(const OoInstruction& instruction) const noexcept {
    if (rob_.size() >= config_.reorder_buffer_entries ||
        stations_.size() >= config_.reservation_station_entries)
        return false;
    return instruction.opcode == OoOpcode::Halt ||
        instruction.rd == 0 || !free_physical_.empty();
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
        reorder.halt = instruction.opcode == OoOpcode::Halt;
        reorder.complete = reorder.halt;
        ReservationEntry station{};
        station.rob_index = reorder.sequence;
        station.opcode = instruction.opcode;
        station.immediate = instruction.immediate;
        reorder.branch = instruction.opcode == OoOpcode::BranchEqual ||
            instruction.opcode == OoOpcode::BranchNotEqual || instruction.opcode == OoOpcode::Jump;
        if (reorder.branch) {
            if (instruction.immediate < 0 ||
                static_cast<u64>(instruction.immediate) >= program_.size())
                throw Error(ErrorCode::InvalidInstruction, "OoO branch target is outside the program");
            reorder.rename_checkpoint = rename_map_;
        }

        if (instruction.opcode != OoOpcode::Halt) {
            if (instruction.rs1 >= architectural_registers ||
                instruction.rs2 >= architectural_registers ||
                instruction.rd >= architectural_registers)
                throw Error(ErrorCode::InvalidInstruction, "Out-of-range architectural register in OoO instruction");

            if (instruction.opcode != OoOpcode::Jump) {
                station.source1 = rename_map_[instruction.rs1];
                station.source1_ready = physical_[station.source1].ready;
                station.value1 = physical_[station.source1].value;
            }
            if (instruction.opcode != OoOpcode::AddImmediate &&
                instruction.opcode != OoOpcode::Jump) {
                station.source2 = rename_map_[instruction.rs2];
                station.source2_ready = physical_[station.source2].ready;
                station.value2 = physical_[station.source2].value;
            }

            if (instruction.rd != 0) {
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
        const bool is_branch = it->opcode == OoOpcode::BranchEqual ||
            it->opcode == OoOpcode::BranchNotEqual || it->opcode == OoOpcode::Jump;
        if (is_branch) {
            const auto current = std::find_if(rob_.begin(), rob_.end(),
                [&](const ReorderEntry& entry) { return entry.sequence == it->rob_index; });
            if (current == rob_.end())
                throw Error(ErrorCode::SimulationError, "OoO branch lost its ROB entry before issue");
            const bool older_branch_unresolved = std::any_of(rob_.begin(), current,
                [](const ReorderEntry& entry) { return entry.branch && !entry.complete; });
            if (older_branch_unresolved) { ++it; continue; }
        }
        executing_.push_back({*it, latency(it->opcode)});
        it = stations_.erase(it);
        ++issued;
        ++stats_.issued;
    }
}

u64 OoOCore::evaluate(OoOpcode opcode, u64 lhs, u64 rhs, i64 immediate) {
    switch (opcode) {
    case OoOpcode::Add: return lhs + rhs;
    case OoOpcode::Sub: return lhs - rhs;
    case OoOpcode::Mul: return lhs * rhs;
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
    case OoOpcode::AddImmediate: return lhs + static_cast<u64>(immediate);
    case OoOpcode::BranchEqual: return lhs == rhs ? 1U : 0U;
    case OoOpcode::BranchNotEqual: return lhs != rhs ? 1U : 0U;
    case OoOpcode::Jump: return 1U;
    case OoOpcode::Halt: return 0;
    }
    return 0;
}

void OoOCore::complete(const Executing& item) {
    const auto result = evaluate(item.operation.opcode, item.operation.value1,
        item.operation.value2, item.operation.immediate);
    if (item.operation.destination != no_register) {
        auto& destination = physical_[item.operation.destination];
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
        recovery_pending_ = true;
        recovery_sequence_ = entry->sequence;
        recovery_target_ = static_cast<std::size_t>(item.operation.immediate);
    }

    // A completed younger operation while an older one remains incomplete is
    // evidence of genuine out-of-order completion.
    if (entry != rob_.begin() &&
        std::any_of(rob_.begin(), entry, [](const ReorderEntry& e) { return !e.complete; }))
        ++stats_.out_of_order_completions;

    // Wake dependent reservation-station operands from the physical register.
    for (auto& station : stations_) {
        if (station.source1 == item.operation.destination &&
            item.operation.destination != no_register) {
            station.value1 = result;
            station.source1_ready = true;
        }
        if (station.source2 == item.operation.destination &&
            item.operation.destination != no_register) {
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

void OoOCore::retire() {
    std::size_t count = 0;
    while (!rob_.empty() && count < config_.commit_width && rob_.front().complete) {
        const auto entry = rob_.front();
        rob_.pop_front();
        if (entry.halt) {
            halted_ = true;
            break;
        }
        if (entry.new_physical != no_register) {
            architectural_[entry.architectural_destination] =
                physical_[entry.new_physical].value;
            if (entry.old_physical != 0) retired_physical_.push_back(entry.old_physical);
        }
        ++stats_.retired;
        ++count;
    }
}

void OoOCore::reclaim_physical_registers() {
    for (auto it = retired_physical_.begin(); it != retired_physical_.end();) {
        const auto physical = *it;
        const bool referenced = std::any_of(stations_.begin(), stations_.end(),
            [physical](const ReservationEntry& station) {
                return station.source1 == physical || station.source2 == physical;
            });
        if (!referenced) {
            free_physical_.push_back(physical);
            it = retired_physical_.erase(it);
        } else {
            ++it;
        }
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
    const auto first_younger = std::next(branch);
    for (auto it = first_younger; it != rob_.end(); ++it) {
        if (it->new_physical != no_register)
            free_physical_.push_back(it->new_physical);
        ++stats_.squashed_instructions;
    }
    rob_.erase(first_younger, rob_.end());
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

void OoOCore::tick() {
    if (halted_) return;
    ++stats_.cycles;
    retire();
    execute();
    recover_branch();
    issue();
    reclaim_physical_registers();
    dispatch();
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
