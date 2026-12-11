#include "rvlabs/cpu/multicore.hpp"
#include "rvlabs/common/errors.hpp"

#include <stdexcept>

namespace rvlabs::cpu {

MulticoreSystem::MulticoreSystem(memory::Memory& memory, std::size_t core_count,
                                 std::size_t cache_lines_per_core, std::size_t line_size)
    : memory_(memory), coherent_(memory, core_count, cache_lines_per_core, line_size) {
    cores_.reserve(core_count);
    for (std::size_t id = 0; id < core_count; ++id)
        cores_.push_back(std::make_unique<CPU>(memory_, coherent_, id));
}

void MulticoreSystem::set_entry_point(std::size_t core_id, address_t pc) {
    core(core_id).set_pc(pc);
}

CPU& MulticoreSystem::core(std::size_t core_id) {
    if (core_id >= cores_.size()) throw std::out_of_range("Core index out of range");
    return *cores_[core_id];
}

const CPU& MulticoreSystem::core(std::size_t core_id) const {
    if (core_id >= cores_.size()) throw std::out_of_range("Core index out of range");
    return *cores_[core_id];
}

bool MulticoreSystem::halted() const noexcept {
    for (const auto& processor : cores_)
        if (!processor->halted()) return false;
    return true;
}

void MulticoreSystem::tick() {
    if (halted()) return;
    ++stats_.cycles;
    for (auto& processor : cores_) {
        if (processor->halted()) {
            ++stats_.core_idle_slots;
            continue;
        }
        processor->step();
        ++stats_.instructions;
    }
}

void MulticoreSystem::run(cycle_t max_cycles) {
    while (!halted()) {
        if (max_cycles != 0 && stats_.cycles >= max_cycles)
            throw Error(ErrorCode::SimulationError, "Multicore cycle limit exceeded");
        tick();
    }
    coherent_.flush();
}


MulticorePipelineSystem::MulticorePipelineSystem(
    memory::Memory& memory, std::size_t core_count,
    std::size_t cache_lines_per_core, std::size_t line_size)
    : memory_(memory), coherent_(memory, core_count, cache_lines_per_core, line_size) {
    cores_.reserve(core_count);
    for (std::size_t id = 0; id < core_count; ++id)
        cores_.push_back(std::make_unique<PipelineCPU>(memory_, coherent_, id));
}

void MulticorePipelineSystem::set_entry_point(std::size_t core_id, address_t pc) {
    core(core_id).set_entry_point(pc);
}

PipelineCPU& MulticorePipelineSystem::core(std::size_t core_id) {
    if (core_id >= cores_.size()) throw std::out_of_range("Pipeline core index out of range");
    return *cores_[core_id];
}

const PipelineCPU& MulticorePipelineSystem::core(std::size_t core_id) const {
    if (core_id >= cores_.size()) throw std::out_of_range("Pipeline core index out of range");
    return *cores_[core_id];
}

bool MulticorePipelineSystem::halted() const noexcept {
    for (const auto& processor : cores_)
        if (!processor->halted() || !processor->drained()) return false;
    return true;
}

void MulticorePipelineSystem::tick() {
    if (halted()) return;
    ++stats_.cycles;
    for (std::size_t offset = 0; offset < cores_.size(); ++offset) {
        const std::size_t index = (next_core_ + offset) % cores_.size();
        auto& processor = *cores_[index];
        if (processor.halted() && processor.drained()) {
            ++stats_.core_idle_slots;
            continue;
        }
        const u64 before = processor.statistics().retired;
        processor.tick();
        stats_.instructions += processor.statistics().retired - before;
    }
    next_core_ = (next_core_ + 1U) % cores_.size();
}

void MulticorePipelineSystem::run(cycle_t max_cycles) {
    while (!halted()) {
        if (max_cycles != 0 && stats_.cycles >= max_cycles)
            throw Error(ErrorCode::SimulationError, "Multicore pipeline cycle limit exceeded");
        tick();
    }
    coherent_.flush();
}

} // namespace rvlabs::cpu
