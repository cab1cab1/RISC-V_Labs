#include "rvlabs/cpu/cpu.hpp"
#include "rvlabs/cpu/pipeline.hpp"
#include "rvlabs/cpu/ooo.hpp"
#include "rvlabs/gpu/gpu.hpp"
#include "rvlabs/memory/memory.hpp"

#include <chrono>
#include <cstddef>
#include <iostream>
#include <vector>
#include <utility>

namespace {

using rvlabs::u32;
using Clock = std::chrono::steady_clock;

[[nodiscard]] constexpr u32 encode_addi(unsigned rd, unsigned rs1, int immediate) noexcept {
    return ((static_cast<u32>(immediate) & 0xFFFU) << 20U) |
        ((rs1 & 31U) << 15U) | ((rd & 31U) << 7U) | 0x13U;
}

[[nodiscard]] double milliseconds(Clock::duration elapsed) {
    return std::chrono::duration<double, std::milli>(elapsed).count();
}

void benchmark_cpu(std::size_t iterations) {
    using namespace rvlabs;
    memory::Memory interpreter_memory((iterations + 1U) * sizeof(u32));
    memory::Memory pipeline_memory((iterations + 1U) * sizeof(u32));
    for (std::size_t index = 0; index < iterations; ++index) {
        const u32 instruction = encode_addi(1, 1, 1);
        const address_t address = static_cast<address_t>(index * sizeof(u32));
        interpreter_memory.write32(address, instruction);
        pipeline_memory.write32(address, instruction);
    }
    const address_t halt_address = static_cast<address_t>(iterations * sizeof(u32));
    interpreter_memory.write32(halt_address, 0x00100073U);
    pipeline_memory.write32(halt_address, 0x00100073U);

    cpu::CPU interpreter(interpreter_memory);
    const auto interpreter_start = Clock::now();
    interpreter.run(static_cast<cycle_t>(iterations + 1U));
    const auto interpreter_elapsed = Clock::now() - interpreter_start;

    cpu::PipelineCPU pipeline(pipeline_memory);
    const auto pipeline_start = Clock::now();
    pipeline.run(static_cast<cycle_t>(iterations * 2U + 32U));
    const auto pipeline_elapsed = Clock::now() - pipeline_start;

    std::cout << "CPU interpreter: " << milliseconds(interpreter_elapsed)
              << " ms, x1=" << interpreter.registers().read(1) << '\n'
              << "CPU pipeline:    " << milliseconds(pipeline_elapsed)
              << " ms, x1=" << pipeline.read_register(1)
              << ", simulated cycles=" << pipeline.statistics().cycles << '\n';
}

void benchmark_ooo(std::size_t iterations) {
    using namespace rvlabs;
    std::vector<cpu::OoInstruction> program;
    program.reserve(iterations + 1U);
    for (std::size_t index = 0; index < iterations; ++index) {
        cpu::OoInstruction instruction{};
        instruction.opcode = cpu::OoOpcode::AddImmediate;
        instruction.rd = 1;
        instruction.rs1 = 1;
        instruction.immediate = 1;
        program.push_back(instruction);
    }
    cpu::OoInstruction halt{};
    halt.opcode = cpu::OoOpcode::Halt;
    program.push_back(halt);

    cpu::OoOCore core(std::move(program));
    const auto start = Clock::now();
    core.run(static_cast<cycle_t>(iterations * 4U + 64U));
    const auto elapsed = Clock::now() - start;
    std::cout << "CPU OoO:         " << milliseconds(elapsed)
              << " ms, x1=" << core.read_register(1)
              << ", cycles=" << core.statistics().cycles
              << ", retired=" << core.statistics().retired << '\n';
}

void benchmark_gpu(std::size_t iterations) {
    using namespace rvlabs;
    gpu::GPU device(8);
    std::vector<gpu::Instruction> program;
    program.reserve(iterations + 2U);
    program.push_back({gpu::Opcode::MoveImmediate, 1, 0, 0, 1});
    for (std::size_t index = 0; index < iterations; ++index)
        program.push_back({gpu::Opcode::AddImmediate, 1, 1, 0, 1});
    program.push_back({gpu::Opcode::Halt, 0, 0, 0, 0});

    const auto start = Clock::now();
    device.run(program, static_cast<cycle_t>(iterations + 8U));
    const auto elapsed = Clock::now() - start;
    std::cout << "GPU SIMT:        " << milliseconds(elapsed)
              << " ms, cycles=" << device.cycles()
              << ", warp instructions=" << device.statistics().warp_instructions
              << ", active-lane operations="
              << device.statistics().active_lane_operations << '\n';
}

} // namespace

int main() {
    constexpr std::size_t iterations = 10000;
    std::cout << "RISC-V Labs microbenchmarks (" << iterations
              << " instructions per workload)\n";
    benchmark_cpu(iterations);
    benchmark_ooo(iterations);
    benchmark_gpu(iterations);
    return 0;
}
