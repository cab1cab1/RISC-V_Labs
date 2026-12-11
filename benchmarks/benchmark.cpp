#include "rvlabs/cpu/cpu.hpp"
#include "rvlabs/cpu/multicore.hpp"
#include "rvlabs/cpu/ooo.hpp"
#include "rvlabs/cpu/pipeline.hpp"
#include "rvlabs/gpu/gpu.hpp"
#include "rvlabs/memory/cache.hpp"
#include "rvlabs/memory/memory.hpp"

#include <chrono>
#include <cstddef>
#include <cstdlib>
#include <iostream>
#include <utility>
#include <vector>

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

    std::cout << "CPU interpreter:       " << milliseconds(interpreter_elapsed)
              << " ms, x1=" << interpreter.registers().read(1) << '\n'
              << "CPU five-stage:        " << milliseconds(pipeline_elapsed)
              << " ms, x1=" << pipeline.read_register(1)
              << ", cycles=" << pipeline.statistics().cycles << '\n';
}

void benchmark_ooo(std::size_t iterations) {
    using namespace rvlabs;
    std::vector<u32> program(iterations, encode_addi(1, 1, 1));
    program.push_back(0x00100073U);
    auto decoded = cpu::OoOCore::decode_rv64(program);
    cpu::OoOCore core(std::move(decoded));
    const auto start = Clock::now();
    core.run(static_cast<cycle_t>(iterations * 4U + 128U));
    const auto elapsed = Clock::now() - start;
    std::cout << "CPU out-of-order:      " << milliseconds(elapsed)
              << " ms, x1=" << core.read_register(1)
              << ", cycles=" << core.statistics().cycles
              << ", retired=" << core.statistics().retired
              << ", squashed=" << core.statistics().squashed_instructions << '\n';
}

void benchmark_multicore_pipeline(std::size_t iterations) {
    using namespace rvlabs;
    constexpr std::size_t core_count = 4;
    const std::size_t words_per_core = iterations + 1U;
    memory::Memory memory(core_count * words_per_core * sizeof(u32));
    cpu::MulticorePipelineSystem system(memory, core_count, 64, 64);
    for (std::size_t core = 0; core < core_count; ++core) {
        const address_t base = static_cast<address_t>(core * words_per_core * sizeof(u32));
        for (std::size_t index = 0; index < iterations; ++index)
            memory.write32(base + static_cast<address_t>(index * sizeof(u32)),
                encode_addi(1, 1, 1));
        memory.write32(base + static_cast<address_t>(iterations * sizeof(u32)), 0x00100073U);
        system.set_entry_point(core, base);
    }
    const auto start = Clock::now();
    system.run(static_cast<cycle_t>(iterations * 4U + 128U));
    const auto elapsed = Clock::now() - start;
    std::cout << "4-core pipeline:       " << milliseconds(elapsed)
              << " ms, cycles=" << system.statistics().cycles
              << ", retired=" << system.statistics().instructions
              << ", idle-slots=" << system.statistics().core_idle_slots << '\n';
}

void benchmark_cache_hierarchy(std::size_t iterations) {
    using namespace rvlabs;
    memory::Memory backing(iterations * sizeof(u32) + 128U);
    for (std::size_t index = 0; index < iterations; ++index)
        backing.write32(static_cast<address_t>(index * sizeof(u32)),
            static_cast<u32>(index * 2654435761U));
    memory::CacheConfig l1;
    l1.capacity_bytes = 4096;
    l1.line_size = 64;
    l1.associativity = 4;
    l1.hit_latency = 1;
    l1.miss_latency = 4;
    memory::CacheConfig l2;
    l2.capacity_bytes = 32768;
    l2.line_size = 64;
    l2.associativity = 8;
    l2.hit_latency = 8;
    l2.miss_latency = 24;
    memory::CacheHierarchy hierarchy(backing, 1, l1, l2, 80);

    u64 checksum = 0;
    cycle_t modeled_latency = 0;
    const auto start = Clock::now();
    for (std::size_t index = 0; index < iterations; ++index) {
        const auto result = hierarchy.read32(0,
            static_cast<address_t>(index * sizeof(u32)));
        checksum += result.value;
        modeled_latency += result.latency;
    }
    const auto elapsed = Clock::now() - start;
    const auto& stats = hierarchy.statistics();
    std::cout << "L1/L2 cache walk:     " << milliseconds(elapsed)
              << " ms, checksum=" << checksum
              << ", modeled latency=" << modeled_latency
              << ", L1 hits/misses=" << stats.l1_hits << '/' << stats.l1_misses
              << ", L2 hits/misses=" << stats.l2_hits << '/' << stats.l2_misses
              << ", memory reads=" << stats.memory_reads << '\n';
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
    std::cout << "GPU SIMT ALU:          " << milliseconds(elapsed)
              << " ms, cycles=" << device.cycles()
              << ", warp instructions=" << device.statistics().warp_instructions
              << ", active-lane operations="
              << device.statistics().active_lane_operations << '\n';
}

} // namespace

int main(int argc, char** argv) {
    std::size_t iterations = 10000;
    if (argc > 1) {
        char* end = nullptr;
        const unsigned long long parsed = std::strtoull(argv[1], &end, 10);
        if (end == argv[1] || *end != '\0' || parsed == 0) {
            std::cerr << "Usage: rvlabs_bench [positive-instruction-count]\n";
            return 2;
        }
        iterations = static_cast<std::size_t>(parsed);
    }
    std::cout << "RISC-V Labs benchmark suite (" << iterations
              << " iterations per workload)\n";
    benchmark_cpu(iterations);
    benchmark_ooo(iterations);
    benchmark_multicore_pipeline(iterations);
    benchmark_cache_hierarchy(iterations);
    benchmark_gpu(iterations);
    return 0;
}
