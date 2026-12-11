#include "rvlabs/common/config.hpp"
#include "rvlabs/common/constants.hpp"
#include "rvlabs/cpu/cpu.hpp"
#include "rvlabs/cpu/pipeline.hpp"
#include "rvlabs/gpu/gpu.hpp"
#include "rvlabs/memory/memory.hpp"

#include <array>
#include <cstdlib>
#include <iostream>
#include <string_view>
#include <vector>

namespace {

using rvlabs::u32;

[[nodiscard]] constexpr u32 encode_i(int immediate, unsigned rs1,
                                      unsigned funct3, unsigned rd,
                                      unsigned opcode = 0x13U) noexcept {
    return ((static_cast<u32>(immediate) & 0xFFFU) << 20U) |
        ((rs1 & 31U) << 15U) | ((funct3 & 7U) << 12U) |
        ((rd & 31U) << 7U) | (opcode & 0x7FU);
}

[[nodiscard]] constexpr u32 encode_r(unsigned funct7, unsigned rs2,
                                      unsigned rs1, unsigned funct3,
                                      unsigned rd) noexcept {
    return ((funct7 & 0x7FU) << 25U) | ((rs2 & 31U) << 20U) |
        ((rs1 & 31U) << 15U) | ((funct3 & 7U) << 12U) |
        ((rd & 31U) << 7U) | 0x33U;
}

void print_help() {
    std::cout
        << "RISC-V Labs - CPU and GPU architecture simulator\n\n"
        << "Usage: rvlabs [command]\n\n"
        << "Commands:\n"
        << "  --help       Show this help message\n"
        << "  info         Show configured architecture defaults\n"
        << "  cpu-demo     Run the RV64I interpreter and pipeline demos\n"
        << "  gpu-demo     Run the SIMT shared-memory demo\n"
        << "  demo         Run both CPU and GPU demos (default)\n";
}

void print_info() {
    using namespace rvlabs;
    std::cout
        << "RISC-V Labs\n"
        << "CPU: RV64I, " << config::DEFAULT_CPU.register_count
        << " x " << config::DEFAULT_CPU.register_width << "-bit registers\n"
        << "GPU: " << config::DEFAULT_GPU.lane_width << "-bit lanes, "
        << config::DEFAULT_GPU.datapath_width << "-bit datapath, "
        << config::DEFAULT_GPU.warp_size << " lanes per warp\n"
        << "Address width: CPU " << config::DEFAULT_CPU.address_width
        << "-bit, GPU " << config::DEFAULT_GPU.address_width << "-bit\n"
        << "Reference clock: " << constants::DEFAULT_CLOCK_HZ << " Hz\n";
}

void run_cpu_demo() {
    using namespace rvlabs;
    memory::Memory interpreter_memory(128);
    const std::array<u32, 4> program{
        encode_i(7, 0, 0, 1),
        encode_i(35, 1, 0, 2),
        encode_r(0, 2, 1, 0, 3),
        0x00100073U
    };
    for (std::size_t index = 0; index < program.size(); ++index)
        interpreter_memory.write32(static_cast<address_t>(index * 4U), program[index]);

    cpu::CPU interpreter(interpreter_memory);
    interpreter.run(16);

    memory::Memory pipeline_memory(128);
    for (std::size_t index = 0; index < program.size(); ++index)
        pipeline_memory.write32(static_cast<address_t>(index * 4U), program[index]);
    cpu::PipelineCPU pipeline(pipeline_memory);
    pipeline.run(64);

    std::cout << "[CPU demo]\n"
              << "Interpreter: x1=" << interpreter.registers().read(1)
              << " x2=" << interpreter.registers().read(2)
              << " x3=" << interpreter.registers().read(3) << '\n'
              << "Pipeline:    x1=" << pipeline.read_register(1)
              << " x2=" << pipeline.read_register(2)
              << " x3=" << pipeline.read_register(3) << '\n'
              << "Pipeline timing: " << pipeline.statistics().cycles
              << " cycles, " << pipeline.statistics().retired << " retired, "
              << pipeline.statistics().data_stalls << " data stalls\n";
}

void run_gpu_demo() {
    using namespace rvlabs;
    memory::Memory shared_memory(4096);
    gpu::GPU device(1);
    for (std::size_t lane = 0; lane < gpu::Warp::SIZE; ++lane) {
        device.warp(0).lane(lane).write_address_register(1, lane * 4U);
        device.warp(0).lane(lane).write_register(2, static_cast<u32>(lane));
    }

    const std::vector<gpu::Instruction> program{
        {gpu::Opcode::Store32, 0, 1, 2, 0},
        {gpu::Opcode::Load32, 3, 1, 0, 0},
        {gpu::Opcode::AddImmediate, 4, 3, 0, 10},
        {gpu::Opcode::Halt, 0, 0, 0, 0}
    };
    device.run(program, shared_memory, 16);

    std::cout << "[GPU SIMT demo]\n"
              << "Lane 0:  value=" << device.warp(0).lane(0).read_register(3)
              << " result=" << device.warp(0).lane(0).read_register(4) << '\n'
              << "Lane 31: value=" << device.warp(0).lane(31).read_register(3)
              << " result=" << device.warp(0).lane(31).read_register(4) << '\n'
              << "Execution: " << device.cycles() << " cycles, "
              << device.statistics().warp_instructions << " warp instructions, "
              << device.statistics().memory_operations << " lane memory operations, "
              << device.statistics().memory_transactions << " coalesced transactions\n";
}

} // namespace

int main(int argc, char** argv) {
    const std::string_view command = argc > 1 ? argv[1] : "demo";
    if (command == "--help" || command == "-h" || command == "help") {
        print_help();
        return 0;
    }
    if (command == "info") {
        print_info();
        return 0;
    }
    if (command == "cpu-demo") {
        run_cpu_demo();
        return 0;
    }
    if (command == "gpu-demo") {
        run_gpu_demo();
        return 0;
    }
    if (command == "demo") {
        print_info();
        std::cout << '\n';
        run_cpu_demo();
        std::cout << '\n';
        run_gpu_demo();
        return 0;
    }

    std::cerr << "Unknown command: " << command << "\n\n";
    print_help();
    return 2;
}
