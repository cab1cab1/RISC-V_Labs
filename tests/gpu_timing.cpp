#include "rvlabs/gpu/gpu.hpp"
#include "rvlabs/memory/memory.hpp"

#include <cstdlib>
#include <iostream>
#include <vector>

#define CHECK(condition) do { \
    if (!(condition)) { \
        std::cerr << "CHECK failed at " << __FILE__ << ':' << __LINE__ \
                  << ": " #condition "\n"; \
        ++failures; \
    } \
} while (false)

int main() {
    using namespace rvlabs;
    int failures = 0;
    memory::Memory shared(1024);
    shared.write32(64, 0xCAFEBABEU);

    gpu::GPU device(1);
    device.set_memory_access_latency(3);
    for (std::size_t lane = 0; lane < gpu::Warp::SIZE; ++lane)
        device.warp(0).lane(lane).write_address_register(1, 64);

    const std::vector<gpu::Instruction> program{
        {gpu::Opcode::Load32, 2, 1, 0, 0},
        {gpu::Opcode::Halt, 0, 0, 0, 0}
    };
    device.run(program, shared, 8);

    CHECK(device.warp(0).lane(0).read_register(2) == 0xCAFEBABEU);
    CHECK(device.warp(0).lane(31).read_register(2) == 0xCAFEBABEU);
    CHECK(device.statistics().memory_operations == gpu::Warp::SIZE);
    CHECK(device.statistics().memory_transactions == 1);
    CHECK(device.statistics().memory_latency_stall_cycles == 3);
    CHECK(device.statistics().memory_stall_cycles == 3);
    CHECK(device.cycles() == 5);

    // Zero latency preserves the previous functional timing behavior.
    gpu::GPU no_latency(1);
    for (std::size_t lane = 0; lane < gpu::Warp::SIZE; ++lane)
        no_latency.warp(0).lane(lane).write_address_register(1, 64);
    no_latency.run(program, shared, 4);
    CHECK(no_latency.statistics().memory_latency_stall_cycles == 0);
    CHECK(no_latency.cycles() == 2);

    return failures == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
}
