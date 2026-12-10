#include "rvlabs/common/config.hpp"
#include "rvlabs/gpu/gpu.hpp"
#include "rvlabs/memory/memory.hpp"
#include "rvlabs/simulation/scheduler.hpp"

int main() {
    using namespace rvlabs;
    memory::Memory memory(64);
    memory.write32(4, 0x12345678U);
    if (memory.read32(4) != 0x12345678U) return 1;

    simulation::Scheduler scheduler;
    scheduler.run(3);
    if (scheduler.clock().cycles() != 3) return 2;

    gpu::GPU gpu(2);
    gpu.tick();
    if (gpu.warp_count() != 2 || gpu.cycles() != 1) return 3;
    if (config::DEFAULT_GPU.datapath_width != 128) return 4;
    return 0;
}
