#include "rvlabs/cpu/multicore.hpp"
#include "rvlabs/cpu/ooo.hpp"
#include "rvlabs/memory/memory.hpp"

#include <cstdlib>
#include <iostream>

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
    memory::Memory backing(256);

    // Core 0 publishes 42 at address 64. Core 1 waits one instruction,
    // then loads the published value through the shared coherent-memory model.
    backing.write32(0, 0x02A00093U);  // addi x1, x0, 42
    backing.write32(4, 0x04102023U);  // sw   x1, 64(x0)
    backing.write32(8, 0x00100073U);  // ebreak
    backing.write32(12, 0x00000013U); // addi x0, x0, 0
    backing.write32(16, 0x04002103U); // lw   x2, 64(x0)
    backing.write32(20, 0x00100073U); // ebreak

    cpu::MulticoreSystem system(backing, 2);
    system.set_entry_point(0, 0);
    system.set_entry_point(1, 12);
    system.run(8);

    CHECK(system.halted());
    CHECK(system.core_count() == 2);
    CHECK(system.core(0).registers().read(1) == 42);
    CHECK(system.core(1).registers().read(2) == 42);
    CHECK(backing.read32(64) == 42);
    CHECK(system.statistics().cycles == 3);
    CHECK(system.statistics().instructions == 6);
    CHECK(system.coherent_memory().statistics(0).writes == 1);
    CHECK(system.coherent_memory().statistics(1).reads >= 1);

    // The OoO load/store queue must use the same coherence substrate as
    // atomic operations instead of bypassing private caches via flat memory.
    memory::CoherentMemory ooo_coherent(backing, 1);
    const std::vector<u32> ooo_program{
        0x04D00093U, // addi x1, x0, 77
        0x04102223U, // sw   x1, 68(x0)
        0x04402103U, // lw   x2, 68(x0)
        0x00100073U  // ebreak
    };
    cpu::OoOCore ooo(cpu::OoOCore::decode_rv64(ooo_program),
                     backing, ooo_coherent, 0);
    ooo.run(100);
    CHECK(ooo.halted());
    CHECK(ooo.read_register(2) == 77);
    CHECK(ooo_coherent.read32(0, 68) == 77);
    CHECK(ooo_coherent.statistics(0).writes >= 1);
    ooo_coherent.flush();
    CHECK(backing.read32(68) == 77);

    // Run two in-order pipelines against a shared private-L1/shared-L2
    // hierarchy. Core 1's delayed load must observe core 0's completed store.
    backing.write32(0, 0x02A00093U);   // addi x1, x0, 42
    backing.write32(4, 0x08102023U);   // sw   x1, 128(x0)
    backing.write32(8, 0x00100073U);   // ebreak
    const std::vector<u32> delay_and_load{
        0x00000013U, // addi x0, x0, 0
        0x00000013U, // addi x0, x0, 0
        0x00000013U, // addi x0, x0, 0
        0x00000013U, // addi x0, x0, 0
        0x00000013U, // addi x0, x0, 0
        0x00000013U, // addi x0, x0, 0
        0x00000013U, // addi x0, x0, 0
        0x00000013U, // addi x0, x0, 0
        0x00000013U, // addi x0, x0, 0
        0x00000013U, // addi x0, x0, 0
        0x00000013U, // addi x0, x0, 0
        0x00000013U, // addi x0, x0, 0
        0x00000013U, // addi x0, x0, 0
        0x00000013U, // addi x0, x0, 0
        0x00000013U, // addi x0, x0, 0
        0x00000013U, // addi x0, x0, 0
        0x00000013U, // addi x0, x0, 0
        0x00000013U, // addi x0, x0, 0
        0x00000013U, // addi x0, x0, 0
        0x00000013U, // addi x0, x0, 0,
        0x08002103U, // lw   x2, 128(x0)
        0x00100073U  // ebreak
    };
    for (std::size_t i = 0; i < delay_and_load.size(); ++i)
        backing.write32(12U + static_cast<address_t>(i * 4U), delay_and_load[i]);

    memory::CacheConfig l1_config{};
    l1_config.capacity_bytes = 1024;
    l1_config.line_size = 64;
    l1_config.associativity = 2;
    l1_config.hit_latency = 1;
    l1_config.miss_latency = 2;
    memory::CacheConfig l2_config = l1_config;
    l2_config.capacity_bytes = 4096;
    l2_config.associativity = 4;
    l2_config.hit_latency = 3;
    l2_config.miss_latency = 5;
    cpu::MulticorePipelineSystem pipelines(backing, 2, l1_config, l2_config, 4);
    pipelines.set_entry_point(0, 0);
    pipelines.set_entry_point(1, 12);
    pipelines.run(128);
    CHECK(pipelines.halted());
    CHECK(pipelines.core(0).read_register(1) == 42);
    CHECK(pipelines.core(1).read_register(2) == 42);
    CHECK(backing.read32(128) == 42);
    CHECK(pipelines.statistics().instructions == 25);
    CHECK(pipelines.core(0).statistics().memory_stall_cycles > 0);
    CHECK(pipelines.core(1).statistics().memory_stall_cycles > 0);
    CHECK(pipelines.cache_hierarchy().statistics().l1_misses >= 2);
    CHECK(pipelines.cache_hierarchy().statistics().l2_misses >= 1);

    bool rejected = false;
    try { (void)system.core(2); }
    catch (const std::out_of_range&) { rejected = true; }
    CHECK(rejected);

    return failures == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
}
