#include "rvlabs/memory/cache.hpp"
#include "rvlabs/cpu/pipeline.hpp"
#include "rvlabs/common/errors.hpp"

#include <array>
#include <cstdlib>
#include <iostream>
#include <stdexcept>

#define CHECK(expr) do { if (!(expr)) { \
    std::cerr << __FILE__ << ':' << __LINE__ << ": CHECK failed: " #expr "\n"; \
    ++failures; \
} } while (false)

int main() {
    using namespace rvlabs;
    int failures = 0;

    memory::Memory backing(256);
    backing.write32(0, 0x11223344U);
    memory::CacheConfig l1;
    l1.capacity_bytes = 64;
    l1.line_size = 16;
    l1.associativity = 1;
    l1.hit_latency = 1;
    l1.miss_latency = 2;
    memory::CacheConfig l2;
    l2.capacity_bytes = 128;
    l2.line_size = 32;
    l2.associativity = 1;
    l2.hit_latency = 3;
    l2.miss_latency = 5;

    memory::CacheHierarchy hierarchy(backing, 2, l1, l2, 20);
    const auto first = hierarchy.read32(0, 0);
    CHECK(first.value == 0x11223344U);
    CHECK(first.latency == 27); // L1 miss + L2 miss + backing memory.
    const auto l1_hit = hierarchy.read32(0, 0);
    CHECK(l1_hit.value == first.value && l1_hit.latency == 1);

    const auto shared_l2_hit = hierarchy.read32(1, 0);
    CHECK(shared_l2_hit.value == first.value);
    CHECK(shared_l2_hit.latency == 5); // Private L1 miss, shared L2 hit.

    const cycle_t write_latency = hierarchy.write32(0, 0, 0xAABBCCDDU);
    CHECK(write_latency == 24); // L1 hit + L2 hit + write-through memory.
    CHECK(backing.read32(0) == 0xAABBCCDDU);
    const auto peer_reload = hierarchy.read32(1, 0);
    CHECK(peer_reload.value == 0xAABBCCDDU);
    CHECK(peer_reload.latency == 5);
    CHECK(hierarchy.statistics().l1_invalidations == 1);
    CHECK(hierarchy.statistics().l1_misses == 3);
    CHECK(hierarchy.statistics().l2_misses == 1);
    CHECK(hierarchy.statistics().l2_hits == 3);
    CHECK(hierarchy.statistics().memory_reads == 1);
    CHECK(hierarchy.statistics().memory_writes == 1);

    backing.write64(128, 0x8877665544332211ULL);
    const auto crossing = hierarchy.read64(0, 128);
    CHECK(crossing.value == 0x8877665544332211ULL);
    CHECK(crossing.latency > 0);

    bool bad_core = false;
    try { (void)hierarchy.read8(2, 0); }
    catch (const std::out_of_range&) { bad_core = true; }
    CHECK(bad_core);
    bool out_of_bounds = false;
    try { (void)hierarchy.read64(0, 252); }
    catch (const MemoryError&) { out_of_bounds = true; }
    CHECK(out_of_bounds);

    // Two in-order pipeline cores use private L1s and a shared L2. A store
    // from core 0 invalidates core 1's cached copy before its next load.
    memory::Memory pipeline_memory(1024);
    pipeline_memory.write32(256, 10);
    const std::array<u32, 4> writer_program{
        (256U << 20U) | (1U << 7U) | 0x13U, // ADDI x1,x0,256
        (20U << 20U) | (2U << 7U) | 0x13U, // ADDI x2,x0,20
        (2U << 20U) | (1U << 15U) | (2U << 12U) | (0U << 7U) | 0x23U,
        0x00100073U
    };
    for (std::size_t i = 0; i < writer_program.size(); ++i)
        pipeline_memory.write32(static_cast<address_t>(i * 4U), writer_program[i]);
    const std::array<u32, 3> reader_program{
        (256U << 20U) | (1U << 7U) | 0x13U, // ADDI x1,x0,256
        (1U << 15U) | (2U << 12U) | (3U << 7U) | 0x03U, // LW x3,0(x1)
        0x00100073U
    };
    for (std::size_t i = 0; i < reader_program.size(); ++i)
        pipeline_memory.write32(64U + static_cast<address_t>(i * 4U), reader_program[i]);
    memory::CacheHierarchy pipeline_hierarchy(pipeline_memory, 2, l1, l2, 20);
    cpu::PipelineCPU reader(pipeline_memory, pipeline_hierarchy, 1);
    reader.set_entry_point(64);
    reader.run(100);
    CHECK(reader.read_register(3) == 10);
    cpu::PipelineCPU writer(pipeline_memory, pipeline_hierarchy, 0);
    writer.run(100);
    CHECK(pipeline_memory.read32(256) == 20);
    CHECK(writer.statistics().memory_stall_cycles > 0);
    reader.reset();
    reader.set_entry_point(64);
    reader.run(100);
    CHECK(reader.read_register(3) == 20);
    CHECK(pipeline_hierarchy.statistics().l1_invalidations >= 1);

    hierarchy.reset();
    CHECK(hierarchy.statistics().reads == 0);
    CHECK(hierarchy.statistics().l1_hits == 0);
    CHECK(hierarchy.statistics().l1_invalidations == 0);

    if (failures != 0) {
        std::cerr << failures << " test(s) failed\n";
        return EXIT_FAILURE;
    }
    std::cout << "All cache hierarchy tests passed.\n";
    return EXIT_SUCCESS;
}
