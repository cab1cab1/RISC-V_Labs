#include "rvlabs/memory/cache.hpp"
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
    memory::Memory backing(4096);
    memory::CacheConfig l1{};
    l1.capacity_bytes = 1024;
    l1.line_size = 64;
    l1.associativity = 2;
    l1.hit_latency = 1;
    l1.miss_latency = 8;
    memory::CacheConfig l2 = l1;
    l2.capacity_bytes = 4096;
    l2.associativity = 4;
    l2.hit_latency = 4;
    l2.miss_latency = 30;

    memory::CacheHierarchy hierarchy(backing, 2, l1, l2, 100);
    CHECK(hierarchy.core_count() == 2);
    CHECK(hierarchy.read32(0, 64).value == 0);

    const cycle_t first_write_latency = hierarchy.write32(0, 64, 0x12345678U);
    CHECK(first_write_latency > 0);
    CHECK(hierarchy.read32(0, 64).value == 0x12345678U);

    // Warm a peer's private L1, then verify a remote write invalidates it.
    CHECK(hierarchy.read32(1, 64).value == 0x12345678U);
    const cycle_t peer_write_latency = hierarchy.write32(0, 64, 0xA5A55A5AU);
    CHECK(peer_write_latency > 0);
    CHECK(hierarchy.read32(1, 64).value == 0xA5A55A5AU);
    CHECK(hierarchy.statistics().l1_invalidations >= 1);

    // Cross-line accesses must be split and reconstructed little-endian.
    const cycle_t cross_line_write_latency = hierarchy.write32(0, 127, 0xDEADBEEFU);
    CHECK(cross_line_write_latency > 0);
    CHECK(hierarchy.read32(0, 127).value == 0xDEADBEEFU);
    CHECK(hierarchy.statistics().reads >= 5);
    CHECK(hierarchy.statistics().writes >= 3);

    bool rejected = false;
    try { (void)hierarchy.read32(2, 0); }
    catch (const std::out_of_range&) { rejected = true; }
    CHECK(rejected);

    return failures == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
}
