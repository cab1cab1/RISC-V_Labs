#include "rvlabs/memory/coherence.hpp"
#include "rvlabs/common/errors.hpp"

#include <cstdlib>
#include <iostream>

#define CHECK(expr) do { if (!(expr)) { std::cerr << "FAILED: " #expr << '\n'; ++failures; } } while (false)

int main() {
    using namespace rvlabs;
    int failures = 0;
    memory::Memory backing(256);
    memory::CoherentMemory shared(backing, 2, 2, 16);

    CHECK(shared.read32(0, 0) == 0);
    CHECK(shared.state(0, 0) == memory::CoherentMemory::State::Exclusive);
    CHECK(shared.read32(1, 0) == 0);
    CHECK(shared.state(0, 0) == memory::CoherentMemory::State::Shared);
    CHECK(shared.state(1, 0) == memory::CoherentMemory::State::Shared);

    shared.write32(0, 0, 0x12345678U);
    CHECK(shared.state(0, 0) == memory::CoherentMemory::State::Modified);
    CHECK(shared.state(1, 0) == memory::CoherentMemory::State::Invalid);
    CHECK(shared.read32(1, 0) == 0x12345678U);
    CHECK(shared.state(0, 0) == memory::CoherentMemory::State::Shared);
    CHECK(shared.state(1, 0) == memory::CoherentMemory::State::Shared);

    shared.write64(1, 8, 0xFEDCBA9876543210ULL);
    CHECK(shared.read64(0, 8) == 0xFEDCBA9876543210ULL);
    CHECK(shared.statistics(0).invalidations >= 1);
    CHECK(shared.statistics(1).interventions >= 1);

    // Dirty eviction writes the modified line back to backing memory.
    shared.write32(0, 32, 0xAABBCCDDU);
    shared.write32(0, 64, 0x11223344U);
    shared.write32(0, 96, 0x55667788U);
    CHECK(shared.statistics(0).writebacks >= 1);
    shared.flush();
    CHECK(backing.read32(32) == 0xAABBCCDDU);
    CHECK(backing.read32(64) == 0x11223344U);
    CHECK(backing.read32(96) == 0x55667788U);

    // LR/SC reservations are invalidated by a peer store to the same line.
    shared.write64(0, 128, 40);
    CHECK(shared.load_reserved64(0, 128) == 40);
    shared.write64(1, 128, 41);
    CHECK(shared.store_conditional64(0, 128, 99) == 1);
    CHECK(shared.load_reserved64(0, 128) == 41);
    CHECK(shared.store_conditional64(0, 128, 42) == 0);
    CHECK(shared.read64(1, 128) == 42);
    CHECK(shared.atomic_fetch_add64(1, 128, 8) == 42);
    CHECK(shared.read64(0, 128) == 50);
    CHECK(shared.statistics(0).atomic_operations >= 3);

    // An 8-byte LR.D may span two smaller cache lines; either half-store
    // must invalidate its reservation granule.
    memory::Memory narrow_backing(64);
    memory::CoherentMemory narrow_lines(narrow_backing, 2, 4, 4);
    narrow_lines.write64(0, 0, 5);
    CHECK(narrow_lines.load_reserved64(0, 0) == 5);
    narrow_lines.write32(1, 4, 123);
    CHECK(narrow_lines.store_conditional64(0, 0, 6) == 1);

    bool rejected = false;
    try { memory::CoherentMemory invalid(backing, 0); (void)invalid; }
    catch (const Error& error) { rejected = error.code() == ErrorCode::InvalidConfiguration; }
    CHECK(rejected);

    return failures == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
}
