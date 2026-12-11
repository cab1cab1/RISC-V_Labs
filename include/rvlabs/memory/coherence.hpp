#pragma once

#include "rvlabs/common/types.hpp"
#include "rvlabs/memory/memory.hpp"

#include <cstddef>
#include <cstdint>
#include <unordered_map>
#include <vector>

namespace rvlabs::memory {

// Deterministic, blocking, write-back MESI-style private-cache model.
// It models coherence transactions, not wall-clock parallel execution.
class CoherentMemory {
public:
    enum class State : u8 { Invalid, Shared, Exclusive, Modified };

    struct Statistics {
        u64 reads = 0;
        u64 writes = 0;
        u64 hits = 0;
        u64 misses = 0;
        u64 invalidations = 0;
        u64 interventions = 0;
        u64 writebacks = 0;
        u64 line_transfers = 0;
        u64 atomic_operations = 0;
    };

    CoherentMemory(Memory& backing, std::size_t core_count,
                   std::size_t cache_lines_per_core = 64,
                   std::size_t line_size = 64);

    [[nodiscard]] std::size_t core_count() const noexcept { return caches_.size(); }
    [[nodiscard]] std::size_t line_size() const noexcept { return line_size_; }
    [[nodiscard]] const Statistics& statistics(std::size_t core) const;
    [[nodiscard]] State state(std::size_t core, address_t address) const;

    [[nodiscard]] u8 read8(std::size_t core, address_t address);
    [[nodiscard]] u16 read16(std::size_t core, address_t address);
    [[nodiscard]] u32 read32(std::size_t core, address_t address);
    [[nodiscard]] u64 read64(std::size_t core, address_t address);

    void write8(std::size_t core, address_t address, u8 value);
    void write16(std::size_t core, address_t address, u16 value);
    void write32(std::size_t core, address_t address, u32 value);
    void write64(std::size_t core, address_t address, u64 value);

    // Write back modified lines and leave all resident lines clean.
    void flush();

    enum class AtomicOp : u8 { Swap, Add, Xor, And, Or, Min, Max, MinUnsigned, MaxUnsigned };
    // Serialized LR/SC and AMO operations. Width is exactly 4 or 8 bytes.
    [[nodiscard]] u64 load_reserved(std::size_t core, address_t address, std::size_t width);
    [[nodiscard]] u64 store_conditional(std::size_t core, address_t address, u64 value, std::size_t width);
    [[nodiscard]] u64 atomic_rmw(std::size_t core, address_t address, u64 value, std::size_t width, AtomicOp operation);
    [[nodiscard]] u64 load_reserved64(std::size_t core, address_t address);
    [[nodiscard]] u64 store_conditional64(std::size_t core, address_t address, u64 value);
    [[nodiscard]] u64 atomic_fetch_add64(std::size_t core, address_t address, u64 value);

private:
    struct Line {
        State state = State::Invalid;
        std::vector<u8> bytes;
        u64 last_used = 0;
    };

    Memory& backing_;
    std::size_t capacity_ = 0;
    std::size_t line_size_ = 0;
    u64 stamp_ = 0;
    std::vector<std::unordered_map<u64, Line>> caches_;
    std::vector<Statistics> statistics_;
    std::vector<bool> reservation_valid_;
    std::vector<u64> reservation_line_;

    void validate_core(std::size_t core) const;
    void validate_access(address_t address, std::size_t width) const;
    void invalidate_reservations(u64 line_number) noexcept;
    [[nodiscard]] Line& acquire_line(std::size_t core, u64 line_number);
    void evict_if_needed(std::size_t core);
    void writeback(u64 line_number, const Line& line);
    [[nodiscard]] u8 read_byte(std::size_t core, address_t address);
    void write_byte(std::size_t core, address_t address, u8 value);
    [[nodiscard]] u64 read_value(std::size_t core, address_t address, std::size_t width);
    void write_value(std::size_t core, address_t address, u64 value, std::size_t width);
};

} // namespace rvlabs::memory
