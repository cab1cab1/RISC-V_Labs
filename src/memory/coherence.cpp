#include "rvlabs/memory/coherence.hpp"
#include "rvlabs/common/errors.hpp"

#include <algorithm>
#include <bit>
#include <limits>
#include <stdexcept>
#include <utility>

namespace rvlabs::memory {
namespace {
[[nodiscard]] bool power_of_two(std::size_t value) noexcept {
    return value != 0 && (value & (value - 1U)) == 0;
}
}

CoherentMemory::CoherentMemory(Memory& backing, std::size_t core_count,
                               std::size_t cache_lines_per_core,
                               std::size_t line_size)
    : backing_(backing), capacity_(cache_lines_per_core), line_size_(line_size),
      caches_(core_count), statistics_(core_count),
      reservation_valid_(core_count, false), reservation_line_(core_count, 0) {
    if (core_count == 0 || cache_lines_per_core == 0 ||
        !power_of_two(line_size_) || line_size_ > backing_.size()) {
        throw Error(ErrorCode::InvalidConfiguration,
            "Invalid coherent-memory core count or cache geometry");
    }
}

void CoherentMemory::validate_core(std::size_t core) const {
    if (core >= caches_.size()) throw std::out_of_range("Core index out of range");
}

void CoherentMemory::validate_access(address_t address, std::size_t width) const {
    if (width == 0 || address > std::numeric_limits<address_t>::max() -
        static_cast<address_t>(width - 1U)) {
        throw MemoryError(ErrorCode::OutOfBounds, "Coherent-memory address overflow");
    }
    for (std::size_t i = 0; i < width; ++i)
        (void)backing_.read8(address + static_cast<address_t>(i));
}

const CoherentMemory::Statistics& CoherentMemory::statistics(std::size_t core) const {
    validate_core(core);
    return statistics_[core];
}

CoherentMemory::State CoherentMemory::state(std::size_t core, address_t address) const {
    validate_core(core);
    const u64 line_number = address / line_size_;
    const auto found = caches_[core].find(line_number);
    return found == caches_[core].end() ? State::Invalid : found->second.state;
}

void CoherentMemory::writeback(u64 line_number, const Line& line) {
    const address_t base = line_number * static_cast<address_t>(line_size_);
    for (std::size_t i = 0; i < line_size_; ++i) {
        const address_t address = base + static_cast<address_t>(i);
        if (address < backing_.size()) backing_.write8(address, line.bytes[i]);
    }
}

void CoherentMemory::evict_if_needed(std::size_t core) {
    auto& cache = caches_[core];
    if (cache.size() < capacity_) return;
    auto victim = std::min_element(cache.begin(), cache.end(),
        [](const auto& lhs, const auto& rhs) {
            return lhs.second.last_used < rhs.second.last_used;
        });
    if (victim->second.state == State::Modified) {
        writeback(victim->first, victim->second);
        ++statistics_[core].writebacks;
    }
    cache.erase(victim);
}

CoherentMemory::Line& CoherentMemory::acquire_line(std::size_t core, u64 line_number) {
    auto& cache = caches_[core];
    auto found = cache.find(line_number);
    if (found != cache.end()) {
        ++statistics_[core].hits;
        found->second.last_used = ++stamp_;
        return found->second;
    }

    ++statistics_[core].misses;
    evict_if_needed(core);
    Line incoming{};
    incoming.bytes.resize(line_size_);
    incoming.last_used = ++stamp_;
    bool shared = false;

    for (std::size_t peer = 0; peer < caches_.size(); ++peer) {
        if (peer == core) continue;
        auto peer_line = caches_[peer].find(line_number);
        if (peer_line == caches_[peer].end()) continue;
        shared = true;
        if (peer_line->second.state == State::Modified) {
            // A modified owner supplying a line to another reader must make
            // the newest bytes visible to backing memory before both copies
            // become Shared; otherwise a later flush loses the dirty data.
            writeback(line_number, peer_line->second);
            ++statistics_[peer].writebacks;
            peer_line->second.state = State::Shared;
            ++statistics_[core].interventions;
        } else if (peer_line->second.state == State::Exclusive) {
            peer_line->second.state = State::Shared;
            ++statistics_[core].interventions;
        }
        incoming.bytes = peer_line->second.bytes;
    }

    if (!shared) {
        const address_t base = line_number * static_cast<address_t>(line_size_);
        for (std::size_t i = 0; i < line_size_; ++i) {
            const address_t address = base + static_cast<address_t>(i);
            incoming.bytes[i] = address < backing_.size() ? backing_.read8(address) : 0;
        }
    }
    incoming.state = shared ? State::Shared : State::Exclusive;
    ++statistics_[core].line_transfers;
    return cache.emplace(line_number, std::move(incoming)).first->second;
}

u8 CoherentMemory::read_byte(std::size_t core, address_t address) {
    Line& line = acquire_line(core, address / line_size_);
    return line.bytes[static_cast<std::size_t>(address % line_size_)];
}

void CoherentMemory::write_byte(std::size_t core, address_t address, u8 value) {
    const u64 line_number = address / line_size_;
    Line& line = acquire_line(core, line_number);

    for (std::size_t peer = 0; peer < caches_.size(); ++peer) {
        if (peer == core) continue;
        auto found = caches_[peer].find(line_number);
        if (found != caches_[peer].end()) {
            if (found->second.state == State::Modified) {
                writeback(line_number, found->second);
                ++statistics_[peer].writebacks;
            }
            caches_[peer].erase(found);
            ++statistics_[core].invalidations;
        }
    }

    line.bytes[static_cast<std::size_t>(address % line_size_)] = value;
    line.state = State::Modified;
    line.last_used = ++stamp_;
}

u64 CoherentMemory::read_value(std::size_t core, address_t address, std::size_t width) {
    validate_core(core);
    validate_access(address, width);
    ++statistics_[core].reads;
    u64 result = 0;
    for (std::size_t i = 0; i < width; ++i)
        result |= static_cast<u64>(read_byte(core, address + static_cast<address_t>(i))) << (i * 8U);
    return result;
}

void CoherentMemory::invalidate_reservations(u64 line_number) noexcept {
    for (std::size_t core = 0; core < reservation_valid_.size(); ++core) {
        if (reservation_valid_[core] && reservation_line_[core] == line_number)
            reservation_valid_[core] = false;
    }
}

void CoherentMemory::write_value(std::size_t core, address_t address,
                                 u64 value, std::size_t width) {
    validate_core(core);
    validate_access(address, width);
    ++statistics_[core].writes;
    const u64 first_granule = address / 8U;
    const u64 last_granule = (address + static_cast<address_t>(width - 1U)) / 8U;
    for (u64 granule = first_granule; granule <= last_granule; ++granule)
        invalidate_reservations(granule);
    for (std::size_t i = 0; i < width; ++i)
        write_byte(core, address + static_cast<address_t>(i),
            static_cast<u8>(value >> (i * 8U)));
}

u8 CoherentMemory::read8(std::size_t core, address_t address) {
    return static_cast<u8>(read_value(core, address, 1));
}
u16 CoherentMemory::read16(std::size_t core, address_t address) {
    return static_cast<u16>(read_value(core, address, 2));
}
u32 CoherentMemory::read32(std::size_t core, address_t address) {
    return static_cast<u32>(read_value(core, address, 4));
}
u64 CoherentMemory::read64(std::size_t core, address_t address) {
    return read_value(core, address, 8);
}
void CoherentMemory::write8(std::size_t core, address_t address, u8 value) {
    write_value(core, address, value, 1);
}
void CoherentMemory::write16(std::size_t core, address_t address, u16 value) {
    write_value(core, address, value, 2);
}
void CoherentMemory::write32(std::size_t core, address_t address, u32 value) {
    write_value(core, address, value, 4);
}
void CoherentMemory::write64(std::size_t core, address_t address, u64 value) {
    write_value(core, address, value, 8);
}

u64 CoherentMemory::load_reserved(std::size_t core, address_t address, std::size_t width) {
    validate_core(core);
    if ((width != 4U && width != 8U) || (address & static_cast<address_t>(width - 1U)) != 0)
        throw MemoryError(ErrorCode::MemoryAlignmentError, "Misaligned or unsupported LR width");
    const u64 value = read_value(core, address, width);
    reservation_valid_[core] = true;
    reservation_line_[core] = address / 8U;
    ++statistics_[core].atomic_operations;
    return width == 4U ? static_cast<u64>(static_cast<i64>(static_cast<i32>(static_cast<u32>(value)))) : value;
}

u64 CoherentMemory::store_conditional(std::size_t core, address_t address, u64 value, std::size_t width) {
    validate_core(core);
    if ((width != 4U && width != 8U) || (address & static_cast<address_t>(width - 1U)) != 0)
        throw MemoryError(ErrorCode::MemoryAlignmentError, "Misaligned or unsupported SC width");
    validate_access(address, width);
    const bool success = reservation_valid_[core] && reservation_line_[core] == address / 8U;
    reservation_valid_[core] = false;
    ++statistics_[core].atomic_operations;
    if (!success) return 1;
    write_value(core, address, value, width);
    return 0;
}

u64 CoherentMemory::atomic_rmw(std::size_t core, address_t address, u64 value,
                               std::size_t width, AtomicOp operation) {
    validate_core(core);
    if ((width != 4U && width != 8U) || (address & static_cast<address_t>(width - 1U)) != 0)
        throw MemoryError(ErrorCode::MemoryAlignmentError, "Misaligned or unsupported AMO width");
    const u64 mask = width == 4U ? 0xFFFF'FFFFULL : ~u64{0};
    const u64 old_value = read_value(core, address, width) & mask;
    const u64 operand = value & mask;
    u64 replacement = old_value;
    switch (operation) {
    case AtomicOp::Swap: replacement = operand; break;
    case AtomicOp::Add: replacement = old_value + operand; break;
    case AtomicOp::Xor: replacement = old_value ^ operand; break;
    case AtomicOp::And: replacement = old_value & operand; break;
    case AtomicOp::Or: replacement = old_value | operand; break;
    case AtomicOp::Min:
        replacement = width == 4U
            ? (static_cast<i32>(static_cast<u32>(old_value)) < static_cast<i32>(static_cast<u32>(operand)) ? old_value : operand)
            : (std::bit_cast<i64>(old_value) < std::bit_cast<i64>(operand) ? old_value : operand);
        break;
    case AtomicOp::Max:
        replacement = width == 4U
            ? (static_cast<i32>(static_cast<u32>(old_value)) > static_cast<i32>(static_cast<u32>(operand)) ? old_value : operand)
            : (std::bit_cast<i64>(old_value) > std::bit_cast<i64>(operand) ? old_value : operand);
        break;
    case AtomicOp::MinUnsigned: replacement = old_value < operand ? old_value : operand; break;
    case AtomicOp::MaxUnsigned: replacement = old_value > operand ? old_value : operand; break;
    }
    write_value(core, address, replacement & mask, width);
    ++statistics_[core].atomic_operations;
    return width == 4U
        ? static_cast<u64>(static_cast<i64>(static_cast<i32>(static_cast<u32>(old_value))))
        : old_value;
}

u64 CoherentMemory::load_reserved64(std::size_t core, address_t address) {
    return load_reserved(core, address, 8);
}
u64 CoherentMemory::store_conditional64(std::size_t core, address_t address, u64 value) {
    return store_conditional(core, address, value, 8);
}
u64 CoherentMemory::atomic_fetch_add64(std::size_t core, address_t address, u64 value) {
    return atomic_rmw(core, address, value, 8, AtomicOp::Add);
}

void CoherentMemory::flush() {
    for (std::size_t core = 0; core < caches_.size(); ++core) {
        for (auto& [line_number, line] : caches_[core]) {
            if (line.state == State::Modified) {
                writeback(line_number, line);
                ++statistics_[core].writebacks;
                line.state = State::Exclusive;
            }
        }
    }
}

} // namespace rvlabs::memory
