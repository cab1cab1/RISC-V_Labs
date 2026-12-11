#include "rvlabs/memory/cache.hpp"
#include "rvlabs/common/errors.hpp"

#include <algorithm>
#include <limits>
#include <stdexcept>

namespace rvlabs::memory {
namespace {
[[nodiscard]] bool is_power_of_two(std::size_t value) noexcept {
    return value != 0 && (value & (value - 1U)) == 0;
}
}

Cache::Cache(Memory& backing, CacheConfig config, CachePolicy policy,
             ReplacementPolicy replacement)
    : backing_(backing), config_(config), policy_(policy), replacement_(replacement) {
    if (!is_power_of_two(config_.line_size) || config_.capacity_bytes == 0 ||
        config_.capacity_bytes % config_.line_size != 0 ||
        config_.hit_latency == 0 || config_.miss_latency == 0) {
        throw Error(ErrorCode::InvalidConfiguration, "Invalid cache capacity, line size, or latency");
    }

    const std::size_t line_count = config_.capacity_bytes / config_.line_size;
    if (policy_ == CachePolicy::DirectMapped) config_.associativity = 1;
    else if (policy_ == CachePolicy::FullyAssociative) config_.associativity = line_count;

    if (config_.associativity == 0 || config_.associativity > line_count ||
        line_count % config_.associativity != 0) {
        throw Error(ErrorCode::InvalidConfiguration, "Cache associativity must divide the line count");
    }

    set_count_ = line_count / config_.associativity;
    sets_.resize(set_count_);
    for (auto& set : sets_) {
        set.resize(config_.associativity);
        for (auto& line : set) line.bytes.resize(config_.line_size, 0);
    }
}

void Cache::reset() noexcept {
    stats_ = {};
    stamp_ = 0;
    random_state_ = 0x9E3779B97F4A7C15ULL;
    for (auto& set : sets_) {
        for (auto& line : set) {
            line.valid = false;
            line.tag = 0;
            line.inserted = 0;
            line.touched = 0;
            std::fill(line.bytes.begin(), line.bytes.end(), 0);
        }
    }
}

Cache::Line* Cache::find_line(address_t address) noexcept {
    const u64 line_number = address / config_.line_size;
    const std::size_t set_index = static_cast<std::size_t>(line_number % set_count_);
    const u64 tag = line_number / set_count_;
    for (auto& line : sets_[set_index]) {
        if (line.valid && line.tag == tag) return &line;
    }
    return nullptr;
}

const Cache::Line* Cache::find_line(address_t address) const noexcept {
    const u64 line_number = address / config_.line_size;
    const std::size_t set_index = static_cast<std::size_t>(line_number % set_count_);
    const u64 tag = line_number / set_count_;
    for (const auto& line : sets_[set_index]) {
        if (line.valid && line.tag == tag) return &line;
    }
    return nullptr;
}

Cache::Line& Cache::fill_line(address_t address) {
    const u64 line_number = address / config_.line_size;
    const std::size_t set_index = static_cast<std::size_t>(line_number % set_count_);
    const u64 tag = line_number / set_count_;
    auto& set = sets_[set_index];

    auto victim = std::find_if(set.begin(), set.end(),
        [](const Line& line) { return !line.valid; });
    if (victim == set.end()) {
        if (replacement_ == ReplacementPolicy::LRU) {
            victim = std::min_element(set.begin(), set.end(),
                [](const Line& a, const Line& b) { return a.touched < b.touched; });
        } else if (replacement_ == ReplacementPolicy::FIFO) {
            victim = std::min_element(set.begin(), set.end(),
                [](const Line& a, const Line& b) { return a.inserted < b.inserted; });
        } else {
            random_state_ ^= random_state_ << 13U;
            random_state_ ^= random_state_ >> 7U;
            random_state_ ^= random_state_ << 17U;
            victim = set.begin() + static_cast<std::ptrdiff_t>(random_state_ % set.size());
        }
        ++stats_.evictions;
    }

    victim->valid = true;
    victim->tag = tag;
    victim->inserted = ++stamp_;
    victim->touched = stamp_;
    const address_t base = line_number * static_cast<address_t>(config_.line_size);
    for (std::size_t i = 0; i < config_.line_size; ++i) {
        const address_t current = base + static_cast<address_t>(i);
        victim->bytes[i] = current < backing_.size() ? backing_.read8(current) : 0;
    }
    return *victim;
}

cycle_t Cache::touch(address_t address) {
    ++stamp_;
    if (Line* line = find_line(address)) {
        ++stats_.hits;
        line->touched = stamp_;
        return static_cast<cycle_t>(config_.hit_latency);
    }
    ++stats_.misses;
    return static_cast<cycle_t>(config_.miss_latency);
}

void Cache::validate(address_t address, std::size_t width) const {
    validate_range(address, width);
}

void Cache::invalidate(address_t address) noexcept {
    if (Line* line = find_line(address)) line->valid = false;
}

void Cache::validate_range(address_t address, std::size_t width) const {
    if (width == 0 || address > std::numeric_limits<address_t>::max() -
        static_cast<address_t>(width - 1U)) {
        throw MemoryError(ErrorCode::OutOfBounds, "Cache access address overflow");
    }
    for (std::size_t i = 0; i < width; ++i)
        (void)backing_.read8(address + static_cast<address_t>(i));
}

u64 Cache::read_value(address_t address, std::size_t width, cycle_t& latency) {
    validate_range(address, width);
    ++stats_.reads;
    latency = 0;
    u64 value = 0;
    u64 previous_line = std::numeric_limits<u64>::max();
    for (std::size_t i = 0; i < width; ++i) {
        const address_t current = address + static_cast<address_t>(i);
        const u64 line_number = current / config_.line_size;
        if (line_number != previous_line) {
            const bool hit = find_line(current) != nullptr;
            latency += touch(current);
            if (!hit) (void)fill_line(current);
            previous_line = line_number;
        }
        const Line* line = find_line(current);
        if (line == nullptr) throw Error(ErrorCode::SimulationError, "Cache line fill failed");
        const std::size_t offset = static_cast<std::size_t>(current % config_.line_size);
        value |= static_cast<u64>(line->bytes[offset]) << (i * 8U);
    }
    return value;
}

cycle_t Cache::write_value(address_t address, u64 value, std::size_t width) {
    validate_range(address, width);
    ++stats_.writes;
    cycle_t latency = 0;
    u64 previous_line = std::numeric_limits<u64>::max();
    for (std::size_t i = 0; i < width; ++i) {
        const address_t current = address + static_cast<address_t>(i);
        const u64 line_number = current / config_.line_size;
        if (line_number != previous_line) {
            latency += touch(current);
            previous_line = line_number;
        }
        const u8 byte = static_cast<u8>(value >> (i * 8U));
        backing_.write8(current, byte);
        if (Line* line = find_line(current)) {
            const std::size_t offset = static_cast<std::size_t>(current % config_.line_size);
            line->bytes[offset] = byte;
        }
    }
    return latency;
}

CacheRead<u8> Cache::read8(address_t address) {
    cycle_t latency = 0;
    return {static_cast<u8>(read_value(address, 1, latency)), latency};
}
CacheRead<u16> Cache::read16(address_t address) {
    cycle_t latency = 0;
    return {static_cast<u16>(read_value(address, 2, latency)), latency};
}
CacheRead<u32> Cache::read32(address_t address) {
    cycle_t latency = 0;
    return {static_cast<u32>(read_value(address, 4, latency)), latency};
}
CacheRead<u64> Cache::read64(address_t address) {
    cycle_t latency = 0;
    return {read_value(address, 8, latency), latency};
}
cycle_t Cache::write8(address_t address, u8 value) { return write_value(address, value, 1); }
cycle_t Cache::write16(address_t address, u16 value) { return write_value(address, value, 2); }
cycle_t Cache::write32(address_t address, u32 value) { return write_value(address, value, 4); }
cycle_t Cache::write64(address_t address, u64 value) { return write_value(address, value, 8); }


CacheHierarchy::CacheHierarchy(Memory& backing, std::size_t core_count,
                               CacheConfig l1_config, CacheConfig l2_config,
                               cycle_t memory_latency)
    : backing_(backing), l2_(backing, l2_config), memory_latency_(memory_latency) {
    if (core_count == 0 || memory_latency_ == 0)
        throw Error(ErrorCode::InvalidConfiguration,
            "Cache hierarchy requires at least one core and non-zero memory latency");
    l1_.reserve(core_count);
    for (std::size_t core = 0; core < core_count; ++core)
        l1_.push_back(std::make_unique<Cache>(backing_, l1_config));
}

void CacheHierarchy::reset() noexcept {
    for (auto& cache : l1_) cache->reset();
    l2_.reset();
    stats_ = {};
}

void CacheHierarchy::validate(std::size_t core, address_t address, std::size_t width) const {
    validate_core(core);
    validate_access(address, width);
}

void CacheHierarchy::validate_core(std::size_t core) const {
    if (core >= l1_.size()) throw std::out_of_range("Cache hierarchy core index out of range");
}

void CacheHierarchy::validate_access(address_t address, std::size_t width) const {
    if (width == 0 || width > sizeof(u64) ||
        address > std::numeric_limits<address_t>::max() - static_cast<address_t>(width - 1U))
        throw MemoryError(ErrorCode::OutOfBounds, "Cache hierarchy access address overflow");
    for (std::size_t offset = 0; offset < width; ++offset)
        (void)backing_.read8(address + static_cast<address_t>(offset));
}

u64 CacheHierarchy::read_value(std::size_t core, address_t address,
                               std::size_t width, cycle_t& latency) {
    validate_core(core);
    validate_access(address, width);
    ++stats_.reads;
    latency = 0;
    u64 value = 0;
    std::size_t offset = 0;
    Cache& upper = *l1_[core];
    while (offset < width) {
        const address_t current = address + static_cast<address_t>(offset);
        const std::size_t line_remaining = upper.config_.line_size -
            static_cast<std::size_t>(current % upper.config_.line_size);
        const std::size_t chunk = std::min(width - offset, line_remaining);
        const bool upper_hit = upper.find_line(current) != nullptr;
        cycle_t upper_latency = 0;
        const u64 part = upper.read_value(current, chunk, upper_latency);
        if (upper_latency > std::numeric_limits<cycle_t>::max() - latency)
            throw Error(ErrorCode::InvalidConfiguration, "Cache hierarchy L1 read latency overflow");
        latency += upper_latency;
        if (upper_hit) {
            ++stats_.l1_hits;
        } else {
            ++stats_.l1_misses;
            const u64 hits_before = l2_.stats_.hits;
            const u64 misses_before = l2_.stats_.misses;
            cycle_t lower_latency = 0;
            (void)l2_.read_value(current, chunk, lower_latency);
            const u64 lower_hits = l2_.stats_.hits - hits_before;
            const u64 lower_misses = l2_.stats_.misses - misses_before;
            stats_.l2_hits += lower_hits;
            stats_.l2_misses += lower_misses;
            stats_.memory_reads += lower_misses;
            if (lower_misses != 0 &&
                memory_latency_ > std::numeric_limits<cycle_t>::max() / lower_misses)
                throw Error(ErrorCode::InvalidConfiguration, "Cache hierarchy read latency overflow");
            const cycle_t memory_delay = lower_misses * memory_latency_;
            if (lower_latency > std::numeric_limits<cycle_t>::max() - latency ||
                memory_delay > std::numeric_limits<cycle_t>::max() - latency - lower_latency)
                throw Error(ErrorCode::InvalidConfiguration, "Cache hierarchy read latency overflow");
            latency += lower_latency + memory_delay;
        }
        value |= part << (offset * 8U);
        offset += chunk;
    }
    return value;
}

cycle_t CacheHierarchy::write_value(std::size_t core, address_t address,
                                    u64 value, std::size_t width) {
    validate_core(core);
    validate_access(address, width);
    ++stats_.writes;
    cycle_t latency = 0;
    std::size_t offset = 0;
    Cache& upper = *l1_[core];
    while (offset < width) {
        const address_t current = address + static_cast<address_t>(offset);
        const std::size_t line_remaining = upper.config_.line_size -
            static_cast<std::size_t>(current % upper.config_.line_size);
        const std::size_t chunk = std::min(width - offset, line_remaining);
        const u64 part = value >> (offset * 8U);
        const bool upper_hit = upper.find_line(current) != nullptr;
        const cycle_t upper_latency = upper.write_value(current, part, chunk);
        if (upper_latency > std::numeric_limits<cycle_t>::max() - latency)
            throw Error(ErrorCode::InvalidConfiguration, "Cache hierarchy L1 write latency overflow");
        latency += upper_latency;
        if (upper_hit) ++stats_.l1_hits;
        else ++stats_.l1_misses;

        const u64 hits_before = l2_.stats_.hits;
        const u64 misses_before = l2_.stats_.misses;
        const cycle_t lower_latency = l2_.write_value(current, part, chunk);
        const u64 lower_hits = l2_.stats_.hits - hits_before;
        const u64 lower_misses = l2_.stats_.misses - misses_before;
        stats_.l2_hits += lower_hits;
        stats_.l2_misses += lower_misses;
        stats_.memory_writes += lower_hits + lower_misses;
        if (lower_latency > std::numeric_limits<cycle_t>::max() - latency ||
            memory_latency_ > std::numeric_limits<cycle_t>::max() - latency - lower_latency)
            throw Error(ErrorCode::InvalidConfiguration, "Cache hierarchy write latency overflow");
        latency += lower_latency + memory_latency_;

        // Write-through keeps backing memory and L2 current. Invalidate peer
        // private L1 copies so a subsequent load cannot observe stale data.
        for (std::size_t peer = 0; peer < l1_.size(); ++peer) {
            if (peer == core) continue;
            if (l1_[peer]->find_line(current) != nullptr) {
                l1_[peer]->invalidate(current);
                ++stats_.l1_invalidations;
            }
        }
        offset += chunk;
    }
    return latency;
}

CacheRead<u8> CacheHierarchy::read8(std::size_t core, address_t address) {
    cycle_t latency = 0;
    return {static_cast<u8>(read_value(core, address, 1, latency)), latency};
}
CacheRead<u16> CacheHierarchy::read16(std::size_t core, address_t address) {
    cycle_t latency = 0;
    return {static_cast<u16>(read_value(core, address, 2, latency)), latency};
}
CacheRead<u32> CacheHierarchy::read32(std::size_t core, address_t address) {
    cycle_t latency = 0;
    return {static_cast<u32>(read_value(core, address, 4, latency)), latency};
}
CacheRead<u64> CacheHierarchy::read64(std::size_t core, address_t address) {
    cycle_t latency = 0;
    return {read_value(core, address, 8, latency), latency};
}
cycle_t CacheHierarchy::write8(std::size_t core, address_t address, u8 value) {
    return write_value(core, address, value, 1);
}
cycle_t CacheHierarchy::write16(std::size_t core, address_t address, u16 value) {
    return write_value(core, address, value, 2);
}
cycle_t CacheHierarchy::write32(std::size_t core, address_t address, u32 value) {
    return write_value(core, address, value, 4);
}
cycle_t CacheHierarchy::write64(std::size_t core, address_t address, u64 value) {
    return write_value(core, address, value, 8);
}

} // namespace rvlabs::memory
