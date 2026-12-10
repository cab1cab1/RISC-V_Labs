#include "rvlabs/memory/memory.hpp"
#include "rvlabs/common/errors.hpp"
#include <algorithm>
#include <limits>

namespace rvlabs::memory {

Memory::Memory(std::size_t size) : data_(size, 0) {}

std::size_t Memory::size() const noexcept {
    return data_.size();
}

void Memory::check_bounds(address_t address, std::size_t access_size) const {
    if (address > static_cast<address_t>(std::numeric_limits<std::size_t>::max())) {
        throw MemoryError(ErrorCode::OutOfBounds, "Address cannot be represented by size_t");
    }
    const auto offset = static_cast<std::size_t>(address);
    if (offset > data_.size() || access_size > data_.size() - offset) {
        throw MemoryError(ErrorCode::OutOfBounds, "Memory access is out of bounds");
    }
}

u8 Memory::read8(address_t address) const {
    check_bounds(address, 1);
    return data_[static_cast<std::size_t>(address)];
}

u16 Memory::read16(address_t address) const {
    check_bounds(address, 2);
    const auto i = static_cast<std::size_t>(address);
    return static_cast<u16>(static_cast<u16>(data_[i]) |
        static_cast<u16>(static_cast<u16>(data_[i + 1]) << 8U));
}

u32 Memory::read32(address_t address) const {
    check_bounds(address, 4);
    const auto i = static_cast<std::size_t>(address);
    u32 value = 0;
    for (std::size_t byte = 0; byte < 4; ++byte) {
        value |= static_cast<u32>(data_[i + byte]) << (byte * 8U);
    }
    return value;
}

u64 Memory::read64(address_t address) const {
    check_bounds(address, 8);
    const auto i = static_cast<std::size_t>(address);
    u64 value = 0;
    for (std::size_t byte = 0; byte < 8; ++byte) {
        value |= static_cast<u64>(data_[i + byte]) << (byte * 8U);
    }
    return value;
}

void Memory::write8(address_t address, u8 value) {
    check_bounds(address, 1);
    data_[static_cast<std::size_t>(address)] = value;
}

void Memory::write16(address_t address, u16 value) {
    check_bounds(address, 2);
    const auto i = static_cast<std::size_t>(address);
    for (std::size_t byte = 0; byte < 2; ++byte) {
        data_[i + byte] = static_cast<u8>(value >> (byte * 8U));
    }
}

void Memory::write32(address_t address, u32 value) {
    check_bounds(address, 4);
    const auto i = static_cast<std::size_t>(address);
    for (std::size_t byte = 0; byte < 4; ++byte) {
        data_[i + byte] = static_cast<u8>(value >> (byte * 8U));
    }
}

void Memory::write64(address_t address, u64 value) {
    check_bounds(address, 8);
    const auto i = static_cast<std::size_t>(address);
    for (std::size_t byte = 0; byte < 8; ++byte) {
        data_[i + byte] = static_cast<u8>(value >> (byte * 8U));
    }
}

void Memory::load(address_t address, const std::vector<u8>& data) {
    check_bounds(address, data.size());
    const auto i = static_cast<std::size_t>(address);
    std::copy(data.begin(), data.end(),
        data_.begin() + static_cast<std::ptrdiff_t>(i));
}

void Memory::clear() noexcept {
    std::fill(data_.begin(), data_.end(), 0);
}

} // namespace rvlabs::memory
