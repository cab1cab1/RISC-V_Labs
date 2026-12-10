#pragma once

#include "rvlabs/common/types.hpp"
#include "rvlabs/memory/memory_region.hpp"

#include <cstddef>
#include <vector>

namespace rvlabs::memory {

class Memory {
public:
    explicit Memory(std::size_t size);

    [[nodiscard]] std::size_t size() const noexcept;

    [[nodiscard]] u8 read8(address_t address) const;
    [[nodiscard]] u16 read16(address_t address) const;
    [[nodiscard]] u32 read32(address_t address) const;
    [[nodiscard]] u64 read64(address_t address) const;

    void write8(address_t address, u8 value);
    void write16(address_t address, u16 value);
    void write32(address_t address, u32 value);
    void write64(address_t address, u64 value);

    void load(
        address_t address,
        const std::vector<u8>& data
    );

    void clear() noexcept;

private:
    std::vector<u8> data_;

    void check_bounds(
        address_t address,
        std::size_t access_size
    ) const;
};

} // namespace rvlabs::memory
