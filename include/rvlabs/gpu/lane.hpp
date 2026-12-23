#pragma once

#include "rvlabs/common/types.hpp"
#include "rvlabs/gpu/vector.hpp"

#include <array>
#include <cstddef>

namespace rvlabs::gpu {

struct Lane {
    static constexpr std::size_t REGISTER_COUNT = 32;

    u32 id = 0;
    bool active = true;
    u64 execution_mask = 0;
    u32 predicate = 0;
    std::array<u32, REGISTER_COUNT> registers{};
    std::array<address_t, REGISTER_COUNT> address_registers{};
    std::array<Vector128, REGISTER_COUNT> vector_registers{};

    [[nodiscard]] u32 read_register(u8 index) const;
    void write_register(u8 index, u32 value);
    [[nodiscard]] address_t read_address_register(u8 index) const;
    void write_address_register(u8 index, address_t value);
    [[nodiscard]] const Vector128& read_vector_register(u8 index) const;
    void write_vector_register(u8 index, const Vector128& value);
    void reset() noexcept;
};

} // namespace rvlabs::gpu
