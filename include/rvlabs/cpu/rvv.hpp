#pragma once

#include "rvlabs/common/types.hpp"
#include "rvlabs/common/errors.hpp"
#include "rvlabs/memory/memory.hpp"

#include <array>
#include <cstddef>
#include <stdexcept>

namespace rvlabs::cpu {

// Deliberately bounded RVV 1.0 execution model: VLEN=128, SEW=32, LMUL=1.
// It implements vsetvli, selected vv integer operations, and unit-stride e32
// loads/stores. Unsupported vtype configurations set vill rather than
// silently executing with the wrong element geometry.
class RVVUnit {
public:
    static constexpr std::size_t REGISTER_COUNT = 32;
    static constexpr std::size_t VLEN_BITS = 128;
    static constexpr std::size_t ELEMENT_COUNT = 4;

    enum class Operation { Add, Subtract, Multiply, BitAnd, BitOr, BitXor };

    void reset() noexcept {
        registers_ = {};
        vl_ = 0;
        vtype_ = 0;
        vill_ = false;
    }

    [[nodiscard]] u64 configure(u64 avl, u16 type) noexcept {
        const u8 lmul = static_cast<u8>(type & 7U);
        const u8 sew = static_cast<u8>((type >> 3U) & 7U);
        const bool reserved = (type & 0x700U) != 0;
        vill_ = reserved || lmul != 0 || sew != 2;
        vtype_ = vill_ ? 0 : type;
        vl_ = vill_ ? 0 : (avl < ELEMENT_COUNT ? avl : ELEMENT_COUNT);
        return vl_;
    }

    [[nodiscard]] u64 vl() const noexcept { return vl_; }
    [[nodiscard]] u64 vtype() const noexcept {
        return vill_ ? (u64{1} << 63U) : vtype_;
    }
    [[nodiscard]] bool vill() const noexcept { return vill_; }

    [[nodiscard]] const std::array<u32, ELEMENT_COUNT>& read(u8 index) const {
        if (index >= REGISTER_COUNT) throw std::out_of_range("RVV register index out of range");
        return registers_[index];
    }

    void write(u8 index, const std::array<u32, ELEMENT_COUNT>& value) {
        if (index >= REGISTER_COUNT) throw std::out_of_range("RVV register index out of range");
        registers_[index] = value;
    }

    void execute(Operation operation, u8 vd, u8 vs1, u8 vs2, bool unmasked) {
        require_supported();
        validate_registers(vd, vs1, vs2);
        const auto lhs = registers_[vs1];
        const auto rhs = registers_[vs2];
        const u32 mask_bits = registers_[0][0];
        auto destination = registers_[vd];
        const bool mask_agnostic = (vtype_ & (u16{1} << 7U)) != 0;
        const bool tail_agnostic = (vtype_ & (u16{1} << 6U)) != 0;
        for (std::size_t i = 0; i < vl_; ++i) {
            const bool active = unmasked || ((mask_bits >> i) & 1U) != 0;
            if (!active) {
                if (mask_agnostic) destination[i] = 0xFFFF'FFFFU;
                continue;
            }
            switch (operation) {
            case Operation::Add: destination[i] = lhs[i] + rhs[i]; break;
            case Operation::Subtract: destination[i] = lhs[i] - rhs[i]; break;
            case Operation::Multiply: destination[i] = lhs[i] * rhs[i]; break;
            case Operation::BitAnd: destination[i] = lhs[i] & rhs[i]; break;
            case Operation::BitOr: destination[i] = lhs[i] | rhs[i]; break;
            case Operation::BitXor: destination[i] = lhs[i] ^ rhs[i]; break;
            }
        }
        if (tail_agnostic)
            for (std::size_t i = static_cast<std::size_t>(vl_); i < ELEMENT_COUNT; ++i)
                destination[i] = 0xFFFF'FFFFU;
        registers_[vd] = destination;
    }

    void execute_scalar(Operation operation, u8 vd, u8 vs2, u32 scalar, bool unmasked) {
        require_supported();
        if (vd >= REGISTER_COUNT || vs2 >= REGISTER_COUNT)
            throw std::out_of_range("RVV register index out of range");
        const auto source = registers_[vs2];
        const u32 mask_bits = registers_[0][0];
        auto destination = registers_[vd];
        const bool mask_agnostic = (vtype_ & (u16{1} << 7U)) != 0;
        const bool tail_agnostic = (vtype_ & (u16{1} << 6U)) != 0;
        for (std::size_t i = 0; i < vl_; ++i) {
            const bool active = unmasked || ((mask_bits >> i) & 1U) != 0;
            if (!active) {
                if (mask_agnostic) destination[i] = 0xFFFF'FFFFU;
                continue;
            }
            switch (operation) {
            case Operation::Add: destination[i] = source[i] + scalar; break;
            case Operation::Subtract: destination[i] = source[i] - scalar; break;
            case Operation::Multiply: destination[i] = source[i] * scalar; break;
            case Operation::BitAnd: destination[i] = source[i] & scalar; break;
            case Operation::BitOr: destination[i] = source[i] | scalar; break;
            case Operation::BitXor: destination[i] = source[i] ^ scalar; break;
            }
        }
        if (tail_agnostic)
            for (std::size_t i = static_cast<std::size_t>(vl_); i < ELEMENT_COUNT; ++i)
                destination[i] = 0xFFFF'FFFFU;
        registers_[vd] = destination;
    }

    template <typename Read32>
    void load32(u8 vd, address_t base, Read32&& read32, bool unmasked) {
        require_supported();
        if (vd >= REGISTER_COUNT) throw std::out_of_range("RVV register index out of range");
        auto destination = registers_[vd];
        const u32 mask_bits = registers_[0][0];
        const bool mask_agnostic = (vtype_ & (u16{1} << 7U)) != 0;
        const bool tail_agnostic = (vtype_ & (u16{1} << 6U)) != 0;
        for (std::size_t i = 0; i < vl_; ++i) {
            const bool active = unmasked || ((mask_bits >> i) & 1U) != 0;
            if (!active) {
                if (mask_agnostic) destination[i] = 0xFFFF'FFFFU;
                continue;
            }
            destination[i] = read32(base + static_cast<address_t>(i * sizeof(u32)));
        }
        if (tail_agnostic)
            for (std::size_t i = static_cast<std::size_t>(vl_); i < ELEMENT_COUNT; ++i)
                destination[i] = 0xFFFF'FFFFU;
        registers_[vd] = destination;
    }

    template <typename Read32, typename Write32>
    void store32(u8 vs3, address_t base, Read32&& read32, Write32&& write32, bool unmasked) {
        require_supported();
        if (vs3 >= REGISTER_COUNT) throw std::out_of_range("RVV register index out of range");
        const auto source = registers_[vs3];
        const u32 mask_bits = registers_[0][0];
        for (std::size_t i = 0; i < vl_; ++i) {
            const bool active = unmasked || ((mask_bits >> i) & 1U) != 0;
            if (active) (void)read32(base + static_cast<address_t>(i * sizeof(u32)));
        }
        for (std::size_t i = 0; i < vl_; ++i) {
            const bool active = unmasked || ((mask_bits >> i) & 1U) != 0;
            if (active) write32(base + static_cast<address_t>(i * sizeof(u32)), source[i]);
        }
    }

private:
    std::array<std::array<u32, ELEMENT_COUNT>, REGISTER_COUNT> registers_{};
    u64 vl_ = 0;
    u16 vtype_ = 0;
    bool vill_ = false;

    void require_supported() const {
        if (vill_) throw Error(ErrorCode::IllegalOperation, "RVV instruction with unsupported vtype");
    }
    static void validate_registers(u8 vd, u8 vs1, u8 vs2) {
        if (vd >= REGISTER_COUNT || vs1 >= REGISTER_COUNT || vs2 >= REGISTER_COUNT)
            throw std::out_of_range("RVV register index out of range");
    }
};

} // namespace rvlabs::cpu
