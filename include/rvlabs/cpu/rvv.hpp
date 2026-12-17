#pragma once

#include "rvlabs/common/types.hpp"
#include "rvlabs/common/errors.hpp"

#include <array>
#include <bit>
#include <cstddef>
#include <stdexcept>

namespace rvlabs::cpu {

// Bounded RVV 1.0 execution model: VLEN=128, SEW=32, LMUL=1. It models a
// useful integer-vector subset, vector CSRs, restartable memory operations,
// and unit-stride/strided e32 memory forms. Unsupported vtypes set vill.
class RVVUnit {
public:
    static constexpr std::size_t REGISTER_COUNT = 32;
    static constexpr std::size_t VLEN_BITS = 128;
    static constexpr std::size_t ELEMENT_COUNT = 4;
    static constexpr u16 VSTART = 0x008;
    static constexpr u16 VXSAT = 0x009;
    static constexpr u16 VXRM = 0x00A;
    static constexpr u16 VCSR = 0x00F;
    static constexpr u16 VL = 0xC20;
    static constexpr u16 VTYPE = 0xC21;
    static constexpr u16 VLENB = 0xC22;

    enum class Operation {
        Add, Subtract, ReverseSubtract, Multiply, BitAnd, BitOr, BitXor,
        MinUnsigned, MinSigned, MaxUnsigned, MaxSigned,
        ShiftLeft, ShiftRightLogical, ShiftRightArithmetic
    };
    enum class Compare {
        Equal, NotEqual, LessUnsigned, LessSigned,
        LessEqualUnsigned, LessEqualSigned, GreaterUnsigned, GreaterSigned
    };

    void reset() noexcept {
        registers_ = {};
        vl_ = 0;
        vtype_ = 0;
        vstart_ = 0;
        vxsat_ = 0;
        vxrm_ = 0;
        vill_ = false;
    }

    [[nodiscard]] u64 configure(u64 avl, u16 type) noexcept {
        const u8 lmul = static_cast<u8>(type & 7U);
        const u8 sew = static_cast<u8>((type >> 3U) & 7U);
        const bool reserved = (type & 0x700U) != 0;
        vill_ = reserved || lmul != 0 || sew != 2;
        vtype_ = vill_ ? 0 : type;
        vl_ = vill_ ? 0 : (avl < ELEMENT_COUNT ? avl : ELEMENT_COUNT);
        vstart_ = 0;
        return vl_;
    }

    [[nodiscard]] u64 vl() const noexcept { return vl_; }
    [[nodiscard]] u64 vstart() const noexcept { return vstart_; }
    [[nodiscard]] u64 vtype() const noexcept {
        return vill_ ? (u64{1} << 63U) : vtype_;
    }
    [[nodiscard]] u64 vlenb() const noexcept { return VLEN_BITS / 8U; }
    [[nodiscard]] bool vill() const noexcept { return vill_; }

    [[nodiscard]] u64 read_csr(u16 address) const {
        switch (address) {
        case VSTART: return vstart_;
        case VXSAT: return vxsat_;
        case VXRM: return vxrm_;
        case VCSR: return (static_cast<u64>(vxsat_) << 2U) | vxrm_;
        case VL: return vl_;
        case VTYPE: return vtype();
        case VLENB: return vlenb();
        default: throw Error(ErrorCode::IllegalOperation, "Unsupported vector CSR address");
        }
    }

    void write_csr(u16 address, u64 value) {
        switch (address) {
        case VSTART: vstart_ = value; break;
        case VXSAT: vxsat_ = static_cast<u8>(value & 1U); break;
        case VXRM: vxrm_ = static_cast<u8>(value & 3U); break;
        case VCSR:
            vxsat_ = static_cast<u8>((value >> 2U) & 1U);
            vxrm_ = static_cast<u8>(value & 3U);
            break;
        case VL: case VTYPE: case VLENB:
            throw Error(ErrorCode::IllegalOperation, "Attempt to write a read-only vector CSR");
        default: throw Error(ErrorCode::IllegalOperation, "Unsupported vector CSR address");
        }
    }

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
        const auto lhs = registers_[vs2];
        const auto rhs = registers_[vs1];
        const u32 mask_bits = registers_[0][0];
        auto destination = registers_[vd];
        const bool mask_agnostic = (vtype_ & (u16{1} << 7U)) != 0;
        const bool tail_agnostic = (vtype_ & (u16{1} << 6U)) != 0;
        for (u64 i = vstart_; i < vl_; ++i) {
            const bool active = unmasked || ((mask_bits >> i) & 1U) != 0;
            if (!active) {
                if (mask_agnostic) destination[static_cast<std::size_t>(i)] = 0xFFFF'FFFFU;
                continue;
            }
            destination[static_cast<std::size_t>(i)] = apply(operation,
                lhs[static_cast<std::size_t>(i)], rhs[static_cast<std::size_t>(i)]);
        }
        apply_tail_agnostic(destination, tail_agnostic, vl_);
        registers_[vd] = destination;
        vstart_ = 0;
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
        for (u64 i = vstart_; i < vl_; ++i) {
            const bool active = unmasked || ((mask_bits >> i) & 1U) != 0;
            if (!active) {
                if (mask_agnostic) destination[static_cast<std::size_t>(i)] = 0xFFFF'FFFFU;
                continue;
            }
            const u32 element = source[static_cast<std::size_t>(i)];
            destination[static_cast<std::size_t>(i)] = operation == Operation::ReverseSubtract
                ? scalar - element : apply(operation, element, scalar);
        }
        apply_tail_agnostic(destination, tail_agnostic, vl_);
        registers_[vd] = destination;
        vstart_ = 0;
    }

    void execute_compare(Compare operation, u8 vd, u8 vs2, u8 vs1, bool unmasked) {
        require_supported();
        validate_registers(vd, vs2, vs1);
        const auto lhs = registers_[vs2];
        const auto rhs = registers_[vs1];
        const u32 mask_bits = registers_[0][0];
        u32 destination = registers_[vd][0];
        const bool mask_agnostic = (vtype_ & (u16{1} << 7U)) != 0;
        const bool tail_agnostic = (vtype_ & (u16{1} << 6U)) != 0;
        for (u64 i = vstart_; i < vl_; ++i) {
            const u32 bit = u32{1} << static_cast<unsigned>(i);
            const bool active = unmasked || ((mask_bits >> i) & 1U) != 0;
            if (!active) {
                if (mask_agnostic) destination |= bit;
                continue;
            }
            if (compare(operation, lhs[static_cast<std::size_t>(i)],
                        rhs[static_cast<std::size_t>(i)]))
                destination |= bit;
            else destination &= ~bit;
        }
        if (tail_agnostic)
            for (u64 i = vl_; i < ELEMENT_COUNT; ++i)
                destination |= u32{1} << static_cast<unsigned>(i);
        registers_[vd][0] = destination;
        vstart_ = 0;
    }

    template <typename Read32>
    void load32(u8 vd, address_t base, Read32&& read32, bool unmasked) {
        load32_strided(vd, base, sizeof(u32), static_cast<Read32&&>(read32), unmasked);
    }

    template <typename Read32, typename Write32>
    void store32(u8 vs3, address_t base, Read32&& read32, Write32&& write32, bool unmasked) {
        store32_strided(vs3, base, sizeof(u32), static_cast<Read32&&>(read32),
            static_cast<Write32&&>(write32), unmasked);
    }

    template <typename Read32>
    void load32_strided(u8 vd, address_t base, u64 stride, Read32&& read32, bool unmasked) {
        require_supported();
        if (vd >= REGISTER_COUNT) throw std::out_of_range("RVV register index out of range");
        auto destination = registers_[vd];
        const u32 mask_bits = registers_[0][0];
        const bool mask_agnostic = (vtype_ & (u16{1} << 7U)) != 0;
        const bool tail_agnostic = (vtype_ & (u16{1} << 6U)) != 0;
        for (u64 i = vstart_; i < vl_; ++i) {
            const bool active = unmasked || ((mask_bits >> i) & 1U) != 0;
            if (!active) {
                if (mask_agnostic) destination[static_cast<std::size_t>(i)] = 0xFFFF'FFFFU;
                continue;
            }
            try {
                destination[static_cast<std::size_t>(i)] =
                    read32(strided_address(base, stride, i));
            } catch (...) {
                vstart_ = i;
                registers_[vd] = destination;
                throw;
            }
        }
        apply_tail_agnostic(destination, tail_agnostic, vl_);
        registers_[vd] = destination;
        vstart_ = 0;
    }

    template <typename Read32, typename Write32>
    void store32_strided(u8 vs3, address_t base, u64 stride, Read32&& read32,
                         Write32&& write32, bool unmasked) {
        require_supported();
        if (vs3 >= REGISTER_COUNT) throw std::out_of_range("RVV register index out of range");
        const auto source = registers_[vs3];
        const u32 mask_bits = registers_[0][0];
        // Commit each active element as it is processed. A fault leaves prior
        // stores visible and vstart points at the first element to retry.
        (void)read32; // Kept in the API for symmetry with vector loads.
        for (u64 i = vstart_; i < vl_; ++i) {
            const bool active = unmasked || ((mask_bits >> i) & 1U) != 0;
            if (!active) continue;
            try {
                write32(strided_address(base, stride, i), source[static_cast<std::size_t>(i)]);
            } catch (...) {
                vstart_ = i;
                throw;
            }
        }
        vstart_ = 0;
    }

private:
    std::array<std::array<u32, ELEMENT_COUNT>, REGISTER_COUNT> registers_{};
    u64 vl_ = 0;
    u64 vstart_ = 0;
    u16 vtype_ = 0;
    u8 vxsat_ = 0;
    u8 vxrm_ = 0;
    bool vill_ = false;

    void require_supported() const {
        if (vill_) throw Error(ErrorCode::IllegalOperation, "RVV instruction with unsupported vtype");
    }

    static void validate_registers(u8 vd, u8 vs1, u8 vs2) {
        if (vd >= REGISTER_COUNT || vs1 >= REGISTER_COUNT || vs2 >= REGISTER_COUNT)
            throw std::out_of_range("RVV register index out of range");
    }

    static u32 apply(Operation operation, u32 lhs, u32 rhs) noexcept {
        switch (operation) {
        case Operation::Add: return lhs + rhs;
        case Operation::Subtract: return lhs - rhs;
        case Operation::ReverseSubtract: return rhs - lhs;
        case Operation::Multiply: return lhs * rhs;
        case Operation::BitAnd: return lhs & rhs;
        case Operation::BitOr: return lhs | rhs;
        case Operation::BitXor: return lhs ^ rhs;
        case Operation::MinUnsigned: return lhs < rhs ? lhs : rhs;
        case Operation::MinSigned: return std::bit_cast<i32>(lhs) < std::bit_cast<i32>(rhs) ? lhs : rhs;
        case Operation::MaxUnsigned: return lhs > rhs ? lhs : rhs;
        case Operation::MaxSigned: return std::bit_cast<i32>(lhs) > std::bit_cast<i32>(rhs) ? lhs : rhs;
        case Operation::ShiftLeft: return lhs << (rhs & 31U);
        case Operation::ShiftRightLogical: return lhs >> (rhs & 31U);
        case Operation::ShiftRightArithmetic:
            return std::bit_cast<u32>(std::bit_cast<i32>(lhs) >> (rhs & 31U));
        }
        return 0;
    }

    static bool compare(Compare operation, u32 lhs, u32 rhs) noexcept {
        switch (operation) {
        case Compare::Equal: return lhs == rhs;
        case Compare::NotEqual: return lhs != rhs;
        case Compare::LessUnsigned: return lhs < rhs;
        case Compare::LessSigned: return std::bit_cast<i32>(lhs) < std::bit_cast<i32>(rhs);
        case Compare::LessEqualUnsigned: return lhs <= rhs;
        case Compare::LessEqualSigned: return std::bit_cast<i32>(lhs) <= std::bit_cast<i32>(rhs);
        case Compare::GreaterUnsigned: return lhs > rhs;
        case Compare::GreaterSigned: return std::bit_cast<i32>(lhs) > std::bit_cast<i32>(rhs);
        }
        return false;
    }

    static void apply_tail_agnostic(std::array<u32, ELEMENT_COUNT>& destination,
                                    bool tail_agnostic, u64 vl) noexcept {
        if (tail_agnostic)
            for (u64 i = vl; i < ELEMENT_COUNT; ++i)
                destination[static_cast<std::size_t>(i)] = 0xFFFF'FFFFU;
    }

    static address_t strided_address(address_t base, u64 stride, u64 index) noexcept {
        return base + stride * index;
    }
};

} // namespace rvlabs::cpu
