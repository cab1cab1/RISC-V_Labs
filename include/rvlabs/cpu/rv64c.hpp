#pragma once

#include "rvlabs/common/types.hpp"

#include <optional>

namespace rvlabs::cpu {

// RV64C decompressor. A successful result is the equivalent 32-bit RV64I
// instruction; nullopt denotes a reserved or unsupported compressed encoding.
// Hints are represented by their architectural no-op/equivalent encoding.
class RV64CDecompressor {
public:
    // This simulator currently supports only 16-bit C and 32-bit base
    // instructions. Prefixes with bits[4:0]=11111 begin longer encodings.
    [[nodiscard]] static constexpr bool is_32bit_prefix(u16 first_half) noexcept {
        return (first_half & 3U) == 3U && (first_half & 0x1FU) != 0x1FU;
    }

    [[nodiscard]] static constexpr std::optional<u32> decompress(u16 c) noexcept {
        const u32 quadrant = c & 3U;
        const u32 funct3 = (c >> 13U) & 7U;
        const u32 rd = (c >> 7U) & 31U;
        const u32 rs2 = (c >> 2U) & 31U;
        const u32 bit12 = (c >> 12U) & 1U;
        const auto sx = [](u32 value, unsigned width) constexpr -> i64 {
            const u64 sign = u64{1} << (width - 1U);
            return static_cast<i64>((static_cast<u64>(value) ^ sign) - sign);
        };
        const auto I = [](i64 imm, u32 rs1, u32 f3, u32 dest, u32 op = 0x13U) constexpr {
            return ((static_cast<u32>(imm) & 0xFFFU) << 20U) |
                ((rs1 & 31U) << 15U) | ((f3 & 7U) << 12U) |
                ((dest & 31U) << 7U) | op;
        };
        const auto R = [](u32 f7, u32 source2, u32 source1, u32 f3, u32 dest,
                          u32 op = 0x33U) constexpr {
            return ((f7 & 0x7FU) << 25U) | ((source2 & 31U) << 20U) |
                ((source1 & 31U) << 15U) | ((f3 & 7U) << 12U) |
                ((dest & 31U) << 7U) | op;
        };
        const auto S = [](u32 imm, u32 source2, u32 source1, u32 f3, u32 op = 0x23U) constexpr {
            return (((imm >> 5U) & 0x7FU) << 25U) | ((source2 & 31U) << 20U) |
                ((source1 & 31U) << 15U) | ((f3 & 7U) << 12U) |
                ((imm & 31U) << 7U) | op;
        };
        const auto B = [](u32 imm, u32 source2, u32 source1, u32 f3) constexpr {
            return (((imm >> 12U) & 1U) << 31U) |
                (((imm >> 5U) & 0x3FU) << 25U) | ((source2 & 31U) << 20U) |
                ((source1 & 31U) << 15U) | ((f3 & 7U) << 12U) |
                (((imm >> 1U) & 0xFU) << 8U) |
                (((imm >> 11U) & 1U) << 7U) | 0x63U;
        };
        const auto U = [](i64 imm, u32 dest) constexpr {
            return (static_cast<u32>(imm) & 0xFFFFF000U) | ((dest & 31U) << 7U) | 0x37U;
        };
        const auto J = [](u32 imm, u32 dest) constexpr {
            return (((imm >> 20U) & 1U) << 31U) |
                (((imm >> 1U) & 0x3FFU) << 21U) |
                (((imm >> 11U) & 1U) << 20U) |
                (((imm >> 12U) & 0xFFU) << 12U) |
                ((dest & 31U) << 7U) | 0x6FU;
        };

        if (quadrant == 0U) {
            const u32 base = 8U + ((c >> 7U) & 7U);
            const u32 dest = 8U + ((c >> 2U) & 7U);
            if (funct3 == 0U) {
                const u32 imm = (((c >> 11U) & 3U) << 4U) |
                    (((c >> 7U) & 0xFU) << 6U) |
                    (((c >> 6U) & 1U) << 2U) |
                    (((c >> 5U) & 1U) << 3U);
                if (imm == 0U) return std::nullopt;
                return I(static_cast<i64>(imm), 2, 0, dest);
            }
            if (funct3 == 1U || funct3 == 2U || funct3 == 3U) {
                const u32 imm = funct3 == 2U
                    ? (((c >> 10U) & 7U) << 3U) | (((c >> 6U) & 1U) << 2U) | (((c >> 5U) & 1U) << 6U)
                    : (((c >> 10U) & 7U) << 3U) | (((c >> 5U) & 3U) << 6U);
                if (funct3 == 1U) return I(static_cast<i64>(imm), base, 3U, dest, 0x07U); // C.FLD
                return I(static_cast<i64>(imm), base, funct3 == 2U ? 2U : 3U, dest, 0x03U);
            }
            if (funct3 == 5U || funct3 == 6U || funct3 == 7U) {
                const u32 imm = funct3 == 6U
                    ? (((c >> 10U) & 7U) << 3U) | (((c >> 6U) & 1U) << 2U) | (((c >> 5U) & 1U) << 6U)
                    : (((c >> 10U) & 7U) << 3U) | (((c >> 5U) & 3U) << 6U);
                return S(imm, dest, base, funct3 == 6U ? 2U : 3U, funct3 == 5U ? 0x27U : 0x23U); // C.FSD
            }
            return std::nullopt;
        }

        if (quadrant == 1U) {
            const u32 raw_imm = (bit12 << 5U) | ((c >> 2U) & 31U);
            const i64 imm = sx(raw_imm, 6);
            if (funct3 == 0U) return I(imm, rd, 0, rd); // C.ADDI / C.NOP
            if (funct3 == 1U) {
                if (rd == 0U) return std::nullopt;
                return I(imm, rd, 0, rd, 0x1BU); // C.ADDIW
            }
            if (funct3 == 2U) {
                // C.LI with rd=x0 is a HINT, not a reserved encoding.
                if (rd == 0U) return I(0, 0, 0, 0);
                return I(imm, 0, 0, rd); // C.LI
            }
            if (funct3 == 3U) {
                if (rd == 2U) {
                    const u32 value = (bit12 << 9U) | (((c >> 6U) & 1U) << 4U) |
                        (((c >> 5U) & 1U) << 6U) | (((c >> 3U) & 3U) << 7U) |
                        (((c >> 2U) & 1U) << 5U);
                    const i64 spimm = sx(value, 10);
                    if (spimm == 0) return std::nullopt;
                    return I(spimm, 2, 0, 2);
                }
                if (rd == 0U || rd == 2U || raw_imm == 0U) return std::nullopt;
                return U(sx(raw_imm, 6) * 4096, rd); // C.LUI
            }
            if (funct3 == 4U) {
                const u32 subop = (c >> 10U) & 3U;
                const u32 compact = 8U + ((c >> 7U) & 7U);
                if (subop == 0U || subop == 1U) {
                    const u32 shamt = (bit12 << 5U) | ((c >> 2U) & 31U);
                    return I(static_cast<i64>((subop == 1U ? 0x400U : 0U) | shamt), compact, 5, compact);
                }
                if (subop == 2U) return I(imm, compact, 7, compact); // C.ANDI
                const u32 selector = (c >> 5U) & 3U;
                const u32 rhs = 8U + ((c >> 2U) & 7U);
                if (bit12 == 0U) {
                    if (selector == 0U) return R(0x20U, rhs, compact, 0, compact); // SUB
                    if (selector == 1U) return R(0U, rhs, compact, 4, compact);    // XOR
                    if (selector == 2U) return R(0U, rhs, compact, 6, compact);    // OR
                    return R(0U, rhs, compact, 7, compact);                       // AND
                }
                if (selector == 0U) return R(0x20U, rhs, compact, 0, compact, 0x3BU); // SUBW
                if (selector == 1U) return R(0U, rhs, compact, 0, compact, 0x3BU);    // ADDW
                return std::nullopt;
            }
            if (funct3 == 5U) {
                const u32 offset = (bit12 << 11U) | (((c >> 11U) & 1U) << 4U) |
                    (((c >> 9U) & 3U) << 8U) | (((c >> 8U) & 1U) << 10U) |
                    (((c >> 7U) & 1U) << 6U) | (((c >> 6U) & 1U) << 7U) |
                    (((c >> 3U) & 7U) << 1U) | (((c >> 2U) & 1U) << 5U);
                return J(static_cast<u32>(sx(offset, 12)), 0);
            }
            if (funct3 == 6U || funct3 == 7U) {
                const u32 offset = (bit12 << 8U) | (((c >> 10U) & 3U) << 3U) |
                    (((c >> 5U) & 3U) << 6U) | (((c >> 3U) & 3U) << 1U) |
                    (((c >> 2U) & 1U) << 5U);
                const u32 rs1 = 8U + ((c >> 7U) & 7U);
                return B(static_cast<u32>(sx(offset, 9)), 0, rs1, funct3 == 6U ? 0U : 1U);
            }
            return std::nullopt;
        }

        if (quadrant == 2U) {
            if (funct3 == 0U) {
                const u32 shamt = (bit12 << 5U) | ((c >> 2U) & 31U);
                return I(static_cast<i64>(shamt), rd, 1, rd);
            }
            if (funct3 == 1U || funct3 == 2U || funct3 == 3U) {
                if (funct3 != 1U && rd == 0U) return std::nullopt;
                const u32 imm = funct3 == 2U
                    ? (((c >> 12U) & 1U) << 5U) | (((c >> 4U) & 7U) << 2U) | (((c >> 2U) & 3U) << 6U)
                    : (((c >> 12U) & 1U) << 5U) | (((c >> 5U) & 3U) << 3U) | (((c >> 2U) & 7U) << 6U);
                if (funct3 == 1U) return I(static_cast<i64>(imm), 2, 3U, rd, 0x07U); // C.FLDSP
                return I(static_cast<i64>(imm), 2, funct3 == 2U ? 2U : 3U, rd, 0x03U);
            }
            if (funct3 == 4U) {
                if (bit12 == 0U) {
                    if (rs2 == 0U) {
                        if (rd == 0U) return std::nullopt;
                        return I(0, rd, 0, 0, 0x67U); // C.JR
                    }
                    return R(0, rs2, 0, 0, rd); // C.MV (rd=x0 is a HINT)
                }
                if (rd == 0U && rs2 == 0U) return 0x00100073U; // C.EBREAK
                if (rs2 == 0U) return I(0, rd, 0, 1, 0x67U); // C.JALR
                return R(0, rs2, rd, 0, rd); // C.ADD (rd=x0 is a HINT)
            }
            if (funct3 == 5U || funct3 == 6U || funct3 == 7U) {
                const u32 imm = funct3 == 6U
                    ? (((c >> 9U) & 0xFU) << 2U) | (((c >> 7U) & 3U) << 6U)
                    : (((c >> 10U) & 7U) << 3U) | (((c >> 7U) & 7U) << 6U);
                if (funct3 == 5U) return S(imm, rs2, 2, 3U, 0x27U); // C.FSDSP
                return S(imm, rs2, 2, funct3 == 6U ? 2U : 3U);
            }
            return std::nullopt;
        }
        return std::nullopt;
    }
};

} // namespace rvlabs::cpu
