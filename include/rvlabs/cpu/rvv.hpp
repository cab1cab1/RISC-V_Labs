#pragma once

#include "rvlabs/common/types.hpp"
#include "rvlabs/common/errors.hpp"

#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>

namespace rvlabs::cpu {

// Functional RVV register file with VLEN=128. This unit implements m1 and
// fractional LMUL configurations (mf2/mf4/mf8) for SEW=8/16/32/64.
// Unsupported integer register groups (m2/m4/m8) and reserved vtypes set vill.
class RVVUnit {
public:
    static constexpr std::size_t REGISTER_COUNT = 32;
    static constexpr std::size_t VLEN_BITS = 128;
    static constexpr std::size_t ELEMENT_COUNT = 4; // legacy e32 view
    static constexpr u16 VSTART = 0x008;
    static constexpr u16 VXSAT = 0x009;
    static constexpr u16 VXRM = 0x00A;
    static constexpr u16 VCSR = 0x00F;
    static constexpr u16 VL = 0xC20;
    static constexpr u16 VTYPE = 0xC21;
    static constexpr u16 VLENB = 0xC22;

    enum class Operation {
        Add, Subtract, ReverseSubtract, Multiply, DivideUnsigned, DivideSigned,
        RemainderUnsigned, RemainderSigned, BitAnd, BitOr, BitXor,
        MinUnsigned, MinSigned, MaxUnsigned, MaxSigned,
        ShiftLeft, ShiftRightLogical, ShiftRightArithmetic
    };
    enum class Compare {
        Equal, NotEqual, LessUnsigned, LessSigned,
        LessEqualUnsigned, LessEqualSigned, GreaterUnsigned, GreaterSigned
    };
    enum class Reduction {
        Sum, And, Or, Xor, MinUnsigned, MinSigned, MaxUnsigned, MaxSigned
    };
    enum class MaskOperation {
        AndNot, And, Or, Xor, OrNot, Nand, Nor, Xnor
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
        // VTYPE[10:8] are reserved. LMUL=4 (encoding 100) is reserved.
        // Fractional LMUL must satisfy LMUL >= SEW/ELEN, where ELEN=64.
        const bool reserved = (type & 0x0700U) != 0;
        const bool integer_lmul = lmul <= 3U;
        const bool fractional_lmul =
            (lmul == 7U && sew <= 2U) ||  // mf2: e8/e16/e32
            (lmul == 6U && sew <= 1U) ||  // mf4: e8/e16
            (lmul == 5U && sew == 0U);    // mf8: e8 only
        vill_ = reserved || (!integer_lmul && !fractional_lmul) || sew > 3U;
        vtype_ = vill_ ? 0 : type;
        const u64 maximum = vill_ ? 0U : static_cast<u64>(vlmax());
        vl_ = avl < maximum ? avl : maximum;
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
    [[nodiscard]] unsigned sew_bits() const noexcept {
        return vill_ ? 0U : (8U << static_cast<unsigned>((vtype_ >> 3U) & 7U));
    }
    [[nodiscard]] std::size_t element_bytes() const noexcept { return sew_bits() / 8U; }
    [[nodiscard]] std::size_t vlmax() const noexcept {
        if (vill_) return 0;
        const unsigned sew = 8U << static_cast<unsigned>((vtype_ >> 3U) & 7U);
        const std::size_t m1 = VLEN_BITS / sew;
        switch (vtype_ & 7U) {
        case 0: return m1;
        case 1: return m1 * 2U;
        case 2: return m1 * 4U;
        case 3: return m1 * 8U;
        case 5: return m1 / 8U;
        case 6: return m1 / 4U;
        case 7: return m1 / 2U;
        default: return 0;
        }
    }

    [[nodiscard]] std::size_t tail_limit() const noexcept {
        if (vill_ || sew_bits() == 0U) return 0U;
        const std::size_t one_register = VLEN_BITS / sew_bits();
        const std::size_t maximum = vlmax();
        return maximum > one_register ? maximum : one_register;
    }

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

    // Compatibility view: four little-endian 32-bit words per architectural
    // vector register. The bytes are also used to pack smaller/larger SEWs.
    [[nodiscard]] const std::array<u32, ELEMENT_COUNT>& read(u8 index) const {
        validate_register(index);
        return registers_[index];
    }

    void write(u8 index, const std::array<u32, ELEMENT_COUNT>& value) {
        validate_register(index);
        registers_[index] = value;
    }

    [[nodiscard]] u64 read_element(u8 reg, std::size_t index) const {
        validate_vector_group(reg);
        const std::size_t bytes = element_bytes();
        if (bytes == 0 || index >= vlmax())
            throw std::out_of_range("RVV element index out of range");
        const auto group = read_group(reg);
        return read_bytes(group, index * bytes, bytes);
    }

    void write_element(u8 reg, std::size_t index, u64 value) {
        validate_vector_group(reg);
        const std::size_t bytes = element_bytes();
        if (bytes == 0 || index >= vlmax())
            throw std::out_of_range("RVV element index out of range");
        auto group = read_group(reg);
        write_bytes(group, index * bytes, bytes, value);
        write_group(reg, group);
    }

    void execute(Operation operation, u8 vd, u8 vs1, u8 vs2, bool unmasked) {
        require_supported();
        validate_vector_group(vd); validate_vector_group(vs1); validate_vector_group(vs2);
        const auto lhs = read_group(vs2);
        const auto rhs = read_group(vs1);
        const auto mask_register = registers_[0];
        auto destination = read_group(vd);
        const unsigned bits = sew_bits();
        const std::size_t bytes = bits / 8U;
        const bool mask_agnostic = (vtype_ & (u16{1} << 7U)) != 0;
        const bool tail_agnostic = (vtype_ & (u16{1} << 6U)) != 0;
        for (u64 i = vstart_; i < vl_; ++i) {
            const bool active = unmasked || read_mask_bit(mask_register, static_cast<std::size_t>(i));
            if (!active) {
                if (mask_agnostic) write_bytes(destination, static_cast<std::size_t>(i) * bytes,
                    bytes, width_mask(bits));
                continue;
            }
            const u64 left = read_bytes(lhs, static_cast<std::size_t>(i) * bytes, bytes);
            const u64 right = read_bytes(rhs, static_cast<std::size_t>(i) * bytes, bytes);
            write_bytes(destination, static_cast<std::size_t>(i) * bytes, bytes,
                apply(operation, left, right, bits));
        }
        if (vstart_ < vl_)
            apply_tail_agnostic(destination, tail_agnostic, vl_, bytes, bits, tail_limit());
        write_group(vd, destination);
        vstart_ = 0;
    }

    void execute_scalar(Operation operation, u8 vd, u8 vs2, u64 scalar, bool unmasked) {
        require_supported();
        validate_vector_group(vd); validate_vector_group(vs2);
        const auto source = read_group(vs2);
        const auto mask_register = registers_[0];
        auto destination = read_group(vd);
        const unsigned bits = sew_bits();
        const std::size_t bytes = bits / 8U;
        scalar &= width_mask(bits);
        const bool mask_agnostic = (vtype_ & (u16{1} << 7U)) != 0;
        const bool tail_agnostic = (vtype_ & (u16{1} << 6U)) != 0;
        for (u64 i = vstart_; i < vl_; ++i) {
            const bool active = unmasked || read_mask_bit(mask_register, static_cast<std::size_t>(i));
            if (!active) {
                if (mask_agnostic) write_bytes(destination, static_cast<std::size_t>(i) * bytes,
                    bytes, width_mask(bits));
                continue;
            }
            const u64 element = read_bytes(source, static_cast<std::size_t>(i) * bytes, bytes);
            const u64 value = operation == Operation::ReverseSubtract
                ? (scalar - element) & width_mask(bits)
                : apply(operation, element, scalar, bits);
            write_bytes(destination, static_cast<std::size_t>(i) * bytes, bytes, value);
        }
        if (vstart_ < vl_)
            apply_tail_agnostic(destination, tail_agnostic, vl_, bytes, bits, tail_limit());
        write_group(vd, destination);
        vstart_ = 0;
    }

    void execute_compare(Compare operation, u8 vd, u8 vs2, u8 vs1, bool unmasked) {
        require_supported();
        validate_register(vd); validate_vector_group(vs2); validate_vector_group(vs1);
        const auto lhs = read_group(vs2);
        const auto rhs = read_group(vs1);
        const auto mask_register = registers_[0];
        auto destination = registers_[vd];
        const unsigned bits = sew_bits();
        const std::size_t bytes = bits / 8U;
        const bool mask_agnostic = (vtype_ & (u16{1} << 7U)) != 0;
        const bool tail_agnostic = (vtype_ & (u16{1} << 6U)) != 0;
        for (u64 i = vstart_; i < vl_; ++i) {
            const bool active = unmasked || read_mask_bit(mask_register, static_cast<std::size_t>(i));
            if (!active) {
                if (mask_agnostic) set_mask_bit(destination, static_cast<std::size_t>(i), true);
                continue;
            }
            const u64 left = read_bytes(lhs, static_cast<std::size_t>(i) * bytes, bytes);
            const u64 right = read_bytes(rhs, static_cast<std::size_t>(i) * bytes, bytes);
            set_mask_bit(destination, static_cast<std::size_t>(i),
                compare(operation, left, right, bits));
        }
        if (tail_agnostic) {
            for (std::size_t i = static_cast<std::size_t>(vl_); i < tail_limit(); ++i)
                set_mask_bit(destination, i, true);
        }
        registers_[vd] = destination;
        vstart_ = 0;
    }

    void execute_reduce(Reduction operation, u8 vd, u8 vs1, u8 vs2,
                        bool unmasked) {
        require_supported();
        // Unlike the vector source operand, the reduction seed and result are
        // scalar elements in single vector registers, independent of LMUL.
        validate_register(vd); validate_register(vs1); validate_vector_group(vs2);
        if (vstart_ != 0)
            throw Error(ErrorCode::IllegalOperation, "Vector reduction requires vstart=0");
        if (vl_ == 0U) return;
        const auto seed = registers_[vs1];
        const auto source = read_group(vs2);
        auto destination = registers_[vd];
        const auto mask_register = registers_[0];
        const unsigned bits = sew_bits();
        const std::size_t bytes = bits / 8U;
        const u64 mask = width_mask(bits);
        u64 accumulator = read_bytes(seed, 0, bytes) & mask;
        for (u64 i = 0; i < vl_; ++i) {
            if (!unmasked && !read_mask_bit(mask_register, static_cast<std::size_t>(i))) continue;
            const u64 value = read_bytes(source, static_cast<std::size_t>(i) * bytes, bytes) & mask;
            switch (operation) {
            case Reduction::Sum: accumulator = (accumulator + value) & mask; break;
            case Reduction::And: accumulator &= value; break;
            case Reduction::Or: accumulator |= value; break;
            case Reduction::Xor: accumulator ^= value; break;
            case Reduction::MinUnsigned: accumulator = accumulator < value ? accumulator : value; break;
            case Reduction::MinSigned:
                accumulator = sign_extend(accumulator, bits) < sign_extend(value, bits) ? accumulator : value;
                break;
            case Reduction::MaxUnsigned: accumulator = accumulator > value ? accumulator : value; break;
            case Reduction::MaxSigned:
                accumulator = sign_extend(accumulator, bits) > sign_extend(value, bits) ? accumulator : value;
                break;
            }
        }
        write_bytes(destination, 0, bytes, accumulator);
        if ((vtype_ & (u16{1} << 6U)) != 0) {
            for (std::size_t i = 1; i < VLEN_BITS / bits; ++i)
                write_bytes(destination, i * bytes, bytes, mask);
        }
        registers_[vd] = destination;
        vstart_ = 0;
    }

    enum class MaskPrefix { BeforeFirst, OnlyFirst, ThroughFirst };

    void execute_mask_prefix(MaskPrefix operation, u8 vd, u8 vs2, bool unmasked) {
        require_supported();
        validate_register(vd);
        validate_register(vs2);
        if (vd == vs2 || (!unmasked && vd == 0U))
            throw Error(ErrorCode::IllegalOperation, "Mask prefix destination overlaps a source mask");
        if (vstart_ != 0)
            throw Error(ErrorCode::IllegalOperation, "Mask prefix instructions require vstart=0");
        if (vl_ == 0U) return;

        const auto source = registers_[vs2];
        const auto predicate = registers_[0];
        auto destination = registers_[vd];
        const bool mask_agnostic = (vtype_ & (u16{1} << 7U)) != 0;
        bool found_first = false;
        for (u64 i = 0; i < vl_; ++i) {
            const std::size_t bit = static_cast<std::size_t>(i);
            const bool active = unmasked || read_mask_bit(predicate, bit);
            if (!active) {
                if (mask_agnostic) set_mask_bit(destination, bit, true);
                continue;
            }
            const bool source_set = read_mask_bit(source, bit);
            bool result = false;
            if (!found_first) {
                if (source_set) {
                    found_first = true;
                    result = operation != MaskPrefix::BeforeFirst;
                } else {
                    result = operation != MaskPrefix::OnlyFirst;
                }
            }
            set_mask_bit(destination, bit, result);
        }
        // Mask destination tails are always tail-agnostic, independent of vta.
        for (std::size_t bit = static_cast<std::size_t>(vl_); bit < tail_limit(); ++bit)
            set_mask_bit(destination, bit, true);
        registers_[vd] = destination;
        vstart_ = 0;
    }

    void execute_iota(u8 vd, u8 vs2, bool unmasked) {
        require_supported();
        validate_vector_group(vd);
        validate_register(vs2);
        if (vstart_ != 0)
            throw Error(ErrorCode::IllegalOperation, "viota.m requires vstart=0");
        if (vl_ == 0U) return;
        if (vector_group_overlaps_register(vd, vs2) ||
            (!unmasked && vector_group_overlaps_register(vd, 0U)))
            throw Error(ErrorCode::IllegalOperation, "viota.m destination overlaps a source mask");

        const auto source = registers_[vs2];
        const auto predicate = registers_[0];
        auto destination = read_group(vd);
        const unsigned bits = sew_bits();
        const std::size_t bytes = bits / 8U;
        const u64 mask = width_mask(bits);
        const bool mask_agnostic = (vtype_ & (u16{1} << 7U)) != 0;
        u64 prefix_count = 0;
        for (u64 i = 0; i < vl_; ++i) {
            const std::size_t lane = static_cast<std::size_t>(i);
            const bool active = unmasked || read_mask_bit(predicate, lane);
            if (active) {
                write_bytes(destination, lane * bytes, bytes, prefix_count & mask);
            } else if (mask_agnostic) {
                write_bytes(destination, lane * bytes, bytes, mask);
            }
            if (read_mask_bit(source, lane) && active) ++prefix_count;
        }
        if ((vtype_ & (u16{1} << 6U)) != 0)
            apply_tail_agnostic(destination, true, vl_, bytes, bits, tail_limit());
        write_group(vd, destination);
        vstart_ = 0;
    }

    void execute_vid(u8 vd, bool unmasked) {
        require_supported();
        validate_vector_group(vd);
        if (vector_group_overlaps_register(vd, 0U) && !unmasked)
            throw Error(ErrorCode::IllegalOperation, "vid.v destination overlaps v0 while masked");
        auto destination = read_group(vd);
        const auto predicate = registers_[0];
        const unsigned bits = sew_bits();
        const std::size_t bytes = bits / 8U;
        const u64 mask = width_mask(bits);
        const bool mask_agnostic = (vtype_ & (u16{1} << 7U)) != 0;
        for (u64 i = vstart_; i < vl_; ++i) {
            const std::size_t lane = static_cast<std::size_t>(i);
            const bool active = unmasked || read_mask_bit(predicate, lane);
            if (active)
                write_bytes(destination, lane * bytes, bytes, i & mask);
            else if (mask_agnostic)
                write_bytes(destination, lane * bytes, bytes, mask);
        }
        if (vstart_ < vl_ && (vtype_ & (u16{1} << 6U)) != 0)
            apply_tail_agnostic(destination, true, vl_, bytes, bits, tail_limit());
        if (vstart_ < vl_) write_group(vd, destination);
        vstart_ = 0;
    }

    enum class Permutation {
        GatherVV, GatherVX, GatherVI, SlideUpVX, SlideDownVX,
        SlideUpVI, SlideDownVI, Slide1UpVX, Slide1DownVX
    };

    void execute_permute(Permutation operation, u8 vd, u8 vs2, u8 vs1,
                         u64 scalar, bool unmasked) {
        require_supported();
        validate_vector_group(vd);
        validate_vector_group(vs2);
        const bool gather_vv = operation == Permutation::GatherVV;
        if (gather_vv) validate_vector_group(vs1);
        const bool gathers = gather_vv || operation == Permutation::GatherVX ||
            operation == Permutation::GatherVI;
        const bool slide_up = operation == Permutation::SlideUpVX ||
            operation == Permutation::SlideUpVI;
        const bool slide1_up = operation == Permutation::Slide1UpVX;
        if ((gathers || slide_up || slide1_up) && vector_groups_overlap(vd, vs2))
            throw Error(ErrorCode::IllegalOperation, "Vector permutation destination overlaps its source");
        if (gather_vv && vector_groups_overlap(vd, vs1))
            throw Error(ErrorCode::IllegalOperation, "vrgather.vv destination overlaps its index group");
        if (vl_ == 0U || vstart_ >= vl_) {
            vstart_ = 0;
            return;
        }

        const auto source = read_group(vs2);
        const auto indices = gather_vv ? read_group(vs1) : VectorGroup{};
        const auto predicate = registers_[0];
        auto destination = read_group(vd);
        const unsigned bits = sew_bits();
        const std::size_t bytes = bits / 8U;
        const u64 element_mask = width_mask(bits);
        const bool mask_agnostic = (vtype_ & (u16{1} << 7U)) != 0;
        const u64 offset = scalar;

        for (u64 i = vstart_; i < vl_; ++i) {
            // Slide-up leaves the low destination lanes unchanged, even when
            // the predicate mask would otherwise mark them inactive.
            if (slide_up && i < offset) continue;

            const std::size_t lane = static_cast<std::size_t>(i);
            const bool active = unmasked || read_mask_bit(predicate, lane);
            if (!active) {
                if (mask_agnostic)
                    write_bytes(destination, lane * bytes, bytes, element_mask);
                continue;
            }

            u64 value = 0;
            u64 source_index = 0;
            switch (operation) {
            case Permutation::GatherVV:
                source_index = read_bytes(indices, lane * bytes, bytes);
                value = source_index < vlmax()
                    ? read_bytes(source, static_cast<std::size_t>(source_index) * bytes, bytes)
                    : 0U;
                break;
            case Permutation::GatherVX:
            case Permutation::GatherVI:
                source_index = scalar;
                value = source_index < vlmax()
                    ? read_bytes(source, static_cast<std::size_t>(source_index) * bytes, bytes)
                    : 0U;
                break;
            case Permutation::SlideUpVX:
            case Permutation::SlideUpVI:
                source_index = i - offset;
                value = read_bytes(source, static_cast<std::size_t>(source_index) * bytes, bytes);
                break;
            case Permutation::SlideDownVX:
            case Permutation::SlideDownVI:
                if (offset < vlmax() && i < static_cast<u64>(vlmax()) - offset) {
                    source_index = i + offset;
                    value = read_bytes(source, static_cast<std::size_t>(source_index) * bytes, bytes);
                }
                break;
            case Permutation::Slide1UpVX:
                value = i == 0U ? scalar :
                    read_bytes(source, static_cast<std::size_t>(i - 1U) * bytes, bytes);
                break;
            case Permutation::Slide1DownVX:
                value = i == vl_ - 1U ? scalar :
                    read_bytes(source, static_cast<std::size_t>(i + 1U) * bytes, bytes);
                break;
            }
            write_bytes(destination, lane * bytes, bytes, value & element_mask);
        }

        if ((vtype_ & (u16{1} << 6U)) != 0)
            apply_tail_agnostic(destination, true, vl_, bytes, bits, tail_limit());
        write_group(vd, destination);
        vstart_ = 0;
    }

    void execute_compress(u8 vd, u8 vs2, u8 vs1, bool unmasked) {
        require_supported();
        validate_vector_group(vd);
        validate_vector_group(vs2);
        validate_register(vs1);
        if (!unmasked)
            throw Error(ErrorCode::IllegalOperation, "vcompress.vm requires vm=1");
        if (vstart_ != 0)
            throw Error(ErrorCode::IllegalOperation, "vcompress.vm requires vstart=0");
        if (vl_ == 0U) return;
        if (vector_groups_overlap(vd, vs2) || vector_group_overlaps_register(vd, vs1))
            throw Error(ErrorCode::IllegalOperation, "vcompress.vm destination overlaps a source operand");

        const auto source = read_group(vs2);
        const auto select = registers_[vs1];
        auto destination = read_group(vd);
        const std::size_t bytes = element_bytes();
        std::size_t output_index = 0;
        for (u64 i = 0; i < vl_; ++i) {
            if (!read_mask_bit(select, static_cast<std::size_t>(i))) continue;
            const u64 value = read_bytes(source, static_cast<std::size_t>(i) * bytes, bytes);
            write_bytes(destination, output_index * bytes, bytes, value);
            ++output_index;
        }
        if ((vtype_ & (u16{1} << 6U)) != 0)
            apply_tail_agnostic(destination, true, output_index, bytes, sew_bits(), tail_limit());
        write_group(vd, destination);
        vstart_ = 0;
    }

    [[nodiscard]] u64 count_mask(u8 source_register, bool find_first,
                                  bool unmasked) const {
        require_supported();
        validate_register(source_register);
        if (vstart_ != 0)
            throw Error(ErrorCode::IllegalOperation, "Mask population/first requires vstart=0");
        const auto source = registers_[source_register];
        const auto predicate = registers_[0];
        u64 result = 0;
        for (u64 i = 0; i < vl_; ++i) {
            if (!unmasked && !read_mask_bit(predicate, static_cast<std::size_t>(i))) continue;
            if (!read_mask_bit(source, static_cast<std::size_t>(i))) continue;
            if (find_first) return i;
            ++result;
        }
        return find_first ? std::numeric_limits<u64>::max() : result;
    }

    void execute_mask_logical(MaskOperation operation, u8 vd, u8 vs1, u8 vs2) {
        require_supported();
        validate_register(vd); validate_register(vs1); validate_register(vs2);
        if (vstart_ > vl_)
            throw Error(ErrorCode::IllegalOperation, "vstart exceeds vl for mask logical operation");
        const auto lhs = registers_[vs2];
        const auto rhs = registers_[vs1];
        auto destination = registers_[vd];
        for (u64 i = vstart_; i < vl_; ++i) {
            const std::size_t bit = static_cast<std::size_t>(i);
            const bool a = ((lhs[bit / 32U] >> (bit % 32U)) & 1U) != 0U;
            const bool b = ((rhs[bit / 32U] >> (bit % 32U)) & 1U) != 0U;
            bool result = false;
            switch (operation) {
            case MaskOperation::AndNot: result = a && !b; break;
            case MaskOperation::And: result = a && b; break;
            case MaskOperation::Or: result = a || b; break;
            case MaskOperation::Xor: result = a != b; break;
            case MaskOperation::OrNot: result = a || !b; break;
            case MaskOperation::Nand: result = !(a && b); break;
            case MaskOperation::Nor: result = !(a || b); break;
            case MaskOperation::Xnor: result = a == b; break;
            }
            set_mask_bit(destination, bit, result);
        }
        if ((vtype_ & (u16{1} << 6U)) != 0U) {
            for (std::size_t bit = static_cast<std::size_t>(vl_); bit < vlmax(); ++bit)
                set_mask_bit(destination, bit, true);
        }
        registers_[vd] = destination;
        vstart_ = 0;
    }

    void execute_compare_scalar(Compare operation, u8 vd, u8 vs2,
                                u64 scalar, bool unmasked) {
        require_supported();
        validate_register(vd); validate_vector_group(vs2);
        const auto lhs = read_group(vs2);
        const auto mask_register = registers_[0];
        auto destination = registers_[vd];
        const unsigned bits = sew_bits();
        const std::size_t bytes = bits / 8U;
        scalar &= width_mask(bits);
        const bool mask_agnostic = (vtype_ & (u16{1} << 7U)) != 0;
        const bool tail_agnostic = (vtype_ & (u16{1} << 6U)) != 0;
        for (u64 i = vstart_; i < vl_; ++i) {
            const bool active = unmasked || read_mask_bit(mask_register, static_cast<std::size_t>(i));
            if (!active) {
                if (mask_agnostic) set_mask_bit(destination, static_cast<std::size_t>(i), true);
                continue;
            }
            const u64 left = read_bytes(lhs, static_cast<std::size_t>(i) * bytes, bytes);
            set_mask_bit(destination, static_cast<std::size_t>(i),
                compare(operation, left, scalar, bits));
        }
        if (tail_agnostic) {
            for (std::size_t i = static_cast<std::size_t>(vl_); i < tail_limit(); ++i)
                set_mask_bit(destination, i, true);
        }
        registers_[vd] = destination;
        vstart_ = 0;
    }

    // Generic element memory operations. The callback owns the actual memory
    // policy (including coherent-memory access and access-fault generation).
    template <typename Reader>
    void load_elements(u8 vd, address_t base, i64 stride, std::size_t bytes,
                       Reader&& reader, bool unmasked) {
        require_supported();
        validate_vector_group(vd);
        validate_memory_width(bytes);
        if (bytes != element_bytes())
            throw Error(ErrorCode::IllegalOperation, "Vector load EEW must match the active SEW in this execution model");
        auto destination = read_group(vd);
        const auto mask_register = registers_[0];
        const bool mask_agnostic = (vtype_ & (u16{1} << 7U)) != 0;
        for (u64 i = vstart_; i < vl_; ++i) {
            const bool active = unmasked || read_mask_bit(mask_register, static_cast<std::size_t>(i));
            if (!active) {
                if (mask_agnostic) write_bytes(destination, static_cast<std::size_t>(i) * element_bytes(),
                    element_bytes(), width_mask(sew_bits()));
                continue;
            }
            try {
                const address_t address = base + static_cast<u64>(stride) * i;
                const u64 value = static_cast<u64>(reader(address, bytes));
                write_bytes(destination, static_cast<std::size_t>(i) * element_bytes(),
                    element_bytes(), value);
            } catch (...) {
                vstart_ = i;
                write_group(vd, destination);
                throw;
            }
        }
        if (vstart_ < vl_)
            apply_tail_agnostic(destination, (vtype_ & (u16{1} << 6U)) != 0,
                vl_, element_bytes(), sew_bits(), tail_limit());
        write_group(vd, destination);
        vstart_ = 0;
    }

    template <typename Writer>
    void store_elements(u8 vs3, address_t base, i64 stride, std::size_t bytes,
                        Writer&& writer, bool unmasked) {
        require_supported();
        validate_vector_group(vs3);
        validate_memory_width(bytes);
        if (bytes != element_bytes())
            throw Error(ErrorCode::IllegalOperation, "Vector store EEW must match the active SEW in this execution model");
        const auto source = read_group(vs3);
        const auto mask_register = registers_[0];
        const std::size_t element_size = element_bytes();
        for (u64 i = vstart_; i < vl_; ++i) {
            const bool active = unmasked || read_mask_bit(mask_register, static_cast<std::size_t>(i));
            if (!active) continue;
            const address_t address = base + static_cast<u64>(stride) * i;
            const u64 value = read_bytes(source, static_cast<std::size_t>(i) * element_size,
                element_size);
            try {
                writer(address, value, bytes);
            } catch (...) {
                vstart_ = i;
                throw;
            }
        }
        vstart_ = 0;
    }

    template <typename Reader>
    void load_mask(u8 vd, address_t base, Reader&& reader) {
        require_supported();
        validate_register(vd);
        const std::size_t byte_count = static_cast<std::size_t>((vl_ + 7U) / 8U);
        if (vstart_ >= byte_count) { vstart_ = 0; return; }
        auto destination = registers_[vd];
        for (std::size_t i = static_cast<std::size_t>(vstart_); i < byte_count; ++i) {
            try {
                const u8 value = static_cast<u8>(reader(base + i));
                write_bytes(destination, i, 1U, value);
            } catch (...) {
                vstart_ = i; // Mask memory operations count vstart in bytes.
                registers_[vd] = destination;
                throw;
            }
        }
        // Mask loads always make all tail bits agnostic, irrespective of VTA.
        for (std::size_t bit = static_cast<std::size_t>(vl_); bit < VLEN_BITS; ++bit)
            set_mask_bit(destination, bit, true);
        registers_[vd] = destination;
        vstart_ = 0;
    }

    template <typename Writer>
    void store_mask(u8 vs3, address_t base, Writer&& writer) {
        require_supported();
        validate_register(vs3);
        const std::size_t byte_count = static_cast<std::size_t>((vl_ + 7U) / 8U);
        const auto source = registers_[vs3];
        for (std::size_t i = static_cast<std::size_t>(vstart_); i < byte_count; ++i) {
            const u8 value = static_cast<u8>(read_bytes(source, i, 1U));
            try {
                writer(base + i, value);
            } catch (...) {
                vstart_ = i;
                throw;
            }
        }
        vstart_ = 0;
    }

    template <typename Reader>
    void load_whole_registers(u8 vd, address_t base, std::size_t register_count,
                              std::size_t eew_bytes, Reader&& reader) {
        require_supported();
        validate_memory_width(eew_bytes);
        validate_whole_register_count(register_count);
        validate_group_with_count(vd, register_count);
        const std::size_t evl = register_count * (VLEN_BITS / 8U) / eew_bytes;
        if (vstart_ >= evl) { vstart_ = 0; return; }
        auto destination = read_group_with_count(vd, register_count);
        for (std::size_t i = static_cast<std::size_t>(vstart_); i < evl; ++i) {
            try {
                const u64 value = static_cast<u64>(reader(base + i * eew_bytes, eew_bytes));
                write_bytes(destination, i * eew_bytes, eew_bytes, value);
            } catch (...) {
                vstart_ = i;
                write_group_with_count(vd, destination, register_count);
                throw;
            }
        }
        write_group_with_count(vd, destination, register_count);
        vstart_ = 0;
    }

    template <typename Writer>
    void store_whole_registers(u8 vs3, address_t base, std::size_t register_count,
                               std::size_t eew_bytes, Writer&& writer) {
        require_supported();
        validate_memory_width(eew_bytes);
        validate_whole_register_count(register_count);
        validate_group_with_count(vs3, register_count);
        const std::size_t evl = register_count * (VLEN_BITS / 8U) / eew_bytes;
        if (vstart_ >= evl) { vstart_ = 0; return; }
        const auto source = read_group_with_count(vs3, register_count);
        for (std::size_t i = static_cast<std::size_t>(vstart_); i < evl; ++i) {
            const u64 value = read_bytes(source, i * eew_bytes, eew_bytes);
            try {
                writer(base + i * eew_bytes, value, eew_bytes);
            } catch (...) {
                vstart_ = i;
                throw;
            }
        }
        vstart_ = 0;
    }

    template <typename Reader>
    void load_fault_only_first(u8 vd, address_t base, std::size_t bytes,
                               Reader&& reader, bool unmasked) {
        require_supported();
        validate_vector_group(vd);
        validate_memory_width(bytes);
        if (bytes != element_bytes())
            throw Error(ErrorCode::IllegalOperation, "Fault-only-first EEW must match SEW in this execution model");
        const auto predicate = registers_[0];
        auto destination = read_group(vd);
        const std::size_t data_bytes = element_bytes();
        const u64 original_vl = vl_;
        for (u64 i = vstart_; i < original_vl; ++i) {
            if (!unmasked && !read_mask_bit(predicate, static_cast<std::size_t>(i))) continue;
            try {
                const u64 value = static_cast<u64>(reader(base + i * data_bytes, data_bytes));
                write_bytes(destination, static_cast<std::size_t>(i) * data_bytes, data_bytes, value);
            } catch (...) {
                if (i == 0U) {
                    vstart_ = 0;
                    throw;
                }
                // Fault-only-first suppresses synchronous faults after element zero.
                vl_ = i;
                vstart_ = 0;
                write_group(vd, destination);
                return;
            }
        }
        if ((vtype_ & (u16{1} << 6U)) != 0)
            apply_tail_agnostic(destination, true, vl_, data_bytes, sew_bits(), tail_limit());
        write_group(vd, destination);
        vstart_ = 0;
    }

    template <typename Reader>
    void load_indexed(u8 vd, address_t base, u8 index_reg, std::size_t index_bytes,
                      Reader&& reader, bool unmasked) {
        require_supported();
        validate_vector_group(vd);
        const std::size_t index_count = index_group_register_count(index_bytes);
        validate_group_with_count(index_reg, index_count);
        if (vector_groups_overlap_with_counts(vd, group_register_count(), index_reg, index_count))
            throw Error(ErrorCode::IllegalOperation, "Indexed load destination overlaps index group");

        auto destination = read_group(vd);
        const auto indices = read_group_with_count(index_reg, index_count);
        const auto predicate = registers_[0];
        const std::size_t data_bytes = element_bytes();
        for (u64 i = vstart_; i < vl_; ++i) {
            if (!unmasked && !read_mask_bit(predicate, static_cast<std::size_t>(i))) continue;
            const u64 offset = read_bytes(indices, static_cast<std::size_t>(i) * index_bytes, index_bytes);
            const address_t address = base + offset;
            try {
                const u64 value = static_cast<u64>(reader(address, data_bytes));
                write_bytes(destination, static_cast<std::size_t>(i) * data_bytes, data_bytes, value);
            } catch (...) {
                vstart_ = i;
                write_group(vd, destination);
                throw;
            }
        }
        if (vstart_ < vl_)
            apply_tail_agnostic(destination, (vtype_ & (u16{1} << 6U)) != 0,
                vl_, data_bytes, sew_bits(), tail_limit());
        write_group(vd, destination);
        vstart_ = 0;
    }

    template <typename Writer>
    void store_indexed(u8 vs3, address_t base, u8 index_reg, std::size_t index_bytes,
                       Writer&& writer, bool unmasked) {
        require_supported();
        validate_vector_group(vs3);
        const std::size_t index_count = index_group_register_count(index_bytes);
        validate_group_with_count(index_reg, index_count);
        if (vector_groups_overlap_with_counts(vs3, group_register_count(), index_reg, index_count))
            throw Error(ErrorCode::IllegalOperation, "Indexed store source overlaps index group");

        const auto source = read_group(vs3);
        const auto indices = read_group_with_count(index_reg, index_count);
        const auto predicate = registers_[0];
        const std::size_t data_bytes = element_bytes();
        for (u64 i = vstart_; i < vl_; ++i) {
            if (!unmasked && !read_mask_bit(predicate, static_cast<std::size_t>(i))) continue;
            const u64 offset = read_bytes(indices, static_cast<std::size_t>(i) * index_bytes, index_bytes);
            const address_t address = base + offset;
            const u64 value = read_bytes(source, static_cast<std::size_t>(i) * data_bytes, data_bytes);
            try {
                writer(address, value, data_bytes);
            } catch (...) {
                vstart_ = i;
                throw;
            }
        }
        vstart_ = 0;
    }

    template <typename Read32>
    void load32(u8 vd, address_t base, Read32&& read32, bool unmasked) {
        load_elements(vd, base, static_cast<i64>(sizeof(u32)), sizeof(u32),
            [&read32](address_t address, std::size_t) { return read32(address); }, unmasked);
    }

    template <typename Read32, typename Write32>
    void store32(u8 vs3, address_t base, Read32&& read32, Write32&& write32, bool unmasked) {
        (void)read32;
        store_elements(vs3, base, static_cast<i64>(sizeof(u32)), sizeof(u32),
            [&write32](address_t address, u64 value, std::size_t) {
                write32(address, static_cast<u32>(value));
            }, unmasked);
    }

    template <typename Read32>
    void load32_strided(u8 vd, address_t base, u64 stride, Read32&& read32, bool unmasked) {
        load_elements(vd, base, std::bit_cast<i64>(stride), sizeof(u32),
            [&read32](address_t address, std::size_t) { return read32(address); }, unmasked);
    }

    template <typename Read32, typename Write32>
    void store32_strided(u8 vs3, address_t base, u64 stride, Read32&& read32,
                         Write32&& write32, bool unmasked) {
        (void)read32;
        store_elements(vs3, base, std::bit_cast<i64>(stride), sizeof(u32),
            [&write32](address_t address, u64 value, std::size_t) {
                write32(address, static_cast<u32>(value));
            }, unmasked);
    }

private:
    using VectorGroup = std::array<u32, ELEMENT_COUNT * 8U>;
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

    static void validate_register(u8 index) {
        if (index >= REGISTER_COUNT) throw std::out_of_range("RVV register index out of range");
    }

    [[nodiscard]] int lmul_log2() const noexcept {
        switch (vtype_ & 7U) {
        case 0: return 0;
        case 1: return 1;
        case 2: return 2;
        case 3: return 3;
        case 5: return -3;
        case 6: return -2;
        case 7: return -1;
        default: return -99;
        }
    }

    [[nodiscard]] std::size_t index_group_register_count(std::size_t index_bytes) const {
        validate_memory_width(index_bytes);
        const int index_log2 = index_bytes == 1U ? 0 :
            index_bytes == 2U ? 1 : index_bytes == 4U ? 2 : 3;
        const int sew_log2 = static_cast<int>(std::countr_zero(static_cast<unsigned>(element_bytes())));
        const int emul_log2 = lmul_log2() + index_log2 - sew_log2;
        if (emul_log2 < -3 || emul_log2 > 3)
            throw Error(ErrorCode::IllegalOperation, "Indexed memory EMUL is outside [1/8,8]");
        return emul_log2 > 0 ? (std::size_t{1} << static_cast<unsigned>(emul_log2)) : 1U;
    }

    static void validate_whole_register_count(std::size_t count) {
        if (count != 1U && count != 2U && count != 4U && count != 8U)
            throw Error(ErrorCode::IllegalOperation, "Whole-register transfer count must be 1, 2, 4, or 8");
    }

    void validate_group_with_count(u8 index, std::size_t count) const {
        validate_register(index);
        if (count == 0U || count > REGISTER_COUNT ||
            (static_cast<std::size_t>(index) % count) != 0U ||
            static_cast<std::size_t>(index) + count > REGISTER_COUNT)
            throw Error(ErrorCode::IllegalOperation, "Misaligned or out-of-range indexed-memory group");
    }

    [[nodiscard]] VectorGroup read_group_with_count(u8 index, std::size_t count) const {
        validate_group_with_count(index, count);
        VectorGroup result{};
        for (std::size_t reg = 0; reg < count; ++reg)
            for (std::size_t word = 0; word < ELEMENT_COUNT; ++word)
                result[reg * ELEMENT_COUNT + word] = registers_[index + reg][word];
        return result;
    }

    void write_group_with_count(u8 index, const VectorGroup& value, std::size_t count) {
        validate_group_with_count(index, count);
        for (std::size_t reg = 0; reg < count; ++reg)
            for (std::size_t word = 0; word < ELEMENT_COUNT; ++word)
                registers_[index + reg][word] = value[reg * ELEMENT_COUNT + word];
    }

    [[nodiscard]] static bool vector_groups_overlap_with_counts(
        u8 lhs, std::size_t lhs_count, u8 rhs, std::size_t rhs_count) noexcept {
        const std::size_t left = lhs;
        const std::size_t right = rhs;
        return left < right + rhs_count && right < left + lhs_count;
    }

    [[nodiscard]] std::size_t group_register_count() const noexcept {
        switch (vtype_ & 7U) {
        case 1: return 2U;
        case 2: return 4U;
        case 3: return 8U;
        default: return 1U;
        }
    }

    void validate_vector_group(u8 index) const {
        validate_register(index);
        const std::size_t count = group_register_count();
        if ((static_cast<std::size_t>(index) % count) != 0U ||
            static_cast<std::size_t>(index) + count > REGISTER_COUNT)
            throw Error(ErrorCode::IllegalOperation, "Misaligned or out-of-range RVV register group");
    }

    [[nodiscard]] bool vector_groups_overlap(u8 lhs, u8 rhs) const {
        const std::size_t count = group_register_count();
        const std::size_t left = lhs;
        const std::size_t right = rhs;
        return left < right + count && right < left + count;
    }

    [[nodiscard]] bool vector_group_overlaps_register(u8 index, u8 reg) const {
        const std::size_t count = group_register_count();
        return static_cast<std::size_t>(reg) >= index &&
            static_cast<std::size_t>(reg) < static_cast<std::size_t>(index) + count;
    }

    [[nodiscard]] VectorGroup read_group(u8 index) const {
        validate_vector_group(index);
        VectorGroup result{};
        const std::size_t count = group_register_count();
        for (std::size_t reg = 0; reg < count; ++reg)
            for (std::size_t word = 0; word < ELEMENT_COUNT; ++word)
                result[reg * ELEMENT_COUNT + word] = registers_[index + reg][word];
        return result;
    }

    void write_group(u8 index, const VectorGroup& value) {
        validate_vector_group(index);
        const std::size_t count = group_register_count();
        for (std::size_t reg = 0; reg < count; ++reg)
            for (std::size_t word = 0; word < ELEMENT_COUNT; ++word)
                registers_[index + reg][word] = value[reg * ELEMENT_COUNT + word];
    }

    template <std::size_t N>
    [[nodiscard]] static bool read_mask_bit(const std::array<u32, N>& reg,
                                            std::size_t bit) noexcept {
        return ((reg[bit / 32U] >> (bit % 32U)) & 1U) != 0U;
    }

    static void validate_memory_width(std::size_t bytes) {
        if (bytes != 1U && bytes != 2U && bytes != 4U && bytes != 8U)
            throw Error(ErrorCode::IllegalOperation, "Unsupported RVV memory element width");
    }

    [[nodiscard]] static u64 width_mask(unsigned bits) noexcept {
        return bits >= 64U ? std::numeric_limits<u64>::max() : ((u64{1} << bits) - 1U);
    }

    template <std::size_t N>
    [[nodiscard]] static u64 read_bytes(const std::array<u32, N>& reg,
                                        std::size_t offset, std::size_t count) noexcept {
        u64 value = 0;
        for (std::size_t i = 0; i < count; ++i) {
            const std::size_t word = (offset + i) / 4U;
            const unsigned shift = static_cast<unsigned>(((offset + i) % 4U) * 8U);
            const u8 byte = static_cast<u8>((reg[word] >> shift) & 0xFFU);
            value |= static_cast<u64>(byte) << static_cast<unsigned>(i * 8U);
        }
        return value;
    }

    template <std::size_t N>
    static void write_bytes(std::array<u32, N>& reg, std::size_t offset,
                            std::size_t count, u64 value) noexcept {
        for (std::size_t i = 0; i < count; ++i) {
            const std::size_t word = (offset + i) / 4U;
            const unsigned shift = static_cast<unsigned>(((offset + i) % 4U) * 8U);
            const u32 mask = u32{0xFFU} << shift;
            const u32 byte = static_cast<u32>((value >> static_cast<unsigned>(i * 8U)) & 0xFFU);
            reg[word] = (reg[word] & ~mask) | (byte << shift);
        }
    }

    [[nodiscard]] static i64 sign_extend(u64 value, unsigned bits) noexcept {
        if (bits >= 64U) return std::bit_cast<i64>(value);
        const unsigned shift = 64U - bits;
        return std::bit_cast<i64>(value << shift) >> shift;
    }

    template <std::size_t N>
    static void set_mask_bit(std::array<u32, N>& reg,
                             std::size_t bit, bool value) noexcept {
        const std::size_t word = bit / 32U;
        const u32 mask = u32{1} << static_cast<unsigned>(bit % 32U);
        if (value) reg[word] |= mask;
        else reg[word] &= ~mask;
    }

    [[nodiscard]] static bool compare(Compare operation, u64 lhs, u64 rhs,
                                      unsigned bits) noexcept {
        lhs &= width_mask(bits);
        rhs &= width_mask(bits);
        switch (operation) {
        case Compare::Equal: return lhs == rhs;
        case Compare::NotEqual: return lhs != rhs;
        case Compare::LessUnsigned: return lhs < rhs;
        case Compare::LessSigned: return sign_extend(lhs, bits) < sign_extend(rhs, bits);
        case Compare::LessEqualUnsigned: return lhs <= rhs;
        case Compare::LessEqualSigned: return sign_extend(lhs, bits) <= sign_extend(rhs, bits);
        case Compare::GreaterUnsigned: return lhs > rhs;
        case Compare::GreaterSigned: return sign_extend(lhs, bits) > sign_extend(rhs, bits);
        }
        return false;
    }

    [[nodiscard]] static u64 apply(Operation operation, u64 lhs, u64 rhs,
                                   unsigned bits) noexcept {
        const u64 mask = width_mask(bits);
        lhs &= mask;
        rhs &= mask;
        const unsigned shift = static_cast<unsigned>(rhs & (bits - 1U));
        switch (operation) {
        case Operation::Add: return (lhs + rhs) & mask;
        case Operation::Subtract: return (lhs - rhs) & mask;
        case Operation::ReverseSubtract: return (rhs - lhs) & mask;
        case Operation::Multiply: return (lhs * rhs) & mask;
        case Operation::DivideUnsigned: return rhs == 0U ? mask : lhs / rhs;
        case Operation::DivideSigned: {
            if (rhs == 0U) return mask;
            const i64 signed_lhs = sign_extend(lhs, bits);
            const i64 signed_rhs = sign_extend(rhs, bits);
            const i64 minimum = bits == 64U
                ? std::numeric_limits<i64>::min()
                : -(i64{1} << (bits - 1U));
            if (signed_lhs == minimum && signed_rhs == -1) return lhs;
            return static_cast<u64>(signed_lhs / signed_rhs) & mask;
        }
        case Operation::RemainderUnsigned: return rhs == 0U ? lhs : lhs % rhs;
        case Operation::RemainderSigned: {
            if (rhs == 0U) return lhs;
            const i64 signed_lhs = sign_extend(lhs, bits);
            const i64 signed_rhs = sign_extend(rhs, bits);
            const i64 minimum = bits == 64U
                ? std::numeric_limits<i64>::min()
                : -(i64{1} << (bits - 1U));
            if (signed_lhs == minimum && signed_rhs == -1) return 0U;
            return static_cast<u64>(signed_lhs % signed_rhs) & mask;
        }
        case Operation::BitAnd: return lhs & rhs;
        case Operation::BitOr: return lhs | rhs;
        case Operation::BitXor: return lhs ^ rhs;
        case Operation::MinUnsigned: return lhs < rhs ? lhs : rhs;
        case Operation::MinSigned: return sign_extend(lhs, bits) < sign_extend(rhs, bits) ? lhs : rhs;
        case Operation::MaxUnsigned: return lhs > rhs ? lhs : rhs;
        case Operation::MaxSigned: return sign_extend(lhs, bits) > sign_extend(rhs, bits) ? lhs : rhs;
        case Operation::ShiftLeft: return (lhs << shift) & mask;
        case Operation::ShiftRightLogical: return lhs >> shift;
        case Operation::ShiftRightArithmetic:
            return static_cast<u64>(sign_extend(lhs, bits) >> shift) & mask;
        }
        return 0;
    }

    template <std::size_t N>
    static void apply_tail_agnostic(std::array<u32, N>& destination,
                                    bool tail_agnostic, u64 vl,
                                    std::size_t bytes, unsigned bits,
                                    std::size_t maximum) noexcept {
        if (tail_agnostic) {
            const u64 all_ones = width_mask(bits);
            for (std::size_t i = static_cast<std::size_t>(vl);
                 i < maximum; ++i)
                write_bytes(destination, i * bytes, bytes, all_ones);
        }
    }
};

} // namespace rvlabs::cpu
