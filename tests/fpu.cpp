#include "rvlabs/cpu/fpu.hpp"
#include "rvlabs/cpu/csr.hpp"

#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <limits>

#define CHECK(expr) do { if (!(expr)) { std::cerr << "FAILED: " #expr << '\n'; ++failures; } } while (false)

int main() {
    using namespace rvlabs::cpu;
    using rvlabs::u32;
    using rvlabs::u64;
    int failures = 0;
    const u64 one_point_five = FPU::box_single(std::bit_cast<u32>(1.5F));
    const u64 two_point_two_five = FPU::box_single(std::bit_cast<u32>(2.25F));
    const u64 sum = FPU::execute(FpOperation::Add, one_point_five,
        two_point_two_five, FpFormat::Binary32);
    CHECK(std::bit_cast<float>(FPU::unbox_single(sum)) == 3.75F);

    const u64 product = FPU::execute(FpOperation::Multiply, one_point_five,
        two_point_two_five, FpFormat::Binary32);
    CHECK(std::bit_cast<float>(FPU::unbox_single(product)) == 3.375F);

    const u64 double_a = std::bit_cast<u64>(1.25);
    const u64 double_b = std::bit_cast<u64>(2.0);
    const u64 quotient = FPU::execute(FpOperation::Divide, double_a,
        double_b, FpFormat::Binary64);
    CHECK(std::bit_cast<double>(quotient) == 0.625);

    const u64 negative_zero = FPU::box_single(0x80000000U);
    const u64 positive_zero = FPU::box_single(0x00000000U);
    const u64 min_zero = FPU::execute(FpOperation::Minimum, negative_zero,
        positive_zero, FpFormat::Binary32);
    const u64 max_zero = FPU::execute(FpOperation::Maximum, negative_zero,
        positive_zero, FpFormat::Binary32);
    CHECK(FPU::unbox_single(min_zero) == 0x80000000U);
    CHECK(FPU::unbox_single(max_zero) == 0x00000000U);

    const u64 invalid_box = 0x000000003F800000ULL;
    CHECK(FPU::unbox_single(invalid_box) == 0x7FC00000U);
    const u64 nan = FPU::canonical_nan(FpFormat::Binary32);
    CHECK(FPU::execute(FpOperation::Equal, nan, one_point_five,
        FpFormat::Binary32) == 0);
    CHECK(FPU::execute(FpOperation::LessThan, nan, one_point_five,
        FpFormat::Binary32) == 0);
    CHECK(FPU::execute(FpOperation::Minimum, nan, one_point_five,
        FpFormat::Binary32) == one_point_five);
    CHECK(FPU::execute(FpOperation::Divide, 0, 0, FpFormat::Binary64) ==
        FPU::canonical_nan(FpFormat::Binary64));

    // FCLASS.S / FCLASS.D category masks, including subnormal and signaling NaN.
    CHECK(FPU::classify(FPU::box_single(0xFF800000U), FpFormat::Binary32) == (1U << 0U));
    CHECK(FPU::classify(FPU::box_single(0xBF800000U), FpFormat::Binary32) == (1U << 1U));
    CHECK(FPU::classify(FPU::box_single(0x80000001U), FpFormat::Binary32) == (1U << 2U));
    CHECK(FPU::classify(FPU::box_single(0x7F800000U), FpFormat::Binary32) == (1U << 7U));
    CHECK(FPU::classify(FPU::box_single(0x7F800001U), FpFormat::Binary32) == (1U << 8U));
    CHECK(FPU::classify(FPU::box_single(0x7FC00000U), FpFormat::Binary32) == (1U << 9U));
    CHECK(FPU::classify(0xFFF0000000000000ULL, FpFormat::Binary64) == (1U << 0U));
    CHECK(FPU::classify(0x0000000000000001ULL, FpFormat::Binary64) == (1U << 5U));
    CHECK(FPU::classify(0x7FF0000000000000ULL, FpFormat::Binary64) == (1U << 7U));
    CHECK(FPU::classify(0x7FF8000000000000ULL, FpFormat::Binary64) == (1U << 9U));

    const auto signed_half = FPU::to_integer(FPU::box_single(0x3F000000U),
        FpFormat::Binary32, false, 32);
    CHECK(signed_half.value == 0U);
    CHECK((signed_half.flags & 0x01U) != 0);
    const auto unsigned_negative = FPU::to_integer(FPU::box_single(0xBF800000U),
        FpFormat::Binary32, true, 32);
    CHECK(unsigned_negative.value == 0U && (unsigned_negative.flags & 0x10U) != 0);
    const auto nan_to_i64 = FPU::to_integer(FPU::canonical_nan(FpFormat::Binary64),
        FpFormat::Binary64, false, 64);
    CHECK(nan_to_i64.value == static_cast<u64>(std::numeric_limits<std::int64_t>::max()));
    CHECK((nan_to_i64.flags & 0x10U) != 0);
    const auto u32_to_single = FPU::from_integer(16777217U,
        FpFormat::Binary32, true, 32);
    CHECK(FPU::unbox_single(u32_to_single.value) == 0x4B800000U);
    CHECK((u32_to_single.flags & 0x01U) != 0);
    const auto exact_widen = FPU::convert_format(FPU::box_single(0x3FE00000U),
        FpFormat::Binary32, FpFormat::Binary64);
    CHECK(exact_widen.value == 0x3FFC000000000000ULL);
    const auto rounded_narrow = FPU::convert_format(0x3FF199999999999AULL,
        FpFormat::Binary64, FpFormat::Binary32);
    CHECK((rounded_narrow.flags & 0x01U) != 0);
    const auto quiet_nan_widen = FPU::convert_format(0x7FC00000U | 0xFFFFFFFF00000000ULL,
        FpFormat::Binary32, FpFormat::Binary64);
    CHECK(quiet_nan_widen.value == FPU::canonical_nan(FpFormat::Binary64));
    CHECK(quiet_nan_widen.flags == 0U);
    const auto signaling_nan_widen = FPU::convert_format(
        0xFFFFFFFF7F800001ULL, FpFormat::Binary32, FpFormat::Binary64);
    CHECK(signaling_nan_widen.value == FPU::canonical_nan(FpFormat::Binary64));
    CHECK((signaling_nan_widen.flags & 0x10U) != 0);
    const auto signaling_nan_narrow = FPU::convert_format(
        0x7FF0000000000001ULL, FpFormat::Binary64, FpFormat::Binary32);
    CHECK(signaling_nan_narrow.value == FPU::canonical_nan(FpFormat::Binary32));
    CHECK((signaling_nan_narrow.flags & 0x10U) != 0);

    const auto divide_by_zero = FPU::execute_with_flags(FpOperation::Divide,
        std::bit_cast<u64>(1.0), std::bit_cast<u64>(0.0), FpFormat::Binary64);
    CHECK((divide_by_zero.flags & 0x08U) != 0); // DZ
    const auto invalid_divide = FPU::execute_with_flags(FpOperation::Divide,
        0, 0, FpFormat::Binary64);
    CHECK((invalid_divide.flags & 0x10U) != 0); // NV
    const u64 one_half = FPU::box_single(0x3FC00000U);
    CHECK(FPU::to_integer(one_half, FpFormat::Binary32, false, 32, FpRoundingMode::NearestEven).value == 2U);
    CHECK(FPU::to_integer(one_half, FpFormat::Binary32, false, 32, FpRoundingMode::TowardZero).value == 1U);
    CHECK(FPU::to_integer(one_half, FpFormat::Binary32, false, 32, FpRoundingMode::Down).value == 1U);
    CHECK(FPU::to_integer(one_half, FpFormat::Binary32, false, 32, FpRoundingMode::Up).value == 2U);
    CHECK(FPU::to_integer(one_half, FpFormat::Binary32, false, 32, FpRoundingMode::NearestMaxMagnitude).value == 2U);
    const u64 negative_halfway = FPU::box_single(0xBFC00000U);
    CHECK(FPU::to_integer(negative_halfway, FpFormat::Binary32, false, 32, FpRoundingMode::Down).value == static_cast<u64>(-2LL));
    CHECK(FPU::to_integer(negative_halfway, FpFormat::Binary32, false, 32, FpRoundingMode::Up).value == static_cast<u64>(-1LL));
    CHECK(FPU::to_integer(negative_halfway, FpFormat::Binary32, false, 32, FpRoundingMode::NearestMaxMagnitude).value == static_cast<u64>(-2LL));
    CHECK(FPU::resolve_rounding_mode(7, 3) == FpRoundingMode::Up);
    const auto rmm_integer = FPU::from_integer(16777217U, FpFormat::Binary32, true, 32,
        FpRoundingMode::NearestMaxMagnitude);
    CHECK(FPU::unbox_single(rmm_integer.value) == 0x4B800001U);
    CHECK((rmm_integer.flags & 0x01U) != 0);
    const auto rmm_sum = FPU::execute_with_flags(FpOperation::Add,
        FPU::box_single(0x3F800000U), FPU::box_single(0x33800000U),
        FpFormat::Binary32, FpRoundingMode::NearestMaxMagnitude);
    CHECK(FPU::unbox_single(rmm_sum.value) == 0x3F800001U);

    const u64 one_double = 0x3FF0000000000000ULL;
    const u64 half_ulp_double = 0x3CA0000000000000ULL;
    const auto double_rmm = FPU::execute_with_flags(FpOperation::Add, one_double,
        half_ulp_double, FpFormat::Binary64, FpRoundingMode::NearestMaxMagnitude);
    const auto double_up = FPU::execute_with_flags(FpOperation::Add, one_double,
        half_ulp_double, FpFormat::Binary64, FpRoundingMode::Up);
    const auto double_down = FPU::execute_with_flags(FpOperation::Add, one_double,
        half_ulp_double, FpFormat::Binary64, FpRoundingMode::Down);
    CHECK(double_rmm.value == 0x3FF0000000000001ULL);
    CHECK(double_up.value == 0x3FF0000000000001ULL);
    CHECK(double_down.value == one_double);

    const u64 one = FPU::box_single(0x3F800000U);
    const u64 half_ulp = FPU::box_single(0x33800000U);
    const auto inexact_sum = FPU::execute_with_flags(FpOperation::Add,
        one, half_ulp, FpFormat::Binary32);
    CHECK((inexact_sum.flags & 0x01U) != 0); // NX

    const auto sqrt_single = FPU::square_root(FPU::box_single(0x40800000U), FpFormat::Binary32);
    CHECK(FPU::unbox_single(sqrt_single.value) == 0x40000000U); // sqrt(4) = 2
    const auto sqrt_negative = FPU::square_root(FPU::box_single(0xBF800000U), FpFormat::Binary32);
    CHECK(FPU::unbox_single(sqrt_negative.value) == 0x7FC00000U);
    CHECK((sqrt_negative.flags & 0x10U) != 0);
    const auto sqrt_double = FPU::square_root(0x4010000000000000ULL, FpFormat::Binary64);
    CHECK(sqrt_double.value == 0x4000000000000000ULL); // sqrt(4) = 2

    // Fused operation must perform one rounding, not a multiply followed by add.
    const auto fused_single = FPU::fused_multiply_add(
        FPU::box_single(0x3FC00000U), FPU::box_single(0x40000000U),
        FPU::box_single(0x40400000U), FpFormat::Binary32);
    CHECK(FPU::unbox_single(fused_single.value) == 0x40C00000U); // 1.5*2+3 = 6
    const auto fused_double = FPU::fused_multiply_add(
        0x3FF8000000000000ULL, 0x4000000000000000ULL,
        0x4008000000000000ULL, FpFormat::Binary64);
    CHECK(fused_double.value == 0x4018000000000000ULL);

    // RMM resolves exact FMA midpoints away from zero (not to even).
    const auto fused_rmm_single = FPU::fused_multiply_add(
        FPU::box_single(0x3F800000U), FPU::box_single(0x3F800000U),
        FPU::box_single(0x33800000U), FpFormat::Binary32,
        FpRoundingMode::NearestMaxMagnitude);
    CHECK(FPU::unbox_single(fused_rmm_single.value) == 0x3F800001U);
    const auto fused_rmm_double = FPU::fused_multiply_add(
        0x3FF0000000000000ULL, 0x3FF0000000000000ULL,
        0x3CA0000000000000ULL, FpFormat::Binary64,
        FpRoundingMode::NearestMaxMagnitude);
    CHECK(fused_rmm_double.value == 0x3FF0000000000001ULL);
    const auto fused_rmm_negative = FPU::fused_multiply_add(
        FPU::box_single(0xBF800000U), FPU::box_single(0x3F800000U),
        FPU::box_single(0xB3800000U), FpFormat::Binary32,
        FpRoundingMode::NearestMaxMagnitude);
    CHECK(FPU::unbox_single(fused_rmm_negative.value) == 0xBF800001U);
    const auto fused_negative = FPU::fused_multiply_add(
        FPU::box_single(0x3FC00000U), FPU::box_single(0x40000000U),
        FPU::box_single(0x40400000U), FpFormat::Binary32,
        FpRoundingMode::NearestEven, true, true);
    CHECK(FPU::unbox_single(fused_negative.value) == 0xC0C00000U);

    CSRFile csrs;
    csrs.write(CSRFile::FCSR, 0xA5U);
    CHECK(csrs.read(CSRFile::FFLAGS) == 5U);
    CHECK(csrs.read(CSRFile::FRM) == 5U);
    CHECK(csrs.read(CSRFile::FCSR) == 0xA5U);
    csrs.write(CSRFile::FFLAGS, 0x12U);
    CHECK(csrs.read(CSRFile::FCSR) == 0xB2U);
    const u64 misa = csrs.read(CSRFile::MISA);
    CHECK((misa & (1ULL << 5U)) != 0); // F
    CHECK((misa & (1ULL << 3U)) != 0); // D
    csrs.set_privilege(PrivilegeLevel::User);
    CHECK(csrs.read(CSRFile::FCSR) == 0xB2U);
    csrs.write(CSRFile::FFLAGS, 3U);
    CHECK(csrs.read(CSRFile::FFLAGS) == 3U);

    const u64 signed_result = FPU::execute(FpOperation::SignInjectNegate,
        one_point_five, two_point_two_five, FpFormat::Binary32);
    CHECK(FPU::unbox_single(signed_result) == (std::bit_cast<u32>(-1.5F)));

    return failures == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
}
