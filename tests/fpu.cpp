#include "rvlabs/cpu/fpu.hpp"
#include "rvlabs/cpu/csr.hpp"

#include <bit>
#include <cmath>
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

    CHECK(FPU::classify(FPU::box_single(0x00000000U), FpFormat::Binary32) == (1U << 4U));
    CHECK(FPU::classify(FPU::box_single(0x80000000U), FpFormat::Binary32) == (1U << 3U));
    CHECK(FPU::classify(FPU::box_single(0x7F800000U), FpFormat::Binary32) == (1U << 7U));
    CHECK(FPU::classify(FPU::box_single(0x7FC00000U), FpFormat::Binary32) == (1U << 9U));
    CHECK(FPU::classify(FPU::box_single(0x7F800001U), FpFormat::Binary32) == (1U << 8U));
    CHECK(FPU::classify(0x3FF8000000000000ULL, FpFormat::Binary64) == (1U << 6U));
    const auto cvt_signed = FPU::to_integer(FPU::box_single(0x3FE00000U), FpFormat::Binary32, false, 32);
    CHECK(cvt_signed.value == 2U);
    CHECK((cvt_signed.flags & 0x01U) != 0);
    const auto cvt_unsigned_negative = FPU::to_integer(FPU::box_single(0xBF800000U), FpFormat::Binary32, true, 32);
    CHECK(cvt_unsigned_negative.value == 0U);
    CHECK((cvt_unsigned_negative.flags & 0x10U) != 0);
    const auto cvt_nan = FPU::to_integer(FPU::box_single(0x7FC00000U), FpFormat::Binary32, false, 64);
    CHECK(cvt_nan.value == static_cast<u64>(INT64_MAX));
    CHECK((cvt_nan.flags & 0x10U) != 0);
    const auto cvt_inexact = FPU::from_integer(16777217U, FpFormat::Binary32, true, 32);
    CHECK(FPU::unbox_single(cvt_inexact.value) == 0x4B800000U);
    CHECK((cvt_inexact.flags & 0x01U) != 0);
    const auto format_exact = FPU::convert_format(FPU::box_single(0x3FE00000U), FpFormat::Binary32, FpFormat::Binary64);
    CHECK(format_exact.value == 0x3FFC000000000000ULL);
    const auto format_round = FPU::convert_format(0x3FF199999999999AULL, FpFormat::Binary64, FpFormat::Binary32);
    CHECK((format_round.flags & 0x01U) != 0);

    const auto divide_by_zero = FPU::execute_with_flags(FpOperation::Divide,
        std::bit_cast<u64>(1.0), std::bit_cast<u64>(0.0), FpFormat::Binary64);
    CHECK((divide_by_zero.flags & 0x08U) != 0); // DZ
    const auto invalid_divide = FPU::execute_with_flags(FpOperation::Divide,
        0, 0, FpFormat::Binary64);
    CHECK((invalid_divide.flags & 0x10U) != 0); // NV
    const u64 one = FPU::box_single(0x3F800000U);
    const u64 half_ulp = FPU::box_single(0x33800000U);
    const auto inexact_sum = FPU::execute_with_flags(FpOperation::Add,
        one, half_ulp, FpFormat::Binary32);
    CHECK((inexact_sum.flags & 0x01U) != 0); // NX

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
