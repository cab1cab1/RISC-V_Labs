#include "rvlabs/cpu/rv64c.hpp"
#include "rvlabs/cpu/csr.hpp"

#include <array>
#include <cstdlib>
#include <cstdint>
#include <iostream>

#define CHECK(expression) do { \
    if (!(expression)) { \
        std::cerr << "RV64C check failed at line " << __LINE__ << ": " #expression << '\n'; \
        return EXIT_FAILURE; \
    } \
} while (false)

int main() {
    using rvlabs::cpu::RV64CDecompressor;

    // Canonical encodings from the RV64C integer subset.
    CHECK(RV64CDecompressor::decompress(0x0001U) == 0x00000013U); // C.NOP
    assert(RV64CDecompressor::decompress(0x0085U) == 0x00108093U); // C.ADDI x1, 1
    assert(RV64CDecompressor::decompress(0x4005U) == 0x00000013U); // C.LI x0, 1 is a HINT
    assert(RV64CDecompressor::decompress(0x8082U) == 0x00008067U); // C.JR x1
    assert(RV64CDecompressor::decompress(0x9002U) == 0x00100073U); // C.EBREAK
    assert(RV64CDecompressor::decompress(0x4082U) == 0x00012083U); // C.LWSP x1, 0(sp)
    assert(RV64CDecompressor::decompress(0xC006U) == 0x00112023U); // C.SWSP x1, 0(sp)
    assert(RV64CDecompressor::decompress(0x0040U) == 0x00410413U); // C.ADDI4SPN x8, sp, 4
    assert(RV64CDecompressor::decompress(0x4000U) == 0x00042403U); // C.LW x8, 0(x8)
    assert(RV64CDecompressor::decompress(0x6000U) == 0x00043403U); // C.LD x8, 0(x8)
    assert(RV64CDecompressor::decompress(0xE000U) == 0x00843023U); // C.SD x8, 0(x8)
    assert(RV64CDecompressor::decompress(0x6082U) == 0x00013083U); // C.LDSP x1, 0(sp)
    assert(RV64CDecompressor::decompress(0xE006U) == 0x00113023U); // C.SDSP x1, 0(sp)
    assert(RV64CDecompressor::decompress(0x2000U) == 0x00043407U); // C.FLD f8, 0(x8)
    assert(RV64CDecompressor::decompress(0xA000U) == 0x00843027U); // C.FSD f8, 0(x8)
    assert(RV64CDecompressor::decompress(0x2002U) == 0x00013007U); // C.FLDSP f0, 0(sp)
    assert(RV64CDecompressor::decompress(0xA022U) == 0x00813027U); // C.FSDSP f8, 0(sp)

    // Reserved encodings must be rejected, not silently translated.
    assert(!RV64CDecompressor::decompress(0x0000U)); // zero ADDI4SPN immediate
    assert(!RV64CDecompressor::decompress(0x6001U)); // reserved C.LUI destination x0
    assert(!RV64CDecompressor::decompress(0x4002U)); // reserved C.LWSP x0
    assert(RV64CDecompressor::decompress(0x0002U) == 0x00001013U); // C.SLLI x0, 0 (HINT)
    assert(RV64CDecompressor::decompress(0x8006U) == 0x00100033U); // C.MV x0, x1 (HINT)
    assert(RV64CDecompressor::decompress(0x9006U) == 0x00100033U); // C.ADD x0, x0, x1 (HINT)
    assert(!RV64CDecompressor::decompress(0x0003U)); // 32-bit prefix is not compressed
    assert(RV64CDecompressor::is_32bit_prefix(0x0003U));
    assert(!RV64CDecompressor::is_32bit_prefix(0x001FU)); // 48-bit-or-longer prefix
    assert(!RV64CDecompressor::is_32bit_prefix(0x003FU));

    // Every possible halfword has a deterministic, non-throwing result.
    for (std::uint32_t raw = 0; raw <= 0xFFFFU; ++raw) {
        const auto decoded = RV64CDecompressor::decompress(static_cast<std::uint16_t>(raw));
        if (decoded) assert((*decoded & 3U) == 3U);
    }

    rvlabs::cpu::CSRFile csrs;
    (void)csrs.enter_trap(rvlabs::cpu::TrapCause::IllegalInstruction, 0x102U, 0);
    assert(csrs.read(rvlabs::cpu::CSRFile::MEPC) == 0x102U);
    assert(csrs.return_from_trap() == 0x102U);

    std::cout << "RV64C decompressor tests passed.\n";
}
