# Changelog

All notable project changes are documented here.

Version 1.0.0 marks the first stable public API/package baseline for the currently
implemented simulator scope. It does not imply complete ISA coverage or
cycle-accurate CPU/GPU timing.

## [1.0.0] - First stable public release

### Added

- C++23 project structure, CMake build, CTest suite, and MIT license.
- Little-endian byte-addressable memory with bounds checking.
- Functional interpreter for an implemented RV64I integer subset.
- Five-stage in-order CPU pipeline with forwarding, load-use interlock,
  branch prediction, and misprediction recovery.
- Machine CSR subset, MRET/ECALL handling, and synchronous traps for
  implemented instruction and memory fault classes.
- Configurable data cache with replacement policies and modeled latency,
  integrated into pipeline memory stalls.
- Experimental SIMT GPU with per-warp program counters, nested structured
  divergence/reconvergence, 32-bit integer operations, and per-lane memory
  addressing.
- Simplified 128-byte memory transaction coalescing counters.
- CPU and GPU command-line demonstrations and dependency-free benchmarks.
- Cross-platform GitHub Actions builds and CPack archives for Linux, Windows,
  and macOS.
- Installable static core library, public headers, and CMake package exports.

### Scope notes

This is an early experimental release, not a complete RISC-V ISA or GPU model.
The CPU does not yet include atomics, floating point, compressed or vector
instructions, supervisor mode, or automatic external interrupt delivery.
The GPU does not yet include cache integration, bank-conflict modeling, or
detailed compute-unit timing. Neither engine is cycle-accurate.
