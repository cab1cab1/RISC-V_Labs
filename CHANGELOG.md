# Changelog

All notable project changes are documented here.

## [Unreleased] - Development branch

### Added

- Integrated the bounded RVV integer subset into the experimental OoO core.
  Vector instructions and vector CSR accesses serialize at the ROB boundary;
  vector operations issue at the ROB head and block younger dispatch until
  retirement. This preserves ordered architectural state without claiming
  speculative vector execution or physical vector-register renaming.
- Added RVV pipeline and OoO regression suites for configuration, arithmetic,
  vector CSRs, vector memory, illegal configurations, and restartable memory
  faults that preserve completed elements and `vstart`.
- Corrected OoO scalar register renaming so vector destination indices cannot
  be mistaken for integer-register destinations.
- Added OoO vector-memory retirement accounting.

### Validation

- Latest CI run 51254720842: Ubuntu and Windows compiled, passed all 20 CTest
  tests, and generated/uploaded packages. macOS was still queued at the time
  this entry was written.

- Added precise machine-level asynchronous interrupt delivery to the five-stage CPU pipeline. Pending interrupts stop new fetch, allow older instructions and outstanding memory operations to complete, then enter the handler with the correct resume PC; MRET resumes execution.
- Added a dedicated pipeline interrupt regression test covering in-flight draining, handler entry, and MRET recovery.
- Expanded the experimental SIMT GPU with per-lane 128-bit vector registers,
  four-element vector ALU operations, and scalar/vector global-memory access.
- Added isolated per-compute-unit shared-memory scratchpads and scalar/vector
  shared-memory instructions.
- Added resource-limited compute-unit warp residency based on configured warp
  limits, scalar register-file capacity, and per-warp shared-memory allocation.
- Added optional global-cache integration and a finite global-memory request
  queue with issue bandwidth, completion latency, and backpressure.
- Added GPU counters and trace events for cache behavior, memory queues,
  occupancy, global/shared transactions, and request completion.

### Validation

- Linux, macOS, and Windows CI builds, all 15 CTest tests, installed-package
  consumer tests, and package generation passed for the asynchronous pipeline
  interrupt implementation (run 49024990494).
- Linux, macOS, and Windows CI builds, CTest suites, and package generation
  passed for the development branch GPU implementation.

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
