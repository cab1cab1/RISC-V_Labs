# RISC-V Labs

**Exploring computer architecture, one clock cycle at a time.**

RISC-V Labs is a modular CPU and GPU architecture simulation platform written
in C++23. It is intended as an experimental environment for instruction-set
simulation, microarchitecture, memory systems, parallel execution, and
hardware performance analysis.

> **Development status:** Experimental, partially integrated architecture simulator.
> The CPU includes an RV64I/RV64M subset, RV64A atomics, a partial RV64F/D path,
> compressed instruction support, an in-order five-stage pipeline, an OoO core
> with renaming/ROB/LSQ and precise synchronous traps, and deterministic
> multicore functional and pipelined execution. Memory models include private
> L1/shared L2 caches, coherent memory, and optional cache-latency timing in the
> CPU/GPU paths. The GPU provides per-warp SIMT execution, divergence,
> coalescing, bank-conflict timing, and cache-backed loads/stores. This remains
> an experimental subset: full RV64 conformance, RVWMO, non-blocking caches,
> complete floating-point semantics, and a full GPU execution model are not
> implemented.

## Version

The current project version is **1.0.0**. This release establishes the first
stable package/API baseline for the implemented simulator subset; see the
[Changelog](CHANGELOG.md) for scope and limitations.

## Architecture goals

### CPU

- RV64I instruction-set support
- 32 architectural integer registers
- Instruction fetch, decode, and execution
- Configurable pipeline stages
- Hazard detection, forwarding, and stalls
- Branch prediction and speculative execution
- Cache hierarchy and out-of-order execution

### GPU

- Configurable execution-lane and datapath widths
- Initial 32-bit lanes and 128-bit vector datapath
- 64-bit memory addressing
- SIMT warp scheduling
- Compute-unit and memory hierarchy models
- Experimental configurable vector widths

### Shared infrastructure

- Byte-addressable memory and memory regions
- Deterministic simulation clock and scheduler
- Statistics, traces, and performance counters
- Reproducible tests and benchmarks

These are project goals, not claims that every feature is already implemented.
See [docs/architecture.md](docs/architecture.md) for the current implementation
boundary and timing-model policy.

## Technology

| Component | Technology |
|---|---|
| Language | C++23 |
| Build system | CMake 3.25+ |
| Testing | CTest |
| CI | GitHub Actions |
| Packaging | CPack (TGZ / ZIP) |
| License | MIT |

## Repository layout

```text
RISC-V_Labs/
├── .github/workflows/   # CI and release packaging
├── benchmarks/         # Performance benchmark targets
├── cmake/              # CMake package configuration template
├── docs/               # Architecture notes
├── include/rvlabs/     # Public C++ interfaces
├── src/                # Implementations
└── tests/              # Smoke and unit tests
```

## Build locally

Requirements:
- A C++23-capable compiler
- CMake 3.25 or newer

Configure and build:

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release --parallel
```

Run tests:

```bash
ctest --test-dir build -C Release --output-on-failure
```

Run the built-in demonstrations:

```bash
./build/rvlabs --help
./build/rvlabs info
./build/rvlabs cpu-demo
./build/rvlabs gpu-demo
./build/rvlabs demo
```

The CPU demo compares the functional interpreter with the five-stage pipeline.
The GPU demo runs a warp-wide store/load/add sequence and reports coalesced
memory transactions. The optional benchmark suite includes interpreter,
in-order pipeline, OoO, multicore pipeline, cache hierarchy, and GPU workloads.

Build and run the optional CPU/GPU microbenchmarks:

```bash
cmake -S . -B build-bench -DCMAKE_BUILD_TYPE=Release -DRVLABS_BUILD_BENCHMARKS=ON
cmake --build build-bench --config Release --target rvlabs_bench --parallel
./build-bench/benchmarks/rvlabs_bench
# Optionally set a positive iteration count:
./build-bench/benchmarks/rvlabs_bench 20000
```

These are reproducible simulator workloads, not claims about physical CPU/GPU
hardware performance. CI compiles the benchmark target on each supported OS.

Create a local package:

```bash
cd build
cpack -C Release
```

The package contains the simulator executable, static core library, public headers,
CMake package configuration, exported targets, README, and license. Downstream
CMake projects can use `find_package(RISCVLabs CONFIG REQUIRED)` and link
`RISCVLabs::Core`.

## Continuous integration and packages

The GitHub Actions workflow at
[.github/workflows/build.yml](.github/workflows/build.yml) builds and tests
Linux, Windows, and macOS variants on pushes and pull requests. It uploads
platform-specific CPack archives as workflow artifacts.

Pushing a version tag such as `v1.0.0` additionally creates a GitHub Release
with the generated platform packages attached.

## Development roadmap

- [x] Initial repository and C++23 build system
- [x] Public CPU/GPU/memory/simulation header layout
- [x] Initial little-endian memory implementation
- [x] Basic simulation clock and scheduler
- [x] Initial GPU warp/lane bookkeeping
- [x] Experimental 32-bit SIMT integer instruction execution across resident warps
- [x] Per-warp program counters and nested structured divergence/reconvergence
- [x] Per-lane 64-bit address registers, 32-bit memory operations, and simplified 128-byte transaction coalescing
- [x] Automated memory, decoder, CPU-program, scheduler, and GPU bookkeeping tests
- [x] Cross-platform CI packaging
- [x] Dependency-free CPU interpreter/pipeline and GPU SIMT microbenchmark target
- [x] RV64I integer-subset decoder (the full RV64I specification is not implemented)
- [x] Functional execution for the implemented integer subset (single-step interpreter)
- [x] Initial five-stage in-order CPU pipeline (ALU, branch, load/store subset)
- [x] EX/MEM and MEM/WB forwarding, load-use interlock, and taken-branch flushing
- [x] Pipeline execution for the implemented RV64I integer subset (differential coverage)
- [x] Machine CSR file, privilege checks, trap entry/return, and vectored interrupt address calculation (standalone subsystem)
- [x] Integrate machine CSR instructions, ECALL, MRET, illegal-instruction, instruction/data access, and alignment traps into interpreter and pipeline
- [x] Explicit cycle/latency models for the five-stage CPU, cache hierarchy, GPU warp issue, and multicore pipeline scheduling (non-blocking resources and full system timing remain)
- [x] Standalone configurable cache model (direct-mapped / set-associative / fully-associative; LRU / FIFO / deterministic random; write-through, no-write-allocate)
- [x] Bimodal branch predictor with branch target buffer and pipeline misprediction recovery
- [x] Integrate data-cache hit/miss latency into CPU pipeline stalls
- [x] RV64M integer multiply/divide extension in interpreter and five-stage pipeline
- [x] RV64A LR/SC and full AMO.W/AMO.D family in the functional interpreter and five-stage pipeline (aq/rl currently use the model's stronger serialized ordering)
- [x] RV64F/D execution subset in the functional interpreter and five-stage pipeline: FP register files, FLW/FLD/FSW/FSD, binary32/binary64 arithmetic, min/max, sign injection, and comparisons (RNE only; conversions, accrued flags, and other rounding modes remain)
- [ ] Complete RV64C support and RVV vector extensions (implemented compressed integer forms and mixed-width fetch are integrated into interpreter, pipeline, and OoO paths; reserved/hint edge cases and remaining encodings are outstanding)
- [ ] Full integrated RV64 OoO execution (decoded RV64I/M subset, RV64A, CSR/traps/interrupts, partial RV64F/D, RV64C, ROB/renaming/LSQ, and precise recovery exist; remaining F/D and architectural corner cases remain)
- [x] OoO load/store queue foundation with in-order store retirement, exact-match store-to-load forwarding, conservative partial-overlap blocking, and FENCE ordering
- [x] Deterministic round-robin multicore functional CPU execution over coherent shared memory; a cycle-accurate multicore pipeline and full RVWMO model remain
- [ ] Trace-driven visualization and comprehensive profiling/benchmark suite (JSONL trace, counters, CPU/GPU events, and dependency-free interpreter/pipeline/OoO/multicore/cache/GPU benchmarks exist)

## Design principles

- Model architectural behavior explicitly.
- Keep subsystems modular and independently testable.
- Distinguish functional correctness from timing correctness.
- Prefer reproducible measurements over unsupported performance claims.
- Keep experimental architectural choices configurable.

## Changelog

See [CHANGELOG.md](CHANGELOG.md) for the initial release scope and future compatibility notes.

## License

MIT. See [LICENSE](LICENSE).
