# RISC-V Labs

**Exploring computer architecture, one clock cycle at a time.**

RISC-V Labs is a modular CPU and GPU architecture simulation platform written
in C++23. It is intended as an experimental environment for instruction-set
simulation, microarchitecture, memory systems, parallel execution, and
hardware performance analysis.

> **Development status:** Experimental CPU and GPU architecture simulator.
> The interpreter and five-stage pipeline implement subsets of RV64I/M/A/F/D/C,
> including machine CSR/trap handling, atomics, FCSR exception flags, and
> compressed instruction fetch. A separate OoO engine accepts a decoded RV64
> subset with register renaming, a reorder buffer, load/store queue, CSR/trap,
> floating-point, coherent-memory, and serialized bounded RVV integer paths. Multicore interpreter execution,
> MESI-style coherent memory, and a private-L1/shared-L2 cache timing model are
> available. A separate lockstep multicore five-stage pipeline system shares per-core L1 and shared L2 caches. The experimental SIMT GPU now includes 128-bit vector operations, per-compute-unit shared scratchpads, resource-limited warp residency, an optional global cache, and a finite global-memory request queue with backpressure.
> These are still partial architectural models—not a complete RISC-V ISA,
> fully integrated OoO or cycle-accurate multicore CPU, a general-purpose GPU,
> or a cycle-accurate whole-system model.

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
memory transactions.

Build and run the optional CPU/GPU microbenchmarks:

```bash
cmake -S . -B build-bench -DCMAKE_BUILD_TYPE=Release -DRVLABS_BUILD_BENCHMARKS=ON
cmake --build build-bench --config Release --target rvlabs_bench --parallel
./build-bench/benchmarks/rvlabs_bench
```

These are reproducible simulator workloads, not claims about physical CPU/GPU
hardware performance. Workloads cover the interpreter, five-stage pipeline,
experimental OoO core, and SIMT GPU. CI compiles the benchmark target on each
supported OS.

### Trace visualization

`TraceRecorder::to_chrome_trace_json()` exports simulator-cycle events in the
Chrome Trace Event format. Save that JSON output to a file, open
[`tools/trace_viewer.html`](tools/trace_viewer.html) in a browser, and select the
file to inspect per-thread timelines, instant events, duration bars, and event
filters. The viewer is self-contained and works offline.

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
- [x] Configurable GPU global-memory transaction latency and per-warp memory-stall accounting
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
- [x] Machine-level software/timer/external interrupt selection and instruction-boundary delivery in the functional interpreter and precise drain-before-entry delivery in the five-stage pipeline
- [ ] Cycle-accurate component timing
- [x] Standalone configurable cache model (direct-mapped / set-associative / fully-associative; LRU / FIFO / deterministic random; write-through, no-write-allocate)
- [x] Private-L1/shared-L2 cache hierarchy with modeled latency, write-through updates, and peer-L1 invalidation (separate from the MESI-like coherence model)
- [x] Bimodal branch predictor with branch target buffer and pipeline misprediction recovery
- [x] Integrate data-cache hit/miss latency into CPU pipeline stalls
- [x] RV64M integer multiply/divide extension in interpreter and five-stage pipeline
- [x] RV64A LR/SC and full AMO.W/AMO.D family in the functional interpreter and five-stage pipeline (aq/rl currently use the model's stronger serialized ordering)
- [x] RV64F/D execution subset in interpreter, five-stage pipeline, and supported OoO path: arithmetic, conversions, FCLASS/FMV, square root, fused multiply-add/subtract, all five rounding modes, and accrued flags (remaining F/D families and full corner-case conformance remain)
- [ ] Complete RV64C support (an integer subset is implemented; reserved/hint corner cases and full architectural conformance remain)
- [x] Bounded RVV integer subset in the functional interpreter, five-stage pipeline, and OoO core: VLEN=128/ELEN=64, SEW=8/16/32/64, integer and legal fractional LMUL, selected VV/VX/VI arithmetic/comparison/reduction/mask/permutation operations, vector CSRs, unit-stride/strided/indexed memory, fault-only-first, mask and whole-register transfers (OoO execution is serialized at the ROB head; full RVV 1.0, vector FP, remaining arithmetic families, configurable VLEN/ELEN, and conformance remain)
- [ ] Full integrated RV64 OoO execution (decoded integer subset and experimental ROB/renaming engine exist)
- [x] OoO load/store queue foundation with in-order store retirement, exact-match store-to-load forwarding, conservative partial-overlap blocking, and FENCE ordering
- [x] Deterministic round-robin multicore interpreter execution over coherent shared memory; full RVWMO remains
- [x] Lockstep multicore five-stage pipelines with per-core L1/shared L2 hierarchy and modeled memory stalls; simultaneous-request interconnect and full RVWMO remain
- [x] OoO loads and retired stores routed through the attached coherent-memory interface, with integration regression coverage
- [ ] Trace-driven visualization and comprehensive profiling/benchmark suite (JSONL trace, counters, CPU/GPU events, and dependency-free CPU/GPU microbenchmarks exist)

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
