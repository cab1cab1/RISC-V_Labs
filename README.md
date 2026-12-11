# RISC-V Labs

**Exploring computer architecture, one clock cycle at a time.**

RISC-V Labs is a modular CPU and GPU architecture simulation platform written
in C++23. It is intended as an experimental environment for instruction-set
simulation, microarchitecture, memory systems, parallel execution, and
hardware performance analysis.

> **Development status:** Functional CPU/GPU foundations with a five-stage
> in-order CPU pipeline, bimodal branch prediction, variable-latency data-cache
> stalls, machine CSR instructions, and synchronous trap delivery for the
> implemented instruction and memory faults. The GPU has a small warp-synchronous
> SIMT integer engine. Interrupt arbitration, advanced ISA extensions, divergence,
> out-of-order execution, and multicore coherence remain future work.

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
hardware performance. CI compiles the benchmark target on each supported OS.

Create a local package:

```bash
cd build
cpack -C Release
```

The package contains the executable, README, and license.

## Continuous integration and packages

The GitHub Actions workflow at
[.github/workflows/build.yml](.github/workflows/build.yml) builds and tests
Linux, Windows, and macOS variants on pushes and pull requests. It uploads
platform-specific CPack archives as workflow artifacts.

Pushing a version tag such as `v0.1.0` additionally creates a GitHub Release
with the generated platform packages attached.

## Development roadmap

- [x] Initial repository and C++23 build system
- [x] Public CPU/GPU/memory/simulation header layout
- [x] Initial little-endian memory implementation
- [x] Basic simulation clock and scheduler
- [x] Initial GPU warp/lane bookkeeping
- [x] Experimental 32-bit SIMT integer instruction execution across resident warps
- [x] Automated memory, decoder, CPU-program, scheduler, and GPU bookkeeping tests
- [x] Cross-platform CI packaging
- [x] Dependency-free CPU interpreter/pipeline and GPU SIMT microbenchmark target
- [x] RV64I instruction decoder (RV64I integer instruction subset implemented; legality tests expanding)
- [x] Functional RV64I instruction execution (single-step interpreter; no pipeline timing)
- [x] Initial five-stage in-order CPU pipeline (ALU, branch, load/store subset)
- [x] EX/MEM and MEM/WB forwarding, load-use interlock, and taken-branch flushing
- [x] Pipeline execution for the implemented RV64I integer instruction set (differential coverage)
- [x] Machine CSR file, privilege checks, trap entry/return, and vectored interrupt address calculation (standalone subsystem)
- [x] Integrate machine CSR instructions, ECALL, MRET, illegal-instruction, instruction/data access, and alignment traps into interpreter and pipeline
- [ ] Cycle-accurate component timing
- [x] Standalone configurable cache model (direct-mapped / set-associative / fully-associative; LRU / FIFO / deterministic random; write-through, no-write-allocate)
- [x] Bimodal branch predictor with branch target buffer and pipeline misprediction recovery
- [x] Integrate data-cache hit/miss latency into CPU pipeline stalls
- [x] SIMT 32-bit global-memory loads/stores with 64-bit per-lane addresses and 128-byte transaction coalescing
- [x] SIMT structured branch divergence/reconvergence with nested masks and per-warp program counters
- [ ] Out-of-order and speculative execution
- [ ] Multicore and cache-coherence models
- [ ] Performance visualization

## Design principles

- Model architectural behavior explicitly.
- Keep subsystems modular and independently testable.
- Distinguish functional correctness from timing correctness.
- Prefer reproducible measurements over unsupported performance claims.
- Keep experimental architectural choices configurable.

## License

MIT. See [LICENSE](LICENSE).
