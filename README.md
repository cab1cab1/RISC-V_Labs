
# RISC-V Labs

**Exploring computer architecture, one clock cycle at a time.**

RISC-V Labs is a modular CPU and GPU architecture simulation
platform written in C++23.

The project aims to explore processor design, instruction
execution, pipeline architecture, memory hierarchies,
parallel computing, and hardware performance through
configurable software-based hardware simulation.

## Architecture

### CPU

- RV64I instruction set architecture
- 64-bit general-purpose registers
- Configurable execution pipelines
- Instruction decoding and execution
- Hazard detection and forwarding
- Branch prediction
- Cache hierarchy simulation
- Out-of-order execution (planned)

### GPU

- Configurable execution lane widths
- 128-bit initial SIMD datapath
- 64-bit memory addressing
- SIMT execution model
- Configurable warp scheduling
- Compute unit simulation
- Vector arithmetic
- Shared and global memory models

### Shared Infrastructure

- Configurable memory subsystem
- Cycle-based simulation scheduler
- Hardware performance instrumentation
- Benchmarking infrastructure
- Architectural configuration system

## Technology Stack

| Component | Technology |
|---|---|
| Primary language | C++23 |
| Build system | CMake |
| CPU architecture | RISC-V |
| GPU model | Custom SIMT architecture |
| Testing | CTest |
| License | MIT |

## Project Structure

```text
RISC-V-Labs/
├── CMakeLists.txt
├── LICENSE
├── README.md
├── .gitignore
├── include/
│   └── rvlabs/
│       ├── common/
│       ├── cpu/
│       ├── gpu/
│       ├── memory/
│       └── simulation/
├── src/
│   ├── main.cpp
│   ├── cpu/
│   ├── gpu/
│   ├── memory/
│   └── simulation/
├── tests/
├── benchmarks/
└── docs/
```

## Building

Requirements:
- C++23-compatible compiler
- CMake 3.25 or newer

Configure:

```bash
cmake -S . -B build
```

Build:

```bash
cmake --build build
```

Run:

```bash
./build/rvlabs
```

## Development Roadmap

- [x] Initial project configuration
- [x] Foundational integer types
- [x] Initial CPU/GPU configuration
- [ ] Memory subsystem
- [ ] RV64I instruction decoder
- [ ] RV64I instruction execution
- [ ] Five-stage CPU pipeline
- [ ] Pipeline hazard detection
- [ ] Data forwarding and stalls
- [ ] Cycle-accurate simulation
- [ ] Cache hierarchy
- [ ] Branch prediction
- [ ] GPU execution model
- [ ] SIMD/SIMT execution
- [ ] Out-of-order execution
- [ ] Speculative execution
- [ ] Multicore simulation
- [ ] Performance visualization

## Design Philosophy

RISC-V Labs prioritizes:

- Architectural accuracy over superficial abstraction.
- Explicit modeling of hardware timing.
- Modular and independently testable components.
- Predictable memory layouts and efficient data structures.
- Reproducible benchmarks and performance measurements.
- Extensibility for experimental architectures.

The objective is not simply to emulate instruction behavior,
but to investigate how hardware architectures execute,
communicate, and interact at the cycle level.

## License

This project is licensed under the MIT License.
See [LICENSE](LICENSE) for details.
