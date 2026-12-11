# Architecture and implementation boundaries

RISC-V Labs separates architectural behavior from microarchitectural timing.
A functional simulator answers *what state changes* when an instruction
executes. A cycle-accurate model additionally answers *when* those changes
become visible and how resources contend.

The current code is an early functional foundation, not a cycle-accurate
processor or GPU.

## Implemented

### Memory

- Byte-addressable storage initialized to zero.
- Explicit little-endian 8-, 16-, 32-, and 64-bit reads and writes.
- Bounds checks that avoid address-plus-size overflow.
- Unaligned accesses are currently permitted by the backing memory model.
- Bulk byte loading and clearing.

Memory regions and permission metadata are declared as interfaces but are not
yet enforced by the flat memory implementation.

A standalone configurable cache wraps the backing memory. It supports direct-
mapped, set-associative, and fully-associative organizations; LRU, FIFO, and
deterministic pseudo-random replacement; explicit hit/miss latency; and a
write-through, no-write-allocate write policy. Access results report modeled
latency and statistics track requests, line hits/misses, and evictions. The
cache is currently an independently testable component: the CPU pipeline does
not yet stall on cache latency, and there is no multi-level coherence model.

### CPU

- 32 integer registers; x0 always reads as zero and ignores writes.
- RV64I integer decoder and functional single-step interpreter.
- Includes 32-bit word arithmetic and word shift instructions.
- Loads and stores use the memory model above.
- EBREAK currently terminates the simple interpreter run loop.

The functional interpreter is not a pipeline. A separate initial five-stage, single-issue in-order pipeline model now overlaps fetch, decode, execute, memory, and writeback. It includes EX/MEM and MEM/WB forwarding, a load-use interlock, branch/jump flushing, and a basic halt drain. The pipeline implements the RV64I integer instruction set represented by the current decoder: integer immediate/register operations, 32-bit word operations, branches, jumps, loads, stores, LUI/AUIPC, and FENCE. Differential tests execute the same arithmetic and memory program through the reference interpreter and pipeline and compare all architectural integer registers plus the touched memory bytes. A two-bit bimodal predictor and direct-mapped branch target buffer predict conditional branches and indirect jumps; incorrect next-PC predictions flush younger work and redirect fetch. Prediction statistics are exposed. When a data cache is supplied, cache hit/miss latency stalls MEM and freezes younger pipeline stages; instruction fetch remains uncached. Precise exception/trap behavior is still pending; the current pipeline reports unsupported/illegal operations through host-side exceptions.
The machine CSR file is connected to both CPU execution engines. The decoder
recognizes CSRRW/CSRRS/CSRRC and their immediate forms plus MRET. ECALL enters
machine trap state, MRET restores the prior privilege and interrupt-enable
state, and illegal pipeline instructions enter the configured mtvec handler.
The interpreter and pipeline both execute CSR read/modify/write operations.
The implemented CSR set is mstatus, misa, mie, mtvec, mscratch, mepc, mcause,
mtval, mip, cycle, and instret. Machine-privilege checks and direct/vectored
trap address calculation are tested. Memory faults and interrupts are not yet
automatically delivered by the pipeline.

Atomics, floating point, compressed instructions, supervisor mode, and vector
extensions are not implemented.

### GPU

- Configurable number of 32-lane warps at construction.
- Per-lane 32-entry 32-bit register files with immutable register zero.
- Warp-synchronous 32-bit integer ALU execution across active lanes.
- Multiple resident warps issue the same program in lockstep.
- Instruction and active-lane-operation counters; inactive lanes are masked.
- Initial operations: immediate move/add, add, subtract, multiply, bitwise logic,
  shifts, signed/unsigned less-than, NOP, and HALT.

This is an experimental SIMT execution foundation, not a complete GPU. It does
not yet implement per-lane control flow, divergence/reconvergence, GPU memory
instructions, coalescing, independent warp scheduling, or compute-unit timing.

### Simulation

- Configurable non-zero clock frequency.
- Deterministic tick callbacks, invoked in registration order after the
  clock advances.
- Cycle count and basic statistics container.

The scheduler is a host-side coordination primitive; it does not by itself
make CPU or GPU execution cycle-accurate.

## Planned implementation sequence

1. Expand decoder legality and architectural corner-case tests; add precise trap state.
2. Add architectural exception/trap state and CSR instructions.
3. Expand the GPU with divergence/reconvergence and memory instructions.
4. Add profiling, benchmarks, and trace output.
5. Consider speculative/out-of-order and multicore models after the in-order
   timing model is well-tested.

## Timing-model rule

Never infer cycle accuracy from a global clock or from incrementing a cycle
counter once per host operation. Every modeled component must define its
latency, issue/acceptance conditions, resource conflicts, and state transition
ordering. Tests should assert both architectural results and expected cycle
traces.
