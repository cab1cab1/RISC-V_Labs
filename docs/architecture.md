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

### CPU

- 32 integer registers; x0 always reads as zero and ignores writes.
- RV64I integer decoder and functional single-step interpreter.
- Includes 32-bit word arithmetic and word shift instructions.
- Loads and stores use the memory model above.
- EBREAK currently terminates the simple interpreter run loop.

The interpreter is not a pipeline. It does not model fetch/decode/execute
overlap, cache misses, branch penalties, hazards, or instruction latency.
Privilege modes, CSRs, traps/interrupt delivery, atomics, floating point,
compressed instructions, and vector extensions are not implemented.

### GPU

- Configurable number of 32-lane warps at construction.
- Lane identifiers and active masks.
- Cycle counter.

There is no GPU instruction set, issue logic, SIMT divergence/reconvergence,
register file, memory coalescer, or compute-unit timing model yet.

### Simulation

- Configurable non-zero clock frequency.
- Deterministic tick callbacks, invoked in registration order after the
  clock advances.
- Cycle count and basic statistics container.

The scheduler is a host-side coordination primitive; it does not by itself
make CPU or GPU execution cycle-accurate.

## Planned implementation sequence

1. Expand decoder legality tests and complete architectural corner cases.
2. Add explicit trap/exception state and a small executable test-program format.
3. Introduce a pipeline model with per-stage state, then hazard/forwarding logic.
4. Add deterministic cache and memory-latency models.
5. Add GPU instruction execution and SIMT scheduling.
6. Add profiling, benchmarks, and trace output.
7. Consider speculative/out-of-order and multicore models after the in-order
   timing model is well-tested.

## Timing-model rule

Never infer cycle accuracy from a global clock or from incrementing a cycle
counter once per host operation. Every modeled component must define its
latency, issue/acceptance conditions, resource conflicts, and state transition
ordering. Tests should assert both architectural results and expected cycle
traces.
