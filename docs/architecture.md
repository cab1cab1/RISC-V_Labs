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

The functional interpreter is not a pipeline. A separate initial five-stage, single-issue in-order pipeline model now overlaps fetch, decode, execute, memory, and writeback. It includes EX/MEM and MEM/WB forwarding, a load-use interlock, branch/jump flushing, and a basic halt drain. The pipeline currently supports the integer ALU, control-flow, and load/store subset exercised by its tests; it is not yet a complete pipeline implementation for every RV64I instruction, and precise exception/trap behavior is still pending. Cache misses, variable-latency resources, and detailed instruction timing are not modeled.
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

1. Expand RV64I legality and architectural corner-case tests; add precise trap state.
2. Complete the five-stage pipeline's RV64I coverage and exception behavior.
3. Add deterministic cache and variable-latency memory models.
4. Add GPU instruction execution and SIMT scheduling.
5. Add profiling, benchmarks, and trace output.
6. Consider speculative/out-of-order and multicore models after the in-order
   timing model is well-tested.

## Timing-model rule

Never infer cycle accuracy from a global clock or from incrementing a cycle
counter once per host operation. Every modeled component must define its
latency, issue/acceptance conditions, resource conflicts, and state transition
ordering. Tests should assert both architectural results and expected cycle
traces.
