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
- The backing memory permits unaligned byte-range accesses; the CPU execution
  engines enforce the selected RV64I natural-alignment trap policy for
  halfword, word, and doubleword loads/stores.
- Bulk byte loading and clearing.

Memory regions and permission metadata are declared as interfaces but are not
yet enforced by the flat memory implementation.

A standalone configurable cache wraps the backing memory. It supports direct-
mapped, set-associative, and fully-associative organizations; LRU, FIFO, and
deterministic pseudo-random replacement; explicit hit/miss latency; and a
write-through, no-write-allocate write policy. Access results report modeled
latency and statistics track requests, line hits/misses, and evictions. The
five-stage pipeline can use this cache as an optional data path and freezes
younger stages for the remaining modeled latency. `CacheHierarchy` adds private
per-core L1 caches, a shared L2, explicit backing-memory latency, and peer-L1
invalidation on writes. Its latency reports distinguish L1 hits/misses, L2
hits/misses, and backing-memory accesses. The pipeline can execute data loads
and stores through a selected hierarchy core ID. Instruction fetch remains
uncached. These are blocking write-through models; non-blocking MSHRs and
write-back hierarchy behavior remain future work. `CoherentMemory` separately
models private write-back caches and LR/SC/AMO coherence.

### CPU

- 32 integer registers; x0 always reads as zero and ignores writes.
- Decoder and functional single-step interpreter for an implemented RV64I integer subset plus RV64M integer multiply/divide operations.
- RV64M includes MUL/MULH/MULHSU/MULHU, DIV/DIVU, REM/REMU, and RV64 word variants. Defined divide-by-zero and signed-overflow cases are handled without invoking C++ undefined behavior.
- Includes 32-bit word arithmetic and word shift instructions.
- Loads and stores use the memory model above.
- EBREAK currently terminates the simple interpreter run loop.

The functional interpreter is not a pipeline. A separate five-stage,
single-issue in-order pipeline overlaps fetch, decode, execute, memory, and
writeback. It includes EX/MEM and MEM/WB forwarding, a load-use interlock,
branch/jump flushing, a two-bit bimodal predictor with a direct-mapped target
table, and cache-latency stalls. The predictor handles conditional branches and
indirect jumps; direct JAL targets are known during fetch.

Both execution engines implement the machine CSR subset: mstatus, misa, mie,
mtvec, mscratch, mepc, mcause, mtval, mip, cycle, and instret. The decoder
recognizes CSRRW/CSRRS/CSRRC and immediate variants, plus MRET and ECALL.
Machine and user privilege states are represented. Synchronous traps cover
illegal instructions, ECALL, instruction address/access faults, and load/store
address/access faults. The pipeline carries fetch faults until decode and
delivers data faults in MEM, flushing younger work while preserving older
writeback. The interpreter delivers the same implemented fault classes directly.
MSTATUS privilege state is restricted to the implemented U/M modes, and
mtvec supports direct and vectored target calculation.

EBREAK is intentionally a simulator stop instruction at this stage rather than
a delivered architectural breakpoint exception. The interrupt-entry state
transition helper exists, but external interrupt pending/enabled arbitration
and automatic interrupt delivery are not wired into the pipeline. The model
does not yet implement supervisor mode, virtual memory, PMP, atomics, floating
point, compressed instructions, or vector extensions. RV64M is now implemented in both the interpreter and five-stage pipeline; RV64A atomics, RV64F/D, RV64C, and RVV remain future work.

### Compressed instructions

A standalone RV64C decompressor translates the implemented compressed integer
encodings into their canonical 32-bit instruction forms and rejects reserved
encodings. The functional interpreter and five-stage pipeline examine the first halfword during fetch,
distinguishes 16-bit compressed instructions from 32-bit instructions, and
tracks the original instruction length through the pipeline. Sequential PC
updates and JAL/JALR link values use that length, and control-flow alignment
follows IALIGN=16. Trap entry and `mepc` writes preserve bit 1 so MRET can
resume at a halfword-aligned address. Unsupported 48-bit-and-longer instruction
prefixes are rejected instead of being misread as 32-bit instructions. Tests cover compressed arithmetic, loads/stores, jumps,
reserved encodings, halfword-aligned targets, and C.JALR link behavior.

This is not yet a complete RV64C implementation: some hint/reserved corner
cases and full architectural conformance coverage remain outstanding.

### Floating-point execution

The functional interpreter and five-stage pipeline each maintain a separate
32-entry, 64-bit floating-point register file. The implemented RV64F/D subset
includes FLW/FLD/FSW/FSD; binary32/binary64 add, subtract, multiply, divide,
minimum/maximum, sign injection, equality/ordering comparisons, FCLASS.S/D,
and FMV.X.W/X.D/W.X/D.X register transfers. Single-precision values use
RISC-V NaN boxing. The pipeline interlocks dependent
floating-point operations and stores until older FP results reach writeback.
The FPU helper canonicalizes NaN results and implements signed-zero behavior
for minimum/maximum. The CSR file exposes user-accessible `fflags`, `frm`, and
`fcsr`; arithmetic exception flags (NV, DZ, OF, UF, NX) accrue in the
interpreter, at pipeline writeback, and at OoO retirement so squashed operations
do not modify architectural flags. MISA advertises the implemented F and D
subsets.

This remains a partial F/D implementation. Execution currently uses RNE only; `frm` is readable/writable but dynamic
rounding modes are not yet applied. Integer conversions between 32/64-bit
signed/unsigned values and S/D formats, plus FCVT.S.D/FCVT.D.S, are implemented
with saturation and accrued NV/NX/OF/UF flags. Fused operations and the remaining
F/D instruction families are not implemented.

### Experimental out-of-order integer core

A separate `OoOCore` execution model provides configurable dispatch, issue,
and retirement widths; physical integer registers and register renaming;
reservation stations with operand wakeup; variable multiply/divide latency;
a reorder buffer; and in-order architectural retirement. Independent younger
operations may complete before older long-latency operations. The micro-op
interface includes integer arithmetic/logical operations, signed/unsigned DIV,
conditional branches, direct JAL, register-indirect JALR, load/store operations,
FENCE, and HALT.

Control flow uses a simple not-taken predictor. A younger branch cannot issue
while an older branch remains unresolved. Taken branches restore a rename-map
checkpoint and squash younger ROB, reservation-station, and executing entries
before fetching from the target micro-op index; if multiple branch resolutions
are observed together, the oldest branch has priority. Physical registers are
deferred from reuse while waiting reservation-station operands still reference
them.

The OoO core consumes an explicit micro-op program or a decoded RV64I/RV64M
integer subset, including LUI/AUIPC, immediate and register ALU operations,
word operations, conditional branches, JAL/JALR, loads, stores, and FENCE.
JAL/JALR link destinations are retained across branch recovery. RV64A LR.W,
LR.D, SC.W, SC.D, and the AMO.W/AMO.D operation family are also decoded.
Atomic instructions require the coherent-memory constructor and are serialized
at the ROB head; their memory effects occur only at retirement, so speculative
wrong-path atomics cannot update memory. This gives aq/rl stronger ordering
than requested, not a full RVWMO implementation.

Machine CSR operations (CSRRW/CSRRS/CSRRC and immediate variants), ECALL,
MRET, and illegal-instruction traps are integrated into the OoO retirement
path. System instructions serialize at the ROB head. CSR reads/writes and
destination results become visible only at retirement. ECALL and precise
execution faults update `mepc`, `mcause`, `mtval`, `mstatus`, and privilege via
the shared `CSRFile` trap-entry logic, then redirect to `mtvec`. MRET restores
the saved privilege and interrupt-enable state and redirects to `mepc`.
Faulting instructions and younger speculative work are discarded while older
retired effects remain committed. The OoO core also integrates the implemented RV64F/D subset: independent
32-entry FP architectural and physical register files, separate rename maps,
FP dependency wakeup, FLW/FLD/FSW/FSD, binary32/binary64 arithmetic, min/max,
sign injection, and comparisons. FP single-precision values retain NaN boxing;
comparisons write integer destinations. The frontend remains fixed-width: trap
vectors and `mepc` targets address 4-byte slots in the supplied instruction
vector. A vector outside the supplied program halts the model while retaining
trap state. FENCE.I is recognized as a serializing no-op because the model has
no instruction-cache state. Machine external/software/timer interrupts are
arbitrated from `mip` and `mie` and delivered at precise retirement boundaries;
external has priority over software, then timer. Younger speculative work is
squashed and `mepc` records the next unretired architectural PC. EBREAK remains
a simulator stop instruction. FCSR rounding-mode control, accrued exception flags, conversions, fused
operations, and independent functional-unit contention remain unimplemented.
The OoO frontend also accepts a halfword stream through `decode_rv64c`,
expands the implemented RV64C subset, tracks mixed 16/32-bit instruction
boundaries and PC+2 link values, and applies IALIGN=16 for compressed streams. It is an
experimental scheduler, not a complete OoO RV64 CPU.

### Multicore memory coherence

`CoherentMemory` provides a deterministic shared-memory interface for multiple simulated core IDs. Each core has a bounded private cache; loads create Exclusive or Shared copies, stores acquire Modified ownership and invalidate peer copies, interventions transfer the newest line, and dirty evictions/flushes write data back to backing memory. Statistics expose hits, misses, invalidations, interventions, line transfers, and writebacks. The model also exposes serialized LR/SC and AMO.W/AMO.D operations. Reservations are tracked per core at an aligned 8-byte granule and invalidated by stores overlapping that granule. `MulticoreSystem` runs functional interpreter cores against this substrate. `MulticorePipelineSystem` additionally runs one five-stage `PipelineCPU` per core, ticking cores in deterministic rotating order each global cycle and sharing coherent data memory; it supports instruction-level LR/SC/AMO through the pipeline. The model remains blocking and deterministic: it does not model truly simultaneous requests, a directory network, or network-on-chip timing, and is not a complete RVWMO concurrency simulator.

### GPU

- Configurable number of 32-lane warps at construction.
- Per-lane 32-entry 32-bit register files with immutable register zero.
- Warp-synchronous 32-bit integer ALU execution across active lanes.
- Per-warp program counters; each resident warp can issue independently once
  per simulation cycle.
- Structured per-lane conditional branches with explicit reconvergence points,
  a nested divergence stack, and lane-mask restoration.
- Instruction, warp-issue, active-lane-operation, and divergence counters;
  inactive lanes are masked.
- Per-lane 64-bit address registers, 32-bit loads/stores, 128-byte
  transaction coalescing, and configurable shared-memory bank/port conflicts.
- Optional cache-backed load/store execution through `memory::Cache` or a
  selected core of `memory::CacheHierarchy`. Per-warp L1/L2/backing-memory
  latency stalls only the accessing warp, while other resident warps remain
  eligible; L1/L2 hits/misses, backing reads/writes, and cache-stall cycles are
  reported separately from bank-conflict stalls.
- Initial operations: immediate move/add, add, subtract, multiply, bitwise logic,
  shifts, signed/unsigned less-than, load/store, NOP, and HALT.

This is an experimental SIMT execution foundation, not a complete GPU. It does
not yet implement predicated instruction variants, a full SIMT stack ABI,
non-blocking cache misses/MSHRs, a memory-controller queue, or compute-unit
occupancy timing. Bank conflicts are counted with a configurable bank/port model. The GPU
scheduler can convert each additional bank word conflict into a configurable
per-warp stall penalty (one cycle per conflict by default); stalled warps do
not issue while other resident warps remain eligible. Cache miss latency is
modeled as a blocking per-warp issue delay, not a full non-blocking MSHR or
out-of-order memory system.
Branches use explicit post-dominator/reconvergence instruction indices supplied
by the program author. Memory transactions are counted by unique 128-byte
sectors per warp instruction; this is a simple coalescing model, not a detailed
memory-controller or bank-conflict model.

### Benchmarks

An optional `rvlabs_bench` target runs fixed-size workloads through the
functional CPU interpreter, five-stage pipeline, and eight-warp SIMT engine.
It reports host elapsed time alongside simulated cycles and operation counts.
The benchmark is dependency-free and is built with
`RVLABS_BUILD_BENCHMARKS=ON`. Results are useful for regression tracking within
the same environment; they are not cross-machine hardware performance claims.

### Simulation

- Configurable non-zero clock frequency.
- Deterministic tick callbacks, invoked in registration order after the
  clock advances.
- Cycle count and basic statistics container.
- Deterministic in-memory `TraceRecorder` events with JSON Lines export.
- A small named-counter `Profiler` with stable, sorted snapshots.
- Pipeline retirement, memory access, cache-wait, trap, and control-redirect events, plus GPU warp-issue, bank-conflict, and cache-stall events, can be written to a caller-owned trace recorder.

The scheduler is a host-side coordination primitive; it does not by itself
make CPU or GPU execution cycle-accurate.

## Remaining advanced engineering targets

The following items are intentionally tracked separately from the existing
experimental foundations:

1. The OoO engine accepts decoded RV64I/RV64M integer operations, RV64A LR/SC
   and AMO.W/AMO.D through serialized coherent-memory retirement, machine CSR
   instructions, ECALL/MRET, precise synchronous traps, machine interrupt
   arbitration/delivery, FENCE.I, the implemented RV64F/D arithmetic/memory
   subset with separate FP renaming, and mixed-width RV64C fetch. Remaining
   gaps include dynamic rounding, fused operations, all reserved/hint
   legality, and full RVWMO.
2. An experimental LSQ now tracks loads/stores, forwards exact-width same-address
   stores to younger loads, blocks unresolved older stores and partial-overlap
   hazards conservatively, and commits stores in ROB order. It is not a complete
   RVWMO implementation; OoO atomics are serialized separately at ROB retirement.
3. The OoO core has rename checkpoints and wrong-path recovery for the supported
   conditional branch set. Stores are deferred until retirement so squashed
   paths cannot update memory. JAL/JALR and precise synchronous exception recovery
   are supported in the decoded OoO path; machine software/timer/external
   interrupts are sampled at precise retirement boundaries.
4. RV64A LR/SC and the full AMO.W/AMO.D operation family are decoded and executed
   by the functional interpreter and in-order pipeline through coherent memory.
   The model serializes atomics, so aq/rl receive stronger ordering than requested.
5. RV64F/D register files, loads/stores, arithmetic, min/max, sign injection, and
   comparisons are integrated into the functional interpreter and in-order pipeline.
   Conversions, non-RNE rounding modes, accrued exception flags, and remaining F/D
   instruction families remain outstanding; RV64C decompression and variable-length fetch are integrated in the functional interpreter, five-stage pipeline, and OoO front-end for the implemented compressed subset; remaining C encodings and corner cases remain.
6. Deterministic multicore execution now supports both functional interpreter
   cores and five-stage pipelined cores sharing coherent memory. Pipeline cores
   tick in rotating deterministic order and can execute LR/SC/AMOs. The model
   remains blocking and does not model simultaneous issue or full RVWMO.
7. GPU timing supports configurable shared-memory bank counts, bank ports,
   per-conflict penalties, round-robin warp issue width, and an optional
   single-level cache-backed memory path with per-warp miss-latency stalls.
   Multi-level cache hierarchies, queues, and compute-unit occupancy/resource models remain.
8. JSONL tracing, a named-counter profiler, CPU/GPU trace events, and dependency-
   free CPU/GPU microbenchmarks exist. Trace analysis/visualization and a broad
   representative benchmark suite remain.

## Planned implementation sequence

1. Expand decoder legality, CSR privilege corner cases, and architectural tests.
2. Extend floating-point dynamic rounding modes and fused operations (FCSR, accrued flags, integer conversions, and S/D format conversions are integrated).
3. Add non-blocking cache miss handling, memory ordering, and more complete
   coherence transactions across CPU and GPU hierarchies.
4. Expand GPU timing with cache hierarchy, memory queues, and compute-unit occupancy.
5. Add profiling, trace analysis/visualization, and representative benchmark workloads.

## Timing-model rule

Never infer cycle accuracy from a global clock or from incrementing a cycle
counter once per host operation. Every modeled component must define its
latency, issue/acceptance conditions, resource conflicts, and state transition
ordering. Tests should assert both architectural results and expected cycle
traces.
