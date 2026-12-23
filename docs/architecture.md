# Architecture and implementation boundaries

RISC-V Labs separates architectural behavior from microarchitectural timing.
A functional simulator answers *what state changes* when an instruction
executes. A cycle-accurate model additionally answers *when* those changes
become visible and how resources contend.

The current code is an experimental functional and timing-model foundation. Some
subsystems model explicit pipeline, cache, queue, and warp timing; the project is
not yet a cycle-accurate model of a complete processor or GPU.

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
cache is integrated as an optional CPU data cache. The five-stage pipeline
freezes younger stages for the remaining modeled hit/miss latency and resumes
with the completed memory operation. Instruction fetch remains uncached. A separate `CacheHierarchy` composes per-core private L1 caches with a shared L2,
models each level's configured access latency, writes through to backing memory,
and invalidates peer L1 copies after writes. It is a timing/cache-capacity model;
it is not the same protocol as the MESI-like `CoherentMemory` substrate below,
and the two are not yet one unified coherence hierarchy.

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

EBREAK is intentionally a simulator stop instruction rather than a delivered
architectural breakpoint exception. CSR state includes machine software, timer,
and external interrupt pending/enabled bits with priority selection. The
functional interpreter samples enabled machine interrupts at instruction
boundaries, records the interrupted PC in `mepc`, enters the configured direct
or vectored trap target, and resumes through MRET. The five-stage in-order
pipeline now delivers asynchronous machine interrupts precisely: it stops
fetching, drains older instructions (including variable-latency memory
operations), records the next architectural PC in `mepc`, and redirects to the
configured handler. MRET resumes execution at the saved PC. Supervisor mode, virtual memory,
and PMP are not implemented. The interpreter and five-stage pipeline include
RV64A LR/SC and AMO.W/AMO.D through serialized coherent-memory operations, a
partial RV64F/D subset with accrued FCSR flags, and an implemented RV64C integer
subset with variable-length fetch. The functional interpreter integrates a bounded RVV integer subset through a
128-bit vector register file (ELEN=64). Supported vtypes include SEW=8/16/32/64,
LMUL=m1/m2/m4/m8, and legal fractional LMUL configurations. The implemented
instruction families include vector configuration and CSRs, selected VV/VX/VI
integer arithmetic and comparisons, reductions, mask Boolean and prefix
operations, population/first, iota/index generation, gather/slide/compress
permutations, unit-stride and strided memory operations, ordered and unordered
indexed memory operations, fault-only-first loads, packed mask transfers, and
whole-register spill/fill. Restartable vector memory operations preserve
completed elements and update `vstart` when an access faults.

The five-stage pipeline now carries its own RVV state and executes this
bounded integer subset in its normal stages: integer arithmetic and comparisons,
reductions, mask/prefix operations, population/first, iota/index generation,
gather/slide/compress permutations, vector CSRs, and the memory families listed
above. Vector memory accesses run through the pipeline MEM stage and attached
data-cache/coherence interface; restartable element faults retain the unit's
`vstart` state.

The experimental OoO core now decodes and executes the same bounded RVV integer
instruction subset, including vector configuration/CSRs and vector memory
families. Because its vector register file is not physically renamed, an RVV
instruction is dispatched only when the ROB is empty, issues at the ROB head,
and blocks younger dispatch until it retires. Vector CSR accesses use the same
serialization boundary. This deliberately conservative integration preserves
precise traps, restartable `vstart`, and ordering around vector memory side
effects; it does not claim speculative or parallel vector issue. OoO vector
memory uses the attached backing/coherent-memory interface directly rather than
a vector-aware LSQ or a fully timed cache hierarchy.

This is not full RVV 1.0: vector floating point, widening/narrowing and
saturating/fixed-point arithmetic, segmented memory operations, complete
permutation and arithmetic coverage, configurable VLEN/ELEN, and comprehensive
architectural conformance remain outstanding.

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
minimum/maximum, sign injection, and equality/ordering comparisons. Single-
precision values use RISC-V NaN boxing. The pipeline interlocks dependent
floating-point operations and stores until older FP results reach writeback.
The FPU helper canonicalizes NaN results and implements signed-zero behavior
for minimum/maximum.

This is a deliberately partial F/D implementation. Implemented operations
include arithmetic, comparisons, sign injection, min/max, classification, bit
moves, integer conversions, S/D format conversions, square root, and all four
fused multiply-add/subtract sign variants. Static rounding modes RNE, RTZ, RDN,
RUP, and RMM are supported; dynamic `rm=111` resolves through FRM in the
interpreter, five-stage pipeline, and supported OoO paths. IEEE exception flags
are accrued into FCSR/FFLAGS at architectural retirement in all three CPU
engines. Remaining F/D instructions and full corner-case conformance are still
outstanding.

### Experimental out-of-order integer core

### Experimental out-of-order integer core

A separate `OoOCore` execution model provides configurable dispatch, issue,
and retirement widths. It can be clocked as a component by the shared simulation
scheduler for deterministic co-simulation with in-order and multicore pipelines; physical integer registers and register renaming;
reservation stations with operand wakeup; variable multiply/divide latency;
a reorder buffer; and in-order architectural retirement. Independent younger
operations may complete before older long-latency operations. The micro-op
interface includes integer arithmetic/logical operations, signed/unsigned DIV,
conditional branches, direct JAL, register-indirect JALR, load/store operations,
FENCE, atomics, partial binary32/binary64 arithmetic, CSR operations, ECALL,
MRET, and HALT.

Control flow uses a simple not-taken predictor. A younger branch cannot issue
while an older branch remains unresolved. Taken branches restore a rename-map
checkpoint and squash younger ROB, reservation-station, and executing entries
before fetching from the target micro-op index; if multiple branch resolutions
are observed together, the oldest branch has priority. Physical
registers are deferred from reuse while waiting reservation-station operands
still reference them.

The OoO core consumes an explicit micro-op program or a decoded RV64 instruction
subset, including supported CSR operations, ECALL/MRET trap transitions,
partial F/D arithmetic, FCLASS/FMV, FCVT conversions, and precise accrued flags, and RV64A operations when
attached to coherent memory. Loads and retired stores use the attached
`CoherentMemory` interface rather than bypassing it through flat backing memory.
JAL/JALR link destinations are retained across branch recovery. It does not yet
connect to `PipelineCPU`; full ISA coverage, comprehensive precise exception
recovery, asynchronous interrupt delivery, independent functional-unit
contention, and complete RVWMO behavior remain outstanding. It is an
experimental OoO engine, not a complete OoO RV64 CPU.

### Multicore memory coherence

`CoherentMemory` provides a deterministic shared-memory interface for multiple simulated core IDs. Each core has a bounded private cache; loads create Exclusive or Shared copies, stores acquire Modified ownership and invalidate peer copies, interventions transfer the newest line, and dirty evictions/flushes write data back to backing memory. Statistics expose hits, misses, invalidations, interventions, line transfers, and writebacks. The model exposes serialized LR/SC and the AMO.W/AMO.D operation family. Reservations are tracked per core at an aligned 8-byte granule and invalidated by stores overlapping that granule. The functional multicore executor schedules interpreter cores in deterministic round-robin order over this interface. The OoO core can also attach to the same coherent-memory model.

A separate `MulticorePipelineSystem` advances multiple five-stage in-order cores once per global tick. Each core uses a private L1 in a shared L1/L2 `CacheHierarchy`, so data-access latency stalls that core while other cores continue to advance. This provides deterministic lockstep pipeline scheduling and cross-core store/load visibility; it is not a simultaneous-request interconnect, a full cache-coherence protocol combined with the MESI model, a complete RVWMO implementation, or a network-on-chip timing model.

### GPU

The simulator contains a standalone experimental SIMT GPU with configurable
32-lane warps and compute units. Each lane has a 32-entry 32-bit scalar register
file, a 32-entry 128-bit vector register file (four 32-bit elements per vector),
and 64-bit address registers. Register zero is immutable in both register
files.

The implemented instruction subset includes scalar immediate and integer ALU
operations, four-element vector add/subtract/multiply, bitwise operations and
shifts, scalar and vector global-memory loads/stores, scalar and vector
per-compute-unit shared-memory loads/stores, conditional branches, jumps, NOP,
and HALT. Per-warp program counters support nested structured divergence and
reconvergence using explicit post-dominator instruction indices supplied by
the program author.

Each compute unit owns a private scratchpad allocated for a kernel run. Warps
are assigned to compute units and admitted in waves. The resident-warp limit is
constrained by the configured maximum, the scalar register-file capacity, and
the configured shared-memory allocation per warp. Compute-unit count,
register-file size, shared-memory capacity, and per-warp shared-memory use are
configurable. Shared-memory state is not shared between compute units.

Global accesses use the backing `memory::Memory` supplied to `GPU::run`.
An optional configurable write-through global cache can be enabled. A finite
global-memory request queue models request capacity and per-cycle issue
bandwidth; a full queue applies backpressure to issuing warps. Requests remain
outstanding for the modeled cache/global-memory latency plus bank-conflict
penalties. Global requests are counted per warp memory instruction, while
coalesced memory transactions are counted separately as unique 128-byte
sectors. This is a compact request/latency model, not a detailed DRAM
controller or sector-level interconnect.

The configurable bank model supports a bank count, ports per bank, and a
per-conflict stall penalty. The round-robin warp scheduler supports a global
warp issue width. Statistics include scalar/vector lane operations, global
and shared transactions, bank conflicts, cache hits/misses/evictions, memory
queue stalls and depth, request issue/completion, resident-warp cycles,
active compute-unit cycles, and maximum resident warps. Trace events include
warp issue, bank conflict, and global-memory request/completion.

This completes the current experimental SIMT architecture milestone, not a
general-purpose commercial GPU. The model still omits predicated instruction
variants, warp barriers and atomics, a full SIMT stack ABI, multi-level GPU
cache hierarchies, a detailed memory controller/interconnect, texture or
graphics pipelines, and a CUDA-like runtime. Its timing is deterministic and
configurable, but not a cycle-accurate model of a specific physical GPU.

### Benchmarks

An optional `rvlabs_bench` target runs fixed-size workloads through the
functional CPU interpreter, five-stage pipeline, experimental OoO core, and
eight-warp SIMT engine.
It reports host elapsed time alongside simulated cycles and operation counts.
The benchmark is dependency-free and is built with
`RVLABS_BUILD_BENCHMARKS=ON`. Results are useful for regression tracking within
the same environment; they are not cross-machine hardware performance claims.

### Simulation

- Configurable non-zero clock frequency.
- Deterministic tick callbacks, invoked in registration order after the
  clock advances.
- Cycle count and basic statistics container.
- Deterministic in-memory `TraceRecorder` events with JSON Lines and Chrome Trace
Event export, including instant events and duration-based complete events. The
repository includes an offline browser-based timeline viewer at
`tools/trace_viewer.html`.
- A small named-counter `Profiler` with stable, sorted snapshots.
- Pipeline retirement, memory access, cache-wait, trap, and control-redirect events, plus GPU warp-issue and bank-conflict events, can be written to a caller-owned trace recorder.

The scheduler is a host-side coordination primitive; it does not by itself
make CPU or GPU execution cycle-accurate.

## Remaining advanced engineering targets

1. **ISA completeness and conformance:** RV64C corner cases and broader RV64F/D
   coverage remain. RVV is now integrated as a bounded integer subset in the
   functional interpreter, five-stage pipeline, and serialized OoO ROB-head
   path; vector floating point,
   widening/narrowing, saturating/fixed-point arithmetic, segmented memory,
   broader instruction coverage, and full conformance remain outstanding.
2. **OoO completeness:** The OoO engine is a separate experimental execution
   model, not integrated into `PipelineCPU`. Full ISA coverage, comprehensive
   precise exception/interrupt recovery, independent functional-unit contention,
   vector register renaming/parallel issue, and complete RVWMO behavior remain.
   The bounded RVV integer subset is supported through a serialized ROB-head
   execution path.
3. **Multicore consistency and memory hierarchy:** The deterministic multicore
   models do not implement full RVWMO. The private-L1/shared-L2 timing hierarchy
   and MESI-like coherent-memory substrate are separate models rather than one
   unified hierarchy with a fully timed interconnect.
4. **GPU architecture:** The current SIMT milestone has deterministic warp
   scheduling, shared scratchpads, occupancy limits, cache support, bank
   conflicts, and queued global-memory requests. Warp barriers/atomics,
   predication, multi-level GPU caches, and detailed DRAM/interconnect behavior
   remain.
5. **Timing fidelity:** The simulator does not model every pipeline resource,
   functional-unit initiation interval, cache/coherence message, or memory
   controller. Cycle accuracy must be claimed per component only where latency,
   contention, backpressure, and transition ordering are explicitly modeled.
6. **Validation and tooling:** Add broader ISA differential/conformance tests,
   sanitizer/static-analysis coverage, cross-platform CI completion, and
   representative benchmark workloads. Keep installed-SDK consumer tests and
   generated packages in the release gate.

## Planned implementation sequence

1. Complete and differentially validate the implemented RV64C, RV64F/D, and RVV
   subsets; add missing instruction families only with directed architectural
   tests across every execution engine that claims support.
2. Expand OoO execution toward full RV64I/M/A/F/D coverage, precise exceptions,
   atomic ordering, stronger LSQ/RVWMO tests, and vector register renaming/parallel issue; the bounded RVV integer subset
   already runs through a serialized ROB-head path. Keep the supported ISA
   boundary explicit until each extension is verified.
3. Unify cache capacity, latency, and coherence semantics, then add timed
   multicore arbitration and memory-consistency litmus tests.
4. Extend GPU synchronization, atomics, predication, and multi-level memory
   hierarchy while preserving deterministic queue and warp timing tests.
5. Expand trace analysis, sanitizer/static-analysis coverage, and representative
   benchmark workloads; require a complete CI matrix and installed-package
   consumer test before publishing a new release.

## Timing-model rule

Never infer cycle accuracy from a global clock or from incrementing a cycle
counter once per host operation. Every modeled component must define its
latency, issue/acceptance conditions, resource conflicts, and state transition
ordering. Tests should assert both architectural results and expected cycle
traces.
