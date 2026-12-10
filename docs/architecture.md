# Architecture notes

This directory records architectural decisions and simulator behavior.

## Current implementation boundary

The first infrastructure milestone provides:

- A C++23 build with a reusable static core library.
- Public headers for common types, CPU, GPU, memory, and simulation.
- Little-endian byte-addressable memory with bounds checks.
- A basic deterministic clock and callback scheduler.
- Initial warp/lane bookkeeping.
- A smoke test and cross-platform packaging workflow.

The RV64I decoder and instruction execution pipeline are not implemented yet.
The current CPU decoder intentionally returns an invalid instruction until the
instruction decoding milestone is completed. The GPU model is likewise a
structural starting point, not a complete graphics or compute implementation.

## Timing model policy

A cycle counter alone does not make a simulator cycle-accurate. Components
must eventually expose explicit latency, initiation interval, resource
occupancy, arbitration, and backpressure behavior. Tests will validate those
timing contracts as the models are implemented.
