# PBarrier

PBarrier lets selected Ascend950 (dav-c310) cube cores or vector sub-blocks
publish data in Global Memory (GM) to selected consumers, including consumers
of the same core type. Each barrier is a monotonic signed i32 arrival count.
Waiters can join at any time and choose their own threshold.

| Operation | Behavior |
|---|---|
| `create_pbarriers` (HIVM) | Views caller-owned byte storage as an array of counters. Allocation and initialization belong to the host. |
| `pbarrier_arrive` | Publishes prior GM writes by this execution context, increments one counter and returns after the increment completes. |
| `pbarrier_wait` | Polls until the count is at least the threshold, then acquires the published data. |
| `pbarrier_try_wait` | Reads the count once. On success it performs the same acquire as wait. A false result gives no ordering guarantee for payload reads. |

Each execution of `arrive` counts once. In a mixed kernel, two AIV sub-blocks
that both execute it contribute two arrivals. A wait leaves the count unchanged.

## Storage and launch contract

Create the counters before launching the kernel. Give each independent launch
its own array, and keep it alive until all users finish. The TLA host factory initializes all counters to zero. For HIVM, zero the
caller-owned workspace before its first use.
A dynamic index must stay within the logical array. Thresholds must be in
`[1, 2147483647]` and the total number of arrivals must fit in signed i32.
The caller enforces these bounds for runtime values.

The current A5 default spaces counters 128 bytes apart for performance. On Ascend950PR_9579 it reduced
kernel time by 9–10.5% versus 64 bytes for 14 concurrent AIV producer/consumer
pairs polling independent counters. The producer-only test showed no consistent
advantage. The examples repository includes a stride and polling sweep in
`triton_pbarrier/pbarrier_tuning`, with separate measurements for independent
arrivals, one-way waits, round trips and a shared counter. The preferred
spacing and polling delay depend on which pattern the kernel uses.

Both the scalar atomic increment (`RED.ADD.s32`) and the polling
load (`LD_DEV.b32`) bypass the private 64-byte scalar DCache. The counter
needs no per-probe DCCI. Keep ordinary cached stores out of DCache lines
containing live counters. Writing back a dirty copy of such a line can
overwrite an atomic update.

A blocking waiter occupies its execution context. The schedule must allow all
producers needed by that waiter to run, including producers on either side of
a cube/vector dependency. A persistent grid with known placement can ensure
co-residency. A count of physical cores alone gives no scheduling guarantee.
Cycles of blocking waits can deadlock even when all participants are resident.

A threshold counts arrivals from **any** producer. For example, if two producers
each publish once per iteration, one fast producer can reach count two before
the other producer has published its first result. Use a counter per iteration
when phases overlap and consumers need every producer's result for a specific
phase. Cumulative thresholds work for ordered phases or interchangeable arrivals.
Protect payload reuse separately until all consumers have finished reading it.

## TLA

On the host, request the number of logical barriers. The default count is one.
The compiler selects the counter layout for the NPU. The returned PyTorch
tensor owns the backing allocation and exposes one i32 value per barrier.

```python
bars = tla.sync.create_pbarriers(n)
kernel[(grid,)](bars, ...)
counts = bars.cpu().tolist()
```

Pass this tensor directly. Within the kernel, index it through the barrier
operations. The following lines show the two sides of a handoff.

```python
# Producer, after writing its part of the payload
tla.sync.pbarrier_arrive(bars, group)

# Consumer, before reading that payload
tla.sync.pbarrier_wait(bars, group, required)
```

Use `tla.sync.pbarrier_try_wait(bars, group, required)` for a scalar
`int1` readiness result. A unit-step slice such as `bars[1:]` on
the host can also be passed to a kernel. Copies and stepped slices can
change the physical layout. Pass the allocated tensor or a unit-step slice.

## HIVM

```mlir
func.func @handoff(%storage: memref<?xi8>, %n: index, %i: index,
                   %required: i32) -> i1 {
  %bars = hivm.hir.create_pbarriers from %storage, %n
      : from memref<?xi8> to memref<?xi32, strided<[32]>>
  hivm.hir.pbarrier_arrive %bars[%i] : memref<?xi32, strided<[32]>>
  %ready = hivm.hir.pbarrier_try_wait %bars[%i], threshold = 1
      : memref<?xi32, strided<[32]>> -> i1
  hivm.hir.pbarrier_wait %bars[%i], threshold = %required
      : memref<?xi32, strided<[32]>>
  return %ready : i1
}
```

The HIVM operation views a contiguous, rank-one i8 workspace from offset zero.
Provide at least `4 * stride * n` bytes. A static result extent must equal `n`.
The synchronization operations also accept an existing rank-one GM memref
with i32 elements and a static stride of 32 (default) or 16 (legacy) elements. The descriptor
offset selects the start of the array. A5 lowering implements the factory with memref
views and the other three operations with C-interface device calls.

## Memory ordering on A5

Before the scalar increment, the device template waits for MTE3 → S and, on
cube, FIX → S using set/wait flag pairs with library event ID 7. Explicitly
scheduled kernels must leave that event available on those pipe pairs across
an arrival. A DDR data barrier precedes the scalar atomic add and another
completes it. This orders earlier GM writes on those paths. Dependencies
inside the producer, such as filling a UB tile before MTE3 reads it, still
belong to the kernel.

The consumer polls with `ld_dev`, which bypasses the scalar data cache, and
executes a 24-NOP backoff after each failed blocking probe. A failed
`try_wait` returns immediately. After success, a whole-cache DCCI
and DDR data barrier refresh the consumer's scalar view of payload addresses.
This acquire protects payload previously cached by the consumer. A producer
that publishes payload through dirty scalar DCache lines must clean those lines
before arrival. The consumer performs cache maintenance once per successful
wait or probe. Consumers must reload any payload previously copied into UB or L1.

The reference cube/FIXPIPE experiments on Ascend950PR illustrate the two
consumer requirements independently. Replacing the uncached counter read
with a volatile read hit the spin cap in five of five runs. Omitting the
acquire with previously cached payload returned stale data in five of five
runs. The same experiments did not distinguish the producer fence variants.
Their results do not establish a latency advantage for the current release sequence.

## Validation

In AscendNPU-IR, the `pbarrier` lit tests cover the assembly syntax,
diagnostics, workspace lowering, library calls and target restrictions.
In triton-ascend, `third_party/ascend/unittest/tla_ut/sync/pbarrier.py`
checks frontend IR and runs cube and vector kernels on device.

With the matching Release Triton wheel installed in the test interpreter,
the examples repository runs these checks plus the FFN, MoE and MLA kernels:

```bash
ASCENDNPU_IR_BUILD_DIR="$HOME/bisheng/AscendNPU-IR/build-rls" \
  "$HOME/bisheng/pbarrier_examples/triton_pbarrier/run_tla_examples.sh"
```
