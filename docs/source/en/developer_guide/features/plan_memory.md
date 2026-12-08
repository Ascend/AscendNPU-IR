# Memory Management

This document introduces the **PlanMemoryPass** transformation in HIVM, including its hardware background, algorithm principles, interface description, and usage constraints.

## Hardware Background

The on-chip memory of Ascend hardware uses the Buffer mechanism, which mainly involves the storage units used by the Cube (matrix) compute unit and the Vector compute unit. The software needs to explicitly control memory addresses and ensure the alignment of operation addresses.

Taking Atlas A2 training products/Atlas A2 inference products as an example, the hardware architecture diagram is as follows:
![image](../../../images/developer_guide/HardwareStructure_zh.png)

The alignment requirements and functions of each type of Buffer are as follows:

| Buffer | Alignment Requirement | Function |
|-----|-----|-----|
| Unified Buffer (UB) | 32-byte alignment | General-purpose cache space, mainly used for vector and scalar operations |
| L1 Buffer | 32-byte alignment | Scratchpad for data used by convolution, such as feature maps |
| L0A Buffer | 512-byte alignment | Scratchpad for the left matrix (feature map) of matrix operations |
| L0B Buffer | 512-byte alignment | Scratchpad for the right matrix (weight) of matrix operations |
| L0C Buffer | 512-byte alignment | Scratchpad for intermediate results and output matrices of matrix operations |
| BT Buffer | 64-byte alignment | BiasTable Buffer, stores the bias used in matrix operations |
| FP Buffer | 64-byte alignment | Fixpipe Buffer, stores quantization parameters, ReLU parameters, etc. |

## Algorithm Principles

### Software Background

For Ascend on-chip memory, the Buffer of `memref.alloc` in the input IR contains only the variable name and the required memory space size, without address information. Therefore, the AscendNPU IR memory management module (PlanMemory) needs to allocate appropriate memory addresses based on the lifetime intervals of Buffers, so as to avoid memory overwrites during computation that would cause precision issues.

In order to allocate all Buffers within the limited memory space, PlanMemory performs memory reuse based on IR semantics and hardware constraints. Meanwhile, to avoid unnecessary data dependencies affecting performance, PlanMemory provides a multi-level memory allocation algorithm that improves memory utilization while preserving performance as much as possible.

On-chip memory allocation covers the storage resources corresponding to the Cube and Vector computation units (including UB, L1, L0C, and so on):

- Cube unit related storage: L0A stores the left matrix and L0B stores the right matrix, both of which are moved in from the L1 Buffer; L0C stores the results and intermediate results of matrix multiplication. Memory allocation is mainly performed in the L1 and L0C spaces.
- Vector unit related storage: UB (Unified Buffer) stores the inputs and outputs of vector computation. Memory allocation needs to allocate memory for each Buffer in the UB space.

In addition to on-chip memory, PlanMemory also allocates a small amount of Workspace memory (`memref_ext.alloc_workspace`), which is mainly used in CV scenarios. If the Cube computation result needs to be further processed by the Vector unit, the Cube computation result must first be moved out of L0C, temporarily stored in the Workspace space, and then moved into UB for Vector computation. The off-chip space is applied for and managed by the framework Runtime, so the operator needs to report the required Workspace space size.

### Related Terminology

- **BufferLife**: The lifetime interval of a buffer, referring to the execution interval from the first write (generation point, gen) to the last read (destruction point, kill) of a single buffer. If the lifetime intervals of two buffers do not overlap, they can share the same memory. PlanMemory computes the address offset of each `alloc` buffer based on its lifetime interval to implement memory sharing among non-overlapping buffers.
- **Alias**: When two pieces of data essentially originate from the same data, they are in an alias relationship, for example, the data before and after executing `subview`.
- **Inplace reuse**: The output of an op can be written to the storage location of its input (overwrite), thereby reducing one alloc. For example, `vcast` converting from `f16` to `i16` (equal width) can reuse the input buffer for its output. PlanMemory identifies such ops and assigns the output the same address offset as the input (or a rule that satisfies the hardware inplace constraint).
- **Address offset / pointer_cast**: After memory allocation, an independent `alloc` is no longer generated; instead, `hivm.hir.pointer_cast(offset)` is generated, where `offset` is the byte offset of the buffer in the corresponding memory space.

### Core Process Overview

Source file path: `bishengir/lib/Dialect/HIVM/Transforms/PlanMemory/PlanMemory.cpp`

The main process includes:

1. Lifetime interval analysis: performs gen and kill analysis on each **Buffer** in the IR;
2. Memory allocation: allocates memory addresses for each **Buffer** based on the lifetime interval analysis above;
3. OP transformation: replaces the original `alloc` with `hivm.hir.pointer_cast(offset)`, and writes the allocated memory start address back to the corresponding **Buffer**.

#### Lifetime Interval Analysis

The main execution flow of lifetime interval analysis is as follows:

1. Analyze the liveness of each node using the community `Liveness` class.
2. Traverse the IR (including `scf.for`, `scf.if`, and `scf.while`) to collect the gen (generated Buffer) and kill (last-read Buffer) information of each op, which is used to compute the live range of each Buffer.
3. Compute the lifetime of each Buffer based on gen and kill, that is, the interval from the first write to the last read. If the lifetimes of two Buffers do not overlap, they can share memory.
4. Based on the Alias relationship, identify Buffers that can perform inplace reuse and assign them the same memory start address.

#### Memory Allocation Modes

Memory allocation includes two modes: sequential allocation and reusable allocation. When the total memory footprint of all Buffers can be accommodated within the corresponding Memory Scope (memory space, such as UB and L1), simple sequential allocation is sufficient. When the total footprint exceeds the size of the corresponding memory space, an algorithm is required to analyze Buffers whose memory can be reused, so as to complete memory reuse while ensuring no memory conflicts and no impact on computation precision.

Reusable allocation includes two types: Inplace reuse and multi-level allocation reuse.

**Inplace Reuse**:

Inplace reuse can be performed when all of the following conditions are met:

- They belong to the same Memory Scope, for example, both in the UB space.
- The dependency relationship is satisfied: for example, in the `A = B + C` scenario, the kill node of A is the gen node of C.
- The hardware-level constraint requirements are met.

**Multi-Level Allocation Reuse**:

The multi-level allocation strategy tries Level 3, Level 2, Level 1, and Level 0 in descending order of priority. For the current Buffer, PlanMemory tries each level starting from the currently specified level. Only after all available levels fail does it roll back the affected historical allocations and lower the starting level for the retry. After the allocation position catches up with the point where the rollback started, subsequent Buffers resume trying from the highest level. Each level uses a different conflict constraint; the levels do not simply remove the same constraints one by one.

During allocation, PlanMemory first checks whether all Buffers can be placed sequentially in the current Memory Scope without reuse. If the space is insufficient, it performs a fixed-level Level 3 allocation for all Buffers. If the result still exceeds the hardware capacity, PlanMemory enters the multi-level mixed allocation flow, where different Buffers can fall back to different levels according to the allocation result.

| Allocation Level | Core Constraint | Performance and Memory Trade-off |
|-----|-----|-----|
| Level 3 | Buffers with DMA or Scalar pipeline conflicts do not reuse memory | Preferentially avoids identified hardware pipeline conflicts |
| Level 2 | Buffers in the same parent loop do not reuse memory; Buffers from different parent loops are preferentially reused | Protects intra-loop pipelining and minimizes PIPE stalls caused by same-loop DMA reuse |
| Level 1 | When a Single Buffer reuses a Multi-buffer, addresses are also allocated for the associated buffers | Protects Multi-buffer parallelism but may increase memory usage |
| Level 0 | Reuse is determined only by lifetimes and inplace legality | Provides the strongest reuse capability but may introduce pipeline stalls |

- **Level 3: Pipeline conflict avoidance strategy**

  Ascend hardware adopts a multi-pipeline-unit architecture, and parallelizing PIPE is the key. Memory reuse across different pipelines introduces additional data dependencies, causing pipeline conflicts and reducing pipeline execution efficiency.

  Level 3 uses `BufferPipeConflict` to check whether the Buffer being allocated has a pipeline conflict with Buffers that already occupy the same address range. Buffers involving DMA pipelines such as MTE2, MTE3, or FIX do not reuse memory with conflicting Buffers; a Scalar Buffer also does not reuse memory with a non-Scalar Buffer. Buffers without these conflicts can still reuse memory. For example, a Buffer used by ordinary Vector instructions can preferentially reuse memory with another Vector Buffer. This check is not limited to the same loop and therefore also protects parallelism between different pipelined loops.

  Example:

  ```text
  Shared A [A0, A1]
  Shared B [B]
  Shared C [C]
  Shared D [D0, D1]
  Loop i:
    // sync
    op1(A0, A1) // DMA OP, Double Buffer
    op2(B)      // Vector OP
    op3(C)      // Vector OP
    op4(D0, D1) // DMA OP, Double Buffer
  ```

  With Double Buffer enabled, A and D are associated with DMA PIPE and are allocated two buffers each. When shared memory resources are limited, reusing memory between C and A introduces an additional dependency between `op1` (DMA PIPE) and `op3` (Vector PIPE), preventing `MTE_PIPE` and `V_PIPE` from computing in parallel and degrading pipeline performance.

  With the Level 3 memory allocation strategy, C reuses memory with B. Both are used by Vector instructions, and `V_PIPE` already executes them serially, so reuse between these Vector Buffers does not impose an additional impact on pipeline efficiency.

  Pipeline effect comparison of the Level 3 strategy:
  ![Level 3 pipeline conflict avoidance strategy](../../../images/developer_guide/plan_memory_level3.png)

    - Advantage: Reuse within the same pipeline does not introduce additional dependencies between PIPEs, resulting in better overall operator performance.
    - Disadvantage: The reuse space of DMA- or Scalar-related Buffers is restricted, so the probability of successful memory reuse is relatively lower.

- **Level 2: Preferential reuse across different loops**

  Level 3 determines conflicts according to the hardware pipelines that use the Buffers. Even when two Buffers are in different loops, it rejects their reuse if that reuse may introduce a DMA or Scalar pipeline conflict. When memory is insufficient, Level 2 relaxes the cross-loop pipeline constraint while retaining protection for pipelining within a loop.

  Level 2 uses `GetBufferParentLoop` to obtain the parent loop of each Buffer. If the Buffer being allocated and a Buffer already occupying the same address range belong to the same parent loop, they are not allowed to reuse memory. If they belong to different parent loops and their lifetimes do not overlap, reuse is allowed. Therefore, when both same-loop and cross-loop reuse opportunities exist, the same-loop candidates are filtered out and Buffers from different loops are reused first. Here, "different-loop" or "long-distance" reuse describes the control-flow relationship between the parent loops, rather than the physical distance between memory addresses.

  Reusing DMA Buffers within the same `for` loop, such as MTE3 reusing MTE2, can introduce dependencies between loop iterations and still cause a DMA PIPE stall. Preferential reuse between different loops reduces such same-loop dependencies and minimizes the number of PIPE stalls.

  **Scenario 1: Sequential loops**

  ```text
  Shared A [A0, A1]
  Shared B [B]
  Shared C [C0, C1]
  Shared D [D]
  Shared E [E0, E1]
  Loop1 i:
    op1(A0, A1) // DMA OP, Double Buffer
    op2(B)      // Vector OP
    op3(C0, C1) // DMA OP, Double Buffer

  Loop2 i:
    op4(D)      // Vector OP
    op5(E0, E1) // DMA OP, Double Buffer
  ```

  A and C belong to `Loop1`, while E belongs to `Loop2`. Even if C can reuse A according to their lifetimes, Level 2 filters out this same-loop candidate. C and E are assigned the same memory region first because they are in different loops, reducing the risk of a DMA PIPE stall within `Loop1`.

  **Scenario 2: Nested loops**

  ```text
  Shared A [A0, A1]
  Shared B [B]
  Shared C [C0, C1]
  Shared D [D]
  Shared E [E0, E1]
  Outer Loop i:
    op1(A0, A1) // DMA OP, Double Buffer
    op2(B)      // Vector OP
    Inner Loop j:
      op3(C0, C1) // DMA OP, Double Buffer
      op4(D)      // Vector OP
      op5(E0, E1) // DMA OP, Double Buffer
  ```

  C and E both belong to the inner loop, while A belongs to the outer loop. When planning reuse for E, Level 2 rejects C as a same-parent-loop candidate and preferentially lets E reuse A's memory. This also applies to nested loops: reuse is determined by whether the direct parent loops are the same, rather than by textual proximity in the IR.

    - Advantage: Preferentially reuses Buffers from different loops, protects iteration pipelining within the same loop, and reduces PIPE stalls caused by same-loop DMA reuse.
    - Disadvantage: Buffers in the same loop cannot reuse memory even when no actual pipeline conflict exists, while cross-loop reuse may relax the global pipeline-conflict protection provided by Level 3.

- **Level 1: Multi-buffer protection strategy**

  Multi-buffering reduces pipeline stalls by rotating through multiple slots to overlap data loading and computation. In complex scenarios where memory resources are tight, if a Single Buffer reuses only one slot of a Multi-buffer, that slot must wait for the Single Buffer to be released before it can be reused. As a result, the Multi-buffer cannot run in parallel as intended, and operator performance degrades.

  Level 1 requires both sides of the reuse to belong to the same parent loop. When a Single Buffer reuses the first slot of a Multi-buffer, PlanMemory also plans associated addresses corresponding to the remaining slots for that Single Buffer. When a Multi-buffer reuses another Multi-buffer, the historical allocation must contain enough associated slots. Double Buffer is the special case where the number of Multi-buffer slots is two.

  Example:

  ```text
  Shared A [A0, A1]
  Shared B [B]
  Shared C [C]
  Shared D [D0, D1]
  Loop i:
    // sync
    op1(A0, A1) // DMA OP, Double Buffer
    op2(B)      // Vector OP
    op3(C)      // Vector OP
    op4(D0, D1) // DMA OP, Double Buffer
  ```

  With Double Buffer enabled, the memory involved in A/D as DMA PIPE is allocated two buffer spaces each. When shared memory resources are limited, if C's Single Buffer aliases one of A's buffers, `op1` must wait for `op3` to release the C(A0) memory before it can use the A0 memory. This interrupts the pipeline and ultimately degrades operator performance.

  With the Level 1 strategy, when C reuses the Double Buffer space, it receives two associated addresses, C0 and C1. When `op1` uses A0, `op3` uses C1 (that is, A1). Therefore, `op1` does not need to wait for `op3`, and the pipeline can still run in parallel.

  Pipeline effect comparison of the Level 1 strategy:
  ![image](../../../images/developer_guide/plan_memory_level1.png)

    - Advantage: Avoids pipeline interruption in Double Buffer scenarios, ensuring pipeline performance.
    - Disadvantage: Enabling an additional Double Buffer requires occupying an extra memory region, which reduces the overall success rate of memory reuse.

- **Level 0: Full lifetime reuse strategy**

  The Level 0 strategy does not consider pipeline parallelism constraints. As long as the live ranges of two Buffers do not overlap, their memory can be directly reused.

  Memory usage comparison of the Level 0 strategy:
  ![image](../../../images/developer_guide/plan_memory_level0.png)

    - Advantage: Reuses memory as much as possible, achieving the highest reuse success rate.
    - Disadvantage: Completely disregards hardware pipeline parallelism constraints; unreasonable reuse may degrade operator performance.

#### OP Transformation

After the address calculation for all Buffers is completed, replace `memref_ext.alloc_workspace` (`GLOBAL_WORKSPACE_PLAN`) and `memref.alloc` (`LOCAL_MEM_PLAN`) with `hivm.hir.pointer_cast(offset)`, which indicates the memory start address of the Buffer.

### Test Cases

File: `bishengir/test/Dialect/HIVM/PlanMemory/plan-memory.mlir`

Typical CHECK:

```mlir
// CHECK-NOT: memref.alloc()
// CHECK: %[[CONST0:.*]] = arith.constant 0 : i64
// CHECK: {{.*}} = hivm.hir.pointer_cast(%[[CONST0]])
```

## Interface Description

| Option | Default Value | Description |
|--------|--------|--------|
| `-mem-plan-mode=global-work-space-plan` | false | Use `GLOBAL_WORKSPACE_PLAN` in the CV pipeline |
| `enable-global-workspace-reuse` | false | Enable Buffer reuse within the Workspace |
| `restrict-inplace-as-isa` | false | Restrict the inplace rule to match ISA behavior |

## Usage Constraints

Users must ensure that the total size of all Buffers requested at the same time does not exceed the actual size of the corresponding hardware memory space.

> Note: The actual occupied space of each Buffer is automatically byte-aligned. For the alignment size, see [Hardware Background](#hardware-background).

If the total memory requirement exceeds the hardware space limit, the PlanMemory Pass fails to compile and reports the corresponding Memory Scope overflow error, for example, UB overflow:

```bash
loc("/tmp/tmp0h121237/kernel.ttadapter.mlir":2:3): error: ub overflow,
requires 3219456 bits while 1572864 bits available! (possible reason:
tiling basic block is too large or block number is more than what user
expect due to multi-buffer feature is enabled and some ops need extra local buffer.)
```

If multi-buffering is suspected to cause the overflow, set the corresponding level (for example, `ub`) to 1 through `--multibuffer-mode` and retry to locate the source of the memory usage.
