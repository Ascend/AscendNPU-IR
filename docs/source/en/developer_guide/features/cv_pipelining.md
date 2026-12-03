# Cube and Vector Software Pipelining Optimization

**Applicable Products**:

<!-- npu="950" id1 -->
- Ascend 950PR/Ascend 950DT
<!-- end id1 -->
<!-- npu="A3" id2 -->
- Atlas A3 training products/Atlas A3 inference products
<!-- end id2 -->
<!-- npu="910b" id3 -->
- Atlas A2 training products/Atlas A2 inference products
<!-- end id3 -->

This document introduces the CV Pipelining Pass in HIVM. This pass optimizes CV-type kernels. Before reading this document, it is recommended to read [CV Optimization](./cv_optimization.md) first to understand the CV compilation-related terminology.

## Hardware Background

The Ascend core includes the Cube core (responsible for matrix multiplication-related operations) and the Vector core (responsible for other vector operations). These two cores can run in parallel and asynchronously when there is no dependency between them. Improving hardware utilization is a particularly important part of performance optimization.

This feature optimizes scenarios in MIX operators where multiple Cube and Vector instructions depend on each other within a loop (for example, operators such as FlashAttention). By parallelizing the Vector and Cube cores, higher hardware utilization (ILP) is achieved, resulting in better performance.

This feature uses Multi-Buffering optimization, which increases UB space usage. Therefore, the number of software pipelining stages needs to be adjusted according to the actual scenario to achieve the best performance.

## Pipelining Mode

CV Pipelining currently supports two pipelining modes, Unroll and Preload:

| Mode | Feature | Applicable Scenario |
|------|------|----------|
| Unroll mode | Unrolls the original loop according to the configured depth, and generates an inner loop for each Work Item | Standard CV pipelining scenarios |
| Preload mode | Uses the Skew approach to achieve cross-iteration overlapping execution through iteration offset | CV fusion scenarios such as FlashAttention |

On Ascend 950PR/Ascend 950DT, the Preload mode can use the PipelineV2 implementation by enabling `--use-pipelinev2`: it also uses the Skew approach for cross-iteration overlapping execution, and additionally supports loops with complex control flow and cross-iteration dependencies; even without `--use-pipelinev2`, unregistered-shape MIX operators with `--enable-preload` on still attempt PipelineV2 after the default implementation, while registered-shape ones use only the default implementation.

**Preload mode principle**: Organizes the Cube/Vector computations in the original loop into multiple Preload stages, so that data movement and computation of different iterations are interleaved and scheduled. By executing the data loading of subsequent iterations in advance, it hides memory access and synchronization latency and improves C/V core utilization. Each code segment is wrapped by `scope` and marked with `preload_number`, which indicates the number of physical loop beats by which it is advanced relative to the final consumption stage.

## Algorithm Principles

Locate an appropriate `for` loop, separate the Cube and Vector instructions into independent Work Items, establish the data dependencies between each Work Item, and expand the `tensor` that needs to be extended into a `multi-buffer`.

### Unroll Mode Transition

After the original loop is `unroll`ed, place each Work Item into a separate loop.

Before transformation:

```mlir
scf.for 0 to N step S {
    %c = Cube() : tensor<16x16xf32>
    %v = Vector(%c) : tensor<16x16xf32>
    %c1 = Cube(%v) : tensor<16x16xf32>
    %v1 = Vector(%c1) : tensor<16x16xf32>
}
```

After transformation:

```mlir
scf.for 0 to N step 3*S {
    %c = scf.for 0 to 3 -> tensor<3x16x16xf32> {
        Cube();
        tensor.insert_slice
    } {cube_loop}
    %v = scf.for 0 to 3 -> tensor<3x16x16xf32> {
        %c_slice = extract_slice %c
        Vector(%c_slice) : tensor<16x16xf32>
        tensor.insert_slice
    } {vector_loop}
    %c1 = scf.for 0 to 3 -> tensor<3x16x16xf32> {
        %v_slice = extract_slice %v
        Cube(%v_slice) : tensor<16x16xf32>
        tensor.insert_slice
    } {cube_loop}
    // When no other Work Item needs the result, no buffer expansion needed
    %v1 = scf.for 0 to 3 -> tensor<16x16xf32> {
        %c_slice = extract_slice %c1
        Vector(%c_slice) : tensor<16x16xf32>
    } {vector_loop}
}
```

### Preload Mode Transition

The Skew approach is used to encapsulate Work Items into a `scope` with `preload_number`, enabling cross-iteration interleaved scheduling through iteration offset.

Before transformation:

```mlir
scf.for 0 to N step S {
    %c = Cube() : tensor<16x16xf32>
    %v = Vector(%c) : tensor<16x16xf32>
    %c1 = Cube(%v) : tensor<16x16xf32>
    %v1 = Vector(%c1) : tensor<16x16xf32>
}
```

After transformation: (using Ascend 950PR/Ascend 950DT as an example)

```mlir
scf.for %i = 0 to N+max_preload_num step S {
    if 0 <= %i < N {
        scope.scope {no_inline, hivm.loop_core_type = #hivm.tcore_type<CUBE>, hivm.max_preload_num = 4 : i32, hivm.preload_num = 3 : i32} {
            %c_i = Cube() -> buffer0[%i % 2]
        }
    }
    %ii = %i - 1
    if 0 <= %ii < N {
        scope.scope {no_inline, hivm.loop_core_type = #hivm.tcore_type<VECTOR>, hivm.max_preload_num = 4 : i32, hivm.preload_num = 2 : i32} {
            %v_ii = Vector(buffer0[%ii % 2]) -> buffer1[%ii % 2]
        }
    }
    %iii = %i -2
    if 0 <= %iii < N {
        scope.scope {no_inline, hivm.loop_core_type = #hivm.tcore_type<CUBE>, hivm.max_preload_num = 4 : i32, hivm.preload_num = 1 : i32} {
            %c1_iii = Cube(buffer1[%iii % 2]) -> buffer2[%iii % 2]
        }
    }
    %iiii = %i - 3
    if 0 <= %iiii < N {
        scope.scope {no_inline, hivm.loop_core_type = #hivm.tcore_type<VECTOR>, hivm.max_preload_num = 4 : i32, hivm.preload_num = 0 : i32} {
            %v1_iiii = Vector(buffer2[%iiii % 2])
        }
    }
}
```

## Compilation Options

| Option | Default Value | Meaning |
|------|--------|------|
| `set-workspace-multibuffer` | 4 / 2 (Ascend 950PR/Ascend 950DT) | The number of software pipelining stages, which is also the number of Multi-Buffering. It is forced to 0 when `--set-cv-pipeline-mode=off`. This number can also be expressed as `gm=N` in `--multibuffer-mode`; when `--multibuffer-mode` is explicitly set with `gm>1` it overrides this option (`gm=1` disables GM Workspace multi-buffering; use `--set-cv-pipeline-mode=off` to disable CV software pipelining entirely), so migrating to `--multibuffer-mode` is recommended |
| `--enable-lazy-loading` | false | Enables the Lazy Load feature in CV Pipelining, allowing Load and ND2NZ ops to be cloned into multiple Work Items to reduce intermediate buffer expansion |
| `--set-depth-in-unroll-mode` | -1 | Specifies the pipelining depth in Unroll mode |
| `--set-cv-pipeline-mode` | unroll | CV pipelining mode: `off`/`unroll`/`skew`. `skew` corresponds to the Preload mode |
| `--enable-preload` | false / true (Ascend 950PR/Ascend 950DT) | Enables the Preload mode, equivalent to setting `--set-cv-pipeline-mode=skew`. |
| `--use-pipelinev2` | false | Enables PipelineV2 (Ascend 950PR/Ascend 950DT only), replacing the default `CVPipelining` implementation; `--set-cv-pipeline-mode`, `--enable-preload` and other options then only affect the default implementation, and `off` does not disable PipelineV2 |

You can also enable the Lazy Load feature for a specified tensor on the operator side through the `cv_pipeline_lazy_load` compilation hint:

```python
extension.compile_hint(t, "cv_pipeline_lazy_load", True)
```

## Usage Constraints

1. In loops that support pipeline processing, only the `scf.for` and `scf.if` ops may contain regions/blocks, and only cube or vector instructions are allowed inside the regions of these ops.
2. The default implementation requires cross-iteration data dependencies to be separable into independent Work Items; cross-iteration dependencies spanning Cube and Vector that cannot be separated require PipelineV2 (`--use-pipelinev2`).
3. PipelineV2 skips loops containing `scf.if` with a core op in a branch or nested `scf.if`, or region ops that cannot be classified into a single core type (such as `scf.while`); for pure homogeneous bodies (only Cube / only Vector / no core ops) it performs no CV partitioning and only annotates the loop with `hivm.loop_core_type`.

For example, the following loop-carried dependency scenario cannot be pipelined by the default implementation but is supported by PipelineV2:

```mlir
scf.for iter_args(%arg0 = %init) {
    // Cross-iteration dependency chain (arg0->v0->c1->v1): three ops merge into one scope
    %v0 = Vector(%arg0)
    %c1 = Cube(%v0)
    %v1 = Vector(%c1)
    // Classic Cube->Vector pair: two ops merge into another scope
    %c2 = Cube(%v1)
    %v2 = Vector(%c2)
    yield %v1
}
```

## Future Evolution

The current Preload mode (corresponding to `--set-cv-pipeline-mode=skew`)
already supports per-loop depth (independent depth per loop rather than a
globally fixed value), Preload rollback, nested for loops, and NormalizeMatmul
counter compatibility. Building on this, scheduling optimizations will
continue to be enhanced in the future:

- **Dynamic scheduling mode**: Through a Cost Model, Profiling, or user-provided Hints, the optimal pipeline depth and number of buffers are dynamically selected based on factors such as the Cube/Vector load ratio, stage duration, communication volume, and on-chip memory capacity.
- **Adaptive strategy selection**: For different workload characteristics (compute-intensive, memory-intensive, etc.), automatically switch between Unroll and Preload modes to maximize performance gains.
