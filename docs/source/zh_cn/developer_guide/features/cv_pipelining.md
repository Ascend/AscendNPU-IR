# Cube与Vector软件流水优化

**适用产品**：

<!-- npu="950" id1 -->
- <term>Ascend 950PR&950DT系列产品</term>
<!-- end id1 -->
<!-- npu="A3" id2 -->
- <term>Atlas A3系列产品</term>
<!-- end id2 -->
<!-- npu="910b" id3 -->
- <term>Atlas A2系列产品</term>
<!-- end id3 -->

本文介绍HIVM中的CV Pipelining Pass。该Pass针对CV类kernel进行优化。在阅读本文之前，建议先阅读[CV Optimization](./cv_optimization.md)，了解CV编译相关术语。

## 硬件背景

昇腾核心中包括Cube核心（负责矩阵乘相关运算）与Vector核心（负责其他向量运算）。这两个核心可以在没有相互依赖的情况下并行异步运行，提高硬件利用率是性能优化中尤其重要的一部分。

对MIX算子中有多个Cube与Vector指令相互依赖的循环的场景进行优化（例如FlashAttention等算子）。通过并行Vector与Cube核心，获得更高的硬件利用率（ILP），达到更高的性能。

该功能使用了Multi-Buffering优化，会导致部分UB空间占用更多，因此需要根据实际场景调整软流水的阶段数来达到最好的性能。

## 流水模式

CV Pipelining当前支持Unroll与Preload两种流水模式：

| 模式 | 特点 | 适用场景 |
|------|------|----------|
| Unroll模式 | 按配置depth对原循环unroll，为各Work Item生成内层循环 | 标准CV流水场景 |
| Preload模式 | 采用Skew方式，通过迭代偏移实现跨迭代重叠执行 | FlashAttention等CV融合场景 |

在Ascend 950PR&950DT系列产品上，Preload模式可通过`--use-pipelinev2`启用PipelineV2实现：同样采用Skew方式实现跨迭代重叠执行，进一步支持含复杂控制流与跨迭代依赖的循环；即使未开启`--use-pipelinev2`，未注册shape且开启`--enable-preload`的MIX算子仍会在默认实现后尝试PipelineV2，已注册shape者仅走默认实现。

**Preload模式原理**：将原始循环中的Cube/Vector计算组织为多个Preload stage，使不同迭代的数据搬运和计算交错调度。通过提前执行后续迭代的数据加载，隐藏访存与同步延迟，提高C/V核利用率。各代码段通过`scope`封装并标记`preload_num`，表示相对最终消费阶段提前的物理循环拍数。

## 算法原理

寻找适当的`for`循环，将Cube与Vector指令分开成独立的Work Item，建立每个Work Item之间的数据依赖并将其中需要扩展成`multi-buffer`的`tensor`扩展。

### Unroll模式变换

将原循环`unroll`后，再将每个Work Item放至单独循环中。

变换前：

```mlir
scf.for 0 to N step S {
    %c = Cube() : tensor<16x16xf32>
    %v = Vector(%c) : tensor<16x16xf32>
    %c1 = Cube(%v) : tensor<16x16xf32>
    %v1 = Vector(%c1) : tensor<16x16xf32>
}
```

变换后：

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

### Preload模式变换

采用Skew方式，将Work Item封装为带`preload_num`的`scope`，通过迭代偏移实现跨迭代交错调度。

变换前：

```mlir
scf.for 0 to N step S {
    %c = Cube() : tensor<16x16xf32>
    %v = Vector(%c) : tensor<16x16xf32>
    %c1 = Cube(%v) : tensor<16x16xf32>
    %v1 = Vector(%c1) : tensor<16x16xf32>
}
```

变换后：(以Ascend 950PR&950DT系列产品为例)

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

## 编译选项

| 选项 | 默认值 | 含义 |
|------|--------|------|
| `set-workspace-multibuffer` | 4 / 2（Ascend 950PR&950DT系列产品） | 软件流水的阶段数，同时也是Multi-Buffering的数量。`--set-cv-pipeline-mode=off`时强制为0。该数量也可通过`--multibuffer-mode`的`gm=N`表达（仅`N>1`时覆盖本选项，`gm=1`时关闭GM Workspace多缓冲；完全关闭CV软流水需使用`--set-cv-pipeline-mode=off`）；建议迁移至`--multibuffer-mode` |
| `--enable-lazy-loading` | false | 开启CV Pipelining中的Lazy Load功能，允许将Load、ND2NZ op克隆到多个Work Item中，以减少中间buffer扩展 |
| `--set-depth-in-unroll-mode` | -1 | Unroll模式下指定流水深度 |
| `--set-cv-pipeline-mode` | unroll | CV流水模式：`off`/`unroll`/`skew`。`skew`对应Preload模式 |
| `--enable-preload` | false / true（Ascend 950PR&950DT系列产品） | 开启Preload模式，等价于设置`--set-cv-pipeline-mode=skew`。|
| `--use-pipelinev2` | false | 开启PipelineV2（仅Ascend 950PR&950DT系列产品），替代默认`CVPipelining`实现；此时`--set-cv-pipeline-mode`、`--enable-preload`等仅作用于默认实现，`off`不会关闭PipelineV2 |

也可以在算子侧通过`cv_pipeline_lazy_load`编译提示为指定tensor开启Lazy Load功能：

```python
extension.compile_hint(t, "cv_pipeline_lazy_load", True)
```

## 使用约束

1. 支持Pipeline处理的循环中，仅`scf.for`与`scf.if` op可包含region/block，且上述算子的region内部仅允许存在cube或vector指令。
2. 默认实现要求迭代间的数据依赖能够拆分到各自独立的Work Item中；跨越Cube与Vector、无法拆分的迭代间依赖需开启PipelineV2（`--use-pipelinev2`）处理。
3. PipelineV2对含分支内core算子或多层嵌套的`scf.if`、无法归为单一核类型的Region算子（如`scf.while`）的循环跳过处理；对纯同构（仅Cube/仅Vector/无Core算子）的循环不做CV拆分，仅在循环上标注`hivm.loop_core_type`。

例如下述迭代携带依赖场景，默认实现无法开启流水，PipelineV2可支持：

```mlir
scf.for iter_args(%arg0 = %init) {
    // 跨迭代依赖链（arg0→v0→c1→v1）：三个 op 合成一个 scope
    %v0 = Vector(%arg0)
    %c1 = Cube(%v0)
    %v1 = Vector(%c1)
    // 经典 Cube→Vector 组合：两个 op 合成另一个 scope
    %c2 = Cube(%v1)
    %v2 = Vector(%c2)
    yield %v1
}
```

## 未来演进

当前 Preload 模式（对应 `--set-cv-pipeline-mode=skew`）已支持 per-loop
depth（各循环独立深度，而非全局固定）、Preload 回滚、嵌套 for 循环以及 NormalizeMatmul
计数器兼容等能力。在此基础上，未来将继续增强调度优化：

- **动态调度模式**：通过Cost Model、Profiling或用户提供的Hint，根据Cube/Vector负载比例、阶段时长、通信量和片上内存容量等因素，动态选择最优的流水深度和多Buffer数量
- **自适应策略选择**：针对不同workload特征（计算密集型、访存密集型等），自动在Unroll和Preload模式间选择，实现性能收益最大化
