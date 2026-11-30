# scope方言Passes

## -inline-scope

**功能**：内联ScopeOp中的作用域区域。若`scope.scope`未携带`no_inline`属性，则将作用域内的算子移出至其父区域。

**转换示例**：

转换前：

```mlir
func.func @test() {
  scope.scope : () -> () {
    ...
    scope.return
  } {no_inline}
  scope.scope : () -> () {
    <inlinable_operations>
    scope.return
  }
  return
}
```

转换后：

```mlir
func.func @test() {
  scope.scope : () -> () {
    ...
    scope.return
  } {no_inline}
  <inlinable_operations>
  return
}
```

**选项**：

- `-force-inline`：忽略`no_inline`属性，强制内联所有作用域。

## -inline-func-to-scope

**功能**：在模块级别将`func.call`替换为包含被调函数体副本的`scope.scope`，用于在Bufferization前消除函数边界，保留调用处的精确缓冲区布局。

One-Shot Bufferization按被调函数优先的顺序处理函数。被调函数独立分析时，tensor参数可能被转换为动态stride和offset的memref。该Pass将函数体复制到调用处，以调用实参替换形参，使ScopeOp的Bufferization接口能够根据区域内容推导结果的缓冲区类型。Bufferization后可使用`outline-scope`恢复独立函数和调用，此时函数签名使用推导出的memref类型。

**适用范围与限制**：

- 命令行`-inline-func-to-scope`默认接受所有能够解析到的被调函数，不要求`hivm.vector_function`属性。通过C++接口`createInlineFuncToScopePass(CalleeFilter)`可指定过滤条件；HIVM的RegBase Bufferization流水线使用`hivm::isVF`，仅处理向量函数。
- 仅支持单基本块的被调函数体。多基本块函数以及外部函数声明会产生`skipping inlining: callee has multiple blocks`警告并保留调用；无法解析到被调函数的调用保持不变。
- 被调函数和调用上的`no_inline`不会阻止本Pass的转换；这些属性会被保留，用于后续处理。
- 转换后，仅在原被调函数没有剩余符号引用时删除其定义。

**属性保留**：

| 来源 | Scope上的表示 | `outline-scope`恢复位置 |
| --- | --- | --- |
| 被调函数的可丢弃属性及`no_inline`，如`hivm.vector_function`、`hivm.func_core_type` | 复制到Scope | 外提后的函数 |
| 调用的可丢弃属性及`no_inline`，如`ptc_simdvf` | `scope.call_attrs` | 重新创建的调用 |
| 被调函数名 | `scope.sym_func_name` | 外提函数的命名依据；若存在名称冲突，符号表会调整名称 |

新Scope还携带`outline`标记，以便`outline-scope`通过`outline-marked-scopes-only`只外提这些Scope。函数名记录为字符串属性，不保留原调用的`callee`符号引用，避免该引用阻碍原函数删除。

**流水线位置**：

HIVM的RegBase Bufferization流水线在完成tensor copy insertion后执行本Pass，随后执行`bufferize-module-op`，最后执行`outline-scope`并启用`outline-marked-scopes-only`。复制插入必须在内联前完成，以避免内联改变复制位置；单独执行本Pass不会完成Bufferization。

**转换示例**：

转换前：

```mlir
module {
  func.func @caller(%input: tensor<4xf32>) -> tensor<4xf32> {
    %result = func.call @vf_add(%input) {hivm.vector_function, ptc_simdvf} : (tensor<4xf32>) -> tensor<4xf32>
    return %result : tensor<4xf32>
  }
  func.func @vf_add(%arg: tensor<4xf32>) -> tensor<4xf32> attributes {hivm.vector_function, no_inline} {
    %sum = arith.addf %arg, %arg : tensor<4xf32>
    return %sum : tensor<4xf32>
  }
}
```

执行：

```bash
bishengir-opt input.mlir -inline-func-to-scope
```

转换后：

```mlir
module {
  func.func @caller(%input: tensor<4xf32>) -> tensor<4xf32> {
    %result = scope.scope : () -> tensor<4xf32> {
      %sum = arith.addf %input, %input : tensor<4xf32>
      scope.return %sum : tensor<4xf32>
    } {hivm.vector_function, no_inline, outline, scope.call_attrs = #scope.call_attrs<{hivm.vector_function, ptc_simdvf}>, scope.sym_func_name = #scope.sym_func_name<"vf_add">}
    return %result : tensor<4xf32>
  }
}
```

Scope直接捕获调用处的`%input`，其结果替换原调用结果；本例中`@vf_add`已无剩余引用，因此被删除。

**选项**：无命令行专用选项；被调函数过滤条件由C++创建接口指定。

## -outline-scope

**功能**：外提ScopeOp中的作用域区域，将`scope.scope`转换为独立的`func.func`函数。

**转换示例**：

转换前：

```mlir
module {
  func.func @test() {
    scope.scope : () -> () {
      ...
      scope.return
    } {tcore_type = #hivm.tcore_type<CUBE>, ...}
    scope.scope : () -> () {
      ...
      scope.return
    } {tcore_type = #hivm.tcore_type<VECTOR>, ...}
    return
  }
}
```

转换后：

```mlir
module {
  func.func @test_scope_0() attributes {tcore_type = #hivm.tcore_type<CUBE>, ...} {
    ...
    return
  }
  func.func @test_scope_1() attributes {tcore_type = #hivm.tcore_type<VECTOR>, ...} {
    ...
    return
  }
  func.func @test() {
    call @test_scope_scope_scope_0() : () -> ()
    call @test_scope_scope_scope_1() : () -> ()
    return
  }
}
```

## -propagate-simt-mode

**功能**：将SIMT VF模式传播至调用方函数。

在Scope外提之后，将直接调用SIMT VF函数的调用方函数标记为`vf_mode = MIX`；不调用SIMT被调函数的调用方保持不变。

## -transform-op-for-simt

**功能**：面向SIMT执行对算子进行变换。

在外提Scope区域之前对算子进行变换，为SIMT（Single Instruction, Multiple Threads，单指令多线程）执行做准备。
