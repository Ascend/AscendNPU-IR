//===- HIVMOps.td - HIVM dialect operation definitions -----*- tablegen -*-===//
//
// Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//    http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
//
//===----------------------------------------------------------------------===//
//
// This is the definition file for HIVM dialect operations.
//
//===----------------------------------------------------------------------===//

#ifndef BISHENGIR_DIALECT_HIVM_IR_HIVMOPS_TD
#define BISHENGIR_DIALECT_HIVM_IR_HIVMOPS_TD

include "bishengir/Dialect/HIVM/IR/HIVMAttrs.td"
include "bishengir/Dialect/HIVM/IR/HIVMBase.td"
include "bishengir/Dialect/HIVM/IR/HIVMInterfaces.td"
include "bishengir/Dialect/HIVM/IR/HIVMTraits.td"
include "bishengir/Dialect/HIVM/Interfaces/OpLayoutInterface.td"

include "mlir/Interfaces/InferTypeOpInterface.td"
include "mlir/Interfaces/ViewLikeInterface.td"
include "mlir/Dialect/LLVMIR/LLVMTypes.td"

//===----------------------------------------------------------------------===//
// HIVM Dialect operations.
//===----------------------------------------------------------------------===//

def GetBlockIdxOp : HIVM_Op<"get_block_idx", [Pure, CubeVectorCoreTypeTrait]> {
  let summary = "Get block idx of the current device thread used for parallelization.";
  let description = [{
    This op gets the block idx of the current device thread.
    This op will be lowered to `GetBlockIdxInstrOp`.
  }];
  let results = (outs I64:$result);
  let assemblyFormat = "attr-dict `->` type($result)";
}

def GetBlockNumOp : HIVM_Op<"get_block_num", [Pure, CubeVectorCoreTypeTrait]> {
  let summary = "Get block number of the current device thread used for parallelization.";
  let description = [{
    This op gets the block number of the current device thread.
    This op will be lowered to `GetBlockNumInstrOp`.
  }];
  let results = (outs I64:$result);
  let assemblyFormat = "attr-dict `->` type($result)";
}

def GetSubBlockIdxOp : HIVM_Op<"get_sub_block_idx", [Pure, CubeVectorCoreTypeTrait]> {
  let summary = "Get sub block idx of the current device thread used for parallelization.";
  let description = [{
    This op gets the sub block idx of the current device thread.
    This op will be lowered to GetSubBlockIdxInstrOp.
  }];
  let results = (outs I64:$result);
  let assemblyFormat = "attr-dict `->` type($result)";
}

def GetSubBlockNumOp : HIVM_Op<"get_sub_block_num", [Pure, CubeVectorCoreTypeTrait]> {
  let summary = "Get sub block number of the current device thread used for parallelization.";
  let description = [{
    This op gets the sub block number of the current device thread.
    This op will be lowered to GetSubBlockNumInstrOp.
  }];
  let results = (outs I64:$result);
  let assemblyFormat = "attr-dict `->` type($result)";
}

def GetCoreIdOp
    : HIVM_Op<"get_coreid", [Pure, CubeVectorCoreTypeTrait, OpPipeInterface,
                             SinglePipeOpTrait, OpPipeTrait<"PIPE::PIPE_S">,
]> {
  let summary = "Returns the physical core ID.";
  let description = [{
    This operation gets the core id of the current device thread.
    This op will be lowered to a cce intrinsic call.
  }];
  let results = (outs I64:$result);
  let assemblyFormat = "attr-dict `->` type($result)";
}

def SetCondOp
    : HIVM_Op<"set_cond", [CubeVectorCoreTypeTrait, OpPipeInterface,
                           SinglePipeOpTrait, OpPipeTrait<"PIPE::PIPE_S">,
]> {
  let summary = "Set condition register.";
  let description = [{
    This operation stores its argument of type int64
    into a fixed 'condition' register via a cce intrinsic call.
  }];
  let arguments = (ins I64:$cond);
  let results = (outs);
  let assemblyFormat = "$cond attr-dict `:` type($cond)";
}

def GetNextTaskOp
    : HIVM_Op<"get_next_task", [CubeVectorCoreTypeTrait, OpPipeInterface,
                                SinglePipeOpTrait, OpPipeTrait<"PIPE::PIPE_S">,
]> {
  let summary = "Advance the super-kernel task pipeline to the next task.";
  let description = [{
    This operation requests the next task in the super-kernel task queue,
    enabling the current task to overlap its tail with the next task's head.
    It will be lowered to `GetNextTaskInstrOp`.
  }];
  let results = (outs);
  let assemblyFormat = "attr-dict";
}

def WaitPrevTaskOp
    : HIVM_Op<"wait_prev_task", [CubeVectorCoreTypeTrait, OpPipeInterface,
                                 SinglePipeOpTrait,
]> {
  let summary = "Wait for the previous super-kernel task to complete.";
  let description = [{
    This operation is the synchronization point that makes writes performed by
    the previous task visible. It must precede any early read of data produced
    by the previous task when early start is enabled. It will be lowered to
    `WaitPrevTaskInstrOp`.

    `pipe_id` is the hivm::PIPE enum value of the pipe that performs the early
    read. The downstream ccec backend maps it to the hardware variant:
    0->.S, 1->.V, 2->.M, 3->.MTE1, 4->.MTE2, 5->.MTE3, 6->.ALL, 7->.MTE4.
  }];
  let arguments = (ins I64:$pipe_id);
  let results = (outs);
  let assemblyFormat = "`[` $pipe_id `]` attr-dict `:` type($pipe_id)";
  let extraClassDeclaration = [{
    /// Return the pipe encoded by the constant `pipe_id` operand. Returns
    /// PIPE_UNASSIGNED when the operand is not a constant.
    ::mlir::hivm::PIPE getPipe();
  }];
}

def GetCondTaskIdOp
    : HIVM_Op<"get_cond_taskid", [CubeVectorCoreTypeTrait]> {
  let summary = "Read the condition task id.";
  let description = [{
    This operation reads the task id used by the conditional early-start path.
    It is not marked Pure because the value changes when the condition task id
    is updated and must not be hoisted or CSE'd across such updates. It will be
    lowered to `GetCondTaskIdInstrOp`.
  }];
  let results = (outs I64:$result);
  let assemblyFormat = "attr-dict `->` type($result)";
}

def SetCondTaskIdOp
    : HIVM_Op<"set_cond_taskid", [CubeVectorCoreTypeTrait, OpPipeInterface,
                                  SinglePipeOpTrait, OpPipeTrait<"PIPE::PIPE_S">,
]> {
  let summary = "Set the condition task id.";
  let description = [{
    This operation updates the task id used by the conditional early-start
    path. It will be lowered to `SetCondTaskIdInstrOp`.
  }];
  let arguments = (ins I64:$task_id);
  let results = (outs);
  let assemblyFormat = "$task_id attr-dict `:` type($task_id)";
}

def GetSysCntOp : HIVM_Op<"get_sys_cnt", [Pure, CubeVectorCoreTypeTrait]> {
  let summary = "Get sys cnt of the current device";
  let description = [{
    This op get the sys cnt of the current device.
    This op will be lowered to `GetSysCntInstrOp`.
  }];
  let results = (outs I64:$result);
  let assemblyFormat = "attr-dict `->` type($result)";
}

def SetMaskNormOp : HIVM_Op<"set_mask_norm"> {
  let summary = "hivm set mask norm";
  let assemblyFormat = "attr-dict";
}

def LoadScalarOp : HIVM_Op<"load_scalar"> {
  let summary = "hivm load scalar";
  let arguments = (ins LLVMPointerType:$addr);
  let results = (outs AnyTypeOf<[AnyInteger, AnyFloat]>:$result);
  let assemblyFormat = "attr-dict $addr `:` type($addr) `->` type($result)";
  let hasVerifier = 1;
}

// Scalar GM read-modify-write operations. Keep the memref visible until LLVM
// conversion so alias, cache and synchronization analysis see both effects.
class HIVM_ScalarAtomicOp<string mnemonic, list<Trait> traits = []>
    : HIVM_Op<mnemonic, !listconcat([
        DeclareOpInterfaceMethods<HIVMInferCoreTypeInterface, ["inferCoreType"]>,
        OpPipeInterface, SinglePipeOpTrait, OpPipeTrait<"PIPE::PIPE_S">], traits)> {
  let results = (outs AnyTypeOf<[I32, I64, F32]>:$old);
  let hasVerifier = 1;
  let description = [{
    Performs one atomic read-modify-write at a naturally aligned GM element,
    returning the previous value. The operation executes once per participating
    scalar execution context and bypasses the scalar data cache. This is a
    relaxed atomic operation; it does not publish unrelated memory accesses.
    Ordinary accesses to potentially overlapping cache lines must also bypass
    the data cache. Dirty cache lines from earlier execution must be cleaned
    and invalidated before entering this access regime.
  }];
}
class HIVM_ScalarAtomicRMWOp<string mnemonic>
    : HIVM_ScalarAtomicOp<mnemonic, [AllTypesMatch<["value", "old"]>]> {
  let arguments = (ins Arg<AnyMemRef, "GM destination",
                           [MemRead, MemWrite]>:$dst,
                       AnyTypeOf<[I32, I64, F32]>:$value,
                       Variadic<Index>:$indices,
                       DefaultValuedAttr<BoolAttr, "false">:$is_unsigned);
  let assemblyFormat = [{
    $dst `[` $indices `]` `,` $value attr-dict
    `:` type($dst) `,` type($value)
  }];
}
def ScalarAtomicAddOp : HIVM_ScalarAtomicRMWOp<"scalar_atomic_add">;
def ScalarAtomicMaxOp : HIVM_ScalarAtomicRMWOp<"scalar_atomic_max">;
def ScalarAtomicMinOp : HIVM_ScalarAtomicRMWOp<"scalar_atomic_min">;
def ScalarAtomicXchgOp : HIVM_ScalarAtomicRMWOp<"scalar_atomic_xchg">;
def ScalarAtomicCasOp : HIVM_ScalarAtomicOp<"scalar_atomic_cas",
    [AllTypesMatch<["expected", "desired", "old"]>]> {
  let arguments = (ins Arg<AnyMemRef, "GM destination",
                           [MemRead, MemWrite]>:$dst,
                       AnyTypeOf<[I32, I64, F32]>:$expected,
                       AnyTypeOf<[I32, I64, F32]>:$desired,
                       Variadic<Index>:$indices);
  let assemblyFormat = [{
    $dst `[` $indices `]` `,` $expected `,` $desired attr-dict
    `:` type($dst) `,` type($expected)
  }];
}

def SetAtomicOp : HIVM_Op<"set_atomic"> {
  let summary = "HIVM Set Atomic Operation";
  let description = [{
    This operation enables atomic operation for any data written to global memory.
    Reset atomic operation by setting kind = #hivm.atomic_kind<NONE>.

    The supported atomic operation's data type includes:
        - F32
        - F16
        - S16
        - S32
        - S8
        - BF16

    The supported atomic operation's type includes:
        - ADD
        - MAX
        - MIN

    For example:

    ```
    hivm.hir.set_atomic kind= #hivm.atomic_kind<ADD> type = i32
    // all subsequent store-like operations will enable atomic store with addition
    hivm.hir.store ins(...) outs(...)
    ...
    hivm.hir.set_atomic kind= #hivm.atomic_kind<NONE>
    hivm.hir.fixpipe ins(...) outs(...)
    ```
  }];
  let arguments = (ins HIVM_AtomicKindAttr:$kind,
                       OptionalAttr<TypeAttr>:$type);
#ifdef __LLVM_MAJOR_VERSION_24_COMPATIBLE__
  let assemblyFormat = "`kind` `=` $kind `[` `type` `=` ($type^)? `]` attr-dict";
#else
  let assemblyFormat = "`kind` `=` $kind `[` `type` `=` $type `]` attr-dict";
#endif
}

def SetCtrlOp : HIVM_Op<"set_ctrl"> {
  let summary = "hivm set ctrl operation";
  let description = "This op configures control bits by setting a specific bit to 0 or 1.";
  let arguments = (ins BoolAttr:$enable,
                       I64Attr:$idx);
  let assemblyFormat = "$enable `at` `ctrl``[` $idx `]` attr-dict";
}


def DCCIOp : HIVM_Op<"dcci"> {
  let summary = "hivm dcci op ";
  let description = [{
    This op cleans(writes back) and invalidates one cacheline or the entire data cache
  }];
  let arguments = (ins HIVM_DCCIModeAttr:$mode,
      HIVM_DataCacheKindAttr:$dataCacheKind, Optional<AnyMemRef>:$ptr);
  let assemblyFormat = [{
    attr-dict `(` $mode `,` $dataCacheKind (`,` $ptr^ `:` type($ptr))? `)`
  }];
}

def ConvertLayoutOp : HIVM_Op<"convert_layout",
   [Pure,
    ViewLikeOpInterface,
    DeclareOpInterfaceMethods<HIVMInferCoreTypeInterface, ["inferCoreType"]>]> {
  let summary = "HIVM layout conversion operation.";
  let description = [{
    The `convert_layout` operation converts a memref with one layout
    to another. The data is not copied or modified.

    The operation supports mixed static/dynamic output shapes where static
    dimensions are specified in the `static_output_shape` attribute and
    dynamic dimensions are provided as SSA values in `output_shape`.
    Dynamic dimensions are indicated by `ShapedType::kDynamic` in
    the static shape attribute.

    The discardable `convolution_groups` attribute is present for grouped NCHW
    to NC1HWC0 and C1HWNC0 conversions. For NC1HWC0, channel padding is applied
    independently to each group. For C1HWNC0, output-channel alignment is
    applied independently to each group. The attribute defaults to one when
    omitted.
  }];

  let arguments = (ins TensorOrMemref:$source,
                       HIVM_DataLayoutAttr:$srcLayout,
                       HIVM_DataLayoutAttr:$dstLayout,
                       DenseI64ArrayAttr:$static_output_shape,
                       Variadic<Index>:$output_shape);
  let results = (outs TensorOrMemref:$result);

  let assemblyFormat = [{
    $source
    `output_shape` custom<DynamicIndexList>($output_shape, $static_output_shape)
    attr-dict `:` `(`type($source)`)` `->` type($result)
  }];

  let extraClassDeclaration = [{
    Value getViewSource() { return getSource(); }

    /// Check if this operation has pure tensor semantics
    bool hasPureTensorSemantics() {
      return isa<TensorType>(getSource().getType()) &&
        isa<TensorType>(getResult().getType());
    }

    /// Return the output shape as a list of OpFoldResult (mixing static and dynamic)
    SmallVector<OpFoldResult> getMixedOutputShape() {
      Builder b(getContext());
      return getMixedValues(getStaticOutputShape(), getOutputShape(), b);
    }

    /// Return the number of dynamic dimensions
    int64_t getNumDynamicDims() {
      return getOutputShape().size();
    }

    /// Return a vector of all static shape dimensions
    SmallVector<int64_t> getStaticOutputShapeVec() {
      return SmallVector<int64_t>(getStaticOutputShape());
    }
  }];

  let builders = [
      // Convenience builder with mixed OpFoldResult shape
      OpBuilder<(ins "Type":$resultType, "Value":$source,
          "DataLayoutAttr":$srcLayout, "DataLayoutAttr":$dstLayout,
          "ArrayRef<OpFoldResult>":$outputShape)>,
      OpBuilder<(ins "Type":$resultType, "Value":$source,
          "DataLayoutAttr":$srcLayout, "DataLayoutAttr":$dstLayout)>];

  let hasVerifier = 1;
  let hasCanonicalizer = 1;
}

def PoolSlotOp : HIVM_Op<"experimental.pool_slot", [
    Pure, CubeVectorCoreTypeTrait, ViewLikeOpInterface,
    AllTypesMatch<["source", "result"]>]> {
  let summary = "Select a physical slot for one independent buffer access";
  let description = [{
    Binds an access to one slot of a planned multi-address pointer_cast.
    The result aliases the source; this operation allocates no memory and
    performs no synchronization. The index must be in [0, address count).
    Load and Compute may bind different slots of the same source.
    EnableMultiBuffer lowers the binding after synchronization insertion.
  }];
  let arguments = (ins AnyMemRef:$source, Index:$slot);
  let results = (outs AnyMemRef:$result);
  let assemblyFormat = "$source `[` $slot `]` attr-dict `:` type($source)";
  let extraClassDeclaration = [{
    Value getViewSource() { return getSource(); }
  }];
  let hasVerifier = 1;
}

def PointerCastOp : HIVM_Op<"pointer_cast",
  [CubeVectorCoreTypeTrait, AttrSizedOperandSegments]> {
  let summary = "HIVM pointer cast op at specific i64 addr";
  let description = [{
    The specific i64 addrs are stored in `$addrs`, which is variadic.

    Constraints:
    1. The type of each address should be i64.
    2. addrs should have at least one addr.

    Examples:
    ```mlir
    %addr = arith.constant 1234 : i64
    %tmp = hivm.hir.pointer_cast(%addr) : memref<32xf32>

    %addr2 = arith.constant 1600 : i64
    %addr3 = arith.constant 3200 : i64
    %tmp2 = hivm.hir.pointer_cast(%addr, %addr2) : memref<32xf32>
    %tmp3 = hivm.hir.pointer_cast(%addr, %addr2, %addr3) : memref<32xf32>
    ```
  }];
  let arguments = (ins Variadic<I64>:$addrs,
                       Variadic<Index>:$dynamicSizes
  );
  let results = (outs Res<AnyMemRef, "", [MemAlloc]>:$result);
  let assemblyFormat = [{
    `(`$addrs `)` (`[` $dynamicSizes^`]`)? attr-dict `:` type($result)
  }];
  let builders= [
    OpBuilder<(ins "Type":$result, "Value":$addr)>,
    OpBuilder<(ins "Type":$result, "ValueRange":$addrs)>,
    OpBuilder<(ins "Type":$result, "Value":$addr, "ValueRange":$dynamicSizes)>,
    OpBuilder<(ins "TypeRange":$resultTypes, "Value":$addr, "ValueRange":$dynamicSizes)>
  ];
  let hasVerifier = 1;
  let extraClassDeclaration = [{
    TypedValue<IntegerType> getSingleAddr();
  }];
}

def BitcastOp : HIVM_Op<"bitcast",
  [AlwaysSpeculatable, Elementwise, SameOperandsAndResultShape,
   NoMemoryEffect, Pure]> {
  let summary = "Reinterprets the bits of a shaped value without changing data";
  let description = [{
    The `bitcast` operation converts a tensor/memref from one element type to another
    while preserving the underlying bit representation. The operation requires:

    1. Same shape for input and output (2x3 != 3x2)
    2. Same total bit-width (element_bitwidth * num_elements)
    3. Same memory layout/strides (for memrefs)
  }];
  let arguments = (ins AnyType:$src);
  let results = (outs AnyType:$result);
  let assemblyFormat = [{
      $src `:` type($src) `->` type($result) attr-dict
  }];
}

def SetFFTSBaseAddrOp : HIVM_Op<"set_ffts_base_addr", [CubeVectorCoreTypeTrait]> {
  let summary = "set base addr for ffts sync machenism.";
  let arguments = (ins I64:$ffts_base_addr);
  let assemblyFormat = [{
    attr-dict $ffts_base_addr
  }];
}

//===----------------------------------------------------------------------===//
// HIVM Debug op definitions.
//===----------------------------------------------------------------------===//

def DebugOp :
  HIVM_Op<"debug",
          [MemoryEffects<[MemRead, MemWrite]>,
           DeclareOpInterfaceMethods<HIVMInferCoreTypeInterface, ["inferCoreType"]>]>,
  Arguments<(ins StrAttr:$debugtype,
                 StrAttr:$prefix,
                 BoolAttr:$hex,
                 AnyTypeOf<[AnyInteger, AnyFloat, TensorOrMemref]>:$arg,
                 OptionalAttr<HIVM_TCoreTypeAttr>:$tcoretype,
                 OptionalAttr<HIVM_AddressSpaceAttr>:$memscope)> {
  let summary = "Device-side debugging";
  let assemblyFormat = [{
    attr-dict $arg `:` type($arg)
  }];
  let builders = [
    OpBuilder<(ins "StringRef":$debugtype, "StringRef":$prefix,
                   "bool":$hex, "Value":$arg)>,
    OpBuilder<(ins "StringRef":$debugtype, "StringRef":$prefix,
                   "bool":$hex, "Value":$arg, "hivm::TCoreTypeAttr":$tcoretype)>,
    OpBuilder<(ins "StringRef":$debugtype, "StringRef":$prefix,
                   "bool":$hex, "Value":$arg, "hivm::AddressSpaceAttr":$memscope)>
  ];
  let hasCanonicalizer = 1;
  let extraClassDeclaration = [{
    static StringRef getOpName() { return "debug"; }
  }];
}

def InitDebugOp : HIVM_Op<"init_debug", [CubeVectorCoreTypeTrait]> {
  let summary = "Init func for device-side debugging";
  let assemblyFormat = [{
    attr-dict
  }];
}

def FinishDebugOp : HIVM_Op<"finish_debug", [CubeVectorCoreTypeTrait]> {
  let summary = "Finish func for device-side debugging";
  let assemblyFormat = [{
    attr-dict
  }];
}

//===----------------------------------------------------------------------===//
// EmbeddingGatherOp
//===----------------------------------------------------------------------===//

def EmbeddingGatherOp : HIVM_Op<"embedding_gather", [
    StaticMaxRankTrait<3>,
    SameVariadicOperandSize,
    DestinationStyleOpInterface,
    OpPipeInterface,
    SinglePipeOpTrait, OpPipeTrait<"PIPE::PIPE_V">,
    HIVMCoreTypeInterface, VectorCoreTypeTrait,
    DeclareOpInterfaceMethods<MemoryEffectsOpInterface>
]> {
  let summary = [{
    Embedding lookup operation using gather semantics
  }];

  let description = [{
    Performs embedding lookup (also known as embedding table lookup or embedding gather).
    This operation takes a 2D embedding table in global memory and a 1D/2D index tensor,
    and produces a 2D/3D output tensor by gathering embedding vectors corresponding to the indices.

    Semantic equivalent:
      result[b][i][d] = src[index[b][i]][d]   (with bounds checking)

    Where:
      - b: batch dimension
      - i: sequence/position dimension
      - d: embedding feature dimension
  }];

  let arguments = (ins AnyMemRef:$src,
                       TensorOrMemref:$index,
                       TensorOrMemref:$dst,
                       // Vocabulary size for bounds checking
                       AnyTypeOf<[I32, I64]>:$bound,
                       Variadic<AnyTypeOf<[I32, I64]>>:$offsets,
                       Variadic<AnyTypeOf<[I32, I64]>>:$numels
  );

  let results = (outs Variadic<TensorOrMemref>:$result);

  let assemblyFormat = [{
    `ins` `(` $src `:` type($src) `,` $index `:` type($index) `,`
    $bound `:` type($bound) `,`
    `[` $offsets `:` type($offsets) `]` `,`
    `[` $numels `:` type($numels) `]` `)`
    `outs` `(` $dst `:` type($dst) `)`
    attr-dict
    (`->` type($result)^)?
  }];

  let extraClassDeclaration = [{
    static StringRef getOpName() { return "embedding_gather"; }
    // Implement functions necessary for DestinationStyleOpInterface.
    ::mlir::MutableOperandRange getDpsInitsMutable() {
        return getDstMutable();
    }
  }];

  let hasVerifier = 1;
}

//===----------------------------------------------------------------------===//
// GatherLoadOp
//===----------------------------------------------------------------------===//

def GatherLoadOp : HIVM_Op<"gather_load", [
    HIVMCoreTypeInterface,
    VectorCoreTypeTrait,
    OpPipeInterface,
    SinglePipeOpTrait, OpPipeTrait<"PIPE::PIPE_V">,
    DestinationStyleOpInterface,
    InferTypeOpAdaptor,
    DeclareOpInterfaceMethods<MemoryEffectsOpInterface>,
    SameVariadicOperandSize,
    AllElementTypesMatch<["base", "dst"]>,
    AllRanksMatch<["indices", "dst"]>,
    AllShapesMatch<["indices", "dst"]>
]> {
  let summary = [{
    Perform sparse memory loading with optional mask and other
  }];

  let description = [{
    This operation takes a source memory buffer and a tensor of offsets,
    and produces an output tensor by gathering elements from the source
    at the specified offset positions. The operation supports masking
    and provides fallback values for masked-out positions.
    The meanings of the arguments are as follows:
      - base : base address of the data to be loaded.
      - indices : indices of the data to be loaded.
      - burst_len : indicates the continuity of index values on the innermost dim.
      - mask : (optional) load mask that controls which positions should be
               actually load and which positions should not be loaded. It
               is meaningful in call cases except block pointers.
      - other : (optional) a default/fallback value when the corresponding
                mask element is false. It is meaningful in call cases except
                block pointers.
      - dst : destination buffer/tensor specifying output shape and type.
      - cache : (optional) a enum hint that controls how the NPU L1 caches the
                data being loaded from global memory.
      - evict : (optional) a enum hint that controls the priority of data being
                removed from NPU cache when cache space is full.
      - isVolatile : (optional) the load op marked as volatile is not allowed
                     to be optimized in any way.
  }];
  let arguments = (ins AnyMemRef:$base,
                       RankedTensorOf<[I32, I64]>:$indices,
                       AnyTypeOf<[I32, I64]>:$burst_len,
                       Optional<RankedTensorOf<[I1]>>:$mask,
                       Optional<AnyRankedTensor>:$other,
                       TensorOrMemref:$dst,
                       OptionalAttr<HIVM_CacheModifierAttr>:$cache,
                       OptionalAttr<HIVM_EvictionPolicyAttr>:$evict,
                       OptionalAttr<BoolAttr>:$isVolatile);
  let results = (outs Optional<AnyRankedTensor>:$result);

  let assemblyFormat = [{
    `ins` `(` $base `:` type($base) `,` $indices `:` type($indices) `,`
    $burst_len `:` type($burst_len)
    (`,` $mask `:` type($mask)^)? (`,` $other `:` type($other)^)? `)`
    `outs` `(` $dst `:` type($dst) `)`
    attr-dict
    (`->` type($result)^)?
  }];

  let extraClassDeclaration = [{
    ::mlir::MutableOperandRange getDpsInitsMutable() {
      return getDstMutable();
    }
  }];

  let hasVerifier = 1;
}

//===----------------------------------------------------------------------===//
// LocalLoadOp
//===----------------------------------------------------------------------===//

def LocalLoadOp : HIVM_Op<"local_load", [
  DeclareOpInterfaceMethods<MemoryEffectsOpInterface>]> {
  let summary = [{
    Load a tensor from the unified buffer
  }];
  let description = [{
    This operation takes a source memory buffer from UB, and produces an output
    tensor by load data from the source.
    This operation is used only for scenarios where data is transferred from
    SIMD to SIMT.
  }];

  let arguments = (ins AnyMemRef:$addr);
  let results = (outs AnyRankedTensor:$result);
  let assemblyFormat = [{
    `ins` `(` $addr `:` type($addr) `)`
    attr-dict
    `->` type($result)
  }];
  let hasVerifier = 1;
}

//===----------------------------------------------------------------------===//
// ScatterStoreOp
//===----------------------------------------------------------------------===//

def ScatterStoreOp
    : HIVM_Op<
          "scatter_store",
          [HIVMCoreTypeInterface, VectorCoreTypeTrait, OpPipeInterface,
           SinglePipeOpTrait, OpPipeTrait<"PIPE::PIPE_V">,
           DestinationStyleOpInterface,
           DeclareOpInterfaceMethods<MemoryEffectsOpInterface>,
           DeclareOpInterfaceMethods<StoreLikeOpInterface>,
           SameVariadicOperandSize, AllElementTypesMatch<["base", "data"]>,
           AllRanksMatch<["indices", "data"]>,
           AllShapesMatch<["indices", "data"]>]> {
  let summary = [{
    Performs sparse memory storing with optional mask
  }];

  let description = [{
          This operation takes a source tensor and a tensor of offsets from UB,
    and stores elements from the source into the destination GM buffer
    at the specified offset positions. The operation supports masking to
    conditionally control which elements are stored.
    The meanings of the arguments are the same as these of the gather_load.
  }];
  let arguments = (ins RankedTensorOf<[I32, I64]>:$indices,
      AnyRankedTensor:$data, AnyTypeOf<[I32, I64]>:$burst_len,
      Optional<RankedTensorOf<[I1]>>:$mask, TensorOrMemref:$base,
      OptionalAttr<HIVM_CacheModifierAttr>:$cache,
      OptionalAttr<HIVM_EvictionPolicyAttr>:$evict);
  let results = (outs Optional<AnyRankedTensor>:$result);

  let assemblyFormat = [{
    `ins` `(` $indices `:` type($indices) `,`
    $data `:` type($data) `,` $burst_len `:` type($burst_len)
    (`,` $mask `:` type($mask)^)? `)`
    `outs` `(` $base `:` type($base) `)`
    attr-dict
    (`->` type($result)^)?
  }];

  let extraClassDeclaration = [{
    ::mlir::MutableOperandRange getDpsInitsMutable() {
      return getBaseMutable();
    }
  }];

  let hasVerifier = 1;
}

//===----------------------------------------------------------------------===//
// LocalStoreOp
//===----------------------------------------------------------------------===//

def LocalStoreOp : HIVM_Op<"local_store", [
  DeclareOpInterfaceMethods<MemoryEffectsOpInterface>]> {
  let summary = [{
    Store a tensor to the unified buffer
  }];
  let description = [{
    This operation takes a memory buffer from UB, and store a tensor to the
    buffer.
    This operation is used only for scenarios where data is transferred from
    SIMT to SIMD.
  }];

  let arguments = (ins AnyMemRef:$addr,
                       AnyRankedTensor:$data
  );
  let assemblyFormat = [{
    `ins` `(` $addr `:` type($addr) `,` $data `:` type($data) `)`
    attr-dict
  }];
  let hasVerifier = 1;
}

//===----------------------------------------------------------------------===//
// StrideLoadOp
//===----------------------------------------------------------------------===//

def StrideLoadOp : HIVM_StructuredOp<"stride_load",[
                            StaticMaxRankTrait<3>,
                            SinglePipeOpTrait,
                            OpPipeTrait<"PIPE::PIPE_V">,
                            VectorCoreTypeTrait,
                            SameVariadicOperandSize
                            ]> {
  let summary = [{
    Performs strided memory loading with scalar padding.
  }];

  let description = [{
    This operation takes a source GM buffer, one linear base offset,
    per-dimension physical strides, and logical valid element counts. It
    produces the destination tensor/memref by loading:

      dst[i, ...] = all(dim_index < numel[dim])
          ? src[offset + sum(dim_index * stride[dim])]
          : other

    The operation is intended for SIMT Stride Load. The current
    implementation supports 1D-3D.
  }];

  let arguments = (ins Arg<AnyMemRef, "source buffer", [MemRead]>:$src,
                       Arg<TensorOrMemref, "destination tensor or memref", [MemWrite]>:$dst,
                       AnyTypeOf<[I32, I64]>:$offset,
                       AnyType:$other,
                       Variadic<AnyTypeOf<[I32, I64]>>:$stride,
                       Variadic<AnyTypeOf<[I32, I64]>>:$numel
  );
  let results = (outs Optional<TensorOrMemref>:$result);

  let assemblyFormat = [{
      `ins` `(` $src `:` type($src) `)`
      `outs` `(` $dst `:` type($dst) `)`
      `offset` `(` $offset `:` type($offset) `)`
      `other` `(` $other `:` type($other) `)`
      `strides` `(` `[` $stride `:` type($stride) `]` `)`
      `numels` `(` `[` $numel `:` type($numel) `]` `)`
      attr-dict
      (`->` type($result)^)?
  }];

  let extraClassDeclaration = [{
      static StringRef getOpName() { return "stride_load"; }
      ::mlir::MutableOperandRange getDpsInitsMutable() {
          return getDstMutable();
      }
  }];

  let hasVerifier = 1;
}

//===----------------------------------------------------------------------===//
// StrideStoreOp
//===----------------------------------------------------------------------===//

def StrideStoreOp : HIVM_StructuredOp<"stride_store",[
                            StaticMaxRankTrait<3>,
                            SinglePipeOpTrait,
                            OpPipeTrait<"PIPE::PIPE_V">,
                            VectorCoreTypeTrait,
                            SameVariadicOperandSize
                            ]> {
  let summary = [{
    Performs strided memory storing.
  }];

  let description = [{
    This operation takes a destination GM buffer, a source tensor/memref,
    one linear base offset, per-dimension physical strides, and logical valid
    element counts. It stores source elements into:

      dst[offset + sum(dim_index * stride[dim])] = src[i, ...]

    for positions where all(dim_index < numel[dim]). The operation is intended
    for SIMT Stride Store. The current implementation supports 1D-3D.
  }];

  let arguments = (ins Arg<AnyMemRef, "destination buffer", [MemWrite]>:$dst,
                       Arg<TensorOrMemref, "source tensor or memref", [MemRead]>:$src,
                       AnyTypeOf<[I32, I64]>:$offset,
                       Variadic<AnyTypeOf<[I32, I64]>>:$stride,
                       Variadic<AnyTypeOf<[I32, I64]>>:$numel
  );

  let assemblyFormat = [{
      `ins` `(` $src `:` type($src) `)`
      `outs` `(` $dst `:` type($dst) `)`
      `offset` `(` $offset `:` type($offset) `)`
      `strides` `(` `[` $stride `:` type($stride) `]` `)`
      `numels` `(` `[` $numel `:` type($numel) `]` `)`
      attr-dict
  }];

  let extraClassDeclaration = [{
      static StringRef getOpName() { return "stride_store"; }
      ::mlir::MutableOperandRange getDpsInitsMutable() {
          return getDstMutable();
      }
  }];

  let hasVerifier = 1;
}

//===----------------------------------------------------------------------===//
// IndirectLoadOp
//===----------------------------------------------------------------------===//

def IndirectLoadOp : HIVM_StructuredOp<"indirect_load",[
                            StaticMaxRankTrait<5>,
                            SinglePipeOpTrait,
                            OpPipeTrait<"PIPE::PIPE_V">,
                            VectorCoreTypeTrait,
                            DeclareOpInterfaceMethods<MemoryEffectsOpInterface>,
                            AttrSizedOperandSegments
                            ]> {
  let summary = [{
    Performs indirect memory loading with masking and fallback values.
  }];

  let description = [{
    This operation takes a source memory buffer and a tensor of offsets,
    and produces an output tensor by gathering elements from the source
    at the specified offset positions. The operation supports masking
    and provides fallback values for masked-out positions.
    This operation supports 1D-5D.

    For each position in the output tensor:
      1D:
          dst[i] = mask[i] ? src[offsets[i]] : other[i]
      2D:
          dst[i][j] = mask[i][j] ? src[offsets[i][j]] : other[i][j]
      3D:
          dst[i][j][k] = mask[i][j][k] ? src[offsets[i][j][k]] : other[i][j][k]
      4D:
          dst[i][j][k][l] = mask[i][j][k][l] ? src[offsets[i][j][k][l]] : other[i][j][k][l]
      5D:
          dst[i][j][k][l][m] = mask[i][j][k][l][m] ? src[offsets[i][j][k][l][m]] : other[i][j][k][l][m]

    Where:
      - src: source memory buffer to load from
      - offsets: indices specifying positions in the source buffer
      - mask: boolean mask controlling which elements to load
      - other: fallback values used when mask is false
      - dst: destination tensor specifying output shape and type
      - isVolatile: defaults to true. TODO: set it to false only when analysis
        proves the indirect load's GM address cannot be written by any possible
        op.

    This operation is useful for sparse data access patterns and
    gather operations with conditional loading semantics.
  }];

  let arguments = (ins AnyMemRef:$src,
                       TensorOrMemref:$offsets,
                       TensorOrMemref:$dst,
                       Optional<TensorOrMemref>:$mask,
                       Optional<TensorOrMemref>:$other,
                       DefaultValuedAttr<BoolAttr, "true">:$isVolatile
  );
  let results = (outs Optional<TensorOrMemref>:$result);

  let assemblyFormat = [{
      `ins` `(` $src `:` type($src) `,` $offsets `:` type($offsets)
      (`,` $mask^ `:` type($mask))?
      (`,` $other^ `:` type($other))? `)`
      `outs` `(` $dst `:` type($dst) `)`
      attr-dict
      (`->` type($result)^)?
  }];

  let extraClassDeclaration = [{
      static StringRef getOpName() { return "indirect_load"; }
      ::mlir::MutableOperandRange getDpsInitsMutable() {
          return getDstMutable();
      }
  }];
  let hasVerifier = 1;
}

//===----------------------------------------------------------------------===//
// CustomOp
//===----------------------------------------------------------------------===//

class HIVM_CustomOp<string mnemonic, list<Trait> traits = []>
    : HIVM_StructuredOp<
          mnemonic,
          !listconcat([AttrSizedOperandSegments,
                       DeclareOpInterfaceMethods<MemoryEffectsOpInterface>,
                       DeclareOpInterfaceMethods<ExtraBufferOpInterface>,
                       DeclareOpInterfaceMethods<
                           HIVMStructuredOpInterface, ["getIteratorTypesArray",
                                                       "getIndexingMaps"]>,
                       DeclareOpInterfaceMethods<
                           HIVMInferCoreTypeInterface, ["inferCoreType"]>,
                       CustomLikeOpInterface,
                       // Flattening is driven by the user-declared
                       // `iterator_types` and `flatten_ranks` /
                       // `flatten_symbols`. See CustomOpFlatten.cpp.
                       DeclareOpInterfaceMethods<
                           FlattenInterface, ["getFlattened", "getLimitedAxes",
                                              "adjustTargetDimensions"]>],
                      traits)> {

  string customOpSummary = [{
    Custom operation is a generic op interface for users to write their own custom implementation.
    Scenarios:
      1. Existing operations could not fulfill the desired functionality.
      2. Existing operations could fulfill the functionality, but overall performance is not optimal.
      3. Desire for private operation.
  }];

  string customOpDescription = [{
    General interface for custom op, where:
      - name : unique op name.

               Note : there are names reserved for builtins, usually starts with "__builtin".
                      Compiler will link these builtins to self-contained template library,
                      which comes together within bishengir-compile.

                      For normal names/cases, user needs to specify implementation location/compilation command,
                      and all ther necessary informations.

      - inputs : input parameters.
      - outputs : output results, designated "init" operands, which act as initial values for the results
                  of the operation or the init locations to which the results of the op will be written.
  }];

  string customOpAttrsDescription = [{
    In order to adapt to future enhancements quickly and dynamically, custom op relies on attributes
    to retreive necessary information, required informations are:
      - CoreType : which core type to execute on, refer to TCoreTypeAttr.
      - VFMode   : which mode to run on vector units, refer to VFModeAttr.
                   Required when requiresVFMode() is true.
      - arg_attrs: optional per-operand attributes array. Each element is a dictionary
                   corresponding to one input or output operand. The `data_layout` key specifies
                   the memory layout of the buffer as a `#hivm.data_layout` attribute.

                   Example for a matrix multiplication (L1Mmad) with 5 inputs (A, B, C, transposeA, transposeB):
                   ```mlir
                   arg_attrs = [
                     {data_layout = #hivm.data_layout<Fractal>},   // Matrix A buffer
                     {data_layout = #hivm.data_layout<Fractal>},   // Matrix B buffer
                     {data_layout = #hivm.data_layout<dotC_ND>},   // Matrix C (accumulator) buffer
                     {},  // transposeA flag (no layout)
                     {}   // transposeB flag (no layout)
                   ]
                   ```

                   The data_layout describes the buffer's memory layout. Layout conversions
                   are inserted automatically by the compiler when needed.
  }];

  dag args = (ins StrAttr:$name, Variadic<AnyType>:$inputs,
      Variadic<AnyType>:$outputs, Variadic<AnyType>:$temp_buffers,
      UnitAttr:$no_side_effect);

  dag res = (outs Variadic<AnyType>:$results);

  code customOpBaseDecl = [{

      ::mlir::MutableOperandRange getDpsInitsMutable() {
          return getOutputsMutable();
      }

      std::optional<TCoreType> getCoreType() {
        if (const auto coreTypeAttr =
                getOperation()->template getAttrOfType<TCoreTypeAttr>(
                    TCoreTypeAttr::name)) {
          return coreTypeAttr.getTcoretype();
        }
        return {};
      }

      void setCoreType(TCoreType coreType) {
        getOperation()->setAttr(TCoreTypeAttr::name,
                                TCoreTypeAttr::get(getContext(), coreType));
      }

      std::optional<VFMode> getVFMode() {
        if (const auto vfModeAttr =
                getOperation()->template getAttrOfType<VFModeAttr>(
                    VFModeAttr::name)) {
          return vfModeAttr.getValue();
        }
        return {};
      }

      void setVFMode(VFMode vfMode) {
        getOperation()->setAttr(VFModeAttr::name,
                                VFModeAttr::get(getContext(), vfMode));
      }

      std::optional<InlineMode> getInlineMode() const {
        if (const auto inlineModeAttr =
            (*this)->template getAttrOfType<InlineModeAttr>(
              InlineModeAttr::name)) {
          return inlineModeAttr.getValue();
        }

        return {};
      }

      void setInlineMode(const InlineMode& inlineMode) {
        getOperation()->setAttr(InlineModeAttr::name,
            InlineModeAttr::get(getContext(), inlineMode));
      }

      static constexpr StringLiteral kGMAddrArgIndicesAttrName = "gm_addr_args_indices";

      std::optional<SmallVector<size_t>> getGMAddrArgsIndices() const {
        if (const auto indicesAttr =
            (*this)->template getAttrOfType<DenseI32ArrayAttr>(
              kGMAddrArgIndicesAttrName)) {
          SmallVector<size_t> res;
          for (int32_t i : indicesAttr.asArrayRef())
            res.emplace_back(static_cast<size_t>(i));
          return res;
        }

        return {};
      }

      void setGMAddrArgsIndices(const SmallVector<size_t>& indices) {
        SmallVector<int32_t> i32Indices;
        for (size_t i : indices)
          i32Indices.emplace_back(static_cast<int32_t>(i));
        getOperation()->setAttr(kGMAddrArgIndicesAttrName,
            DenseI32ArrayAttr::get(getContext(), i32Indices));
      }

      static constexpr StringLiteral kBuiltinGatherLoadName = "__builtin_gather_load";
      static constexpr StringLiteral kBuiltinIndexSelectName = "__builtin_index_select";
      static constexpr StringLiteral kBuiltinIndirectAtomicName = "__builtin_indirect_atomic";
      static constexpr StringLiteral kBuiltinOnlineSoftmaxNZName = "__builtin_online_softmax_nz";
      static constexpr StringLiteral kBuiltinHistogramName = "__builtin_histogram";
      static constexpr StringLiteral kBuiltinSparseGatherLoadToL1BufferName =
          "__builtin_sparse_gather_load_to_L1buffer";
      static constexpr StringLiteral kBuiltinProtonGetSysCntName =
          "__builtin_proton_get_sys_cnt";
      static constexpr StringLiteral kBuiltinProtonCircularStoreName =
          "__builtin_proton_circular_store";
      static constexpr StringLiteral kBuiltinProtonScopeBoundaryName =
          "__builtin_proton_scope_boundary";
      static constexpr StringLiteral kBuiltinProtonGetSysCntCubeName =
          "__builtin_proton_get_sys_cnt_cube";
      static constexpr StringLiteral kBuiltinProtonCircularStoreCubeName =
          "__builtin_proton_circular_store_cube";

      static constexpr StringLiteral kExtraAttrName = "extra_attr";

      StringAttr getExtraAttr() {
        return getOperation()->template getAttrOfType<StringAttr>(kExtraAttrName);
      }

      // Returns true when VFMode attribute must be present (see HIVMOps.cpp).
      bool requiresVFMode();

      bool isBuiltin() { return kBuiltins.contains(getName()); }

      static constexpr StringLiteral kExtraBuffersTypesName = "extra_buffers_types";
      static constexpr StringLiteral kExtraBuffersSizesName = "extra_buffers_sizes";
      static constexpr StringLiteral kIteratorTypesName = "iterator_types";
      static constexpr StringLiteral kIndexingMapName = "indexing_map";
      static constexpr StringLiteral kArgAttrsName = "arg_attrs";
      static constexpr StringLiteral kAlignDimName = "align_dim";
      static constexpr StringLiteral kMaxRankAttrName = "max_rank";
      static constexpr StringLiteral kInplaceOutsAttrName = "inplace_outs";
      static constexpr StringLiteral kInlineModeAttrName = "hivm.inline_mode";
      // Implementations for the ranks `hivm-flatten-ops` may collapse the op
      // to: `flatten_symbols[i]` is called once the operands have been
      // collapsed to rank `flatten_ranks[i]`. Ranks without an entry are never
      // produced; the op then keeps its rank and `symbol`.
      static constexpr StringLiteral kFlattenRanksAttrName = "flatten_ranks";
      static constexpr StringLiteral kFlattenSymbolsAttrName = "flatten_symbols";

      std::optional<int32_t>
      getInplaceInputIndexForOutput(int64_t outputIndex);

      bool isInplaceInputOperand(OpOperand &operand);

      int getMaxRank() {
        if (auto maxRankAttr =
                getOperation()->template getAttrOfType<IntegerAttr>(kMaxRankAttrName))
          return static_cast<int>(maxRankAttr.getValue().getSExtValue());

        static constexpr int defaultMaxRank = 5;
        return defaultMaxRank;
      }

      static constexpr StringLiteral kSymbolAttrName = "symbol";
        std::string getSymbol() {
            if (auto attr =
                getOperation()->template getAttrOfType<StringAttr>(kSymbolAttrName))
          return attr.str();
        if (isBuiltin())
          return "";
        emitOpError() << "Missing implementation function name";
        return "";
      }

      SmallVector<std::pair<Type, int64_t>> getExtraBuffersInfo() const;

  }];
}

def CustomOp : HIVM_CustomOp<"custom", [
    SinglePipeOpTrait, CustomLikeOpInterface,
]> {
  let summary = customOpSummary;

  let description = customOpDescription#customOpAttrsDescription#[{
      - Pipe     : which pipe to execute on, refer to PipeAttr.
      - inplace_outs : input-to-output storage binding.
  }];

  let arguments = args;
  let results = res;

  let extraClassDeclaration = customOpBaseDecl#[{
    PIPE getPipe();
    void setPipe(PIPE);

    /// Diagnose any required lowering before this op can become a library call.
    LogicalResult verifyLibraryCallPreconditions();

    // Builtins helpers
    struct BuiltinInfo {
      TCoreType coreType;
      PIPE pipe;
      // std::nullopt for cube-core builtins, which have no VF mode.
      std::optional<VFMode> vfMode;
      const SmallVector<size_t> gmAddrArgsIndices;
      std::optional<InlineMode> inlineMode = std::nullopt;
    };

    // Map <builtin in name> <-> {CORE_TYPE, PIPE, VF_MODE, gmAddrArgsIndices}
    static const DenseMap<StringRef, BuiltinInfo> kBuiltins;
  }];

  let hasVerifier = 1;
  let hasCustomAssemblyFormat = 1;
  let hasCanonicalizer = 1;

  let builders = [
      // Convenience builder with empty temp_buffers.
      OpBuilder<(ins "StringRef":$name, "ValueRange":$inputs,
          "ValueRange":$outputs), [{
      build($_builder, $_state, /*result=*/ outputs.getTypes(),
            StringAttr::get($_builder.getContext(), name),
            inputs, outputs,
            /*temp_buffers=*/ ValueRange{}, /*no_side_effect=*/ UnitAttr{});
    }]>];
}

//===----------------------------------------------------------------------===//
// IndirectStoreOp
// TODO: IndirectStoreOp will be not used, and will be removed in future.
//===----------------------------------------------------------------------===//

def IndirectStoreOp : HIVM_StructuredOp<"indirect_store",[
                            StaticMaxRankTrait<5>,
                            SinglePipeOpTrait,
                            OpPipeTrait<"PIPE::PIPE_V">,
                            VectorCoreTypeTrait,
                            DeclareOpInterfaceMethods<HIVMStructuredOpInterface,
                                     ["getIteratorTypesArray",
                                      "getIndexingMaps"]>,
                            DeclareOpInterfaceMethods<MemoryEffectsOpInterface>
                            ]> {
  let summary = [{
    Performs indirect memory storing with SIMT template.
  }];

  let description = [{
    This operation takes a source tensor and a tensor of offsets from UB,
    and stores elements from the source into the destination GM buffer
    at the specified offset positions with SIMT template. The operation
    supports masking to conditionally control which elements are stored.
    This operation supports 1D-5D.

    For each position in the source tensor:
      1D:
          if (mask[i]) dst[offsets[i]] = src[i]
      2D:
          if (mask[i][j]) dst[offsets[i][j]] = src[i][j]
      3D:
          if (mask[i][j][k]) dst[offsets[i][j][k]] = src[i][j][k]
      4D:
          if (mask[i][j][k][l]) dst[offsets[i][j][k][l]] = src[i][j][k][l]
      5D:
          if (mask[i][j][k][l][m]) dst[offsets[i][j][k][l][m]] = src[i][j][k][l][m]

    Where:
      - src: source tensor containing values to store from UB
      - offsets: indices specifying positions in the destination buffer
      - dst: destination memory buffer to store into GM
      - mask: optional boolean mask controlling which elements to store

    When no mask is provided, all elements from the source tensor are stored
    to the corresponding offset positions in the destination buffer.
  }];

  let arguments = (ins AnyMemRef:$dst,
                       TensorOrMemref:$offsets,
                       TensorOrMemref:$src,
                       Optional<TensorOrMemref>:$mask
  );

  let assemblyFormat = [{
      `ins` `(` $src `:` type($src) `,` $offsets `:` type($offsets)
      (`,` $mask^ `:` type($mask))? `)`
      `outs` `(` $dst `:` type($dst) `)`
      attr-dict
  }];

  let extraClassDeclaration = [{
      static StringRef getOpName() { return "indirect_store"; }
      ::mlir::MutableOperandRange getDpsInitsMutable() {
          return getDstMutable();
      }
  }];

  let hasVerifier = 1;
}

//===----------------------------------------------------------------------===//
// GatherTOp
//===----------------------------------------------------------------------===//

def GatherTOp : HIVM_Op<"gatherT",[
                            StaticMaxRankTrait<5>,
                            SameVariadicOperandSize,
                            DestinationStyleOpInterface,
                            OpPipeInterface,
                            SinglePipeOpTrait, OpPipeTrait<"PIPE::PIPE_V">,
                            HIVMCoreTypeInterface, VectorCoreTypeTrait,
                            DeclareOpInterfaceMethods<MemoryEffectsOpInterface>
                            ]> {
  let summary = [{
    Gather operation that selects elements from the input tensor based on index tensor along a specified axis.
  }];

  let description = [{
    This operation takes a source memory GM buffer and a UB tensor of index,
    and produces an output UB tensor by gathering elements from the source
    at the index positions with offsets. This operation supports 1D-5D.

    For each position in the output tensor:
      1D:
        dst[i] = src[index[i]]
      2D:
        dim=0:
          dst[i][j] = src[index[i][j]][j]
        dim=1:
          dst[i][j] = src[i][index[i][j]]
      3D:
        dim=0:
          dst[i][j][k] = src[index[i][j][k]][j][k]
        dim=1:
          dst[i][j][k] = src[i][index[i][j][k]][k]
        dim=2:
          dst[i][j][k] = src[i][j][index[i][j][k]]

    Where:
      - src : source memory GM buffer
      - index: UB tensor specifying the position in the src
      - dst : destination UB tensor specifying output shape and type
      - bound : size of the gather dim
      - dim : dimensions for the gather operation.
      - src_stride : stride of the source tensor.
      - index_shape : shape of the index tensor.
      - offsets : offset in the dst buffer
  }];

  let arguments = (ins AnyMemRef:$src,
                       TensorOrMemref:$index,
                       TensorOrMemref:$dst,
                       AnyTypeOf<[I32, I64]>:$bound,
                       AnyTypeOf<[I32, I64]>:$dim,
                       Variadic<AnyTypeOf<[I32, I64]>>:$src_stride,
                       Variadic<AnyTypeOf<[I32, I64]>>:$index_shape,
                       Variadic<AnyTypeOf<[I32, I64]>>:$offsets
  );
  let results = (outs Optional<TensorOrMemref>:$result);

  let assemblyFormat = [{
    `ins` `(` $src `:` type($src) `,`
    $index `:` type($index) `,`
    $bound `:` type($bound) `,`
    $dim `:` type($dim) `,`
    `[` $src_stride `:` type($src_stride) `]` `,`
    `[` $index_shape `:` type($index_shape) `]` `,`
    `[` $offsets `:` type($offsets) `]` `)`
    `outs` `(` $dst `:` type($dst) `)`
    attr-dict
    (`->` type($result)^)?
  }];

  let extraClassDeclaration = [{
      static StringRef getOpName() { return "gather_out_to_ub"; }
      ::mlir::MutableOperandRange getDpsInitsMutable() {
          return getDstMutable();
      }
  }];
}

//===----------------------------------------------------------------------===//
// IndexPutOp
//===----------------------------------------------------------------------===//

def IndexPutOp : HIVM_Op<"index_put",[
                            StaticMaxRankTrait<5>,
                            SameVariadicOperandSize,
                            DestinationStyleOpInterface,
                            OpPipeInterface,
                            SinglePipeOpTrait, OpPipeTrait<"PIPE::PIPE_V">,
                            HIVMCoreTypeInterface, VectorCoreTypeTrait,
                            DeclareOpInterfaceMethods<MemoryEffectsOpInterface>
                            ]> {
  let summary = [{
    IndexPut operation that assigns values to specified positions in the destination tensor with SIMT template.
  }];

  let description = [{
    This operation IndexPut assigns values from the value UB tensor
    to the dst GM buffer at positions with offsets specified by the index UB tensor
    along the specified scatter dimension with SIMT template. This operation supports 2D-5D.

    For each position in the destination tensor:
    2D:
      for dim = 0:
      dst[index[i]][offset[1] + j] = value[i][j]
    3D:
      for dim = 0:
      dst[index[i]][offset[1] + j][offset[2] + k] = value[i][j][k]
      for dim = 1:
      dst[offset[0] + i][index[j]][offset[2] + k] = value[i][j][k]
    4D:
      for dim = 0:
      dst[index[i]][offset[1] + j][offset[2] + k][offset[3] + l] = value[i][j][k][l]
      for dim = 1:
      dst[offset[0] + i][index[j]][offset[2] + k][offset[3] + l] = value[i][j][k][l]
      for dim = 2:
      dst[offset[0] + i][offset[1] + j][index[k]][offset[3] + l] = value[i][j][k][l]

    Where:
      - dst : the pointer of destination tensor on GM.
      - index:  the index tensor tile pointer on UB specifying positions in the destination tensor.
                must not be repeated.
                must contain valid indices within the bounds of
                the destination tensor along the specified scatter_dim.
      - value : value tile pointer on UB.
      - scatter_dim : the gather dimension on which index is applied.
      - bound : upper bound of index value.
      - end_offset : end offsets of the value tile, end offset of index tile is No.'dim' value in the tuple.
      - dst_shape : start offsets of the value tile, end offset of index tile is No.'dim' value in the tuple.
      - dst_offset : the stride of target global tensor.
  }];

  let arguments = (ins AnyMemRef:$dst,
                       TensorOrMemref:$index,
                       TensorOrMemref:$value,
                       AnyTypeOf<[I32, I64]>:$scatter_dim,
                       AnyTypeOf<[I32, I64]>:$bound,
                       Variadic<AnyTypeOf<[I32, I64]>>:$end_offset,
                       Variadic<AnyTypeOf<[I32, I64]>>:$start_offset,
                       Variadic<AnyTypeOf<[I32, I64]>>:$dst_stride
  );

  let assemblyFormat = [{
    `ins` `(` $dst `:` type($dst) `,`
    $index `:` type($index) `,`
    $value `:` type($value) `,`
    $scatter_dim `:` type($scatter_dim) `,`
    $bound `:` type($bound) `,`
    `[` $end_offset `:` type($end_offset) `]` `,`
    `[` $start_offset `:` type($start_offset) `]` `,`
    `[` $dst_stride `:` type($dst_stride) `]` `)`
    attr-dict
  }];

  let extraClassDeclaration = [{
      static StringRef getOpName() { return "index_put"; }
      ::mlir::MutableOperandRange getDpsInitsMutable() {
          return getDstMutable();
      }
  }];
}

//===----------------------------------------------------------------------===//
// ScatterTOp
//===----------------------------------------------------------------------===//

def ScatterTOp : HIVM_Op<"scatterT",[
                            StaticMaxRankTrait<5>,
                            DestinationStyleOpInterface,
                            OpPipeInterface,
                            SinglePipeOpTrait, OpPipeTrait<"PIPE::PIPE_V">,
                            HIVMCoreTypeInterface, VectorCoreTypeTrait,
                            DeclareOpInterfaceMethods<MemoryEffectsOpInterface>,
                            AttrSizedOperandSegments
                            ]> {
  let summary = [{
    Scatter operation writes all values from the tensor value into dst at the indices specified in the index_tile
    tensor with SIMT template.
  }];

  let description = [{
    This operation Scatter assigns values from the UB tensor to the dst GM buffer at positions with offsets specified
    by the index_tile UB tensor with SIMT template. This operation supports 2D-5D.

    Using 3D as an example:
    for dim = 0:
    Dst[index_tile[i][j][k]][j][k] = value[i][j][k]
    for dim = 1:
    Dst[i][index_tile[i][j][k]][k] = value[i][j][k]
    for dim = 2:
    Dst[i][j][index_tile[i][j][k]] = value[i][j][k]

    Where:
      - dst : the base pointer of destination tensor GM memory buffer.
      - value : value tensor from UB to store.
      - index_tile: index tensor from UB specifying positions in the destination tensor.
                    should not be repeated.
      - index_boundary: upper bound of index
      - dim: dimension along which the assignment operation is performed.
      - dst_stride: tuple of destination strides
      - index_shape: shape of the index tensor
      - offsets: tuple of offsets on all dims of the index tile
  }];

  let arguments = (ins AnyMemRef:$dst,
                       TensorOrMemref:$value,
                       TensorOrMemref:$index_tile,
                       AnyTypeOf<[I32, I64]>:$index_boundary,
                       AnyTypeOf<[I32, I64]>:$dim,
                       Variadic<AnyTypeOf<[I32, I64]>>:$dst_stride,
                       Variadic<AnyTypeOf<[I32, I64]>>:$index_shape,
                       Variadic<AnyTypeOf<[I32, I64]>>:$offsets
  );

  let assemblyFormat = [{
      `ins` `(` $dst `:` type($dst) `,`
      $value `:` type($value)`,`
      $index_tile `:` type($index_tile)`,`
      $index_boundary `:` type($index_boundary)`,`
      $dim `:` type($dim)`,`
      `[` $dst_stride `:` type($dst_stride) `]` `,`
      `[` $index_shape `:` type($index_shape) `]` `,`
      `[` $offsets `:` type($offsets) `]` `)`
      attr-dict
  }];

  let extraClassDeclaration = [{
      static StringRef getOpName() { return "scatter_ub_to_out"; }
      ::mlir::MutableOperandRange getDpsInitsMutable() {
          return getDstMutable();
      }
  }];

  let hasVerifier = 1;
}

def CustomMacroOp : HIVM_CustomOp<"custom_macro", [MacroOpTrait, CustomLikeOpInterface]> {
  let summary = customOpSummary;

  let description = customOpDescription#customOpAttrsDescription#[{
      - InPipe   : which input pipe to execute on, refer to PipeAttr.
      - OutPipe  : which output pipe to execute on, refer to PipeAttr.
      - sync_event_slots : optional (set_pipe, wait_pipe, macro_sync) slots for
                           synchronization. macro_sync is `internal` when the
                           macro only needs a GraphSyncSolver-allocated event id
                           without boundary set_flag/wait_flag injection
                           (default), `wait` when the kernel calls wait_flag on
                           the slot, or `set` when it calls set_flag. set_pipe
                           and wait_pipe are required for `wait`/`set` and
                           optional for `internal`. An optional event field pins
                           a static event id.
      - sync_related_args : i64 operands filled by GraphSyncSolver, one per
                            sync_event_slots entry.
  }];

  let arguments = (ins StrAttr:$name, Variadic<AnyType>:$inputs,
      Variadic<AnyType>:$outputs, Variadic<AnyType>:$temp_buffers,
      Arg<Variadic<I64>, [{
        i64 operands passed to the custom macro kernel for synchronization.
        GraphSyncSolver fills one operand per sync_event_slots entry.
      }]>:$sync_related_args,
      UnitAttr:$no_side_effect);
  let results = res;

  let extraClassDeclaration = customOpBaseDecl#[{
    static constexpr StringLiteral inPipeName = "hivm.pipe_in";
    static constexpr StringLiteral outPipeName = "hivm.pipe_out";
    static constexpr StringLiteral kSyncEventSlotsName = "sync_event_slots";

    PIPE getInPipe();
    void setInPipe(PIPE);

    PIPE getOutPipe();
    void setOutPipe(PIPE);

    int getNumSyncRelatedArgs();
    SmallVector<SyncEventSlotAttr> getUserSyncEventSlots() const;
    SmallVector<SyncEventSlotAttr> getSyncEventSlots();
    // Returns a user-pinned event id for (setPipe, waitPipe) when the matching
    // sync_event_slots entry carries an optional #hivm.event<...> attribute.
    std::optional<int64_t> getUserPinnedEventId(PIPE setPipe, PIPE waitPipe) const;
    void ensureSyncRelatedArgsFilled(PatternRewriter &rewriter);
    SmallVector<Value> getLibraryCallOperands(PatternRewriter &rewriter);

    // Reserved for future __builtin.* custom macros (see CustomOp::kBuiltins).
    struct BuiltinInfo {
      TCoreType coreType;
      PIPE inPipe;
      PIPE outPipe;
      // std::nullopt for cube-core builtins, which have no VF mode.
      std::optional<VFMode> vfMode;
      const SmallVector<size_t> gmAddrArgsIndices;
    };

    // Map <builtin in name> <-> {CORE_TYPE, IN_PIPE, OUT_PIPE, VF_MODE, gmAddrArgsIndices}
    static const DenseMap<StringRef, BuiltinInfo> kBuiltins;
  }];

  let hasVerifier = 1;
  let hasCustomAssemblyFormat = 1;
  let hasCanonicalizer = 1;

  let builders = [OpBuilder<(ins "StringRef":$name, "ValueRange":$inputs,
                            "ValueRange":$outputs), [{
      build($_builder, $_state, /*result=*/ outputs.getTypes(),
            StringAttr::get($_builder.getContext(), name),
            inputs, outputs,
            /*temp_buffers=*/ ValueRange{},
            /*sync_related_args=*/ ValueRange{},
            /*no_side_effect=*/ UnitAttr());
    }]>];
}

def MultiBufferCounterOp : HIVM_Op<"multi_buffer_counter"> {
  let summary = "Materialized multi-buffer loop counter anchor.";
  let description = [{
    This op anchors the per-iteration multi-buffer counter for an scf.for or
    scf.while loop. It is introduced by MultiBufferLoopAdapter and shared by
    all consumers that need slot rotation. A later lowering pass rewrites it to
    a function-scoped memref.alloca counter plus a body-head load and body-tail
    increment/store.
  }];
  let results = (outs I64:$counter);
  let assemblyFormat = "attr-dict `->` type($counter)";
}

// Shared Scalar state is externally updated. Conservatively model read/write
// effects even on get so CSE/LICM cannot merge or speculate volatile queries.
class TcbPoolOp<string mnemonic, list<Trait> traits = []>
    : HIVM_Op<mnemonic, !listconcat([
        MemoryEffects<[MemRead, MemWrite]>, HIVMCoreTypeInterface,
        OpPipeInterface, SinglePipeOpTrait, OpPipeTrait<"PIPE::PIPE_S">
      ], traits)> {
  let hasVerifier = 1;
}

def TcbPoolInitOp : TcbPoolOp<"experimental.tcb_pool_init", [CubeCoreTypeTrait]> {
  let summary = "Initialize the shared TCB pool and reserved synchronization IDs";
  let description = [{
    Initialize the shared pool metadata in SSBUF. slot_bytes specifies the
    size of each UB slot in bytes, and slot_count specifies the number of slots.
    slots_per_buffer contains the number of contiguous slots required by each
    of the two queues. search_begin and search_end specify each queue's
    half-open search range in slot indices. Full-pool ranges provide shared
    allocation; disjoint ranges provide partitioned allocation.

    Each set bit in flag_mask reserves the corresponding ID in [0,15]. The
    release queue depth is popcount(flag_mask), and each address queue has
    depth three. Initialization marks all slots and reserved IDs free and
    resets the release counters and the address indices for Cube and both AIVs.
    The caller completes previous pool users before initialization and makes
    the initialized metadata visible to both AIVs before use.
  }];
  let arguments = (ins MemRefRankOf<[I32], [1]>:$metadata,
                       I32Attr:$slot_bytes, I32Attr:$slot_count,
                       DenseI32ArrayAttr:$slots_per_buffer,
                       DenseI32ArrayAttr:$search_begin,
                       DenseI32ArrayAttr:$search_end,
                       I32Attr:$flag_mask);
  let assemblyFormat = "$metadata attr-dict `:` type($metadata)";

}

def TcbPoolAllocOp : TcbPoolOp<"experimental.tcb_pool_alloc", [CubeCoreTypeTrait]> {
  let summary = "Allocate contiguous UB slots and a synchronization ID";
  let description = [{
    Allocate contiguous slots within the search range of segment 0 or 1 and
    reserve a free synchronization ID. Reclaim allocations in AIV0 feedback
    order as needed. Return the absolute UB byte address and ID, write
    {startSlot, id} to the segment's address queue, and advance Cube's index.

    pool is a planned contiguous i8 UB pointer_cast. Its slot geometry and
    queue search ranges are configured by experimental.tcb_pool_init. The
    caller protects each address entry until both AIVs have read it and
    publishes allocation progress after issuing FIX and the FIX-to-Vector
    notification with the returned ID.
  }];
  let arguments = (ins MemRefRankOf<[I32], [1]>:$metadata,
                       MemRefRankOf<[I8], [1]>:$pool,
                       I32Attr:$segment);
  let results = (outs I64:$address, I32:$id);
  let assemblyFormat = [{
    $metadata `,` $pool attr-dict `:` type($metadata) `,` type($pool) `->` `(` type($address) `,` type($id) `)`
  }];
}

def TcbPoolGetOp : TcbPoolOp<"experimental.tcb_pool_get", [VectorCoreTypeTrait]> {
  let summary = "Read a TCB descriptor and publish AIV0 issue feedback";
  let description = [{
    Read the next address entry for segment 0 or 1 and return the absolute UB
    byte address and synchronization ID. Each AIV advances its own index for
    the segment. AIV0 also appends {segment, startSlot, id} to the release queue
    and advances its tail; AIV1 updates only its address index.

    The caller invokes get after Cube publishes the corresponding allocation.
    Each AIV uses the returned ID for the FIX-to-Vector data synchronization
    and the Vector-to-FIX completion notification. Release feedback records
    descriptor consumption; completion is tracked by these notifications.
  }];
  let arguments = (ins MemRefRankOf<[I32], [1]>:$metadata,
                       MemRefRankOf<[I8], [1]>:$pool,
                       I32Attr:$segment);
  let results = (outs I64:$address, I32:$id);
  let assemblyFormat = [{
    $metadata `,` $pool attr-dict `:` type($metadata) `,` type($pool) `->` `(` type($address) `,` type($id) `)`
  }];
}

def TcbPoolReleaseOp : TcbPoolOp<"experimental.tcb_pool_release", [CubeCoreTypeTrait]> {
  let summary = "Release all remaining TCB allocations";
  let description = [{
    Reclaim all remaining allocations in AIV0 feedback order, including
    feedback published by subsequent gets. For each allocation, enqueue FIX
    synchronization for both AIV completion notifications, mark its slots
    free, and return its ID to the free bitmap. Finish when all reserved IDs
    have been returned.

    The caller stops allocation before release and keeps the remaining gets
    eligible to execute. Release enqueues completion synchronization on FIX;
    the caller completes the pipeline before resetting the pool metadata.
    Release counters remain within their range for one pool lifetime.
  }];
  let arguments = (ins MemRefRankOf<[I32], [1]>:$metadata);
  let assemblyFormat = "$metadata attr-dict `:` type($metadata)";
}

class HIVM_UBSortOp<string mnemonic> : HIVM_Op<mnemonic, [
    OpPipeInterface, SinglePipeOpTrait, OpPipeTrait<"PIPE::PIPE_V">,
    HIVMCoreTypeInterface, VectorCoreTypeTrait, DestinationStyleOpInterface]> {
  let extraClassDeclaration = [{
    MutableOperandRange getDpsInitsMutable() {
      // The destination and any following scratch buffer are DPS inits.
      unsigned first = getDstMutable().getOperandNumber();
      return MutableOperandRange(getOperation(), first, getNumOperands() - first);
    }
  }];
  let hasVerifier = 1;

  string sortRequirements = [{

    Operands must be disjoint, contiguous, statically sized rank-one UB
    memrefs with nonnegative static offsets. Bases and offsets must be
    32-byte aligned unless specified otherwise. Scores must be NaN-free.
    Equal scores, including signed zeros, may be reordered.
    Execution uses `PIPE_V` outside register vector functions on C310 and 920R1.
  }];
}

def VBS32Op : HIVM_UBSortOp<"vbs32"> {
  let summary = "Sort UB pairs by descending score in independent blocks of 32";
  let description = [{
    Sorts N scores with their i32 index payloads into N / 32 independent
    runs. N must be a positive multiple of 32. The index buffer holds at
    least N entries. Large inputs are processed in batches without merging.

    The output uses the score type and holds at least 4 * N f16 elements
    or 2 * N f32 elements. Each eight-byte pair stores the score at byte
    zero and the original i32 index bits at byte four. FP16 reserves bytes
    two and three.
  }]#sortRequirements;
  let arguments = (ins Arg<AnyMemRef, "scores", [MemRead]>:$scores,
                       Arg<AnyMemRef, "indices", [MemRead]>:$indices,
                       Arg<AnyMemRef, "pair output", [MemWrite]>:$dst);
  let assemblyFormat = "$scores `,` $indices `into` $dst attr-dict `:` "
                       "type($scores) `,` type($indices) `,` type($dst)";
}

def MergeSortOp : HIVM_UBSortOp<"mergesort"> {
  let summary = "Merge one stage of descending score/payload runs in UB";
  let description = [{
    Merges adjacent descending runs of `run_size` pairs (1 to 4095) in the
    `vbs32` layout. Two or three runs produce one run. Larger inputs must
    contain complete groups of four runs and produce one run per group.

    The source shape determines the number of valid pairs N. It must contain
    exactly 4 * N f16 elements or 2 * N f32 elements. For a larger buffer,
    pass a subview containing only the valid pairs. The source may start on
    any eight-byte pair boundary.

    The destination shape specifies capacity. It must use the same storage
    type as the source and hold at least N pairs. Only the first N pairs
    are written.
  }]#sortRequirements;
  let arguments = (ins Arg<AnyMemRef, "input pairs", [MemRead]>:$src,
                       Arg<AnyMemRef, "output pairs", [MemWrite]>:$dst,
                       I64Attr:$run_size);
  let assemblyFormat = "$src `into` $dst `run_size` `=` $run_size "
                       "attr-dict `:` type($src) `,` type($dst)";
}

def VSortPairsOp : HIVM_UBSortOp<"vsort_pairs"> {
  let summary = "Sort FP16 or FP32 scores and opaque i32 payloads in UB";
  let description = [{
    Sorts N scores and their i32 payloads in descending score order using
    `vbs32` blocks and successive merge stages. N is a multiple of 32 in
    [32, 8192]. Input and output buffers follow the `vbs32` layout.

    Scratch holds at least 2 * N i32 words for either precision. It is a
    read/write workspace and a DPS init alongside the destination.
  }]#sortRequirements;
  let arguments = (ins Arg<AnyMemRef, "scores", [MemRead]>:$scores,
                       Arg<AnyMemRef, "index payloads", [MemRead]>:$indices,
                       Arg<AnyMemRef, "sorted pairs", [MemWrite]>:$dst,
                       Arg<AnyMemRef, "workspace", [MemRead, MemWrite]>:$scratch);
  let assemblyFormat = "`ins` `(` $scores `,` $indices `:` type($scores) `,` type($indices) `)` "
                       "`outs` `(` $dst `:` type($dst) `)` "
                       "`scratch` `(` $scratch `:` type($scratch) `)` attr-dict";
}

#endif // BISHENGIR_DIALECT_HIVM_IR_HIVMOPS_TD
