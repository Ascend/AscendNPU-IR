//===- HIVMDMAOps.td - HIVM dialect DMA operations ---------*- tablegen -*-===//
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
// This is the definition file for HIVM dialect data movement action
// (DMA) operations.
//
//===----------------------------------------------------------------------===//

#ifndef BISHENGIR_DIALECT_HIVM_IR_HIVMDMAOPS_TD
#define BISHENGIR_DIALECT_HIVM_IR_HIVMDMAOPS_TD

include "bishengir/Dialect/HIVM/IR/HIVMBase.td"
include "bishengir/Dialect/HIVM/IR/HIVMAttrs.td"
include "bishengir/Dialect/HIVM/IR/HIVMInterfaces.td"
include "bishengir/Dialect/HIVM/IR/HIVMTraits.td"
include "bishengir/Dialect/HIVM/Interfaces/OpLayoutInterface.td"

include "mlir/Interfaces/InferTypeOpInterface.td"
include "mlir/Interfaces/SideEffectInterfaces.td"
include "mlir/Interfaces/ViewLikeInterface.td"
include "bishengir/Interfaces/CopyOpInterface.td"

//===----------------------------------------------------------------------===//
// HIVM DMA Operations.
//===----------------------------------------------------------------------===//

class HIVM_DmaOp<string mnemonic, list<Trait> traits = []> :
  HIVM_StructuredOp<mnemonic, !listconcat(
    [AlwaysSpeculatable,
     DeclareOpInterfaceMethods<HIVMStructuredOpInterface,
       ["getIteratorTypesArray"]>,
     DeclareOpInterfaceMethods<CopyOpInterface>
    ],
    traits)> {
  code DmaOpBaseDecl = [{
    ShapedType getSrcOperandType() {
      return cast<ShapedType>(getSrc().getType());
    }
    ShapedType getDstOperandType() {
      return cast<ShapedType>(getDst().getType());
    }
    // Implement functions necessary for DestinationStyleOpInterface.
    ::mlir::MutableOperandRange getDpsInitsMutable() {
      return getDstMutable();
    }
  }] # opNameDeclaration;

  // Keep the cache hint in attr-dict. Adding an ODS attribute would change
  // the positional bytecode properties of existing loads and stores.
  code DmaL2CacheModeDecl = [{
    static constexpr llvm::StringLiteral kL2CacheModeAttrName = "l2_cache_mode";

    IntegerAttr getL2CacheModeAttr() {
      return (*this)->getAttrOfType<IntegerAttr>(kL2CacheModeAttrName);
    }
  }];
}

def LoadOp
    : HIVM_DmaOp<
          "load",
          [AttrSizedOperandSegments, SinglePipeOpTrait,
           OpPipeTrait<"PIPE::PIPE_MTE2">,
           DeclareOpInterfaceMethods<
               HIVMInferCoreTypeInterface, ["inferCoreType"]>,
           // Will automatically use the default uniform reassociation impl
           UniformReassociationFlattenTrait,
           DeclareOpInterfaceMethods<FlattenInterface, ["getLimitedAxes"]>,
           // TODO: Use trait to avoid writing duplicate type constraints
           OperElemTypeConstraints<[0], [
#ifdef BSPUB_DAVINCI_BISHENGIR
               HiF8,
#endif
               F8E4M3FN, F8E5M2, I1, I8, UI8, I16,
               UI16, F16, BF16, I32, UI32, F32, F64,
               UI64, I64]>,
           DeclareOpInterfaceMethods<
               BiShengIRAggregatedOpInterface, ["decomposeOperation",
                                                "getDecomposePhase"]>,
           DeclareOpInterfaceMethods<
               HIVMStructuredOpInterface, ["getIndexingMaps"]>,
]> {
  let summary = "HIVM data load operation";
  let description = [{
    Loads the data from the global memory to the local buffer.
    Currently only support loading to the unified buffer.

    Examples:
    ```mlir
    hivm.load ins(%src : memref<16x16xf16, #hivm.address_space<gm>>) outs(%dst : memref<16x16xf16, #hivm.address_space<ub>>)
    ```

    Constraints:
    - `src` and `dst` have the same element type and the same rank.
    - `pad_value`, if set, has the same element type as `src` and `dst`.
    - `src` and `dst` agree on every axis that is neither listed in
      `broadcast_axes` nor the padded last destination axis.
    - A listed `broadcast_axes` axis has extent 1 in `src` and may be larger
      in `dst`.
    - `left_padding_num` and `right_padding_num` are nonnegative; in the
      in-row form `lp + W + rp` must equal the last destination extent.
    - Padding written inside the row is only lowered by the A6 templates;
      every other padded load keeps the legacy destination-anchored form.

    ### Padding forms
    The two forms differ in where the pad elements go and in who decides the
    counts.

    Legacy, any architecture: the pad elements are written outside the
    destination view. `left_padding_num` moves the write origin back to
    `dst.offset - lp`, so it also has to pull that origin onto a 32-byte block,
    and the right padding is derived from the alignment of the row end. The
    destination extent does not include either pad, so it may stay equal to the
    source extent or be wider; the side without an operand absorbs the
    difference.

    In-row, A6 only: the pad elements are part of the destination row, so
    `D = lp + W + rp`. The row is written exactly as declared and its end does
    not have to fall on a 32-byte boundary. This form is selected when the
    target is A6 and `right_padding_num` is present, including an explicit
    zero. Without that operand the legacy form is used. An omitted left count
    reads as zero; canonicalization preserves the explicit right operand.

    ### Attributes
    #### `broadcast_axes`
    Fuses the "load the unit source, then replicate it" pair into one
    transfer: `src` has extent 1 on every listed axis and `dst` is larger
    there, all other axes match. It is a descriptor property, not a shape
    relaxation, so `src` keeps a legal layout and no zero stride is built.
    Rank-2/3 memref GM->UB transfers; i8/i16/i32, f16/bf16/f32 and the FP8
    carriers. Rows and planes must not overlap, the last axis is contiguous,
    offsets are nonnegative, and dynamic extents need bounded static-backed
    views.

    #### `left_padding_num`
    Legacy form: the distance the write origin is moved back,
    `dst.offset - lp`, so the pad lands outside the view and the origin stays
    block aligned. In-row form: the number of pad elements at the start of the
    row. Both accept a nonnegative index operand, and an omitted left count
    reads as zero in the in-row form.

    #### `right_padding_num`
    Only the in-row form uses it, where it closes the row,
    `D = lp + W + rp`. A padded load without this operand is lowered by the
    legacy templates and derives its right padding from the row-end alignment.

    ```mlir
    // legacy: lp moves the origin back, right padding is derived
    hivm.hir.load ins(%src : memref<1x16xf32, #hivm.address_space<gm>>)
                  outs(%dst : memref<1x16xf32, #hivm.address_space<ub>>)
                  pad_mode = <PadValue> pad_value = %pad : f32
                  left_padding_num = %lp : index
    ```

    ```mlir
    // in-row on A6: D = lp + W + rp
    hivm.hir.load ins(%src : memref<1x3xf32, #hivm.address_space<gm>>)
                  outs(%dst : memref<1x6xf32, #hivm.address_space<ub>>)
                  pad_mode = <PadValue> pad_value = %pad : f32
                  left_padding_num = %lp : index
                  right_padding_num = %rp : index
    ```

    With lp = 2, rp = 1 and W = 3 the destination row becomes
    `[pad pad a0 a1 a2 pad]`, because `D = 2 + 3 + 1 = 6`.

    For Ascend950 GM-to-UB buffer loads, `l2_cache_mode : i32`
    explicitly selects the MTE2 descriptor cache field (0, 1, 2, 4, 5 or 6).
    It takes precedence over `eviction_policy`; without a raw mode, the
    existing eviction policy applies (default 0).
  }];
  let arguments = (ins TensorOrMemref:$src, TensorOrMemref:$dst,
      OptionalAttr<HIVM_PadModeAttr>:$pad_mode, Optional<AnyType>:$pad_value,
      Optional<Index>:$left_padding_num, Optional<AnyType>:$right_padding_num,
      DefaultValuedOptionalAttr<BoolAttr, "false">:$init_out_buffer,
      Optional<AnyType>:$init_condition,
      DefaultValuedOptionalAttr<BoolAttr,
                                "false">:$may_implicit_transpose_with_last_axis,
      OptionalAttr<HIVM_EvictionPolicyAttr>:$eviction_policy,
      OptionalAttr<DenseI64ArrayAttr>:$broadcast_axes,
      DefaultValuedOptionalAttr<
                       HIVM_TCoreTypeAttr,
                       "::mlir::hivm::TCoreType::CUBE_OR_VECTOR">:$tcoretype,
      OptionalAttr<UnitAttr>:$pre_alloc);
  let results = (outs Optional<AnyRankedTensor>:$result_tensor);
  let builders = [
    OpBuilder<(ins "TypeRange":$res, "Value":$src, "Value":$dst)>,
    OpBuilder<(ins "TypeRange":$res, "Value":$src, "Value":$dst,
                   "Value":$left_padding_num)>,
    OpBuilder<(ins "TypeRange":$res, "Value":$src, "Value":$dst,
                   "hivm::PadModeAttr":$pad_mode, "Value":$pad_value)>,
    OpBuilder<(ins "TypeRange":$res, "Value":$src, "Value":$dst,
                   "hivm::PadModeAttr":$pad_mode, "Value":$pad_value,
                   "Value":$left_padding_num)>,
    OpBuilder<(ins "TypeRange":$res, "Value":$src, "Value":$dst,
                   "hivm::PadModeAttr":$pad_mode, "Value":$pad_value,
                   "Value":$left_padding_num, "Value":$right_padding_num)>,
    OpBuilder<(ins "TypeRange":$res, "Value":$src, "Value":$dst,
                   "hivm::PadModeAttr":$pad_mode, "Value":$pad_value,
                   "Value":$left_padding_num, "bool":$init_out_buffer)>,
    OpBuilder<(ins "TypeRange":$res, "Value":$src, "Value":$dst,
                   "hivm::PadModeAttr":$pad_mode, "Value":$pad_value,
                   "Value":$left_padding_num, "bool":$init_out_buffer,
                   "Value":$init_condition)>,
    OpBuilder<(ins "TypeRange":$res, "Value":$src, "Value":$dst,
                   "hivm::PadModeAttr":$pad_mode, "Value":$pad_value,
                   "Value":$left_padding_num, "bool":$init_out_buffer,
                   "bool":$may_implicit_transpose_with_last_axis)>,
    OpBuilder<(ins "TypeRange":$res, "Value":$src, "Value":$dst,
                   "hivm::PadModeAttr":$pad_mode, "Value":$pad_value,
                   "hivm::EvictionPolicyAttr":$eviction_policy)>,
    OpBuilder<(ins "TypeRange":$res, "Value":$src, "Value":$dst,
                   "hivm::PadModeAttr":$pad_mode, "Value":$pad_value,
                   "Value":$left_padding_num,
                   "hivm::EvictionPolicyAttr":$eviction_policy)>,
  ];
  let assemblyFormat = [{
    `ins` `(` $src `:` type($src) `)`
    `outs` `(` $dst `:` type($dst) `)`
    attr-dict
    (`pad_mode` `=` $pad_mode^)?
    (`pad_value` `=` $pad_value^ `:` type($pad_value))?
    (`left_padding_num` `=` $left_padding_num^ `:` type($left_padding_num))?
    (`init_out_buffer` `=` $init_out_buffer^ )?
    (`right_padding_num` `=` $right_padding_num^ `:` type($right_padding_num))?
    (`init_condition` `=` $init_condition^ `:` type($init_condition))?
    (`may_implicit_transpose_with_last_axis` `=` $may_implicit_transpose_with_last_axis^ )?
    (`eviction_policy` `=` $eviction_policy^)?
    (`broadcast_axes` `=` $broadcast_axes^)?
    (`core_type` `=` $tcoretype^ )?
    (`->` type($result_tensor)^)?
  }];
  let hasFolder = 1;
  let hasCanonicalizer = 1;
  let hasVerifier = 1; // verify parameter according to hardware version
  let extraClassDeclaration = DmaOpBaseDecl # DmaL2CacheModeDecl # [{
    std::optional<LoadL2CacheMode> getL2CacheMode() {
      if (auto attr = getL2CacheModeAttr())
        return symbolizeLoadL2CacheMode(attr.getValue().getZExtValue());
      return std::nullopt;
    }

    /// True when the load pads inside the destination row, which is what the
    /// A6 templates implement. That form is selected on A6 when
    /// `right_padding_num` is present and not zero; an omitted left count
    /// reads as zero, and every other padded load uses the legacy
    /// destination-anchored form.
    bool isSpanPaddedLoad();
  }];
}

def StoreOp : HIVM_DmaOp<"store", [
  SinglePipeOpTrait, OpPipeTrait<"PIPE::PIPE_MTE3">,
  DeclareOpInterfaceMethods<HIVMInferCoreTypeInterface, ["inferCoreType"]>,
  // Will automatically use the default uniform reassociation impl
  UniformReassociationFlattenTrait,
  DeclareOpInterfaceMethods<FlattenInterface, ["getLimitedAxes"]>,
  OperElemTypeConstraints<[0], [
#ifdef BSPUB_DAVINCI_BISHENGIR
      HiF8,
#endif
      F8E4M3FN, F8E5M2, I1, I8, UI8,
    I16, UI16, F16, BF16, I32, UI32, F32, UI64, I64]>,
  DeclareOpInterfaceMethods<HIVMStructuredOpInterface, ["getIndexingMaps"]>,
  DeclareOpInterfaceMethods<StoreLikeOpInterface>,
  DeclareOpInterfaceMethods<BiShengIRAggregatedOpInterface,
                           ["decomposeOperation", "getDecomposePhase"]>,
]> {
  let summary = "HIVM data store operation";
  let description = [{
    Stores the data on local buffer to global memory.
    Currently only support storing data on the unified buffer.

    Examples:
    ```mlir
    hivm.store ins(%src : memref<16x16xf16, #hivm.address_space<ub>>) outs(%dst : memref<16x16xf16, #hivm.address_space<gm>>)
    ```

    Constraints:
    - `src` and `dst` are expected to have the same element type.
    - If `atomic_kind` is set, the kind is one of `add`, `max`, `min`.
    - The optional attribute `l2_cache_mode : i32` sets the
      raw MTE3 cache field (0, 1, 2, 4 or 12) on Ascend950 UB-to-GM
      buffer stores. It applies to DMA instructions, including split bursts,
      independently of `atomic_kind`.
  }];
  let arguments = (ins TensorOrMemref:$src,
                       TensorOrMemref:$dst,
                       OptionalAttr<HIVM_AtomicKindAttr>:$atomic_kind,
                       DefaultValuedOptionalAttr<BoolAttr, "false">:$may_implicit_transpose_with_last_axis
  );
  let results = (outs Optional<AnyRankedTensor>:$result_tensor);
  let builders = [
    OpBuilder<(ins "TypeRange":$res, "Value":$src, "Value":$dst)>
  ];
  let assemblyFormat = [{
    `ins` `(` $src `:` type($src) `)`
    `outs` `(` $dst `:` type($dst) `)`
    attr-dict
    (`atomic` `=` $atomic_kind^)?
    (`->` type($result_tensor)^)?
  }];
  let hasFolder = 1;
  let hasVerifier = 1; // verify parameter according to hardware version
  let extraClassDeclaration = DmaOpBaseDecl # DmaL2CacheModeDecl # [{
    std::optional<StoreL2CacheMode> getL2CacheMode() {
      if (auto attr = getL2CacheModeAttr())
        return symbolizeStoreL2CacheMode(attr.getValue().getZExtValue());
      return std::nullopt;
    }
  }];
}

def CopyOp : HIVM_DmaOp<"copy", [
  SinglePipeOpTrait,
  DeclareOpInterfaceMethods<MemoryEffectsOpInterface>,
  DeclareOpInterfaceMethods<HIVMInferCoreTypeInterface, ["inferCoreType"]>,
  // Will automatically use the default uniform reassociation impl
  UniformReassociationFlattenTrait,
  DeclareOpInterfaceMethods<FlattenInterface, ["getLimitedAxes"]>,
  OperElemTypeConstraints<[0], [
#ifdef BSPUB_DAVINCI_BISHENGIR
      HiF8,
#endif
      F8E4M3FN, F8E5M2, I1, I8, UI8,
    I16, UI16, F16, BF16, I32, UI32, F32, UI64, I64]>,
  DeclareOpInterfaceMethods<HIVMStructuredOpInterface, ["getIndexingMaps"]>,
]> {
  let summary = "HIVM data copy operation";
  let description = [{
    Copy the data between local memory hierarchies.
    Currently support:
      - UB to UB
      - UB to L1 (for Ascend950 series)

    Examples:
    ```mlir
    hivm.hir.copy ins(%src : memref<16x16xf16, #hivm.address_space<ub>>) outs(%dst : memref<16x16xf16, #hivm.address_space<ub>>)
    ```

    Constraints:
    - `src` and `dst` are expected to have the same element type.
    - If `pad_mode` is not set, `src` and `dst` shape should be the same.
    - Only support left padding.
    - `pad_value` should have the same element type as `src` and `dst`.

    ### Non-contigous reassocicative reshape
    `hivm.hir.copy` also supports copying non-contiguous data to contiguous storage, and vice versa.
    This can be seen as "expanding" or "collapsing" the data. The `collapse_reassociation` attribute is used to
    specify which axes are collapsed together.
    For example:
    ```mlir
    hivm.hir.copy ins(%src : memref<32x4xbf16, strided<[16, 1]>>) outs(%dst : memref<32x4xbf16, strided<[4, 1]>>)
      collapse_reassociation = [[0, 1]]
    ```
    Means that the 0th and 1st axes are collapsed contiguously.
  }];
  let arguments = (ins TensorOrMemref:$src, TensorOrMemref:$dst,
      OptionalAttr<HIVM_PadModeAttr>:$pad_mode, Optional<AnyType>:$pad_value,
      OptionalAttr<IndexListArrayAttr>:$collapse_reassociation,
      OptionalAttr<UnitAttr>:$pre_alloc);
  let results = (outs Optional<AnyRankedTensor>:$result_tensor);
  let builders = [
    OpBuilder<(ins "TypeRange":$res, "Value":$src, "Value":$dst)>
  ];
  let assemblyFormat = [{
    `ins` `(` $src `:` type($src) `)`
    `outs` `(` $dst `:` type($dst) `)`
    attr-dict
    (`pad_mode` `=` $pad_mode^)?
    (`pad_value` `=` $pad_value^ `:` type($pad_value))?
    (`collapse_reassociation` `=` $collapse_reassociation^)?
    (`->` type($result_tensor)^)?
  }];
  let hasFolder = 1;
  let hasCanonicalizer = 1;
  let hasVerifier = 1; // verify parameter according to hardware version
  let extraClassDeclaration = DmaOpBaseDecl # [{
    // Declare functions necessary for SinglePipeOpTrait.
    PIPE getPipe();

    // Methods related to non-contiguous copy.
    SmallVector<AffineMap, 4> getReassociationMaps(bool isCollapse);
    SmallVector<ReassociationExprs, 4> getReassociationExprs(bool isCollapse);
    SmallVector<ReassociationIndices, 4> getReassociationIndices(bool isCollapse);
  }];
}

def FixpipeOp : HIVM_DmaOp<"fixpipe", [
  AttrSizedOperandSegments,
  SinglePipeOpTrait, OpPipeTrait<"PIPE::PIPE_FIX">,
  HIVMCoreTypeInterface, CubeCoreTypeTrait, NoMaxRankTrait,
  HIVMUnitFlagEnabledInterface, DeclareOpInterfaceMethods<MemoryEffectsOpInterface>,
  DeclareOpInterfaceMethods<HIVMStructuredOpInterface, ["getIndexingMaps"]>,
  DeclareOpInterfaceMethods<StoreLikeOpInterface>
]> {
  let summary =
      "HIVM data copy operation from L0C to other memory hierarchies.";
  let description = [{
    Fixpipe is pipeline that performing data movement from L0C to other memory hierarchies,
    with on-the-fly fixed function of pre-stage quantization,
    pre-stage ReLU, element-wise add, post-stage ReLU, post-stage quantization.
    Currently support:
      - L0C to OUT
      - L0C to L1
      - L0C to UB (for Ascend950 series)

    Additionally, Fixpipe is also capable of layout transform.

    ### Attributes

    #### 'dma_mode'
    HIVM data movement model from L0C to destination, There are three values: NZ2DN, NZ2ND, and NZ2NZ(normal).

    #### `dual_dst_mode`
    HIVM dual destination mode control. dual destination mode can be enabled only when nz2nd or normal data
    movement mode is enabled, and data movement is being performed from L0C to UB. Only supported on Ascend950 series.

    #### `c0_pad_en`
    Enable hardware C0 padding for the destination fractal layout (used with int8 channel merge when an odd
    number of C0 blocks would otherwise leave an unmerged tail). Defaults to true (padding enabled).

    #### `atomic_kind`
    Atomic accumulation performed when the destination is written (add/max/min).
    The fixpipe-to-library-call conversion turns it into the atomic control
    register programming (`hivm.set_ctrl`) around the write.
  }];
  // Fixpipe source element type is permanently constrained to f32/i32
  // (target-independent IR semantics; the destination may still be f16,
  // bf16 or i8 through the pre-quant modes).
  let arguments = (ins ShapedTypeOf<[F32, I32]>:$src,
                       AnyShaped:$dst,
                       Arg<Variadic<I1>, [{
                        An optional condition to enable unit-flag mode,
                        useful if there is a dependency on a for loop to run at least once.
                       }]>:$unit_flag_cond,
                       DefaultValuedAttr<HIVM_FixpipeDMAModeAttr,
                         "FixpipeDMAMode::NZ2NZ">:$dma_mode,
                       DefaultValuedOptionalAttr<HIVM_FixpipeDualDstModeAttr,
                         "FixpipeDualDstMode::NO_DUAL">:$dual_dst_mode,
                       DefaultValuedOptionalAttr<HIVM_FixpipeSubBlockAttr,
                         "FixpipeSubBlock::SUB_BLOCK_0">:$sub_block_idx,
                       DefaultValuedOptionalAttr<HIVM_FixpipePreQuantModeAttr,
                         "FixpipePreQuantMode::NO_QUANT">:$pre_quant,
                       DefaultValuedOptionalAttr<HIVM_FixpipePreReluModeAttr,
                         "FixpipePreReluMode::NO_RELU">:$pre_relu,
                       DefaultValuedOptionalAttr<BoolAttr, "false">:$channel_split,
                       DefaultValuedOptionalAttr<BoolAttr, "true">:$c0_pad_en,
                       Optional<AnyFloat>:$quant_scale,
                       OptionalAttr<UnitFlagArrayAttr>:$unit_flag_mode,
                       OptionalAttr<I64Attr>:$unit_flag_group_id,
                       OptionalAttr<HIVM_AtomicKindAttr>:$atomic_kind
  );
  let results = (outs Optional<AnyRankedTensor>:$result_tensor);
  let builders = [
#ifdef __LLVM_MAJOR_VERSION_24_COMPATIBLE__
    // Triton Ascend 3.9 uses the full builder from before atomic_kind
    // was added. Preserve its non-atomic behavior and all unit flags.
    OpBuilder<(ins "TypeRange":$result, "Value":$src, "Value":$dst,
                   "ValueRange":$unitFlagCond, "FixpipeDMAModeAttr":$dmaMode,
                   "FixpipeDualDstModeAttr":$dualDstMode,
                   "FixpipeSubBlockAttr":$subBlockIdx,
                   "FixpipePreQuantModeAttr":$preQuant,
                   "FixpipePreReluModeAttr":$preRelu,
                   "BoolAttr":$channelSplit, "BoolAttr":$c0PadEn,
                   "Value":$quantScale, "ArrayAttr":$unitFlagMode,
                   "IntegerAttr":$unitFlagGroupId), [{
      build($_builder, $_state, result, src, dst, unitFlagCond, dmaMode,
            dualDstMode, subBlockIdx, preQuant, preRelu, channelSplit,
            c0PadEn, quantScale, unitFlagMode, unitFlagGroupId,
            /*atomic_kind=*/nullptr);
    }]>,
#endif
    OpBuilder<(ins "TypeRange":$result, "Value":$src, "Value":$dst,
                    CArg<"FixpipeDMAModeAttr", "nullptr">:$dma_mode,
                    CArg<"FixpipeDualDstModeAttr", "nullptr">:$dual_dst_mode,
                    CArg<"FixpipeSubBlockAttr", "nullptr">:$sub_block_idx,
                    CArg<"FixpipePreQuantModeAttr", "nullptr">:$pre_quant,
                    CArg<"FixpipePreReluModeAttr", "nullptr">:$pre_relu,
                    CArg<"BoolAttr", "nullptr">:$channel_split,
                    CArg<"BoolAttr", "nullptr">:$c0_pad_en,
                    CArg<"Value", "nullptr">:$quant_scale,
                    CArg<"AtomicKindAttr", "nullptr">:$atomic_kind)
    >,
    OpBuilder<(ins "Type":$result, "Value":$src, "Value":$dst,
                    CArg<"FixpipeDMAModeAttr", "nullptr">:$dma_mode,
                    CArg<"FixpipeDualDstModeAttr", "nullptr">:$dual_dst_mode,
                    CArg<"FixpipeSubBlockAttr", "nullptr">:$sub_block_idx,
                    CArg<"FixpipePreQuantModeAttr", "nullptr">:$pre_quant,
                    CArg<"FixpipePreReluModeAttr", "nullptr">:$pre_relu,
                    CArg<"BoolAttr", "nullptr">:$channel_split,
                    CArg<"BoolAttr", "nullptr">:$c0_pad_en,
                    CArg<"Value", "nullptr">:$quant_scale,
                    CArg<"AtomicKindAttr", "nullptr">:$atomic_kind)
    >
  ];

  let hasCustomAssemblyFormat = 1;
  let hasFolder = 1;
  let hasVerifier = 1; // target-independent constraints; hardware support is the capability profile
  let extraClassDeclaration = DmaOpBaseDecl # [{
    int getFixpipeState();
    int needFixpipePreFuse();
    bool hasStore();

    /// Clone this fixpipe, replacing only the operands that are passed and
    /// keeping every attribute. A memref destination produces the buffer form
    /// without a result.
    static FixpipeOp clone(OpBuilder &builder, FixpipeOp fixpipe,
                           Value src = nullptr, Value dst = nullptr);
    /// Same as above, additionally overriding the given attributes.
    static FixpipeOp clone(OpBuilder &builder, FixpipeOp fixpipe, Value src,
                           Value dst, ArrayRef<NamedAttribute> attrOverrides);
  }];
}

def ND2NZOp : HIVM_DmaOp<"nd2nz", [
  AttrSizedOperandSegments, SinglePipeOpTrait, OpPipeTrait<"PIPE::PIPE_MTE2">,
  HIVMCoreTypeInterface, CubeCoreTypeTrait, NoMaxRankTrait,
  DeclareOpInterfaceMethods<MemoryEffectsOpInterface>,
  DeclareOpInterfaceMethods<BiShengIRAggregatedOpInterface,
  ["decomposeOperation", "getDecomposePhase"]>
]> {
  let summary = "HIVM data copy operation with on-the-fly ND to NZ layout transformation";
  let description = [{
    - `dst_continuous`: if present, signify that the source data is stored continuously
      in the destination buffer. This must be set in order for this op to be converted to
      library function call.
    - `l2_cache_mode`: the raw value of the MTE2 descriptor's cache control field,
      absent meaning the hardware default of 0.  LoadOp spells the same field as an
      EvictFirst/EvictLast enum, which is all the vector copies use, but the field is
      wider than that enum and a matmul needs the rest of it: keeping a streamed-once
      operand out of L2 entirely is what stops it evicting the operand that is
      re-read, and no eviction *priority* can express that.
    Constraints:
    - if `init_out_buffer` is true, `pad_value` should have value.
  }];
  let arguments = (ins AnyShaped:$src, AnyShaped:$dst,
      OptionalAttr<UnitAttr>:$dst_continuous,
      DefaultValuedOptionalAttr<BoolAttr, "false">:$init_out_buffer,
      Optional<AnyType>:$pad_value, Optional<AnyType>:$init_condition,
      OptionalAttr<I32Attr>:$l2_cache_mode, OptionalAttr<UnitAttr>:$pre_alloc);
  let results = (outs Variadic<AnyRankedTensor>:$result_tensor);
  let assemblyFormat = [{
    attr-dict
    `ins` `(` $src `:` type($src) `)`
    `outs` `(` $dst `:` type($dst) `)`
    (`init_out_buffer` `=` $init_out_buffer^ )?
    (`pad_value` `=` $pad_value^ `:` type($pad_value))?
    (`init_condition` `=` $init_condition^ `:` type($init_condition))?
    (`->` type($result_tensor)^)?
  }];
  let builders = [
    OpBuilder<(ins "TypeRange" : $res, "Value" : $src, "Value" : $dst,
                   "UnitAttr" : $dst_continuous)>,
    OpBuilder<(ins "TypeRange" : $res, "Value" : $src, "Value" : $dst,
                   "UnitAttr" : $dst_continuous, "bool" : $init_out_buffer,
                   "Value" : $pad_value)>,
  ];
  let extraClassDeclaration = DmaOpBaseDecl;
}

def NZ2NDOp : HIVM_DmaOp<"nz2nd",
    [SinglePipeOpTrait, OpPipeTrait<"PIPE::PIPE_MTE3">,
     HIVMCoreTypeInterface, CubeCoreTypeTrait
    ]> {
  let summary = "HIVM data copy operation from L1 to Global Memory with NZ2ND conversion";
  let description = [{ NZ2ND does data movement from L1 to OUT with NZ2ND conversion. }];
  let arguments = (ins TensorOrMemref:$src, TensorOrMemref:$dst);
  let results = (outs Optional<AnyRankedTensor>:$result_tensor);
  let assemblyFormat = [{
    attr-dict
    `ins` `(` $src `:` type($src) `)`
    `outs` `(` $dst `:` type($dst) `)`
    (`->` type($result_tensor)^)?
  }];
  let extraClassDeclaration = DmaOpBaseDecl;
}

def L12UBOp : HIVM_DmaOp<"l12ub",
    [StaticMaxRankTrait<2>,
     SinglePipeOpTrait, OpPipeTrait<"PIPE::PIPE_MTE1">,
     HIVMCoreTypeInterface, CubeCoreTypeTrait
    ]> {
  let summary = "HIVM data copy operation from L1 to UB Memory with NZ2ND conversion";
  let description = [{
    NZ2ND does data movement from L1 to UB with NZ2ND conversion.

    #### `sub_block_idx`
    Selects which AIV sub-block's UB the copy targets when the kernel is split
    1:N across sub-blocks (0 or 1). Defaults to 0.
  }];
  let arguments = (ins TensorOrMemref:$src, TensorOrMemref:$dst,
                       DefaultValuedOptionalAttr<I64Attr, "0">:$sub_block_idx);
  let results = (outs Optional<AnyRankedTensor>:$result_tensor);
  let assemblyFormat = [{
    attr-dict
    `ins` `(` $src `:` type($src) `)`
    `outs` `(` $dst `:` type($dst) `)`
    (`->` type($result_tensor)^)?
  }];
  let hasVerifier = 1;
  let extraClassDeclaration = DmaOpBaseDecl # [{
    /// CV-ratio bound for `sub_block_idx`. Writes a diagnostic through
    /// `emit` and returns failure when the index is outside the function
    /// ratio, or the target ratio when the function has none.
    ::mlir::LogicalResult verifyCapability(
        ::llvm::function_ref<::mlir::InFlightDiagnostic()> emit);
  }];
}

def LoadMXScaleOp : HIVM_DmaOp<"load_scale", [
  SinglePipeOpTrait, OpPipeTrait<"PIPE::PIPE_MTE2">,
  HIVMCoreTypeInterface, CubeCoreTypeTrait,
  DeclareOpInterfaceMethods<MemoryEffectsOpInterface>
]> {
  let summary = "HIVM data movement for loading an MX scale tensor";
  let description = [{
    Loads an MX scale tensor from global memory to L1 using the specialized
    data layout required by MX matrix multiplication.
  }];
  let arguments = (ins TensorOrMemref:$src, TensorOrMemref:$dst,
      DefaultValuedOptionalAttr<BoolAttr, "false">:$is_transposed,
      OptionalAttr<UnitAttr>:$pre_alloc);
  let results = (outs Optional<AnyRankedTensor>:$result_tensor);
  let assemblyFormat = [{
    attr-dict
    `ins` `(` $src `:` type($src) `)`
    `outs` `(` $dst `:` type($dst) `)`
    (`is_transposed` `=` $is_transposed^)?
    (`->` type($result_tensor)^)?
  }];
  let extraClassDeclaration = DmaOpBaseDecl;
}

def L12L0Op: HIVM_DmaOp<"l12l0",
    [StaticMaxRankTrait<2>,
     SinglePipeOpTrait, OpPipeTrait<"PIPE::PIPE_MTE1">,
     HIVMCoreTypeInterface, CubeCoreTypeTrait,
     DeclareOpInterfaceMethods<OpLayoutInterface>
    ]> {
  let summary = "HIVM data copy operation from L1 to L0A or L0B Buffer";
  let description = [{
    Copy data from L1 to L0A or L0B buffer.
    The buffer builder copies the whole destination view in one K partition.
    It sets k_part_idx=0, k_part_loop=1, k_part=k_part_ceil=k_part_actual=K,
    and m=M for L0A or N for L0B. The views carry the copy origin.
    This buffer builder requires non-null memrefs with positive static rank-2
    or rank-4 shapes, src in L1 and dst in L0A or L0B. Violations of these
    preconditions or overflowing copy extents produce a fatal error in all
    build modes.
    The frontend validates the shapes, layouts, alignment, strides and storage;
    this builder neither pads the copy nor introduces a tail protocol.
    actual_batch=None/1 is normalized by the frontend to a single copy and
    is not emitted as an attribute. Batch copies are not implemented here.

    Logical destination axes are [M,K] for L0A and [K,N] for L0B. Layout
    inference uses the local-matmul source transpose/hint convention and
    preserves all partition attributes while converting allocs and subviews.
    The destination is distinguished by the dst address space:
      - L0A: `#hivm.address_space<ca>`
      - L0B: `#hivm.address_space<cb>`
  }];
  let arguments = (ins TensorOrMemref:$src, TensorOrMemref:$dst,
                    I64Attr:$k_part_idx, I64Attr:$k_part, I64Attr:$k_part_ceil,
                    I64Attr:$k_part_loop, I64Attr:$k_part_actual, I64Attr:$m,
                    DefaultValuedOptionalAttr<BoolAttr, "false">:$is_transposed);
  let results = (outs Optional<AnyRankedTensor>:$result_tensor);
  let assemblyFormat = [{
    attr-dict
    `ins` `(` $src `:` type($src) `)`
    `outs` `(` $dst `:` type($dst) `)`
    `{`
      `k_part_idx` `=` $k_part_idx `,`
      `k_part` `=` $k_part `,`
      `k_part_ceil` `=` $k_part_ceil `,`
      `k_part_loop` `=` $k_part_loop `,`
      `k_part_actual` `=` $k_part_actual `,`
      `m` `=` $m
      (`,` `is_transposed` `=` $is_transposed^)?
    `}`
    (`->` type($result_tensor)^)?
  }];
  let builders = [
    // Copy the whole destination view in one K partition.
    OpBuilder<(ins "Value":$src, "Value":$dst,
                   CArg<"bool", "false">:$isTransposed)>
  ];
  let hasFolder = 1;
  let hasVerifier = 1;
  let extraClassDeclaration = DmaOpBaseDecl # [{
    bool isToL0A();
    bool isToL0B();
  }];
}

def L12BTOp: HIVM_DmaOp<"l12bt",
    [StaticMaxRankTrait<2>,
     SinglePipeOpTrait, OpPipeTrait<"PIPE::PIPE_MTE1">,
     HIVMCoreTypeInterface, CubeCoreTypeTrait
    ]> {
  let summary = "HIVM data copy operation from L1 to BiasTable Buffer";
  let description = [{ Copy data from L1 to BiasTable Buffer. }];
  let arguments = (ins TensorOrMemref:$src, TensorOrMemref:$dst, Index:$n);
  let results = (outs Optional<AnyRankedTensor>:$result_tensor);
  let assemblyFormat = [{
    attr-dict
    `ins` `(` $src `:` type($src) `)`
    `outs` `(` $dst `:` type($dst) `)`
    `n` `=` $n
    (`->` type($result_tensor)^)?
  }];
  let hasVerifier = 1;
  let extraClassDeclaration = DmaOpBaseDecl;
}

def NCHW2NC1HWC0Op : HIVM_DmaOp<"nchw2nc1hwc0", [
  SinglePipeOpTrait, OpPipeTrait<"PIPE::PIPE_MTE2">,
  HIVMCoreTypeInterface, CubeCoreTypeTrait, NoMaxRankTrait,
  OperElemTypeConstraints<[0, 1], [F16, BF16, F32]>,
  DeclareOpInterfaceMethods<MemoryEffectsOpInterface>
]> {
  let summary = "Convert grouped NCHW data from GM to NC1HWC0 data in L1";
  let description = [{
    Converts a contiguous source with shape `[N, G*C, H, W]` in global memory
    to a contiguous destination with shape `[N, G*C1, H, W, C0]` in L1, where
    `C1 = ceil(C / C0)` and `C0 * sizeof(element_type) = 32` bytes. Channel
    padding is applied independently for each group.

    Only `f16`, `bf16`, and `f32` element types are supported. The `groups`
    attribute specifies the number of groups for grouped channel
    transformation.
  }];
  let arguments = (ins AnyMemRef:$src, AnyMemRef:$dst,
      DefaultValuedAttr<I64Attr, "1">:$groups,
      OptionalAttr<UnitAttr>:$pre_alloc);
  let results = (outs);
  let assemblyFormat = [{
    attr-dict
    `ins` `(` $src `:` type($src) `)`
    `outs` `(` $dst `:` type($dst) `)`
  }];
  let hasVerifier = 1;
  let extraClassDeclaration = DmaOpBaseDecl;
}

def NCHW2C1HWNC0Op : HIVM_DmaOp<"nchw2c1hwnc0", [
  SinglePipeOpTrait, OpPipeTrait<"PIPE::PIPE_MTE2">,
  HIVMCoreTypeInterface, CubeCoreTypeTrait, NoMaxRankTrait,
  OperElemTypeConstraints<[0, 1], [F16, BF16, F32]>,
  DeclareOpInterfaceMethods<MemoryEffectsOpInterface>
]> {
  let summary = "Convert grouped NCHW weights from GM to C1HWNC0 in L1";
  let description = [{
    Converts a contiguous convolution weight with shape `[N, C, H, W]` in
    global memory to a contiguous destination with shape
    `[C1, H, W, G*align(N/G, 16), C0]` in L1, where
    `C1 = ceil(C / C0)` and `C0 * sizeof(element_type) = 32` bytes. `C` is
    already the number of input channels per group. Unwritten padding in the
    aligned N dimension is allowed to retain its previous L1 contents.

    Only `f16`, `bf16`, and `f32` element types are supported. The `groups`
    attribute specifies how the output-channel dimension is partitioned.
  }];
  let arguments = (ins AnyMemRef:$src, AnyMemRef:$dst,
      DefaultValuedAttr<I64Attr, "1">:$groups,
      OptionalAttr<UnitAttr>:$pre_alloc);
  let results = (outs);
  let assemblyFormat = [{
    attr-dict
    `ins` `(` $src `:` type($src) `)`
    `outs` `(` $dst `:` type($dst) `)`
  }];
  let hasVerifier = 1;
  let extraClassDeclaration = DmaOpBaseDecl;
}

def AtomicCasOp : HIVM_Op<"atomic_cas", [
  NoLibraryFunctionTrait,
  OperElemTypeConstraints<[0], [I8, I16, I32, F16, BF16, F32, F8E4M3FN,
                                F8E5M2, I64]>,
  DeclareOpInterfaceMethods<MemoryEffectsOpInterface>
]> {
  let summary = "Atomic Compare-And-Swap (CAS) Op";
  let description = [{
    Compare-And-Swap (CAS) is an atomic operation that consists of three operands:
    Memory location (V), Expected old value (A), New value (B).
    The semantics of the operation are: the value of V is updated to B,
    only if the value of memory location V is equal to the expected old value A.
    The operation returns the original value of V regardless of whether it is updated or not.

    Constraints:
      1. The input memref and output memref must have the same rank
         and the same element type.

    Arguments:
      * `src0`: expected old value
      * `src1`: new value
      * `dst`: memory location in GM

    Examples:
    ```mlir
    hivm.hir.atomic_cas ins(%src0, %src1 : memref<?xf32>, memref<?xf32>) outs(%dst : memref<?xf32>)
    %result = hivm.hir.atomic_cas ins(%src0, %src1 : tensor<?xf32>, tensor<?xf32>) outs(%dst : tensor<?xf32>) -> tensor<?xf32>
    ```
  }];
  let arguments = (ins Variadic<TensorOrMemref>:$src,
                       TensorOrMemref:$dst
  );
  let results = (outs Optional<AnyRankedTensor>:$result_tensor);
  let assemblyFormat = [{
    attr-dict
    `ins` `(` $src `:` type($src) `)`
    `outs` `(` $dst `:` type($dst) `)`
    (`->` type($result_tensor)^)?
  }];
}

def AtomicXchgOp
    : HIVM_Op<
          "atomic_xchg",
          [NoLibraryFunctionTrait,
           OperElemTypeConstraints<[0], [I8, I16, I32, F16, F32, I64, BF16]>,
           DeclareOpInterfaceMethods<MemoryEffectsOpInterface>]> {
  let summary = "Atomic Exchange Op";
  let description = [{
    Atomic exchange is an atomic operation that consists of three steps:
    1. Read the current value of the specified memory address
    2. Write the new value to the memory address
    3. Return the old value read previously
    The whole process is atomic, that is, it will not be interrupted by other threads during the operation.

    Constraints:
      1. The input memref and output memref must have the same rank
         and the same element type.

    Arguments:
      * `src`: new value
      * `dst`: memory location in GM
      * `mask`: mask the element

    Examples:
    ```mlir
    hivm.hir.atomic_xchg ins(%src : memref<?xf32>) outs(%dst : memref<?xf32>)
    %result = hivm.hir.atomic_cas ins(%src : tensor<?xf32>) outs(%dst : tensor<?xf32>) -> tensor<?xf32>
    ```
  }];
  let arguments = (ins AnyType:$src,
                       TensorOrMemref:$dst,
                       Optional<TensorOrMemref>:$mask
  );
  let results = (outs Optional<AnyRankedTensor>:$result_tensor);
  let assemblyFormat = [{
    attr-dict
    `ins` `(` $src `:` type($src) `)`
    `outs` `(` $dst `:` type($dst) `)`
    (`mask` `(` $mask^ `:` type($mask) `)`)?
    (`->` type($result_tensor)^)?
  }];
}

def AtomicRMWOp : HIVM_Op<"atomic_rmw", [
  OperElemTypeConstraints<[0], [I1, I8, I16, I32, F16, F32, I64, BF16]>,
  MemoryEffectsOpInterface,
  HIVMStructuredOpInterface,
  DeclareOpInterfaceMethods<HIVMInferCoreTypeInterface, ["inferCoreType"]>
]> {
  let summary = "Atomic RMW Op";
  let description = [{
    Atomic exchange is an atomic operation that consists of three steps:
    1. Read the current value of the specified memory address
    2. Perform action on value depending on atomic_kind attr
    3. Return the old value read previously
    The whole process is atomic, that is, it will not be interrupted by other threads during the operation.

    Constraints:
      1. The input memref and output memref must have the same rank
         and the same element type.

    Arguments:
      * `src`: new value
      * `dst`: memory location in GM

    Examples:
    ```mlir
    hivm.hir.atomic_rmw ins(%src : memref<?xf32>) outs(%dst : memref<?xf32>) atomic_kind = <add>
    %result = hivm.hir.atomic_rmw ins(%src : tensor<?xf32>) outs(%dst : tensor<?xf32>) atomic_kind = <or> -> tensor<?xf32>
    ```
  }];
  let arguments = (ins AnyType:$src,
                       TensorOrMemref:$dst,
                       HIVM_AtomicKindAttr:$atomic_kind
  );
  let results = (outs Optional<AnyRankedTensor>:$result_tensor);
  let assemblyFormat = [{
    attr-dict
    `ins` `(` $src `:` type($src) `)`
    `outs` `(` $dst `:` type($dst) `)`
    `atomic_kind` `=` $atomic_kind
    (`->` type($result_tensor)^)?
  }];
  let extraClassDeclaration = [{
    ::mlir::MutableOperandRange getDpsInitsMutable() {
      return getDstMutable();
    }
  }];
}

#endif // BISHENGIR_DIALECT_HIVM_IR_HIVMDMAOPS_TD
