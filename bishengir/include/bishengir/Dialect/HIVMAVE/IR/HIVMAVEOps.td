//===- AVEVFOps.td - AVE regbased operation definitions --*- tablegen -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file defines the regbased operations for the AVE dialect.
//
//===----------------------------------------------------------------------===//

#ifndef AVE_VF_OPS
#define AVE_VF_OPS

include "mlir/IR/OpBase.td"
include "mlir/IR/EnumAttr.td"
include "mlir/Dialect/LLVMIR/LLVMOpBase.td"
include "mlir/IR/BuiltinAttributes.td"
include "mlir/IR/BuiltinTypes.td"
include "mlir/IR/BuiltinTypeInterfaces.td"
include "mlir/Interfaces/ControlFlowInterfaces.td"
include "mlir/Interfaces/DestinationStyleOpInterface.td"
include "mlir/Interfaces/SideEffectInterfaces.td"
include "mlir/Interfaces/ViewLikeInterface.td"
include "bishengir/Dialect/HIVMAVE/IR/HIVMAVEBase.td"
include "bishengir/Dialect/HIVMAVE/IR/HIVMAVEAttrs.td"
include "bishengir/Dialect/HIVMAVE/IR/HIVMAVETypes.td"
include "bishengir/Dialect/HIVM/IR/HIVMAttrs.td"

//===----------------------------------------------------------------------===//
// AVE RegBased Op definitions
//===----------------------------------------------------------------------===//

class AVE_LibFnOp<string mnemonic, list<Trait> traits = []>
    : AVE_Op<mnemonic,
      !listconcat([
        AVELibraryFunctionOpInterface,
        DeclareOpInterfaceMethods<AVELibraryFunctionOpInterface>
      ], traits)>{
}

//class AVE_AveOp<string mnemonic, list<Trait> traits = []> :
    //AVE_Op<"ave." # mnemonic, traits>;

// Vector unary arithmetic op
class AVE_UnaryOp<string mnemonic, list<Trait> traits = []> :
    AVE_LibFnOp<mnemonic, !listconcat(traits,
      [Pure, AVEUnaryOpInterface, AllTypesMatch<["src", "res"]>])> {
  let summary = "AVE regbase unary op " # mnemonic # ".";
  let arguments = (ins
    AveExtValidVector:$src,
    AveMaskType:$mask);
  let results = (outs AveExtValidVector:$res);
  let assemblyFormat = [{
    $src `,` $mask attr-dict `:` type($src) `,` type($mask)
  }];
}

// Vector binary arithmetic op
class AVE_BinaryOp<string mnemonic, list<Trait> traits = []> :
    AVE_LibFnOp<mnemonic, !listconcat(traits,
      [Pure, AVEBinaryOpInterface, AllTypesMatch<["lhs", "rhs", "out"]>])> {
  let summary = "Ave binary op " # mnemonic # ".";
  let arguments = (ins AveExtValidVector:$lhs,
                       AveExtValidVector:$rhs,
                       AveMaskType:$mask);
  let results = (outs AveExtValidVector:$out);

  let assemblyFormat = [{
    $lhs `,` $rhs `,` $mask attr-dict `:` type($lhs) `,`
    type($mask)
  }];
}

class AVE_VmullBinaryOp<string mnemonic, list<Trait> traits = []> :
    AVE_LibFnOp<mnemonic, !listconcat(traits,
      [Pure, AllTypesMatch<["src1", "src2", "res1", "res2"]>])> {
  let summary = "Ave binary op " # mnemonic # ".";
  let arguments = (ins AveExtValidVector:$src1,
                       AveExtValidVector:$src2,
                       AveMaskType:$mask,
                       DefaultValuedAttr<HIVM_TypeFnAttr,
                           "hivm::TypeFn::cast_signed">:$cast);
  let results = (outs AveExtValidVector:$res1,
                      AveExtValidVector:$res2);

  let assemblyFormat = [{
    $src1 `,` $src2 `,` $mask attr-dict `:` type($src1) `,`
    type($mask)
  }];
}

// Vector tenary arithmatic op
class AVE_TenaryOp<string mnemonic, list<Trait> traits = []> :
    AVE_Op<mnemonic, !listconcat(traits,
      [Pure, AVETenaryOpInterface, AllTypesMatch<["src1", "src2", "src3", "out"]>])> {
  let summary = "Ave tenary op " # mnemonic # ".";
  let arguments = (ins AveValidVector:$src1,
                       AveValidVector:$src2,
                       AveValidVector:$src3,
                       AveMaskType:$mask);
  let results = (outs AveValidVector:$out);

  let assemblyFormat = [{
    $src1 `,` $src2 `,` $src3 `,` $mask attr-dict `:`
    type($src1) `,` type($mask)
  }];
}

class AVE_VecScalarOp<string mnemonic, list<Trait> traits = [],
                       bit supportsBF16 = 0> :
    AVE_LibFnOp<mnemonic, !listconcat(traits, [
      Pure,
      AVEElementwiseOpInterface,
      TypesMatchWith<"the scalar should have the same type with the vector's element type",
                     "vec", "scalar", "getElementType($_self)">,
      AllTypesMatch<["vec", "out"]>
    ])> {
  let summary = "Ave vector-scalar op " # mnemonic # ".";
  let arguments = (ins AveExtValidVector:$vec,
      AnyTypeOf<!if(supportsBF16, [I8, I16, I32, I64, BF16, F16, F32],
                    [I8, I16, I32, I64, F16, F32])>:$scalar, AveMaskType:$mask);
  let results = (outs AveExtValidVector:$out);

  let assemblyFormat = [{
    $vec `,` $scalar `,` $mask attr-dict `:` type($vec)
    `,` type($scalar) `,` type($mask)
  }];
}


class AVE_ShiftVecScalarOp<string mnemonic, list<Trait> traits = []> :
    AVE_Op<mnemonic, !listconcat(traits, [
      Pure,
      TypesMatchWith<"the scalar should have the same type with the vector's element type",
                     "vec", "scalar", "getElementType($_self)">,
      AllTypesMatch<["vec", "out"]>
    ])> {
  let summary = "Ave vector-scalar shift op " # mnemonic # ".";
  let arguments = (ins AveExtValidVector:$vec,
                       AnyTypeOf<[ I8, I16, I32, I64, F16, F32]>:$scalar,
                       AveMaskType:$mask,
                       I1:$sign);
  let results = (outs AveExtValidVector:$out);

  let assemblyFormat = [{
    $vec `,` $scalar `,` $mask `,` $sign attr-dict`:` type($vec)
    `,` type($scalar) `,` type($mask)
  }];
}

class AVE_PregUnaryOp<string mnemonic, list<Trait> traits = []> :
    AVE_Op<"preg." # mnemonic, !listconcat(traits,
      [Pure, AllTypesMatch<["src", "mask", "res"]>])> {
  let summary = "Ave preg " # mnemonic # ". dst = mask { " # mnemonic # " ( src ) }";
  let arguments = (ins AVE_MaskWidthAttr:$masked_type,
                       AveMaskType:$src,
                       AveMaskType:$mask);
  let results = (outs AveMaskType:$res);
  let assemblyFormat = "$masked_type $src `,` $mask attr-dict `:` type($src)";
}

class AVE_PregBinaryOp<string mnemonic, list<Trait> traits = []> :
    AVE_Op<"preg." # mnemonic, !listconcat(traits,
      [Pure, AllTypesMatch<["lhs", "rhs", "mask", "res"]>])> {
  let summary = "Ave preg " # mnemonic # ". dst = mask { " # mnemonic # " ( lhs, rhs ) }";
  let arguments = (ins AVE_MaskWidthAttr:$masked_type,
                       AveMaskType:$lhs,
                       AveMaskType:$rhs,
                       AveMaskType:$mask);
  let results = (outs AveMaskType:$res);
  let assemblyFormat = "$masked_type $lhs `,` $rhs `,` $mask attr-dict `:` type($lhs)";
}

def AVE_VFGatherOp : AVE_LibFnOp<"vgather",[DeclareOpInterfaceMethods<AVELibraryFunctionOpInterface,["getOpLibraryCallName", "getOpLibraryCallInputs"]>]>{
  let summary = "Gather operation for AVE.";
  let arguments = (ins Arg<AnyMemRef, "load base", [MemRead]>:$base,
                       Variadic<Index>:$indices,
                       // TODO: Add verifier for index_vec
                       VectorOfRankAndType<[1], [AnyInteger, Index]>:$index_vec,
                       AveMaskType:$mask);
  let results = (outs AveExtValidVector:$res);
  let assemblyFormat = "$base `[` $indices `]` `[` $index_vec `]` `,` $mask attr-dict `:`"
                       "type($base) `,` type($index_vec) `,` type($mask) `into` type($res)";
  // let hasVerifier = 1;
  let extraClassDeclaration = opNameDeclaration # [{
    MemRefType getMemRefType() {
      return ::llvm::cast<MemRefType>(getBase().getType());
    }
  }];
}

def AVE_VFBlockGatherOp : AVE_Op<"vgatherb", [
    TypesMatchWith<"buffer and result element types match", "base", "res",
                   "VectorType::get({64}, ::llvm::cast<MemRefType>($_self).getElementType())">]> {
  let summary = "Gather eight 32-byte UB blocks using byte offsets";
  let description = [{
    Index lanes 0..7 select eight complete blocks. The initial implementation
    supports a full 32-bit register and four-byte-aligned offsets. Masked
    lanes do not access memory. Lowering reuses element gather by expanding
    each block offset into eight element indices.
  }];
  let arguments = (ins Arg<AnyMemRef, "load base", [MemRead]>:$base,
                       Variadic<Index>:$indices,
                       VectorOfLengthAndType<[64], [I32]>:$index_vec,
                       VectorOfLengthAndType<[64], [I1]>:$mask);
  let results = (outs VectorOfLengthAndType<[64], [I32, F32]>:$res);
  let assemblyFormat = "$base `[` $indices `]` `[` $index_vec `]` `,` $mask attr-dict `:`"
                       "type($base) `,` type($index_vec) `,` type($mask) `into` type($res)";
  let hasVerifier = 1;
}

def AVE_VFScatterOp : AVE_LibFnOp<"vscatter",[DeclareOpInterfaceMethods<AVELibraryFunctionOpInterface,["getOpLibraryCallName"]>]> {
  let summary = "Scatter operation for AVE.";
  let arguments = (ins Arg<AnyMemRef, "store base", [MemWrite]>:$base,
                       Variadic<Index>:$indices,
                       VectorOfRankAndType<[1], [AnyInteger, Index]>:$index_vec, // Element indices
                       AveMaskType:$mask,
                       AveExtValidVector:$val);
  let assemblyFormat = "$base `[` $indices `]` `[` $index_vec `]` `,` $mask `,` $val attr-dict `:`"
                       "type($base) `,` type($index_vec) `,` type($mask) `,` type($val)";
  // let hasVerifier = 1;
  let extraClassDeclaration = opNameDeclaration;
}

def AVE_VFExtFOp : AVE_Op<"vextf", [Pure, AVEElementwiseOpInterface]> {
  let summary = "Extend floating-point elements or convert FP16 to BF16";
  let description = [{
    On Ascend950 the same-width FP16 to BF16 conversion rounds to nearest
    with ties to even. It preserves all 128 lane positions and requires
    part_even and a 128-lane predicate.
  }];
  let arguments = (ins AveVector<[BF16, F16,
#ifdef BSPUB_DAVINCI_BISHENGIR
      HiF8,
#endif
      F8E4M3FN, F8E5M2]>:$src,
                       AveMaskType:$mask,
                       AVE_VCVT_PartTypeAttr:$part,
                       OptionalAttr<AVE_VCVT_ModeTypeAttr>:$mode);
  let results = (outs AveVector<[F32, BF16, F16]>:$res);
  let assemblyFormat = "$src `,` $part `,` $mask attr-dict `:`"
                       "type($src) `,` type($res) `,` type($mask)";
  let hasVerifier = 1;
}

def AVE_VFExtSIOp : AVE_LibFnOp<"vextsi", [Pure, AVEElementwiseOpInterface, DeclareOpInterfaceMethods<AVELibraryFunctionOpInterface,["getOpLibraryCallName"]>]> {
  let summary = "Extinteger operation for AVE.";
  let arguments = (ins AveVector<[I8, I16, I32]>:$src,
                       AveMaskType:$mask,
                       OptionalAttr<AVE_VCVT_PartTypeAttr>:$part,
                       OptionalAttr<AVE_VCVT_PPTypeAttr>:$pp);
  let results = (outs AveVector<[I16, I32, I64]>:$res);
  let assemblyFormat = "$src `,` $mask attr-dict `:`"
                       "type($src) `,` type($res) `,` type($mask)";
  let hasVerifier = 1;
  let extraClassDeclaration = opNameDeclaration;
}

def AVE_VFExtUIOp : AVE_LibFnOp<"vextui", [Pure, AVEElementwiseOpInterface, DeclareOpInterfaceMethods<AVELibraryFunctionOpInterface,["getOpLibraryCallName"]>]> {
  let summary = "Extunsigned integer operation for AVE.";
  let arguments = (ins AveVector<[I8, I16, I32]>:$src,
                       AveMaskType:$mask,
                       OptionalAttr<AVE_VCVT_PartTypeAttr>:$part,
                       OptionalAttr<AVE_VCVT_PPTypeAttr>:$pp);
  let results = (outs AveVector<[I16, I32, I64]>:$res);
  let assemblyFormat = "$src `,` $mask attr-dict `:`"
                       "type($src) `,` type($res) `,` type($mask)";
  let hasVerifier = 1;
  let extraClassDeclaration = opNameDeclaration;
}

def AVE_VFTruncIOp : AVE_LibFnOp<"vtrunci", [Pure, AVEElementwiseOpInterface, DeclareOpInterfaceMethods<AVELibraryFunctionOpInterface,["getOpLibraryCallName"]>]> {
  let summary = "Truncate integer operation for AVE.";
  let arguments = (ins AveVector<[I64, I32, I16]>:$src,
                       AveMaskType:$mask,
                       BoolAttr:$sat,
                       OptionalAttr<AVE_VCVT_PartTypeAttr>:$part,
                       OptionalAttr<AVE_VCVT_PPTypeAttr>:$pp,
                       OptionalAttr<HIVM_UnsignedModeAttr>:$uni);
  let results = (outs AveVector<[I32, I16, I8]>:$res);
  let assemblyFormat = "$src `,` $sat `,` $mask attr-dict `:`"
                       "type($src) `,`  type($res) `,` type($mask)";
  let hasVerifier = 1;
  let extraClassDeclaration = opNameDeclaration;
}

def AVE_VFTruncFOp : AVE_Op<"vtruncf", [Pure, AVEElementwiseOpInterface]> {
  let summary = "Truncate float operation for AVE.";
  let arguments = (ins AveVector<[BF16, F16, F32]>:$src,
                       AveMaskType:$mask,
                       HIVM_RoundModeAttr:$rnd,
                       BoolAttr:$sat,
                       AVE_VCVT_PartTypeAttr:$part,
                       OptionalAttr<AVE_VCVT_ModeTypeAttr>:$mode);
  let results = (outs AveVector<[BF16, F16,
#ifdef BSPUB_DAVINCI_BISHENGIR
      HiF8,
#endif
      F8E4M3FN, F8E5M2]>:$res);
  let assemblyFormat = "$src `,` $rnd `,` $sat `,` $part `,` $mask attr-dict `:`"
                       "type($src) `,` type($res) `,` type($mask)";
  let hasVerifier = 1;
}

def AVE_VFTruncE8M0FOp : AVE_Op<"vtruncf.e8m0", [Pure, AVEElementwiseOpInterface]> {
  let summary = "Truncate bf16 to e8m0 (scale) operation for AVE.";
  let arguments = (ins AveVector<[BF16]>:$src,
                       AveMaskType:$mask,
                       HIVM_RoundModeAttr:$rnd,
                       BoolAttr:$sat,
                       AVE_VCVT_PartTypeAttr:$part,
                       OptionalAttr<AVE_VCVT_ModeTypeAttr>:$mode);
  let results = (outs AveVector<[UI8]>:$res);
  let assemblyFormat = "$src `,` $rnd `,` $sat `,` $part `,` $mask attr-dict `:`"
                       "type($src) `,` type($res) `,` type($mask)";
}

def AVE_VFExtE8M0FOp : AVE_Op<"vextf.e8m0", [Pure, AVEElementwiseOpInterface]> {
  let summary = "Extend e8m0 (scale) to bf16 operation for AVE.";
  let arguments = (ins AveVector<[UI8]>:$src,
                       AveMaskType:$mask,
                       AVE_VCVT_PartTypeAttr:$part,
                       OptionalAttr<AVE_VCVT_ModeTypeAttr>:$mode);
  let results = (outs AveVector<[BF16]>:$res);
  let assemblyFormat = "$src `,` $part `,` $mask attr-dict `:`"
                       "type($src) `,` type($res) `,` type($mask)";
}

def AVE_VFTruncE6M2FOp : AVE_Op<"vtruncf.e6m2", [Pure, AVEElementwiseOpInterface]> {
  let summary = "Truncate bf16 to e6m2 operation for AVE.";
  let arguments = (ins AveVector<[BF16]>:$src,
                       AveMaskType:$mask,
                       HIVM_RoundModeAttr:$rnd,
                       AVE_VCVT_PartTypeAttr:$part,
                       OptionalAttr<AVE_VCVT_ModeTypeAttr>:$mode);
  let results = (outs AveVector<[UI8]>:$res);
  let assemblyFormat = "$src `,` $rnd `,` $part `,` $mask attr-dict `:`"
                       "type($src) `,` type($res) `,` type($mask)";
}

def AVE_VFExtE6M2FOp : AVE_Op<"vextf.e6m2", [Pure, AVEElementwiseOpInterface]> {
  let summary = "Extend e6m2 to bf16 operation for AVE.";
  let arguments = (ins AveVector<[UI8]>:$src,
                       AveMaskType:$mask,
                       AVE_VCVT_PartTypeAttr:$part);
  let results = (outs AveVector<[BF16]>:$res);
  let assemblyFormat = "$src `,` $part `,` $mask attr-dict `:`"
                       "type($src) `,` type($res) `,` type($mask)";
}

def AVE_VFExtRcpE6M2FOp : AVE_Op<"vextf.rcpe6m2", [Pure, AVEElementwiseOpInterface]> {
  let summary = "Extend reciprocal e6m2 (rcpe6m2) to bf16 operation for AVE.";
  let arguments = (ins AveVector<[UI8]>:$src,
                       AveMaskType:$mask,
                       AVE_VCVT_PartTypeAttr:$part);
  let results = (outs AveVector<[BF16]>:$res);
  let assemblyFormat = "$src `,` $part `,` $mask attr-dict `:`"
                       "type($src) `,` type($res) `,` type($mask)";
}

def AVE_VFFpToSIntOp : AVE_LibFnOp<"vfptosi", [Pure, AVEElementwiseOpInterface, DeclareOpInterfaceMethods<AVELibraryFunctionOpInterface,["getOpLibraryCallName","getOpLibraryCallInputs"]>]> {
  let summary = "Float to signed integer operation.";
  let arguments = (ins AveVector<[F32, F16, BF16]>:$src,
                       AveMaskType:$mask,
                       HIVM_RoundModeAttr:$rnd,
                       OptionalAttr<BoolAttr>:$sat,
                       OptionalAttr<AVE_VCVT_PartTypeAttr>:$part);
  let results = (outs AveVector<[I8, I16, I32, I64]>:$res);
  let assemblyFormat = "$src `,` $rnd `,` $mask attr-dict `:`"
                       "type($src) `,` type($mask) `,` type($res)";
  let extraClassDeclaration = opNameDeclaration;
  let hasVerifier = 1;
}

def AVE_VFFpToUIntOp : AVE_LibFnOp<"vfptoui", [Pure, AVEElementwiseOpInterface, DeclareOpInterfaceMethods<AVELibraryFunctionOpInterface,["getOpLibraryCallName","getOpLibraryCallInputs"]>]> {
  let summary = "Float to unsigned integer operation for AVE, only support f16->u8.";
  let arguments = (ins AveVector<[F16, F32]>:$src,
                       AveMaskType:$mask,
                       HIVM_RoundModeAttr:$rnd,
                       BoolAttr:$sat,
                       AVE_VCVT_PartTypeAttr:$part);
  let results = (outs AveVector<[I8, I16, I32, I64]>:$res);
  let assemblyFormat = "$src `,` $rnd `,` $sat `,` $part `,` $mask attr-dict `:`"
                       "type($src) `,` type($mask) `,` type($res)";
  let extraClassDeclaration = opNameDeclaration;
}

def AVE_VFSIntToFpOp : AVE_LibFnOp<"vsitofp", [Pure, AVEElementwiseOpInterface, DeclareOpInterfaceMethods<AVELibraryFunctionOpInterface,["getOpLibraryCallName","getOpLibraryCallInputs"]>]> {
  let summary = "Signed integer to float operation for AVE.";
  let arguments = (ins AveVector<[I8, I16, I32, I64]>:$src,
                       AveMaskType:$mask,
                       OptionalAttr<HIVM_RoundModeAttr>:$rnd,
                       OptionalAttr<AVE_VCVT_PartTypeAttr>:$part);
  let results = (outs AveVector<[F16, F32]>:$res);
  let assemblyFormat = "$src `,` $mask attr-dict `:`"
                       "type($src) `,` type($mask) `,` type($res)";
  let extraClassDeclaration = opNameDeclaration;
  let hasVerifier = 1;
}

def AVE_VFUIntToFpOp : AVE_Op<"vuitofp", [
  Pure,  AVEElementwiseOpInterface, DeclareOpInterfaceMethods<
            AVELibraryFunctionOpInterface,
            [ "getOpLibraryCallName", "getOpLibraryCallInputs" ]>
]> {
  let summary = "Unsigned integer to float operation for AVE, only support u8->f16 / u64->f32.";
  let arguments = (ins AveVector<[I8, I64]>:$src,
                       AveMaskType:$mask,
                       OptionalAttr<HIVM_RoundModeAttr>:$rnd,
                       AVE_VCVT_PartTypeAttr:$part);
  let results = (outs AveVector<[F16, F32]>:$res);
  let assemblyFormat = "$src `,` $part `,` $mask attr-dict `:`"
                       "type($src) `,` type($mask) `,` type($res)";
  let extraClassDeclaration = opNameDeclaration;
  let hasVerifier = 1;
}

def AVE_VFVtrcOp : AVE_Op<"vtrc", [Pure, AVEElementwiseOpInterface]> {
  let summary = "Just rounding a op.";
  let arguments = (ins AveVector<[F16, F32, BF16]>:$src,
                       HIVM_RoundModeAttr:$rnd,
                       AveMaskType:$mask);
  let results = (outs AveVector<[F16, F32, BF16]>:$res);
  let assemblyFormat = "$src `,` $rnd `,` $mask attr-dict `:`"
                       "type($src) `,` type($mask) `,` type($res)";
}

def AVE_VFCmpOp : AVE_LibFnOp<"vcmp", [
    Pure, AVEElementwiseOpInterface, AllTypesMatch<["lhs", "rhs"]>,DeclareOpInterfaceMethods<AVELibraryFunctionOpInterface,["getOpLibraryCallName"]>]> {
  let summary = "Compare operation for AVE.";
  let arguments = (ins AVE_CmpTypeAttr:$cmp,
                       AveExtValidVector:$lhs,
                       AveExtValidVector:$rhs,
                       AveMaskType:$mask);
  let results = (outs AveMaskType:$res);
  let assemblyFormat = "$cmp $lhs `,` $rhs `,` $mask attr-dict `:`"
                      "type($lhs) `,` type($mask) `->` type($res)";
  let extraClassDeclaration = opNameDeclaration;
}

def AVE_VFCmpS : AVE_LibFnOp<"vcmps", [Pure,
    TypesMatchWith<"the scalar should have the same type with the vector's element type",
                   "vec", "scalar", "getElementType($_self)">,
    DeclareOpInterfaceMethods<AVELibraryFunctionOpInterface,["getOpLibraryCallName"]>]> {
  let summary = "Compare vector with scalar operation for AVE.";
  let arguments = (ins AVE_CmpTypeAttr:$cmp,
                       AveExtValidVector:$vec,
                       AnyTypeOf<[I8, I16, I32, I64, BF16, F16, F32]>:$scalar,
                       AveMaskType:$mask);
  let results = (outs AveMaskType:$res);
  let assemblyFormat = "$cmp $vec `,` $scalar `,` $mask attr-dict `:`"
                       "type($vec) `,` type($scalar) `,` type($mask) `->` type($res)";
  let extraClassDeclaration = opNameDeclaration;
}

// TODO: Verify this.
def AVE_VFBroadcastScalarOp : AVE_LibFnOp<"scalar_broadcast", [Pure,DeclareOpInterfaceMethods<AVELibraryFunctionOpInterface,["getOpLibraryCallName"]>]> {
  let arguments = (ins AnyTypeOf<[I1, I8, I16, I32, I64, BF16, F16, F32
#ifdef BSPUB_DAVINCI_BISHENGIR
  , HiF8
#endif
  , F8E4M3FN, F8E5M2]>:$src);
  let results = (outs AveVector<[I1, I8, I16, I32, I64, BF16, F16, F32,
#ifdef BSPUB_DAVINCI_BISHENGIR
      HiF8,
#endif
      F8E4M3FN, F8E5M2]>:$res);
  let assemblyFormat = "$src attr-dict `:` type($src) `->` type($res)";
  let extraClassDeclaration = opNameDeclaration;
}

def AVE_VectorBroadcastType : AnyTypeOf<[AveExtValidVector
#ifdef BSPUB_DAVINCI_BISHENGIR
    , AveVector<[HiF8]>
#endif
    ]>;

def HIVM_VFBroadcastVectorOp : AVE_LibFnOp<"vector_broadcast", [Pure,DeclareOpInterfaceMethods<AVELibraryFunctionOpInterface,["getOpLibraryCallName","getOpLibraryCallInputs"]>]> {
  let arguments = (ins AVE_VectorBroadcastType:$src,
                       AveMaskType:$mask,
                       BoolAttr: $low);
  let results = (outs AVE_VectorBroadcastType:$res);
  let assemblyFormat = "$src `,` $mask `,` $low attr-dict `:` type($src) `,` type($mask) `->` type($res)";
  let extraClassDeclaration = opNameDeclaration;
}

def AVE_VFBroadcastScalarMaskOp : AVE_LibFnOp<"broadcast", [Pure,DeclareOpInterfaceMethods<AVELibraryFunctionOpInterface,["getOpLibraryCallName"]>]> {
  let arguments = (ins AnyTypeOf<[I8, I16, I32, I64, BF16, F16, F32,
#ifdef BSPUB_DAVINCI_BISHENGIR
      HiF8,
#endif
      F8E4M3FN, F8E5M2]>:$src,
                       AveMaskType:$mask);
  let results = (outs AveVector<[I8, I16, I32, I64, BF16, F16, F32,
#ifdef BSPUB_DAVINCI_BISHENGIR
      HiF8,
#endif
      F8E4M3FN, F8E5M2]>:$res);
  let assemblyFormat = "$src `,` $mask attr-dict `:` type($src) `,` type($mask) `->` type($res)";
  let extraClassDeclaration = opNameDeclaration;
}

def AVE_VFVCIOp : AVE_LibFnOp<"vci", [Pure,DeclareOpInterfaceMethods<AVELibraryFunctionOpInterface,["getOpLibraryCallName","getOpLibraryCallInputs"]>]> {
  // index, increase_p
  let arguments = (ins AnyTypeOf<[I8, I16, I32, I64, F16, F32]>:$index, AVE_VCITypeAttr:$increase_p);
  let results = (outs AveVector<[I8, I16, I32, I64, F16, F32]>:$res);
  let assemblyFormat = "$index `,` $increase_p attr-dict `:` type($index) `,` type($res)";
  let extraClassDeclaration = opNameDeclaration;
}

// Preg type casting operation,
// This operation convert the mask type among b8, b16, or b32. To implement
// the conversion, Hardware can use interleave/deinterleave with mask type.
// TODO: Constraint the mask length should be the same between src and res.
def AVE_VFPregTypeCastOp : AVE_Op<"preg.cast", [Pure]> {
  let summary = "Preg type casting operation.";
  let arguments = (ins AveMaskType:$src,
                       AVE_PregCastModeAttr:$preg_cast_mode);
  let results = (outs AveMaskType:$res);
  let assemblyFormat = "$src $preg_cast_mode attr-dict `:` type($src) `->` type($res)";
  let hasCanonicalizer = 1;
}

// Logical predicate operations. Unlike preg.cast, their vector lengths are
// part of the contract, and pack explicitly initializes the unused half.
class AVE_PregPackBaseOp<string mnemonic> : AVE_Op<mnemonic, [Pure]> {
  let arguments = (ins VectorOfRankAndType<[1], [I1]>:$src, I32Attr:$part);
  let results = (outs VectorOfRankAndType<[1], [I1]>:$res);
  let assemblyFormat = [{
    $src `,` $part attr-dict `:` type($src) `->` type($res)
  }];
  let hasVerifier = 1;
  let builders = [OpBuilder<(ins "Value":$src, "int32_t":$part)>];
}

def AVE_PregPackOp : AVE_PregPackBaseOp<"preg.pack"> {
  let summary = "Place a logical predicate in one half of a larger predicate";
  let description = [{
    For N = 64 or 128, returns 2N logical lanes. For part = 0 (lower) or
    1 (higher), res[part*N+i] = src[i]; the other half is false. The source
    and result use the natural predicate densities for their logical lengths.
    This operation does not fold through preg.cast.
  }];
}

def AVE_PregUnpackOp : AVE_PregPackBaseOp<"preg.unpack"> {
  let summary = "Select a continuous half of a logical predicate";
  let description = [{
    For N = 128 or 256, returns N/2 logical lanes, with
    res[i] = src[part*(N/2)+i]. Part is 0 (lower) or 1 (higher).
    Physical predicate spacing is an implementation detail of lowering.
  }];
}

class AVE_PregInterleaveBaseOp<string mnemonic>
    : AVE_Op<mnemonic, [Pure, AllTypesMatch<["src0", "src1", "res0", "res1"]>]> {
  let arguments = (ins VectorOfRankAndType<[1], [I1]>:$src0,
                       VectorOfRankAndType<[1], [I1]>:$src1);
  let results = (outs VectorOfRankAndType<[1], [I1]>:$res0,
                      VectorOfRankAndType<[1], [I1]>:$res1);
  let assemblyFormat = [{
    $src0 `,` $src1 attr-dict `:` type($src0)
  }];
  let hasVerifier = 1;
  let builders = [OpBuilder<(ins "Value":$src0, "Value":$src1), [{
    build($_builder, $_state, src0.getType(), src0.getType(), src0, src1);
  }]>];
}

def AVE_PregInterleaveOp : AVE_PregInterleaveBaseOp<"preg.interleave"> {
  let summary = "Interleave two logical predicates";
  let description = [{
    For matching N = 64, 128 or 256, interleave src0[i], src1[i] and split
    the resulting 2N lanes into res0 and res1, each containing N lanes.
    Both results retain the input predicate density.
  }];
}

def AVE_PregDeinterleaveOp : AVE_PregInterleaveBaseOp<"preg.deinterleave"> {
  let summary = "Deinterleave two concatenated logical predicates";
  let description = [{
    For matching N = 64, 128 or 256, concatenate src0 and src1. Res0 contains
    the even logical lanes, and res1 the odd lanes. Inverse of preg.interleave.
  }];
}

def AVE_VFRegisterGatherOp
    : AVE_Op<"vselr", [Pure, AllTypesMatch<["src", "res"]>]> {
  let summary = "Gather lanes from a full vector register";
  let description = [{
    res[i] = mask[i] ? src[index[i]] : zero. Source and result are full
    2048-bit registers with 8/16/32-bit integer or floating-point elements.
    Indices are signless integers interpreted as unsigned, with the same
    width and lane count as the source. Every index must be in [0, N), even
    for inactive result lanes; duplicates are allowed. Floating-point values
    are moved bit for bit, including NaN payloads. There is no memory access.
  }];
  let arguments = (ins AnyVectorOfAnyRank:$src,
                       AnyVectorOfAnyRank:$index,
                       VectorOfRankAndType<[1], [I1]>:$mask);
  let results = (outs AnyVectorOfAnyRank:$res);
  let assemblyFormat = [{
    $src `,` $index `,` $mask attr-dict `:` type($src) `,` type($index) `,`
    type($mask)
  }];
  let hasVerifier = 1;
  let builders = [OpBuilder<(ins "Value":$src, "Value":$index, "Value":$mask), [{
    build($_builder, $_state, src.getType(), src, index, mask);
  }]>];
}

def AVE_GroupReductionOp : AVE_Op<"group_reduction", [Pure]> {
  let summary = "Ascend950 reduction of eight independent 32-byte groups";
  let description = [{
    Reduce active source lanes within each contiguous 32-byte block of a
    full 2048-bit register. The eight results occupy lanes 0..7 of a full
    result register; all remaining result lanes are zero. The mask selects
    input contributions, and has the source lane count.

    Supports add/min/max on signless i16/i32, f16 and f32. The cast attribute
    selects integer signedness; floating-point operands require cast_signed.
    Integer i16 add widens to i32 (64 result lanes); all other combinations
    preserve the source type. Integer i32 add wraps modulo 2^32. Empty sums
    are zero; empty min/max and floating-point order, NaNs and signed zeros
    follow the target's native reduction semantics. No reassociation or
    fast-math is implied. Only Ascend950 is supported; Ascend960's distinct
    group semantics require a separate implementation.
  }];
  let arguments = (ins AVE_CombiningKindAttr:$kind,
                       AnyVectorOfAnyRank:$src,
                       VectorOfRankAndType<[1], [I1]>:$mask,
                       DefaultValuedAttr<HIVM_TypeFnAttr,
                                         "hivm::TypeFn::cast_signed">:$cast);
  let results = (outs AnyVectorOfAnyRank:$res);
  let assemblyFormat = [{
    $kind $src `,` $mask attr-dict `:` type($src) `,` type($mask) `->` type($res)
  }];
  let hasVerifier = 1;
  let builders = [OpBuilder<(ins "CombiningKind":$kind, "Value":$src,
                                "Value":$mask, "hivm::TypeFn":$cast)>];
}

def AVE_VFSelectOp : AVE_LibFnOp<"vsel", [
    Pure,
    AllTypesMatch<["true_value", "false_value", "res"]>,DeclareOpInterfaceMethods<AVELibraryFunctionOpInterface,["getOpLibraryCallName"]>]> {
  let arguments = (ins AveMaskType:$mask,
                       AveExtValidVector:$true_value,
                       AveExtValidVector:$false_value);
  let results = (outs AveExtValidVector:$res);
  let assemblyFormat = "$mask `,` $true_value `,` $false_value attr-dict `:`"
                       "type($mask) `,` type($res)";
  let extraClassDeclaration = opNameDeclaration;
}

// Byte-mask masked move: only the Ascend960 (V121) target has the vselrv2
// instruction, which has no else operand. The false branch is therefore an
// implicit zero fill: res = (mask_lane != 0) ? true_value : 0.
def AVE_VFSelectRv2Op : AVE_Op<"vselrv2", [Pure,
    AllTypesMatch<["true_value", "res"]>]> {
  let summary = "AVE regbased byte-mask select (masked move) operation.";
  let description = [{
    Performs a byte-mask masked move, where `mask` is an 8-bit data register
    (vector of u8/s8/i8): res = (mask_lane != 0) ? true_value : 0. Only the
    Ascend960 (V121) target provides the vselrv2 instruction.
  }];
  let arguments = (ins AveByteMaskVector:$mask,
                       AveExtValidVector:$true_value);
  let results = (outs AveExtValidVector:$res);
  let assemblyFormat = "$mask `,` $true_value attr-dict `:`"
                       "type($mask) `,` type($res)";
}

def AVE_VFPltOp : AVE_Op<"plt", [Pure]> {
  let summary = [{
  PLT operation on ISA.

  if true_shape >= VL/bit_width_of(mask_type), then result all true, otherwise the part
  of true_shape will be true and the rest will be false.

  the second result is the new true_shape, $new_true_shape = $true_shape - VL/bit_width_of($mask_type).
  }];
  let arguments = (ins Index:$true_shape);
  let results = (outs AveMaskType:$res,
                      Index:$new_true_shape);
  let assemblyFormat = "$true_shape attr-dict `:` type($res) `,` type($new_true_shape)";
}

def AVE_VFPltMOp : AVE_Op<"pltm", [Pure]> {
  let summary = [{
  PLTM operation on ISA. It takes two integers as input: offset and ub.

  For each bit b in res at index i, b = (i + offset < ub).
  Note this is different from the hardware instruction, where the above equation is b = (i + offset * VL_t < ub)
  This difference is fixed during conversion to AVE Intrin.
  }];
  let arguments = (ins Index:$offset, Index:$ub);
  let results = (outs AveMaskType:$res);
  let assemblyFormat = "$offset `,` $ub attr-dict `:` type($res)";
}

def AVE_VFPgeOp : AVE_Op<"pge", [Pure]> {
  let summary = [{
  PGE operation on ISA.

  the result is a mask vector set according to the $pattern.
  }];
  let arguments = (ins AVE_PgePatternAttr:$pattern);
  let results = (outs AveMaskType:$res);
  let assemblyFormat = "$pattern attr-dict `:` type($res)";
}

def AVE_VFLoadOp : AVE_LibFnOp<"vload", [Pure,DeclareOpInterfaceMethods<AVELibraryFunctionOpInterface,["getOpLibraryCallName","getOpLibraryCallInputs"]>]> {
  let summary = "Load operation for AVE.";
  let arguments = (ins AVE_LoadDistAttr:$pattern,
                       Arg<AnyMemRef, "load base", [MemRead]>:$base, Variadic<Index>:$indices);
  let results = (outs AveVector<[I1, I8, I16, I32, I64, BF16, F16, F32, F8E5M2
#ifdef BSPUB_DAVINCI_BISHENGIR
  , HiF8
#endif
  , F8E4M3FN]>:$res,
                      Optional<AveVector<[I1, I8, I16, I32, I64, BF16, F16, F32, F8E5M2,
#ifdef BSPUB_DAVINCI_BISHENGIR
                          HiF8,
#endif
                          F8E4M3FN]>>:$res1);
  let assemblyFormat = "$pattern $base `[` $indices `]` attr-dict `:`"
                       "type($base) `into` type($res) ( `,` type($res1)^)?";
  let extraClassDeclaration =  opNameDeclaration # [{
    MemRefType getMemRefType() {
      return ::llvm::cast<MemRefType>(getBase().getType());
    }
    VectorType getVectorType() {
      return ::llvm::cast<VectorType>(getRes().getType());
    }
  }];
  let hasVerifier = 1;
  let builders = [
    OpBuilder<(ins "::mlir::Type":$vec, "::mlir::Value":$base, "::mlir::Value":$offset), [{
      build($_builder, $_state, vec, base, ::mlir::ValueRange{offset});
    }]>,
    OpBuilder<(ins "::mlir::Type":$vec, "::mlir::Value":$base, "::mlir::ValueRange":$indices), [{
      auto loadPattern = symbolizeLoadDist("NORM").value();
      auto attr = LoadDistAttr::get($_builder.getContext(), loadPattern);

      $_state.getOrAddProperties<Properties>().pattern = attr;
      $_state.addOperands(base);
      $_state.addOperands(indices);
      $_state.addTypes(vec);
    }]>
  ];
}

def AVE_VFUnalignedMaskedStoreOp : AVE_Op<"unaligned.masked.store"> {
  let summary = "Unaligned masked store operation for AVE.";
  let arguments = (ins Arg<AnyMemRef, "store base", [MemWrite]>:$base,
                       Variadic<Index>:$indices,
                       AveMaskType:$mask,
                       AveVector<[I8, I16, I32, I64, BF16, F16, F32,
#ifdef BSPUB_DAVINCI_BISHENGIR
                           HiF8,
#endif
                           F8E4M3FN]>:$val);
  let assemblyFormat = "$base `[` $indices `]` `,` $mask `,` $val attr-dict `:`"
                       "type($base) `,` type($mask) `,` type($val)";
  let extraClassDeclaration = [{
    MemRefType getMemRefType() {
      return ::llvm::cast<MemRefType>(getBase().getType());
    }
    VectorType getVectorType() {
      return ::llvm::cast<VectorType>(getVal().getType());
    }
  }];
  let builders = [
    OpBuilder<(ins "::mlir::Value":$base, "::mlir::Value":$offset, "::mlir::Value":$mask, "::mlir::Value":$val), [{
      $_state.addOperands(base);
      $_state.addOperands({offset});
      $_state.addOperands(mask);
      $_state.addOperands(val);
    }]>
  ];
}

def AVE_VFStoreWithStrideOp : AVE_LibFnOp<"store_with_stride",[]> {
  let summary = "Masked store with stride operation for AVE.";
  let arguments = (ins Arg<AnyMemRef, "store base", [MemWrite]>:$base,
                       Variadic<Index>:$indices,
                       Index:$stride,
                       AveMaskType:$mask,
                       AveVector<[I8, I16, I32, BF16, F16, F32,
#ifdef BSPUB_DAVINCI_BISHENGIR
                           HiF8,
#endif
                           F8E4M3FN, F8E5M2]>:$val);
  let assemblyFormat = "$base `[` $indices `]` `,` $stride `,` $mask `,` $val attr-dict `:`"
                       "type($base) `,` type($mask) `,` type($val)";
  let extraClassDeclaration = opNameDeclaration # [{
    MemRefType getMemRefType() {
      return ::llvm::cast<MemRefType>(getBase().getType());
    }
    VectorType getVectorType() {
      return ::llvm::cast<VectorType>(getVal().getType());
    }
  }];
  let builders = [
    OpBuilder<(ins "::mlir::Value":$base, "::mlir::ValueRange":$indices, "::mlir::Value":$stride, "::mlir::Value":$mask, "::mlir::Value":$val), [{
      $_state.addOperands(base);
      $_state.addOperands(indices);
      $_state.addOperands(stride);
      $_state.addOperands(mask);
      $_state.addOperands(val);
    }]>
  ];
}

def AVE_VFMaskedStoreOp : AVE_LibFnOp<"masked_store",[DeclareOpInterfaceMethods<AVELibraryFunctionOpInterface,["getOpLibraryCallName","getOpLibraryCallInputs"]>]> {
  let summary = "Masked store operation for AVE.";
  let arguments = (ins AVE_StoreDistAttr:$pattern,
                       Arg<AnyMemRef, "store base", [MemWrite]>:$base,
                       Variadic<Index>:$indices,
                       AveMaskType:$mask,
                       AveVector<[I1, I8, I16, I32, I64, BF16, F16, F32,
#ifdef BSPUB_DAVINCI_BISHENGIR
                           HiF8,
#endif
                           F8E4M3FN, F8E5M2]>:$val);
  let assemblyFormat = "$pattern $base `[` $indices `]` `,` $mask `,` $val attr-dict `:`"
                       "type($base) `,` type($mask) `,` type($val)";
  let extraClassDeclaration = opNameDeclaration # [{
    MemRefType getMemRefType() {
      return ::llvm::cast<MemRefType>(getBase().getType());
    }
    VectorType getVectorType() {
      return ::llvm::cast<VectorType>(getVal().getType());
    }
  }];
  // let hasVerifier = 1;
  let builders = [
    OpBuilder<(ins "::mlir::Value":$base, "::mlir::ValueRange":$indices, "::mlir::Value":$mask, "::mlir::Value":$val), [{
      auto elementTypeBitWidth = mlir::dyn_cast<ShapedType>(base.getType()).getElementTypeBitWidth();

      std::string pattern = "NORM_B" + std::to_string(elementTypeBitWidth);
      auto storePattern = symbolizeStoreDist(pattern).value();
      auto attr = StoreDistAttr::get($_builder.getContext(), storePattern);

      $_state.getOrAddProperties<Properties>().pattern = attr;
      $_state.addOperands(base);
      $_state.addOperands(indices);
      $_state.addOperands(mask);
      $_state.addOperands(val);
    }]>,
    OpBuilder<(ins "::mlir::Value":$base, "::mlir::Value":$offset, "::mlir::Value":$mask, "::mlir::Value":$val), [{
      build($_builder, $_state, base, ::mlir::ValueRange{offset}, mask, val);
    }]>
  ];
}

def AVE_VFInterleaveOp : AVE_LibFnOp<"vintlv", [
    Pure, AllTypesMatch<["src1", "src2"]>, AllTypesMatch<["res1", "res2"]>, DeclareOpInterfaceMethods<AVELibraryFunctionOpInterface,["getOpLibraryCallName"]>]> {
  let arguments = (ins AveExtValidVector:$src1,
                       AveExtValidVector:$src2,
                       OptionalAttr<AVE_LayoutChangeAttr>:$layout_change);
  let results = (outs AveExtValidVector:$res1,
                      AveExtValidVector:$res2);
  let assemblyFormat = "$src1 `,` $src2 attr-dict `:` type($src1) `,` type($res1)";
  let extraClassDeclaration = opNameDeclaration;
  let builders = [
    OpBuilder<(ins "mlir::Type":$res1, "mlir::Type":$res2, "mlir::Value":$src1, "mlir::Value":$src2), [{
      build($_builder, $_state, res1, res2, src1, src2, nullptr);
    }]>,
    OpBuilder<(ins "mlir::Type":$res1, "mlir::Type":$res2, "mlir::Value":$src1, "mlir::Value":$src2, "mlir::hivmave::Layout_Change":$layout), [{
      auto attr = Layout_ChangeAttr::get($_builder.getContext(), layout);
      build($_builder, $_state, res1, res2, src1, src2, attr);
    }]>,
  ];
}

def AVE_VFDeInterleaveOp : AVE_LibFnOp<"vdintlv", [
    Pure, AllTypesMatch<["src1", "src2"]>, AllTypesMatch<["res1", "res2"]>, DeclareOpInterfaceMethods<AVELibraryFunctionOpInterface,["getOpLibraryCallName"]>]> {
  let arguments = (ins AveExtValidVector:$src1,
                       AveExtValidVector:$src2,
                       OptionalAttr<AVE_LayoutChangeAttr>:$layout_change);
  let results = (outs AveExtValidVector:$res1,
                      AveExtValidVector:$res2);
  let assemblyFormat = "$src1 `,` $src2 attr-dict `:` type($src1) `,` type($res1)";
  let extraClassDeclaration = opNameDeclaration;
  let builders = [
    OpBuilder<(ins "mlir::Type":$res1, "mlir::Type":$res2, "mlir::Value":$src1, "mlir::Value":$src2), [{
      build($_builder, $_state, res1, res2, src1, src2, nullptr);
    }]>,
    OpBuilder<(ins "mlir::Type":$res1, "mlir::Type":$res2, "mlir::Value":$src1, "mlir::Value":$src2, "mlir::hivmave::Layout_Change":$layout), [{
      auto attr = Layout_ChangeAttr::get($_builder.getContext(), layout);
      build($_builder, $_state, res1, res2, src1, src2, attr);
    }]>,
  ];
}

def AVE_VFMemBarOp : AVE_Op<"membar", [AllTypesMatch<["src"]>]> {
  let arguments = (ins I32:$src);
  let summary = "Memory barrier operation for AVE.";
  let assemblyFormat = "$src attr-dict";
}

def AVE_ReductionOp :
  AVE_Op<"reduction", [Pure,
     PredOpTrait<"source operand vector and result have same element type",
                 TCresVTEtIsSameAsOpBase<0, 0>>,
     AllShapesMatch<["vector", "result"]>,
     DeclareOpInterfaceMethods<AVELibraryFunctionOpInterface,["getOpLibraryCallName"]>
     ]>,
     Arguments<(ins AVE_CombiningKindAttr:$kind,
                AnyVectorOfAnyRank:$vector,
                VectorOfRankAndType<[1], [I1]>:$mask)>,
     Results<(outs AnyVectorOfAnyRank:$result)> {
  let summary = "reduction operation";
  let description = [{
    Reduces an 1-d vector "horizontally" into a vector using the given
    operation.

    Not that these operations are restricted to 1-D vectors to remain close to
    the ave ops. Result will be placed at the first position of vector.

    Example:

    ```mlir
    %1 = ave.reduction <add>, %0, %mask : vector<64xf32>, vector<64xi1> -> vector<64xf32>
    ```
  }];
  let extraClassDeclaration = [{
    VectorType getSourceVectorType() {
      return ::llvm::cast<VectorType>(getVector().getType());
    }

    VectorType getMaskVectorType() {
      return ::llvm::cast<VectorType>(getMask().getType());
    }

    bool isUnsigned() {
      switch(getKind()) {
        case CombiningKind::UMAX:
        case CombiningKind::UMIN:
          return true;
        default:
          return false;
      }
    }
  }];
  let assemblyFormat = "$kind `,` $vector `,` $mask attr-dict"
                       " `:` type($vector) `,` type($mask) `->` type($result)";
}

// Base class for shift operations
class AVE_ShiftOp<string mnemonic, list<Trait> traits = []> :
    AVE_LibFnOp<mnemonic, !listconcat(traits,
      [Pure, AllTypesMatch<["lhs", "rhs", "out"]>])> {
  let summary = "Ave shift op " # mnemonic # ".";
  let arguments = (ins AveVector<[I8, I16, I32, I64]>:$lhs,
                       AveVector<[I8, I16, I32, I64]>:$rhs,
                       AveMaskType:$mask,
                       I1:$sign);
  let results = (outs AveVector<[I8, I16, I32, I64]>:$out);

  let assemblyFormat = [{
    $lhs `,` $rhs `,` $mask `,` $sign attr-dict `:` type($lhs) `,` type($mask)
  }];
}

// Left shift operation
def AVE_VFShlOp : AVE_ShiftOp<"vshl", [DeclareOpInterfaceMethods<AVELibraryFunctionOpInterface,["getOpLibraryCallName"]>]> {
  let description = [{
    Performs left shift operations. The `sign` attribute determines whether
    the operation treats values as signed (arithmetic shift) or unsigned (logical shift).

    Syntax: VSHL.type Vd, Vn, Vm, Pg, #sign
  }];
  let extraClassDeclaration = opNameDeclaration;
}

// Right shift operation
def AVE_VFShrOp : AVE_ShiftOp<"vshr", [DeclareOpInterfaceMethods<AVELibraryFunctionOpInterface,["getOpLibraryCallName"]>]> {
  let description = [{
    Performs right shift operations. The `sign` attribute determines whether
    the operation treats values as signed (arithmetic shift) or unsigned (logical shift).

    Syntax: VSHR.type Vd, Vn, Vm, Pg, #sign
  }];
  let extraClassDeclaration = opNameDeclaration;
}

//
//// Unary Ops
//

def AVE_VFAbsOp : AVE_UnaryOp<"vabs",[DeclareOpInterfaceMethods<AVELibraryFunctionOpInterface,["getOpLibraryCallName"]>]>{
  let extraClassDeclaration = opNameDeclaration;
}

def AVE_VFNegOp : AVE_UnaryOp<"vneg",[DeclareOpInterfaceMethods<AVELibraryFunctionOpInterface,["getOpLibraryCallName"]>]>{
  let extraClassDeclaration = opNameDeclaration;
}

def AVE_VFNotOp : AVE_UnaryOp<"vnot", [DeclareOpInterfaceMethods<AVELibraryFunctionOpInterface,["getOpLibraryCallName"]>]>{
  let extraClassDeclaration = opNameDeclaration;
}

def AVE_VFExpOp : AVE_UnaryOp<"vexp">;
def AVE_VFSqrtOp : AVE_UnaryOp<"vsqrt">;
def AVE_VFSqrtFHPOp : AVE_UnaryOp<"vsqrtfhp",[DeclareOpInterfaceMethods<AVELibraryFunctionOpInterface,["getOpLibraryCallName"]>]>{
  let extraClassDeclaration = opNameDeclaration;
}
def AVE_VFRsqrtOp : AVE_UnaryOp<"vrsqrt">;
def AVE_VFLnOp : AVE_UnaryOp<"vln">;
def AVE_VFReluOp : AVE_UnaryOp<"vrelu">;
//
//// Binary Ops
//

def AVE_VFAddOp : AVE_BinaryOp<"vadd",[DeclareOpInterfaceMethods<AVELibraryFunctionOpInterface,["getOpLibraryCallName"]>]>{
  let extraClassDeclaration = opNameDeclaration;
}

def AVE_VFMulOp : AVE_BinaryOp<"vmul",[DeclareOpInterfaceMethods<AVELibraryFunctionOpInterface,["getOpLibraryCallName"]>]>{
  let extraClassDeclaration = opNameDeclaration;
}

def AVE_VFSubOp : AVE_BinaryOp<"vsub",[DeclareOpInterfaceMethods<AVELibraryFunctionOpInterface,["getOpLibraryCallName"]>]>{
  let extraClassDeclaration = opNameDeclaration;
}

def AVE_VFDivOp : AVE_BinaryOp<"vdiv",[DeclareOpInterfaceMethods<AVELibraryFunctionOpInterface,["getOpLibraryCallName"]>]>{
  let arguments = (ins AveVector<[I16, I32, F16, F32, I64, UI64]>:$lhs,
                       AveVector<[I16, I32, F16, F32, I64, UI64]>:$rhs,
                       AveMaskType:$mask,
                       DefaultValuedAttr<HIVM_TypeFnAttr, "hivm::TypeFn::cast_signed">:$cast);
  let extraClassDeclaration = opNameDeclaration;
}

def AVE_VFDivfOp : AVE_BinaryOp<"vdivf">{
  let extraClassDeclaration = opNameDeclaration;
} //fdiv

def AVE_VFMaxOp : AVE_BinaryOp<"vmax",[DeclareOpInterfaceMethods<AVELibraryFunctionOpInterface,["getOpLibraryCallName"]>]>{
  let extraClassDeclaration = opNameDeclaration;
}

def AVE_VFMinOp : AVE_BinaryOp<"vmin",[DeclareOpInterfaceMethods<AVELibraryFunctionOpInterface,["getOpLibraryCallName"]>]>{
  let extraClassDeclaration = opNameDeclaration;
}

def AVE_VMaxSIOp : AVE_BinaryOp<"vsmax",[DeclareOpInterfaceMethods<AVELibraryFunctionOpInterface,["getOpLibraryCallName"]>]>{
  let extraClassDeclaration = opNameDeclaration;
  let intrinsicName = "vmax";
}

def AVE_VMinSIOp : AVE_BinaryOp<"vsmin",[DeclareOpInterfaceMethods<AVELibraryFunctionOpInterface,["getOpLibraryCallName"]>]>{
  let extraClassDeclaration = opNameDeclaration;
  let intrinsicName = "vmin";
}

def AVE_VMaxUIOp : AVE_BinaryOp<"vumax",[DeclareOpInterfaceMethods<AVELibraryFunctionOpInterface,["getOpLibraryCallName"]>]>{
  let extraClassDeclaration = opNameDeclaration;
  let intrinsicName = "vmax";
}

def AVE_VMinUIOp : AVE_BinaryOp<"vumin",[DeclareOpInterfaceMethods<AVELibraryFunctionOpInterface,["getOpLibraryCallName"]>]>{
  let extraClassDeclaration = opNameDeclaration;
  let intrinsicName = "vmin";
}

def AVE_VFDivFHPOp : AVE_BinaryOp<"vdivfhp",[DeclareOpInterfaceMethods<AVELibraryFunctionOpInterface,["getOpLibraryCallName"]>]>{
  let extraClassDeclaration = opNameDeclaration;
}

def AVE_VFModOp : AVE_BinaryOp<"vmod",[DeclareOpInterfaceMethods<AVELibraryFunctionOpInterface,["getOpLibraryCallName"]>]>{
  let extraClassDeclaration = opNameDeclaration;
}

def AVE_VFModUIOp : AVE_BinaryOp<"vmodui",[DeclareOpInterfaceMethods<AVELibraryFunctionOpInterface,["getOpLibraryCallName"]>]>{
  let extraClassDeclaration = opNameDeclaration;
}

def AVE_VFAbsDiffOp : AVE_BinaryOp<"vabs_diff">;
def AVE_VFSaddOp : AVE_BinaryOp<"vsadd">;
def AVE_VFSsubOp : AVE_BinaryOp<"vssub">;
def AVE_VFRndOp : AVE_BinaryOp<"vrnd">;
def AVE_VFPReluOp : AVE_BinaryOp<"vprelu">;

def AVE_VFAndOp : AVE_BinaryOp<"vand",[DeclareOpInterfaceMethods<AVELibraryFunctionOpInterface,["getOpLibraryCallName"]>]>{
  let extraClassDeclaration = opNameDeclaration;
}

def AVE_VFOrOp : AVE_BinaryOp<"vor",[DeclareOpInterfaceMethods<AVELibraryFunctionOpInterface,["getOpLibraryCallName"]>]>{
  let extraClassDeclaration = opNameDeclaration;
}

def AVE_VFXorOp : AVE_BinaryOp<"vxor",[DeclareOpInterfaceMethods<AVELibraryFunctionOpInterface,["getOpLibraryCallName"]>]>{
  let extraClassDeclaration = opNameDeclaration;
}

def AVE_VFExpdifOp : AVE_BinaryOp<"vexpdif">{
  let extraClassDeclaration = opNameDeclaration;
}

def AVE_VFVMULLOp : AVE_VmullBinaryOp<"mull", [DeclareOpInterfaceMethods<AVELibraryFunctionOpInterface,["getOpLibraryCallName"]>]> {
  let extraClassDeclaration = opNameDeclaration;
}

// Pairwise adjacent-lane sum.
def AVE_VcpaddOp
    : AVE_LibFnOp<"vcpadd", [Pure, AVEUnaryOpInterface,
                             AllTypesMatch<["src", "res"]>]> {
  let summary = "AVE pairwise adjacent-lane sum.";
  let arguments = (ins AveVector<[F16, F32]>:$src,
                       AveMaskType:$mask);
  let results = (outs AveVector<[F16, F32]>:$res);
  let assemblyFormat = [{
    $src `,` $mask attr-dict `:` type($src) `,` type($mask)
  }];
  let extraClassDeclaration = opNameDeclaration;
}

// Stable compaction of active lanes toward the low lanes.
def AVE_VsqzOp
    : AVE_LibFnOp<"vsqz", [AllTypesMatch<["src", "res"]>]> {
  let summary = "AVE squeeze selected lanes toward the low lanes.";
  let arguments = (ins AveVector<[I8, I16, I32, BF16, F16, F32]>:$src,
                       AveMaskType:$mask,
                       DefaultValuedAttr<AVE_SqueezeStoreModeAttr,
                                         "SqueezeStoreMode::STORED">:$squeeze_store);
  let results = (outs AveVector<[I8, I16, I32, BF16, F16, F32]>:$res);
  let assemblyFormat = [{
    $src `,` $mask attr-dict `:` type($src) `,` type($mask)
  }];
  let extraClassDeclaration = opNameDeclaration;
}

// Carry/borrow arithmetic. CCE uses carry/no-borrow predicates for
// subtraction; these ops expose that polarity directly.
class AVE_CarryTernaryOp<string mnemonic>
    : AVE_LibFnOp<mnemonic, [Pure, AllTypesMatch<["src0", "src1", "res"]>,
                             AllTypesMatch<["mask", "carry_in", "carry"]>]> {
  let arguments = (ins AveVector<[I32]>:$src0,
                       AveVector<[I32]>:$src1,
                       AveMaskType:$carry_in,
                       AveMaskType:$mask,
                       DefaultValuedAttr<HIVM_TypeFnAttr,
                                         "hivm::TypeFn::cast_signed">:$cast);
  let results = (outs AveVector<[I32]>:$res,
                      AveMaskType:$carry);
  let assemblyFormat = [{
    $src0 `,` $src1 `,` $carry_in `,` $mask attr-dict `:` type($src0) `,`
    type($src1) `,` type($carry_in) `,` type($mask) `->` type($res) `,`
    type($carry)
  }];
  let extraClassDeclaration = opNameDeclaration;
}

def AVE_VaddcsOp : AVE_CarryTernaryOp<"vaddcs">;
def AVE_VsubcsOp : AVE_CarryTernaryOp<"vsubcs">;

// Exclusive prefix count of an active-lane predicate.
def AVE_VusqzOp
    : AVE_LibFnOp<"vusqz", [Pure]> {
  let summary = "AVE exclusive prefix count of a predicate.";
  let arguments = (ins AveMaskType:$mask);
  let results = (outs AveVector<[I8, I16, I32, BF16]>:$res);
  let assemblyFormat = [{
    $mask attr-dict `:` type($mask) `->` type($res)
  }];
  let extraClassDeclaration = opNameDeclaration;
}

def AVE_VFVpackOp
    : AVE_LibFnOp<"vpack", [Pure, DeclareOpInterfaceMethods<
                                      AVELibraryFunctionOpInterface,
                                      ["getOpLibraryCallName"]>]> {
  let summary = "Pack operation for AVE.";
  let arguments = (ins AveExtValidVector:$src,
                       DefaultValuedAttr<I32Attr, "0">:$part);
  let results = (outs AveExtValidVector:$res);
  let assemblyFormat = "$src `,` $part attr-dict `:` type($src) `->` type($res)";
  let hasVerifier = 1;
  let extraClassDeclaration = opNameDeclaration;
}

def AVE_VFVunpackOp : AVE_LibFnOp<"vunpack", [
    Pure, AllTypesMatch<["src", "res"]>, DeclareOpInterfaceMethods<AVELibraryFunctionOpInterface,["getOpLibraryCallName"]>]> {
  let summary = "Zero unpack operation for AVE.";
  let arguments = (ins AveExtValidVector:$src,
                       DefaultValuedAttr<I32Attr, "0">:$part);
  let results = (outs AveExtValidVector:$res);
  let assemblyFormat = "$src `,` $part attr-dict `:` type($src) `->` type($res)";
  let extraClassDeclaration = opNameDeclaration;
}

//
//// Tenary Ops
//
def AVE_VFMulaOp : AVE_TenaryOp<"vmula">;

def AVE_VFmaOp : AVE_TenaryOp<"vfma">;
def AVE_VFmsOp : AVE_TenaryOp<"vfms">;
def AVE_VFnmaOp : AVE_TenaryOp<"vfnma">;
def AVE_VFnmsOp : AVE_TenaryOp<"vfnms">;
def AVE_VMaddOp : AVE_TenaryOp<"vmadd">;
def AVE_VMsubOp : AVE_TenaryOp<"vmsub">;
def AVE_VNmaddOp : AVE_TenaryOp<"vnmadd">;
def AVE_VNmsubOp : AVE_TenaryOp<"vnmsub">;

//
//// Vector-Scalar Ops
//
//  vadds/vmuls/vlrelu/vmaxs/vmins/vshls/vshrs/vrnds/vsadds
def AVE_VFAddsOp : AVE_VecScalarOp<"vadds", [DeclareOpInterfaceMethods<AVELibraryFunctionOpInterface,["getOpLibraryCallName"]>], 1>{
  let hasCanonicalizer = 1;
  let extraClassDeclaration = opNameDeclaration;
}

def AVE_VFMulsOp : AVE_VecScalarOp<"vmuls", [DeclareOpInterfaceMethods<AVELibraryFunctionOpInterface,["getOpLibraryCallName"]>]>{
  let extraClassDeclaration = opNameDeclaration;
}

def AVE_VFLRelusOp : AVE_VecScalarOp<"vlrelus", [DeclareOpInterfaceMethods<AVELibraryFunctionOpInterface,["getOpLibraryCallName"]>]>{
  let extraClassDeclaration = opNameDeclaration;
}

def AVE_VFMaxsOp : AVE_VecScalarOp<"vmaxs", [DeclareOpInterfaceMethods<AVELibraryFunctionOpInterface,["getOpLibraryCallName"]>], 1>{
  let extraClassDeclaration = opNameDeclaration;
}

def AVE_VFMinsOp : AVE_VecScalarOp<"vmins", [DeclareOpInterfaceMethods<AVELibraryFunctionOpInterface,["getOpLibraryCallName"]>], 1>{
  let extraClassDeclaration = opNameDeclaration;
}

def AVE_VMaxsSIOp : AVE_VecScalarOp<"vsmaxs", [DeclareOpInterfaceMethods<AVELibraryFunctionOpInterface,["getOpLibraryCallName"]>]>{
  let extraClassDeclaration = opNameDeclaration;
  let intrinsicName = "vmaxs";
}

def AVE_VMinsSIOp : AVE_VecScalarOp<"vsmins", [DeclareOpInterfaceMethods<AVELibraryFunctionOpInterface,["getOpLibraryCallName"]>]>{
  let extraClassDeclaration = opNameDeclaration;
  let intrinsicName = "vmins";
}

def AVE_VMaxsUIOp : AVE_VecScalarOp<"vumaxs", [DeclareOpInterfaceMethods<AVELibraryFunctionOpInterface,["getOpLibraryCallName"]>]>{
  let extraClassDeclaration = opNameDeclaration;
  let intrinsicName = "vmaxs";
}

def AVE_VMinsUIOp : AVE_VecScalarOp<"vumins", [DeclareOpInterfaceMethods<AVELibraryFunctionOpInterface,["getOpLibraryCallName"]>]>{
  let extraClassDeclaration = opNameDeclaration;
  let intrinsicName = "vmins";
}

def AVE_VFShlsOp : AVE_ShiftVecScalarOp<"vshls",[DeclareOpInterfaceMethods<AVELibraryFunctionOpInterface,["getOpLibraryCallName"]>]>{
  let extraClassDeclaration = opNameDeclaration;
  let description = [{
    Shifts each element of a vector by a scalar amount to the left.
  }];
}

def AVE_VFShrsOp : AVE_ShiftVecScalarOp<"vshrs",[DeclareOpInterfaceMethods<AVELibraryFunctionOpInterface,["getOpLibraryCallName"]>]>{
  let extraClassDeclaration = opNameDeclaration;
  let description = [{
    Shifts each element of a vector by a scalar amount to the right.
  }];
}

//
//// Preg Ops
//
def AVE_PregNotOp : AVE_PregUnaryOp<"not">;
def AVE_PregAndOp : AVE_PregBinaryOp<"and">;
def AVE_PregOrOp : AVE_PregBinaryOp<"or">;
def AVE_PregXorOp : AVE_PregBinaryOp<"xor">;
def AVE_PregSelOp : AVE_PregBinaryOp<"psel">;

def AVE_VFSlideOp : AVE_Op<"vslide", [Pure, AllTypesMatch<["src1", "src2", "result"]>,DeclareOpInterfaceMethods<AVELibraryFunctionOpInterface,["getOpLibraryCallName"]>]> {
  let summary = "Vector slide operation";
  let description = [{
    Performs a vector slide operation by a given amount. The source vector is held
    in two consecutive vector registers. The instruction slides a
    window of the same size as the vector length over the two source vectors to
    produce the destination vector.

    The slide amount is given by a shared register (Sm) which must be in the
    range S0-S95.
  }];

  let arguments = (ins  AveVector<[ I8, I16, I32, F16, F32, I64]>:$src1,
  AveVector<[ I8, I16, I32, F16, F32, I64]>:$src2,
  I16:$slide_amount
  );
  let results = (outs AveVector<[ I8, I16, I32, F16, F32, I64]>:$result);
  let extraClassDeclaration = opNameDeclaration;
  let assemblyFormat = [{
    $src1 `,` $src2 `,` $slide_amount attr-dict `:` type($src1) `,` type($slide_amount) `->` type($result)
  }];
}

def AVE_VectorLayoutCastOp : AVE_Op<"vector.layout_cast", [Pure]> {
  let summary = "Vector layout casting operation.";
  let arguments = (ins Builtin_Vector: $src);
  let results = (outs Builtin_Vector: $res);
  let assemblyFormat = "$src attr-dict `:` type($src) `->` type($res)";
}

//===----------------------------------------------------------------------===//
// Vector histogram ops (A5 DHISTV2 / CHISTV2)
//===----------------------------------------------------------------------===//

class AVE_HistV2Vector<int lanes, Type elementType, string description> :
    AllOfType<[FixedVectorOfLengthAndType<[lanes], [elementType]>,
               VectorOfRank<[1]>], description>;

def AVE_HistV2Accumulator : AVE_HistV2Vector<128, I16, "fixed vector<128xi16>">;
def AVE_HistV2Source : AVE_HistV2Vector<256, I8, "fixed vector<256xi8>">;
def AVE_HistV2Mask : AVE_HistV2Vector<256, I1, "fixed vector<256xi1>">;

class AVE_HistV2Op<string mnemonic>
    : AVE_Op<mnemonic, [Pure, AllTypesMatch<["acc", "res"]>]> {
  let arguments = (ins AVE_HistV2Accumulator:$acc,
                       AVE_HistV2Source:$src,
                       AVE_HistV2Mask:$mask,
                       ConfinedAttr<I32Attr, [IntMinValue<0>, IntMaxValue<1>]>:$bin);
  let results = (outs AVE_HistV2Accumulator:$res);
  let assemblyFormat = [{
    $acc `,` $src `,` $mask `,` $bin attr-dict
    `:` type($acc) `,` type($src) `,` type($mask)
  }];
}

def AVE_VFDHistV2Op : AVE_HistV2Op<"dhistv2"> {
  let summary = "Count a masked byte frequency histogram";
  let description = [{
    Each lane j adds the number of active unsigned bytes equal to
    `j + 128 * bin` to `acc[j]` and returns the updated 16-bit count.
    Use `bin = 0` for values 0 through 127 and `bin = 1` for 128 through 255.
    A full histogram needs one call per half with separate accumulators.

    ```mlir
    %0 = ave.hir.dhistv2 %acc, %src, %mask, 0
        : vector<128xi16>, vector<256xi8>, vector<256xi1>
    ```
  }];
}

def AVE_VFCHistV2Op : AVE_HistV2Op<"chistv2"> {
  let summary = "Accumulate a masked byte cumulative histogram";
  let description = [{
    Each lane j adds the number of active unsigned bytes less than or equal
    to `j + 128 * bin` to `acc[j]` and returns the updated 16-bit count.
    For `bin = 1`, every active byte below 128 contributes to all lanes.

    ```mlir
    %0 = ave.hir.chistv2 %acc, %src, %mask, 1
        : vector<128xi16>, vector<256xi8>, vector<256xi1>
    ```
  }];
}

#endif // AVE_VF_OPS
