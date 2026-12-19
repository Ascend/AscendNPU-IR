//===- BMUIntrinOps.td - BMU intrinsic wrapper operations ----*- tablegen -*-===//
//
// Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//    http://www.apache.org/licenses/LICENSE-2.0
//
//===----------------------------------------------------------------------===//
//
// Low-level BMU intrinsic wrapper operations. These are produced by the
// ConvertBMUToLLVM pass and translated to LLVM IR by the BMU LLVM
// translation interface. Keep the MLIR mnemonics stable when the A6 BMU
// intrinsic names change in LLVM. Each buffer has four alloc/free wrappers
// and two SPR wrappers.
//
// Parameter order matches BiSheng-CCE HiIPUGenIntrinsics.td:
//   ALLOC: (size, seg, pipe) — ArgNames = "size,seg,pipe"
//   FREE:  (addr, size, pipe) — ArgNames = "src,size,pipe" (no seg)
// All integer types are i64 (BiSheng-CCE maps all integers to llvm_i64_ty).
//
//===----------------------------------------------------------------------===//

#ifndef BISHENGIR_DIALECT_BMU_IR_BMUINTRINOPS_TD
#define BISHENGIR_DIALECT_BMU_IR_BMUINTRINOPS_TD

include "bishengir/Dialect/BMU/IR/BMUBase.td"
include "mlir/Dialect/LLVMIR/LLVMOpBase.td"

//===----------------------------------------------------------------------===//
// BMU intrinsic wrapper base class.
//===----------------------------------------------------------------------===//

class BMU_IntrOp<string mnemonic, string intrinsic,
                 list<int> overloadOperands = [],
                 list<Trait> traits = [], int numResults = 1,
                 list<int> immArgPositions = [],
                 list<string> immArgAttrNames = []>
    : LLVM_IntrOpBase<
          /*Dialect dialect=*/BMU_Dialect,
          /*string opName=*/"intr."#mnemonic,
          /*string enumName=*/"HIVMIntrinsics::"#intrinsic,
          /*list<int> overloadedResults=*/[],
          /*list<int> overloadedOperands=*/overloadOperands,
          /*list<Trait> traits=*/traits,
          /*int numResults=*/numResults,
          /*requiresAccessGroup=*/0,
          /*requiresAliasAnalysis=*/0,
          /*requiresFastmath=*/0, immArgPositions, immArgAttrNames>;

//===----------------------------------------------------------------------===//
// ALLOC REG wrappers: (i64 size, i64 seg, i64 pipe) -> ptr<AS>
// immArgPositions: seg=1, pipe=2 (size is SSA operand at position 0)
//===----------------------------------------------------------------------===//

class BMU_AllocRegIntrOp<string buffer, string suffix>
    : BMU_IntrOp<
          /*mnemonic=*/"hivm.__"#buffer#"_alloc",
          /*intrinsic=*/"hivm_BUF_ALLOC_REG_"#suffix,
          /*list<int> overloadedOperands=*/[],
          /*list<Trait> traits=*/[],
          /*int numResults=*/1,
          /*immArgPositions=*/[1, 2],
          /*immArgAttrNames=*/["seg", "pipe"]> {
  let arguments = (ins I64:$size, I64Attr:$seg, I64Attr:$pipe);
}

//===----------------------------------------------------------------------===//
// ALLOC IMM wrappers: () -> ptr<AS>, all three args are immediates.
// immArgPositions: size=0, seg=1, pipe=2
//===----------------------------------------------------------------------===//

class BMU_AllocImmIntrOp<string buffer, string suffix>
    : BMU_IntrOp<
          /*mnemonic=*/"hivm.__"#buffer#"_alloci",
          /*intrinsic=*/"hivm_BUF_ALLOC_IMM_"#suffix,
          /*list<int> overloadedOperands=*/[],
          /*list<Trait> traits=*/[],
          /*int numResults=*/1,
          /*immArgPositions=*/[0, 1, 2],
          /*immArgAttrNames=*/["size", "seg", "pipe"]> {
  let arguments = (ins I64Attr:$size, I64Attr:$seg, I64Attr:$pipe);
}

//===----------------------------------------------------------------------===//
// FREE REG wrappers: (ptr<AS> addr, i64 size, i64 pipe) -> void
// No seg parameter — BiSheng-CCE BUF_FREE ArgNames = "src,size,pipe".
// immArgPositions: pipe=2 (addr=0, size=1 are SSA operands)
// BT is the exception: llvm.hivm.BUF.FREE.REG.BT takes an i64 address.
//===----------------------------------------------------------------------===//

class BMU_FreeRegIntrOp<string buffer, string suffix>
    : BMU_IntrOp<
          /*mnemonic=*/"hivm.__"#buffer#"_free",
          /*intrinsic=*/"hivm_BUF_FREE_REG_"#suffix,
          /*list<int> overloadedOperands=*/[],
          /*list<Trait> traits=*/[],
          /*int numResults=*/0,
          /*immArgPositions=*/[2],
          /*immArgAttrNames=*/["pipe"]> {
  let arguments = (ins AnyTypeOf<[LLVM_AnyPointer, I64]>:$addr, I64:$size, I64Attr:$pipe);
}

//===----------------------------------------------------------------------===//
// FREE IMM wrappers: (ptr<AS> addr, i64 size_imm, i64 pipe) -> void
// No seg parameter. immArgPositions: size=1, pipe=2 (addr=0 is SSA operand)
// BT is the exception: llvm.hivm.BUF.FREE.IMM.BT takes an i64 address.
//===----------------------------------------------------------------------===//

class BMU_FreeImmIntrOp<string buffer, string suffix>
    : BMU_IntrOp<
          /*mnemonic=*/"hivm.__"#buffer#"_freei",
          /*intrinsic=*/"hivm_BUF_FREE_IMM_"#suffix,
          /*list<int> overloadedOperands=*/[],
          /*list<Trait> traits=*/[],
          /*int numResults=*/0,
          /*immArgPositions=*/[1, 2],
          /*immArgAttrNames=*/["size", "pipe"]> {
  let arguments = (ins AnyTypeOf<[LLVM_AnyPointer, I64]>:$addr, I64Attr:$size, I64Attr:$pipe);
}

// The MLIR buffer spellings and LLVM suffixes differ, e.g. cbuf maps to L1.
multiclass BMU_BufferIntrOps<string buffer, string suffix> {
  def AllocRegIntrOp : BMU_AllocRegIntrOp<buffer, suffix>;
  def AllocImmIntrOp : BMU_AllocImmIntrOp<buffer, suffix>;
  def FreeRegIntrOp  : BMU_FreeRegIntrOp<buffer, suffix>;
  def FreeImmIntrOp  : BMU_FreeImmIntrOp<buffer, suffix>;
}

defm UBuf : BMU_BufferIntrOps<"ubuf", "UB">;
defm CBuf : BMU_BufferIntrOps<"cbuf", "L1">;
defm CA   : BMU_BufferIntrOps<"ca", "L0A">;
defm CB   : BMU_BufferIntrOps<"cb", "L0B">;
defm CC   : BMU_BufferIntrOps<"cc", "L0C">;
defm FBuf : BMU_BufferIntrOps<"fbuf", "FB">;
defm BT   : BMU_BufferIntrOps<"bt", "BT">;

//===----------------------------------------------------------------------===//
// SET_SEGM wrappers: (i64 value) -> void
//===----------------------------------------------------------------------===//

class BMU_SetSegmIntrOp<string suffix>
    : BMU_IntrOp<
          /*mnemonic=*/"hivm.set_BMU_SEGM_"#suffix,
          /*intrinsic=*/"hivm_SET_BMU_SEGM_"#suffix,
          /*list<int> overloadedOperands=*/[],
          /*list<Trait> traits=*/[],
          /*int numResults=*/0> {
  let arguments = (ins I64:$value);
}

def SetSegmUbIntrOp  : BMU_SetSegmIntrOp<"UB">;
def SetSegmL1IntrOp  : BMU_SetSegmIntrOp<"L1">;
def SetSegmL0aIntrOp : BMU_SetSegmIntrOp<"L0A">;
def SetSegmL0bIntrOp : BMU_SetSegmIntrOp<"L0B">;
def SetSegmL0cIntrOp : BMU_SetSegmIntrOp<"L0C">;
def SetSegmFbIntrOp  : BMU_SetSegmIntrOp<"FB">;
def SetSegmBtIntrOp  : BMU_SetSegmIntrOp<"BT">;

//===----------------------------------------------------------------------===//
// GET_SEGM wrappers: () -> i64
//===----------------------------------------------------------------------===//

class BMU_GetSegmIntrOp<string suffix>
    : BMU_IntrOp<
          /*mnemonic=*/"hivm.get_BMU_SEGM_"#suffix,
          /*intrinsic=*/"hivm_GET_BMU_SEGM_"#suffix,
          /*list<int> overloadedOperands=*/[],
          /*list<Trait> traits=*/[],
          /*int numResults=*/1> {
}

def GetSegmUbIntrOp  : BMU_GetSegmIntrOp<"UB">;
def GetSegmL1IntrOp  : BMU_GetSegmIntrOp<"L1">;
def GetSegmL0aIntrOp : BMU_GetSegmIntrOp<"L0A">;
def GetSegmL0bIntrOp : BMU_GetSegmIntrOp<"L0B">;
def GetSegmL0cIntrOp : BMU_GetSegmIntrOp<"L0C">;
def GetSegmFbIntrOp  : BMU_GetSegmIntrOp<"FB">;
def GetSegmBtIntrOp  : BMU_GetSegmIntrOp<"BT">;

#endif // BISHENGIR_DIALECT_BMU_IR_BMUINTRINOPS_TD
