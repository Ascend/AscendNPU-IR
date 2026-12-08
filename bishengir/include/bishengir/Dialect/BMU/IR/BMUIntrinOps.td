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
// translation interface. The wrappers map to llvm.hivm intrinsics declared
// under the A6 feature macro BSPUB_DAVINCI_BISHENGIR_A6, so building them
// requires an A6-enabled LLVM. Each buffer has its own set of 4 alloc/free
// wrappers (28 total) plus 2 SPR wrappers (14 total).
//
// Parameter order matches the A6 contract declarations in
// IntrinsicsHIVM.td:
//   ALLOC: (size, seg, pipe)
//   FREE:  (addr, size, pipe) (no seg)
// All integer types are i64. Intrinsic names use the A6 uppercase contract
// spellings: hivm.BUF.ALLOC.REG.UB, hivm.SET.BMU.SEGM.UB, etc.
//
//===----------------------------------------------------------------------===//

#ifndef BISHENGIR_DIALECT_BMU_IR_BMUINTRINOPS_TD
#define BISHENGIR_DIALECT_BMU_IR_BMUINTRINOPS_TD

include "bishengir/Dialect/BMU/IR/BMUBase.td"
include "mlir/Dialect/LLVMIR/LLVMOpBase.td"

//===----------------------------------------------------------------------===//
// BMU intrinsic wrapper base class.
//===----------------------------------------------------------------------===//

class BMU_IntrOp<string mnemonic, list<int> overloadOperands = [],
                 list<Trait> traits = [], int numResults = 1,
                 list<int> immArgPositions = [],
                 list<string> immArgAttrNames = []>
    : LLVM_IntrOpBase<
          /*Dialect dialect=*/BMU_Dialect,
          /*string opName=*/"intr."#mnemonic,
          /*string enumName=*/"HIVMIntrinsics::"#!subst(".", "_", mnemonic),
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

class BMU_AllocRegIntrOp<string mnemonic>
    : BMU_IntrOp<
          /*string opName=*/mnemonic,
          /*list<int> overloadedOperands=*/[],
          /*list<Trait> traits=*/[],
          /*int numResults=*/1,
          /*immArgPositions=*/[1, 2],
          /*immArgAttrNames=*/["seg", "pipe"]> {
  let arguments = (ins I64:$size, I64Attr:$seg, I64Attr:$pipe);
}

def UBufAllocRegIntrOp    : BMU_AllocRegIntrOp<"hivm.BUF.ALLOC.REG.UB">;
def CBufAllocRegIntrOp    : BMU_AllocRegIntrOp<"hivm.BUF.ALLOC.REG.L1">;
def CAAllocRegIntrOp      : BMU_AllocRegIntrOp<"hivm.BUF.ALLOC.REG.L0A">;
def CBAllocRegIntrOp      : BMU_AllocRegIntrOp<"hivm.BUF.ALLOC.REG.L0B">;
def CCAllocRegIntrOp      : BMU_AllocRegIntrOp<"hivm.BUF.ALLOC.REG.L0C">;
def FBufAllocRegIntrOp    : BMU_AllocRegIntrOp<"hivm.BUF.ALLOC.REG.FB">;
def BTAllocRegIntrOp      : BMU_AllocRegIntrOp<"hivm.BUF.ALLOC.REG.BT">;

//===----------------------------------------------------------------------===//
// ALLOC IMM wrappers: () -> ptr<AS>, all three args are immediates.
// immArgPositions: size=0, seg=1, pipe=2
//===----------------------------------------------------------------------===//

class BMU_AllocImmIntrOp<string mnemonic>
    : BMU_IntrOp<
          /*string opName=*/mnemonic,
          /*list<int> overloadedOperands=*/[],
          /*list<Trait> traits=*/[],
          /*int numResults=*/1,
          /*immArgPositions=*/[0, 1, 2],
          /*immArgAttrNames=*/["size", "seg", "pipe"]> {
  let arguments = (ins I64Attr:$size, I64Attr:$seg, I64Attr:$pipe);
}

def UBufAllocImmIntrOp    : BMU_AllocImmIntrOp<"hivm.BUF.ALLOC.IMM.UB">;
def CBufAllocImmIntrOp    : BMU_AllocImmIntrOp<"hivm.BUF.ALLOC.IMM.L1">;
def CAAllocImmIntrOp      : BMU_AllocImmIntrOp<"hivm.BUF.ALLOC.IMM.L0A">;
def CBAllocImmIntrOp      : BMU_AllocImmIntrOp<"hivm.BUF.ALLOC.IMM.L0B">;
def CCAllocImmIntrOp      : BMU_AllocImmIntrOp<"hivm.BUF.ALLOC.IMM.L0C">;
def FBufAllocImmIntrOp    : BMU_AllocImmIntrOp<"hivm.BUF.ALLOC.IMM.FB">;
def BTAllocImmIntrOp      : BMU_AllocImmIntrOp<"hivm.BUF.ALLOC.IMM.BT">;

//===----------------------------------------------------------------------===//
// FREE REG wrappers: (ptr<AS> addr, i64 size, i64 pipe) -> void
// No seg parameter — the A6 BUF_FREE contract carries no seg argument.
// immArgPositions: pipe=2 (addr=0, size=1 are SSA operands)
// BT is the exception: llvm.hivm.BUF.FREE.REG.BT takes an i64 address.
//===----------------------------------------------------------------------===//

class BMU_FreeRegIntrOp<string mnemonic>
    : BMU_IntrOp<
          /*string opName=*/mnemonic,
          /*list<int> overloadedOperands=*/[],
          /*list<Trait> traits=*/[],
          /*int numResults=*/0,
          /*immArgPositions=*/[2],
          /*immArgAttrNames=*/["pipe"]> {
  let arguments = (ins AnyTypeOf<[LLVM_AnyPointer, I64]>:$addr, I64:$size, I64Attr:$pipe);
}

def UBufFreeRegIntrOp    : BMU_FreeRegIntrOp<"hivm.BUF.FREE.REG.UB">;
def CBufFreeRegIntrOp    : BMU_FreeRegIntrOp<"hivm.BUF.FREE.REG.L1">;
def CAFreeRegIntrOp      : BMU_FreeRegIntrOp<"hivm.BUF.FREE.REG.L0A">;
def CBFreeRegIntrOp      : BMU_FreeRegIntrOp<"hivm.BUF.FREE.REG.L0B">;
def CCFreeRegIntrOp      : BMU_FreeRegIntrOp<"hivm.BUF.FREE.REG.L0C">;
def FBufFreeRegIntrOp    : BMU_FreeRegIntrOp<"hivm.BUF.FREE.REG.FB">;
def BTFreeRegIntrOp      : BMU_FreeRegIntrOp<"hivm.BUF.FREE.REG.BT">;

//===----------------------------------------------------------------------===//
// FREE IMM wrappers: (ptr<AS> addr, i64 size_imm, i64 pipe) -> void
// No seg parameter. immArgPositions: size=1, pipe=2 (addr=0 is SSA operand)
// BT is the exception: llvm.hivm.BUF.FREE.IMM.BT takes an i64 address.
//===----------------------------------------------------------------------===//

class BMU_FreeImmIntrOp<string mnemonic>
    : BMU_IntrOp<
          /*string opName=*/mnemonic,
          /*list<int> overloadedOperands=*/[],
          /*list<Trait> traits=*/[],
          /*int numResults=*/0,
          /*immArgPositions=*/[1, 2],
          /*immArgAttrNames=*/["size", "pipe"]> {
  let arguments = (ins AnyTypeOf<[LLVM_AnyPointer, I64]>:$addr, I64Attr:$size, I64Attr:$pipe);
}

def UBufFreeImmIntrOp    : BMU_FreeImmIntrOp<"hivm.BUF.FREE.IMM.UB">;
def CBufFreeImmIntrOp    : BMU_FreeImmIntrOp<"hivm.BUF.FREE.IMM.L1">;
def CAFreeImmIntrOp      : BMU_FreeImmIntrOp<"hivm.BUF.FREE.IMM.L0A">;
def CBFreeImmIntrOp      : BMU_FreeImmIntrOp<"hivm.BUF.FREE.IMM.L0B">;
def CCFreeImmIntrOp      : BMU_FreeImmIntrOp<"hivm.BUF.FREE.IMM.L0C">;
def FBufFreeImmIntrOp    : BMU_FreeImmIntrOp<"hivm.BUF.FREE.IMM.FB">;
def BTFreeImmIntrOp      : BMU_FreeImmIntrOp<"hivm.BUF.FREE.IMM.BT">;

//===----------------------------------------------------------------------===//
// SET_SEGM wrappers: (i64 value) -> void
// SPR names use the A6 uppercase contract spellings: SET.BMU.SEGM.UB, etc.
//===----------------------------------------------------------------------===//

class BMU_SetSegmIntrOp<string mnemonic>
    : BMU_IntrOp<
          /*string opName=*/mnemonic,
          /*list<int> overloadedOperands=*/[],
          /*list<Trait> traits=*/[],
          /*int numResults=*/0> {
  let arguments = (ins I64:$value);
}

def SetSegmUbIntrOp  : BMU_SetSegmIntrOp<"hivm.SET.BMU.SEGM.UB">;
def SetSegmL1IntrOp  : BMU_SetSegmIntrOp<"hivm.SET.BMU.SEGM.L1">;
def SetSegmL0aIntrOp : BMU_SetSegmIntrOp<"hivm.SET.BMU.SEGM.L0A">;
def SetSegmL0bIntrOp : BMU_SetSegmIntrOp<"hivm.SET.BMU.SEGM.L0B">;
def SetSegmL0cIntrOp : BMU_SetSegmIntrOp<"hivm.SET.BMU.SEGM.L0C">;
def SetSegmFbIntrOp  : BMU_SetSegmIntrOp<"hivm.SET.BMU.SEGM.FB">;
def SetSegmBtIntrOp  : BMU_SetSegmIntrOp<"hivm.SET.BMU.SEGM.BT">;

//===----------------------------------------------------------------------===//
// GET_SEGM wrappers: () -> i64
// SPR names use the A6 uppercase contract spellings: GET.BMU.SEGM.UB, etc.
//===----------------------------------------------------------------------===//

class BMU_GetSegmIntrOp<string mnemonic>
    : BMU_IntrOp<
          /*string opName=*/mnemonic,
          /*list<int> overloadedOperands=*/[],
          /*list<Trait> traits=*/[],
          /*int numResults=*/1> {
}

def GetSegmUbIntrOp  : BMU_GetSegmIntrOp<"hivm.GET.BMU.SEGM.UB">;
def GetSegmL1IntrOp  : BMU_GetSegmIntrOp<"hivm.GET.BMU.SEGM.L1">;
def GetSegmL0aIntrOp : BMU_GetSegmIntrOp<"hivm.GET.BMU.SEGM.L0A">;
def GetSegmL0bIntrOp : BMU_GetSegmIntrOp<"hivm.GET.BMU.SEGM.L0B">;
def GetSegmL0cIntrOp : BMU_GetSegmIntrOp<"hivm.GET.BMU.SEGM.L0C">;
def GetSegmFbIntrOp  : BMU_GetSegmIntrOp<"hivm.GET.BMU.SEGM.FB">;
def GetSegmBtIntrOp  : BMU_GetSegmIntrOp<"hivm.GET.BMU.SEGM.BT">;

#endif // BISHENGIR_DIALECT_BMU_IR_BMUINTRINOPS_TD
