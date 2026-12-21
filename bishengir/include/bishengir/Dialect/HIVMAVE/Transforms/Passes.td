//===-- Passes.td - HIVMAVE dialect pass definition file ------*-tablegen-*-==//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef BISHENGIR_DIALECT_AVE_PASSES
#define BISHENGIR_DIALECT_AVE_PASSES

include "mlir/Pass/PassBase.td"

def AVENormalizeOps : Pass<"ave-normalize-ops", "func::FuncOp"> {
  let summary = "Normalize AVE-Ops to adapt the preg/vector register bitwidth.";
  let constructor = "mlir::hivmave::createAVENormalizeOpsPass()";
  let dependentDialects = ["hivmave::AVEDialect", "arith::ArithDialect", "hivm::HIVMDialect"];
}

def ReplaceWithVectorScalar : Pass<"ave-replace-with-vector-scalar", "func::FuncOp"> {
  let summary = "Replace vector-vector op with vector-scalar op if possible";
  let constructor = "mlir::hivmave::createReplaceWithVectorScalarPass()";
  let dependentDialects = ["arith::ArithDialect", "vector::VectorDialect","hivmave::AVEDialect"];
  let options = [
    Option<"foldScalarSub", "fold-scalar-sub", "bool", /*default=*/"false",
           "Fold a vector-vector subtract of a broadcast scalar into a "
           "vector-scalar add of the negated scalar.">
  ];
}

def PLTToPGE : Pass<"ave-plt-to-pge", "func::FuncOp"> {
  let summary = "Convert PLT op with constant true_shape to PGE.";
  let description = [{
    This pass converts VFPltOp whose true_shape operand is a constant
    into VFPgeOp with the corresponding PgePattern (VL1, VL2, ..., ALL, ALLF).
  }];
  let constructor = "mlir::hivmave::createPLTToPGEPass()";
  let dependentDialects = ["arith::ArithDialect","hivmave::AVEDialect"];
}

def PLTToPLTM : Pass<"ave-plt-to-pltm", "func::FuncOp"> {
  let summary = "Convert PLT op on tail block to PLTM.";
  let constructor = "mlir::hivmave::createPLTToPLTMPass()";
  let dependentDialects = ["arith::ArithDialect","hivmave::AVEDialect"];
}

def ProcessVsstb : Pass<"ave-process-vsstb", "func::FuncOp"> {
  let summary = "Process VSSTB related SCF For loops (unroll 64F32 loops and rewrite vector store)";
  let description = [{
    This pass matches specific SCF For loops with VFTruncFOp and VFStoreWithStrideOp,
    unrolls them by factor 2, and rewrites the vector store logic with DeInterleaveOp.
  }];
  let constructor = "mlir::hivmave::createProcessVsstbPass()";
    let dependentDialects = [
    "hivmave::AVEDialect",
    "arith::ArithDialect",
    "hivm::HIVMDialect"
  ];
}

def AveLoopOptimize : Pass<"ave-loop-optimize", "func::FuncOp"> {
  let summary = "Merge AVE small-width chains and optimize SCF For loops";
  let description = [{
    This pass first peels partial iterations, then derives a natural factor of
    2 or 4 from supported vector conversions, annotates and unrolls the full
    loop, and merges small-width loads, elementwise operations and stores with
    vintlv/vdintlv trees. Remaining cleanup iterations keep their original
    vector width before SCF/Affine canonicalization.
  }];
  let constructor = "mlir::hivmave::createAveLoopOptimizePass()";
  let dependentDialects = [
    "hivmave::AVEDialect",
    "arith::ArithDialect",
    "hivm::HIVMDialect"
  ];
  let options = [
    Option<"maxSmallWidthMergeFactor", "max-small-width-merge-factor",
           "unsigned", "4",
           "Maximum natural small-width merge factor (2 or 4)">
  ];
}

def PromoteI1Blocks : Pass<"ave-promote-i1-blocks", "func::FuncOp"> {
  let summary = "Promote loop-invariant i1 blocks to registers";
  let description = [{
    Carry invariant predicate blocks through nonempty loop nests. Run before
    I1 software implementation while singleton accesses remain visible.
    Unsupported candidates are left unchanged for per-access lowering.
  }];
  let constructor = "mlir::hivmave::createPromoteI1BlocksPass()";
  let dependentDialects = [
    "hivmave::AVEDialect", "arith::ArithDialect", "memref::MemRefDialect",
    "scf::SCFDialect"
  ];
}

def I1opSoftImpl : Pass<"ave-i1op-soft-impl", "func::FuncOp"> {
  let summary = "Implement I1 op";
  let description = [{
    Implement the i1-op by vector-ave-op combination.
  }];
  let constructor = "mlir::hivmave::createI1opSoftImplPass()";
    let dependentDialects = [
    "hivmave::AVEDialect",
    "arith::ArithDialect"
  ];
}

def ProcessMembar : Pass<"ave-process-membar", "func::FuncOp"> {
  let summary = "Process membar interface to ave";
  let description = [{
    Lowring the annotation dialect.
  }];
  let constructor = "mlir::hivmave::createProcessMembarPass()";
    let dependentDialects = [
    "hivmave::AVEDialect",
    "arith::ArithDialect",
    "hivm::HIVMDialect"
  ];
}

def CombineAVEOPs : Pass<"combine-ave-ops", "func::FuncOp"> {
  let summary = "combine ave ops.";
  let constructor = "mlir::hivmave::createCombineAVEOPsPass()";
  let dependentDialects = ["arith::ArithDialect","hivmave::AVEDialect"];
  let options = [Option<"enableFusedMultiplyAdd", "enable-fused-multiply-add", "bool",
                        /*default=*/"false", "Enable fused multiply add.">];
}

def LegalizeOptHIVMAVE : Pass<"legalize-opt-hivmave", "func::FuncOp"> {
  let summary = "Legalize and optimize ave op";
  let constructor = "mlir::hivmave::createLegalizeOptHIVMAVEPass()";
  let dependentDialects = ["hivmave::AVEDialect"];
}

def OptimizeReductionLoopHIVMAVE : Pass<"optimize-reduction-loop", "ModuleOp"> {
  let summary = "Optimize reductionLoop";
  let constructor = "mlir::hivmave::createOptimizeReductionLoopHIVMAVEPass()";
  let dependentDialects = ["hivmave::AVEDialect", "scf::SCFDialect"];
  let options = [
    Option<"maxSplit", "max-split", "int", /*default=*/"1",
           "Maximum split depth">
  ];
}

def ScalarBroadcastToVLoad : Pass<"hivmave-scalar-broadcast-to-vload", "func::FuncOp"> {
  let summary = "Convert scalar broadcast (VFBroadcastScalarOp) to vector load (VFLoadOp)";
  let description = "Eliminate redundant scalar load + broadcast by replacing with direct vector load.";
  let constructor = "mlir::hivmave::createScalarBroadcastToVLoadPass()";
  let dependentDialects = ["mlir::memref::MemRefDialect", "hivm::HIVMDialect", "hivmave::AVEDialect"
  ];
}

def HoistVstas : Pass<"hoist-vstas",  "func::FuncOp"> {
  let summary = "Hoist vstas op out of loops";
  let constructor = "::mlir::hivmave::createHoistVstasPass()";
  let dependentDialects = ["hivmave::AVEDialect"];
}

def DuplicateUnitMaskBroadcast : Pass<"duplicate-unit-mask-broadcast", "func::FuncOp"> {
  let summary = "Duplicate ave.hir.broadcast ops with vector<1xi1> mask so each result has at most one user";
  let description = [{
    This pass finds ave.hir.broadcast (VFBroadcastScalarMaskOp) operations whose
    mask operand has type vector<1xi1> and whose result has multiple users.
    For each additional user beyond the first, it creates a copy of the broadcast
    op and places it right before the user, then replaces the operand. After this
    pass, every matched broadcast result value has at most 1 user.
  }];
  let constructor = "::mlir::hivmave::createDuplicateUnitMaskBroadcastPass()";
  let dependentDialects = ["hivmave::AVEDialect"];
}

def AnalyzeVectorLayout : Pass<"analyze-vector-layout", "func::FuncOp"> {
  let summary = "Analyze vector layout";
  let constructor = "::mlir::hivmave::createAnalyzeVectorLayoutPass()";
  let dependentDialects = ["hivmave::AVEDialect"];
}

def RemoveVectorLayoutAttr : Pass<"remove-vector-layout-attr", "func::FuncOp"> {
  let summary = "Remove vector layout attribute before lowering to ave-intrin";
  let constructor = "::mlir::hivmave::createRemoveVectorLayoutAttrPass()";
  let dependentDialects = ["hivmave::AVEDialect"];
}

def HIVMComplexReductionIntermediateLowering
    : Pass<"hivm-complex-reduction-intermediate-lowering", "func::FuncOp"> {
  let summary = "Lower complex hivmave reduction operations (without a direct one-to-one reduction primitive) into a sequence of elementwise operations.";
  let description = [{
    This pass further lowers  hivmave reduction operations without reduction intrinsics into an explicit loop-based reduction using vector slides and element-wise operations
  }];
  let constructor = "mlir::hivmave::createComplexReductionIntermediateLoweringPass()";
  let dependentDialects = [
    "memref::MemRefDialect",
    "hivmave::AVEDialect"
  ];
}

#endif // BISHENGIR_DIALECT_AVE_PASSES
