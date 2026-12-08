//===- Passes.td - Pass pass definition file ---------------*- tablegen -*-===//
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

#ifndef BISHENGIR_DIALECT_ARITH_TRANSFORMS_PASSES_TD
#define BISHENGIR_DIALECT_ARITH_TRANSFORMS_PASSES_TD

include "mlir/Pass/PassBase.td"

def ConvertTensorSelectToIf
    : Pass<"convert-tensor-select-to-if", "func::FuncOp"> {
  let summary = "Convert tensor selects with scalar conditions to scf.if";
  let description = [{
    Convert tensor-valued arith.select with scalar i1 conditions into scf.if
    with one yielded value per branch. This exposes mutually exclusive aliases
    before bufferization analysis. Scalar results, tensor conditions, and
    functions using SSBuffer (dynamic CV pipelining) are left unchanged. Run
    before tensor-copy-insertion and avoid canonicalization between these
    passes, which may convert the if operations back to selects.
  }];
  let constructor = "mlir::arith::createConvertTensorSelectToIfPass()";
  let dependentDialects = ["arith::ArithDialect", "scf::SCFDialect"];
}

def NormalizeArith
    : Pass<"normalize-arith", "func::FuncOp"> {
  let summary = "Normalize arith simd op";
  let constructor = "mlir::arith::createNormalizeArithPass()";
  let dependentDialects = ["arith::ArithDialect", "vector::VectorDialect"];
}

def LiftArithIndexCast : Pass<"lift-arith-indexcast",
                                       "func::FuncOp"> {
  let summary = "Bubble-up arith.index_cast index to i32/...";
  let constructor = "mlir::arith::createLiftArithIndexCastPass()";
  let dependentDialects = ["arith::ArithDialect", "vector::VectorDialect"];
}

def MoveUpArith : Pass<"move-up-arith"> {
  let summary = "Move up arith op";
  let constructor = "mlir::arith::createMoveUpArithPass()";
  let dependentDialects = ["vector::VectorDialect"];
}

#endif // BISHENGIR_DIALECT_ARITH_TRANSFORMS_PASSES_TD
