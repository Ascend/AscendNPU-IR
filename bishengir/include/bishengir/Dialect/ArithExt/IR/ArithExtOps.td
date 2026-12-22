//===- ArithExtOps.td - Arith ext op definitions ------------*- tablegen -*-===//
//
// Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
// http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
//
//===----------------------------------------------------------------------===//
//
// Defines MLIR Arith ext dialect operations.
//
//===----------------------------------------------------------------------===//

#ifndef ARITHEXT_OPS
#define ARITHEXT_OPS

include "mlir/Dialect/Arith/IR/ArithBase.td"
include "mlir/Dialect/Arith/IR/ArithOpsInterfaces.td"
include "mlir/Interfaces/InferTypeOpInterface.td"
include "mlir/Interfaces/VectorInterfaces.td"
include "mlir/Interfaces/SideEffectInterfaces.td"
include "mlir/IR/OpBase.td"
include "mlir/Interfaces/LoopLikeInterface.td"

include "bishengir/Dialect/ArithExt/IR/ArithExtBase.td"

// Base class for arith ext ops. Ops in this dialect have no side effects and
// can be applied element-wise to vectors and tensors.
class ArithExt_Op<string mnemonic, list<Trait> traits = []> :
    Op<ArithExt_Dialect, mnemonic, traits # [Pure,
    DeclareOpInterfaceMethods<VectorUnrollOpInterface>] #
    ElementwiseMappable.traits>;

// Base class for binary arith ext operations on floating point types. Require
// two operands and one result of the same type. This type can be a floating
// point type, vector or tensor thereof.
class ArithExt_FloatBinaryOp<string mnemonic, list<Trait> traits = []> :
    ArithExt_Op<mnemonic,
        traits # [SameOperandsAndResultType,
                  DeclareOpInterfaceMethods<ArithFastMathInterface>]> {
  let arguments = (ins FloatLike:$lhs, FloatLike:$rhs,
      DefaultValuedAttr<Arith_FastMathAttr,
                        "::mlir::arith::FastMathFlags::none">:$fastmath);
  let results = (outs FloatLike:$result);

  let assemblyFormat = [{ $lhs `,` $rhs (`fastmath` `` $fastmath^)?
                          attr-dict `:` type($result) }];
}

//===----------------------------------------------------------------------===//
// DivFHPOp
//===----------------------------------------------------------------------===//

def ArithExt_DivFHPOp : ArithExt_FloatBinaryOp<"divfhp"> {
  let summary = "a high precision division";
  let description = [{
    Computes division recovering the last ULPs (IEEE-754 round-to-nearest-even).
  }];
  let hasFolder = 1;
}

#endif // ARITHEXT_OPS
