//===- LowerPreciseMath.cpp - lower precise div/sqrt ---------------------===//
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
// Lower the AdapterIR precise math ops to the correctly rounded regbase
// implementations:
//   arithExt.divfhp -> hfusion elemwise_binary divfhp -> mathExt.divfhp
//                   -> hivmave.vdivfhp (Vdiv.cpp: vdiv + FMA residual)
//   mathExt.sqrtfhp -> hfusion elemwise_unary sqrtfhp -> mathExt.sqrtfhp
//                   -> hivmave.vsqrtfhp (SqrtFHP.cpp: vsqrt + FMA residual)
//
// Both stay fusible elementwise ops, so no pre-bufferization temporary is
// materialized and the UB footprint is unchanged.
//
// mathExt.sqrtfhp is also the scalar op materialized inside linalg.generic
// bodies by HFusion; only the tensor form at function level is rewritten here
// so the internal scalar/vector form is left for vectorization and
// ConvertArithToHIVMAVE.
//
//===----------------------------------------------------------------------===//

#include "bishengir/Transforms/LowerPreciseMath.h"

#include "bishengir/Dialect/ArithExt/IR/ArithExt.h"
#include "bishengir/Dialect/AscendDPX/IR/AscendDPX.h"
#include "bishengir/Dialect/HFusion/IR/HFusion.h"
#include "bishengir/Dialect/MathExt/IR/MathExt.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Pass/Pass.h"
#include "llvm/ADT/SmallVector.h"

namespace bishengir {
namespace {

using namespace mlir;

static SmallVector<Value> getDynamicSizes(IRRewriter &rewriter, Location loc,
                                          Value input) {
  SmallVector<Value> dynamicSizes;
  for (OpFoldResult size : tensor::getMixedSizes(rewriter, loc, input))
    if (auto value = dyn_cast<Value>(size))
      dynamicSizes.push_back(value);
  return dynamicSizes;
}

/// Build an HFusion elementwise unary op; its body is materialized from `fn`
/// by HFusionOps.cpp's buildUnaryFn. The init tensor reuses the input's
/// dynamic sizes so that dynamic-shaped tensors stay valid.
static Value buildElementwiseUnary(IRRewriter &rewriter, Location loc,
                                   Value input, RankedTensorType resultType,
                                   hfusion::UnaryFn fn) {
  SmallVector<Value> dynamicSizes = getDynamicSizes(rewriter, loc, input);
  Value init = rewriter.create<tensor::EmptyOp>(
      loc, resultType.getShape(), resultType.getElementType(), dynamicSizes);
  auto unary = rewriter.create<hfusion::ElemwiseUnaryOp>(
      loc, TypeRange{init.getType()}, ValueRange{input}, ValueRange{init},
      ArrayRef<NamedAttribute>{rewriter.getNamedAttr(
          "fun", hfusion::UnaryFnAttr::get(rewriter.getContext(), fn))});
  return unary->getResult(0);
}

struct LowerPreciseMathPass
    : public PassWrapper<LowerPreciseMathPass, OperationPass<func::FuncOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(LowerPreciseMathPass)

  StringRef getArgument() const final { return "lower-precise-math"; }
  StringRef getDescription() const final {
    return "Lower arithExt.divfhp / mathExt.sqrtfhp to the correctly rounded "
           "division and sqrt implementations";
  }

  void getDependentDialects(DialectRegistry &registry) const override {
    registry.insert<arith::ArithDialect, arithExt::ArithExtDialect,
                    math::MathDialect, tensor::TensorDialect,
                    ascend_dpx::AscendDPXDialect, mathExt::MathExtDialect,
                    hfusion::HFusionDialect>();
  }

  void runOnOperation() override {
    func::FuncOp func = getOperation();
    SmallVector<Operation *> worklist;
    func.walk([&](Operation *op) {
      if (isa<arithExt::DivFHPOp, mathExt::SqrtFHPOp>(op))
        worklist.push_back(op);
    });

    IRRewriter rewriter(&getContext());
    for (Operation *op : worklist) {
      rewriter.setInsertionPoint(op);
      Location loc = op->getLoc();
      auto resultType = dyn_cast<RankedTensorType>(op->getResult(0).getType());

      if (auto div = dyn_cast<arithExt::DivFHPOp>(op)) {
        if (!resultType) {
          Type resultTy = op->getResult(0).getType();
          if (isa<VectorType>(resultTy))
            rewriter.replaceOpWithNewOp<mathExt::DivFHPOp>(
                op, resultTy, div.getLhs(), div.getRhs());
          else if (resultTy.isF32())
            rewriter.replaceOpWithNewOp<ascend_dpx::DivRnOp>(
                op, resultTy, div.getLhs(), div.getRhs());
          else
            rewriter.replaceOpWithNewOp<arith::DivFOp>(
                op, resultTy, div.getLhs(), div.getRhs());
          continue;
        }
        SmallVector<Value> dynamicSizes =
            getDynamicSizes(rewriter, loc, div.getLhs());
        Value init = rewriter.create<tensor::EmptyOp>(
            loc, resultType.getShape(), resultType.getElementType(),
            dynamicSizes);
        auto hf = rewriter.create<hfusion::ElemwiseBinaryOp>(
            loc, TypeRange{init.getType()},
            ValueRange{div.getLhs(), div.getRhs()}, ValueRange{init},
            ArrayRef<NamedAttribute>{rewriter.getNamedAttr(
                "fun", hfusion::BinaryFnAttr::get(rewriter.getContext(),
                                                  hfusion::BinaryFn::divfhp))});
        rewriter.replaceOp(op, hf->getResult(0));
        continue;
      }

      auto sqrt = dyn_cast<mathExt::SqrtFHPOp>(op);
      if (!sqrt)
        continue;
      if (!resultType) {
        Type resultTy = op->getResult(0).getType();
        // Vector form is already post-vectorization: leave it for
        // ConvertArithToHIVMAVE. Scalar form inside a linalg.generic is the
        // internal op materialized by HFusion; leave it for vectorization.
        if (isa<VectorType>(resultTy))
          continue;
        if (auto *parent = sqrt->getParentOp();
            parent && isa<linalg::GenericOp>(parent))
          continue;
        if (resultTy.isF32())
          rewriter.replaceOpWithNewOp<ascend_dpx::SqrtRnOp>(op, resultTy,
                                                            sqrt.getOperand());
        else
          rewriter.replaceOpWithNewOp<math::SqrtOp>(op, resultTy,
                                                    sqrt.getOperand());
        continue;
      }
      // Non-f32 has no precise vector implementation; keep default semantics.
      hfusion::UnaryFn fn = resultType.getElementType().isF32()
                                ? hfusion::UnaryFn::sqrtfhp
                                : hfusion::UnaryFn::sqrt;
      rewriter.replaceOp(op,
                         buildElementwiseUnary(rewriter, loc, sqrt.getOperand(),
                                               resultType, fn));
    }
  }
};

} // namespace

std::unique_ptr<Pass> createLowerPreciseMathPass() {
  return std::make_unique<LowerPreciseMathPass>();
}

} // namespace bishengir
