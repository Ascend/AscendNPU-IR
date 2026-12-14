//===- FuncBufferizableOpInterfaceImpl.cpp - Impl. of BufferizableOpInterface
//-===//
//
// Copyright 2025 Huawei Technologies Co., Ltd.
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
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "bishengir/Dialect/Bufferization/Transforms/FuncBufferizableOpInterfaceImpl.h"
#include "bishengir/Dialect/Utils/OpInterfaceUtils.h"

#include "mlir/Dialect/Bufferization/Transforms/FuncBufferizableOpInterfaceImpl.h"
#include "mlir/Dialect/Bufferization/Transforms/OneShotAnalysis.h"
#include "mlir/IR/Dominance.h"

using namespace mlir;
using namespace mlir::bufferization;
using namespace mlir::bufferization::func_ext;
using namespace mlir::func;

static FuncOp getCalledFunction(func::CallOp callOp) {
  SymbolRefAttr sym =
      llvm::dyn_cast_if_present<SymbolRefAttr>(callOp.getCallableForCallee());
  if (!sym)
    return nullptr;
  return dyn_cast_or_null<FuncOp>(
      SymbolTable::lookupNearestSymbolFrom(callOp, sym));
}

static FuncOpAnalysisState getFuncOpAnalysisState(const AnalysisState &state,
                                                  FuncOp funcOp) {
  if (!isa<OneShotAnalysisState>(state))
    return FuncOpAnalysisState::NotAnalyzed;
  auto *funcState = static_cast<const OneShotAnalysisState &>(state)
                        .getExtension<FuncAnalysisState>();
  if (!funcState)
    return FuncOpAnalysisState::NotAnalyzed;
  const auto &analyzedFuncOps = funcState->analyzedFuncOps;
  auto it = analyzedFuncOps.find(funcOp);
  if (it == analyzedFuncOps.end())
    return FuncOpAnalysisState::NotAnalyzed;
  return it->second;
}

namespace CallOpInterfaceOverwriter {
static bool isNotConflicting(Operation *op, OpOperand *uRead, OpOperand *uWrite,
                             const AnalysisState &state) {
  /// Same callOp and different value are the preconditions to have no
  /// conflict. Because OpOperand can be read and written both.
  ///
  /// case:
  ///
  /// @test_vf(%arg: tensor<16xf32>) -> tensor<16xf32> {
  ///   %0 = read %arg : tensor<16xf32>
  ///   %1 = vadd %0, %cst
  ///   %2 = write %1 to %arg : tensor<16xf32>
  ///   return %2 : tensor<16xf32>
  ///  }

  /// @AIV (%arg0 = memref<16xf32>) {
  ///   %1 = vbrc %0 : tensor<16xf32>
  ///   for
  ///     %2 = call @test_vf(%1) {hivm.vector_function, no_inline} :
  ///     store %2 to %arg0 : memref<16xf32>
  ///   endfor
  ///  }

  /// def:vbrcOp, uRead:callOp OpOperand #0(%1), uWrite:callOp OpOperand #0(%1).
  /// In this case, we expect a RaW conflict because def is out of loop.
  /// But wouldCreateReadAfterWriteInterference will return noConflict. So we
  /// add extra check to make sure the uRead and uWrite are not the same value.

  if (uRead->getOwner() != uWrite->getOwner() || uRead->get() == uWrite->get())
    return false;

  func::CallOp callOp = cast<func::CallOp>(op);
  FuncOp funcOp = getCalledFunction(callOp);
  if (!funcOp)
    return false;

  if (getFuncOpAnalysisState(state, funcOp) != FuncOpAnalysisState::Analyzed)
    return false;

  auto readArg = funcOp.getArgument(uRead->getOperandNumber());
  auto writeArg = funcOp.getArgument(uWrite->getOperandNumber());
  DominanceInfo domInfo(funcOp);
  return !wouldCreateReadAfterWriteInterference(
      readArg, writeArg, domInfo,
      const_cast<OneShotAnalysisState &>(
          static_cast<const OneShotAnalysisState &>(state)));
}

static FailureOr<BaseMemRefType>
getBufferType(Operation *op, Value value, const BufferizationOptions &options,
              const SmallVector<Value> &invocationStack) {
  auto callOp = cast<func::CallOp>(op);
  FuncOp funcOp = getCalledFunction(callOp);
  assert(funcOp && "expected CallOp to a FuncOp");

  FunctionType funcType = funcOp.getFunctionType();
  Type resultType = funcType.getResult(cast<OpResult>(value).getResultNumber());
  if (auto memRefType = dyn_cast<BaseMemRefType>(resultType))
    return memRefType;

  // Outlined callees may still have tensor signatures when one-shot
  // bufferization resolves tensor copy conflicts inside enclosing loops.
  // Resolve the buffer type by following the equivalence chain through the
  // callee's body via the return operand.
  if (funcOp && !funcOp.isExternal()) {
    func::ReturnOp returnOp;
    for (Block &block : funcOp.getBody()) {
      if (auto candidate = dyn_cast<func::ReturnOp>(block.getTerminator())) {
        returnOp = candidate;
        break;
      }
    }
    if (returnOp) {
      Value returnVal =
          returnOp.getOperand(cast<OpResult>(value).getResultNumber());
      if (isa<TensorType>(returnVal.getType())) {
        SmallVector<Value> mutableStack(invocationStack);
        return bufferization::getBufferType(returnVal, options, mutableStack);
      }
    }
  }

  assert(isa<TensorType>(resultType) && "expected tensor result type");
  auto memSpace = options.defaultMemorySpaceFn(cast<TensorType>(resultType));
  if (!memSpace.has_value())
    return op->emitError("could not infer memory space");
  return getMemRefType(value, options, /*layout=*/{}, *memSpace);
}
} // namespace CallOpInterfaceOverwriter

RegisterOpInterfaceOverride(
    /*Op=*/func::CallOp, /*Interface=*/BufferizableOpInterface,
    /*InterfaceMethod=*/getBufferType,
    /*Impl=*/
    &CallOpInterfaceOverwriter::getBufferType);

RegisterOpInterfaceOverride(
    /*Op=*/func::CallOp, /*Interface=*/BufferizableOpInterface,
    /*InterfaceMethod=*/isNotConflicting,
    /*Impl=*/
    &CallOpInterfaceOverwriter::isNotConflicting);

void bishengir::bufferization::
    registerFuncBufferizableOpInterfaceExternalModels(
        mlir::DialectRegistry &registry) {}
