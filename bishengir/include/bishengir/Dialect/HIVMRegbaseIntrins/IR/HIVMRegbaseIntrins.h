//===- HIVMRegbaseIntrins.h - Regbase dialect definitions --*- C++ -*------===//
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
#ifndef BISHENGIR_DIALECT_HIVMREGBASEINTRINS_IR_HIVMREGBASEINTRINS_H
#define BISHENGIR_DIALECT_HIVMREGBASEINTRINS_IR_HIVMREGBASEINTRINS_H

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/LLVMIR/LLVMTypes.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Dialect.h"
#include "mlir/IR/OpDefinition.h"
#include "mlir/Interfaces/ControlFlowInterfaces.h"
#include "mlir/Interfaces/InferTypeOpInterface.h"
#include "mlir/Interfaces/ViewLikeInterface.h"

// generated dialect declaration
#include "bishengir/Dialect/HIVMRegbaseIntrins/IR/HIVMRegbaseIntrinsDialect.h.inc"

#define GET_OP_CLASSES
#include "bishengir/Dialect/HIVMRegbaseIntrins/IR/HIVMRegbaseIntrins.h.inc"

#define GET_ATTRDEF_CLASSES
#include "bishengir/Dialect/HIVMRegbaseIntrins/IR/HIVMRegbaseAttrs.h.inc"

namespace mlir {
namespace hivm_regbaseintrins {
constexpr char kDavinciCallingConvAttrName[] = "hivm_regbaseintrins.cconv";
constexpr char kDavinciTargetAttrName[] = "hivm_regbaseintrins.target";
constexpr char kDavinciKernelAttrName[] = "hivm_regbaseintrins.kernel";
// Set on the device ModuleOp when the target toolchain registers the v2
// forms of some vector intrinsics (e.g. llvm.hivm.vdintlvv2) instead of the
// plain ones, so the translation must branch on it.
constexpr char kDavinciV2IntrinsicsModuleAttrName[] =
    "hivm_regbaseintrins.v2intrins";
} // namespace hivm_regbaseintrins
} // namespace mlir

#endif // BISHENGIR_DIALECT_HIVMREGBASEINTRINS_IR_HIVMREGBASEINTRINS_H
