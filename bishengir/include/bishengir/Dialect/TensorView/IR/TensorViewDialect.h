//===- TensorViewDialect.h - MLIR TensorView dialect ------------*- C++ -*-===//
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
//
// This file defines the TensorView (`tv`) dialect in MLIR.
//
//===----------------------------------------------------------------------===//

#ifndef BISHENGIR_DIALECT_TENSORVIEW_DIALECT_H
#define BISHENGIR_DIALECT_TENSORVIEW_DIALECT_H

#include "mlir/Bytecode/BytecodeOpInterface.h"
#include "mlir/IR/Dialect.h"
#include "mlir/IR/OpDefinition.h"
#include "mlir/Interfaces/DestinationStyleOpInterface.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"

#include "bishengir/Dialect/TensorView/IR/TensorViewAttrs.h"
#include "bishengir/Dialect/TensorView/IR/TensorViewInterfaces.h"
#include "bishengir/Dialect/TensorView/IR/TensorViewTypes.h"

#include "bishengir/Dialect/TensorView/IR/TensorViewDialect.h.inc"

#define GET_OP_CLASSES
#include "bishengir/Dialect/TensorView/IR/TensorViewOps.h.inc"

#endif // BISHENGIR_DIALECT_TENSORVIEW_DIALECT_H
