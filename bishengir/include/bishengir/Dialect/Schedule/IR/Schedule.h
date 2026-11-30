//===- Schedule.h - Schedule dialect ----------------------------*- C++ -*-===//
//
// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef BISHENGIR_DIALECT_SCHEDULE_IR_SCHEDULE_H
#define BISHENGIR_DIALECT_SCHEDULE_IR_SCHEDULE_H

#include "mlir/Bytecode/BytecodeOpInterface.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Dialect.h"
#include "mlir/IR/OpDefinition.h"
#include "mlir/IR/OpImplementation.h"
#include "mlir/Interfaces/LoopLikeInterface.h"

#include "bishengir/Dialect/Schedule/IR/ScheduleDialect.h.inc"

#define GET_OP_CLASSES
#include "bishengir/Dialect/Schedule/IR/ScheduleOps.h.inc"

#endif // BISHENGIR_DIALECT_SCHEDULE_IR_SCHEDULE_H
