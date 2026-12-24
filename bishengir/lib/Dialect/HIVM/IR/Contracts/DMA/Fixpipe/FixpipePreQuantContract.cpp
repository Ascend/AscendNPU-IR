//===- FixpipePreQuantContract.cpp - pre-quant type contract ----*- C++ -*-===//
//
// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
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

#include "bishengir/Dialect/HIVM/IR/HIVM.h"

// clang-format off
// The generated definitions depend on the declarations in the generated
// header; keep this include order despite alphabetical sorting.
#include "bishengir/Dialect/HIVM/IR/Contracts/DMA/Fixpipe/FixpipePreQuantContract.h"
#include "bishengir/Dialect/HIVM/IR/Contracts/DMA/Fixpipe/FixpipePreQuantContract.cpp.inc"
// clang-format on

mlir::LogicalResult mlir::hivm::verifyFixpipePreQuantSignature(FixpipeOp op) {
  auto mode = op.getPreQuant();
  Type src = op.getSrcOperandType().getElementType();
  Type dst = op.getDstOperandType().getElementType();
  if (failed(::verifyFixpipePreQuantSignature(
          mode, src, dst, [&] { return op.emitOpError(); })))
    return failure();

  Value scale = op.getQuantScale();
  if (scale && mode == FixpipePreQuantMode::NO_QUANT && src.isInteger(32) &&
      dst.isF16())
    return op.emitOpError("scaled i32-to-f16 requires explicit DEQF16");
  if (mode == FixpipePreQuantMode::DEQF16 &&
      (!scale || !isa<Float16Type, BFloat16Type, Float32Type>(scale.getType())))
    return op.emitOpError("DEQF16 requires an f16, bf16 or f32 quant_scale");
  return success();
}
