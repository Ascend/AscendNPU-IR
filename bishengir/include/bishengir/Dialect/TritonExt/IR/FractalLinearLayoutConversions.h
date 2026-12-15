//===- FractalLinearLayoutConversions.h - Fractal layout conv. ---*- C++
//-*-===//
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
// This file declares the fractalSharedToLinearLayout function, which converts
// a FractalSharedEncodingAttr to a LinearLayout for shared memory mapping.
//
//===----------------------------------------------------------------------===//

#ifndef BISHENGIR_DIALECT_TRITONEXT_IR_FRACTALLINEARLAYOUTCONVERSIONS_H
#define BISHENGIR_DIALECT_TRITONEXT_IR_FRACTALLINEARLAYOUTCONVERSIONS_H

#include "mlir/IR/BuiltinTypes.h"
#include "llvm/ADT/ArrayRef.h"

namespace mlir::triton {
class LinearLayout;
} // namespace mlir::triton

namespace bishengir::triton_ext {

class FractalSharedEncodingAttr;

/// Compute the linear layout for a fractal shared memory encoding.
/// This maps a flat "offset" (element index in shared memory) to
/// multi-dimensional logical coordinates (dim0, dim1, ...).
mlir::triton::LinearLayout
fractalSharedToLinearLayout(llvm::ArrayRef<int64_t> shape,
                            FractalSharedEncodingAttr fractal);

} // namespace bishengir::triton_ext

#endif // BISHENGIR_DIALECT_TRITONEXT_IR_FRACTALLINEARLAYOUTCONVERSIONS_H
