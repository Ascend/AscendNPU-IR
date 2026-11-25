//===- SinkTranspose.h - Sink TA-marked load transposes -------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
#ifndef BISHENGIR_TOOLS_REGBASE_SINKTRANSPOSE_H
#define BISHENGIR_TOOLS_REGBASE_SINKTRANSPOSE_H
namespace mlir {
class OpPassManager;
}
namespace bishengir::regbase {
void registerSinkTransposePass();
void addSinkTransposePass(mlir::OpPassManager &pm);
} // namespace bishengir::regbase
#endif
