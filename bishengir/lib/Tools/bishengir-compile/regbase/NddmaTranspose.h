//===- NddmaTranspose.h - Sink transposes of strided input tiles
//-----------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
#ifndef BISHENGIR_TOOLS_REGBASE_NDDMATRANSPOSE_H
#define BISHENGIR_TOOLS_REGBASE_NDDMATRANSPOSE_H
namespace mlir {
class OpPassManager;
}
namespace bishengir::regbase {
void registerNddmaTransposePass();
void addNddmaTransposePass(mlir::OpPassManager &pm);
} // namespace bishengir::regbase
#endif
