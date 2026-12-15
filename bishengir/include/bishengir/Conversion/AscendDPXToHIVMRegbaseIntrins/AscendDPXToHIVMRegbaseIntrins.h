//===- AscendDPXToHIVMRegbaseIntrins.h --===//
//===- Convert Ascend DPX dialect to HIVMRegbaseIntrins dialect --===//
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
//===-----------------------------------------------------------------------------------------------===//

#ifndef BISHENGIR_CONVERSION_ASCENDDPXTOHIVMREGBASEINTRINS_ASCENDDPXTOHIVMREGBASEINTRINS_H_
#define BISHENGIR_CONVERSION_ASCENDDPXTOHIVMREGBASEINTRINS_ASCENDDPXTOHIVMREGBASEINTRINS_H_

#include <memory>

namespace mlir {
class Pass;

#define GEN_PASS_DECL_CONVERTASCENDDPXTOHIVMREGBASEINTRINS
#include "bishengir/Conversion/Passes.h.inc"

/// Create a pass to convert HIVMAVE ops to AVEIntrin ops.
std::unique_ptr<Pass> createConvertAscendDPXToHIVMRegbaseIntrinPass();

} // namespace mlir

#endif // BISHENGIR_CONVERSION_ASCENDDPXTOHIVMREGBASEINTRINS_ASCENDDPXTOHIVMREGBASEINTRINS_H_
