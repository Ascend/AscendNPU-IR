//===- ArithExtBase.td - Base definitions for arith ext dialect -----------===//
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

#ifndef ARITHEXT_BASE
#define ARITHEXT_BASE

include "mlir/IR/OpBase.td"
include "mlir/IR/AttrTypeBase.td"

def ArithExt_Dialect : Dialect {
  let name = "arithExt";

  let cppNamespace = "::mlir::arithExt";

  let description = [{
    Extended Arith dialect.
  }];
  let hasConstantMaterializer = 1;
}

#endif // ARITHEXT_BASE
