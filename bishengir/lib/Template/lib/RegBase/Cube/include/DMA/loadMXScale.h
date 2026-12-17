//===- loadMXScale.h --------------------------------------------*- C++ -*-===//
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
//===----------------------------------------------------------------------===//

#ifndef HIVM_MLIR_TEMPLATE_LOAD_MX_SCALE_UTILS_H
#define HIVM_MLIR_TEMPLATE_LOAD_MX_SCALE_UTILS_H
#include "ArchDefs.h"
#include "Utils.h"

#define DECLARE_LOAD_MX_SCALE(src_scope, dst_scope, src_dim, dst_dim, type)    \
  __aicore__ __attribute__((always_inline)) void                               \
  _mlir_ciface_load_scale_##src_scope##_to_##dst_scope##_##src_dim##d_##type(  \
      memref_t<__##src_scope##__ type, src_dim> *src,                          \
      memref_t<__##dst_scope##__ type, dst_dim> *dst)

#define REGISTE_LOAD_MX_SCALE(src_scope, dst_scope, src_dim, dst_dim, type)    \
  DECLARE_LOAD_MX_SCALE(src_scope, dst_scope, src_dim, dst_dim, type) {        \
    copy_##src_scope##_to_##dst_scope##_load_mx_scale_core<type>(src, dst);    \
  }

// clang-format off
#define DECLARE_LOAD_MX_SCALE_PREALLOC(src_scope, dst_scope, src_dim, dst_dim,           \
                                       type)                                             \
  __aicore__ __attribute__((always_inline)) void                                         \
  _mlir_ciface_load_scale_##src_scope##_to_##dst_scope##_##src_dim##d_##type##_prealloc( \
      memref_t<__##src_scope##__ type, src_dim> *src,                                    \
      memref_t<__##dst_scope##__ type, dst_dim> *dst)

#define REGISTE_LOAD_MX_SCALE_PREALLOC(src_scope, dst_scope, src_dim, dst_dim, \
                                       type)                                   \
  DECLARE_LOAD_MX_SCALE_PREALLOC(src_scope, dst_scope, src_dim, dst_dim,       \
                                 type) {                                       \
    copy_##src_scope##_to_##dst_scope##_load_mx_scale_core<type, true>(src,    \
                                                                       dst);   \
  }
// clang-format on

#if BISHENG_TPL_REGBASE
extern "C" {
DECLARE_LOAD_MX_SCALE(gm, cbuf, 2, 4, int8_t);
DECLARE_LOAD_MX_SCALE_PREALLOC(gm, cbuf, 2, 4, int8_t);
}
#endif

#endif // HIVM_MLIR_TEMPLATE_LOAD_MX_SCALE_UTILS_H
