//===- MemRefAndTritonGlobalConstants.h -------------------------*- C++ -*-===//
//
// Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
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

#ifndef BISHENGIR_MEMREF_AND_TRITON_GLOBAL_CONSTANTS_H
#define BISHENGIR_MEMREF_AND_TRITON_GLOBAL_CONSTANTS_H

// TritonGlobal
static constexpr unsigned kAlignedPtrPosInMemRefDescriptor = 0;
static constexpr unsigned kAllocatedPtrPosInMemRefDescriptor = 1;
static constexpr unsigned kOffsetPosInMemRefDescriptor = 2;
static constexpr unsigned kSizePosInMemRefDescriptor = 3;
static constexpr unsigned kStridePosInMemRefDescriptor = 4;
static constexpr unsigned kMemRefDescriptorArgsNum = 5;


// ConvertMemRefToBarePtr
static constexpr unsigned kMemRefAllocatedPtrPosInMemRefDescriptor = 0;
static constexpr unsigned kMemRefAlignedPtrPosInMemRefDescriptor = 1;
#endif
