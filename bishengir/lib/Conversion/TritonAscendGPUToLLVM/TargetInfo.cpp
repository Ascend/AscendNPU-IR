//===--TargetInfo.cpp - TritonAscendGPU Target Info -------------*- C++ -*-===//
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

#include "bishengir/Conversion/TritonAscendGPUToLLVM/TargetInfo.h"

#include "bishengir/Dialect/AscendDPX/IR/AscendDPX.h"
#include "bishengir/Dialect/HACC/Utils/Utils.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/LLVMIR/LLVMTypes.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "triton/Analysis/Utility.h"
#include "triton/Conversion/TritonGPUToLLVM/Utility.h"
#include "llvm/Support/MathExtras.h"

#include <cstdint>

using namespace mlir;
using namespace mlir::triton;

namespace {
constexpr unsigned kMinElementWidthBits = 8;
constexpr unsigned kMinWordWidthBits = 32;
constexpr unsigned kMaxTransferWidthBits = 128;
constexpr unsigned kMaxVectorSize = 4;
[[maybe_unused]] constexpr int kSharedMemoryAddressSpace =
    static_cast<int>(ascend_dpx::AscendDPXAddressSpace::SHARED_MEM);
[[maybe_unused]] constexpr int kGlobalMemoryAddressSpace =
    static_cast<int>(ascend_dpx::AscendDPXAddressSpace::GLOBAL_MEM);
constexpr int64_t kConstantTruePredValue = -1;

// Helper function to check if predicate is constant true
static bool isConstantTruePred(Value pred) {
  if (auto constOp = pred.getDefiningOp<LLVM::ConstantOp>()) {
    return cast<IntegerAttr>(constOp.getValue()).getInt() ==
           kConstantTruePredValue;
  }
  return false;
}

} // namespace

namespace mlir::triton::ascend {

static Operation *getSimpleI32Combiner(triton::ReduceOp op) {
  if (op.getNumOperands() != 1 || op.getNumResults() != 1 ||
      !getElementTypeOrSelf(op->getResult(0).getType()).isSignlessInteger(32))
    return nullptr;
  Region &body = op.getCombineOp();
  if (!body.hasOneBlock() || body.front().getNumArguments() != 2 ||
      body.front().getOperations().size() != 2)
    return nullptr;
  Operation &combine = body.front().front();
  auto ret = dyn_cast<triton::ReduceReturnOp>(body.front().getTerminator());
  if (!ret || combine.getNumOperands() != 2 || combine.getNumResults() != 1 ||
      ret.getNumOperands() != 1 || ret.getOperand(0) != combine.getResult(0))
    return nullptr;
  // All supported operations commute, but both arguments must participate.
  Value lhs = combine.getOperand(0), rhs = combine.getOperand(1);
  Value a = body.front().getArgument(0), b = body.front().getArgument(1);
  if (!((lhs == a && rhs == b) || (lhs == b && rhs == a)))
    return nullptr;
  return &combine;
}

static bool isZeroExtendedPredicate(Value input) {
  while (auto layout = input.getDefiningOp<gpu::ConvertLayoutOp>())
    input = layout.getSrc();
  auto ext = input.getDefiningOp<arith::ExtUIOp>();
  if (!ext)
    return false;
  auto srcType = dyn_cast<RankedTensorType>(ext.getIn().getType());
  return srcType && srcType.getElementType().isInteger(1);
}

// One independent result per warp, with exactly one input per lane.
// In particular, do not extend the scalar reduction heuristic to rows
// split across warps or to layouts that replicate rows.
static bool isOneRowPerWarp(RankedTensorType type, unsigned axis,
                            unsigned numWarps, unsigned warpSize) {
  if (type.getRank() != 2 || axis != 1 || type.getDimSize(0) != numWarps ||
      type.getDimSize(1) != warpSize)
    return false;
  auto layout = dyn_cast_or_null<gpu::BlockedEncodingAttr>(type.getEncoding());
  return layout && layout.getSizePerThread() == ArrayRef<unsigned>({1, 1}) &&
         layout.getThreadsPerWarp() == ArrayRef<unsigned>({1, warpSize}) &&
         layout.getWarpsPerCTA() == ArrayRef<unsigned>({numWarps, 1});
}

bool TargetInfo::warpReduce(RewriterBase &rewriter, Location loc,
                            SmallVector<Value> &acc, triton::ReduceOp op,
                            unsigned numLaneToReduce,
                            unsigned interleave) const {
  constexpr int kWarpSize = 32;
  auto module = op->getParentOfType<ModuleOp>();
  if (!hacc::utils::isAscend950(module) || acc.size() != 1 ||
      numLaneToReduce != kWarpSize || interleave != 1 ||
      gpu::TritonGPUDialect::getThreadsPerWarp(module) != kWarpSize)
    return false;
  // Packing many CTAs together can regress even a one-warp reduction.
  auto numWarps = gpu::maybeLookupNumWarps(op);
  if (!numWarps || *numWarps <= 0)
    return false;
  auto factor = module->getAttrOfType<IntegerAttr>(gpu::AttrSuperBlockFactor);
  if (factor && factor.getUInt() > 2)
    return false;
  constexpr int kMaxElementsPerLane = 16;
  auto type = dyn_cast<RankedTensorType>(op.getOperand(0).getType());
  if (!type || !type.hasStaticShape() ||
      !acc.front().getType().isSignlessInteger(32))
    return false;
  Operation *combine = getSimpleI32Combiner(op);
  if (!combine)
    return false;
  if (type.getRank() == 1) {
    // Keep the butterfly outside the profitable range in A5 sampler tests.
    if (*numWarps > 4 || op.getAxis() != 0 ||
        !llvm::isPowerOf2_64(type.getNumElements()) ||
        type.getNumElements() > *numWarps * kWarpSize * kMaxElementsPerLane)
      return false;
  } else if (!isOneRowPerWarp(type, op.getAxis(), *numWarps, kWarpSize) ||
             isa<arith::AddIOp>(combine)) {
    return false;
  }
  Value value = acc.front();
  Type scalarType = value.getType();
  if (auto add = dyn_cast<arith::AddIOp>(combine)) {
    // At most 4 * 32 * 16 zero-extended predicates contribute, so every
    // partial count and the final result fit in i32.
    if (add.getOverflowFlags() != arith::IntegerOverflowFlags::none ||
        !isZeroExtendedPredicate(op.getOperand(0)))
      return false;
    acc.front() =
        rewriter.create<ascend_dpx::ReduceAdd>(loc, scalarType, value);
  } else if (isa<arith::MaxSIOp>(combine)) {
    acc.front() =
        rewriter.create<ascend_dpx::ReduceMax>(loc, scalarType, value);
  } else if (isa<arith::MinSIOp>(combine)) {
    acc.front() =
        rewriter.create<ascend_dpx::ReduceMin>(loc, scalarType, value);
  } else if (isa<arith::MaxUIOp>(combine)) {
    acc.front() =
        rewriter.create<ascend_dpx::ReduceUMax>(loc, scalarType, value);
  } else if (isa<arith::MinUIOp>(combine)) {
    acc.front() =
        rewriter.create<ascend_dpx::ReduceUMin>(loc, scalarType, value);
  } else {
    return false;
  }
  return true;
}

bool needsFP8ByteStorage(Type type) {
  return isa<Float8E4M3FNType, Float8E5M2Type>(type);
}

template <typename ShflOpType>
static Value shuffleCommonImpl(Location loc, RewriterBase &rewriter, Value val,
                               Value i, Value clamp) {
  auto b = TritonLLVMOpBuilder(loc, rewriter);
  unsigned bits = val.getType().getIntOrFloatBitWidth();

  if (bits == 64) {
    Type vecTy = vec_ty(f32_ty, 2);
    Value vec = b.bitcast(val, vecTy);
    Value val0 = b.extract_element(f32_ty, vec, b.i32_val(0));
    Value val1 = b.extract_element(f32_ty, vec, b.i32_val(1));
    val0 = shuffleCommonImpl<ShflOpType>(loc, rewriter, val0, i, clamp);
    val1 = shuffleCommonImpl<ShflOpType>(loc, rewriter, val1, i, clamp);
    vec = b.undef(vecTy);
    vec = b.insert_element(vecTy, vec, val0, b.i32_val(0));
    vec = b.insert_element(vecTy, vec, val1, b.i32_val(1));
    return b.bitcast(vec, val.getType());
  }

  Type type = val.getType();
  if (type != i32_ty) {
    val = b.bitcast(val, int_ty(bits));
    if (bits < 32)
      val = b.zext(i32_ty, val);
  }

  // all lanes in one group, no sub-warp splitting
  Value lanemask = b.i32_val(0);
  Value result =
      rewriter.create<ShflOpType>(loc, i32_ty, val, lanemask, clamp, i);

  if (type != i32_ty) {
    if (bits < 32)
      result = b.trunc(int_ty(bits), result);
    result = b.bitcast(result, type);
  }
  return result;
}

template <typename ShflOpType>
static Value shuffleCommon(Location loc, RewriterBase &rewriter, Value val,
                           Value i, Value clamp) {
  auto b = TritonLLVMOpBuilder(loc, rewriter);
  Type valTy = val.getType();
  if (isa<LLVM::LLVMPointerType>(valTy))
    val = b.ptrtoint(i64_ty, val);
  Value result = shuffleCommonImpl<ShflOpType>(loc, rewriter, val, i, clamp);
  if (isa<LLVM::LLVMPointerType>(valTy))
    result = b.inttoptr(valTy, result);
  return result;
}

Value TargetInfo::getClusterCTAId(RewriterBase &rewriter, Location loc) const {
  auto int32Ty = rewriter.getI32Type();
  return rewriter.create<LLVM::ConstantOp>(loc, int32Ty,
                                           rewriter.getI32IntegerAttr(0));
}

void TargetInfo::storeDShared(RewriterBase &rewriter, Location loc, Value ptr,
                              std::optional<Value> ctaId, Value val,
                              Value pred) const {
  auto b = TritonLLVMOpBuilder(loc, rewriter);
  [[maybe_unused]] auto ptrTy = cast<LLVM::LLVMPointerType>(ptr.getType());
  assert(ptrTy.getAddressSpace() == kSharedMemoryAddressSpace &&
         "Invalid addr space for store_dsmem");

  if (!isa<VectorType>(val.getType())) {
    storeDShared(rewriter, loc, ptr, ctaId, packLLVector(loc, {val}, rewriter),
                 pred);
    return;
  }

  auto vecTy = cast<VectorType>(val.getType());
  Type elemTy = vecTy.getElementType();
  unsigned int vec = static_cast<unsigned int>(vecTy.getNumElements());
  unsigned elemBitwidth = elemTy.getIntOrFloatBitWidth();
  assert(llvm::isPowerOf2_32(vec));

  if (elemBitwidth < kMinElementWidthBits) {
    assert(vec == 1 &&
           "don't know how to load/store vectors of sub-byte elems");
    SmallVector<Value> vals = unpackLLVector(loc, val, rewriter);
    for (Value &v : vals) {
      v = b.zext(int_ty(kMinElementWidthBits),
                 b.bitcast(v, int_ty(elemBitwidth)));
    }
    storeDShared(rewriter, loc, ptr, ctaId, packLLVector(loc, vals, rewriter),
                 pred);
    return;
  }

  if (!elemTy.isInteger()) {
    Type intTy = int_ty(elemBitwidth);
    if (needsFP8ByteStorage(elemTy)) {
      // Packing FP8 before the bitcast can retype a masked-load PHI as FP8.
      SmallVector<Value> lanes = unpackLLVector(loc, val, rewriter);
      for (Value &lane : lanes)
        lane = rewriter.createOrFold<LLVM::BitcastOp>(loc, intTy, lane);
      val = packLLVector(loc, lanes, rewriter);
    } else {
      val = b.bitcast(val, vec_ty(intTy, vec));
    }
    storeDShared(rewriter, loc, ptr, ctaId, val, pred);
    return;
  }

  // If vec > 4 and elemBitwidth < 32, pack into b32's
  if (vec > kMaxVectorSize && elemBitwidth < kMinWordWidthBits) {
    assert(llvm::isPowerOf2_32(vec));
    unsigned int elemsPerPack = kMinWordWidthBits / elemBitwidth;
    Type i32VecTy = vec_ty(i32_ty, vec / elemsPerPack);
    Value asI32Vec = b.bitcast(val, i32VecTy);
    storeDShared(rewriter, loc, ptr, ctaId, asI32Vec, pred);
    return;
  }

  // If total width > 128, split into multiple stores
  if (vec * elemBitwidth > kMaxTransferWidthBits) {
    assert(llvm::isPowerOf2_32(vec));
    assert(elemBitwidth == 32 || elemBitwidth == 64);
    unsigned int maxVec = kMaxTransferWidthBits / elemBitwidth;

    SmallVector<Value> vals = unpackLLVector(loc, val, rewriter);
    for (unsigned int i = 0; i < vec / maxVec; i++) {
      auto newPtr = b.gep(ptr.getType(), elemTy, ptr, b.i32_val(i * maxVec));
      storeDShared(
          rewriter, loc, newPtr, ctaId,
          packLLVector(loc, ArrayRef(vals).slice(i * maxVec, maxVec), rewriter),
          pred);
    }
    return;
  }

  assert(elemBitwidth >= kMinElementWidthBits);
  assert(elemTy.isInteger());
  assert(1 <= vec && vec <= kMaxVectorSize);
  assert(vec * elemBitwidth <= kMaxTransferWidthBits);

  Value maskToUse = (pred && !isConstantTruePred(pred)) ? pred : Value();

  rewriter.create<ascend_dpx::StoreOp>(
      loc, ptr, val, maskToUse,
      ascend_dpx::AscendDPXStoreCachePolicy::L2_CACHE_HINT_NORMAL_FV);
}

Value TargetInfo::loadDShared(RewriterBase &rewriter, Location loc, Value ptr,
                              std::optional<Value> ctaId, Type loadTy,
                              Value pred, Operation *localLoadOp) const {
  auto b = TritonLLVMOpBuilder(loc, rewriter);
  [[maybe_unused]] auto ptrTy = cast<LLVM::LLVMPointerType>(ptr.getType());
  assert(ptrTy.getAddressSpace() == kSharedMemoryAddressSpace &&
         "Invalid addr space for load_dsmem");

  if (!isa<VectorType>(loadTy)) {
    SmallVector<Value> values = unpackLLVector(
        loc, loadDShared(rewriter, loc, ptr, ctaId, vec_ty(loadTy, 1), pred),
        rewriter);
    assert(values.size() == 1);
    return values[0];
  }

  auto vecTy = cast<VectorType>(loadTy);
  Type elemTy = vecTy.getElementType();
  auto vec = vecTy.getNumElements();
  unsigned elemBitwidth = elemTy.getIntOrFloatBitWidth();
  assert(llvm::isPowerOf2_32(vec));

  if (elemBitwidth < kMinElementWidthBits) {
    assert(vec == 1 &&
           "don't know how to load/store vectors of sub-byte elems");
    SmallVector<Value> vals =
        unpackLLVector(loc,
                       loadDShared(rewriter, loc, ptr, ctaId,
                                   int_ty(kMinElementWidthBits), pred),
                       rewriter);
    assert(vals.size() == 1);
    return b.bitcast(b.trunc(int_ty(elemBitwidth), vals[0]), elemTy);
  }

  // We only know how to load integers
  if (!elemTy.isInteger()) {
    Type newLoadTy = vec_ty(int_ty(elemBitwidth), vec);
    Value loaded = loadDShared(rewriter, loc, ptr, ctaId, newLoadTy, pred);
    return b.bitcast(loaded, vecTy);
  }

  // If vec > 4 and elemBitwidth < 32, load b32's instead
  if (vec > kMaxVectorSize && elemBitwidth < kMinWordWidthBits) {
    auto newVec = vec / (int64_t)(kMinWordWidthBits / elemBitwidth);
    auto newVecTy = vec_ty(i32_ty, newVec);
    Value res = loadDShared(rewriter, loc, ptr, ctaId, newVecTy, pred);
    return b.bitcast(res, vecTy);
  }

  // If total width > 128, split into multiple loads
  if (static_cast<unsigned int>(vec) * elemBitwidth > kMaxTransferWidthBits) {
    assert(elemBitwidth == 32 || elemBitwidth == 64);
    assert(llvm::isPowerOf2_32(vec));
    unsigned int maxVec = kMaxTransferWidthBits / elemBitwidth;

    SmallVector<Value> vals;
    for (unsigned int i = 0; i < vec / (int)maxVec; i++) {
      auto newPtr = b.gep(ptr.getType(), elemTy, ptr, b.i32_val(i * maxVec));
      auto newVal = loadDShared(rewriter, loc, newPtr, ctaId,
                                vec_ty(elemTy, maxVec), pred);
      for (Value v : unpackLLVector(loc, newVal, rewriter)) {
        vals.push_back(v);
      }
    }
    return packLLVector(loc, vals, rewriter);
  }

  assert(elemBitwidth >= kMinElementWidthBits);
  assert(elemTy.isInteger());
  assert(1 <= vec && vec <= kMaxVectorSize);
  assert(static_cast<unsigned int>(vec) * elemBitwidth <=
         kMaxTransferWidthBits);

  Type loadResTy =
      vec > 1 ? VectorType::get({static_cast<long>(vec)}, elemTy) : elemTy;

  Value falseVal;
  if (!isConstantTruePred(pred)) {
    Value zeroVal = b.int_val(elemBitwidth, 0);
    zeroVal = b.bitcast(zeroVal, elemTy);

    if (vec == 1) {
      falseVal = zeroVal;
    } else {
      Type yieldedVecTy = LLVM::getVectorType(elemTy, vec);
      falseVal = b.undef(yieldedVecTy);
      for (int64_t ii = 0; ii < vec; ++ii) {
        Value idx = b.i32_val(ii);
        falseVal = b.insert_element(yieldedVecTy, falseVal, zeroVal, idx);
      }
    }
  }

  Value maskToUse = isConstantTruePred(pred) ? Value() : pred;

  Value loadResult = rewriter.create<ascend_dpx::LoadOp>(
      loc, loadResTy, ptr, maskToUse, falseVal,
      ascend_dpx::AscendDPXLoadCachePolicy::L2_CACHE_HINT_NORMAL_FV);

  return loadResult;
}

void TargetInfo::storeDGlobal(RewriterBase &rewriter, Location loc, Value ptr,
                              std::optional<Value> ctaId, Value val,
                              Value pred) const {
  auto b = TritonLLVMOpBuilder(loc, rewriter);
  [[maybe_unused]] auto ptrTy = cast<LLVM::LLVMPointerType>(ptr.getType());
  assert(ptrTy.getAddressSpace() == kGlobalMemoryAddressSpace &&
         "Invalid addr space for store_dgmem");

  if (!isa<VectorType>(val.getType())) {
    storeDGlobal(rewriter, loc, ptr, ctaId, packLLVector(loc, {val}, rewriter),
                 pred);
    return;
  }

  auto vecTy = cast<VectorType>(val.getType());
  Type elemTy = vecTy.getElementType();
  unsigned int vec = static_cast<unsigned int>(vecTy.getNumElements());
  unsigned elemBitwidth = elemTy.getIntOrFloatBitWidth();
  assert(llvm::isPowerOf2_32(vec));

  if (elemBitwidth < kMinElementWidthBits) {
    assert(vec == 1 &&
           "don't know how to load/store vectors of sub-byte elems");
    SmallVector<Value> vals = unpackLLVector(loc, val, rewriter);
    for (Value &v : vals) {
      v = b.zext(int_ty(kMinElementWidthBits),
                 b.bitcast(v, int_ty(elemBitwidth)));
    }
    storeDGlobal(rewriter, loc, ptr, ctaId, packLLVector(loc, vals, rewriter),
                 pred);
    return;
  }

  if (!elemTy.isInteger()) {
    Type intVecTy = vec_ty(int_ty(elemBitwidth), vec);
    Value asInt = b.bitcast(val, intVecTy);
    storeDGlobal(rewriter, loc, ptr, ctaId, asInt, pred);
    return;
  }

  // If vec > 4 and elemBitwidth < 32, pack into b32's
  if (vec > kMaxVectorSize && elemBitwidth < kMinWordWidthBits) {
    assert(llvm::isPowerOf2_32(vec));
    unsigned int elemsPerPack = kMinWordWidthBits / elemBitwidth;
    Type i32VecTy = vec_ty(i32_ty, vec / elemsPerPack);
    Value asI32Vec = b.bitcast(val, i32VecTy);
    storeDGlobal(rewriter, loc, ptr, ctaId, asI32Vec, pred);
    return;
  }

  // If total width > 128, split into multiple stores
  if (vec * elemBitwidth > kMaxTransferWidthBits) {
    assert(llvm::isPowerOf2_32(vec));
    assert(elemBitwidth == 32 || elemBitwidth == 64);
    unsigned int maxVec = kMaxTransferWidthBits / elemBitwidth;

    SmallVector<Value> vals = unpackLLVector(loc, val, rewriter);
    for (unsigned int i = 0; i < vec / maxVec; i++) {
      auto newPtr = b.gep(ptr.getType(), elemTy, ptr, b.i32_val(i * maxVec));
      storeDGlobal(
          rewriter, loc, newPtr, ctaId,
          packLLVector(loc, ArrayRef(vals).slice(i * maxVec, maxVec), rewriter),
          pred);
    }
    return;
  }

  assert(elemBitwidth >= kMinElementWidthBits);
  assert(elemTy.isInteger());
  assert(1 <= vec && vec <= kMaxVectorSize);
  assert(vec * elemBitwidth <= kMaxTransferWidthBits);

  Value maskToUse = (pred && !isConstantTruePred(pred)) ? pred : Value();

  rewriter.create<ascend_dpx::StoreOp>(
      loc, ptr, val, maskToUse,
      ascend_dpx::AscendDPXStoreCachePolicy::L2_CACHE_HINT_NORMAL_FV);
}

Value TargetInfo::loadDGlobal(RewriterBase &rewriter, Location loc, Value ptr,
                              std::optional<Value> ctaId, Type loadTy,
                              Value pred, Operation *localLoadOp) const {
  auto b = TritonLLVMOpBuilder(loc, rewriter);
  [[maybe_unused]] auto ptrTy = cast<LLVM::LLVMPointerType>(ptr.getType());
  assert(ptrTy.getAddressSpace() == kGlobalMemoryAddressSpace &&
         "Invalid addr space for load_dgmem");

  if (!isa<VectorType>(loadTy)) {
    SmallVector<Value> values = unpackLLVector(
        loc, loadDGlobal(rewriter, loc, ptr, ctaId, vec_ty(loadTy, 1), pred),
        rewriter);
    assert(values.size() == 1);
    return values[0];
  }

  auto vecTy = cast<VectorType>(loadTy);
  Type elemTy = vecTy.getElementType();
  auto vec = vecTy.getNumElements();
  unsigned elemBitwidth = elemTy.getIntOrFloatBitWidth();
  assert(llvm::isPowerOf2_32(vec));

  if (elemBitwidth < kMinElementWidthBits) {
    assert(vec == 1 &&
           "don't know how to load/store vectors of sub-byte elems");
    SmallVector<Value> vals =
        unpackLLVector(loc,
                       loadDGlobal(rewriter, loc, ptr, ctaId,
                                   int_ty(kMinElementWidthBits), pred),
                       rewriter);
    assert(vals.size() == 1);
    return b.bitcast(b.trunc(int_ty(elemBitwidth), vals[0]), elemTy);
  }

  // We only know how to load integers
  if (!elemTy.isInteger()) {
    Type newLoadTy = vec_ty(int_ty(elemBitwidth), vec);
    Value loaded = loadDGlobal(rewriter, loc, ptr, ctaId, newLoadTy, pred);
    return b.bitcast(loaded, vecTy);
  }

  // If vec > 4 and elemBitwidth < 32, load b32's instead
  if (vec > kMaxVectorSize && elemBitwidth < kMinWordWidthBits) {
    auto newVec = vec / static_cast<int64_t>(kMinWordWidthBits / elemBitwidth);
    auto newVecTy = vec_ty(i32_ty, newVec);
    Value res = loadDGlobal(rewriter, loc, ptr, ctaId, newVecTy, pred);
    return b.bitcast(res, vecTy);
  }

  // If total width > 128, split into multiple loads
  if (static_cast<unsigned int>(vec) * elemBitwidth > kMaxTransferWidthBits) {
    assert(elemBitwidth == 32 || elemBitwidth == 64);
    assert(llvm::isPowerOf2_32(vec));
    unsigned int maxVec = kMaxTransferWidthBits / elemBitwidth;

    SmallVector<Value> vals;
    for (unsigned int i = 0; i < vec / static_cast<int>(maxVec); i++) {
      auto newPtr = b.gep(ptr.getType(), elemTy, ptr, b.i32_val(i * maxVec));
      auto newVal = loadDGlobal(rewriter, loc, newPtr, ctaId,
                                vec_ty(elemTy, maxVec), pred);
      for (Value v : unpackLLVector(loc, newVal, rewriter)) {
        vals.push_back(v);
      }
    }
    return packLLVector(loc, vals, rewriter);
  }

  assert(elemBitwidth >= kMinElementWidthBits);
  assert(elemTy.isInteger());
  assert(1 <= vec && vec <= kMaxVectorSize);
  assert(static_cast<unsigned int>(vec) * elemBitwidth <=
         kMaxTransferWidthBits);

  Type loadResTy =
      vec > 1 ? VectorType::get({static_cast<long>(vec)}, elemTy) : elemTy;

  Value falseVal;
  if (!isConstantTruePred(pred)) {
    Value zeroVal = b.int_val(elemBitwidth, 0);
    zeroVal = b.bitcast(zeroVal, elemTy);

    if (vec == 1) {
      falseVal = zeroVal;
    } else {
      Type yieldedVecTy = LLVM::getVectorType(elemTy, vec);
      falseVal = b.undef(yieldedVecTy);
      for (int64_t ii = 0; ii < vec; ++ii) {
        Value idx = b.i32_val(ii);
        falseVal = b.insert_element(yieldedVecTy, falseVal, zeroVal, idx);
      }
    }
  }

  Value maskToUse = isConstantTruePred(pred) ? Value() : pred;

  Value loadResult = rewriter.create<ascend_dpx::LoadOp>(
      loc, loadResTy, ptr, maskToUse, falseVal,
      ascend_dpx::AscendDPXLoadCachePolicy::L2_CACHE_HINT_NORMAL_FV);

  return loadResult;
}

Value TargetInfo::shuffleXor(RewriterBase &rewriter, Location loc, Value val,
                             int i) const {
  auto b = TritonLLVMOpBuilder(loc, rewriter);
  return shuffleCommon<ascend_dpx::ShflButterflyOp>(
      loc, rewriter, val, b.i32_val(i), b.i32_val(0x1f));
}

Value TargetInfo::shuffleUp(RewriterBase &rewriter, Location loc, Value val,
                            int i) const {
  auto b = TritonLLVMOpBuilder(loc, rewriter);
  return shuffleCommon<ascend_dpx::ShflUpOp>(loc, rewriter, val, b.i32_val(i),
                                             b.i32_val(0x0));
}

Value TargetInfo::shuffleIdx(RewriterBase &rewriter, Location loc, Value val,
                             int i) const {
  auto b = TritonLLVMOpBuilder(loc, rewriter);
  return shuffleCommon<ascend_dpx::ShflIndexOp>(loc, rewriter, val,
                                                b.i32_val(i), b.i32_val(0x1f));
}

Value TargetInfo::shuffleIdx(RewriterBase &rewriter, Location loc, Value val,
                             Value i) const {
  auto b = TritonLLVMOpBuilder(loc, rewriter);
  return shuffleCommon<ascend_dpx::ShflIndexOp>(loc, rewriter, val, i,
                                                b.i32_val(0x1f));
}

void TargetInfo::barrier(Location loc, RewriterBase &rewriter,
                         bool isWarpSync) const {
  rewriter.create<ascend_dpx::SyncThreadsOp>(loc);
}

} // namespace mlir::triton::ascend
