//===- AlignAtomicStoreSrc.cpp --------------------------------------------===//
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
//
// The template library requires the UB source of a store to start on a 32-byte
// boundary. When it does not, store_ubuf_to_gm_{1,2,3}d_core falls back to a
// scalar loop that issues plain st_dev writes. Scalar writes bypass the MTE3
// atomic configuration, so an atomic store that takes the fallback silently
// degrades from "atomically accumulate" to "overwrite".
//
// This pass keeps atomic stores away from that fallback: when the UB source of
// an atomic store cannot be proven to start 32-byte aligned, the source is
// first materialized into a freshly allocated, compact UB buffer. A new
// allocation is aligned by memory planning, so the rewritten store always
// reaches the DMA path that honors the atomic kind.
//
// Offsets are frequently dynamic (a sub-block loop induction variable, say), so
// a purely static check would materialize almost everywhere. Instead the pass
// reasons about divisibility: an offset derived from an induction variable with
// step 8 is a multiple of 8 elements, which is 32-byte aligned for f32 but not
// for f16.
//
//===----------------------------------------------------------------------===//

#include "bishengir/Dialect/HACC/Utils/Utils.h"
#include "bishengir/Dialect/HIVM/IR/HIVM.h"
#include "bishengir/Dialect/HIVM/Transforms/Passes.h"
#include "bishengir/Dialect/HIVM/Utils/Utils.h"
#include "bishengir/Dialect/Utils/Util.h"

#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/Matchers.h"
#include "mlir/Interfaces/ViewLikeInterface.h"
#include "mlir/Pass/Pass.h"
#include "llvm/ADT/SmallBitVector.h"
#include "llvm/Support/Debug.h"
#include "llvm/Support/MathExtras.h"

#include <numeric>

#define DEBUG_TYPE "hivm-align-atomic-store-src"

namespace mlir {
#define GEN_PASS_DEF_ALIGNATOMICSTORESRC
#include "bishengir/Dialect/HIVM/Transforms/Passes.h.inc"
} // namespace mlir

using namespace mlir;
using namespace hivm;

namespace {

/// Lattice for "what is known to divide this value".
/// `kDivisibilityAny` is the top element: the value is known to be zero, so
/// every modulus divides it. `std::gcd(0, x) == x` makes gcd the natural join.
constexpr int64_t kDivisibilityAny = 0;
/// Bottom element: nothing is known beyond "divisible by one".
constexpr int64_t kDivisibilityUnknown = 1;
/// Guards against pathological def-use chains.
constexpr int kMaxRecursionDepth = 16;

static int64_t absDivisibility(int64_t c) {
  if (c == 0)
    return kDivisibilityAny;
  return c < 0 ? -c : c;
}

/// Returns `d` such that `v % d == 0` is known to hold, per the lattice above.
static int64_t getKnownDivisibility(Value v, int depth = 0) {
  if (depth > kMaxRecursionDepth)
    return kDivisibilityUnknown;

  APInt cst;
  if (matchPattern(v, m_ConstantInt(&cst)))
    return absDivisibility(cst.getSExtValue());

  // The only block argument we can reason about is a loop induction variable
  // with a constant lower bound and step.
  if (auto blockArg = dyn_cast<BlockArgument>(v)) {
    auto forOp =
        dyn_cast_or_null<scf::ForOp>(blockArg.getOwner()->getParentOp());
    if (!forOp || blockArg != forOp.getInductionVar())
      return kDivisibilityUnknown;
    return std::gcd(getKnownDivisibility(forOp.getLowerBound(), depth + 1),
                    getKnownDivisibility(forOp.getStep(), depth + 1));
  }

  Operation *def = v.getDefiningOp();
  if (!def)
    return kDivisibilityUnknown;

  // Sign and width changes preserve divisibility.
  if (isa<arith::IndexCastOp, arith::IndexCastUIOp, arith::ExtSIOp,
          arith::ExtUIOp, arith::TruncIOp>(def))
    return getKnownDivisibility(def->getOperand(0), depth + 1);

  // Clamping and selection yield one of their inputs, so the gcd holds.
  if (isa<arith::AddIOp, arith::SubIOp, arith::MinSIOp, arith::MaxSIOp,
          arith::MinUIOp, arith::MaxUIOp>(def))
    return std::gcd(getKnownDivisibility(def->getOperand(0), depth + 1),
                    getKnownDivisibility(def->getOperand(1), depth + 1));

  if (isa<arith::SelectOp>(def))
    return std::gcd(getKnownDivisibility(def->getOperand(1), depth + 1),
                    getKnownDivisibility(def->getOperand(2), depth + 1));

  // ArithToAffineConversion runs just before this pass, so an offset
  // computation routinely arrives as an affine.apply rather than arith ops.
  // The map itself carries the divisibility, e.g. `()[s0] -> (s0 * 64)`.
  if (auto apply = dyn_cast<affine::AffineApplyOp>(def)) {
    AffineMap map = apply.getAffineMap();
    if (map.getNumResults() != 1)
      return kDivisibilityUnknown;
    int64_t divisor = map.getResult(0).getLargestKnownDivisor();
    return divisor > 0 ? divisor : kDivisibilityUnknown;
  }

  if (isa<arith::MulIOp>(def)) {
    int64_t lhs = getKnownDivisibility(def->getOperand(0), depth + 1);
    int64_t rhs = getKnownDivisibility(def->getOperand(1), depth + 1);
    if (lhs == kDivisibilityAny || rhs == kDivisibilityAny)
      return kDivisibilityAny;
    int64_t product;
    if (!llvm::MulOverflow(lhs, rhs, product))
      return product;
    // Sound but weaker than the product.
    return std::gcd(lhs, rhs);
  }

  return kDivisibilityUnknown;
}

static int64_t getKnownDivisibilityOfr(OpFoldResult ofr) {
  if (auto attr = dyn_cast<Attribute>(ofr)) {
    auto intAttr = dyn_cast<IntegerAttr>(attr);
    return intAttr ? absDivisibility(intAttr.getInt()) : kDivisibilityUnknown;
  }
  return getKnownDivisibility(cast<Value>(ofr));
}

/// Known divisibility, in elements, of the start offset of `memrefVal`
/// relative to its underlying allocation. `std::nullopt` means the base is not
/// an allocation this pass can reason about, in which case no alignment can be
/// assumed.
static std::optional<int64_t> getStartOffsetDivisibility(Value memrefVal,
                                                         int depth = 0) {
  if (depth > kMaxRecursionDepth)
    return std::nullopt;

  Operation *def = memrefVal.getDefiningOp();
  if (!def)
    return std::nullopt;

  // A fresh allocation starts at offset 0 and is 32-byte aligned by memory
  // planning.
  if (utils::isAllocLikeOp(def))
    return kDivisibilityAny;

  if (auto subview = dyn_cast<memref::SubViewOp>(def)) {
    auto base = getStartOffsetDivisibility(subview.getSource(), depth + 1);
    if (!base)
      return std::nullopt;

    auto srcType = cast<MemRefType>(subview.getSource().getType());
    SmallVector<int64_t> srcStrides;
    int64_t srcOffset;
    if (failed(
            utils::getStridesAndOffsetCompat(srcType, srcStrides, srcOffset)))
      return std::nullopt;

    int64_t div = *base;
    for (auto [ofr, stride] :
         llvm::zip_equal(subview.getMixedOffsets(), srcStrides)) {
      int64_t offDiv = getKnownDivisibilityOfr(ofr);
      int64_t strideDiv = ShapedType::isDynamic(stride)
                              ? kDivisibilityUnknown
                              : absDivisibility(stride);
      // A dimension whose contribution is known to be zero does not move the
      // start address.
      if (offDiv == kDivisibilityAny || strideDiv == kDivisibilityAny)
        continue;
      int64_t contribution;
      if (llvm::MulOverflow(offDiv, strideDiv, contribution))
        contribution = std::gcd(offDiv, strideDiv);
      div = std::gcd(div, contribution);
    }
    return div;
  }

  // These only re-describe the buffer and keep the start address, so the
  // divisibility carries over unchanged. FlattenOps inserts a collapse_shape
  // on every memref operand of a store, so this is the common case.
  if (isa<memref::CastOp, memref::CollapseShapeOp, memref::ExpandShapeOp,
          memref::MemorySpaceCastOp>(def))
    return getStartOffsetDivisibility(def->getOperand(0), depth + 1);

  // A view re-types an allocation at a byte offset. Only a zero shift keeps
  // the allocation's start; that is what the buffer-size passes emit, and
  // anything else is left to the conservative path rather than converted from
  // bytes to elements here.
  if (auto view = dyn_cast<memref::ViewOp>(def)) {
    if (!matchPattern(view.getByteShift(), m_Zero()))
      return std::nullopt;
    return getStartOffsetDivisibility(view.getSource(), depth + 1);
  }

  // reinterpret_cast and extract_strided_metadata reset descriptor metadata,
  // so an offset relative to the allocation cannot be recovered. Matches the
  // rejection list in utils::traceStaticMemRefAccess.
  return std::nullopt;
}

/// Whether the UB start address of `src` is provably 32-byte aligned.
static bool isStartProvablyUBAligned(Value src) {
  auto srcType = dyn_cast<MemRefType>(src.getType());
  if (!srcType)
    return false;

  Type elemType = srcType.getElementType();
  // i1 has no settled in-memory element width here; leave those stores alone
  // rather than guess.
  if (elemType.isInteger(1))
    return true;
  if (!elemType.isIntOrFloat())
    return false;
  // A fully static offset is already answered by the helper memory planning
  // uses, so defer to it and keep both judgements on the same footing.
  if (auto access = utils::traceStaticMemRefAccess(src))
    return access->second % utils::kUBAlignSizeInBits == 0;

  int64_t elemBits = elemType.getIntOrFloatBitWidth();

  auto div = getStartOffsetDivisibility(src);
  if (!div)
    return false;
  if (*div == kDivisibilityAny)
    return true;
  return (*div * elemBits) % utils::kUBAlignSizeInBits == 0;
}

static bool isInSpace(Value v, hivm::AddressSpace space) {
  auto attr = GetBufferSpaceAttr(v);
  return attr.has_value() && attr->getAddressSpace() == space;
}

/// Walks up the view chain for a type that can back a temporary allocation
/// for `src`: a static shape, plus the same element type and rank so the copy
/// and the store both verify. Returns nothing when no such ancestor exists.
static std::optional<MemRefType> findStaticTemplateType(Value src) {
  auto srcType = cast<MemRefType>(src.getType());

  // A rank-reducing subview never matches its source's rank, so the walk below
  // would give up on it. The extents it keeps are static in the source, so read
  // them off the dimensions the subview did not drop.
  if (auto subview = src.getDefiningOp<memref::SubViewOp>()) {
    auto sourceType = cast<MemRefType>(subview.getSource().getType());
    if (sourceType.getRank() > srcType.getRank() &&
        sourceType.hasStaticShape() &&
        sourceType.getElementType() == srcType.getElementType()) {
      llvm::SmallBitVector dropped = subview.getDroppedDims();
      SmallVector<int64_t> shape;
      for (int64_t i = 0, e = sourceType.getRank(); i < e; ++i)
        if (!dropped.test(i))
          shape.push_back(sourceType.getDimSize(i));
      if (static_cast<int64_t>(shape.size()) == srcType.getRank())
        return MemRefType::get(shape, srcType.getElementType(),
                               MemRefLayoutAttrInterface{},
                               sourceType.getMemorySpace());
    }
  }

  Value current = src;
  for (int depth = 0; depth <= kMaxRecursionDepth; ++depth) {
    auto type = dyn_cast<MemRefType>(current.getType());
    if (!type)
      return std::nullopt;
    if (type.hasStaticShape() &&
        type.getElementType() == srcType.getElementType() &&
        type.getRank() == srcType.getRank())
      // Drop the layout. The temporary is a fresh compact buffer, and a
      // non-identity layout would oblige the allocation to carry symbol
      // operands for it, which it cannot. Being compact is also what lets
      // the template take its compact DMA path.
      return MemRefType::get(type.getShape(), type.getElementType(),
                             MemRefLayoutAttrInterface{},
                             type.getMemorySpace());
    auto view = current.getDefiningOp<ViewLikeOpInterface>();
    if (!view)
      return std::nullopt;
    current = view.getViewSource();
  }
  return std::nullopt;
}

/// Builds the aligned replacement for `src`.
///
/// Memory planning requires every allocation to have a static shape, so a
/// dynamically shaped source cannot simply be copied into an allocation of its
/// own shape. Instead the nearest statically shaped ancestor is cloned and a
/// zero-offset subview of the clone carries the dynamic extents. Offset zero is
/// what makes the result aligned; the row stride comes from the clone and is
/// therefore static as well.
static Value buildAlignedBuffer(OpBuilder &builder, Location loc, Value src) {
  auto srcType = cast<MemRefType>(src.getType());

  // A statically shaped source gets a compact allocation of exactly its shape,
  // which also lets the template take its compact DMA path.
  if (srcType.hasStaticShape())
    return utils::createTmpBufferOrTensorWithTargetType(builder, loc, src);

  // The allocation itself is not a usable template: the buffer-size passes
  // turn a dynamically shaped allocation into a byte array plus a view, so
  // tracing all the way down yields memref<Nxi8> and the copy would not
  // verify. Stop at the nearest ancestor whose type can back the temporary.
  auto rootType = findStaticTemplateType(src);
  if (!rootType)
    return nullptr;

  auto tmpRoot = builder.create<memref::AllocOp>(loc, *rootType);
  SmallVector<OpFoldResult> offsets(srcType.getRank(), builder.getIndexAttr(0));
  SmallVector<OpFoldResult> strides(srcType.getRank(), builder.getIndexAttr(1));
  SmallVector<OpFoldResult> sizes = memref::getMixedSizes(builder, loc, src);
  return builder.create<memref::SubViewOp>(loc, tmpRoot.getResult(), offsets,
                                           sizes, strides);
}

/// Points `storeOp` at an aligned copy of its source.
static LogicalResult materializeAlignedSource(hivm::StoreOp storeOp) {
  OpBuilder builder(storeOp);
  Location loc = storeOp.getLoc();
  Value src = storeOp.getSrc();

  Value tmp = buildAlignedBuffer(builder, loc, src);
  if (!tmp)
    return failure();
  builder.create<hivm::CopyOp>(loc, TypeRange{}, src, tmp);
  storeOp.getSrcMutable().assign(tmp);
  return success();
}

struct AlignAtomicStoreSrcPass
    : public mlir::impl::AlignAtomicStoreSrcBase<AlignAtomicStoreSrcPass> {
  using AlignAtomicStoreSrcBase::AlignAtomicStoreSrcBase;

  void runOnOperation() override;
};

void AlignAtomicStoreSrcPass::runOnOperation() {
  if (disable)
    return;

  auto funcOp = getOperation();
  if (hacc::utils::isHost(funcOp))
    return;

  SmallVector<hivm::StoreOp> worklist;
  funcOp.walk([&](hivm::StoreOp storeOp) {
    // `atomic = <none>` leaves the attribute present but means no atomic,
    // so test the interface rather than attribute presence.
    if (!storeOp.isAtomic())
      return;
    // Only buffer-semantics stores; this pass runs after bufferization.
    if (storeOp.getResultTensor())
      return;
    Value src = storeOp.getSrc();
    if (!isa<MemRefType>(src.getType()))
      return;
    if (!isInSpace(src, hivm::AddressSpace::UB) ||
        !isInSpace(storeOp.getDst(), hivm::AddressSpace::GM))
      return;
    if (isStartProvablyUBAligned(src))
      return;
    worklist.push_back(storeOp);
  });

  for (auto storeOp : worklist) {
    LLVM_DEBUG(llvm::dbgs()
               << "materializing aligned source for " << storeOp << "\n");
    // A source this pass cannot rewrite keeps the pre-existing behaviour
    // rather than failing the compilation.
    if (failed(materializeAlignedSource(storeOp)))
      LLVM_DEBUG(llvm::dbgs()
                 << "leaving atomic store with an unhandled source: " << storeOp
                 << "\n");
  }
}

} // namespace

std::unique_ptr<Pass> mlir::hivm::createAlignAtomicStoreSrcPass() {
  return std::make_unique<AlignAtomicStoreSrcPass>();
}
