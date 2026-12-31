//===- Utils.h - Utilities to support the HIVM dialect -----------*- C++-*-===//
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

#ifndef MLIR_DIALECT_HIVM_UTILS_UTILS_H
#define MLIR_DIALECT_HIVM_UTILS_UTILS_H

#include "bishengir/Dialect/Annotation/IR/Annotation.h"
#include "bishengir/Dialect/HIVM/IR/HIVM.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Dialect/Transform/Interfaces/TransformInterfaces.h"
#include "mlir/IR/Operation.h"
#include "mlir/IR/Value.h"
#include "mlir/Interfaces/LoopLikeInterface.h"
#include "mlir/Support/LLVM.h"

#include "llvm/ADT/SmallVector.h"

#include <array>
#include <cassert>
#include <cstdint>
#include <optional>
#include <queue>
#include <set>
#include <string>
#include <type_traits>

namespace mlir {
namespace utils {
// Value comparator for std::map
inline bool isLessValue(const Value &a, const Value &b) {
  return a.getImpl() < b.getImpl();
}

struct ValueComparator {
  bool operator()(const Value &a, const Value &b) const {
    return isLessValue(a, b);
  }
};
} // namespace utils

namespace hivm {

/// Set only on the failed function when local planning exhausts its retries.
inline constexpr llvm::StringLiteral kPreloadV2OverflowAttr =
    "hivm.preload_v2_overflow";

/// Legacy CV marks its pipelined loops with both attributes, V2 only one.
bool hasPreloadV2Loop(func::FuncOp funcOp);

bool shouldEnableChannelSplit(Type dstType);
bool shouldEnableChannelMerge(Type dstType);

/// Whether a DMA op should use the hardware pre-allocation control bit.
/// An explicit per-op `no_pre_alloc` overrides `pre_alloc`, matching the
/// priority implemented by the hivm-mark-pre-allocation pass.
inline bool isPreAllocationEnabled(Operation *op) {
  return op->hasAttr("pre_alloc") && !op->hasAttr("no_pre_alloc");
}

/// Whether folding `op` (a convert_layout whose source is a fractal tensor)
/// into `fixpipeOp` should request the inline f32 channel re-tiling
/// (channel_split). The re-tiling is only correct when the source fractal is
/// the hardware-native narrow-channel view, i.e. its channel width
/// (fractalSizes.back()) equals the per-channel element count of the element
/// type; a full/packed source view must be copied verbatim.
bool needChannelSplit(ConvertLayoutOp op, FixpipeOp fixpipeOp);

/// Plan memory strategy for storage entry reorder.
enum class PlanMemoryStrategy {
  DEFAULT,       // keep original storage entry order without sorting
  LARGEST_FIRST, // sort by const bits descending, allocate larger buffer first
};

/// PlanMemory UB-to-UB copy bank conflict avoidance mode.
enum class PlanMemoryUBCopyBankMode {
  OFF,     // Disable bank conflict avoidance.
  PREFER,  // Avoid bank conflicts when possible.
  REQUIRE, // Require bank constraints visible during planning.
};

// TODO : put it into platform info
#define MASTK_MODE_CTROL_BIT 56

static constexpr llvm::StringLiteral kMappingAttrName = "mapping";
static constexpr llvm::StringLiteral kMapForToForallAttrName =
    "map_for_to_forall";
constexpr llvm::StringLiteral kTileCubeVectorLoopAttrName =
    "hivm.tile_cube_vector_loop";
constexpr llvm::StringLiteral kTilingDimAttrName = "hivm.tiling_dim";
// Marks the serial loop created by SIMTVFSubTiling so generic HIVM tiling
// helpers can treat it like other tiling loops.
constexpr llvm::StringLiteral kSimtVFTileLoopAttrName =
    "hivm.simt_vf_tile_loop";

// Attribute names used by the hivm-mark-disable-load pass and consumed by the
// MemRef-to-LLVM lowering and GM-to-UB templates to emit non-cached
// (ld_dev) scalar load instructions.
static constexpr llvm::StringLiteral kDisableDCacheAttr = "disableDCache";
static constexpr llvm::StringLiteral kMarkDCacheVisitedAttr =
    "markDCacheInvalidatePatternVisited";
// When set on hivm.hir.copy, membase (A3) lowering calls the scalar UB→UB copy
// templates (`copy_ubuf_to_ubuf_{1,2,3}d_*_by_scalar`) instead of the default
// vector copy.
inline constexpr llvm::StringLiteral kUnalignedScalarCopyAttr =
    "unaligned_scalar_copy";
/// Store whose alignment copy can be guarded after stride alignment.
inline constexpr llvm::StringLiteral kPendingStoreAlignmentAttr =
    "hivm.pending_store_alignment";

static constexpr llvm::StringLiteral kHIVMDataLayoutAttrName =
    "hivm_data_layout";

static constexpr llvm::StringLiteral kLogicalBlockNumAttr = "logical_block_num";

static constexpr llvm::StringLiteral kTilingDimMappingAttrName =
    "tiling_dim_mapping";

static constexpr llvm::StringLiteral kMayImplicitTransposeWithLastAxis =
    "MayImplicitTransposeWithLastAxis";

// Marks the iteration-counter alloca created by NormalizeMatmul::initCounter so
// downstream passes (e.g. CVPipelining) can recognize it.
static constexpr llvm::StringLiteral kNormalizeMatmulCounterAttr =
    "normalize_matmul_counter";

constexpr StringLiteral kNormalizedInL0C = "normalized_in_L0C";

// The amount of data processed by the VBITSORT instruction in one repeat.
constexpr int VBITSORT_NUM_PER_REPEAT = 32;

// CTRL[48] is for saturation control of FP8/Hif8/FP16/BF16 computation in
// CUBE/FIXPIPE/VECTOR/SCALAR /AIPP/WAIPP.
static constexpr unsigned int SaturationControlBit = 48;
static constexpr unsigned int MaskControlBit = 56;

// CTRL[60] is the control bit to override saturation behavior for Vector Thread
// Extension Instructions SIMD.VCVTFI, SIMD.VCVTII, SIMD.VCVTFF and SIMT.F2F.
static constexpr unsigned int OverrideSaturationBit = 60;

const std::string Ascend910BCubeTriple = "ascend_910b_cube-unknown-cce-unknown";
const std::string Ascend910BDataLayout =
    "e-i1:8:32-i8:8:32-i16:16:32-i64:64-f16:16:32-v16:16-v32:32-n64-S64";

const std::set<hivm::AddressSpace> LocalBufferSpace{
    hivm::AddressSpace::UB,      hivm::AddressSpace::L1,
    hivm::AddressSpace::L0A,     hivm::AddressSpace::L0B,
    hivm::AddressSpace::L0C,     hivm::AddressSpace::SSBUF,
    hivm::AddressSpace::BiasBUF,
};

const std::map<TFuncCoreType, TCoreType> kTFuncCoreType2TCoreType = {
    {TFuncCoreType::AIC, TCoreType::CUBE},
    {TFuncCoreType::AIV, TCoreType::VECTOR},
    {TFuncCoreType::MIX, TCoreType::CUBE_OR_VECTOR},
    {TFuncCoreType::AIC_OR_AIV, TCoreType::CUBE_OR_VECTOR},
};

const std::map<std::string, int> membarType = {
    {"VV_ALL", 0},  {"VST_VLD", 1}, {"VLD_VST", 2}, {"VST_VST", 3},
    {"VS_ALL", 4},  {"VST_LD", 5},  {"VLD_ST", 6},  {"VST_ST", 7},
    {"SV_ALL", 8},  {"ST_VLD", 9},  {"LD_VST", 10}, {"ST_VST", 11},
    {"SS_ALL", 12}, {"ST_LD", 13},  {"LD_ST", 14},  {"ST_ST", 15},
};

bool isRemainInL0c(OpOperand &use);

bool isResultInL0C(OpResult result);

bool isResultRemainInL0C(OpResult result);

/// Set the input type's memory scope to the input HIVM Address Space.
void setBaseMemRefTypeScope(Value val, AddressSpaceAttr targetMemScope);

/// Set the input type's memory scope to the input HIVM Address Space.
void modifyBaseMemRefTypeScope(Value val, AddressSpaceAttr targetMemScope);

// New helper function to get the updated BaseMemRefType
BaseMemRefType getBaseMemRefTypeWithNewScope(BaseMemRefType type,
                                             AddressSpaceAttr targetMemScope);

// New helper function to get the updated BaseMemRefType
BaseMemRefType getBaseMemRefTypeWithNewScope(BaseMemRefType type,
                                             unsigned targetMemScope);

/// Get the root MemRef AllocOp for the input operand, return failure if there
/// is unsupported Ops on the search path or if the defining op is not a MemRef
/// AllocOp.
FailureOr<memref::AllocOp> getMemRefAlloc(Value operand);
SmallVector<Value> getMemRefAllocs(Value operand);

SmallVector<Value>
getValueListFromMixedTypeLists(SmallVector<Value> dynamicValues,
                               ArrayRef<int64_t> staticValues, Location loc,
                               OpBuilder &builder);

// Get value's shape as operands.
FailureOr<SmallVector<Value>> getValueFromShape(Value currentValue,
                                                OpBuilder &builder);

bool IsAscend910B(Attribute triple);

/// Returns the result of MLIR's alignUp operation on constants. The RHS is
/// expected to be non-zero.
uint64_t AlignUp(uint64_t lhs, uint64_t rhs);

/// Obtain the current number of supported pipe flow types.
constexpr unsigned int getPipeNum() {
  return static_cast<unsigned int>(hivm::PIPE::PIPE_NUM);
}

/// Determine value as buffer type.
std::optional<AddressSpaceAttr> GetBufferSpaceAttr(Value operand);

/// Get operation all touch buffer.
SmallVector<Value> getOpTouchBuffer(Operation *op);

/// Determine whether there is a Local Buffer in the current operation.
bool isOpTouchLocalBuffer(Operation *op);

bool isOpTouchSsbufferOnly(Operation *op);

/// Classify local buffer spaces. Target-specific allocation support is checked
/// by memory planning, not by this predicate.
bool isLocalBuffer(std::optional<AddressSpaceAttr> memorySpaceAttr);

/// Determine whether there is in ssbuffer.
bool isSsbuffer(std::optional<AddressSpaceAttr> memorySpaceAttr);

/// Determine whether there is a global Buffer in the current operation.
bool isOpTouchGlobalBuffer(Operation *op);

/// Utilities for Map Forall To HIVMBlocks pass and transform op
struct ForallRewriteResult {
  Value mappingId;
};

/// Eliminates scf.forall ops, move their bodies to their current location, and
/// replace uses of the index variable with delinearized hivm blk idx, via
/// affine.delinearize_index.
///
/// Requires forallOp to be the top level forall of a nest, and all forall's be
/// normalized. Dynamic upper bounds are ok.
DiagnosedSilenceableFailure mapForallToBlocksImpl(
    RewriterBase &rewriter, scf::ForallOp forallOp, ForallRewriteResult &result,
    std::optional<transform::TransformOpInterface> transformOp = std::nullopt);

/// Move a producer-scope dest / src tensor or leftover-memref cluster into
/// the unique later VECTOR consumer, including MTE2 load through a subview.
/// Callers must first allow the parent function via `--bypass-shape-registry`
/// or (`--enable-preload`, non-zero `--set-workspace-multibuffer`, and
/// `isLoopShapeRegistered`); the pass filters before calling the impl.
LogicalResult sinkReturnedTensorsToConsumer(scf::ForOp forOp);

/// Append one loop-carried value per entry of `inits`, each initialized to that
/// value and yielded straight back, and return the index of the first appended
/// iter-arg. Callers rewrite a new yield operand once they know what their copy
/// has to advance to.
///
/// This gives a second reader of a loop-carried scalar a copy of its own, so
/// that readers which no longer run in the same iteration stop sharing one
/// iter-arg. Both CV-Pipelining (for the scalars a lazy load reads) and
/// preload repositioning (for a cross-stage sink) privatize that way.
///
/// `loop` is replaced in place. Its body block is moved rather than cloned, so
/// `Operation *` collected from the old body stay valid across the call.
FailureOr<unsigned> appendPassThroughIterArgs(scf::ForOp &loop,
                                              ValueRange inits);

/// Remove attr from markOp, and remove markOp if no attr left.
void removeMarkOpAttr(annotation::MarkOp markOp, ::llvm::StringLiteral attrName,
                      bool removeOp = true);

// Remove attr from markOp, but use rewriter
void removeMarkOpAttr(annotation::MarkOp markOp, StringRef attrName,
                      RewriterBase &rewriter, bool removeOp = true);

/// Remove a dynamic key/value annotation from markOp (and erase mark if empty).
void removeMarkOpDynamicAttr(annotation::MarkOp markOp, StringRef attrName,
                             PatternRewriter &rewriter);

// Check whether current for loop is subblock binded.
bool isSubBlockBindedFor(scf::ForOp op);

// Find containing HIVM tiling loop of current op.
FailureOr<scf::ForOp> findContainingTilingLoop(Operation *op);

// Find containing subblock loop of current op.
FailureOr<scf::ForOp> findContainingSubblockLoop(Operation *op);

/// Get parent loop of val.
/// If val is yielded by the parent loop, need to get parent of parent loop.
LoopLikeOpInterface getParentLoop(Value val);

/// Attribute the front end tags a compute/vector block guard with.
inline constexpr llvm::StringLiteral kSsbufferIfAttr = "ssbuffer.if";

/// Attribute carrying the record id on the mark the sync pass leaves on a
/// multi-buffered cast: the uses of that cast in the marked block and its
/// sub-blocks follow the counter with that id. The counter itself sits in
/// whichever block holds it, not necessarily the marked one.
inline constexpr llvm::StringLiteral kMultiBufferIdAttr = "hivm.multibuffer_id";

/// Attribute listing on a counter op the record ids assigned to it.
inline constexpr llvm::StringLiteral kMultiBufferIdsAttr =
    "hivm.multibuffer_ids";

/// The innermost block of \p candidates that is \p block or encloses it, or
/// null when none does.
Block *findInnermostEnclosingBlock(ArrayRef<Block *> candidates, Block *block);

// Get tied loop block argument for opoperand
BlockArgument getTiedBlockArgument(LoopLikeOpInterface loopOp,
                                   OpOperand &operand);

/// Flatten ptrCastOp's parent and ancestor loops into one dimension and then
/// modulo modular.
/// In the position of ptrCastOp, affineApply and indexCastOp would be
/// created.
///
/// \return Index value of affineApply
Value createNestedIndexModular(OpBuilder &builder, Operation *op,
                               int modular = 2);

Value createNestedIndexModular(OpBuilder &builder, LoopLikeOpInterface loopOp,
                               int modular = 2);

Value createNestedIndexForOp(OpBuilder &builder, Operation *operation);

/// Create nested loops by choosing `loopDims` of `target`.
/// For example:
///  `target` = memref<Ax16xBxf32>
///  `loopDims` = {0, 1}
/// The generated loops are:
///   scf.for 0 ... A
///     scf.for 0 ... 16
/// The optional `lowBound` can be used to specify the lower bound.
/// The optional `forInitArgs` can be used to specify the iter arg's initial
/// value.
/// For example:
///   scf.for lowBound ... A iter_arg(%iter1 = forInitArgs[0])
///     scf.for lowBound ... 16 iter_arg(%iter2 = forInitArgs[1])
template <typename Func>
std::vector<scf::ForOp> createNestedLoops(
    OpBuilder &rewriter, Location loc, Value target, std::set<int> loopDims,
    Func buildLoopBody, int lowBound = 0,
    std::optional<SmallVector<Value>> forInitArgs = std::nullopt) {
  std::vector<scf::ForOp> nestedFor;
  llvm::SmallVector<Value> indexes;
  if (forInitArgs.has_value())
    assert(loopDims.size() == 1 &&
           "Only support non-nested loop to use iterator arg");

  auto index = [&rewriter, &loc](int i) {
    return rewriter.create<arith::ConstantIndexOp>(loc, i);
  };
  ShapedType dstType = dyn_cast<ShapedType>(target.getType());
  assert(dstType != nullptr);
  for (int dim = 0; dim < dstType.getRank(); dim++) {
    if (!loopDims.count(dim))
      continue;
    Value upperBound;
    if (dstType.isDynamicDim(dim)) {
      upperBound = rewriter.create<memref::DimOp>(loc, target, dim);
    } else {
      upperBound = index(dstType.getDimSize(dim));
    }
    scf::ForOp forOp =
        forInitArgs.has_value()
            ? rewriter.create<scf::ForOp>(loc, index(lowBound), upperBound,
                                          index(1), forInitArgs.value())
            : rewriter.create<scf::ForOp>(loc, index(lowBound), upperBound,
                                          index(1));
    nestedFor.push_back(forOp);
    indexes.push_back(forOp.getInductionVar());
    rewriter.setInsertionPointToStart(forOp.getBody());
  }
  if constexpr (std::is_invocable_v<Func, SmallVector<Value>>)
    buildLoopBody(indexes);
  else
    buildLoopBody(indexes, nestedFor[0].getRegionIterArgs());

  return nestedFor;
}

// Util func `traceForPotentialMatrixC` aims to judge whether current operand
// value of store-related operation could come from matmul result MatrixC.
//
// And it should be used with fixpipe optimization.
FailureOr<SmallVector<Operation *>> traceForPotentialMatrixC(Value v,
                                                             Block *storeBlock);

bool isMixModule(ModuleOp mod);

bool isAICModule(ModuleOp mod);

bool isAIVModule(ModuleOp mod);

/// Trace a value through `scf.for` iter_args / subview / extract_slice back to
/// a function or block argument, if possible.
std::optional<BlockArgument> traceValueToBlockArgument(Value value);

/// For a VF (`vector_function`) call, recover the call-operand indices that
/// correspond to `vector.transfer_write` destinations in the callee.
///
/// TODO: current VF has only one return value; later VF will move after
/// SplitMixKernel and this helper can be removed.
SmallVector<unsigned> traceVFWriteOpArgIds(func::CallOp callOp);

/// Getter setter of the hivm.module_core_type attribute.
TModuleCoreTypeAttr getModuleCoreTypeAttr(ModuleOp mod);
void setModuleCoreTypeAttr(ModuleOp mod, TModuleCoreType coreType);
void removeModuleCoreTypeAttr(ModuleOp mod);

/// Getter setter of the hivm.core_ratio attribute.
/// The getter returns null when the func declares no ratio
TCoreRatioAttr getCoreRatioAttr(func::FuncOp func);
LogicalResult setCoreRatioAttr(func::FuncOp func, int32_t cube, int32_t vector);

struct CoreRatio {
  int32_t cube;
  int32_t vector;

  constexpr bool operator==(const CoreRatio &rhs) const {
    return rhs.cube == cube && rhs.vector == vector;
  }

  static constexpr auto getValidRatios() {
    return std::array{CoreRatio{0, 1}, CoreRatio{1, 0}, CoreRatio{1, 1},
                      CoreRatio{1, 2}};
  }

  static bool isValid(CoreRatio ratio) {
    return llvm::is_contained(getValidRatios(), ratio);
  }

  /// "0:1, 1:0, 1:1, 1:2", for diagnostics.
  static std::string getValidRatiosStr();

  /// The declared hivm.core_ratio, or the target's default when none is
  /// declared. Fails for a target that has no stated default.
  static FailureOr<CoreRatio> getEffective(func::FuncOp func);
};

/// Get user op of the 'op'
/// Constraints: Skip tensor::CollapseShapeOp/ExpandShapeOp
/// Constraints: Skip memref::CollapseShapeOp/ExpandShapeOp
/// Constraints: Skip memref::SubViewOp/ViewOp/ReinterpretCastOp
#ifndef __LLVM_MAJOR_VERSION_22_COMPATIBLE__
/// Constraints: Skip bufferization::ToMemrefOp
#else
/// Constraints: Skip bufferization::ToBufferOp
#endif
void getOpUsers(Operation *op, SmallVector<Operation *, 8> &userOps);

/// Get dynamic values of the tensor.
SmallVector<Value> getTensorDynamicValues(OpBuilder &builder, Location loc,
                                          Value src);

// Create local workspace of current block (static shape only).
Value createAllocLocalWorkSpace(OpBuilder &builder, Location loc,
                                ArrayRef<int64_t> shape, Type elementType);

Value createAllocLocalWorkSpace(OpBuilder &builder, Location loc,
                                SmallVector<int64_t> targetShape,
                                SmallVector<Value> dynamicSizes,
                                Type elementType);

// Create local workspace and to_tensor ops (static shape only).
Value getLocalWorkSpaceTensor(PatternRewriter &rewriter, Location loc,
                              ArrayRef<int64_t> targetShapes, Type elementType);

// Create local workspace and to_tensor ops. The buffer_size_in_byte mark for
// the dynamic tensor case is produced later by hivm-infer-buffer-size.
Value getLocalWorkSpaceTensor(PatternRewriter &rewriter, Location loc,
                              ArrayRef<int64_t> targetShape,
                              ArrayRef<Value> dynamicShape, Type elementType);

// Create local lock var
hivm::CreateSyncBlockLockOp createSyncBlockLockVar(OpBuilder &builder,
                                                   Location loc);

hivm::SyncBlockLockOp
createSyncBlockLock(OpBuilder &builder, Location loc, Value lockVar,
                    hivm::SyncBlockLockOrdering ordering =
                        hivm::SyncBlockLockOrdering::Ordered);

hivm::SyncBlockUnlockOp
createSyncBlockUnlock(OpBuilder &builder, Location loc, Value lockVar,
                      hivm::SyncBlockLockOrdering ordering =
                          hivm::SyncBlockLockOrdering::Ordered);

/// Resolve ordering on a lock/unlock/free (or create) op.
/// Recognizes native `$ordering` and legacy unit attr
/// `hivm.sync_block_lock_unordered`.
hivm::SyncBlockLockOrdering getSyncBlockLockOpOrdering(Operation *op);

// Resolve sync block lock ordering from lock/unlock/free users of lock memref,
// falling back to a legacy unordered marker on create_sync_block_lock.
hivm::SyncBlockLockOrdering getSyncBlockLockOrdering(Value lockVar);

/// get Operation alias pair.
std::vector<std::pair<Value, Value>> getOperationAliasInfo(Operation *op);

/// Get buffer static size.
std::optional<int64_t> GetBufferBitSize(Value buffer);

// get is operation aligned according to the broadcast/reduce dim and rank
AlignKind isBrcOpAligned(VBrcOp vbrcOp, int dim, int rank);

// set bind sub block attr
void setSubBlockMapping(RewriterBase &rewriter, Operation *loop);

/// find vector ops between store and targetOp
template <typename OpType>
LogicalResult traceHIVMOpUntil(RewriterBase &rewriter, Operation *op,
                               SmallVector<Operation *> &tracedOps) {
  std::queue<Operation *> q;
  q.push(op);
  auto parentOp = op->getParentOp();

  while (!q.empty()) {
    Operation *curOp = q.front();
    q.pop();

    if (parentOp != curOp->getParentOp())
      return failure();

    if (isa<OpType>(curOp)) {
      assert(tracedOps.size() >= 1 && "there should be vector ops");
      tracedOps.push_back(curOp);
      return success();
    }

    for (const Value &src : curOp->getOperands()) {
      Operation *defOp = src.getDefiningOp();
      if (defOp != nullptr)
        q.push(defOp);
    }

    if (curOp->getDialect()->getNamespace() ==
        HIVMDialect::getDialectNamespace()) {
      tracedOps.push_back(curOp);
    }
  }

  return failure();
}

// TODO: move to platform info
uint32_t getHWAlignBytes(Attribute spaceAttr);
std::optional<uint32_t> getHWAlignBytes(Type t);

namespace util {
enum class BitWidth : uint32_t {
  B1 = 1,
  B4 = 4,
  B8 = 8,
  B16 = 16,
  B32 = 32,
  B64 = 64,
};

/// Task type encoded as a two-digit decimal number:
/// - Tens digit: which kernel(s) are used
///   - 1 -> pure vector kernel
///   - 2 -> pure cube kernel
///   - 3 -> MIX with a cube (KERNEL_TYPE_MIX_AIC_*)
///   - 4 -> MIX with no cube (KERNEL_TYPE_MIX_AIV_*)
/// - Units digit: the vector side of the cube:vector ratio
///
/// Example: 31 -> MIX, cube:vector = 1:1.
enum TaskType : int8_t {
  /// 1x - pure vector kernel
  VectorOnly = 10,

  /// 2x - pure cube kernel
  CubeOnly = 20,

  /// 3x - MIX, cube:vector = 1:0
  CubeVectorMix_1_0 = 30,

  /// 3x - MIX, cube:vector = 1:1
  CubeVectorMix_1_1 = 31,

  /// 3x - MIX, cube:vector = 1:2, the default
  CubeVectorMix_1_2 = 32,

  /// 4x - MIX, cube:vector = 0:1
  CubeVectorMix_0_1 = 41,

  /// Unknown module type (kept as 0 to preserve original behaviour)
  Unknown = 0
};

constexpr static unsigned int BLOCK_NUM_PER_VL = 8;
constexpr static unsigned int VL = 256;
constexpr static unsigned int BL = VL / 8;
const static int vectorBlockSizeBit = 256;
const static int srcNumPerRepeatOfVBRCBIntrin = 8;

constexpr static unsigned int INTR_BYTES_PER_BLOCK = 32;
constexpr static unsigned int INTR_BYTES_PER_REPEAT = 256;
constexpr static unsigned int VNCHWCONV_INTR_BYTES_PER_REPEAT = 512;

constexpr static unsigned BITS_PER_BYTE = 8;
constexpr static unsigned VL_BITS = VL * BITS_PER_BYTE;
constexpr static unsigned PREDICATE_BITS = 256;
constexpr static unsigned INTRA_BLOCK_FLAG_ID_OFFSET = 16;

constexpr static unsigned VL_B32 = VL / 4;
constexpr static unsigned VL_B16 = VL / 2;
constexpr static unsigned VL_B8 = VL;

// Returns if the given source MemRef type is collapsible with the specified
// reassociation indices. This function works as a strict extension based
// on `memref::CollapseShapeOp::isGuaranteedCollapsible`, which has weak
// constraints on the strides of trailing one-size dimensions.
bool isGuaranteedCollapsibleStrictly(
    MemRefType srcType, ArrayRef<ReassociationIndices> reassociation);

bool isGuaranteedCollapsibleUnStrictly(
    MemRefType srcType, ArrayRef<ReassociationIndices> reassociation);

/// Return the MemRefTypes
SmallVector<MemRefType> getMemRefTypes(TypeRange types);

/// Judge if all MemRefTypes has same rank value
bool isAllSameRank(const SmallVectorImpl<MemRefType> &memrefTypes);

/// Refine the reassociations into largest possible continuous parts, ensuring
/// that all memrefTypes can be collapsed together.
SmallVector<ReassociationIndices> getContinuousReassociation(
    const SmallVectorImpl<MemRefType> &memrefTypes,
    const SmallVectorImpl<ReassociationIndices> &reassociations);

/// Refine the reassociations into continuous parts. Reshape dims (reduce /
/// broadcast) cannot be collapsed with non-reshape dims.
SmallVector<ReassociationIndices>
getContinuousReassociation(const SmallVectorImpl<MemRefType> &memrefTypes,
                           ArrayRef<int64_t> reshapeDims = {},
                           ArrayRef<int64_t> permutations = {});

inline int64_t ceilFactor(int64_t x, int64_t y) { return (x + y - 1) / y * y; }
inline int64_t ceilDiv(int64_t x, int64_t y) { return (x + y - 1) / y; }

bool isLastDimContiguous(Value operand);

/// Supports inplace layouts with static, nonnegative strides where:
/// - Each read stride in bits is at least the corresponding write stride.
/// - Offsets are equal unless allowOffsetDecrease permits a smaller write
/// offset.
/// - allowDynamicOffset permits both offsets to be dynamic; with
///   allowOffsetDecrease, only a dynamic strided read offset and zero write
///   offset are accepted.
/// The caller must ensure the copy traversal is safe for overlapping buffers.
bool haveCoveredInplaceLayout(Value read, Value write,
                              bool allowDynamicOffset = false,
                              bool allowOffsetDecrease = false);

/// Check if the operation is hivm::PointerCastOp with GM space
/// Used to check if it is lowered from triton::IntToPtrOp
bool isGMPointerCastOp(Operation *op);

bool isArgminOrArgmax(ReduceOperation op);

/// Return true if `op` (typically a func/VF) runs in SIMT vector-function mode.
bool isSIMTVF(Operation *op);

void validateMultiBufferAttr(mlir::DictionaryAttr attrDict);

/// Trims non-scalable one dimensions from `oldType` and returns the result
/// type.
VectorType trimNonScalableUnitDims(VectorType oldType);

/// check if a vector type is of Vector<dtype> or Vector<1x...xdtype>
bool isOneDimLikeVecType(VectorType vecType);

/// Emit the hivm.set_ctrl ops that program the atomic control bits for a write
/// of element type \p type with atomic kind \p kind. `AtomicKind::NONE`
/// disables the atomic type bits, which keeps a non-atomic write from
/// inheriting the bits of an enclosing atomic region.
void emitAtomicCtrlOps(OpBuilder &builder, Location loc, AtomicKind kind,
                       Type type);
} // namespace util
} // namespace hivm
} // namespace mlir

// TODO : move to platform file
const std::set<std::string> HWSupportedCast{
    "bfloat16_t_to_float_rintmode",   "bfloat16_t_to_int32_t_roundmode",
    "bfloat16_t_to_int32_t_ceilmode", "bfloat16_t_to_int32_t_floormode",
    "bfloat16_t_to_int32_t_rintmode", "bfloat16_t_to_int32_t_truncmode",
    "half_to_float_roundmode",        "half_to_float_floormode",
    "half_to_float_rintmode",         "half_to_int16_t_roundmode",
    "half_to_int16_t_ceilmode",       "half_to_int16_t_floormode",
    "half_to_int16_t_rintmode",       "half_to_int16_t_truncmode",
    "half_to_int32_t_roundmode",      "half_to_int32_t_ceilmode",
    "half_to_int32_t_floormode",      "half_to_int32_t_rintmode",
    "half_to_int32_t_truncmode",      "half_to_int4_t_roundmode",
    "half_to_int4_t_ceilmode",        "half_to_int4_t_floormode",
    "half_to_int4_t_rintmode",        "half_to_int4_t_truncmode",
    "half_to_int8_t_roundmode",       "half_to_int8_t_ceilmode",
    "half_to_int8_t_floormode",       "half_to_int8_t_rintmode",
    "half_to_int8_t_truncmode",       "half_to_uint8_t_roundmode",
    "half_to_uint8_t_ceilmode",       "half_to_uint8_t_floormode",
    "half_to_uint8_t_rintmode",       "half_to_uint8_t_truncmode",
    "float_to_bfloat16_t_roundmode",  "float_to_bfloat16_t_ceilmode",
    "float_to_bfloat16_t_floormode",  "float_to_bfloat16_t_rintmode",
    "float_to_bfloat16_t_truncmode",  "float_to_half_roundmode",
    "float_to_half_ceilmode",         "float_to_half_floormode",
    "float_to_half_oddmode",          "float_to_half_rintmode",
    "float_to_half_truncmode",        "float_to_float_roundmode",
    "float_to_float_ceilmode",        "float_to_float_floormode",
    "float_to_float_rintmode",        "float_to_float_truncmode",
    "float_to_int16_t_roundmode",     "float_to_int16_t_ceilmode",
    "float_to_int16_t_floormode",     "float_to_int16_t_rintmode",
    "float_to_int16_t_truncmode",     "float_to_int32_t_roundmode",
    "float_to_int32_t_ceilmode",      "float_to_int32_t_floormode",
    "float_to_int32_t_rintmode",      "float_to_int32_t_truncmode",
    "float_to_int64_t_roundmode",     "float_to_int64_t_ceilmode",
    "float_to_int64_t_floormode",     "float_to_int64_t_rintmode",
    "float_to_int64_t_truncmode",     "int16_t_to_half_roundmode",
    "int16_t_to_half_ceilmode",       "int16_t_to_half_floormode",
    "int16_t_to_half_rintmode",       "int16_t_to_half_truncmode",
    "int16_t_to_float_rintmode",      "int16_t_to_float_truncmode",
    "int32_t_to_float_roundmode",     "int32_t_to_float_ceilmode",
    "int32_t_to_float_floormode",     "int32_t_to_float_rintmode",
    "int32_t_to_float_truncmode",     "int32_t_to_int16_t_rintmode",
    "int32_t_to_int64_t_rintmode",    "int4_t_to_half_rintmode",
    "int64_t_to_float_roundmode",     "int64_t_to_float_ceilmode",
    "int64_t_to_float_floormode",     "int64_t_to_float_rintmode",
    "int64_t_to_float_truncmode",     "int64_t_to_int32_t_rintmode",
    "int8_t_to_half_rintmode",        "int8_t_to_half_truncmode",
    "uint8_t_to_half_rintmode",       "half_to_int32_t_rintmode",
    "half_to_float_truncmode",        "bfloat16_t_to_float_roundmode"};

#endif // MLIR_DIALECT_HIVM_UTILS_UTILS_H
