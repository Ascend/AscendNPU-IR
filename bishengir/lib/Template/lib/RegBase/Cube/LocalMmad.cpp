//===- LocalMmad.cpp ----------------------------------------------------===//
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

#if defined(__NPU_ARCH__) &&                                                   \
    (__NPU_ARCH__ == 3510 || __NPU_ARCH__ == 5102 || __NPU_ARCH__ == 9201)
#define CATLASS_ARCH_A5_ENABLED
#endif

#include "Synchronization/SyncUtils.h"
#include "ascendc_bisheng/ascendc_bisheng.hpp"
#include "catlass/catlass.hpp"
#include "catlass/detail/tag_to_layout.hpp"
#include "catlass/gemm/tile/copy_l1_to_bt_a5.hpp"
#include "catlass/gemm/tile/copy_l1_to_l0a_a5.hpp"
#include "catlass/gemm/tile/copy_l1_to_l0b_a5.hpp"
#include "catlass/gemm/tile/tile_mmad.hpp"
#include "tla/tensor.hpp"

namespace Catlass::Gemm {

template <bool Trans> struct TransToTag {};

template <> struct TransToTag<false> {
  using tag = layout::zN;
};

template <> struct TransToTag<true> {
  using tag = layout::nZ;
};

__aicore__ inline int32_t
getPingPongSignal(memref_t<int32_t, 0> *pingPongSignal) {
  // Only called when enableDoubleBuffer is true (see L1Mmad below), which
  // requires a non-null signal data pointer and a viable half-L0 tile size.
  int32_t &pingPongId = pingPongSignal->aligned[pingPongSignal->offset];
  // Normalize supplied state before flipping to keep the half id in range.
  pingPongId = 1 - (pingPongId != 0);
  return pingPongId;
}

template <class ElementA, class ElementB, class ElementBias, class ElementACC,
          bool TA, bool TB, bool HF32>
CATLASS_DEVICE void
L1Mmad(__cc__ ElementACC *l0C, __cbuf__ ElementA *l1A, __cbuf__ ElementB *l1B,
       __cbuf__ ElementBias *l1Bias, uint32_t l1M, uint32_t l1K, uint32_t l1N,
       uint32_t actualM, uint32_t actualK, uint32_t actualN,
       memref_t<int32_t, 0> *pingPongSignal, uint32_t l1AMTE2MTE1EventId,
       uint32_t l1AMTE1MTE2EventId, uint32_t l1BMTE2MTE1EventId,
       uint32_t l1BMTE1MTE2EventId, bool isL1FirstK, bool isL1LastK,
       UNIT_FLAG unit_flag_mode, bool hasBias, int64_t l1BOuterStride = 0) {
  if constexpr (HF32) {
    AscendCBisheng::SetHF32Mode(true);
    AscendCBisheng::SetHF32TransMode(true);
  }

  using ArchTag = Arch::AtlasA5;
  using LayoutTagL1A = typename TransToTag<TA>::tag;
  using LayoutTagL1B = typename TransToTag<TB>::tag;
  using LayoutTagL0A = layout::zN;
  using LayoutTagL0B = layout::nZ;

  using LayoutL1A = detail::TagToLayout_t<ElementA, LayoutTagL1A>;
  using LayoutL1B = detail::TagToLayout_t<ElementB, LayoutTagL1B>;
  using LayoutL0A = detail::TagToLayout_t<ElementA, LayoutTagL0A>;
  using LayoutL0B = detail::TagToLayout_t<ElementB, LayoutTagL0B>;
  using LayoutL0C = typename detail::LayoutL0C;

  // l0K is the slice copied into L0. L0A is always zN and L0B is always nZ,
  // so the footprint follows those alignments even when L1 is transposed.
  using L0AAlignHelper = Gemm::helper::L1AlignHelper<ElementA, LayoutTagL0A>;
  using L0BAlignHelper = Gemm::helper::L1AlignHelper<ElementB, LayoutTagL0B>;

  using TensorL1A =
      tla::Tensor<AscendCBisheng::LocalTensor<ElementA>, LayoutL1A,
                  tla::Coord<tla::_0, tla::_0>, AscendCBisheng::TPosition::A1>;
  using TensorL1B =
      tla::Tensor<AscendCBisheng::LocalTensor<ElementB>, LayoutL1B,
                  tla::Coord<tla::_0, tla::_0>, AscendCBisheng::TPosition::A1>;
  using TensorL0A =
      tla::Tensor<AscendCBisheng::LocalTensor<ElementA>, LayoutL0A,
                  tla::Coord<tla::_0, tla::_0>, AscendCBisheng::TPosition::A2>;
  using TensorL0B =
      tla::Tensor<AscendCBisheng::LocalTensor<ElementB>, LayoutL0B,
                  tla::Coord<tla::_0, tla::_0>, AscendCBisheng::TPosition::B2>;
  using TensorL0C =
      tla::Tensor<AscendCBisheng::LocalTensor<ElementACC>, LayoutL0C,
                  tla::Coord<tla::_0, tla::_0>, AscendCBisheng::TPosition::CO1>;
  using CopyL1ToL0A = Gemm::Tile::TileCopyTla<ArchTag, TensorL1A, TensorL0A>;
  using CopyL1ToL0B = Gemm::Tile::TileCopyTla<ArchTag, TensorL1B, TensorL0B>;
  using TileMmad = Gemm::Tile::TileMmadTla<ArchTag, ElementA, LayoutTagL1A>;

  TileMmad tileMmad;
  CopyL1ToL0A copyL1ToL0A;
  CopyL1ToL0B copyL1ToL0B;

  AscendCBisheng::LocalTensor<ElementA> l1ATensor{
      AscendCBisheng::TPosition::A1, (uint32_t) reinterpret_cast<int64_t>(l1A),
      l1M * l1K};
  AscendCBisheng::LocalTensor<ElementB> l1BTensor{
      AscendCBisheng::TPosition::A1, (uint32_t) reinterpret_cast<int64_t>(l1B),
      l1K * l1N};
  AscendCBisheng::LocalTensor<ElementA> l0ATensor{AscendCBisheng::TPosition::A2,
                                                  0, ArchTag::L0A_SIZE};
  AscendCBisheng::LocalTensor<ElementB> l0BTensor{AscendCBisheng::TPosition::B2,
                                                  0, ArchTag::L0B_SIZE};
  AscendCBisheng::LocalTensor<ElementACC> bTTensor{
      AscendCBisheng::TPosition::C2, 0, ArchTag::BIAS_SIZE};
  AscendCBisheng::LocalTensor<ElementACC> l0CTensor{
      AscendCBisheng::TPosition::CO1, (uint32_t) reinterpret_cast<int64_t>(l0C),
      l1M * l1N};

  auto layoutAInL1 = tla::MakeLayout<ElementA, LayoutTagL1A>(l1M, l1K);
  auto tensorL1A = tla::MakeTensor(l1ATensor, layoutAInL1, Arch::PositionL1{});
  auto layoutBInL1 = tla::MakeLayout<ElementB, LayoutTagL1B>(l1K, l1N);
  // A K-axis subview of a non-transposed zN B tile keeps the parent tile's
  // N-outer stride. The memref descriptor carries that stride.
  if constexpr (!TB) {
    if (l1BOuterStride > 0) {
      layoutBInL1.template stride<1, 1>() = l1BOuterStride;
    }
  }
  auto tensorL1B = tla::MakeTensor(l1BTensor, layoutBInL1, Arch::PositionL1{});
  auto layoutInL0C = tla::MakeLayoutL0C(actualM, actualN);
  auto tensorL0C = tla::MakeTensor(l0CTensor, layoutInL0C, Arch::PositionL0C{});

  constexpr uint32_t L0A_PINGPONG_BUF_SIZE = ArchTag::L0A_SIZE / 2;
  constexpr uint32_t L0B_PINGPONG_BUF_SIZE = ArchTag::L0B_SIZE / 2;
  constexpr uint32_t BT_PINGPONG_BUF_SIZE = ArchTag::BIAS_SIZE / 2;
  constexpr uint32_t L0A_ELE_NUM_PER_C0 = BYTE_PER_C0 / sizeof(ElementA);
  constexpr uint32_t L0B_ELE_NUM_PER_C0 = BYTE_PER_C0 / sizeof(ElementB);

  // Bias Table half selected with L0 ping-pong; guarded by the same M_MTE1
  // event.
  AscendCBisheng::LocalTensor<ElementACC> btTile = bTTensor;

  bool enableDoubleBuffer = true;
  if (pingPongSignal == nullptr || pingPongSignal->aligned == nullptr) {
    enableDoubleBuffer = false;
  }

  uint32_t l0K = 0;
  if (enableDoubleBuffer) {
    l0K = RoundDown<C0_NUM_PER_FRACTAL>(
        min(L0A_PINGPONG_BUF_SIZE / sizeof(ElementA) /
                RoundUp<L0AAlignHelper::M_ALIGNED>(actualM) /
                L0A_ELE_NUM_PER_C0 * L0A_ELE_NUM_PER_C0,
            L0B_PINGPONG_BUF_SIZE / sizeof(ElementB) /
                RoundUp<L0BAlignHelper::N_ALIGNED>(actualN) /
                L0B_ELE_NUM_PER_C0 * L0B_ELE_NUM_PER_C0));
  }
  if (l0K == 0) {
    enableDoubleBuffer = false;
    l0K = RoundDown<C0_NUM_PER_FRACTAL>(
        min(2 * L0A_PINGPONG_BUF_SIZE / sizeof(ElementA) /
                RoundUp<L0AAlignHelper::M_ALIGNED>(actualM) /
                L0A_ELE_NUM_PER_C0 * L0A_ELE_NUM_PER_C0,
            2 * L0B_PINGPONG_BUF_SIZE / sizeof(ElementB) /
                RoundUp<L0BAlignHelper::N_ALIGNED>(actualN) /
                L0B_ELE_NUM_PER_C0 * L0B_ELE_NUM_PER_C0));
  }
  if (l0K == 0) {
    trap();
  }

  // Reserve the other half; each iteration waits on event 0.
  if (!enableDoubleBuffer) {
    AscendCBisheng::WaitFlag<AscendCBisheng::HardEvent::M_MTE1>(EVENT_ID1);
  }

  uint32_t kL0Loop = CeilDiv(actualK, l0K);

  for (int kL0Idx = 0; kL0Idx < kL0Loop; kL0Idx++) {
    uint32_t kL0Actual =
        (kL0Idx < kL0Loop - 1) ? l0K : (actualK - kL0Idx * l0K);

    // Get ping/pong id (0 or 1)
    uint32_t pingPongId =
        enableDoubleBuffer ? getPingPongSignal(pingPongSignal) : 0;
    uint32_t l0EventId = !pingPongId ? EVENT_ID0 : EVENT_ID1;

    // Locate the current tile on L0A
    auto l0ATile =
        l0ATensor[pingPongId * L0A_PINGPONG_BUF_SIZE / sizeof(ElementA)];
    auto layoutAInL0 =
        tla::MakeLayout<ElementA, LayoutTagL0A>(actualM, kL0Actual);
    auto tensorL0A = tla::MakeTensor(l0ATile, layoutAInL0, Arch::PositionL0A{});
    // Locate the current tile of matrix A on L1
    auto tensorTileL1A = GetTile(tensorL1A, tla::MakeCoord(0, kL0Idx * l0K),
                                 tla::MakeShape(actualM, kL0Actual));

    // Wait for mmad finished
    AscendCBisheng::WaitFlag<AscendCBisheng::HardEvent::M_MTE1>(l0EventId);

    if (kL0Idx == 0 && l1AMTE2MTE1EventId != -1) {
      AscendCBisheng::WaitFlag<AscendCBisheng::HardEvent::MTE2_MTE1>(
          l1AMTE2MTE1EventId);
    }
    // Load current tile from L1 to L0A
    copyL1ToL0A(tensorL0A, tensorTileL1A);
    if (kL0Idx == kL0Loop - 1 && l1AMTE1MTE2EventId != -1) {
      AscendCBisheng::SetFlag<AscendCBisheng::HardEvent::MTE1_MTE2>(
          l1AMTE1MTE2EventId);
    }

    // Locate the current tile on L0B
    auto l0BTile =
        l0BTensor[pingPongId * L0B_PINGPONG_BUF_SIZE / sizeof(ElementB)];
    auto layoutBInL0 =
        tla::MakeLayout<ElementB, LayoutTagL0B>(kL0Actual, actualN);
    auto tensorL0B = tla::MakeTensor(l0BTile, layoutBInL0, Arch::PositionL0B{});
    // Locate the current tile of matrix B on L1
    auto tensorTileL1B = GetTile(tensorL1B, tla::MakeCoord(kL0Idx * l0K, 0),
                                 tla::MakeShape(kL0Actual, actualN));

    if (kL0Idx == 0 && l1BMTE2MTE1EventId != -1) {
      AscendCBisheng::WaitFlag<AscendCBisheng::HardEvent::MTE2_MTE1>(
          l1BMTE2MTE1EventId);
    }
    // Load current tile from L1 to L0B
    copyL1ToL0B(tensorL0B, tensorTileL1B);
    if (kL0Idx == kL0Loop - 1 && l1BMTE1MTE2EventId != -1) {
      AscendCBisheng::SetFlag<AscendCBisheng::HardEvent::MTE1_MTE2>(
          l1BMTE1MTE2EventId);
    }

    bool initC = isL1FirstK && (kL0Idx == 0);
    if constexpr (!std::is_void_v<ElementBias>) {
      if (hasBias && initC) {
        const uint64_t biasByteAddress = reinterpret_cast<uint64_t>(l1Bias);
        if (biasByteAddress % BYTE_PER_C0 != 0) {
          trap();
        }
        AscendCBisheng::LocalTensor<ElementBias> l1BiasTensor{
            AscendCBisheng::TPosition::A1,
            static_cast<uint32_t>(biasByteAddress), actualN};
        auto layoutBiasInL1 = tla::MakeLayout(actualN);
        auto tensorL1Bias =
            tla::MakeTensor(l1BiasTensor, layoutBiasInL1, Arch::PositionL1{});
        // Ping-pong Bias Table with L0; Wait/Set(l0EventId) already covers this
        // half.
        btTile =
            bTTensor[pingPongId * BT_PINGPONG_BUF_SIZE / sizeof(ElementACC)];
        auto layoutBiasInBT = tla::MakeLayout(actualN);
        auto tensorL0Bias =
            tla::MakeTensor(btTile, layoutBiasInBT, Arch::PositionBias{});
        using TensorL1Bias = tla::Tensor<
            AscendCBisheng::LocalTensor<ElementBias>,
            detail::TagToLayout_t<ElementBias, layout::VectorLayout>,
            tla::Coord<tla::_0>, AscendCBisheng::TPosition::A1>;
        using TensorL0Bias =
            tla::Tensor<AscendCBisheng::LocalTensor<ElementACC>,
                        detail::TagToLayout_t<ElementACC, layout::VectorLayout>,
                        tla::Coord<tla::_0>, AscendCBisheng::TPosition::C2>;
        using CopyL1ToBT =
            Gemm::Tile::TileCopyTla<ArchTag, TensorL1Bias, TensorL0Bias>;
        CopyL1ToBT copyL1ToBT;
        copyL1ToBT(tensorL0Bias, tensorL1Bias);
      }
    }

    // Notify to do mmad
    AscendCBisheng::SetFlag<AscendCBisheng::HardEvent::MTE1_M>(EVENT_ID0);
    AscendCBisheng::WaitFlag<AscendCBisheng::HardEvent::MTE1_M>(EVENT_ID0);

    // If the unit flag is enabled, the unit flag is set according to the
    // calculation progress
    UNIT_FLAG curUnitFlagMode = UNIT_FLAG::DISABLED;
    if (unit_flag_mode != UNIT_FLAG::DISABLED) {
      if (isL1LastK && (kL0Idx == kL0Loop - 1)) {
        curUnitFlagMode = unit_flag_mode;
      } else {
        curUnitFlagMode = UNIT_FLAG::ENABLED_WITHOUT_UPDATE;
      }
    }
    auto unitFlag = static_cast<uint8_t>(curUnitFlagMode);

    if (hasBias) {
      if (initC) {
        auto layoutBiasInBT = tla::MakeLayout(actualN);
        auto tensorL0Bias =
            tla::MakeTensor(btTile, layoutBiasInBT, Arch::PositionBias{});
        tileMmad(tensorL0C, tensorL0A, tensorL0B, tensorL0Bias, actualM,
                 actualN, kL0Actual, initC, unitFlag);
      } else {
        tileMmad(tensorL0C, tensorL0A, tensorL0B, actualM, actualN, kL0Actual,
                 initC, unitFlag);
      }
    } else {
      tileMmad(tensorL0C, tensorL0A, tensorL0B, actualM, actualN, kL0Actual,
               initC, unitFlag);
    }

    // Notify to move the next L0B tile
    AscendCBisheng::SetFlag<AscendCBisheng::HardEvent::M_MTE1>(l0EventId);
  }

  // Restore event 1 after the last full-L0 MMAD for subsequent half reuse.
  if (!enableDoubleBuffer) {
    AscendCBisheng::SetFlag<AscendCBisheng::HardEvent::M_MTE1>(EVENT_ID1);
  }

  if constexpr (HF32) {
    AscendCBisheng::SetHF32Mode(false);
    AscendCBisheng::SetHF32TransMode(false);
  }
}

template <class ElementA, class ElementB, class ElementACC, bool TA, bool TB,
          bool HF32>
CATLASS_DEVICE void
BatchL1Mmad(__cc__ ElementACC *l0C, __cbuf__ ElementA *l1A,
            __cbuf__ ElementB *l1B, uint32_t batchCount, uint32_t l1M,
            uint32_t l1K, uint32_t l1N, uint32_t actualM, uint32_t actualK,
            uint32_t actualN, memref_t<int32_t, 0> *pingPongSignal,
            uint32_t l1AMTE2MTE1EventId, uint32_t l1AMTE1MTE2EventId,
            uint32_t l1BMTE2MTE1EventId, uint32_t l1BMTE1MTE2EventId,
            bool initC, UNIT_FLAG unitFlag, int64_t l1BOuterStride) {
  if (batchCount == 1) {
    L1Mmad<ElementA, ElementB, void, ElementACC, TA, TB, HF32>(
        l0C, l1A, l1B, nullptr, l1M, l1K, l1N, actualM, actualK, actualN,
        pingPongSignal, l1AMTE2MTE1EventId, l1AMTE1MTE2EventId,
        l1BMTE2MTE1EventId, l1BMTE1MTE2EventId, initC, true, unitFlag, false,
        l1BOuterStride);
    return;
  }

  if constexpr (HF32) {
    AscendCBisheng::SetHF32Mode(true);
    AscendCBisheng::SetHF32TransMode(true);
  }

  using ArchTag = Arch::AtlasA5;
  using LayoutTagL1A = typename TransToTag<TA>::tag;
  using LayoutTagL1B = typename TransToTag<TB>::tag;
  using LayoutTagL0A = layout::zN;
  using LayoutTagL0B = layout::nZ;
  using LayoutL1A = detail::TagToLayout_t<ElementA, LayoutTagL1A>;
  using LayoutL1B = detail::TagToLayout_t<ElementB, LayoutTagL1B>;
  using LayoutL0A = detail::TagToLayout_t<ElementA, LayoutTagL0A>;
  using LayoutL0B = detail::TagToLayout_t<ElementB, LayoutTagL0B>;
  using TensorL1A = tla::Tensor<AscendCBisheng::LocalTensor<ElementA>,
                                LayoutL1A, tla::Coord<tla::_0, tla::_0>,
                                AscendCBisheng::TPosition::A1>;
  using TensorL1B = tla::Tensor<AscendCBisheng::LocalTensor<ElementB>,
                                LayoutL1B, tla::Coord<tla::_0, tla::_0>,
                                AscendCBisheng::TPosition::A1>;
  using TensorL0A = tla::Tensor<AscendCBisheng::LocalTensor<ElementA>,
                                LayoutL0A, tla::Coord<tla::_0, tla::_0>,
                                AscendCBisheng::TPosition::A2>;
  using TensorL0B = tla::Tensor<AscendCBisheng::LocalTensor<ElementB>,
                                LayoutL0B, tla::Coord<tla::_0, tla::_0>,
                                AscendCBisheng::TPosition::B2>;
  using CopyL1ToL0A = Gemm::Tile::TileCopyTla<ArchTag, TensorL1A, TensorL0A>;
  using CopyL1ToL0B = Gemm::Tile::TileCopyTla<ArchTag, TensorL1B, TensorL0B>;

  const uint32_t l0AElems = actualM * actualK;
  const uint32_t l0BElems = actualK * actualN;
  const uint32_t l0CElems = actualM * actualN;
  uint32_t l0Batch = min(
      min(ArchTag::L0A_SIZE / sizeof(ElementA) / l0AElems,
          ArchTag::L0B_SIZE / sizeof(ElementB) / l0BElems),
      ArchTag::L0C_SIZE / sizeof(ElementACC) / l0CElems);
  l0Batch = min(max(l0Batch, static_cast<uint32_t>(1)), batchCount);

  AscendCBisheng::LocalTensor<ElementA> l0ATensor{
      AscendCBisheng::TPosition::A2, 0, ArchTag::L0A_SIZE / sizeof(ElementA)};
  AscendCBisheng::LocalTensor<ElementB> l0BTensor{
      AscendCBisheng::TPosition::B2, 0, ArchTag::L0B_SIZE / sizeof(ElementB)};
  AscendCBisheng::LocalTensor<ElementACC> l0CTensor{
      AscendCBisheng::TPosition::CO1,
      static_cast<uint32_t>(reinterpret_cast<int64_t>(l0C)),
      batchCount * l0CElems};
  auto layoutL0A = tla::MakeLayout<ElementA, LayoutTagL0A>(actualM, actualK);
  auto layoutL0B = tla::MakeLayout<ElementB, LayoutTagL0B>(actualK, actualN);
  auto tensorL0A = tla::MakeTensor(l0ATensor, layoutL0A, Arch::PositionL0A{});
  auto tensorL0B = tla::MakeTensor(l0BTensor, layoutL0B, Arch::PositionL0B{});
  CopyL1ToL0A copyL1ToL0A;
  CopyL1ToL0B copyL1ToL0B;

  // Multi-batch chunks use the full L0 buffer.
  AscendCBisheng::WaitFlag<AscendCBisheng::HardEvent::M_MTE1>(EVENT_ID1);
  AscendCBisheng::WaitFlag<AscendCBisheng::HardEvent::M_MTE1>(EVENT_ID0);
  if (l1AMTE2MTE1EventId != static_cast<uint32_t>(-1)) {
    AscendCBisheng::WaitFlag<AscendCBisheng::HardEvent::MTE2_MTE1>(
        l1AMTE2MTE1EventId);
  }
  if (l1BMTE2MTE1EventId != static_cast<uint32_t>(-1)) {
    AscendCBisheng::WaitFlag<AscendCBisheng::HardEvent::MTE2_MTE1>(
        l1BMTE2MTE1EventId);
  }

  for (uint32_t batchBegin = 0; batchBegin < batchCount;
       batchBegin += l0Batch) {
    uint32_t actualBatch = min(l0Batch, batchCount - batchBegin);
    AscendCBisheng::LocalTensor<ElementA> l1ATensor{
        AscendCBisheng::TPosition::A1,
        static_cast<uint32_t>(reinterpret_cast<int64_t>(
            l1A + batchBegin * l1M * l1K)),
        actualBatch * l1M * l1K};
    AscendCBisheng::LocalTensor<ElementB> l1BTensor{
        AscendCBisheng::TPosition::A1,
        static_cast<uint32_t>(reinterpret_cast<int64_t>(
            l1B + batchBegin * l1K * l1N)),
        actualBatch * l1K * l1N};
    auto layoutL1A = tla::MakeLayout<ElementA, LayoutTagL1A>(l1M, l1K);
    auto layoutL1B = tla::MakeLayout<ElementB, LayoutTagL1B>(l1K, l1N);
    if constexpr (!TB) {
      if (l1BOuterStride > 0) {
        layoutL1B.template stride<1, 1>() = l1BOuterStride;
      }
    }
    auto tensorL1A =
        tla::MakeTensor(l1ATensor, layoutL1A, Arch::PositionL1{});
    auto tensorL1B =
        tla::MakeTensor(l1BTensor, layoutL1B, Arch::PositionL1{});
    copyL1ToL0A(tensorL0A, tensorL1A, actualBatch);
    copyL1ToL0B(tensorL0B, tensorL1B, actualBatch);
    AscendCBisheng::SetFlag<AscendCBisheng::HardEvent::MTE1_M>(EVENT_ID0);
    AscendCBisheng::WaitFlag<AscendCBisheng::HardEvent::MTE1_M>(EVENT_ID0);

    AscendCBisheng::MmadParams params;
    params.m = actualM;
    params.n = actualN;
    params.k = actualK;
    params.cmatrixInitVal = initC;
#if defined(CATLASS_ARCH_A5_ENABLED)
    params.disableGemv = true;
#endif
    for (uint32_t batchIdx = 0; batchIdx < actualBatch; ++batchIdx) {
      // No mmad here may update the unit flag: the batch is drained by a single
      // Fixpipe that cannot pair up with per-mmad updates. batch_mma_tile_core
      // already downgraded the mode so that M->FIX ordering comes from an
      // explicit set_flag/wait_flag pair instead.
      params.unitFlag = static_cast<uint8_t>(unitFlag);
      AscendCBisheng::Mmad(
          l0CTensor[(batchBegin + batchIdx) * l0CElems],
          l0ATensor[batchIdx * l0AElems], l0BTensor[batchIdx * l0BElems],
          params);
    }
    AscendCBisheng::SetFlag<AscendCBisheng::HardEvent::M_MTE1>(EVENT_ID0);
    if (batchBegin + actualBatch < batchCount) {
      AscendCBisheng::WaitFlag<AscendCBisheng::HardEvent::M_MTE1>(EVENT_ID0);
    }
  }

  AscendCBisheng::SetFlag<AscendCBisheng::HardEvent::M_MTE1>(EVENT_ID1);

  if (l1AMTE1MTE2EventId != static_cast<uint32_t>(-1)) {
    AscendCBisheng::SetFlag<AscendCBisheng::HardEvent::MTE1_MTE2>(
        l1AMTE1MTE2EventId);
  }
  if (l1BMTE1MTE2EventId != static_cast<uint32_t>(-1)) {
    AscendCBisheng::SetFlag<AscendCBisheng::HardEvent::MTE1_MTE2>(
        l1BMTE1MTE2EventId);
  }
  if constexpr (HF32) {
    AscendCBisheng::SetHF32Mode(false);
    AscendCBisheng::SetHF32TransMode(false);
  }
}

} // namespace Catlass::Gemm

template <typename SRC_TYPE, typename DST_TYPE, bool TA, bool TB, bool HF32>
__aicore__ __attribute__((always_inline)) void batch_mma_tile_core(
    memref_t<__cbuf__ SRC_TYPE, 5> *ma, memref_t<__cbuf__ SRC_TYPE, 5> *mb,
    bool init, int64_t m, int64_t k, int64_t n,
    memref_t<__cc__ DST_TYPE, 5> *mc, memref_t<int32_t, 0> *ping_pong_signal,
    int64_t batch_mmad_wait_l1a_event, int64_t batch_mmad_wait_l1b_event,
    int64_t l1a_wait_batch_mmad_event, int64_t l1b_wait_batch_mmad_event,
    int64_t kloop_db_cond, int64_t back_pipe_m_pipe_mte1_db_event0,
    int64_t back_pipe_m_pipe_mte1_db_event1, UNIT_FLAG unit_flag_mode,
    int64_t unit_flag_group_id) {
  uint32_t l1M = TA ? (ma->sizes[1] * ma->sizes[4])
                    : (ma->sizes[2] * ma->sizes[3]);
  uint32_t l1K = TA ? (ma->sizes[2] * ma->sizes[3])
                    : (ma->sizes[1] * ma->sizes[4]);
  uint32_t l1N = TB ? (mb->sizes[2] * mb->sizes[3])
                    : (mb->sizes[1] * mb->sizes[4]);

  if (unit_flag_mode != UNIT_FLAG::DISABLED) {
    auto &unit_flag_was_disable = getUnitFlagDisableStatus(unit_flag_group_id);
    if (unit_flag_was_disable) {
      INTRINSIC(set_flag, PIPE_FIX, PIPE_M, LIB_EVENT_ID0);
      INTRINSIC(wait_flag, PIPE_FIX, PIPE_M, LIB_EVENT_ID0);
    }
    if (unit_flag_mode == UNIT_FLAG::ENABLED_WITHOUT_UPDATE) {
      if (unit_flag_was_disable) {
        unit_flag_was_disable = false;
        unit_flag_mode = UNIT_FLAG::DISABLED;
      }
    } else if (unit_flag_mode == UNIT_FLAG::ENABLED_WITH_UPDATE) {
      unit_flag_was_disable = false;
      int64_t l0cN = mc->sizes[1] * mc->sizes[4];
      int64_t l0cM = mc->sizes[2] * mc->sizes[3];
      // A batch is drained by one Fixpipe covering every matrix at once, which
      // cannot pair up with a per-mmad flag update. Marking the group disabled
      // hands the M->FIX ordering back to the explicit set_flag/wait_flag pair
      // that Fixpipe emits for a disabled group.
      if ((ma->sizes[0] > 1) || (n != l0cN) || (m != l0cM)) {
        unit_flag_was_disable = true;
        unit_flag_mode = UNIT_FLAG::ENABLED_WITHOUT_UPDATE;
      }
    }
  }

  Catlass::Gemm::BatchL1Mmad<SRC_TYPE, SRC_TYPE, DST_TYPE, TA, TB, HF32>(
      mc->aligned + mc->offset, ma->aligned + ma->offset,
      mb->aligned + mb->offset, ma->sizes[0], l1M, l1K, l1N, m, k, n,
      ping_pong_signal, batch_mmad_wait_l1a_event, l1a_wait_batch_mmad_event,
      batch_mmad_wait_l1b_event, l1b_wait_batch_mmad_event, init,
      unit_flag_mode, mb->strides[1]);
}

template <typename SRC_TYPE, typename DST_TYPE, typename BIAS_TYPE, bool TA,
          bool TB, bool HF32>
__aicore__ __attribute__((always_inline)) void
mma_tile_core(memref_t<__cbuf__ SRC_TYPE, 4> *ma,
              memref_t<__cbuf__ SRC_TYPE, 4> *mb, bool init, int64_t m,
              int64_t k, int64_t n, memref_t<__cc__ DST_TYPE, 4> *mc,
              memref_t<int32_t, 0> *ping_pong_signal,
              int64_t mmad_l1_wait_l1a_event, int64_t mmad_l1_wait_l1b_event,
              int64_t l1a_wait_mmad_l1_event, int64_t l1b_wait_mmad_l1_event,
              int64_t kloop_db_cond, int64_t back_pipe_m_pipe_mte1_db_event0,
              int64_t back_pipe_m_pipe_mte1_db_event1, UNIT_FLAG unit_flag_mode,
              int64_t unit_flag_group_id) {
  uint32_t l1M =
      TA ? (ma->sizes[0] * ma->sizes[3]) : (ma->sizes[1] * ma->sizes[2]);
  uint32_t l1K =
      TA ? (ma->sizes[1] * ma->sizes[2]) : (ma->sizes[0] * ma->sizes[3]);
  uint32_t l1N =
      TB ? (mb->sizes[1] * mb->sizes[2]) : (mb->sizes[0] * mb->sizes[3]);
  uint32_t actualM = m;
  uint32_t actualK = k;
  uint32_t actualN = n;

  int64_t l0c_n_size = mc->sizes[0] * mc->sizes[3];
  int64_t l0c_m_size = mc->sizes[1] * mc->sizes[2];

  if (unit_flag_mode != UNIT_FLAG::DISABLED) {
    auto &unit_flag_was_disable = getUnitFlagDisableStatus(unit_flag_group_id);
    // When unit_flag is enabled, matmul may act as consumer for previous
    // fixpipe, unit_flag_was_disable means previous fixpipe will disable
    // unit-flag, so conservatively add FIX->M set/wait pair
    if (unit_flag_was_disable) {
      INTRINSIC(set_flag, PIPE_FIX, PIPE_M, LIB_EVENT_ID0);
      INTRINSIC(wait_flag, PIPE_FIX, PIPE_M, LIB_EVENT_ID0);
    }
    if (unit_flag_mode == UNIT_FLAG::ENABLED_WITHOUT_UPDATE) {
      if (unit_flag_was_disable) {
        unit_flag_was_disable = false;
        unit_flag_mode = UNIT_FLAG::DISABLED;
      }
    } else if (unit_flag_mode == UNIT_FLAG::ENABLED_WITH_UPDATE) {
      unit_flag_was_disable = false;
      if ((actualN != l0c_n_size) || (actualM != l0c_m_size)) {
        unit_flag_was_disable = true;
        unit_flag_mode = UNIT_FLAG::ENABLED_WITHOUT_UPDATE;
      }
    }
  }

  Catlass::Gemm::L1Mmad<SRC_TYPE, SRC_TYPE, BIAS_TYPE, DST_TYPE, TA, TB, HF32>(
      mc->aligned + mc->offset, // l0C
      ma->aligned + ma->offset, // l1A
      mb->aligned + mb->offset, // l1B
      nullptr,                  // l1Bias
      l1M,                      // l1M
      l1K,                      // l1K
      l1N,                      // l1N
      actualM,                  // actualM
      actualK,                  // actualK
      actualN,                  // actualN
      ping_pong_signal,         // ping_pong_signal
      mmad_l1_wait_l1a_event,   // l1AMTE2MTE1EventId
      l1a_wait_mmad_l1_event,   // l1AMTE1MTE2EventId
      mmad_l1_wait_l1b_event,   // l1BMTE2MTE1EventId
      l1b_wait_mmad_l1_event,   // l1BMTE1MTE2EventId
      init,                     // isL1FirstK
      true,                     // isL1LastK
      unit_flag_mode,           // unit_flag_mode
      false,                    // hasBias
      mb->strides[0]            // l1BOuterStride
  );
}

template <typename SRC_TYPE, typename DST_TYPE, typename BIAS_TYPE, bool TA,
          bool TB, bool HF32>
__aicore__ __attribute__((always_inline)) void
mma_tile_bias(memref_t<__cbuf__ SRC_TYPE, 4> *ma,
              memref_t<__cbuf__ SRC_TYPE, 4> *mb, bool init, int64_t m,
              int64_t k, int64_t n, memref_t<__cbuf__ BIAS_TYPE, 4> *bias,
              memref_t<__cc__ DST_TYPE, 4> *mc,
              memref_t<int32_t, 0> *ping_pong_signal,
              int64_t mmad_l1_wait_l1a_event, int64_t mmad_l1_wait_l1b_event,
              int64_t l1a_wait_mmad_l1_event, int64_t l1b_wait_mmad_l1_event,
              int64_t kloop_db_cond, int64_t back_pipe_m_pipe_mte1_db_event0,
              int64_t back_pipe_m_pipe_mte1_db_event1, UNIT_FLAG unit_flag_mode,
              int64_t unit_flag_group_id) {
  uint32_t l1M =
      TA ? (ma->sizes[0] * ma->sizes[3]) : (ma->sizes[1] * ma->sizes[2]);
  uint32_t l1K =
      TA ? (ma->sizes[1] * ma->sizes[2]) : (ma->sizes[0] * ma->sizes[3]);
  uint32_t l1N =
      TB ? (mb->sizes[1] * mb->sizes[2]) : (mb->sizes[0] * mb->sizes[3]);
  uint32_t actualM = m;
  uint32_t actualK = k;
  uint32_t actualN = n;

  int64_t l0c_n_size = mc->sizes[0] * mc->sizes[3];
  int64_t l0c_m_size = mc->sizes[1] * mc->sizes[2];

  if (unit_flag_mode != UNIT_FLAG::DISABLED) {
    auto &unit_flag_was_disable = getUnitFlagDisableStatus(unit_flag_group_id);
    // When unit_flag is enabled, matmul may act as consumer for previous
    // fixpipe, unit_flag_was_disable means previous fixpipe will disable
    // unit-flag, so conservatively add FIX->M set/wait pair
    if (unit_flag_was_disable) {
      INTRINSIC(set_flag, PIPE_FIX, PIPE_M, LIB_EVENT_ID0);
      INTRINSIC(wait_flag, PIPE_FIX, PIPE_M, LIB_EVENT_ID0);
    }
    if (unit_flag_mode == UNIT_FLAG::ENABLED_WITHOUT_UPDATE) {
      if (unit_flag_was_disable) {
        unit_flag_was_disable = false;
        unit_flag_mode = UNIT_FLAG::DISABLED;
      }
    } else if (unit_flag_mode == UNIT_FLAG::ENABLED_WITH_UPDATE) {
      unit_flag_was_disable = false;
      if ((actualN != l0c_n_size) || (actualM != l0c_m_size)) {
        unit_flag_was_disable = true;
        unit_flag_mode = UNIT_FLAG::ENABLED_WITHOUT_UPDATE;
      }
    }
  }

  Catlass::Gemm::L1Mmad<SRC_TYPE, SRC_TYPE, BIAS_TYPE, DST_TYPE, TA, TB, HF32>(
      mc->aligned + mc->offset,     // l0C
      ma->aligned + ma->offset,     // l1A
      mb->aligned + mb->offset,     // l1B
      bias->aligned + bias->offset, // l1Bias
      l1M,                          // l1M
      l1K,                          // l1K
      l1N,                          // l1N
      actualM,                      // actualM
      actualK,                      // actualK
      actualN,                      // actualN
      ping_pong_signal,             // ping_pong_signal
      mmad_l1_wait_l1a_event,       // l1AMTE2MTE1EventId
      l1a_wait_mmad_l1_event,       // l1AMTE1MTE2EventId
      mmad_l1_wait_l1b_event,       // l1BMTE2MTE1EventId
      l1b_wait_mmad_l1_event,       // l1BMTE1MTE2EventId
      init,                         // isL1FirstK
      true,                         // isL1LastK
      unit_flag_mode,               // unit_flag_mode
      true,                         // hasBias
      mb->strides[0]                // l1BOuterStride
  );
}

#define REGISTER_BATCH_MMA_TILE(suffix, src_type, dst_type, ta, tb, hf32)      \
  __aicore__ __attribute__((always_inline)) void                               \
      _mlir_ciface_batch_mma_tile_##src_type##_to_##dst_type##suffix(          \
          memref_t<__cbuf__ src_type, 5> *src0,                                \
          memref_t<__cbuf__ src_type, 5> *src1, bool init, int64_t m,          \
          int64_t k, int64_t n, memref_t<__cc__ dst_type, 5> *dst,             \
          memref_t<int32_t, 0> *ping_pong_signal,                              \
          int64_t batch_mmad_wait_l1a_event,                                   \
          int64_t batch_mmad_wait_l1b_event,                                   \
          int64_t l1a_wait_batch_mmad_event,                                   \
          int64_t l1b_wait_batch_mmad_event, int64_t kloop_db_cond,            \
          int64_t back_pipe_m_pipe_mte1_db_event0,                             \
          int64_t back_pipe_m_pipe_mte1_db_event1, UNIT_FLAG unit_flag_mode,   \
          int64_t unit_flag_group_id) {                                        \
    batch_mma_tile_core<src_type, dst_type, ta, tb, hf32>(                     \
        src0, src1, init, m, k, n, dst, ping_pong_signal,                      \
        batch_mmad_wait_l1a_event, batch_mmad_wait_l1b_event,                  \
        l1a_wait_batch_mmad_event, l1b_wait_batch_mmad_event, kloop_db_cond,   \
        back_pipe_m_pipe_mte1_db_event0, back_pipe_m_pipe_mte1_db_event1,      \
        unit_flag_mode, unit_flag_group_id);                                   \
  }

#define DECLARE_MMA_TILE(src_scope, dst_scope, dim, src_type, dst_type,        \
                         bias_type)                                            \
  __aicore__ __attribute__((always_inline)) void                               \
      _mlir_ciface_mma_tile_##src_type##_to_##dst_type(                        \
          memref_t<__##src_scope##__ src_type, dim> *src0,                     \
          memref_t<__##src_scope##__ src_type, dim> *src1, bool init,          \
          int64_t m, int64_t k, int64_t n,                                     \
          memref_t<__##dst_scope##__ dst_type, 4> *dst,                        \
          memref_t<int32_t, 0> *ping_pong_signal,                              \
          int64_t mmad_l1_wait_l1a_event, int64_t mmad_l1_wait_l1b_event,      \
          int64_t l1a_wait_mmad_l1_event, int64_t l1b_wait_mmad_l1_event,      \
          int64_t kloop_db_cond, int64_t back_pipe_m_pipe_mte1_db_event0,      \
          int64_t back_pipe_m_pipe_mte1_db_event1, UNIT_FLAG unit_flag_mode,   \
          int64_t unit_flag_group_id)

#define REGISTER_MMA_TILE(src_scope, dst_scope, dim, src_type, dst_type,       \
                          bias_type)                                           \
  DECLARE_MMA_TILE(src_scope, dst_scope, dim, src_type, dst_type, bias_type) { \
    mma_tile_core<src_type, dst_type, bias_type, false, false, false>(         \
        src0, src1, init, m, k, n, dst, ping_pong_signal,                      \
        mmad_l1_wait_l1a_event, mmad_l1_wait_l1b_event,                        \
        l1a_wait_mmad_l1_event, l1b_wait_mmad_l1_event, kloop_db_cond,         \
        back_pipe_m_pipe_mte1_db_event0, back_pipe_m_pipe_mte1_db_event1,      \
        unit_flag_mode, unit_flag_group_id);                                   \
  }

#define DECLARE_MMA_TILE_BIAS(src_scope, dst_scope, dim, src_type, dst_type,    \
                              bias_type)                                        \
  __aicore__ __attribute__((always_inline)) void                                \
      _mlir_ciface_mma_tile_with_##bias_type##_bias_##src_type##_to_##dst_type( \
          memref_t<__##src_scope##__ src_type, dim> *src0,                      \
          memref_t<__##src_scope##__ src_type, dim> *src1, bool init,           \
          int64_t m, int64_t k, int64_t n,                                      \
          memref_t<__##src_scope##__ bias_type, dim> *bias,                     \
          memref_t<__##dst_scope##__ dst_type, 4> *dst,                         \
          memref_t<int32_t, 0> *ping_pong_signal,                               \
          int64_t mmad_l1_wait_l1a_event, int64_t mmad_l1_wait_l1b_event,       \
          int64_t l1a_wait_mmad_l1_event, int64_t l1b_wait_mmad_l1_event,       \
          int64_t kloop_db_cond, int64_t back_pipe_m_pipe_mte1_db_event0,       \
          int64_t back_pipe_m_pipe_mte1_db_event1, UNIT_FLAG unit_flag_mode,    \
          int64_t unit_flag_group_id)

#define REGISTER_MMA_TILE_BIAS(src_scope, dst_scope, dim, src_type, dst_type,  \
                               bias_type)                                      \
  DECLARE_MMA_TILE_BIAS(src_scope, dst_scope, dim, src_type, dst_type,         \
                        bias_type) {                                           \
    mma_tile_bias<src_type, dst_type, bias_type, false, false, false>(         \
        src0, src1, init, m, k, n, bias, dst, ping_pong_signal,                \
        mmad_l1_wait_l1a_event, mmad_l1_wait_l1b_event,                        \
        l1a_wait_mmad_l1_event, l1b_wait_mmad_l1_event, kloop_db_cond,         \
        back_pipe_m_pipe_mte1_db_event0, back_pipe_m_pipe_mte1_db_event1,      \
        unit_flag_mode, unit_flag_group_id);                                   \
  }

#define DECLARE_MMA_TILE_BIAS_TA(src_scope, dst_scope, dim, src_type,                \
                                 dst_type, bias_type)                                \
  __aicore__ __attribute__((always_inline)) void                                     \
      _mlir_ciface_mma_tile_with_##bias_type##_bias_##src_type##_to_##dst_type##_ta( \
          memref_t<__##src_scope##__ src_type, dim> *src0,                           \
          memref_t<__##src_scope##__ src_type, dim> *src1, bool init,                \
          int64_t m, int64_t k, int64_t n,                                           \
          memref_t<__##src_scope##__ bias_type, dim> *bias,                          \
          memref_t<__##dst_scope##__ dst_type, 4> *dst,                              \
          memref_t<int32_t, 0> *ping_pong_signal,                                    \
          int64_t mmad_l1_wait_l1a_event, int64_t mmad_l1_wait_l1b_event,            \
          int64_t l1a_wait_mmad_l1_event, int64_t l1b_wait_mmad_l1_event,            \
          int64_t kloop_db_cond, int64_t back_pipe_m_pipe_mte1_db_event0,            \
          int64_t back_pipe_m_pipe_mte1_db_event1, UNIT_FLAG unit_flag_mode,         \
          int64_t unit_flag_group_id)

#define REGISTER_MMA_TILE_BIAS_TA(src_scope, dst_scope, dim, src_type,         \
                                  dst_type, bias_type)                         \
  DECLARE_MMA_TILE_BIAS_TA(src_scope, dst_scope, dim, src_type, dst_type,      \
                           bias_type) {                                        \
    mma_tile_bias<src_type, dst_type, bias_type, true, false, false>(          \
        src0, src1, init, m, k, n, bias, dst, ping_pong_signal,                \
        mmad_l1_wait_l1a_event, mmad_l1_wait_l1b_event,                        \
        l1a_wait_mmad_l1_event, l1b_wait_mmad_l1_event, kloop_db_cond,         \
        back_pipe_m_pipe_mte1_db_event0, back_pipe_m_pipe_mte1_db_event1,      \
        unit_flag_mode, unit_flag_group_id);                                   \
  }

#define DECLARE_MMA_TILE_BIAS_TB(src_scope, dst_scope, dim, src_type,                \
                                 dst_type, bias_type)                                \
  __aicore__ __attribute__((always_inline)) void                                     \
      _mlir_ciface_mma_tile_with_##bias_type##_bias_##src_type##_to_##dst_type##_tb( \
          memref_t<__##src_scope##__ src_type, dim> *src0,                           \
          memref_t<__##src_scope##__ src_type, dim> *src1, bool init,                \
          int64_t m, int64_t k, int64_t n,                                           \
          memref_t<__##src_scope##__ bias_type, dim> *bias,                          \
          memref_t<__##dst_scope##__ dst_type, 4> *dst,                              \
          memref_t<int32_t, 0> *ping_pong_signal,                                    \
          int64_t mmad_l1_wait_l1a_event, int64_t mmad_l1_wait_l1b_event,            \
          int64_t l1a_wait_mmad_l1_event, int64_t l1b_wait_mmad_l1_event,            \
          int64_t kloop_db_cond, int64_t back_pipe_m_pipe_mte1_db_event0,            \
          int64_t back_pipe_m_pipe_mte1_db_event1, UNIT_FLAG unit_flag_mode,         \
          int64_t unit_flag_group_id)

#define REGISTER_MMA_TILE_BIAS_TB(src_scope, dst_scope, dim, src_type,         \
                                  dst_type, bias_type)                         \
  DECLARE_MMA_TILE_BIAS_TB(src_scope, dst_scope, dim, src_type, dst_type,      \
                           bias_type) {                                        \
    mma_tile_bias<src_type, dst_type, bias_type, false, true, false>(          \
        src0, src1, init, m, k, n, bias, dst, ping_pong_signal,                \
        mmad_l1_wait_l1a_event, mmad_l1_wait_l1b_event,                        \
        l1a_wait_mmad_l1_event, l1b_wait_mmad_l1_event, kloop_db_cond,         \
        back_pipe_m_pipe_mte1_db_event0, back_pipe_m_pipe_mte1_db_event1,      \
        unit_flag_mode, unit_flag_group_id);                                   \
  }

#define DECLARE_MMA_TILE_BIAS_TA_TB(src_scope, dst_scope, dim, src_type,                \
                                    dst_type, bias_type)                                \
  __aicore__ __attribute__((always_inline)) void                                        \
      _mlir_ciface_mma_tile_with_##bias_type##_bias_##src_type##_to_##dst_type##_ta_tb( \
          memref_t<__##src_scope##__ src_type, dim> *src0,                              \
          memref_t<__##src_scope##__ src_type, dim> *src1, bool init,                   \
          int64_t m, int64_t k, int64_t n,                                              \
          memref_t<__##src_scope##__ bias_type, dim> *bias,                             \
          memref_t<__##dst_scope##__ dst_type, 4> *dst,                                 \
          memref_t<int32_t, 0> *ping_pong_signal,                                       \
          int64_t mmad_l1_wait_l1a_event, int64_t mmad_l1_wait_l1b_event,               \
          int64_t l1a_wait_mmad_l1_event, int64_t l1b_wait_mmad_l1_event,               \
          int64_t kloop_db_cond, int64_t back_pipe_m_pipe_mte1_db_event0,               \
          int64_t back_pipe_m_pipe_mte1_db_event1, UNIT_FLAG unit_flag_mode,            \
          int64_t unit_flag_group_id)

#define REGISTER_MMA_TILE_BIAS_TA_TB(src_scope, dst_scope, dim, src_type,      \
                                     dst_type, bias_type)                      \
  DECLARE_MMA_TILE_BIAS_TA_TB(src_scope, dst_scope, dim, src_type, dst_type,   \
                              bias_type) {                                     \
    mma_tile_bias<src_type, dst_type, bias_type, true, true, false>(           \
        src0, src1, init, m, k, n, bias, dst, ping_pong_signal,                \
        mmad_l1_wait_l1a_event, mmad_l1_wait_l1b_event,                        \
        l1a_wait_mmad_l1_event, l1b_wait_mmad_l1_event, kloop_db_cond,         \
        back_pipe_m_pipe_mte1_db_event0, back_pipe_m_pipe_mte1_db_event1,      \
        unit_flag_mode, unit_flag_group_id);                                   \
  }

#define DECLARE_MMA_TILE_BIAS_HF32(src_scope, dst_scope, dim, src_type,                \
                                   dst_type, bias_type)                                \
  __aicore__ __attribute__((always_inline)) void                                       \
      _mlir_ciface_mma_tile_with_##bias_type##_bias_##src_type##_to_##dst_type##_hf32( \
          memref_t<__##src_scope##__ src_type, dim> *src0,                             \
          memref_t<__##src_scope##__ src_type, dim> *src1, bool init,                  \
          int64_t m, int64_t k, int64_t n,                                             \
          memref_t<__##src_scope##__ bias_type, dim> *bias,                            \
          memref_t<__##dst_scope##__ dst_type, 4> *dst,                                \
          memref_t<int32_t, 0> *ping_pong_signal,                                      \
          int64_t mmad_l1_wait_l1a_event, int64_t mmad_l1_wait_l1b_event,              \
          int64_t l1a_wait_mmad_l1_event, int64_t l1b_wait_mmad_l1_event,              \
          int64_t kloop_db_cond, int64_t back_pipe_m_pipe_mte1_db_event0,              \
          int64_t back_pipe_m_pipe_mte1_db_event1, UNIT_FLAG unit_flag_mode,           \
          int64_t unit_flag_group_id)

#define REGISTER_MMA_TILE_BIAS_HF32(src_scope, dst_scope, dim, src_type,       \
                                    dst_type, bias_type)                       \
  DECLARE_MMA_TILE_BIAS_HF32(src_scope, dst_scope, dim, src_type, dst_type,    \
                             bias_type) {                                      \
    mma_tile_bias<src_type, dst_type, bias_type, false, false, true>(          \
        src0, src1, init, m, k, n, bias, dst, ping_pong_signal,                \
        mmad_l1_wait_l1a_event, mmad_l1_wait_l1b_event,                        \
        l1a_wait_mmad_l1_event, l1b_wait_mmad_l1_event, kloop_db_cond,         \
        back_pipe_m_pipe_mte1_db_event0, back_pipe_m_pipe_mte1_db_event1,      \
        unit_flag_mode, unit_flag_group_id);                                   \
  }

#define DECLARE_MMA_TILE_BIAS_TA_HF32(src_scope, dst_scope, dim, src_type,                \
                                      dst_type, bias_type)                                \
  __aicore__ __attribute__((always_inline)) void                                          \
      _mlir_ciface_mma_tile_with_##bias_type##_bias_##src_type##_to_##dst_type##_ta_hf32( \
          memref_t<__##src_scope##__ src_type, dim> *src0,                                \
          memref_t<__##src_scope##__ src_type, dim> *src1, bool init,                     \
          int64_t m, int64_t k, int64_t n,                                                \
          memref_t<__##src_scope##__ bias_type, dim> *bias,                               \
          memref_t<__##dst_scope##__ dst_type, 4> *dst,                                   \
          memref_t<int32_t, 0> *ping_pong_signal,                                         \
          int64_t mmad_l1_wait_l1a_event, int64_t mmad_l1_wait_l1b_event,                 \
          int64_t l1a_wait_mmad_l1_event, int64_t l1b_wait_mmad_l1_event,                 \
          int64_t kloop_db_cond, int64_t back_pipe_m_pipe_mte1_db_event0,                 \
          int64_t back_pipe_m_pipe_mte1_db_event1, UNIT_FLAG unit_flag_mode,              \
          int64_t unit_flag_group_id)

#define REGISTER_MMA_TILE_BIAS_TA_HF32(src_scope, dst_scope, dim, src_type,    \
                                       dst_type, bias_type)                    \
  DECLARE_MMA_TILE_BIAS_TA_HF32(src_scope, dst_scope, dim, src_type, dst_type, \
                                bias_type) {                                   \
    mma_tile_bias<src_type, dst_type, bias_type, true, false, true>(           \
        src0, src1, init, m, k, n, bias, dst, ping_pong_signal,                \
        mmad_l1_wait_l1a_event, mmad_l1_wait_l1b_event,                        \
        l1a_wait_mmad_l1_event, l1b_wait_mmad_l1_event, kloop_db_cond,         \
        back_pipe_m_pipe_mte1_db_event0, back_pipe_m_pipe_mte1_db_event1,      \
        unit_flag_mode, unit_flag_group_id);                                   \
  }

#define DECLARE_MMA_TILE_BIAS_TB_HF32(src_scope, dst_scope, dim, src_type,                \
                                      dst_type, bias_type)                                \
  __aicore__ __attribute__((always_inline)) void                                          \
      _mlir_ciface_mma_tile_with_##bias_type##_bias_##src_type##_to_##dst_type##_tb_hf32( \
          memref_t<__##src_scope##__ src_type, dim> *src0,                                \
          memref_t<__##src_scope##__ src_type, dim> *src1, bool init,                     \
          int64_t m, int64_t k, int64_t n,                                                \
          memref_t<__##src_scope##__ bias_type, dim> *bias,                               \
          memref_t<__##dst_scope##__ dst_type, 4> *dst,                                   \
          memref_t<int32_t, 0> *ping_pong_signal,                                         \
          int64_t mmad_l1_wait_l1a_event, int64_t mmad_l1_wait_l1b_event,                 \
          int64_t l1a_wait_mmad_l1_event, int64_t l1b_wait_mmad_l1_event,                 \
          int64_t kloop_db_cond, int64_t back_pipe_m_pipe_mte1_db_event0,                 \
          int64_t back_pipe_m_pipe_mte1_db_event1, UNIT_FLAG unit_flag_mode,              \
          int64_t unit_flag_group_id)

#define REGISTER_MMA_TILE_BIAS_TB_HF32(src_scope, dst_scope, dim, src_type,    \
                                       dst_type, bias_type)                    \
  DECLARE_MMA_TILE_BIAS_TB_HF32(src_scope, dst_scope, dim, src_type, dst_type, \
                                bias_type) {                                   \
    mma_tile_bias<src_type, dst_type, bias_type, false, true, true>(           \
        src0, src1, init, m, k, n, bias, dst, ping_pong_signal,                \
        mmad_l1_wait_l1a_event, mmad_l1_wait_l1b_event,                        \
        l1a_wait_mmad_l1_event, l1b_wait_mmad_l1_event, kloop_db_cond,         \
        back_pipe_m_pipe_mte1_db_event0, back_pipe_m_pipe_mte1_db_event1,      \
        unit_flag_mode, unit_flag_group_id);                                   \
  }

#define DECLARE_MMA_TILE_BIAS_TA_TB_HF32(src_scope, dst_scope, dim, src_type,                \
                                         dst_type, bias_type)                                \
  __aicore__ __attribute__((always_inline)) void                                             \
      _mlir_ciface_mma_tile_with_##bias_type##_bias_##src_type##_to_##dst_type##_ta_tb_hf32( \
          memref_t<__##src_scope##__ src_type, dim> *src0,                                   \
          memref_t<__##src_scope##__ src_type, dim> *src1, bool init,                        \
          int64_t m, int64_t k, int64_t n,                                                   \
          memref_t<__##src_scope##__ bias_type, dim> *bias,                                  \
          memref_t<__##dst_scope##__ dst_type, 4> *dst,                                      \
          memref_t<int32_t, 0> *ping_pong_signal,                                            \
          int64_t mmad_l1_wait_l1a_event, int64_t mmad_l1_wait_l1b_event,                    \
          int64_t l1a_wait_mmad_l1_event, int64_t l1b_wait_mmad_l1_event,                    \
          int64_t kloop_db_cond, int64_t back_pipe_m_pipe_mte1_db_event0,                    \
          int64_t back_pipe_m_pipe_mte1_db_event1, UNIT_FLAG unit_flag_mode,                 \
          int64_t unit_flag_group_id)

#define REGISTER_MMA_TILE_BIAS_TA_TB_HF32(src_scope, dst_scope, dim, src_type, \
                                          dst_type, bias_type)                 \
  DECLARE_MMA_TILE_BIAS_TA_TB_HF32(src_scope, dst_scope, dim, src_type,        \
                                   dst_type, bias_type) {                      \
    mma_tile_bias<src_type, dst_type, bias_type, true, true, true>(            \
        src0, src1, init, m, k, n, bias, dst, ping_pong_signal,                \
        mmad_l1_wait_l1a_event, mmad_l1_wait_l1b_event,                        \
        l1a_wait_mmad_l1_event, l1b_wait_mmad_l1_event, kloop_db_cond,         \
        back_pipe_m_pipe_mte1_db_event0, back_pipe_m_pipe_mte1_db_event1,      \
        unit_flag_mode, unit_flag_group_id);                                   \
  }

#define DECLARE_MMA_TILE_TA(src_scope, dst_scope, dim, src_type, dst_type,     \
                            bias_type)                                         \
  __aicore__ __attribute__((always_inline)) void                               \
      _mlir_ciface_mma_tile_##src_type##_to_##dst_type##_ta(                   \
          memref_t<__##src_scope##__ src_type, dim> *src0,                     \
          memref_t<__##src_scope##__ src_type, dim> *src1, bool init,          \
          int64_t m, int64_t k, int64_t n,                                     \
          memref_t<__##dst_scope##__ dst_type, 4> *dst,                        \
          memref_t<int32_t, 0> *ping_pong_signal,                              \
          int64_t mmad_l1_wait_l1a_event, int64_t mmad_l1_wait_l1b_event,      \
          int64_t l1a_wait_mmad_l1_event, int64_t l1b_wait_mmad_l1_event,      \
          int64_t kloop_db_cond, int64_t back_pipe_m_pipe_mte1_db_event0,      \
          int64_t back_pipe_m_pipe_mte1_db_event1, UNIT_FLAG unit_flag_mode,   \
          int64_t unit_flag_group_id)

#define REGISTER_MMA_TILE_TA(src_scope, dst_scope, dim, src_type, dst_type,    \
                             bias_type)                                        \
  DECLARE_MMA_TILE_TA(src_scope, dst_scope, dim, src_type, dst_type,           \
                      bias_type) {                                             \
    mma_tile_core<src_type, dst_type, bias_type, true, false, false>(          \
        src0, src1, init, m, k, n, dst, ping_pong_signal,                      \
        mmad_l1_wait_l1a_event, mmad_l1_wait_l1b_event,                        \
        l1a_wait_mmad_l1_event, l1b_wait_mmad_l1_event, kloop_db_cond,         \
        back_pipe_m_pipe_mte1_db_event0, back_pipe_m_pipe_mte1_db_event1,      \
        unit_flag_mode, unit_flag_group_id);                                   \
  }

#define DECLARE_MMA_TILE_TB(src_scope, dst_scope, dim, src_type, dst_type,     \
                            bias_type)                                         \
  __aicore__ __attribute__((always_inline)) void                               \
      _mlir_ciface_mma_tile_##src_type##_to_##dst_type##_tb(                   \
          memref_t<__##src_scope##__ src_type, dim> *src0,                     \
          memref_t<__##src_scope##__ src_type, dim> *src1, bool init,          \
          int64_t m, int64_t k, int64_t n,                                     \
          memref_t<__##dst_scope##__ dst_type, 4> *dst,                        \
          memref_t<int32_t, 0> *ping_pong_signal,                              \
          int64_t mmad_l1_wait_l1a_event, int64_t mmad_l1_wait_l1b_event,      \
          int64_t l1a_wait_mmad_l1_event, int64_t l1b_wait_mmad_l1_event,      \
          int64_t kloop_db_cond, int64_t back_pipe_m_pipe_mte1_db_event0,      \
          int64_t back_pipe_m_pipe_mte1_db_event1, UNIT_FLAG unit_flag_mode,   \
          int64_t unit_flag_group_id)

#define REGISTER_MMA_TILE_TB(src_scope, dst_scope, dim, src_type, dst_type,    \
                             bias_type)                                        \
  DECLARE_MMA_TILE_TB(src_scope, dst_scope, dim, src_type, dst_type,           \
                      bias_type) {                                             \
    mma_tile_core<src_type, dst_type, bias_type, false, true, false>(          \
        src0, src1, init, m, k, n, dst, ping_pong_signal,                      \
        mmad_l1_wait_l1a_event, mmad_l1_wait_l1b_event,                        \
        l1a_wait_mmad_l1_event, l1b_wait_mmad_l1_event, kloop_db_cond,         \
        back_pipe_m_pipe_mte1_db_event0, back_pipe_m_pipe_mte1_db_event1,      \
        unit_flag_mode, unit_flag_group_id);                                   \
  }

#define DECLARE_MMA_TILE_TA_TB(src_scope, dst_scope, dim, src_type, dst_type,  \
                               bias_type)                                      \
  __aicore__ __attribute__((always_inline)) void                               \
      _mlir_ciface_mma_tile_##src_type##_to_##dst_type##_ta_tb(                \
          memref_t<__##src_scope##__ src_type, dim> *src0,                     \
          memref_t<__##src_scope##__ src_type, dim> *src1, bool init,          \
          int64_t m, int64_t k, int64_t n,                                     \
          memref_t<__##dst_scope##__ dst_type, 4> *dst,                        \
          memref_t<int32_t, 0> *ping_pong_signal,                              \
          int64_t mmad_l1_wait_l1a_event, int64_t mmad_l1_wait_l1b_event,      \
          int64_t l1a_wait_mmad_l1_event, int64_t l1b_wait_mmad_l1_event,      \
          int64_t kloop_db_cond, int64_t back_pipe_m_pipe_mte1_db_event0,      \
          int64_t back_pipe_m_pipe_mte1_db_event1, UNIT_FLAG unit_flag_mode,   \
          int64_t unit_flag_group_id)

#define REGISTER_MMA_TILE_TA_TB(src_scope, dst_scope, dim, src_type, dst_type, \
                                bias_type)                                     \
  DECLARE_MMA_TILE_TA_TB(src_scope, dst_scope, dim, src_type, dst_type,        \
                         bias_type) {                                          \
    mma_tile_core<src_type, dst_type, bias_type, true, true, false>(           \
        src0, src1, init, m, k, n, dst, ping_pong_signal,                      \
        mmad_l1_wait_l1a_event, mmad_l1_wait_l1b_event,                        \
        l1a_wait_mmad_l1_event, l1b_wait_mmad_l1_event, kloop_db_cond,         \
        back_pipe_m_pipe_mte1_db_event0, back_pipe_m_pipe_mte1_db_event1,      \
        unit_flag_mode, unit_flag_group_id);                                   \
  }

#define DECLARE_MMA_TILE_HF32(src_scope, dst_scope, dim, src_type, dst_type,   \
                              bias_type)                                       \
  __aicore__ __attribute__((always_inline)) void                               \
      _mlir_ciface_mma_tile_##src_type##_to_##dst_type##_hf32(                 \
          memref_t<__##src_scope##__ src_type, dim> *src0,                     \
          memref_t<__##src_scope##__ src_type, dim> *src1, bool init,          \
          int64_t m, int64_t k, int64_t n,                                     \
          memref_t<__##dst_scope##__ dst_type, 4> *dst,                        \
          memref_t<int32_t, 0> *ping_pong_signal,                              \
          int64_t mmad_l1_wait_l1a_event, int64_t mmad_l1_wait_l1b_event,      \
          int64_t l1a_wait_mmad_l1_event, int64_t l1b_wait_mmad_l1_event,      \
          int64_t kloop_db_cond, int64_t back_pipe_m_pipe_mte1_db_event0,      \
          int64_t back_pipe_m_pipe_mte1_db_event1, UNIT_FLAG unit_flag_mode,   \
          int64_t unit_flag_group_id)

#define REGISTER_MMA_TILE_HF32(src_scope, dst_scope, dim, src_type, dst_type,  \
                               bias_type)                                      \
  DECLARE_MMA_TILE_HF32(src_scope, dst_scope, dim, src_type, dst_type,         \
                        bias_type) {                                           \
    mma_tile_core<src_type, dst_type, bias_type, false, false, true>(          \
        src0, src1, init, m, k, n, dst, ping_pong_signal,                      \
        mmad_l1_wait_l1a_event, mmad_l1_wait_l1b_event,                        \
        l1a_wait_mmad_l1_event, l1b_wait_mmad_l1_event, kloop_db_cond,         \
        back_pipe_m_pipe_mte1_db_event0, back_pipe_m_pipe_mte1_db_event1,      \
        unit_flag_mode, unit_flag_group_id);                                   \
  }

#define DECLARE_MMA_TILE_TA_HF32(src_scope, dst_scope, dim, src_type,          \
                                 dst_type, bias_type)                          \
  __aicore__ __attribute__((always_inline)) void                               \
      _mlir_ciface_mma_tile_##src_type##_to_##dst_type##_ta_hf32(              \
          memref_t<__##src_scope##__ src_type, dim> *src0,                     \
          memref_t<__##src_scope##__ src_type, dim> *src1, bool init,          \
          int64_t m, int64_t k, int64_t n,                                     \
          memref_t<__##dst_scope##__ dst_type, 4> *dst,                        \
          memref_t<int32_t, 0> *ping_pong_signal,                              \
          int64_t mmad_l1_wait_l1a_event, int64_t mmad_l1_wait_l1b_event,      \
          int64_t l1a_wait_mmad_l1_event, int64_t l1b_wait_mmad_l1_event,      \
          int64_t kloop_db_cond, int64_t back_pipe_m_pipe_mte1_db_event0,      \
          int64_t back_pipe_m_pipe_mte1_db_event1, UNIT_FLAG unit_flag_mode,   \
          int64_t unit_flag_group_id)

#define REGISTER_MMA_TILE_TA_HF32(src_scope, dst_scope, dim, src_type,         \
                                  dst_type, bias_type)                         \
  DECLARE_MMA_TILE_TA_HF32(src_scope, dst_scope, dim, src_type, dst_type,      \
                           bias_type) {                                        \
    mma_tile_core<src_type, dst_type, bias_type, true, false, true>(           \
        src0, src1, init, m, k, n, dst, ping_pong_signal,                      \
        mmad_l1_wait_l1a_event, mmad_l1_wait_l1b_event,                        \
        l1a_wait_mmad_l1_event, l1b_wait_mmad_l1_event, kloop_db_cond,         \
        back_pipe_m_pipe_mte1_db_event0, back_pipe_m_pipe_mte1_db_event1,      \
        unit_flag_mode, unit_flag_group_id);                                   \
  }

#define DECLARE_MMA_TILE_TB_HF32(src_scope, dst_scope, dim, src_type,          \
                                 dst_type, bias_type)                          \
  __aicore__ __attribute__((always_inline)) void                               \
      _mlir_ciface_mma_tile_##src_type##_to_##dst_type##_tb_hf32(              \
          memref_t<__##src_scope##__ src_type, dim> *src0,                     \
          memref_t<__##src_scope##__ src_type, dim> *src1, bool init,          \
          int64_t m, int64_t k, int64_t n,                                     \
          memref_t<__##dst_scope##__ dst_type, 4> *dst,                        \
          memref_t<int32_t, 0> *ping_pong_signal,                              \
          int64_t mmad_l1_wait_l1a_event, int64_t mmad_l1_wait_l1b_event,      \
          int64_t l1a_wait_mmad_l1_event, int64_t l1b_wait_mmad_l1_event,      \
          int64_t kloop_db_cond, int64_t back_pipe_m_pipe_mte1_db_event0,      \
          int64_t back_pipe_m_pipe_mte1_db_event1, UNIT_FLAG unit_flag_mode,   \
          int64_t unit_flag_group_id)

#define REGISTER_MMA_TILE_TB_HF32(src_scope, dst_scope, dim, src_type,         \
                                  dst_type, bias_type)                         \
  DECLARE_MMA_TILE_TB_HF32(src_scope, dst_scope, dim, src_type, dst_type,      \
                           bias_type) {                                        \
    mma_tile_core<src_type, dst_type, bias_type, false, true, true>(           \
        src0, src1, init, m, k, n, dst, ping_pong_signal,                      \
        mmad_l1_wait_l1a_event, mmad_l1_wait_l1b_event,                        \
        l1a_wait_mmad_l1_event, l1b_wait_mmad_l1_event, kloop_db_cond,         \
        back_pipe_m_pipe_mte1_db_event0, back_pipe_m_pipe_mte1_db_event1,      \
        unit_flag_mode, unit_flag_group_id);                                   \
  }

#define DECLARE_MMA_TILE_TA_TB_HF32(src_scope, dst_scope, dim, src_type,       \
                                    dst_type, bias_type)                       \
  __aicore__ __attribute__((always_inline)) void                               \
      _mlir_ciface_mma_tile_##src_type##_to_##dst_type##_ta_tb_hf32(           \
          memref_t<__##src_scope##__ src_type, dim> *src0,                     \
          memref_t<__##src_scope##__ src_type, dim> *src1, bool init,          \
          int64_t m, int64_t k, int64_t n,                                     \
          memref_t<__##dst_scope##__ dst_type, 4> *dst,                        \
          memref_t<int32_t, 0> *ping_pong_signal,                              \
          int64_t mmad_l1_wait_l1a_event, int64_t mmad_l1_wait_l1b_event,      \
          int64_t l1a_wait_mmad_l1_event, int64_t l1b_wait_mmad_l1_event,      \
          int64_t kloop_db_cond, int64_t back_pipe_m_pipe_mte1_db_event0,      \
          int64_t back_pipe_m_pipe_mte1_db_event1, UNIT_FLAG unit_flag_mode,   \
          int64_t unit_flag_group_id)

#define REGISTER_MMA_TILE_TA_TB_HF32(src_scope, dst_scope, dim, src_type,      \
                                     dst_type, bias_type)                      \
  DECLARE_MMA_TILE_TA_TB_HF32(src_scope, dst_scope, dim, src_type, dst_type,   \
                              bias_type) {                                     \
    mma_tile_core<src_type, dst_type, bias_type, true, true, true>(            \
        src0, src1, init, m, k, n, dst, ping_pong_signal,                      \
        mmad_l1_wait_l1a_event, mmad_l1_wait_l1b_event,                        \
        l1a_wait_mmad_l1_event, l1b_wait_mmad_l1_event, kloop_db_cond,         \
        back_pipe_m_pipe_mte1_db_event0, back_pipe_m_pipe_mte1_db_event1,      \
        unit_flag_mode, unit_flag_group_id);                                   \
  }

extern "C" {
REGISTER_BATCH_MMA_TILE(, half, float, false, false, false);
REGISTER_BATCH_MMA_TILE(_ta, half, float, true, false, false);
REGISTER_BATCH_MMA_TILE(_tb, half, float, false, true, false);
REGISTER_BATCH_MMA_TILE(_ta_tb, half, float, true, true, false);
REGISTER_BATCH_MMA_TILE(, bfloat16_t, float, false, false, false);
REGISTER_BATCH_MMA_TILE(_ta, bfloat16_t, float, true, false, false);
REGISTER_BATCH_MMA_TILE(_tb, bfloat16_t, float, false, true, false);
REGISTER_BATCH_MMA_TILE(_ta_tb, bfloat16_t, float, true, true, false);
REGISTER_BATCH_MMA_TILE(, float, float, false, false, false);
REGISTER_BATCH_MMA_TILE(_ta, float, float, true, false, false);
REGISTER_BATCH_MMA_TILE(_tb, float, float, false, true, false);
REGISTER_BATCH_MMA_TILE(_ta_tb, float, float, true, true, false);
REGISTER_BATCH_MMA_TILE(_hf32, float, float, false, false, true);
REGISTER_BATCH_MMA_TILE(_ta_hf32, float, float, true, false, true);
REGISTER_BATCH_MMA_TILE(_tb_hf32, float, float, false, true, true);
REGISTER_BATCH_MMA_TILE(_ta_tb_hf32, float, float, true, true, true);

#if defined(BSPUB_DAVINCI_BISHENGIR) && BSPUB_DAVINCI_BISHENGIR
REGISTER_MMA_TILE(cbuf, cc, 4, hifloat8_t, float, float);
#endif
REGISTER_MMA_TILE(cbuf, cc, 4, float8_e4m3_t, float, float);
REGISTER_MMA_TILE(cbuf, cc, 4, float8_e5m2_t, float, float);
REGISTER_MMA_TILE(cbuf, cc, 4, half, float, float);
REGISTER_MMA_TILE(cbuf, cc, 4, bfloat16_t, float, float);
REGISTER_MMA_TILE(cbuf, cc, 4, float, float, float);
REGISTER_MMA_TILE_HF32(cbuf, cc, 4, float, float, float);
REGISTER_MMA_TILE(cbuf, cc, 4, int8_t, int32_t, int32_t);
#if defined(BSPUB_DAVINCI_BISHENGIR) && BSPUB_DAVINCI_BISHENGIR
REGISTER_MMA_TILE_TA(cbuf, cc, 4, hifloat8_t, float, float);
#endif
REGISTER_MMA_TILE_TA(cbuf, cc, 4, float8_e4m3_t, float, float);
REGISTER_MMA_TILE_TA(cbuf, cc, 4, float8_e5m2_t, float, float);
REGISTER_MMA_TILE_TA(cbuf, cc, 4, half, float, float);
REGISTER_MMA_TILE_TA(cbuf, cc, 4, bfloat16_t, float, float);
REGISTER_MMA_TILE_TA(cbuf, cc, 4, float, float, float);
REGISTER_MMA_TILE_TA_HF32(cbuf, cc, 4, float, float, float);
REGISTER_MMA_TILE_TA(cbuf, cc, 4, int8_t, int32_t, int32_t);
#if defined(BSPUB_DAVINCI_BISHENGIR) && BSPUB_DAVINCI_BISHENGIR
REGISTER_MMA_TILE_TB(cbuf, cc, 4, hifloat8_t, float, float);
#endif
REGISTER_MMA_TILE_TB(cbuf, cc, 4, float8_e4m3_t, float, float);
REGISTER_MMA_TILE_TB(cbuf, cc, 4, float8_e5m2_t, float, float);
REGISTER_MMA_TILE_TB(cbuf, cc, 4, half, float, float);
REGISTER_MMA_TILE_TB(cbuf, cc, 4, bfloat16_t, float, float);
REGISTER_MMA_TILE_TB(cbuf, cc, 4, float, float, float);
REGISTER_MMA_TILE_TB_HF32(cbuf, cc, 4, float, float, float);
REGISTER_MMA_TILE_TB(cbuf, cc, 4, int8_t, int32_t, int32_t);
#if defined(BSPUB_DAVINCI_BISHENGIR) && BSPUB_DAVINCI_BISHENGIR
REGISTER_MMA_TILE_TA_TB(cbuf, cc, 4, hifloat8_t, float, float);
#endif
REGISTER_MMA_TILE_TA_TB(cbuf, cc, 4, float8_e4m3_t, float, float);
REGISTER_MMA_TILE_TA_TB(cbuf, cc, 4, float8_e5m2_t, float, float);
REGISTER_MMA_TILE_TA_TB(cbuf, cc, 4, half, float, float);
REGISTER_MMA_TILE_TA_TB(cbuf, cc, 4, bfloat16_t, float, float);
REGISTER_MMA_TILE_TA_TB(cbuf, cc, 4, float, float, float);
REGISTER_MMA_TILE_TA_TB_HF32(cbuf, cc, 4, float, float, float);
REGISTER_MMA_TILE_TA_TB(cbuf, cc, 4, int8_t, int32_t, int32_t);
#if defined(BSPUB_DAVINCI_BISHENGIR) && BSPUB_DAVINCI_BISHENGIR
REGISTER_MMA_TILE_BIAS(cbuf, cc, 4, hifloat8_t, float, float);
#endif
REGISTER_MMA_TILE_BIAS(cbuf, cc, 4, float8_e4m3_t, float, float);
REGISTER_MMA_TILE_BIAS(cbuf, cc, 4, float8_e5m2_t, float, float);
REGISTER_MMA_TILE_BIAS(cbuf, cc, 4, half, float, float);
REGISTER_MMA_TILE_BIAS(cbuf, cc, 4, bfloat16_t, float, float);
REGISTER_MMA_TILE_BIAS(cbuf, cc, 4, float, float, float);
REGISTER_MMA_TILE_BIAS(cbuf, cc, 4, int8_t, int32_t, int32_t);
#if defined(BSPUB_DAVINCI_BISHENGIR) && BSPUB_DAVINCI_BISHENGIR
REGISTER_MMA_TILE_BIAS(cbuf, cc, 4, hifloat8_t, float, half);
#endif
REGISTER_MMA_TILE_BIAS(cbuf, cc, 4, float8_e4m3_t, float, half);
REGISTER_MMA_TILE_BIAS(cbuf, cc, 4, float8_e5m2_t, float, half);
REGISTER_MMA_TILE_BIAS(cbuf, cc, 4, half, float, half);
REGISTER_MMA_TILE_BIAS(cbuf, cc, 4, float, float, half);
REGISTER_MMA_TILE_BIAS(cbuf, cc, 4, bfloat16_t, float, half);

#if defined(BSPUB_DAVINCI_BISHENGIR) && BSPUB_DAVINCI_BISHENGIR
REGISTER_MMA_TILE_BIAS_TA(cbuf, cc, 4, hifloat8_t, float, float);
#endif
REGISTER_MMA_TILE_BIAS_TA(cbuf, cc, 4, float8_e4m3_t, float, float);
REGISTER_MMA_TILE_BIAS_TA(cbuf, cc, 4, float8_e5m2_t, float, float);
REGISTER_MMA_TILE_BIAS_TA(cbuf, cc, 4, half, float, float);
REGISTER_MMA_TILE_BIAS_TA(cbuf, cc, 4, bfloat16_t, float, float);
REGISTER_MMA_TILE_BIAS_TA(cbuf, cc, 4, float, float, float);
REGISTER_MMA_TILE_BIAS_TA(cbuf, cc, 4, int8_t, int32_t, int32_t);
#if defined(BSPUB_DAVINCI_BISHENGIR) && BSPUB_DAVINCI_BISHENGIR
REGISTER_MMA_TILE_BIAS_TA(cbuf, cc, 4, hifloat8_t, float, half);
#endif
REGISTER_MMA_TILE_BIAS_TA(cbuf, cc, 4, float8_e4m3_t, float, half);
REGISTER_MMA_TILE_BIAS_TA(cbuf, cc, 4, float8_e5m2_t, float, half);
REGISTER_MMA_TILE_BIAS_TA(cbuf, cc, 4, half, float, half);
REGISTER_MMA_TILE_BIAS_TA(cbuf, cc, 4, bfloat16_t, float, half);

#if defined(BSPUB_DAVINCI_BISHENGIR) && BSPUB_DAVINCI_BISHENGIR
REGISTER_MMA_TILE_BIAS_TB(cbuf, cc, 4, hifloat8_t, float, float);
#endif
REGISTER_MMA_TILE_BIAS_TB(cbuf, cc, 4, float8_e4m3_t, float, float);
REGISTER_MMA_TILE_BIAS_TB(cbuf, cc, 4, float8_e5m2_t, float, float);
REGISTER_MMA_TILE_BIAS_TB(cbuf, cc, 4, half, float, float);
REGISTER_MMA_TILE_BIAS_TB(cbuf, cc, 4, bfloat16_t, float, float);
REGISTER_MMA_TILE_BIAS_TB(cbuf, cc, 4, float, float, float);
REGISTER_MMA_TILE_BIAS_TB(cbuf, cc, 4, int8_t, int32_t, int32_t);
#if defined(BSPUB_DAVINCI_BISHENGIR) && BSPUB_DAVINCI_BISHENGIR
REGISTER_MMA_TILE_BIAS_TB(cbuf, cc, 4, hifloat8_t, float, half);
#endif
REGISTER_MMA_TILE_BIAS_TB(cbuf, cc, 4, float8_e4m3_t, float, half);
REGISTER_MMA_TILE_BIAS_TB(cbuf, cc, 4, float8_e5m2_t, float, half);
REGISTER_MMA_TILE_BIAS_TB(cbuf, cc, 4, half, float, half);
REGISTER_MMA_TILE_BIAS_TB(cbuf, cc, 4, bfloat16_t, float, half);
REGISTER_MMA_TILE_BIAS_TB(cbuf, cc, 4, float, float, half);

#if defined(BSPUB_DAVINCI_BISHENGIR) && BSPUB_DAVINCI_BISHENGIR
REGISTER_MMA_TILE_BIAS_TA_TB(cbuf, cc, 4, hifloat8_t, float, float);
#endif
REGISTER_MMA_TILE_BIAS_TA_TB(cbuf, cc, 4, float8_e4m3_t, float, float);
REGISTER_MMA_TILE_BIAS_TA_TB(cbuf, cc, 4, float8_e5m2_t, float, float);
REGISTER_MMA_TILE_BIAS_TA_TB(cbuf, cc, 4, half, float, float);
REGISTER_MMA_TILE_BIAS_TA_TB(cbuf, cc, 4, bfloat16_t, float, float);
REGISTER_MMA_TILE_BIAS_TA_TB(cbuf, cc, 4, float, float, float);
REGISTER_MMA_TILE_BIAS_TA_TB(cbuf, cc, 4, int8_t, int32_t, int32_t);
#if defined(BSPUB_DAVINCI_BISHENGIR) && BSPUB_DAVINCI_BISHENGIR
REGISTER_MMA_TILE_BIAS_TA_TB(cbuf, cc, 4, hifloat8_t, float, half);
#endif
REGISTER_MMA_TILE_BIAS_TA_TB(cbuf, cc, 4, float8_e4m3_t, float, half);
REGISTER_MMA_TILE_BIAS_TA_TB(cbuf, cc, 4, float8_e5m2_t, float, half);
REGISTER_MMA_TILE_BIAS_TA_TB(cbuf, cc, 4, half, float, half);
REGISTER_MMA_TILE_BIAS_TA_TB(cbuf, cc, 4, bfloat16_t, float, half);
REGISTER_MMA_TILE_BIAS_TA_TB(cbuf, cc, 4, float, float, half);

REGISTER_MMA_TILE_BIAS_HF32(cbuf, cc, 4, float, float, float);
REGISTER_MMA_TILE_BIAS_TA_HF32(cbuf, cc, 4, float, float, float);
REGISTER_MMA_TILE_BIAS_TB_HF32(cbuf, cc, 4, float, float, float);
REGISTER_MMA_TILE_BIAS_TA_TB_HF32(cbuf, cc, 4, float, float, float);
}
