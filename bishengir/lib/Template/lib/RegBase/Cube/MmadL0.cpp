//===- MmadL0.cpp - CATLASS MMAD on L0 tiles ------------------------------===//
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

#include "ArchDefs.h"

#if !BISHENG_TPL_REGBASE
#error "MmadL0 requires a regbase cube target"
#endif
#ifndef CATLASS_ARCH_A5_ENABLED
#define CATLASS_ARCH_A5_ENABLED
#endif

#include "Utils.h"
#include "ascendc_bisheng/ascendc_bisheng.hpp"
#include "catlass/detail/tag_to_layout.hpp"
#include "catlass/gemm/tile/tile_mmad.hpp"
#include "tla/tensor.hpp"
#include <type_traits>

namespace {

template <typename T, int64_t fractalWidth, typename QualifiedT>
__aicore__ __attribute__((always_inline)) uint32_t
checkedTileAddress(memref_t<QualifiedT, 4> *ref, int64_t outer, int64_t inner,
                   uint32_t capacityBytes, uint32_t alignmentBytes) {
  // The caller has bounded outer/inner before reaching this helper. Use
  // aligned, not allocated, and apply the element offset exactly once.
  constexpr int64_t fractal = 16 * fractalWidth;
  const int64_t elements = outer * inner * fractal;
  const int64_t capacity = capacityBytes / sizeof(T);
  if (ref->sizes[0] != outer || ref->sizes[1] != inner || ref->sizes[2] != 16 ||
      ref->sizes[3] != fractalWidth)
    trap();
  if (ref->strides[0] != inner * fractal || ref->strides[1] != fractal ||
      ref->strides[2] != fractalWidth || ref->strides[3] != 1)
    trap();
  if (elements > capacity)
    trap();
  if (ref->offset < 0 || ref->offset > capacity - elements)
    trap();
  if (ref->offset % (alignmentBytes / sizeof(T)) != 0)
    trap();

  const uint64_t base = reinterpret_cast<uint64_t>(ref->aligned);
  const uint64_t offsetBytes = ref->offset * sizeof(T);
  if (base > capacityBytes || offsetBytes > capacityBytes - base)
    trap();
  const uint64_t address = base + offsetBytes;
  if (address % alignmentBytes != 0 ||
      elements * sizeof(T) > capacityBytes - address)
    trap();
  return static_cast<uint32_t>(address);
}

template <typename T, bool WithBias, typename Acc>
__aicore__ __attribute__((always_inline)) void
mmadL0(memref_t<__ca__ T, 4> *a, memref_t<__cb__ T, 4> *b,
       memref_t<__cc__ Acc, 4> *c, uint64_t biasByteAddress, int64_t m,
       int64_t k, int64_t n, int64_t clear, uint8_t unitFlag = 0) {
  using namespace Catlass;
  using ArchTag = Arch::AtlasA5;
  constexpr int64_t inputKBlock = 32 / sizeof(T);
  // L0C uses a fixed 16x16 fractal for both f32 and i32 accumulators.
  constexpr int64_t l0CFractalWidth = 16;
  // Bound before multiplication and narrowing to MmadParams/LocalTensor.
  if (m <= 0 || m > 2048 || k <= 0 || k > 2048 || n <= 0 || n > 2048 ||
      m % 16 != 0 || k % inputKBlock != 0 || n % 16 != 0 ||
      (clear != 0 && clear != 1))
    trap();
  const uint32_t aAddress = checkedTileAddress<T, inputKBlock>(
      a, k / inputKBlock, m / 16, ArchTag::L0A_SIZE, 512);
  const uint32_t bAddress = checkedTileAddress<T, inputKBlock>(
      b, k / inputKBlock, n / 16, ArchTag::L0B_SIZE, 512);
  const uint32_t cAddress = checkedTileAddress<Acc, l0CFractalWidth>(
      c, n / 16, m / 16, ArchTag::L0C_SIZE, 1024);
  const uint32_t rows = static_cast<uint32_t>(m);
  const uint32_t cols = static_cast<uint32_t>(n);
  const uint32_t reduction = static_cast<uint32_t>(k);
  AscendCBisheng::LocalTensor<T> aData{AscendCBisheng::TPosition::A2, aAddress,
                                       rows * reduction};
  AscendCBisheng::LocalTensor<T> bData{AscendCBisheng::TPosition::B2, bAddress,
                                       reduction * cols};
  AscendCBisheng::LocalTensor<Acc> cData{AscendCBisheng::TPosition::CO1,
                                         cAddress, rows * cols};
  auto aTensor =
      tla::MakeTensor(aData, tla::MakeLayout<T, layout::zN>(rows, reduction),
                      Arch::PositionL0A{});
  auto bTensor =
      tla::MakeTensor(bData, tla::MakeLayout<T, layout::nZ>(reduction, cols),
                      Arch::PositionL0B{});
  auto cTensor = tla::MakeTensor(cData, tla::MakeLayoutL0C(rows, cols),
                                 Arch::PositionL0C{});
  Gemm::Tile::TileMmadTla<ArchTag, T, layout::zN> tileMmad;
  if constexpr (WithBias) {
    static_assert(std::is_same_v<Acc, float>,
                  "MMAD L0 bias requires an f32 accumulator");
    // The floating-point bias entry points do not expose a unit flag.
    if (biasByteAddress > ArchTag::BIAS_SIZE || biasByteAddress % 64 != 0 ||
        n * sizeof(float) > ArchTag::BIAS_SIZE - biasByteAddress)
      trap();
    AscendCBisheng::LocalTensor<float> biasData{
        AscendCBisheng::TPosition::C2, static_cast<uint32_t>(biasByteAddress),
        cols};
    auto biasTensor =
        tla::MakeTensor(biasData, tla::MakeLayout(cols), Arch::PositionBias{});
    tileMmad(cTensor, aTensor, bTensor, biasTensor, rows, cols, reduction,
             /*initC=*/false, /*unitFlag=*/uint8_t(0));
  } else {
    tileMmad(cTensor, aTensor, bTensor, rows, cols, reduction,
             /*initC=*/clear != 0, unitFlag);
  }
  // TileMmadTla owns the small-tile PIPE_M barrier. No additional barriers,
  // K loops, copies, allocations or slot selection belong in this wrapper.
}

} // namespace

// Rank-4 descriptors with i64 metadata, followed by explicit i64 scalars.
// The BiasBUF argument is an effective byte address.
extern "C" {
__aicore__ __attribute__((always_inline)) void
_mlir_ciface_mmadl0_int8_t_to_int32_t(memref_t<__ca__ int8_t, 4> *a,
                                      memref_t<__cb__ int8_t, 4> *b,
                                      memref_t<__cc__ int32_t, 4> *c, int64_t m,
                                      int64_t k, int64_t n, int64_t clear,
                                      int64_t unitFlag) {
  if (unitFlag < 0 || unitFlag == static_cast<int64_t>(UNIT_FLAG::RESERVED) ||
      unitFlag > static_cast<int64_t>(UNIT_FLAG::ENABLED_WITH_UPDATE))
    trap();
  mmadL0<int8_t, false>(a, b, c, 0, m, k, n, clear,
                        static_cast<uint8_t>(unitFlag));
}

__aicore__ __attribute__((always_inline)) void
_mlir_ciface_mmadl0_half_to_float(memref_t<__ca__ half, 4> *a,
                                  memref_t<__cb__ half, 4> *b,
                                  memref_t<__cc__ float, 4> *c, int64_t m,
                                  int64_t k, int64_t n, int64_t clear) {
  mmadL0<half, false>(a, b, c, 0, m, k, n, clear);
}

__aicore__ __attribute__((always_inline)) void
_mlir_ciface_mmadl0_half_to_float_bias(memref_t<__ca__ half, 4> *a,
                                       memref_t<__cb__ half, 4> *b,
                                       memref_t<__cc__ float, 4> *c,
                                       uint64_t biasByteAddress, int64_t m,
                                       int64_t k, int64_t n) {
  mmadL0<half, true>(a, b, c, biasByteAddress, m, k, n, 0);
}

__aicore__ __attribute__((always_inline)) void
_mlir_ciface_mmadl0_bfloat16_t_to_float(memref_t<__ca__ bfloat16_t, 4> *a,
                                        memref_t<__cb__ bfloat16_t, 4> *b,
                                        memref_t<__cc__ float, 4> *c, int64_t m,
                                        int64_t k, int64_t n, int64_t clear) {
  mmadL0<bfloat16_t, false>(a, b, c, 0, m, k, n, clear);
}

__aicore__ __attribute__((always_inline)) void
_mlir_ciface_mmadl0_bfloat16_t_to_float_bias(memref_t<__ca__ bfloat16_t, 4> *a,
                                             memref_t<__cb__ bfloat16_t, 4> *b,
                                             memref_t<__cc__ float, 4> *c,
                                             uint64_t biasByteAddress,
                                             int64_t m, int64_t k, int64_t n) {
  mmadL0<bfloat16_t, true>(a, b, c, biasByteAddress, m, k, n, 0);
}
}
