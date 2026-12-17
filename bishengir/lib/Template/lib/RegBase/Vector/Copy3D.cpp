/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include "ArchDefs.h"
#include "RegBase/DMAUtils.h"

template <typename T>
__aiv__ __attribute__((always_inline)) void
check_inputs_of_load_gm_to_ubuf_3d_core(memref_t<__gm__ T, 3> *src,
                                        memref_t<__ubuf__ T, 3> *dst,
                                        int64_t left_padding_num) {
#ifdef ENABLE_CPU_TRACE_INTRINSIC
  auto dst_ptr = dst->aligned + dst->offset - left_padding_num;
  auto stride0_ub = dst->strides[0];
  auto stride1_ub = dst->strides[1];
  auto stride2_ub = dst->strides[2];
  // A fully packed tile drives the DMA in Compact mode, where the UB strides
  // are byte granular by design. Kept inline because isUbufTileFullyPacked3d
  // lives in the reg-based section below. Mirrors the gates in
  // load_gm_to_ubuf_3d_core.
  bool packed_tile = left_padding_num == 0 && stride2_ub == 1 &&
                     stride1_ub == src->sizes[2] &&
                     stride0_ub == src->sizes[1] * src->sizes[2];
  assert(isAddress32ByteAligned(dst_ptr) &&
         "The starting address of dst must be 32byte aligned.");
  assert((packed_tile ||
          ((isSizeAlignedToBlock<T>(stride0_ub) || stride0_ub == 1) &&
           (isSizeAlignedToBlock<T>(stride1_ub) || stride1_ub == 1) &&
           (isSizeAlignedToBlock<T>(stride2_ub) || stride2_ub == 1))) &&
         "The dst strides[0]/strides[1]/strides[2] must be 1, aligned to "
         "block, or a fully packed tile without left padding.");
#endif
}

#if BISHENG_TPL_REGBASE
template <typename T>
__aiv__ __attribute__((always_inline)) bool
hasUnalignedUbufStrideFor3dDma(int64_t size1, int64_t size2, int64_t stride0_ub,
                               int64_t stride1_ub, int64_t stride0_gm,
                               int64_t stride1_gm) {
  if (stride1_ub == size2 && stride1_gm == size2) {
    return !isStrideAligned<T>(stride0_ub);
  }
  if (stride0_ub == stride1_ub * size1 && stride0_gm == stride1_gm * size1) {
    return !isStrideAligned<T>(stride1_ub);
  }
  if (!isStrideAligned<T>(stride0_ub)) {
    return true;
  }
  return !isStrideAligned<T>(stride1_ub);
}

/// Return "true" if the UB tile holds the transfer with no gap at any level,
/// so that every level's stride equals the length actually moved there. The
/// ALIGN_V2 descriptor then gets dst_stride == burst_len: the hardware's
/// Compact mode, whose UB stride is byte granular and need not be a multiple
/// of 32B (see CANN CopyGmToUbufAlignV2, PaddingMode::Compact). Compact mode
/// forbids padding, so callers must also require left_padding_num == 0.
///
/// The lengths are taken from the GM operand because that is what
/// load_gm_to_ubuf_3d_core_with_contiguous_last_dim uses to derive burst_len
/// and the UB gap. Judging packedness against the UB sizes instead would not
/// imply a zero gap whenever the two operands disagree.
template <typename T>
__aiv__ __attribute__((always_inline)) bool
isUbufTileFullyPacked3d(const memref_t<__gm__ T, 3> *gm,
                        const memref_t<__ubuf__ T, 3> *ub) {
  return ub->strides[2] == 1 && ub->strides[1] == gm->sizes[2] &&
         ub->strides[0] == gm->sizes[1] * gm->sizes[2];
}

// Address arithmetic guard only: the memref allocation remains the producer's
// responsibility. Never replace the missing allocation length with UB capacity.
template <typename T>
__aiv__ __attribute__((always_inline)) bool isBroadcastLayout3dValid(
    int64_t offset, int64_t planes, int64_t rows, int64_t width,
    int64_t planeStride, int64_t rowStride, int64_t innerStride) {
  constexpr int64_t limit = INT64_MAX / sizeof(T);
  if (offset < 0 || offset > limit || planes <= 0 || rows <= 0 ||
      width <= 0 || width > limit - offset || innerStride != 1 ||
      rowStride < width || rows - 1 > (limit - offset - width) / rowStride)
    return false;
  const int64_t planeSpan = (rows - 1) * rowStride + width;
  return planeStride >= planeSpan &&
         planes - 1 <= (limit - offset - planeSpan) / planeStride;
}

#if BISHENG_TPL_920R1
template <typename T>
__aiv__ __attribute__((always_inline)) bool canUseNddmaForOrdinaryLoad3d(
    const memref_t<__gm__ T, 3> *src, const memref_t<__ubuf__ T, 3> *dst,
    PadMode pad_mode, bool has_padding, EvictionPolicy eviction_policy,
    AtomicKind atomic_kind) {
  const int64_t planes = src->sizes[0];
  const int64_t rows = src->sizes[1];
  const int64_t width = src->sizes[2];
  const int64_t stride0_gm = src->strides[0];
  const int64_t stride0_ub = dst->strides[0];
  const int64_t stride1_gm = src->strides[1];
  const int64_t stride1_ub = dst->strides[1];
  const int64_t stride2_gm = src->strides[2];
  const int64_t stride2_ub = dst->strides[2];
  // Products below are evaluated only after the field bounds, and are
  // at most 20-by-32 bits. This is not an allocation-capacity proof:
  // ordinary load retains the original memref access domain.
  return pad_mode == PadMode::Null && !has_padding &&
         atomic_kind == AtomicKind::None &&
         eviction_policy == EvictionPolicy::EvictFirst && planes > 0 &&
         planes <= 0xfffff && rows > 0 && rows <= 0xfffff && width > 0 &&
         width <= 0xfffff && width % (128 / sizeof(T)) == 0 &&
         planes == dst->sizes[0] && rows == dst->sizes[1] &&
         width == dst->sizes[2] && stride2_gm == 1 && stride2_ub == 1 &&
         stride0_gm <= 0xffffffffLL && stride1_gm <= 0xffffffffLL &&
         stride0_ub <= 0xfffff && stride1_ub <= 0xfffff &&
         stride1_gm >= width && stride1_ub >= width &&
         stride0_gm >= rows * stride1_gm && stride0_ub >= rows * stride1_ub &&
         isStrideAligned<T>(stride0_ub) && isStrideAligned<T>(stride1_ub) &&
         src->offset >= 0 && dst->offset >= 0 &&
         src->offset <= INT64_MAX / sizeof(T) - (planes - 1) * stride0_gm -
                            (rows - 1) * stride1_gm - width &&
         dst->offset <= INT64_MAX / sizeof(T) - (planes - 1) * stride0_ub -
                            (rows - 1) * stride1_ub - width;
}

template <typename T>
__aiv__ __attribute__((always_inline)) bool
isBroadcastLoad3dValid(const memref_t<__gm__ T, 3> *src,
                       const memref_t<__ubuf__ T, 3> *dst,
                       AtomicKind atomic_kind, unsigned axes) {
  return sizeof(T) <= 4 && atomic_kind == AtomicKind::None &&
         (!(axes & 1) || (src->sizes[0] == 1 && dst->sizes[0] <= 0xfffff)) &&
         (!(axes & 2) || (src->sizes[1] == 1 && dst->sizes[1] <= 0xfffff)) &&
         (!(axes & 4) || (src->sizes[2] == 1 && dst->sizes[2] <= 0xfffff)) &&
         isBroadcastLayout3dValid<T>(src->offset, src->sizes[0], src->sizes[1],
                                     src->sizes[2], src->strides[0],
                                     src->strides[1], src->strides[2]) &&
         isBroadcastLayout3dValid<T>(dst->offset, dst->sizes[0], dst->sizes[1],
                                     dst->sizes[2], dst->strides[0],
                                     dst->strides[1], dst->strides[2]);
}
#endif

/// Core func of loading GM -> UB, 3D
/// UB starting address must be 32B aligned; otherwise, it degrades to looped
/// scalar transfer.
/// + `UB&GM stride[2] == 1`: last dimension contiguous
///   - `load_gm_to_ubuf_3d_core_with_contiguous_last_dim`
/// + `UB|GM stride[2] != 1`: last dimension non-contiguous
///   + `UB&GM stride[1] == stride[2] * size[2]`: dimension 1 contiguous
///     + `UB&GM stride[0] == stride[1] * size[1]`: dimension 0 contiguous
///       - Convert to 2D: `offset2D = offset3D, size2D = [size3D[0] * size3D[1]
///       * size3D[2], 1], stride2D = [stride3D[2], 1]`
///         `load_gm_to_ubuf_2d_core_with_contiguous_last_dim`
///     + `UB|GM stride[0] != stride[1] * size[1]`: dimension 0 non-contiguous
///       - Convert to 3D: `newOffset3D = offset3D, newSize3D = [size3D[0],
///       size3D[1] * size3D[2], 1], newStride3D = [stride3D[0], stride3D[2],
///       1]`
///         `load_gm_to_ubuf_3d_core_with_contiguous_last_dim`, where in the new
///         3D tensor both dimension 0 and 1 are non-contiguous
///   + `UB|GM stride[1] != stride[2] * size[2]`: dimension 1 non-contiguous
///     + `UB&GM stride[0] == stride[1] * size[1]`: dimension 0 contiguous
///       - Convert to 3D: `newOffset3D = offset3D, newSize3D = [size3D[0] *
///       size3D[1], size3D[2], 1], newStride3D = [stride3D[1], stride3D[2], 1]`
///         `load_gm_to_ubuf_3d_core_with_contiguous_last_dim`, where in the new
///         3D tensor both dimension 0 and 1 are non-contiguous
///     + `UB|GM stride[0] != stride[1] * size[1]`: dimension 0 non-contiguous
///       fall back to looped scalar transfer. Because non-contiguous last
///       dimension restricts burst to transfer only one element, and both
///       higher dimensions being non-contiguous prevents axis merging. One
///       would need to hoist dimension 0 or 1 as an outer for-loop, and also
///       check 32B alignment of these axes. This essentially becomes looped
///       scalar transfer. Although in some corner cases with two nested
///       for-loops where both higher-dimension strides are multiples of 32B,
///       DMA transferring multiple bursts per instruction might yield slightly
///       better performance than pure scalar transfer, this corner case will
///       not be optimized for now.
template <typename T, bool DisableDCache = false>
__aiv__ __attribute__((always_inline)) void load_gm_to_ubuf_3d_core(
    memref_t<__gm__ T, 3> *src, memref_t<__ubuf__ T, 3> *dst, PadMode pad_mode,
    typename PadValueType<T>::type pad_value, int64_t left_padding_num,
    EvictionPolicy eviction_policy, AtomicKind atomic_kind = AtomicKind::None) {
#if BISHENG_TPL_920R1
  // Reuse the old rank-3 axis-mask dispatch, without its capacity/alignment
  // policies. A legal narrow row must retain broadcast semantics in scalar.
  if (pad_mode == PadMode::Null && left_padding_num == 0 &&
      (src->sizes[0] != dst->sizes[0] || src->sizes[1] != dst->sizes[1] ||
       src->sizes[2] != dst->sizes[2])) {
    if (is_no_op<3>(dst->sizes))
      return;
    const unsigned axes = (src->sizes[0] != dst->sizes[0] ? 1 : 0) |
                          (src->sizes[1] != dst->sizes[1] ? 2 : 0) |
                          (src->sizes[2] != dst->sizes[2] ? 4 : 0);
    const bool valid =
        isBroadcastLoad3dValid<T>(src, dst, atomic_kind, axes);
    const bool encodable = dst->sizes[0] <= 0xfffff &&
        dst->sizes[1] <= 0xfffff && dst->sizes[2] <= 0xfffff &&
        dst->strides[0] <= 0xfffff && dst->strides[1] <= 0xfffff &&
        src->strides[0] <= 0xffffffffLL && src->strides[1] <= 0xffffffffLL;
    if (!valid) {
      __builtin_cce_trap_mov(1);
      return;
    }
    if constexpr (sizeof(T) <= 4) {
      if (encodable && dst->sizes[2] % (128 / sizeof(T)) == 0) {
        load_gm_to_ubuf_3d_by_nddma<T>(
            src, dst, static_cast<uint8_t>(eviction_policy), axes);
        return;
      }
    }
    load_gm_to_ubuf_3d_by_scalar_brc_pad<T, DisableDCache>(src, dst, axes);
    return;
  }
#endif
  if (is_no_op<3>(src->sizes)) {
    return;
  }

  using PadValueT = typename PadValueType<T>::type;
  if (pad_mode == PadMode::Value) {
    INTRINSIC(set_mov_pad_val, *((uint64_t *)((PadValueT *)(&pad_value))));
  } else if (pad_mode == PadMode::Null) {
    INTRINSIC(set_mov_pad_val, 0);
  }

  // Input parameter constraints assert.
  check_inputs_of_load_gm_to_ubuf_3d_core(src, dst, left_padding_num);

  auto dst_ptr = dst->aligned + dst->offset;
  if (!isAddress32ByteAligned(dst_ptr)) {
    load_gm_to_ubuf_3d_by_scalar<T, DisableDCache>(src, dst);
    return;
  }

  uint8_t l2_cache_ctl = static_cast<uint8_t>(eviction_policy);
  const int64_t stride2_gm = src->strides[2];
  const int64_t stride2_ub = dst->strides[2];
  bool has_padding = left_padding_num != 0;
  const int64_t stride0_ub = dst->strides[0];
  const int64_t stride1_ub = dst->strides[1];
  const int64_t stride0_gm = src->strides[0];
  const int64_t stride1_gm = src->strides[1];
  // nddma_desc::loop_desc holds strides in unsigned bitfields, so a negative
  // stride (e.g. a flipped axis) would be reinterpreted as a huge positive
  // offset. Keep those on the scalar path.
  if (stride0_gm < 0 || stride1_gm < 0 || stride2_gm < 0 || stride0_ub < 0 ||
      stride1_ub < 0 || stride2_ub < 0) [[unlikely]] {
    load_gm_to_ubuf_3d_by_scalar<T, DisableDCache>(src, dst);
    return;
  }
#if BISHENG_TPL_920R1
  if constexpr (sizeof(T) <= 4) {
    // The existing 3D emitter has the default cache policy. Leave other
    // policies on the original path instead of silently dropping them.
    if (canUseNddmaForOrdinaryLoad3d<T>(src, dst, pad_mode, has_padding,
                                        eviction_policy, atomic_kind)) {
      load_gm_to_ubuf_3d_by_nddma<T>(src, dst);
      return;
    }
  }
#endif

  if (((stride0_gm < stride1_gm || stride1_gm < stride2_gm) ||
       (stride0_ub < stride1_ub || stride1_ub < stride2_ub))) {
#if BISHENG_TPL_920R1
    // A6 cost model: when the rows stay contiguous and the UB row/plane
    // strides are 32B aligned, block DMA is the faster engine; everything
    // else keeps the descriptor.
    if (stride2_gm == 1 && stride2_ub == 1 && !has_padding &&
        !hasUnalignedUbufStrideFor3dDma<T>(dst->sizes[1], dst->sizes[2],
                                           dst->strides[0], dst->strides[1],
                                           src->strides[0], src->strides[1])) {
      load_gm_to_ubuf_3d_core_with_contiguous_last_dim<T, DisableDCache>(
          src, dst, left_padding_num, l2_cache_ctl);
      return;
    }
#endif
    // Implicit transposition scenarios
    if constexpr (std::is_same_v<T, int64_t> || std::is_same_v<T, uint64_t>) {
      load_gm_to_ubuf_3d_by_scalar<T, DisableDCache>(src, dst);
    } else {
      load_gm_to_ubuf_3d_by_nddma<T>(src, dst);
    }
    return;
  }

  if (stride2_gm == 1 && stride2_ub == 1) [[likely]] {
    // last dimension is contiguous
    if (!has_padding && !isUbufTileFullyPacked3d<T>(src, dst) &&
        hasUnalignedUbufStrideFor3dDma<T>(dst->sizes[1], dst->sizes[2],
                                          dst->strides[0], dst->strides[1],
                                          src->strides[0], src->strides[1])) {
      load_gm_to_ubuf_3d_by_scalar<T, DisableDCache>(src, dst);
      return;
    }
    load_gm_to_ubuf_3d_core_with_contiguous_last_dim<T, DisableDCache>(
        src, dst, left_padding_num, l2_cache_ctl);
#if BISHENG_TPL_C310
    if constexpr (std::is_same_v<T, int64_t> || std::is_same_v<T, uint64_t>) {
      const int64_t width = src->sizes[2];
      const int64_t rows = dst->sizes[1];
      const int64_t planes = dst->sizes[0];
      constexpr int64_t block = INTR_BYTES_PER_BLOCK / sizeof(T);
      const int64_t paddedWidth = CEIL_FACTOR(width, block);
      const auto padBits = static_cast<uint64_t>(pad_value);
      if (pad_mode == PadMode::Value && left_padding_num == 0 &&
          static_cast<uint32_t>(padBits) != (padBits >> 32) &&
          src->sizes[0] == planes && src->sizes[1] == rows &&
          width == dst->sizes[2] && width % block != 0 &&
          stride1_ub >= paddedWidth && stride1_ub % block == 0 &&
          (planes == 1 ||
           (stride0_ub % block == 0 && stride0_ub >= paddedWidth &&
            (stride0_ub - paddedWidth) / stride1_ub >= rows - 1))) {
        INTRINSIC(set_flag, PIPE_MTE2, PIPE_V, LIB_EVENT_ID0);
        INTRINSIC(wait_flag, PIPE_MTE2, PIPE_V, LIB_EVENT_ID0);
        for (int64_t plane = 0; plane < planes; ++plane) {
          memref_t<__ubuf__ T, 2> view{dst->allocated,
                                       dst->aligned,
                                       dst->offset + plane * stride0_ub,
                                       {rows, width},
                                       {stride1_ub, 1}};
          for (int64_t first = 0; first < rows; first += INTR_MAX_REPEAT_CNTS) {
            int64_t count = rows - first;
            apply_padding_b64<T, 2>(
                &view, 0, first, static_cast<int64_t>(pad_value),
                count < INTR_MAX_REPEAT_CNTS ? count : INTR_MAX_REPEAT_CNTS);
          }
        }
        INTRINSIC(set_flag, PIPE_V, PIPE_MTE3, LIB_EVENT_ID0);
        INTRINSIC(wait_flag, PIPE_V, PIPE_MTE3, LIB_EVENT_ID0);
      }
    }
#endif
    return;
  }
  // last dimension is not contiguous
  // axis 1 is contiguous
  const int64_t size0 = dst->sizes[0];
  const int64_t size1 = dst->sizes[1];
  const int64_t size2 = dst->sizes[2];
  if (stride1_ub == stride2_ub * size2 && stride1_gm == stride2_gm * size2) {
    // axis 0 is contiguous
    if (stride0_ub == stride1_ub * size1 && stride0_gm == stride1_gm * size1) {
      if (!has_padding && !isStrideAligned<T>(stride2_ub)) {
        load_gm_to_ubuf_3d_by_scalar<T, DisableDCache>(src, dst);
        return;
      }
      memref_t<__gm__ T, 2> gm_2d{src->allocated,
                                  src->aligned,
                                  src->offset,
                                  {size0 * size1 * size2, 1},
                                  {stride2_gm, 1}};
      memref_t<__ubuf__ T, 2> ub_2d{dst->allocated,
                                    dst->aligned,
                                    dst->offset,
                                    {size0 * size1 * size2, 1},
                                    {stride2_ub, 1}};
      load_gm_to_ubuf_2d_core_with_contiguous_last_dim<T, DisableDCache>(
          &gm_2d, &ub_2d, left_padding_num, l2_cache_ctl);
      return;
    }
    // axis 0 is non-contiguous
    memref_t<__gm__ T, 3> gm_3d{src->allocated,
                                src->aligned,
                                src->offset,
                                {size0, size1 * size2, 1},
                                {stride0_gm, stride2_gm, 1}};
    memref_t<__ubuf__ T, 3> ub_3d{dst->allocated,
                                  dst->aligned,
                                  dst->offset,
                                  {size0, size1 * size2, 1},
                                  {stride0_ub, stride2_ub, 1}};
    if (!has_padding && !isUbufTileFullyPacked3d<T>(&gm_3d, &ub_3d) &&
        hasUnalignedUbufStrideFor3dDma<T>(ub_3d.sizes[1], ub_3d.sizes[2],
                                          ub_3d.strides[0], ub_3d.strides[1],
                                          gm_3d.strides[0], gm_3d.strides[1])) {
      load_gm_to_ubuf_3d_by_scalar<T, DisableDCache>(src, dst);
      return;
    }
    load_gm_to_ubuf_3d_core_with_contiguous_last_dim<T, DisableDCache>(
        &gm_3d, &ub_3d, left_padding_num, l2_cache_ctl);
    return;
  }
  // axis 1 is non-contiguous
  // axis 0 is contiguous
  if (stride0_ub == stride1_ub * size1 && stride0_gm == stride1_gm * size1) {
    memref_t<__gm__ T, 3> gm_3d{src->allocated,
                                src->aligned,
                                src->offset,
                                {size0 * size1, size2, 1},
                                {stride1_gm, stride2_gm, 1}};
    memref_t<__ubuf__ T, 3> ub_3d{dst->allocated,
                                  dst->aligned,
                                  dst->offset,
                                  {size0 * size1, size2, 1},
                                  {stride1_ub, stride2_ub, 1}};
    if (!has_padding && !isUbufTileFullyPacked3d<T>(&gm_3d, &ub_3d) &&
        hasUnalignedUbufStrideFor3dDma<T>(ub_3d.sizes[1], ub_3d.sizes[2],
                                          ub_3d.strides[0], ub_3d.strides[1],
                                          gm_3d.strides[0], gm_3d.strides[1])) {
      load_gm_to_ubuf_3d_by_scalar<T, DisableDCache>(src, dst);
      return;
    }
    load_gm_to_ubuf_3d_core_with_contiguous_last_dim<T, DisableDCache>(
        &gm_3d, &ub_3d, left_padding_num, l2_cache_ctl);
    return;
  }
  // axis 0 is non-contiguous
  load_gm_to_ubuf_3d_by_scalar<T, DisableDCache>(src, dst);
  return;
}
#else
///========================================
/// m300 arch
///========================================
template <typename T, bool DisableDCache = false>
__aiv__ __attribute__((always_inline)) void load_gm_to_ubuf_3d_core(
    memref_t<__gm__ T, 3> *src, memref_t<__ubuf__ T, 3> *dst, PadMode pad_mode,
    typename PadValueType<T>::type pad_value, int64_t left_padding_num,
    EvictionPolicy eviction_policy, AtomicKind atomic_kind = AtomicKind::None) {
  if (is_no_op<3>(src->sizes)) {
    return;
  }

  using PadValueT = typename PadValueType<T>::type;
  if (pad_mode == PadMode::Value) {
    INTRINSIC(set_mov_pad_val, *((uint64_t *)((PadValueT *)(&pad_value))));
  } else if (pad_mode == PadMode::Null) {
    INTRINSIC(set_mov_pad_val, 0);
  }

  // Input parameter constraints assert.
  check_inputs_of_load_gm_to_ubuf_3d_core(src, dst, left_padding_num);

  uint8_t l2_cache_ctl = static_cast<uint8_t>(eviction_policy);
  // deal copy memref<1x1x1> to memref<1x1x1>
  if (dst->sizes[0] == 1 && dst->sizes[1] == 1 && dst->sizes[2] == 1) {
    auto src_ptr = src->aligned + src->offset;
    auto dst_ptr = dst->aligned + dst->offset;
    load_gm_to_ubuf_intrin_core(src_ptr, 0, dst_ptr, 0, 1, 1 * sizeof(T),
                                left_padding_num, 0, 0, l2_cache_ctl);
    return;
  }

  if (src->strides[2] == 1 && dst->strides[2] == 1) [[likely]] {
    // last dimension is contiguous
    load_gm_to_ubuf_3d_core_with_contiguous_last_dim<T, DisableDCache>(
        src, dst, left_padding_num, l2_cache_ctl);
    return;
  }

  int64_t stride0_ub = dst->strides[0];
  int64_t stride1_ub = dst->strides[1];
  int64_t stride2_ub = dst->strides[2];
  int64_t stride0_gm = src->strides[0];
  int64_t stride1_gm = src->strides[1];
  int64_t stride2_gm = src->strides[2];
  constexpr int num_per_block = INTR_BYTES_PER_BLOCK / sizeof(T);

  if (((stride0_gm < stride1_gm || stride1_gm < stride2_gm) ||
       (stride0_ub < stride1_ub || stride1_ub < stride2_ub)) &&
      (stride0_ub % num_per_block != 0 || stride1_ub % num_per_block != 0 ||
       stride2_ub % num_per_block != 0)) {
    load_gm_to_ubuf_3d_by_scalar<T, DisableDCache>(src, dst);
    return;
  }

  // last dimension is not contiguous,
  // view the src (size0, size1, size2) with stride [stride0, stride1, stride2]
  // as viewed_src (size0, size1, size2, 1) with stride [stride0, stride1,
  // stride2, 1], where last dimension of viewed_src is contiguous

  int64_t size0 = src->sizes[0];
  int64_t size1 = src->sizes[1];
  int64_t size2 = src->sizes[2];

  // choose minimum dimension as dim0 and set the other two dimensions as dim1
  // and dim2
  int64_t min_axis = 0;
  int64_t min_size = size0;
  if (min_size > size1) {
    min_size = size1;
    min_axis = 1;
  }
  if (min_size > size2) {
    min_size = size2;
    min_axis = 2;
  }

  if (min_axis == 1) {
    size0 = src->sizes[1];
    size1 = src->sizes[0];
    stride0_ub = dst->strides[1];
    stride1_ub = dst->strides[0];
    stride0_gm = src->strides[1];
    stride1_gm = src->strides[0];
  } else if (min_axis == 2) {
    size0 = src->sizes[2];
    size1 = src->sizes[0];
    size2 = src->sizes[1];
    stride0_ub = dst->strides[2];
    stride1_ub = dst->strides[0];
    stride2_ub = dst->strides[1];
    stride0_gm = src->strides[2];
    stride1_gm = src->strides[0];
    stride2_gm = src->strides[1];
  }

  // throw dim0 as loop and map (dim1, dim2, 1) to the new 3d pattern to
  // guarantee the last axis is contiguous.
  for (int64_t i = 0; i < size0; i++) {
    int64_t offset_loop_gm = stride0_gm * i;
    int64_t offset_loop_ub = stride0_ub * i;

    memref_t<__gm__ T, 3> gm_3d = {src->allocated,
                                   src->aligned,
                                   src->offset + offset_loop_gm,
                                   {size1, size2, 1},
                                   {stride1_gm, stride2_gm, 1}};
    memref_t<__ubuf__ T, 3> ub_3d = {dst->allocated,
                                     dst->aligned,
                                     dst->offset + offset_loop_ub,
                                     {size1, size2, 1},
                                     {stride1_ub, stride2_ub, 1}};
    load_gm_to_ubuf_3d_core_with_contiguous_last_dim(
        &gm_3d, &ub_3d, left_padding_num, l2_cache_ctl);
  }
}
#endif

template <typename T>
__aiv__ __attribute__((always_inline)) void
check_inputs_of_store_ubuf_to_gm_3d_core(memref_t<__ubuf__ T, 3> *src,
                                         memref_t<__gm__ T, 3> *dst) {
#ifdef ENABLE_CPU_TRACE_INTRINSIC
  auto src_ptr = src->aligned + src->offset;
  auto stride0_ub = src->strides[0];
  auto stride1_ub = src->strides[1];
  auto stride2_ub = src->strides[2];
  assert(isAddress32ByteAligned(src_ptr) &&
         "The starting address of src must be 32byte aligned.");
  assert(((isSizeAlignedToBlock<T>(stride0_ub) || stride0_ub == 1) &&
          (isSizeAlignedToBlock<T>(stride1_ub) || stride1_ub == 1) &&
          (isSizeAlignedToBlock<T>(stride2_ub) || stride2_ub == 1)) &&
         "The src strides[0]/strides[1]/strides[2] must be 1 or aligned to"
         "block.");
#endif
}

#if BISHENG_TPL_REGBASE
/// Core func of loading UB -> GM, 3D
/// UB starting address must be 32B aligned; otherwise, it degrades to looped
/// scalar transfer.
/// + `UB&GM stride[2] == 1`: last dimension contiguous
///   - `store_ubuf_to_gm_3d_core_with_contiguous_last_dim`
/// + `UB|GM stride[2] != 1`: last dimension non-contiguous
///   + `UB&GM stride[1] == stride[2] * size[2]`: dimension 1 contiguous
///     + `UB&GM stride[0] == stride[1] * size[1]`: dimension 0 contiguous
///       - Convert to 2D: `offset2D = offset3D, size2D = [size3D[0] * size3D[1]
///       * size3D[2], 1], stride2D = [stride3D[2], 1]`
///         `store_ubuf_to_gm_2d_core_with_contiguous_last_dim`
///     + `UB|GM stride[0] != stride[1] * size[1]`: dimension 0 non-contiguous
///       - Convert to 3D: `newOffset3D = offset3D, newSize3D = [size3D[0],
///       size3D[1] * size3D[2], 1], newStride3D = [stride3D[0], stride3D[2],
///       1]`
///         `store_ubuf_to_gm_3d_core_with_contiguous_last_dim`, where in the
///         new 3D tensor both dimension 0 and 1 are non-contiguous
///   + `UB|GM stride[1] != stride[2] * size[2]`: dimension 1 non-contiguous
///     + `UB&GM stride[0] == stride[1] * size[1]`: dimension 0 contiguous
///       - Convert to 3D: `newOffset3D = offset3D, newSize3D = [size3D[0] *
///       size3D[1], size3D[2], 1], newStride3D = [stride3D[1], stride3D[2], 1]`
///         `store_ubuf_to_gm_3d_core_with_contiguous_last_dim`, where in the
///         new 3D tensor both dimension 0 and 1 are non-contiguous
///     + `UB|GM stride[0] != stride[1] * size[1]`: dimension 0 non-contiguous
///       fall back to looped scalar transfer. Because non-contiguous last
///       dimension restricts burst to transfer only one element, and both
///       higher dimensions being non-contiguous prevents axis merging. One
///       would need to hoist dimension 0 or 1 as an outer for-loop, and also
///       check 32B alignment of these axes. This essentially becomes looped
///       scalar transfer. Although in some corner cases with two nested
///       for-loops where both higher-dimension strides are multiples of 32B,
///       DMA transferring multiple bursts per instruction might yield slightly
///       better performance than pure scalar transfer, this corner case will
///       not be optimized for now.
template <typename T>
__aiv__ __attribute__((always_inline)) void
store_ubuf_to_gm_3d_core(memref_t<__ubuf__ T, 3> *src,
                         memref_t<__gm__ T, 3> *dst, AtomicKind atomic_kind) {
  if (is_no_op<3>(src->sizes)) {
    return;
  }

  // Input parameter constraints assert.
  check_inputs_of_store_ubuf_to_gm_3d_core(src, dst);

  INTRINSIC(set_mov_pad_val, 0);

  // arg for atomic op
  if (atomic_kind != AtomicKind::None) {
    INTRINSIC(pipe_barrier, PIPE_MTE3);
    set_atomic_kind<T>(atomic_kind);
  }

  auto src_ptr = src->aligned + src->offset;
  if (!isAddress32ByteAligned(src_ptr)) {
    store_ubuf_to_gm_3d_by_scalar<T>(src, dst);
    return;
  }

  const int64_t stride2_ub = src->strides[2];
  const int64_t stride2_gm = dst->strides[2];
  if (stride2_ub == 1 && stride2_gm == 1) [[likely]] {
    // last dimension is contiguous
    if (hasUnalignedUbufStrideFor3dDma<T>(src->sizes[1], src->sizes[2],
                                          src->strides[0], src->strides[1],
                                          dst->strides[0], dst->strides[1])) {
      store_ubuf_to_gm_3d_by_scalar<T>(src, dst);
      set_store_atomic_none(atomic_kind);
      return;
    }
    store_ubuf_to_gm_3d_core_with_contiguous_last_dim<T>(src, dst);
    set_store_atomic_none(atomic_kind);
    return;
  }
  // last dimension is not contiguous
  const int64_t stride0_ub = src->strides[0];
  const int64_t stride1_ub = src->strides[1];
  const int64_t stride0_gm = dst->strides[0];
  const int64_t stride1_gm = dst->strides[1];
  if (((stride0_gm < stride1_gm || stride1_gm < stride2_gm) ||
       (stride0_ub < stride1_ub || stride1_ub < stride2_ub))) {
    // Implicit transposition scenarios
    store_ubuf_to_gm_3d_by_scalar<T>(src, dst);
    return;
  }
  // axis 1 is contiguous
  const int64_t size0 = dst->sizes[0];
  const int64_t size1 = dst->sizes[1];
  const int64_t size2 = dst->sizes[2];
  if (stride1_ub == stride2_ub * size2 && stride1_gm == stride2_gm * size2) {
    // axis 0 is contiguous
    if (stride0_ub == stride1_ub * size1 && stride0_gm == stride1_gm * size1) {
      if (!isStrideAligned<T>(stride2_ub)) {
        store_ubuf_to_gm_3d_by_scalar<T>(src, dst);
        set_store_atomic_none(atomic_kind);
        return;
      }
      memref_t<__gm__ T, 2> gm_2d{dst->allocated,
                                  dst->aligned,
                                  dst->offset,
                                  {size0 * size1 * size2, 1},
                                  {stride2_gm, 1}};
      memref_t<__ubuf__ T, 2> ub_2d{src->allocated,
                                    src->aligned,
                                    src->offset,
                                    {size0 * size1 * size2, 1},
                                    {stride2_ub, 1}};
      store_ubuf_to_gm_2d_core_with_contiguous_last_dim<T>(&ub_2d, &gm_2d);
      set_store_atomic_none(atomic_kind);
      return;
    }
    // axis 0 is non-contiguous
    memref_t<__gm__ T, 3> gm_3d{dst->allocated,
                                dst->aligned,
                                dst->offset,
                                {size0, size1 * size2, 1},
                                {stride0_gm, stride2_gm, 1}};
    memref_t<__ubuf__ T, 3> ub_3d{src->allocated,
                                  src->aligned,
                                  src->offset,
                                  {size0, size1 * size2, 1},
                                  {stride0_ub, stride2_ub, 1}};
    if (hasUnalignedUbufStrideFor3dDma<T>(ub_3d.sizes[1], ub_3d.sizes[2],
                                          ub_3d.strides[0], ub_3d.strides[1],
                                          gm_3d.strides[0], gm_3d.strides[1])) {
      store_ubuf_to_gm_3d_by_scalar<T>(src, dst);
      set_store_atomic_none(atomic_kind);
      return;
    }
    store_ubuf_to_gm_3d_core_with_contiguous_last_dim<T>(&ub_3d, &gm_3d);
    set_store_atomic_none(atomic_kind);
    return;
  }
  // axis 1 is non-contiguous
  // axis 0 is contiguous
  if (stride0_ub == stride1_ub * size1 && stride0_gm == stride1_gm * size1) {
    memref_t<__gm__ T, 3> gm_3d{dst->allocated,
                                dst->aligned,
                                dst->offset,
                                {size0 * size1, size2, 1},
                                {stride1_gm, stride2_gm, 1}};
    memref_t<__ubuf__ T, 3> ub_3d{src->allocated,
                                  src->aligned,
                                  src->offset,
                                  {size0 * size1, size2, 1},
                                  {stride1_ub, stride2_ub, 1}};
    if (hasUnalignedUbufStrideFor3dDma<T>(ub_3d.sizes[1], ub_3d.sizes[2],
                                          ub_3d.strides[0], ub_3d.strides[1],
                                          gm_3d.strides[0], gm_3d.strides[1])) {
      store_ubuf_to_gm_3d_by_scalar<T>(src, dst);
      set_store_atomic_none(atomic_kind);
      return;
    }
    store_ubuf_to_gm_3d_core_with_contiguous_last_dim<T>(&ub_3d, &gm_3d);
    set_store_atomic_none(atomic_kind);
    return;
  }
  // axis 0 is non-contiguous
  store_ubuf_to_gm_3d_by_scalar<T>(src, dst);
  return;
}
#else
///========================================
/// m300 arch
///========================================
template <typename T>
__aiv__ __attribute__((always_inline)) void
store_ubuf_to_gm_3d_core(memref_t<__ubuf__ T, 3> *src,
                         memref_t<__gm__ T, 3> *dst, AtomicKind atomic_kind,
                         PadMode pad_mode = PadMode::Null,
                         T pad_value = set_pad_value_null<T>()) {
  if (is_no_op<3>(src->sizes)) {
    return;
  }

  // Input parameter constraints assert.
  check_inputs_of_store_ubuf_to_gm_3d_core(src, dst);

  if (pad_mode == PadMode::Value) {
    INTRINSIC(set_mov_pad_val, *((uint64_t *)((T *)(&pad_value))));
  } else if (pad_mode == PadMode::Null) {
    INTRINSIC(set_mov_pad_val, 0);
  }

  // arg for atomic op
  if (atomic_kind != AtomicKind::None) {
    INTRINSIC(pipe_barrier, PIPE_MTE3);
    set_atomic_kind<T>(atomic_kind);
  }

  // deal copy memref<1x1x1> to memref<1x1x1>
  auto src_ptr = src->aligned + src->offset;
  auto dst_ptr = dst->aligned + dst->offset;
  if (dst->sizes[0] == 1 && dst->sizes[1] == 1 && dst->sizes[2] == 1) {
    store_ubuf_to_gm_intrin_core(src_ptr, 0, dst_ptr, 0, 1, 1 * sizeof(T), 0,
                                 0);
    set_store_atomic_none(atomic_kind);
    return;
  }

  if (!isAddress32ByteAligned(src_ptr)) {
    store_ubuf_to_gm_3d_by_scalar(src, dst);
    return;
  }

  if (dst->strides[2] == 1 && src->strides[2] == 1) [[likely]] {
    // last dimension is contiguous
    store_ubuf_to_gm_3d_core_with_contiguous_last_dim(src, dst);
    set_store_atomic_none(atomic_kind);
    return;
  }

  // last dimension is not contiguous,
  // view the src (size0, size1, size2) with stride [stride0, stride1, stride2]
  // as viewed_src (size0, size1, size2, 1) with stride [stride0, stride1,
  // stride2, 1], where last dimension of viewed_src is contiguous
  constexpr int num_per_block = INTR_BYTES_PER_BLOCK / sizeof(T);
  if (src->strides[2] != 1 && src->strides[2] % num_per_block != 0) {
    store_ubuf_to_gm_3d_by_scalar(src, dst);
    return;
  }

  int64_t size0 = src->sizes[0];
  int64_t size1 = src->sizes[1];
  int64_t size2 = src->sizes[2];
  int64_t stride0_ub = src->strides[0];
  int64_t stride1_ub = src->strides[1];
  int64_t stride2_ub = src->strides[2];
  int64_t stride0_gm = dst->strides[0];
  int64_t stride1_gm = dst->strides[1];
  int64_t stride2_gm = dst->strides[2];

  // choose minimum dimension as dim0 and set the other two dimensions as dim1
  // and dim2
  int64_t min_axis = 0;
  int64_t min_size = size0;
  if (min_size > size1) {
    min_size = size1;
    min_axis = 1;
  }
  if (min_size > size2) {
    min_size = size2;
    min_axis = 2;
  }

  if (min_axis == 1) {
    size0 = src->sizes[1];
    size1 = src->sizes[0];
    stride0_ub = src->strides[1];
    stride1_ub = src->strides[0];
    stride0_gm = dst->strides[1];
    stride1_gm = dst->strides[0];
  } else if (min_axis == 2) {
    size0 = src->sizes[2];
    size1 = src->sizes[0];
    size2 = src->sizes[1];
    stride0_ub = src->strides[2];
    stride1_ub = src->strides[0];
    stride2_ub = src->strides[1];
    stride0_gm = dst->strides[2];
    stride1_gm = dst->strides[0];
    stride2_gm = dst->strides[1];
  }

  // throw dim0 as loop and map (dim1, dim2, 1) to the new 3d pattern to
  // guarantee the last axis is contiguous.
  for (int64_t i = 0; i < size0; i++) {
    int64_t offset_loop_gm = stride0_gm * i;
    int64_t offset_loop_ub = stride0_ub * i;

    memref_t<__gm__ T, 3> gm_3d = {dst->allocated,
                                   dst->aligned,
                                   dst->offset + offset_loop_gm,
                                   {size1, size2, 1},
                                   {stride1_gm, stride2_gm, 1}};
    memref_t<__ubuf__ T, 3> ub_3d = {src->allocated,
                                     src->aligned,
                                     src->offset + offset_loop_ub,
                                     {size1, size2, 1},
                                     {stride1_ub, stride2_ub, 1}};
    store_ubuf_to_gm_3d_core_with_contiguous_last_dim(&ub_3d, &gm_3d);
  }

  set_store_atomic_none(atomic_kind);
}
#endif

template <typename T>
__aiv__ __attribute__((always_inline)) void
check_inputs_of_copy_ubuf_to_ubuf_3d_core(memref_t<__ubuf__ T, 3> *src,
                                          memref_t<__ubuf__ T, 3> *dst) {
#ifdef ENABLE_CPU_TRACE_INTRINSIC
  const int64_t stride2_src = src->strides[2];
  const int64_t stride2_dst = dst->strides[2];
  assert((stride2_src == 1) && "Last dimension of src must be contiguous.");
  assert((stride2_dst == 1) && "Last dimension of dst must be contiguous.");
#endif
}

// clang-format off
/// core func of copy ub <-> ub, 3d
/// + `src&dst stride[2] == 1`: Last dimension is contiguous, use `copy_ubuf_to_ubuf_3d_core_with_contiguous_last_dim`
/// + `src|dst stride[2] != 1`: Does not satisfy burstLen being a multiple of 32B
///   + `src&dst stride[1] == stride[2] * size[2]`: Dimension 1 is contiguous
///     - `src&dst stride[0] == stride[1] * size[1]`: Dimension 0 is contiguous
///       Fold into 2D
///       ```
///       offset2D = offset3D, size2D = [size3D[0] * size3D[1] * size3D[2], 1], stride2D = [stride3D[2], 1]
///       copy_ubuf_to_ubuf_2d_core_with_contiguous_last_dim
///       ```
///     - `src|dst stride[0] != stride[1] * size[1]`: Dimension 0 is non-contiguous
///       ```
///       for i = [0, size3D[0]) {
///         offset2D = offset3D + i * stride3D[0], size2D = [size3D[1] * size3D[2], 1], stride2D = [stride3D[2], 1]
///         copy_ubuf_to_ubuf_2d_core_with_contiguous_last_dim
///       }
///       ```
///   + `src|dst stride[1] != stride[2] * size[2]`: Dimension 1 is non-contiguous;
///     since it involves a for-loop anyway, merging dimensions will not accelerate performance
///     ```
///     for i = [0, size3D[0]) {
///       for j = [0, size3D[1]) {
///         offset2D = offset3D + i * stride3D[0] + j * stride3D[1], size2D = [size3D[2], 1], stride2D = [stride3D[2], 1]
///         copy_ubuf_to_ubuf_2d_core_with_contiguous_last_dim
///       }
///     }
///     ```
// clang-format on
template <typename T>
__aiv__ __attribute__((always_inline)) void
copy_ubuf_to_ubuf_3d_core(memref_t<__ubuf__ T, 3> *src,
                          memref_t<__ubuf__ T, 3> *dst) {
  if (is_no_op<3>(src->sizes)) {
    return;
  }

  check_inputs_of_copy_ubuf_to_ubuf_3d_core(src, dst);

  const int64_t size0 = dst->sizes[0];
  const int64_t size1 = dst->sizes[1];
  const int64_t size2 = dst->sizes[2];
  if (size0 == 1 && size1 == 1 && size2 == 1) {
    // deal copy memref<1x1x1> to memref<1x1x1>
    memref_t<__ubuf__ T, 1> src_1d{
        src->allocated, src->aligned, src->offset, {1}, {1}};
    memref_t<__ubuf__ T, 1> dst_1d{
        dst->allocated, dst->aligned, dst->offset, {1}, {1}};
    copy_ubuf_to_ubuf_1d_core(&src_1d, &dst_1d);
    return;
  }

  const int64_t src_stride2 = src->strides[2];
  const int64_t dst_stride2 = dst->strides[2];
  // axis 2 is contiguous
  if (src_stride2 == 1 && dst_stride2 == 1) {
    copy_ubuf_to_ubuf_3d_core_with_contiguous_last_dim(src, dst);
    return;
  }
  const int64_t src_stride1 = src->strides[1];
  const int64_t dst_stride1 = dst->strides[1];
  const int64_t src_stride0 = src->strides[0];
  const int64_t dst_stride0 = dst->strides[0];
  if (src_stride1 == src_stride2 * size2 &&
      dst_stride1 == dst_stride2 * size2) {
    // axis 1 is contiguous
    if (src_stride0 == src_stride1 * size1 &&
        dst_stride0 == dst_stride1 * size1) {
      // axis 0 is contiguous
      memref_t<__ubuf__ T, 2> src2d{src->allocated,
                                    src->aligned,
                                    src->offset,
                                    {size0 * size1 * size2, 1},
                                    {src_stride2, 1}};
      memref_t<__ubuf__ T, 2> dst2d{dst->allocated,
                                    dst->aligned,
                                    dst->offset,
                                    {size0 * size1 * size2, 1},
                                    {dst_stride2, 1}};
      copy_ubuf_to_ubuf_2d_core_with_contiguous_last_dim<T>(&src2d, &dst2d);
      return;
    }
    // axis 0 is non-contiguous
    for (int64_t i = 0; i < size0; ++i) {
      memref_t<__ubuf__ T, 2> src2d{src->allocated,
                                    src->aligned,
                                    src->offset + i * src_stride0,
                                    {size1 * size2, 1},
                                    {src_stride2, 1}};
      memref_t<__ubuf__ T, 2> dst2d{dst->allocated,
                                    dst->aligned,
                                    dst->offset + i * dst_stride0,
                                    {size1 * size2, 1},
                                    {dst_stride2, 1}};
      copy_ubuf_to_ubuf_2d_core_with_contiguous_last_dim<T>(&src2d, &dst2d);
    }
    return;
  }
  // axis 1 is non-contiguous
  // even if axis 0 is contiguous, merging loop does not deliver faster impl.
  for (int64_t i = 0; i < size0; ++i) {
    for (int64_t j = 0; j < size1; ++j) {
      memref_t<__ubuf__ T, 2> src2d{src->allocated,
                                    src->aligned,
                                    src->offset + i * src_stride0 +
                                        j * src_stride1,
                                    {size2, 1},
                                    {src_stride2, 1}};
      memref_t<__ubuf__ T, 2> dst2d{dst->allocated,
                                    dst->aligned,
                                    dst->offset + i * dst_stride0 +
                                        j * dst_stride1,
                                    {size2, 1},
                                    {dst_stride2, 1}};
      copy_ubuf_to_ubuf_2d_core_with_contiguous_last_dim<T>(&src2d, &dst2d);
    }
  }
  return;
}

template <>
__aiv__ __attribute__((always_inline)) void
copy_ubuf_to_ubuf_3d_core(memref_t<__ubuf__ bool, 3> *src,
                          memref_t<__ubuf__ bool, 3> *dst) {
  // convert bool memref to int8 memref
  memref_t<__ubuf__ int8_t, 3> src_as_int8;
  memref_t<__ubuf__ int8_t, 3> dst_as_int8;
  view_as<bool, int8_t, 3>(src, &src_as_int8);
  view_as<bool, int8_t, 3>(dst, &dst_as_int8);

  copy_ubuf_to_ubuf_3d_core<int8_t>(&src_as_int8, &dst_as_int8);
}

#if BISHENG_TPL_REGBASE
template <typename T>
__aiv__ __attribute__((always_inline)) void
check_inputs_of_copy_ubuf_to_cbuf_3d_core(memref_t<__ubuf__ T, 3> *src,
                                          memref_t<__cbuf__ T, 3> *dst) {
#ifdef ENABLE_CPU_TRACE_INTRINSIC
  const int64_t stride2_src = src->strides[2];
  const int64_t stride2_dst = dst->strides[2];
  assert((stride2_src == 1) && "Last dimension of src must be contiguous.");
  assert((stride2_dst == 1) && "Last dimension of dst must be contiguous.");
#endif
}

/// core func of copy ub -> cbuf, 3d
/// constraints:
/// 1. stride2 must be 1
/// TODO: update for constraints on alignment
template <typename T>
__aiv__ __attribute__((always_inline)) void
copy_ubuf_to_cbuf_3d_core(memref_t<__ubuf__ T, 3> *src,
                          memref_t<__cbuf__ T, 3> *dst) {
  if (is_no_op<3>(src->sizes)) {
    return;
  }

  check_inputs_of_copy_ubuf_to_cbuf_3d_core(src, dst);

  if (dst->sizes[0] == 1 && dst->sizes[1] == 1 && dst->sizes[2] == 1) {
    // deal copy memref<1x1x1> to memref<1x1x1>
    memref_t<__ubuf__ T, 1> src_1d{
        src->allocated, src->aligned, src->offset, {1}, {1}};
    memref_t<__cbuf__ T, 1> dst_1d{
        dst->allocated, dst->aligned, dst->offset, {1}, {1}};
    copy_ubuf_to_cbuf_1d_core(&src_1d, &dst_1d);
    return;
  }

  copy_ubuf_to_cbuf_3d_core_with_contiguous_last_dim(src, dst);
}
#endif

extern "C" {
#if BISHENG_TPL_920R1
REGISTE_DMA_SPAN_LOAD(3, int8_t);
REGISTE_DMA_SPAN_LOAD(3, uint8_t);
REGISTE_DMA_SPAN_LOAD(3, int16_t);
REGISTE_DMA_SPAN_LOAD(3, uint16_t);
REGISTE_DMA_SPAN_LOAD(3, int32_t);
REGISTE_DMA_SPAN_LOAD(3, uint32_t);
REGISTE_DMA_SPAN_LOAD(3, half);
REGISTE_DMA_SPAN_LOAD(3, float);
REGISTE_DMA_SPAN_LOAD(3, bfloat16_t);
REGISTE_DMA_SPAN_LOAD(3, float8_e4m3_t);
REGISTE_DMA_SPAN_LOAD(3, float8_e5m2_t);
#endif

//===-------------------------------------------------------------------===//
// Load gm to ub, 3 dim
//===-------------------------------------------------------------------===//
REGISTE_DMA_LOAD(3, int8_t);
REGISTE_DMA_LOAD(3, uint8_t);
REGISTE_DMA_LOAD(3, int16_t);
REGISTE_DMA_LOAD(3, uint16_t);
REGISTE_DMA_LOAD(3, int32_t);
REGISTE_DMA_LOAD(3, uint32_t);
REGISTE_DMA_LOAD(3, int64_t);
REGISTE_DMA_LOAD(3, uint64_t);
REGISTE_DMA_LOAD(3, half);
REGISTE_DMA_LOAD(3, float);
REGISTE_DMA_LOAD(3, bfloat16_t);
#if BISHENG_TPL_REGBASE
#if defined(BSPUB_DAVINCI_BISHENGIR) && BSPUB_DAVINCI_BISHENGIR
REGISTE_DMA_LOAD_FP8(3, hifloat8_t);
#endif
REGISTE_DMA_LOAD_FP8(3, float8_e4m3_t);
REGISTE_DMA_LOAD_FP8(3, float8_e5m2_t);
#endif
//===-------------------------------------------------------------------===//
// Store ub to gm, 3 dim
//===-------------------------------------------------------------------===//
REGISTE_DMA_STORE(3, int8_t);
REGISTE_DMA_STORE(3, uint8_t);
REGISTE_DMA_STORE(3, int16_t);
REGISTE_DMA_STORE(3, uint16_t);
REGISTE_DMA_STORE(3, int32_t);
REGISTE_DMA_STORE(3, uint32_t);
REGISTE_DMA_STORE(3, int64_t);
REGISTE_DMA_STORE(3, uint64_t);
REGISTE_DMA_STORE(3, half);
REGISTE_DMA_STORE(3, float);
REGISTE_DMA_STORE(3, bfloat16_t);
#if BISHENG_TPL_REGBASE
#if defined(BSPUB_DAVINCI_BISHENGIR) && BSPUB_DAVINCI_BISHENGIR
REGISTE_DMA_STORE(3, hifloat8_t);
#endif
REGISTE_DMA_STORE(3, float8_e4m3_t);
REGISTE_DMA_STORE(3, float8_e5m2_t);
#endif
//===-------------------------------------------------------------------===//
// ub to ub, 3 dim
//===-------------------------------------------------------------------===//
REGISTE_DMA_UB_COPY(ubuf, ubuf, 3, bool)
REGISTE_DMA_UB_COPY(ubuf, ubuf, 3, int8_t)
REGISTE_DMA_UB_COPY(ubuf, ubuf, 3, uint8_t)
REGISTE_DMA_UB_COPY(ubuf, ubuf, 3, int16_t)
REGISTE_DMA_UB_COPY(ubuf, ubuf, 3, uint16_t)
REGISTE_DMA_UB_COPY(ubuf, ubuf, 3, int32_t)
REGISTE_DMA_UB_COPY(ubuf, ubuf, 3, uint32_t)
REGISTE_DMA_UB_COPY(ubuf, ubuf, 3, int64_t)
REGISTE_DMA_UB_COPY(ubuf, ubuf, 3, uint64_t)
REGISTE_DMA_UB_COPY(ubuf, ubuf, 3, half)
REGISTE_DMA_UB_COPY(ubuf, ubuf, 3, float)
REGISTE_DMA_UB_COPY(ubuf, ubuf, 3, bfloat16_t)
#if BISHENG_TPL_REGBASE
#if defined(BSPUB_DAVINCI_BISHENGIR) && BSPUB_DAVINCI_BISHENGIR
REGISTE_DMA_UB_COPY(ubuf, ubuf, 3, hifloat8_t);
#endif
REGISTE_DMA_UB_COPY(ubuf, ubuf, 3, float8_e4m3_t);
REGISTE_DMA_UB_COPY(ubuf, ubuf, 3, float8_e5m2_t);
#endif

#if BISHENG_TPL_REGBASE
//===-------------------------------------------------------------------===//
// ub to cbuf, 2 dim
//===-------------------------------------------------------------------===//
REGISTE_DMA_UB_COPY(ubuf, cbuf, 3, int8_t)
REGISTE_DMA_UB_COPY(ubuf, cbuf, 3, uint8_t)
REGISTE_DMA_UB_COPY(ubuf, cbuf, 3, int16_t)
REGISTE_DMA_UB_COPY(ubuf, cbuf, 3, uint16_t)
REGISTE_DMA_UB_COPY(ubuf, cbuf, 3, int32_t)
REGISTE_DMA_UB_COPY(ubuf, cbuf, 3, uint32_t)
#if defined(BSPUB_DAVINCI_BISHENGIR) && BSPUB_DAVINCI_BISHENGIR
REGISTE_DMA_UB_COPY(ubuf, cbuf, 3, hifloat8_t)
#endif
REGISTE_DMA_UB_COPY(ubuf, cbuf, 3, float8_e4m3_t)
REGISTE_DMA_UB_COPY(ubuf, cbuf, 3, float8_e5m2_t)
REGISTE_DMA_UB_COPY(ubuf, cbuf, 3, half)
REGISTE_DMA_UB_COPY(ubuf, cbuf, 3, float)
REGISTE_DMA_UB_COPY(ubuf, cbuf, 3, bfloat16_t)
#endif
}
