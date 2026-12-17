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
check_inputs_of_load_gm_to_ubuf_2d_core(memref_t<__gm__ T, 2> *src,
                                        memref_t<__ubuf__ T, 2> *dst,
                                        int64_t left_padding_num) {
#ifdef ENABLE_CPU_TRACE_INTRINSIC
  auto dst_ptr = dst->aligned + dst->offset - left_padding_num;
  auto stride0_ub = dst->strides[0];
  auto stride1_ub = dst->strides[1];
  // Compact mode drives the DMA with a byte-granular row stride by design
  // (dst_stride == burst_len, no padding), so a packed row is a third legal
  // form besides unit and block-aligned. Mirrors the gate in
  // load_gm_to_ubuf_2d_core.
  bool compact_row = left_padding_num == 0 && stride0_ub == dst->sizes[1];
  assert(isAddress32ByteAligned(dst_ptr) &&
         "The starting address of dst must be 32byte aligned.");
  assert(((isSizeAlignedToBlock<T>(stride0_ub) || stride0_ub == 1 ||
           compact_row) &&
          (isSizeAlignedToBlock<T>(stride1_ub) || stride1_ub == 1)) &&
         "The dst strides[0]/strides[1] must be 1, aligned to block, or a "
         "packed row without left padding.");
#endif
}

/// Rewrite padding for dst correctly in the case of b64 type by applying the
/// padding in intervals with b32 scalars
///
/// Constraints:
/// 1. dim of dst must be 2, stride_0 dst must be 1
/// 2. dst and pad_value are expected to be int64_t
template <typename T, typename = std::enable_if_t<std::is_same_v<T, int64_t> ||
                                                  std::is_same_v<T, uint64_t>>>
__aiv__ __attribute__((always_inline)) void
align_pad_for_load_b64_2d(memref_t<__ubuf__ T, 2> *dst, int64_t pad_value,
                          int64_t left_padding_num) {
  int64_t repeat_times = dst->sizes[0];
  int64_t loop_num = repeat_times / INTR_MAX_REPEAT_CNTS;
  for (int64_t i = 0; i < loop_num; ++i) {
    apply_padding_b64<T, 2>(dst, left_padding_num,
                            /*row_base=*/i * INTR_MAX_REPEAT_CNTS, pad_value,
                            INTR_MAX_REPEAT_CNTS);
  }
  if (repeat_times % INTR_MAX_REPEAT_CNTS != 0) {
    int64_t remain_repeat_times = repeat_times % INTR_MAX_REPEAT_CNTS;
    apply_padding_b64<T, 2>(dst, left_padding_num,
                            /*row_base=*/loop_num * INTR_MAX_REPEAT_CNTS,
                            pad_value, remain_repeat_times);
  }
}

#if BISHENG_TPL_REGBASE
#if BISHENG_TPL_920R1
template <typename T>
__aiv__ __attribute__((always_inline)) bool canUseNddmaForOrdinaryLoad2d(
    const memref_t<__gm__ T, 2> *src, const memref_t<__ubuf__ T, 2> *dst,
    PadMode pad_mode, int64_t left_padding_num, AtomicKind atomic_kind) {
  const int64_t rows = src->sizes[0];
  const int64_t width = src->sizes[1];
  const int64_t stride0_gm = src->strides[0];
  const int64_t stride0_ub = dst->strides[0];
  const int64_t stride1_gm = src->strides[1];
  const int64_t stride1_ub = dst->strides[1];
  return pad_mode == PadMode::Null && left_padding_num == 0 &&
         atomic_kind == AtomicKind::None && rows > 0 && rows <= 0xfffff &&
         width > 0 && width <= 0xfffff && width % (128 / sizeof(T)) == 0 &&
         rows == dst->sizes[0] && width == dst->sizes[1] && stride1_gm == 1 &&
         stride1_ub == 1 && stride0_gm >= width && stride0_gm <= 0xffffffffLL &&
         stride0_ub >= width && stride0_ub <= 0xfffff && src->offset >= 0 &&
         dst->offset >= 0 &&
         src->offset <=
             INT64_MAX / sizeof(T) - (rows - 1) * stride0_gm - width &&
         dst->offset <= INT64_MAX / sizeof(T) - (rows - 1) * stride0_ub - width;
}

template <typename T>
__aiv__ __attribute__((always_inline)) bool
isBroadcastLoad2dValid(const memref_t<__gm__ T, 2> *src,
                       const memref_t<__ubuf__ T, 2> *dst,
                       AtomicKind atomic_kind, bool axis0, bool axis1) {
  return sizeof(T) <= 4 && atomic_kind == AtomicKind::None &&
         (!axis0 || (src->sizes[0] == 1 && dst->sizes[0] <= 0xfffff)) &&
         (!axis1 || (src->sizes[1] == 1 && dst->sizes[1] <= 0xfffff)) &&
         src->sizes[0] > 0 &&
         src->sizes[1] > 0 && dst->sizes[0] > 0 && dst->sizes[1] > 0 &&
         src->strides[1] == 1 && dst->strides[1] == 1 &&
         src->strides[0] >= src->sizes[1] && dst->strides[0] >= dst->sizes[1] &&
         src->offset >= 0 && dst->offset >= 0 &&
         src->offset <= INT64_MAX / sizeof(T) &&
         dst->offset <= INT64_MAX / sizeof(T) &&
         src->sizes[1] <= INT64_MAX / sizeof(T) - src->offset &&
         dst->sizes[1] <= INT64_MAX / sizeof(T) - dst->offset &&
         src->sizes[0] - 1 <=
             (INT64_MAX / sizeof(T) - src->offset - src->sizes[1]) /
                 src->strides[0] &&
         dst->sizes[0] - 1 <=
             (INT64_MAX / sizeof(T) - dst->offset - dst->sizes[1]) /
                 dst->strides[0];
}
#endif

/// Admission for moving a 2D load whose UB destination is not 32B aligned by
/// NDDMA instead of a per-element scalar copy.
///
/// copy_gm_to_ubuf_align_v2 can only start a burst on a 32B boundary, while
/// nddma_out_to_ub addresses UB at element granularity: counts, steps and
/// padding are all element-granular, so the window is expressible as a
/// two-level descriptor whatever the destination alignment. The 128B
/// row-width condition of the neighbouring gates does not apply here; it
/// picks between two DMA engines, and the alternative here is the scalar
/// copy.
///
/// The descriptor is emitted without padding (lp = rp = 0): it moves exactly
/// the valid window and never writes in front of dst->offset, which is what
/// the scalar copy it replaces does, so the UB contents are the same.
///
/// Admission is therefore only about what the descriptor can encode:
/// unsigned 20-bit counts and destination steps, an unsigned source step, a
/// contiguous innermost axis on both sides, and matching extents (broadcast
/// shapes have their own paths above).
template <typename T>
__aiv__ __attribute__((always_inline)) bool
canUseNddmaForUnalignedLoad2d(const memref_t<__gm__ T, 2> *src,
                              const memref_t<__ubuf__ T, 2> *dst,
                              AtomicKind atomic_kind) {
  const int64_t rows = src->sizes[0];
  const int64_t width = src->sizes[1];
  // A repeated or overlapping source row is fine - the descriptor reads it
  // again, as the scalar loop does - but the destination rows must not
  // overlap, hence stride0_ub >= width.
  return atomic_kind == AtomicKind::None && rows > 0 && width > 0 &&
         rows <= 0xfffff && width <= 0xfffff && rows == dst->sizes[0] &&
         width == dst->sizes[1] && src->strides[1] == 1 &&
         dst->strides[1] == 1 && src->strides[0] >= 0 &&
         src->strides[0] <= 0xffffffffLL && dst->strides[0] >= width &&
         dst->strides[0] <= 0xfffff && src->offset >= 0 && dst->offset >= 0;
}

/// Core func of loading gm -> ub, 2D
/// UB starting address must be 32B aligned; otherwise, it degrades to looped
/// scalar transfer:
/// + `UB&GM stride[1] == 1`
///   - `load_gm_to_ubuf_2d_core_with_contiguous_last_dim`
/// + `UB|GM stride[1] != 1`
///   + `UB&GM stride[0] < stride[1]`: on-the-fly transpose (load supports
///   NDDMA)
///     - `load_gm_to_ubuf_2d_by_nddma`
///   + `UB&GM stride[0] == stride[1] * size[1]`: dimension 0 is contiguous
///     - `newOffset2D = offset2D, newSize2D = [size2D[0] * size2D[1], 1],
///     newStride2D = [stride2D[1], 1]`
///     - `load_gm_to_ubuf_2d_core_with_contiguous_last_dim`
///   + `UB|GM stride[0] != stride[1] * size[1]`: dimension 0 is non-contiguous
///     - `strideUB[0] * dtypeBytes % 32 == 0`
///         ```
///         for i = [0, size0) {
///           newOffset2D = offset2D + i * stride2D[0], newSize2D = [size2D[1],
///           1], newStride2D = [stride2D[1], 1]
///           load_gm_to_ubuf_2d_core_with_contiguous_last_dim
///         }
///         ```
///     - `strideUB[0] * dtypeBytes % 32 != 0`
///       looped scalar transfer, unless the UB rows are packed
///       (`strideUB[0] == size[1]`) and there is no left padding, in which
///       case the descriptor is emitted in Compact mode
template <typename T, bool DisableDCache = false>
__aiv__ __attribute__((always_inline)) void load_gm_to_ubuf_2d_core(
    memref_t<__gm__ T, 2> *src, memref_t<__ubuf__ T, 2> *dst, PadMode pad_mode,
    typename PadValueType<T>::type pad_value, int64_t left_padding_num,
    EvictionPolicy eviction_policy, AtomicKind atomic_kind = AtomicKind::None) {
  if (is_no_op<2>(src->sizes)) {
    return;
  }

#if BISHENG_TPL_920R1
  if (pad_mode == PadMode::Null && left_padding_num == 0 &&
      (src->sizes[0] != dst->sizes[0] || src->sizes[1] != dst->sizes[1]) &&
      is_no_op<2>(dst->sizes))
    return;
  // Carry verified unit-source broadcast geometry through the existing ABI,
  // before ordinary alignment checks and source-sized fallbacks.
  // Any extent difference enters the broadcast contract, mirroring the 3D
  // path: a differing axis is legal only when the source extent is 1, and the
  // validity check traps otherwise. Inferring the axes from
  // 'src == 1 && dst != 1' alone would skip the check when the destination
  // broadcast axis happens to be 1 at run time.
  const bool axis0 = src->sizes[0] != dst->sizes[0];
  const bool axis1 = src->sizes[1] != dst->sizes[1];
  if (pad_mode == PadMode::Null && left_padding_num == 0 && (axis0 || axis1)) {
    const bool valid =
        isBroadcastLoad2dValid<T>(src, dst, atomic_kind, axis0, axis1);
    if (!valid) {
      __builtin_cce_trap_mov(1);
      return;
    }
    const unsigned axes = (axis0 ? 1 : 0) | (axis1 ? 2 : 0);
    if constexpr (sizeof(T) <= 4) {
      // The new broadcast contract does not inherit ALIGN_V2's UB-start
      // alignment gate. Admission is the expanded row-width policy plus
      // descriptor field bounds; narrow rows use the shared scalar path.
      if (dst->sizes[1] % (128 / sizeof(T)) == 0 && dst->sizes[0] <= 0xfffff &&
          dst->sizes[1] <= 0xfffff && dst->strides[0] <= 0xfffff &&
          src->strides[0] <= 0xffffffffLL) {
        load_gm_to_ubuf_2d_by_nddma<T>(src, dst, pad_mode, pad_value, 0,
                                       static_cast<uint8_t>(eviction_policy),
                                       axes);
        return;
      }
    }
    // Reuse the ordinary scalar cache reads and MTE2/S event protocol.
    load_gm_to_ubuf_2d_by_scalar_brc_pad<T, DisableDCache>(src, dst, axes);
    return;
  }
#endif

  // Input parameter constraints assert.
  check_inputs_of_load_gm_to_ubuf_2d_core(src, dst, left_padding_num);

  using PadValueT = typename PadValueType<T>::type;
  if (pad_mode == PadMode::Value) {
    INTRINSIC(set_mov_pad_val, *((uint64_t *)((PadValueT *)(&pad_value))));
  } else if (pad_mode == PadMode::Null) {
    INTRINSIC(set_mov_pad_val, 0);
  }

  auto dst_ptr = dst->aligned + dst->offset;
  if (!isAddress32ByteAligned(dst_ptr)) {
    // An unaligned UB destination cannot start an ALIGN_V2 burst, but NDDMA
    // addresses UB at element granularity, so the window moves as one
    // descriptor instead of element by element. The descriptor carries no
    // padding counts, which keeps the UB contents identical to the scalar
    // copy; see canUseNddmaForUnalignedLoad2d.
    if constexpr (sizeof(T) <= 4) {
      if (canUseNddmaForUnalignedLoad2d<T>(src, dst, atomic_kind)) {
        // copy_gm_to_ubuf_align_v2 writes whole 32B blocks: a row whose byte
        // length is not a multiple of 32B ends with a full trailing block,
        // which in a fused destination belongs to the neighbouring tile. Both
        // engines report PIPE_MTE2, so the compiler assumes they are ordered
        // and inserts no sync between them, and that trailing block then races
        // this descriptor's write of the same addresses. Drain MTE2 first so
        // the descriptor always lands last and the valid window wins.
        pipe_barrier(PIPE_MTE2);
        load_gm_to_ubuf_2d_by_nddma<T>(src, dst, PadMode::Null, pad_value,
                                       /*left_padding_num=*/0,
                                       static_cast<uint8_t>(eviction_policy));
        return;
      }
    }
    load_gm_to_ubuf_2d_by_scalar<T, DisableDCache>(src, dst);
    return;
  }

  int64_t stride1_gm = src->strides[1];
  int64_t stride1_ub = dst->strides[1];
  int64_t stride0_gm = src->strides[0];
  int64_t stride0_ub = dst->strides[0];
  // A reverse or repeated source row still permits independent row DMAs.
  // Handle the aligned, unpadded case before the general negative-stride and
  // transpose fallbacks; otherwise it would become a scalar GM->UB copy.
  constexpr int64_t num_per_block = INTR_BYTES_PER_BLOCK / sizeof(T);
  const int64_t row_size = src->sizes[1];
  if (stride0_gm <= 0 && stride1_gm == 1 && stride1_ub == 1 &&
      stride0_ub >= row_size && stride0_ub % num_per_block == 0 &&
      row_size % num_per_block == 0 &&
      row_size <= INTRIN_MAX_BURST_LEN / sizeof(T) && left_padding_num == 0 &&
      pad_mode == PadMode::Null) {
    load_gm_to_ubuf_2d_core_with_contiguous_last_dim<T, DisableDCache>(
        src, dst, left_padding_num, static_cast<uint8_t>(eviction_policy));
    return;
  }

  if (stride1_gm < 0 || stride0_gm < 0 || stride1_ub < 0 || stride0_ub < 0)
      [[unlikely]] {
    load_gm_to_ubuf_2d_by_scalar<T, DisableDCache>(src, dst);
    return;
  }

#if BISHENG_TPL_920R1
  // Admission is an instruction-selection policy, not a load restriction.
  // Keep all other shapes on the existing MOV/scalar paths below. In
  // particular, do not truncate SDK count/dst-step (20 bits) or the src-step
  // constructor's uint32_t argument. No single-buffer capacity is assumed.
  if constexpr (sizeof(T) <= 4) {
    if (canUseNddmaForOrdinaryLoad2d<T>(src, dst, pad_mode,
                                        left_padding_num, atomic_kind)) {
      load_gm_to_ubuf_2d_by_nddma<T>(src, dst, pad_mode, pad_value, 0,
                                     static_cast<uint8_t>(eviction_policy));
      return;
    }
  }
#endif

  // The pulled-back, padded vector DMA below is only sound for a unit-stride
  // innermost axis: MTE's leftPaddingNum addresses whole contiguous rows, so
  // the contiguous-last-dim path pads the row head/tail of multi-element
  // bursts. With a non-unit innermost stride the copy is decomposed into
  // per-element bursts (transpose/collapse/per-row paths), where a non-zero
  // left padding corrupts the descriptor (padding count exceeds the burst
  // length and the pulled-back dst start leaves the row's span). Exception:
  // an implicit-transpose layout can instead carry the padding on the NDDMA
  // descriptor (per-loop lp/rp counts + CONSTANT_PADDING fill), so those
  // loads fall through to the NDDMA transpose path below.
  //
  // The NDDMA fill rides on loop0 and is laid out as one contiguous span per
  // row around the row's data, starting at the row's pulled-back DMA start.
  // That placement is provably safe only when the row's data itself is
  // contiguous (stride1_ub == 1): only then does the row span
  // [offset + i*stride0, offset + i*stride0 + sizes[1]) delimit the addresses
  // the fill may touch, and CEIL(lp + sizes[1], npb) <= stride0_ub keeps every
  // row's padded span inside the row itself. With a strided row
  // (stride1_ub != 1) the valid elements fan out across stride1_ub-sized
  // gaps and (lp + sizes[1]) counts elements, not addresses, so the fill can
  // land on another row's valid element. A 32B-aligned row stride keeps every
  // row's pulled-back start aligned as well. A transposed UB layout
  // (stride0_ub == 1, the common implicit-transpose shape) fails the
  // alignment check and stays on the scalar path.
  // NDDMA has no 64-bit instantiation, and NEAREST_PADDING (boundary
  // replication) is not the confirmed FirstElem semantics, so padded b64
  // and FirstElem loads stay on the scalar path, which ignores the padding
  // and copies the valid window element by element. FP8 is excluded too:
  // its pad value arrives as an fp32 pattern (PadValueType), while the
  // descriptor fills at u8 granularity, so the pattern is not directly
  // reusable.
  const bool nddma_transpose_allows_padding =
      left_padding_num == 0 ||
      (stride1_ub == 1 && pad_mode != PadMode::FirstElem &&
       !std::is_same_v<T, int64_t> && !std::is_same_v<T, uint64_t> &&
#if defined(BSPUB_DAVINCI_BISHENGIR) && BSPUB_DAVINCI_BISHENGIR
       !std::is_same_v<T, hifloat8_t> &&
#endif
       !std::is_same_v<T, float8_e4m3_t> && !std::is_same_v<T, float8_e5m2_t> &&
       isStrideAligned<T>(stride0_ub) &&
       CEIL_FACTOR(left_padding_num + src->sizes[1],
                   INTR_BYTES_PER_BLOCK / sizeof(T)) <= stride0_ub);

  if (left_padding_num != 0 && (stride1_gm != 1 || stride1_ub != 1)) {
    const bool implicit_transpose =
        (stride0_gm < stride1_gm || stride0_ub < stride1_ub);
    if (!implicit_transpose || !nddma_transpose_allows_padding) {
      load_gm_to_ubuf_2d_by_scalar<T, DisableDCache>(src, dst);
      return;
    }
    // fall through: padded implicit transpose with a contiguous, 32B-aligned,
    // span-contained UB row -> NDDMA
  }

  if ((stride0_gm < stride1_gm || stride0_ub < stride1_ub)) {
    // Implicit transposition scenarios need to be moved through scalar
    if constexpr (std::is_same_v<T, int64_t> || std::is_same_v<T, uint64_t>) {
      load_gm_to_ubuf_2d_by_scalar<T, DisableDCache>(src, dst);
    } else if (!nddma_transpose_allows_padding) {
      // Padded loads with a unit-stride innermost axis only reach the
      // transpose branch as broadcast shapes (stride0 == 0), which slip past
      // the gate above; their fill placement is just as unprovable, so they
      // stay on the scalar path too.
      load_gm_to_ubuf_2d_by_scalar<T, DisableDCache>(src, dst);
    } else {
      load_gm_to_ubuf_2d_by_nddma<T>(src, dst, pad_mode, pad_value,
                                     left_padding_num,
                                     static_cast<uint8_t>(eviction_policy));
    }
    return;
  }

  uint8_t l2_cache_ctl = static_cast<uint8_t>(eviction_policy);
  if (stride1_gm == 1 && stride1_ub == 1) [[likely]] {
    // last dimension is contiguous. The row stride must stay 32B aligned for
    // every burst of the vector DMA, and each padded burst spans
    // CEIL(lp+size1, npb) elements starting at the row's pulled-back DMA
    // start, which must not overrun into the next row's span. Both hold for
    // well-formed subviews of an aligned tile (off+size1 <= stride0_ub and
    // lp <= off); these checks are the explicit, last-resort defense against
    // IR that bypasses the subview verifier.
    // Compact mode is the second legal UB-stride encoding of
    // copy_gm_to_ubuf_align_v2: dst_stride == burst_len byte-exactly, with
    // left and right padding forced to zero (see CANN CopyGmToUbufAlignV2,
    // PaddingMode::Compact). load_gm_to_ubuf_intrin_core already emits exactly
    // that for a packed row without left padding - it zeroes rightPaddingNum
    // and does not pull dst back - so such a row needs no 32B row stride.
    // Mirrors is_compact_mode in store_ubuf_to_gm_2d_core.
    const bool is_compact_mode =
        left_padding_num == 0 && stride0_ub == src->sizes[1];
    // NDDMA amortizes its setup over many short rows with small GM gaps.
    // In its 2D descriptor both loop counts come from the source, and the
    // destination extents have to match them so the whole tile is written.
    const int64_t rows = src->sizes[0];
    const int64_t width = src->sizes[1];
    // Short GM pitches benefit from NDDMA at fewer rows.
    const int64_t min_rows = stride0_gm <= 12 / sizeof(T) ? 128 : 320;
    if (sizeof(T) <= 4 && is_compact_mode && pad_mode == PadMode::Null &&
        atomic_kind == AtomicKind::None && rows >= min_rows &&
        rows <= 0xfffff && width <= 16 / sizeof(T) && stride0_gm > width &&
        stride0_gm <= 32 / sizeof(T) && rows == dst->sizes[0] &&
        width == dst->sizes[1]) {
      load_gm_to_ubuf_2d_by_nddma<T>(src, dst, pad_mode, pad_value, 0,
                                     l2_cache_ctl);
      return;
    }
    if (!is_compact_mode &&
        (!isStrideAligned<T>(stride0_ub) ||
         CEIL_FACTOR(left_padding_num + src->sizes[1],
                     INTR_BYTES_PER_BLOCK / sizeof(T)) > stride0_ub)) {
      load_gm_to_ubuf_2d_by_scalar<T, DisableDCache>(src, dst);
      return;
    }
    load_gm_to_ubuf_2d_core_with_contiguous_last_dim<T, DisableDCache>(
        src, dst, left_padding_num, l2_cache_ctl);
    if constexpr (std::is_same_v<T, int64_t> || std::is_same_v<T, uint64_t>) {
      if (pad_mode == PadMode::Value) {
        INTRINSIC(set_flag, PIPE_MTE2, PIPE_V, LIB_EVENT_ID0);
        INTRINSIC(wait_flag, PIPE_MTE2, PIPE_V, LIB_EVENT_ID0);
        int64_t scalar = static_cast<int64_t>(pad_value);
        align_pad_for_load_b64_2d<T>(dst, scalar, left_padding_num);
        INTRINSIC(set_flag, PIPE_V, PIPE_MTE3, LIB_EVENT_ID0);
        INTRINSIC(wait_flag, PIPE_V, PIPE_MTE3, LIB_EVENT_ID0);
      }
    }
    return;
  }

  // last dimension is not non-contiguous
  if (stride1_ub != 1 && !isStrideAligned<T>(stride1_ub)) {
    // UB stride1 is not 1 thus compact mode is unavailable.
    // UB stride1 is not 32B aligned thus normal mode is unavailable.
    load_gm_to_ubuf_2d_by_scalar<T, DisableDCache>(src, dst);
    return;
  }

  int64_t size0 = src->sizes[0];
  int64_t size1 = src->sizes[1];
  if (stride0_ub == stride1_ub * size1 && stride0_gm == stride1_gm * size1) {
    // axis 0 is contiguous. thus we can collapse axis 0 and 1
    memref_t<__gm__ T, 2> gm_2d = {src->allocated,
                                   src->aligned,
                                   src->offset,
                                   {size0 * size1, 1},
                                   {stride1_gm, 1}};
    memref_t<__ubuf__ T, 2> ub_2d = {dst->allocated,
                                     dst->aligned,
                                     dst->offset,
                                     {size0 * size1, 1},
                                     {stride1_ub, 1}};
    load_gm_to_ubuf_2d_core_with_contiguous_last_dim<T, DisableDCache>(
        &gm_2d, &ub_2d, left_padding_num, l2_cache_ctl);
    return;
  }

  // axis 0 is non-contiguous.
  if (!isStrideAligned<T>(stride0_ub)) {
    load_gm_to_ubuf_2d_by_scalar<T, DisableDCache>(src, dst);
    return;
  }
  // UB stride0 is 32B aligned thus we can DMA to move each row.
  for (int64_t i = 0; i < size0; i++) {
    memref_t<__gm__ T, 2> gm_2d = {src->allocated,
                                   src->aligned,
                                   src->offset + i * stride0_gm,
                                   {size1, 1},
                                   {stride1_gm, 1}};
    memref_t<__ubuf__ T, 2> ub_2d = {dst->allocated,
                                     dst->aligned,
                                     dst->offset + i * stride0_ub,
                                     {size1, 1},
                                     {stride1_ub, 1}};
    load_gm_to_ubuf_2d_core_with_contiguous_last_dim<T, DisableDCache>(
        &gm_2d, &ub_2d, left_padding_num, l2_cache_ctl);
  }
}
#else
///========================================
/// m300 arch
///========================================
template <typename T, bool DisableDCache = false>
__aiv__ __attribute__((always_inline)) void load_gm_to_ubuf_2d_core(
    memref_t<__gm__ T, 2> *src, memref_t<__ubuf__ T, 2> *dst, PadMode pad_mode,
    typename PadValueType<T>::type pad_value, int64_t left_padding_num,
    EvictionPolicy eviction_policy, AtomicKind atomic_kind = AtomicKind::None) {
  if (is_no_op<2>(src->sizes)) {
    return;
  }

  // Input parameter constraints assert.
  check_inputs_of_load_gm_to_ubuf_2d_core(src, dst, left_padding_num);

  using PadValueT = typename PadValueType<T>::type;
  if (pad_mode == PadMode::Value) {
    INTRINSIC(set_mov_pad_val, *((uint64_t *)((PadValueT *)(&pad_value))));
  } else if (pad_mode == PadMode::Null) {
    INTRINSIC(set_mov_pad_val, 0);
  }

  uint8_t l2_cache_ctl = static_cast<uint8_t>(eviction_policy);
  // deal copy memref<1x1> to memref<1x1>
  if (dst->sizes[0] == 1 && dst->sizes[1] == 1) {
    auto src_ptr = src->aligned + src->offset;
    auto dst_ptr = dst->aligned + dst->offset;
    load_gm_to_ubuf_intrin_core(src_ptr, 0, dst_ptr, 0, 1, 1 * sizeof(T),
                                left_padding_num, 0, 0, l2_cache_ctl);
    return;
  }

  int64_t stride1_gm = src->strides[1];
  int64_t stride1_ub = dst->strides[1];
  if (stride1_gm == 1 && stride1_ub == 1) [[likely]] {
    // last dimension is contiguous
    load_gm_to_ubuf_2d_core_with_contiguous_last_dim<T, DisableDCache>(
        src, dst, left_padding_num, l2_cache_ctl);
    if constexpr (std::is_same_v<T, int64_t> || std::is_same_v<T, uint64_t>) {
      if (pad_mode == PadMode::Value) {
        INTRINSIC(set_flag, PIPE_MTE2, PIPE_V, LIB_EVENT_ID0);
        INTRINSIC(wait_flag, PIPE_MTE2, PIPE_V, LIB_EVENT_ID0);
        int64_t scalar = static_cast<int64_t>(pad_value);
        align_pad_for_load_b64_2d<T>(dst, scalar, left_padding_num);
      }
    }
    return;
  }

  int64_t stride0_gm = src->strides[0];
  int64_t stride0_ub = dst->strides[0];
  constexpr int num_per_block = INTR_BYTES_PER_BLOCK / sizeof(T);

  if ((stride0_gm < stride1_gm || stride0_ub < stride1_ub) &&
      (stride0_ub % num_per_block != 0 || stride1_ub % num_per_block != 0)) {
    // Implicit transposition scenarios need to be moved through scalar
    load_gm_to_ubuf_2d_by_scalar<T, DisableDCache>(src, dst);
    return;
  }

  // last dimension is not contiguous,
  // view the src (size0, size1) with stride [stride0, stride1] as viewed_src
  // (size0, size1, 1) with stride [stride0, stride1, 1], where last dimension
  // of viewed_src is contiguous
  int64_t size0 = src->sizes[0];
  int64_t size1 = src->sizes[1];
  memref_t<__gm__ T, 3> gm_3d = {src->allocated,
                                 src->aligned,
                                 src->offset,
                                 {size0, size1, 1},
                                 {stride0_gm, stride1_gm, 1}};
  memref_t<__ubuf__ T, 3> ub_3d = {dst->allocated,
                                   dst->aligned,
                                   dst->offset,
                                   {size0, size1, 1},
                                   {stride0_ub, stride1_ub, 1}};
  load_gm_to_ubuf_3d_core_with_contiguous_last_dim<T, DisableDCache>(
      &gm_3d, &ub_3d, left_padding_num, l2_cache_ctl);
}
#endif

template <typename T>
__aiv__ __attribute__((always_inline)) void
check_inputs_of_store_ubuf_to_gm_2d_core(memref_t<__ubuf__ T, 2> *src,
                                         memref_t<__gm__ T, 2> *dst) {
#ifdef ENABLE_CPU_TRACE_INTRINSIC
  auto src_ptr = src->aligned + src->offset;
  auto stride0_ub = src->strides[0];
  auto stride1_ub = src->strides[1];
  // Same Compact-mode allowance as the load side; store_ubuf_to_gm_2d_core has
  // accepted a packed row through is_compact_mode since it was introduced.
  bool compact_row = stride0_ub == src->sizes[1];
  assert(isAddress32ByteAligned(src_ptr) &&
         "The starting address of src must be 32byte aligned.");
  assert(((isSizeAlignedToBlock<T>(stride0_ub) || stride0_ub == 1 ||
           compact_row) &&
          (isSizeAlignedToBlock<T>(stride1_ub) || stride1_ub == 1)) &&
         "The src strides[0]/strides[1] must be 1, aligned to block, or a "
         "packed row.");
#endif
}

#if BISHENG_TPL_REGBASE
/// Core func of loading ub -> gm, 2D
/// UB starting address must be 32B aligned; otherwise, it degrades to looped
/// scalar transfer.
/// + `UB&GM stride[1] == 1`
///   - `store_ubuf_to_gm_2d_core_with_contiguous_last_dim`
/// + `UB|GM stride[1] != 1`
///   + `UB&GM stride[0] < stride[1]`: on-the-fly transpose (store does not
///   supports NDDMA)
///     - `store_ubuf_to_gm_2d_by_scalar`
///   + `UB&GM stride[0] == stride[1] * size[1]`: dimension 0 is contiguous
///     - `newOffset2D = offset2D, newSize2D = [size2D[0] * size2D[1], 1],
///     newStride2D = [stride2D[1], 1]`
///     - `store_ubuf_to_gm_2d_core_with_contiguous_last_dim`
///   + `UB|GM stride[0] != stride[1] * size[1]`: dimension 0 is non-contiguous
///     - `strideUB[0] * dtypeBytes % 32 == 0`
///         ```
///         for i = [0, size0) {
///           newOffset2D = offset2D + i * stride2D[0], newSize2D = [size2D[1],
///           1], newStride2D = [stride2D[1], 1]
///           store_ubuf_to_gm_2d_core_with_contiguous_last_dim
///         }
///         ```
///     - `strideUB[0] * dtypeBytes % 32 != 0`
///       looped scalar transfer
template <typename T>
__aiv__ __attribute__((always_inline)) void
store_ubuf_to_gm_2d_core(memref_t<__ubuf__ T, 2> *src,
                         memref_t<__gm__ T, 2> *dst, AtomicKind atomic_kind) {
  if (is_no_op<2>(src->sizes)) {
    return;
  }

  // Input parameter constraints assert.
  check_inputs_of_store_ubuf_to_gm_2d_core(src, dst);

  INTRINSIC(set_mov_pad_val, 0);

  // arg for atomic op
  if (atomic_kind != AtomicKind::None) {
    INTRINSIC(pipe_barrier, PIPE_MTE3);
    set_atomic_kind<T>(atomic_kind);
  }

  // deal copy memref<1x1> to memref<1x1>
  auto src_ptr = src->aligned + src->offset;
  auto dst_ptr = dst->aligned + dst->offset;
  if (!isAddress32ByteAligned(src_ptr)) {
    // The scalar path writes through `st_dev`, which the MTE3 atomic mode set
    // above does not reach, so an atomic store taking this exit used to
    // overwrite instead of accumulate. The helper issues the ATOM/RED builtin
    // instead; when the hardware cannot express the request it reports so and
    // the behaviour is unchanged.
    store_ubuf_to_gm_2d_by_scalar<T>(src, dst, atomic_kind);
    // The MTE3 mode is unused on this exit but still armed, so clear it;
    // otherwise it leaks into whatever runs next on this core.
    set_store_atomic_none(atomic_kind);
    return;
  }

  const int64_t stride0_gm = dst->strides[0];
  const int64_t stride0_ub = src->strides[0];
  const int64_t stride1_gm = dst->strides[1];
  const int64_t stride1_ub = src->strides[1];
  if (stride0_ub < stride1_ub || stride0_gm < stride1_gm) {
    // Implicit transposition scenarios need to be moved through scalar
    store_ubuf_to_gm_2d_by_scalar<T>(src, dst, atomic_kind);
    set_store_atomic_none(atomic_kind);
    return;
  }
  if (stride1_gm == 1 && stride1_ub == 1) [[likely]] {
    // last dimension is contiguous
    // Compact mode allows byte-aligned UB row strides when rows are packed.
    const bool is_compact_mode = stride0_ub == src->sizes[1];
    if (!isStrideAligned<T>(stride0_ub) && !is_compact_mode) {
      store_ubuf_to_gm_2d_by_scalar<T>(src, dst, atomic_kind);
      set_store_atomic_none(atomic_kind);
      return;
    }
    store_ubuf_to_gm_2d_core_with_contiguous_last_dim<T>(src, dst);
    set_store_atomic_none(atomic_kind);
    return;
  }

  // last dimension is not non-contiguous
  if (stride1_ub != 1 && !isStrideAligned<T>(stride1_ub)) {
    // UB stride1 is not 1 thus compact mode is unavailable.
    // UB stride1 is not 32B aligned thus normal mode is unavailable.
    store_ubuf_to_gm_2d_by_scalar<T>(src, dst, atomic_kind);
    set_store_atomic_none(atomic_kind);
    return;
  }

  const int64_t size0 = dst->sizes[0];
  const int64_t size1 = dst->sizes[1];
  if (stride0_ub == stride1_ub * size1 && stride0_gm == stride1_gm * size1) {
    // axis 0 is contiguous. thus we can collapse axis 0 and 1
    memref_t<__gm__ T, 2> gm_2d = {dst->allocated,
                                   dst->aligned,
                                   dst->offset,
                                   {size0 * size1, 1},
                                   {stride1_gm, 1}};
    memref_t<__ubuf__ T, 2> ub_2d = {src->allocated,
                                     src->aligned,
                                     src->offset,
                                     {size0 * size1, 1},
                                     {stride1_ub, 1}};
    store_ubuf_to_gm_2d_core_with_contiguous_last_dim<T>(&ub_2d, &gm_2d);
    set_store_atomic_none(atomic_kind);
    return;
  }

  // axis 0 is non-contiguous.
  if (!isStrideAligned<T>(stride0_ub)) {
    store_ubuf_to_gm_2d_by_scalar<T>(src, dst, atomic_kind);
    set_store_atomic_none(atomic_kind);
    return;
  }
  // UB stride0 is 32B aligned thus we can DMA to move each row.
  for (int64_t i = 0; i < size0; i++) {
    memref_t<__gm__ T, 2> gm_2d = {dst->allocated,
                                   dst->aligned,
                                   dst->offset + i * stride0_gm,
                                   {size1, 1},
                                   {stride1_gm, 1}};
    memref_t<__ubuf__ T, 2> ub_2d = {src->allocated,
                                     src->aligned,
                                     src->offset + i * stride0_ub,
                                     {size1, 1},
                                     {stride1_ub, 1}};
    store_ubuf_to_gm_2d_core_with_contiguous_last_dim<T>(&ub_2d, &gm_2d);
    set_store_atomic_none(atomic_kind);
  }
}
#else
///========================================
/// m300 arch
///========================================
template <typename T>
__aiv__ __attribute__((always_inline)) void
store_ubuf_to_gm_2d_core(memref_t<__ubuf__ T, 2> *src,
                         memref_t<__gm__ T, 2> *dst, AtomicKind atomic_kind,
                         PadMode pad_mode = PadMode::Null,
                         T pad_value = set_pad_value_null<T>()) {
  if (is_no_op<2>(src->sizes)) {
    return;
  }

  // Input parameter constraints assert.
  check_inputs_of_store_ubuf_to_gm_2d_core(src, dst);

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

  // deal copy memref<1x1> to memref<1x1>
  auto src_ptr = src->aligned + src->offset;
  auto dst_ptr = dst->aligned + dst->offset;
  if (dst->sizes[0] == 1 && dst->sizes[1] == 1) {
    store_ubuf_to_gm_intrin_core(src_ptr, 0, dst_ptr, 0, 1, 1 * sizeof(T), 0,
                                 0);
    set_store_atomic_none(atomic_kind);
    return;
  }

  if (!isAddress32ByteAligned(src_ptr)) {
    store_ubuf_to_gm_2d_by_scalar(src, dst);
    return;
  }

  const int64_t stride1_gm = dst->strides[1];
  const int64_t stride1_ub = src->strides[1];
  if (stride1_gm == 1 && stride1_ub == 1) [[likely]] {
    // last dimension is contiguous
    store_ubuf_to_gm_2d_core_with_contiguous_last_dim<T>(src, dst);
    set_store_atomic_none(atomic_kind);
    return;
  }

  if (src->strides[0] < src->strides[1] || dst->strides[0] < dst->strides[1]) {
    // Implicit transposition scenarios need to be moved through scalar
    store_ubuf_to_gm_2d_by_scalar(src, dst);
    return;
  }

  // last dimension is not contiguous,
  // view the src (size0, size1) with stride [stride0, stride1] as viewed_src
  // (size0, size1, 1) with stride [stride0, stride1, 1], where last dimension
  // of viewed_src is contiguous
  constexpr int num_per_block = INTR_BYTES_PER_BLOCK / sizeof(T);
  if (src->strides[1] != 1 && src->strides[1] % num_per_block != 0) {
    store_ubuf_to_gm_2d_by_scalar(src, dst);
    return;
  }
  const int64_t size0 = dst->sizes[0];
  const int64_t size1 = dst->sizes[1];
  const int64_t stride0_gm = dst->strides[0];
  const int64_t stride0_ub = src->strides[0];
  memref_t<__gm__ T, 3> gm_3d = {dst->allocated,
                                 dst->aligned,
                                 dst->offset,
                                 {size0, size1, 1},
                                 {stride0_gm, stride1_gm, 1}};
  memref_t<__ubuf__ T, 3> ub_3d = {src->allocated,
                                   src->aligned,
                                   src->offset,
                                   {size0, size1, 1},
                                   {stride0_ub, stride1_ub, 1}};
  store_ubuf_to_gm_3d_core_with_contiguous_last_dim<T>(&ub_3d, &gm_3d);

  set_store_atomic_none(atomic_kind);
}
#endif

template <typename T>
__aiv__ __attribute__((always_inline)) void
check_inputs_of_copy_ubuf_to_ubuf_2d_core(memref_t<__ubuf__ T, 2> *src,
                                          memref_t<__ubuf__ T, 2> *dst) {
#ifdef ENABLE_CPU_TRACE_INTRINSIC
  const int64_t stride1_src = src->strides[1];
  const int64_t stride1_dst = dst->strides[1];
  assert((stride1_src == 1) && "Last dimension of src must be contiguous.");
  assert((stride1_dst == 1) && "Last dimension of dst must be contiguous.");
#endif
}

/// core func of copy ub <-> ub, 2d
/// + `src&dst stride[1] == 1`: last dimension contiguous,
/// `copy_ubuf_to_ubuf_2d_core_with_contiguous_last_dim`
/// + `src|dst stride[1] != 1`: burstLen not a multiple of 32B
///   - `src&dst stride[0] == stride[1] * size[1]`: dimension 0 contiguous
///     Convert to 2D
///     ```
///     newOffset2D = offset2D, newSize2D = [size2D[0] * size2D[1], 1],
///     newStride2D = [stride2D[1], 1]
///     copy_ubuf_to_ubuf_2d_core_with_contiguous_last_dim
///     ```
///   - `src|dst stride[0] != stride[1] * size[1]`: dimension 0 non-contiguous
///     ```
///     for i = [0, size2D[0]) {
///       newOffset2D = offset2D + i * stride2D[0], newSize2D = [size2D[1], 1],
///       newStride2D = [stride2D[1], 1]
///       copy_ubuf_to_ubuf_2d_core_with_contiguous_last_dim
///     }
///     ```
template <typename T>
__aiv__ __attribute__((always_inline)) void
copy_ubuf_to_ubuf_2d_core(memref_t<__ubuf__ T, 2> *src,
                          memref_t<__ubuf__ T, 2> *dst) {
  if (is_no_op<2>(src->sizes)) {
    return;
  }

  check_inputs_of_copy_ubuf_to_ubuf_2d_core(src, dst);

  const int64_t size0 = dst->sizes[0];
  const int64_t size1 = dst->sizes[1];
  if (size0 == 1 && size1 == 1) {
    // deal copy memref<1x1> to memref<1x1>
    memref_t<__ubuf__ T, 1> src_1d{
        src->allocated, src->aligned, src->offset, {1}, {1}};
    memref_t<__ubuf__ T, 1> dst_1d{
        dst->allocated, dst->aligned, dst->offset, {1}, {1}};
    copy_ubuf_to_ubuf_1d_core(&src_1d, &dst_1d);
    return;
  }

  const int64_t src_stride1 = src->strides[1];
  const int64_t dst_stride1 = dst->strides[1];
  // axis 1 is contiguous
  if (src_stride1 == 1 && dst_stride1 == 1) {
    copy_ubuf_to_ubuf_2d_core_with_contiguous_last_dim<T>(src, dst);
    return;
  }
  // axis 1 is non-contiguous
  const int64_t src_stride0 = src->strides[0];
  const int64_t dst_stride0 = dst->strides[0];
  // axis 0 is contiguous
  if (src_stride0 == src_stride1 * size1 &&
      dst_stride0 == dst_stride1 * size1) {
    memref_t<__ubuf__ T, 2> src2d{src->allocated,
                                  src->aligned,
                                  src->offset,
                                  {size0 * size1, 1},
                                  {src_stride1, 1}};
    memref_t<__ubuf__ T, 2> dst2d{dst->allocated,
                                  dst->aligned,
                                  dst->offset,
                                  {size0 * size1, 1},
                                  {dst_stride1, 1}};
    copy_ubuf_to_ubuf_2d_core_with_contiguous_last_dim<T>(&src2d, &dst2d);
    return;
  }
  // axis 0 is non-contiguous
  for (int64_t i = 0; i < size0; ++i) {
    memref_t<__ubuf__ T, 2> src2d{src->allocated,
                                  src->aligned,
                                  src->offset + i * src_stride0,
                                  {size1, 1},
                                  {src_stride1, 1}};
    memref_t<__ubuf__ T, 2> dst2d{dst->allocated,
                                  dst->aligned,
                                  dst->offset + i * dst_stride0,
                                  {size1, 1},
                                  {dst_stride1, 1}};
    copy_ubuf_to_ubuf_2d_core_with_contiguous_last_dim<T>(&src2d, &dst2d);
  }
  return;
}

// A byte view requires byte-aligned row starts and contiguous elements.
static __aiv__ __attribute__((always_inline)) bool
is_byte_aligned_bool_2d(const memref_t<__ubuf__ bool, 2> *ref) {
  return ref->offset % 8 == 0 && ref->strides[0] % 8 == 0 &&
         ref->strides[1] == 1;
}

// Copy contiguous bits without crossing either byte boundary. The caller must
// ensure unit inner strides, distinct allocations, and scalar pipeline access.
static __aiv__ __attribute__((always_inline)) void
copy_ubuf_to_ubuf_2d_bool_by_fragment(const memref_t<__ubuf__ bool, 2> *src,
                                      const memref_t<__ubuf__ bool, 2> *dst) {
  auto *srcBytes = reinterpret_cast<__ubuf__ const uint8_t *>(src->aligned);
  auto *dstBytes = reinterpret_cast<__ubuf__ uint8_t *>(dst->aligned);
  for (int64_t i = 0; i < src->sizes[0]; ++i) {
    int64_t srcBit = src->offset + i * src->strides[0];
    int64_t dstBit = dst->offset + i * dst->strides[0];
    int64_t remaining = src->sizes[1];
    while (remaining > 0) {
      const int srcShift = srcBit % 8;
      const int dstShift = dstBit % 8;
      int64_t count = remaining;
      if (count > 8 - srcShift)
        count = 8 - srcShift;
      if (count > 8 - dstShift)
        count = 8 - dstShift;
      const uint8_t lowMask = static_cast<uint8_t>((1u << count) - 1u);
      const uint8_t bits = (srcBytes[srcBit / 8] >> srcShift) & lowMask;
      const uint8_t dstMask = static_cast<uint8_t>(lowMask << dstShift);
      dstBytes[dstBit / 8] =
          (dstBytes[dstBit / 8] & static_cast<uint8_t>(~dstMask)) |
          static_cast<uint8_t>(bits << dstShift);
      srcBit += count;
      dstBit += count;
      remaining -= count;
    }
  }
}

// Preserve per-bit access order for strided elements or shared allocations.
// The caller must synchronize vector producers before scalar access.
static __aiv__ __attribute__((always_inline)) void
copy_ubuf_to_ubuf_2d_bool_by_bit(const memref_t<__ubuf__ bool, 2> *src,
                                 const memref_t<__ubuf__ bool, 2> *dst) {
  auto *srcBytes = reinterpret_cast<__ubuf__ const uint8_t *>(src->aligned);
  auto *dstBytes = reinterpret_cast<__ubuf__ uint8_t *>(dst->aligned);
  for (int64_t i = 0; i < src->sizes[0]; ++i) {
    for (int64_t j = 0; j < src->sizes[1]; ++j) {
      const int64_t srcBit =
          src->offset + i * src->strides[0] + j * src->strides[1];
      const int64_t dstBit =
          dst->offset + i * dst->strides[0] + j * dst->strides[1];
      const uint8_t bit = (srcBytes[srcBit / 8] >> (srcBit % 8)) & 1u;
      const uint8_t dstMask = static_cast<uint8_t>(1u << (dstBit % 8));
      dstBytes[dstBit / 8] =
          (dstBytes[dstBit / 8] & static_cast<uint8_t>(~dstMask)) |
          static_cast<uint8_t>(bit << (dstBit % 8));
    }
  }
}

// Own the vector/scalar handoff once for either scalar copy implementation.
static __aiv__ __attribute__((always_inline)) void
copy_ubuf_to_ubuf_2d_bool_by_scalar(const memref_t<__ubuf__ bool, 2> *src,
                                    const memref_t<__ubuf__ bool, 2> *dst) {
  INTRINSIC(set_flag, PIPE_V, PIPE_S, LIB_EVENT_ID0);
  INTRINSIC(wait_flag, PIPE_V, PIPE_S, LIB_EVENT_ID0);
  if (src->strides[1] == 1 && dst->strides[1] == 1 &&
      src->allocated != dst->allocated) {
    copy_ubuf_to_ubuf_2d_bool_by_fragment(src, dst);
  } else {
    copy_ubuf_to_ubuf_2d_bool_by_bit(src, dst);
  }
  INTRINSIC(set_flag, PIPE_S, PIPE_V, LIB_EVENT_ID0);
  INTRINSIC(wait_flag, PIPE_S, PIPE_V, LIB_EVENT_ID0);
}

template <>
__aiv__ __attribute__((always_inline)) void
copy_ubuf_to_ubuf_2d_core(memref_t<__ubuf__ bool, 2> *src,
                          memref_t<__ubuf__ bool, 2> *dst) {
  // A bool memref is bit-packed. Preserve the actual bit strides when a byte
  // view cannot represent the rows (for example, a compact [32, 5] mask).
  if (!is_byte_aligned_bool_2d(src) || !is_byte_aligned_bool_2d(dst)) {
    copy_ubuf_to_ubuf_2d_bool_by_scalar(src, dst);
    return;
  }
  // convert bool memref to int8 memref
  memref_t<__ubuf__ int8_t, 2> src_as_int8;
  memref_t<__ubuf__ int8_t, 2> dst_as_int8;
  view_as<bool, int8_t, 2>(src, &src_as_int8);
  view_as<bool, int8_t, 2>(dst, &dst_as_int8);

  copy_ubuf_to_ubuf_2d_core<int8_t>(&src_as_int8, &dst_as_int8);
}

#if BISHENG_TPL_REGBASE
template <typename T>
__aiv__ __attribute__((always_inline)) void
check_inputs_of_copy_ubuf_to_cbuf_2d_core(memref_t<__ubuf__ T, 2> *src,
                                          memref_t<__cbuf__ T, 2> *dst) {
#ifdef ENABLE_CPU_TRACE_INTRINSIC
  const int64_t stride1_src = src->strides[1];
  const int64_t stride1_dst = dst->strides[1];
  assert((stride1_src == 1) && "Last dimension of src must be contiguous.");
  assert((stride1_dst == 1) && "Last dimension of dst must be contiguous.");
#endif
}

/// core func of copy ub -> cbuf, 2d
/// constraints:
/// 1. stride1 must be 1
/// TODO: update for constraints on alignment
template <typename T>
__aiv__ __attribute__((always_inline)) void
copy_ubuf_to_cbuf_2d_core(memref_t<__ubuf__ T, 2> *src,
                          memref_t<__cbuf__ T, 2> *dst) {
  if (is_no_op<2>(src->sizes)) {
    return;
  }

  check_inputs_of_copy_ubuf_to_cbuf_2d_core(src, dst);

  if (dst->sizes[0] == 1 && dst->sizes[1] == 1) {
    // deal copy memref<1x1> to memref<1x1>
    memref_t<__ubuf__ T, 1> src_1d{
        src->allocated, src->aligned, src->offset, {1}, {1}};
    memref_t<__cbuf__ T, 1> dst_1d{
        dst->allocated, dst->aligned, dst->offset, {1}, {1}};
    copy_ubuf_to_cbuf_1d_core(&src_1d, &dst_1d);
    return;
  }

  copy_ubuf_to_cbuf_2d_core_with_contiguous_last_dim<T>(src, dst);
}
#endif

extern "C" {
#if BISHENG_TPL_920R1
REGISTE_DMA_SPAN_LOAD(2, int8_t);
REGISTE_DMA_SPAN_LOAD(2, uint8_t);
REGISTE_DMA_SPAN_LOAD(2, int16_t);
REGISTE_DMA_SPAN_LOAD(2, uint16_t);
REGISTE_DMA_SPAN_LOAD(2, int32_t);
REGISTE_DMA_SPAN_LOAD(2, uint32_t);
REGISTE_DMA_SPAN_LOAD(2, half);
REGISTE_DMA_SPAN_LOAD(2, float);
REGISTE_DMA_SPAN_LOAD(2, bfloat16_t);
REGISTE_DMA_SPAN_LOAD(2, float8_e4m3_t);
REGISTE_DMA_SPAN_LOAD(2, float8_e5m2_t);
#endif

//===-------------------------------------------------------------------===//
// Load gm to ub, 2 dim
//===-------------------------------------------------------------------===//
REGISTE_DMA_LOAD(2, int8_t);
REGISTE_DMA_LOAD(2, uint8_t);
REGISTE_DMA_LOAD(2, int16_t);
REGISTE_DMA_LOAD(2, uint16_t);
REGISTE_DMA_LOAD(2, int32_t);
REGISTE_DMA_LOAD(2, uint32_t);
REGISTE_DMA_LOAD(2, int64_t);
REGISTE_DMA_LOAD(2, uint64_t);
REGISTE_DMA_LOAD(2, half);
REGISTE_DMA_LOAD(2, float);
REGISTE_DMA_LOAD(2, bfloat16_t);
#if BISHENG_TPL_REGBASE
#if defined(BSPUB_DAVINCI_BISHENGIR) && BSPUB_DAVINCI_BISHENGIR
REGISTE_DMA_LOAD_FP8(2, hifloat8_t);
#endif
REGISTE_DMA_LOAD_FP8(2, float8_e4m3_t);
REGISTE_DMA_LOAD_FP8(2, float8_e5m2_t);
#endif
//===-------------------------------------------------------------------===//
// Store ub to gm, 2 dim
//===-------------------------------------------------------------------===//
REGISTE_DMA_STORE(2, int8_t);
REGISTE_DMA_STORE(2, uint8_t);
REGISTE_DMA_STORE(2, int16_t);
REGISTE_DMA_STORE(2, uint16_t);
REGISTE_DMA_STORE(2, int32_t);
REGISTE_DMA_STORE(2, uint32_t);
REGISTE_DMA_STORE(2, int64_t);
REGISTE_DMA_STORE(2, uint64_t);
REGISTE_DMA_STORE(2, half);
REGISTE_DMA_STORE(2, float);
REGISTE_DMA_STORE(2, bfloat16_t);
#if BISHENG_TPL_REGBASE
#if defined(BSPUB_DAVINCI_BISHENGIR) && BSPUB_DAVINCI_BISHENGIR
REGISTE_DMA_STORE(2, hifloat8_t);
#endif
REGISTE_DMA_STORE(2, float8_e4m3_t);
REGISTE_DMA_STORE(2, float8_e5m2_t);
#endif
//===-------------------------------------------------------------------===//
// Copy ub to ub, 2 dim
//===-------------------------------------------------------------------===//
REGISTE_DMA_UB_COPY(ubuf, ubuf, 2, bool)
REGISTE_DMA_UB_COPY(ubuf, ubuf, 2, int8_t)
REGISTE_DMA_UB_COPY(ubuf, ubuf, 2, uint8_t)
REGISTE_DMA_UB_COPY(ubuf, ubuf, 2, int16_t)
REGISTE_DMA_UB_COPY(ubuf, ubuf, 2, uint16_t)
REGISTE_DMA_UB_COPY(ubuf, ubuf, 2, int32_t)
REGISTE_DMA_UB_COPY(ubuf, ubuf, 2, uint32_t)
REGISTE_DMA_UB_COPY(ubuf, ubuf, 2, int64_t)
REGISTE_DMA_UB_COPY(ubuf, ubuf, 2, uint64_t)
REGISTE_DMA_UB_COPY(ubuf, ubuf, 2, half)
REGISTE_DMA_UB_COPY(ubuf, ubuf, 2, float)
REGISTE_DMA_UB_COPY(ubuf, ubuf, 2, bfloat16_t)
#if BISHENG_TPL_REGBASE
#if defined(BSPUB_DAVINCI_BISHENGIR) && BSPUB_DAVINCI_BISHENGIR
REGISTE_DMA_UB_COPY(ubuf, ubuf, 2, hifloat8_t);
#endif
REGISTE_DMA_UB_COPY(ubuf, ubuf, 2, float8_e4m3_t);
REGISTE_DMA_UB_COPY(ubuf, ubuf, 2, float8_e5m2_t);
#endif

#if BISHENG_TPL_REGBASE
//===-------------------------------------------------------------------===//
// ub to cbuf, 2 dim
//===-------------------------------------------------------------------===//
REGISTE_DMA_UB_COPY(ubuf, cbuf, 2, int8_t)
REGISTE_DMA_UB_COPY(ubuf, cbuf, 2, uint8_t)
REGISTE_DMA_UB_COPY(ubuf, cbuf, 2, int16_t)
REGISTE_DMA_UB_COPY(ubuf, cbuf, 2, uint16_t)
REGISTE_DMA_UB_COPY(ubuf, cbuf, 2, int32_t)
REGISTE_DMA_UB_COPY(ubuf, cbuf, 2, uint32_t)
#if defined(BSPUB_DAVINCI_BISHENGIR) && BSPUB_DAVINCI_BISHENGIR
REGISTE_DMA_UB_COPY(ubuf, cbuf, 2, hifloat8_t)
#endif
REGISTE_DMA_UB_COPY(ubuf, cbuf, 2, float8_e4m3_t)
REGISTE_DMA_UB_COPY(ubuf, cbuf, 2, float8_e5m2_t)
REGISTE_DMA_UB_COPY(ubuf, cbuf, 2, half)
REGISTE_DMA_UB_COPY(ubuf, cbuf, 2, float)
REGISTE_DMA_UB_COPY(ubuf, cbuf, 2, bfloat16_t)
#endif
}
