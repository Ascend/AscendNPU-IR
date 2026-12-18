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

#ifndef HIVM_MLIR_TEMPLATE_DMA_UTILS_H
#define HIVM_MLIR_TEMPLATE_DMA_UTILS_H

#include "ArchDefs.h"
#include "RegBase/VecUtils.h"
#include "Utils.h"
#include "Vector/VecUtils.h"
#include <type_traits>

constexpr uint16_t INTRIN_MAX_BURST_CNT = (1 << 12) - 1;             // 4095
constexpr uint32_t INTRIN_MAX_BURST_LEN = ((1 << 21) - 1) / 32 * 32; // 2097120
constexpr uint32_t INTRIN_MAX_GAP = (1lu << 32) - 1; // 4294967295
#if BISHENG_TPL_REGBASE
constexpr uint64_t INTRIN_MAX_STRIDE = (1lu << 40) - 1; // 1099511627775
#endif

enum class PadMode : uint32_t {
  Null = 0, // if null, means not set
  FirstElem = 1,
  Value = 2
};

// The following padValueType is used to convert the FP8 PadValue to the float
// type. The reason for doing so is that if the PadValue is of FP8 type, an FP8
// constant will be automatically generated, which is not allowed in the LLVM IR
// received by bisheng. Thus, the conversion here is only to avoid generating
// FP8 constants.
template <typename T> struct PadValueType {
  using type = T;
};

#if BISHENG_TPL_REGBASE
#if defined(BSPUB_DAVINCI_BISHENGIR) && BSPUB_DAVINCI_BISHENGIR
template <> struct PadValueType<hifloat8_t> {
  using type = float;
};
#endif

template <> struct PadValueType<float8_e4m3_t> {
  using type = float;
};

template <> struct PadValueType<float8_e5m2_t> {
  using type = float;
};
#endif

template <typename T> using PadValueT = typename PadValueType<T>::type;

enum class EvictionPolicy : uint32_t { EvictFirst = 0, EvictLast = 1 };

enum class AtomicKind : uint32_t { None = 0, Add = 1, Max = 2, Min = 3 };

/// Performs one atomic read-modify-write on a GM element and reports whether
/// it could. Used by the scalar store fallback, which has no other way to be
/// atomic.
///
/// There are three distinct atomic facilities in play, and they do not
/// substitute for one another:
///
///   * the MTE3 atomic mode (`set_atomic_kind` / `set_atomic_none`), which
///     applies to DMA stores only;
///   * the scalar store's `set_st_atomic_cfg` configuration register, which
///     `st_dev` does *not* observe (measured: configuring it leaves every
///     written value bit-identical to a plain store);
///   * the ATOM/RED instructions reached through this builtin family, which
///     carry the operation in the instruction itself.
///
/// Only the third one makes an individual scalar write atomic, so the fallback
/// has to issue the atomic store rather than configure a plain one. These are
/// the same builtins that back `atomicAdd`/`atomicMin`/`atomicMax` in CANN's
/// `__clang_cce_simt_atomic.h`; the backend lowers them to a hardware ATOM or
/// RED instruction where one exists and to a CAS loop otherwise, so the
/// semantics hold either way.
///
/// Returns false, leaving GM untouched, when the (element type, kind) pair has
/// no builtin, in which case the caller must fall back to the plain write and
/// keep its previous -- non-atomic -- behaviour. The gaps are the 8- and
/// 16-bit integers and the FP8 types, which have no atomic suffix on any
/// target, and every type on a target without the facility.
///
/// The trailing builtin argument is the L2 cache hint; 0 is
/// `L2_CACHE_HINT_NORMAL_FV`, the value the CANN header defaults to.
#if BISHENG_TPL_HAS_GM_ATOMIC_BUILTIN
#define BISHENG_TPL_ATOM_OPS(CTYPE, SUFFIX)                                    \
  __aiv__ inline __attribute__((always_inline)) void store_gm_atomic_add(      \
      __gm__ CTYPE *gm_ptr, CTYPE value, uint32_t l2_hint) {                   \
    (void)__builtin_cce_atom_add_G_##SUFFIX(gm_ptr, value, l2_hint);           \
  }                                                                            \
  __aiv__ inline __attribute__((always_inline)) void store_gm_atomic_max(      \
      __gm__ CTYPE *gm_ptr, CTYPE value, uint32_t l2_hint) {                   \
    (void)__builtin_cce_atom_max_G_##SUFFIX(gm_ptr, value, l2_hint);           \
  }                                                                            \
  __aiv__ inline __attribute__((always_inline)) void store_gm_atomic_min(      \
      __gm__ CTYPE *gm_ptr, CTYPE value, uint32_t l2_hint) {                   \
    (void)__builtin_cce_atom_min_G_##SUFFIX(gm_ptr, value, l2_hint);           \
  }

BISHENG_TPL_ATOM_OPS(float, fp32)
BISHENG_TPL_ATOM_OPS(half, fp16)
BISHENG_TPL_ATOM_OPS(bfloat16_t, bf16)
BISHENG_TPL_ATOM_OPS(int32_t, s32)
BISHENG_TPL_ATOM_OPS(uint32_t, u32)
BISHENG_TPL_ATOM_OPS(int64_t, s64)
BISHENG_TPL_ATOM_OPS(uint64_t, u64)
#undef BISHENG_TPL_ATOM_OPS
#endif

template <typename T>
__aiv__ __attribute__((always_inline)) bool
store_gm_atomic(__gm__ T *gm_ptr, T value, AtomicKind atomic_kind) {
#if !BISHENG_TPL_HAS_GM_ATOMIC_BUILTIN
  return false;
#else
  constexpr uint32_t kL2Hint = 0;
  if constexpr (std::is_same<T, float>::value || std::is_same<T, half>::value ||
                std::is_same<T, bfloat16_t>::value ||
                std::is_same<T, int32_t>::value ||
                std::is_same<T, uint32_t>::value ||
                std::is_same<T, int64_t>::value ||
                std::is_same<T, uint64_t>::value) {
    switch (atomic_kind) {
    case AtomicKind::Add:
      store_gm_atomic_add(gm_ptr, value, kL2Hint);
      return true;
    case AtomicKind::Max:
      store_gm_atomic_max(gm_ptr, value, kL2Hint);
      return true;
    case AtomicKind::Min:
      store_gm_atomic_min(gm_ptr, value, kL2Hint);
      return true;
    default:
      return false;
    }
  } else {
    return false;
  }
#endif
}

template <typename T>
__aiv__ __attribute__((always_inline)) bool isStrideAligned(int64_t s) {
  constexpr int64_t bytes = sizeof(T);
  return s * bytes % INTR_BYTES_PER_BLOCK == 0;
}

template <typename T>
__aiv__ __attribute__((always_inline)) int64_t calc_ub_gap(int64_t stride,
                                                           int64_t size) {
  constexpr int32_t bytes = sizeof(T);
  // B32 elements per element of T; sub-B32 dtypes stay in their own unit.
  constexpr int64_t factor =
      bytes == BYTES_B64 ? sizeof(T) / sizeof(uint32_t) : 1;

  const int64_t n_elems_of_aligned_unit = UB_ALIGN_BYTES / bytes * factor;
  const int64_t gap = CEIL_DIV(stride * factor, n_elems_of_aligned_unit) -
                      CEIL_DIV(size * factor, n_elems_of_aligned_unit);
  return gap;
}

// Copy gm to cbuf intrin for 1d and 2d, all dtypes are supported.
// For copy 1d, burst_cnt is 1 and gap is 0.
// For copy 2d, burst_cnt, burst_len and gap are all needed to compute.
template <typename T>
__aicore__ __attribute__((always_inline)) void
load_gm_to_cbuf_intrin_core(__gm__ T *gm_ptr, int64_t gm_offset,
                            __cbuf__ T *cbuf_ptr, int64_t cbuf_offset,
                            uint16_t burst_cnt, uint32_t burst_len,
                            uint32_t src_gap, uint32_t dst_gap, pad_t pad_mode,
                            bool preAllocation = false) {
#if !BISHENG_TPL_REGBASE
  INTRINSIC(copy_gm_to_cbuf,
            cbuf_ptr + cbuf_offset, // dst
            gm_ptr + gm_offset,     // src
            0,                      // sid
            burst_cnt,              // burst_cnt
            burst_len,              // burst_len
            src_gap,                // src_gap
            dst_gap,                // dst_gap
            pad_t::PAD_NONE);       // pad_mode
#elif BISHENG_TPL_HAS_DMA_PRE_ALLOCATION
  INTRINSIC(copy_gm_to_cbuf_align_v2,
            (__cbuf__ T *)cbuf_ptr + cbuf_offset, // dst_addr
            (__gm__ T *)gm_ptr + gm_offset,       // src_addr
            0,                                    // sid
            burst_cnt,                            // burst_num
            burst_len,                            // burst_len
            0,                                    // left_padding_count
            0,                                    // right_padding_count
            true,                                 // data_select_bit
            preAllocation,                        // pre_allocation
            0,                                    // l2_cache_ctl
            src_gap + burst_len,                  // burst_src_stride
            dst_gap + burst_len                   // burst_dst_stride
  );
#else
  INTRINSIC(copy_gm_to_cbuf_align_v2,
            (__cbuf__ T *)cbuf_ptr + cbuf_offset, // dst_addr
            (__gm__ T *)gm_ptr + gm_offset,       // src_addr
            0,                                    // sid
            burst_cnt,                            // burst_num
            burst_len,                            // burst_len
            0,                                    // left_padding_count
            0,                                    // right_padding_count
            true,                                 // data_select_bit
            0,                                    // l2_cache_ctl
            src_gap + burst_len,                  // burst_src_stride
            dst_gap + burst_len                   // burst_dst_stride
  );
#endif
}

template <typename T>
__aicore__ __attribute__((always_inline)) void
load_gm_to_cbuf_1d_core_with_contiguous_last_dim(memref_t<__gm__ T, 1> *gm,
                                                 memref_t<__cbuf__ T, 1> *cbuf,
                                                 pad_t pad_mode,
                                                 bool preAllocation = false) {
  auto src_ptr = gm->aligned + gm->offset;
  auto dst_ptr = cbuf->aligned + cbuf->offset;
  const int64_t size0 = gm->sizes[0];
  constexpr int bytes = sizeof(T);
#if !BISHENG_TPL_REGBASE
  // burst_len of gm <-> l1 is in units of 32bytes.
  uint32_t burst_len = CEIL_DIV(size0 * bytes, L1_ALIGN_BYTES);
#else
  uint32_t burst_len = size0 * bytes;
#endif
  load_gm_to_cbuf_intrin_core(src_ptr, 0, dst_ptr, 0, 1, burst_len, 0, 0,
                              pad_mode, preAllocation);
}

// Copy 2d, where the last dimension is contiguous i.e. stride1 = 1.
template <typename T>
__aicore__ __attribute__((always_inline)) void
load_gm_to_cbuf_2d_core_with_contiguous_last_dim(memref_t<__gm__ T, 2> *gm,
                                                 memref_t<__cbuf__ T, 2> *cbuf,
                                                 pad_t pad_mode,
                                                 bool preAllocation = false) {
  int64_t size1 = gm->sizes[1];
  int64_t stride0_gm = gm->strides[0];
  int64_t stride0_cbuf = cbuf->strides[0];
  constexpr int32_t bytes = sizeof(T);
  const int64_t cbuf_gap = (stride0_cbuf - size1) * bytes / L1_ALIGN_BYTES;
  const int64_t gm_gap = (stride0_gm - size1) * bytes / L1_ALIGN_BYTES;

  if (gm_gap > INTRIN_MAX_GAP || 0 > cbuf_gap || 0 > stride0_gm - size1)
      [[unlikely]] {
    // special cases of stride, unlikely used
    const int64_t size0 = gm->sizes[0];
    for (int64_t i = 0; i < size0; i++) {
      memref_t<__gm__ T, 1> gm_1d = {gm->allocated,
                                     gm->aligned,
                                     gm->offset + stride0_gm * i,
                                     {size1},
                                     {1}};
      memref_t<__cbuf__ T, 1> cbuf_1d = {cbuf->allocated,
                                         cbuf->aligned,
                                         cbuf->offset + stride0_cbuf * i,
                                         {size1},
                                         {1}};
      load_gm_to_cbuf_1d_core_with_contiguous_last_dim<T>(
          &gm_1d, &cbuf_1d, pad_mode, preAllocation);
    }
  } else {
    // split burst cnt into main and tail part
    int64_t size0 = gm->sizes[0];
    auto gm_ptr = gm->aligned + gm->offset;
    auto cbuf_ptr = cbuf->aligned + cbuf->offset;
    // burst_len of gm <-> l1 is in units of 32bytes.
    const int64_t burst_len = CEIL_DIV(size1 * bytes, L1_ALIGN_BYTES);
    const int32_t burst_cnt_main = size0 / INTRIN_MAX_BURST_CNT;
    const int32_t burst_cnt_tail = size0 % INTRIN_MAX_BURST_CNT;
    if (burst_cnt_main > 0) [[unlikely]] {
      // considering the max. ub size, burst_cnt_main can only <= 1
      load_gm_to_cbuf_intrin_core<T>(gm_ptr, 0, cbuf_ptr, 0,
                                     INTRIN_MAX_BURST_CNT, burst_len, gm_gap,
                                     cbuf_gap, pad_mode, preAllocation);
    }

    if (burst_cnt_tail > 0) [[likely]] {
      // tail part is often used, as tail part can cover more than half of
      // ub size
      const int64_t main_gm_offset =
          burst_cnt_main * INTRIN_MAX_BURST_CNT * stride0_gm;
      const int64_t main_cbuf_offset =
          burst_cnt_main * INTRIN_MAX_BURST_CNT * stride0_cbuf;
      load_gm_to_cbuf_intrin_core<T>(
          gm_ptr, main_gm_offset, cbuf_ptr, main_cbuf_offset, burst_cnt_tail,
          burst_len, gm_gap, cbuf_gap, pad_mode, preAllocation);
    }
  }
}

// Copy 3d, where the last dim is contiguous i.e. stride2=1
template <typename T>
__aicore__ __attribute__((always_inline)) void
load_gm_to_cbuf_3d_core_with_contiguous_last_dim(memref_t<__gm__ T, 3> *gm,
                                                 memref_t<__cbuf__ T, 3> *cbuf,
                                                 pad_t pad_mode,
                                                 bool preAllocation = false) {
  int64_t size0 = gm->sizes[0];
  int64_t size1 = gm->sizes[1];
  int64_t size2 = gm->sizes[2];
  int64_t stride0_cbuf = cbuf->strides[0];
  int64_t stride1_cbuf = cbuf->strides[1];
  int64_t stride0_gm = gm->strides[0];
  int64_t stride1_gm = gm->strides[1];
  if (size0 > size1) {
    size0 = size1;
    size1 = gm->sizes[0];
    stride0_cbuf = cbuf->strides[1];
    stride1_cbuf = cbuf->strides[0];
    stride0_gm = gm->strides[1];
    stride1_gm = gm->strides[0];
  }

  for (int64_t i = 0; i < size0; i++) {
    memref_t<__gm__ T, 2> gm_2d = {gm->allocated,
                                   gm->aligned,
                                   gm->offset + stride0_gm * i,
                                   {size1, size2},
                                   {stride1_gm, 1}};
    memref_t<__cbuf__ T, 2> cbuf_2d = {cbuf->allocated,
                                       cbuf->aligned,
                                       cbuf->offset + stride0_cbuf * i,
                                       {size1, size2},
                                       {stride1_cbuf, 1}};

    load_gm_to_cbuf_2d_core_with_contiguous_last_dim<T>(
        &gm_2d, &cbuf_2d, pad_mode, preAllocation);
  }
}

#if BISHENG_TPL_C310
// Copy gm to ubuf intrin for 1d and 2d, all dtypes are supported.
// For copy 1d, burst_cnt is 1 and gap is 0.
// For copy 2d, burst_cnt, burst_len and gap are all needed to compute.
template <typename T>
__aiv__ __attribute__((always_inline)) void load_gm_to_ubuf_intrin_core(
    __gm__ T *gm_ptr, int64_t gm_offset, __ubuf__ T *ub_ptr, int64_t ub_offset,
    uint16_t burst_cnt, uint32_t burst_len, int64_t left_padding_num,
    uint64_t src_gap, uint32_t dst_gap, uint8_t l2_cache_ctl) {
  constexpr int32_t bytes = sizeof(T);
  // Use rightPaddingNum to pad and the pad_value is 0 as default.
  auto sizeWithPad = burst_len + (left_padding_num * bytes);
  auto rightPaddingNum =
      (CEIL_FACTOR(sizeWithPad, UB_ALIGN_BYTES) - sizeWithPad) / bytes;
  uint32_t dst_align_gap = dst_gap / UB_ALIGN_BYTES;
  // TODO: figure out what are these fields for
  bool data_select_bit = true;
  const uint64_t src_stride = src_gap + burst_len;
  const uint32_t dst_stride = dst_gap + burst_len;
  if (left_padding_num == 0)
    rightPaddingNum = 0;
  if constexpr (bytes == BYTES_B8 || bytes == BYTES_B16 || bytes == BYTES_B32) {
    INTRINSIC(copy_gm_to_ubuf_align_v2, (ub_ptr + ub_offset - left_padding_num),
              gm_ptr + gm_offset, 0, burst_cnt, burst_len, left_padding_num,
              rightPaddingNum, data_select_bit, l2_cache_ctl, src_stride,
              dst_stride);
  } else if constexpr (bytes == BYTES_B64) {
    // The intrinsic receives uint32_t pointers here, so its padding counts
    // are expressed in B32 elements: one B64 element holds two B32 elements.
    // burst_len and strides stay byte-based.
    constexpr int64_t factor = sizeof(T) / sizeof(uint32_t);
    INTRINSIC(copy_gm_to_ubuf_align_v2,
              reinterpret_cast<__ubuf__ uint32_t *>(ub_ptr + ub_offset -
                                                    left_padding_num),
              reinterpret_cast<__gm__ uint32_t *>(gm_ptr + gm_offset), 0,
              burst_cnt, burst_len, left_padding_num * factor,
              rightPaddingNum * factor, data_select_bit, l2_cache_ctl,
              src_stride, dst_stride);
  }
}
#elif BISHENG_TPL_HAS_DMA_PRE_ALLOCATION
// dav-920r1: copy_gm_to_ubuf_align_v2 13-param form (#906) with
// pre_allocation=false and non_eod_ctrl=false, equivalent to the c310
// 11-param form.
template <typename T>
__aiv__ __attribute__((always_inline)) void load_gm_to_ubuf_intrin_core(
    __gm__ T *gm_ptr, int64_t gm_offset, __ubuf__ T *ub_ptr, int64_t ub_offset,
    uint16_t burst_cnt, uint32_t burst_len, int64_t left_padding_num,
    uint64_t src_gap, uint32_t dst_gap, uint8_t l2_cache_ctl) {
  constexpr int32_t bytes = sizeof(T);
  auto sizeWithPad = burst_len + (left_padding_num * bytes);
  auto rightPaddingNum =
      (CEIL_FACTOR(sizeWithPad, UB_ALIGN_BYTES) - sizeWithPad) / bytes;
  uint32_t dst_align_gap = dst_gap / UB_ALIGN_BYTES;
  bool data_select_bit = true;
  const uint64_t src_stride = src_gap + burst_len;
  const uint32_t dst_stride = dst_gap + burst_len;
  if (left_padding_num == 0)
    rightPaddingNum = 0;
  if constexpr (bytes == BYTES_B8 || bytes == BYTES_B16 || bytes == BYTES_B32) {
    INTRINSIC(copy_gm_to_ubuf_align_v2, (ub_ptr + ub_offset - left_padding_num),
              gm_ptr + gm_offset, 0, burst_cnt, burst_len, left_padding_num,
              rightPaddingNum, data_select_bit, /*pre_allocation=*/false,
              l2_cache_ctl, src_stride, dst_stride, /*non_eod_ctrl=*/false);
  } else if constexpr (bytes == BYTES_B64) {
    // The intrinsic receives uint32_t pointers here, so its padding counts
    // are expressed in B32 elements: one B64 element holds two B32 elements.
    // burst_len and strides stay byte-based.
    constexpr int64_t factor = sizeof(T) / sizeof(uint32_t);
    INTRINSIC(copy_gm_to_ubuf_align_v2,
              reinterpret_cast<__ubuf__ uint32_t *>(ub_ptr + ub_offset -
                                                    left_padding_num),
              reinterpret_cast<__gm__ uint32_t *>(gm_ptr + gm_offset), 0,
              burst_cnt, burst_len, left_padding_num * factor,
              rightPaddingNum * factor, data_select_bit,
              /*pre_allocation=*/false, l2_cache_ctl, src_stride, dst_stride,
              /*non_eod_ctrl=*/false);
  }
}
#else
///========================================
/// m300 arch
///========================================
// Copy gm to ubuf intrin for 1d and 2d, all dtypes are supported.
// For copy 1d, burst_cnt is 1 and gap is 0.
// For copy 2d, burst_cnt, burst_len and gap are all needed to compute.
template <typename T>
__aiv__ __attribute__((always_inline)) void load_gm_to_ubuf_intrin_core(
    __gm__ T *gm_ptr, int64_t gm_offset, __ubuf__ T *ub_ptr, int64_t ub_offset,
    uint16_t burst_cnt, uint32_t burst_len, int64_t left_padding_num,
    uint64_t src_gap, uint32_t dst_gap, uint8_t l2_cache_ctl) {
  constexpr int32_t bytes = sizeof(T);
  // Use rightPaddingNum to pad and the pad_value is 0 as default.
  auto sizeWithPad = burst_len + (left_padding_num * bytes);
  auto rightPaddingNum =
      (CEIL_FACTOR(sizeWithPad, UB_ALIGN_BYTES) - sizeWithPad) / bytes;
  uint32_t dst_align_gap = dst_gap / UB_ALIGN_BYTES;
  if (left_padding_num == 0)
    rightPaddingNum = 0;
  if constexpr (bytes == BYTES_B8 || bytes == BYTES_B16 || bytes == BYTES_B32) {
    INTRINSIC(copy_gm_to_ubuf_align, (ub_ptr + ub_offset - left_padding_num),
              gm_ptr + gm_offset, 0, burst_cnt, burst_len, left_padding_num,
              rightPaddingNum, src_gap, dst_align_gap);
  } else if constexpr (bytes == BYTES_B64) {
    // The intrinsic receives uint32_t pointers, so its padding counts are
    // expressed in B32 elements, cf. the C310 variant above.
    constexpr int64_t factor = sizeof(T) / sizeof(uint32_t);
    INTRINSIC(copy_gm_to_ubuf_align,
              reinterpret_cast<__ubuf__ uint32_t *>(ub_ptr + ub_offset -
                                                    left_padding_num),
              reinterpret_cast<__gm__ uint32_t *>(gm_ptr + gm_offset), 0,
              burst_cnt, burst_len, left_padding_num * factor,
              rightPaddingNum * factor, src_gap, dst_align_gap);
  }
}
#endif

#if BISHENG_TPL_C310
template <typename T>
__aiv__ __attribute__((always_inline)) void store_ubuf_to_gm_intrin_core(
    __ubuf__ T *ub_ptr, int64_t ub_offset, __gm__ T *gm_ptr, int64_t gm_offset,
    uint16_t burst_cnt, uint32_t burst_len, uint32_t src_gap, uint64_t dst_gap,
    uint8_t l2_cache_ctl = 0) {
  constexpr int32_t bytes = sizeof(T);
  uint32_t src_align_gap = src_gap / UB_ALIGN_BYTES;
  const uint32_t src_stride = src_gap + burst_len;
  const uint64_t dst_stride = dst_gap + burst_len;
  if constexpr (bytes == BYTES_B8 || bytes == BYTES_B16 || bytes == BYTES_B32) {
    INTRINSIC(copy_ubuf_to_gm_align_v2, gm_ptr + gm_offset, ub_ptr + ub_offset,
              0, burst_cnt, burst_len, l2_cache_ctl, dst_stride, src_stride);
  } else if constexpr (bytes == BYTES_B64) {
    // The intrinsic receives uint32_t pointers, so the offsets scale to B32
    // elements: one B64 element holds two B32 elements.
    constexpr int64_t factor = sizeof(T) / sizeof(uint32_t);
    INTRINSIC(copy_ubuf_to_gm_align_v2,
              reinterpret_cast<__gm__ uint32_t *>(gm_ptr) + gm_offset * factor,
              reinterpret_cast<__ubuf__ uint32_t *>(ub_ptr) +
                  ub_offset * factor,
              0, burst_cnt, burst_len, l2_cache_ctl, dst_stride, src_stride);
  }
}
#elif BISHENG_TPL_920R1
// dav-920r1: `copy_ubuf_to_gm_align(_v2)` only has the 12-param form with
// rsw_ctrl/rsw_packet_ctrl/rsw_buffset_size/non_eod_ctrl; keep them off to
// preserve the plain 8-param semantics.
template <typename T>
__aiv__ __attribute__((always_inline)) void store_ubuf_to_gm_intrin_core(
    __ubuf__ T *ub_ptr, int64_t ub_offset, __gm__ T *gm_ptr, int64_t gm_offset,
    uint16_t burst_cnt, uint32_t burst_len, uint32_t src_gap, uint64_t dst_gap,
    [[maybe_unused]] uint8_t cache = 0) {
  constexpr int32_t bytes = sizeof(T);
  uint8_t l2_cache_ctl = 0;
  const uint32_t src_stride = src_gap + burst_len;
  const uint64_t dst_stride = dst_gap + burst_len;
  if constexpr (bytes == BYTES_B8 || bytes == BYTES_B16 || bytes == BYTES_B32) {
    INTRINSIC(copy_ubuf_to_gm_align_v2, gm_ptr + gm_offset, ub_ptr + ub_offset,
              0, burst_cnt, burst_len, /*rsw_ctrl=*/false,
              /*rsw_packet_ctrl=*/false, /*rsw_buffset_size=*/0, l2_cache_ctl,
              dst_stride, src_stride, /*non_eod_ctrl=*/false);
  } else if constexpr (bytes == BYTES_B64) {
    int32_t factor = 2;
    INTRINSIC(copy_ubuf_to_gm_align_v2,
              reinterpret_cast<__gm__ uint32_t *>(gm_ptr) + gm_offset * factor,
              reinterpret_cast<__ubuf__ uint32_t *>(ub_ptr) +
                  ub_offset * factor,
              0, burst_cnt, burst_len, /*rsw_ctrl=*/false,
              /*rsw_packet_ctrl=*/false, /*rsw_buffset_size=*/0, l2_cache_ctl,
              dst_stride, src_stride, /*non_eod_ctrl=*/false);
  }
}
#else
///========================================
/// m300 arch
///========================================
template <typename T>
__aiv__ __attribute__((always_inline)) void store_ubuf_to_gm_intrin_core(
    __ubuf__ T *ub_ptr, int64_t ub_offset, __gm__ T *gm_ptr, int64_t gm_offset,
    uint16_t burst_cnt, uint32_t burst_len, uint32_t src_gap, uint64_t dst_gap,
    [[maybe_unused]] uint8_t cache = 0) {
  constexpr int32_t bytes = sizeof(T);
  uint32_t src_align_gap = src_gap / UB_ALIGN_BYTES;
  if constexpr (bytes == BYTES_B8 || bytes == BYTES_B16 || bytes == BYTES_B32) {
    INTRINSIC(copy_ubuf_to_gm_align, gm_ptr + gm_offset, ub_ptr + ub_offset, 0,
              burst_cnt, burst_len, src_align_gap, dst_gap);
  } else if constexpr (bytes == BYTES_B64) {
    // The intrinsic receives uint32_t pointers, so the offsets scale to B32
    // elements, cf. the C310 variant above.
    constexpr int64_t factor = sizeof(T) / sizeof(uint32_t);
    INTRINSIC(copy_ubuf_to_gm_align,
              reinterpret_cast<__gm__ uint32_t *>(gm_ptr) + gm_offset * factor,
              reinterpret_cast<__ubuf__ uint32_t *>(ub_ptr) +
                  ub_offset * factor,
              0, burst_cnt, burst_len, src_align_gap, dst_gap);
  }
}
#endif

template <typename T>
__aiv__ __attribute__((always_inline)) void
copy_ubuf_to_ubuf_1d_core(memref_t<__ubuf__ T, 1> *src,
                          memref_t<__ubuf__ T, 1> *dst);
#if BISHENG_TPL_REGBASE
template <typename T>
__aiv__ __attribute__((always_inline)) void
copy_ubuf_to_cbuf_1d_core(memref_t<__ubuf__ T, 1> *src,
                          memref_t<__cbuf__ T, 1> *dst);
#endif

// A regular scalar load if DisableDCache is false,
// otherwise uses ld.dev to bypass DCache.
template <typename T, bool DisableDCache>
__aiv__ __attribute__((always_inline)) T load_gm_scalar(__gm__ T *ptr) {
#if BISHENG_TPL_REGBASE
  if constexpr (DisableDCache) {
    static_assert(sizeof(T) == 1 || sizeof(T) == 2 || sizeof(T) == 4 ||
                  sizeof(T) == 8);
    using Bits = std::conditional_t<
        sizeof(T) == 1, uint8_t,
        std::conditional_t<
            sizeof(T) == 2, uint16_t,
            std::conditional_t<sizeof(T) == 4, uint32_t, uint64_t>>>;
    Bits bits = static_cast<Bits>(
        INTRINSIC(ld_dev, reinterpret_cast<__gm__ Bits *>(ptr), 0));
    return __builtin_bit_cast(T, bits);
  }
#endif
  return *ptr;
}

#define REGISTE_COPY_UB_TO_UB_1D_FUNC(type)                                    \
  template __aiv__ __attribute__((always_inline)) void                         \
  copy_ubuf_to_ubuf_1d_core<type>(memref_t<__ubuf__ type, 1> * src,            \
                                  memref_t<__ubuf__ type, 1> * dst)

template <typename T, bool DisableDCache = false>
__aiv__ __attribute__((always_inline)) void
load_gm_to_ubuf_1d_by_scalar(memref_t<__gm__ T, 1> *src,
                             memref_t<__ubuf__ T, 1> *dst) {
  auto src_ptr = src->aligned + src->offset;
  auto dst_ptr = dst->aligned + dst->offset;
  INTRINSIC(set_flag, PIPE_MTE2, PIPE_S, LIB_EVENT_ID0);
  INTRINSIC(wait_flag, PIPE_MTE2, PIPE_S, LIB_EVENT_ID0);
  for (int i = 0; i < src->sizes[0]; i++) {
    *(dst_ptr + i * dst->strides[0]) =
        load_gm_scalar<T, DisableDCache>(src_ptr + i * src->strides[0]);
  }
  INTRINSIC(set_flag, PIPE_S, PIPE_MTE2, LIB_EVENT_ID0);
  INTRINSIC(wait_flag, PIPE_S, PIPE_MTE2, LIB_EVENT_ID0);
}

template <typename T, bool DisableDCache = false>
__aiv__ __attribute__((always_inline)) void
load_gm_to_ubuf_2d_by_scalar(memref_t<__gm__ T, 2> *src,
                             memref_t<__ubuf__ T, 2> *dst) {
  auto src_ptr = src->aligned + src->offset;
  auto dst_ptr = dst->aligned + dst->offset;
  INTRINSIC(set_flag, PIPE_MTE2, PIPE_S, LIB_EVENT_ID0);
  INTRINSIC(wait_flag, PIPE_MTE2, PIPE_S, LIB_EVENT_ID0);
  for (int i = 0; i < src->sizes[0]; ++i) {
    for (int j = 0; j < src->sizes[1]; ++j) {
      *(dst_ptr + i * dst->strides[0] + j * dst->strides[1]) =
          load_gm_scalar<T, DisableDCache>(src_ptr + i * src->strides[0] +
                                           j * src->strides[1]);
    }
  }
  INTRINSIC(set_flag, PIPE_S, PIPE_MTE2, LIB_EVENT_ID0);
  INTRINSIC(wait_flag, PIPE_S, PIPE_MTE2, LIB_EVENT_ID0);
}

/// Scalar fallback for the A6 broadcast and in-row padded forms:
/// \p broadcast_axes names the unit-source axes replicated in place, and
/// \p span writes [lp pad][row][rp pad] inside the destination row. The A3/A5
/// forms use neither, so they keep the two-argument overload above.
template <typename T, bool DisableDCache = false>
__aiv__ __attribute__((always_inline)) void
load_gm_to_ubuf_2d_by_scalar_brc_pad(memref_t<__gm__ T, 2> *src,
                                     memref_t<__ubuf__ T, 2> *dst,
                                     unsigned broadcast_axes = 0,
                                     bool span = false,
                                     int64_t lp = 0, int64_t rp = 0,
                                     const T *pad_value = nullptr) {
  auto src_ptr = src->aligned + src->offset;
  auto dst_ptr = dst->aligned + dst->offset;
  // A span fill writes pad_value at the padding positions, so a span caller
  // must supply one.
  if (span && pad_value == nullptr) {
    __builtin_cce_trap_mov(1);
    return;
  }
  INTRINSIC(set_flag, PIPE_MTE2, PIPE_S, LIB_EVENT_ID0);
  INTRINSIC(wait_flag, PIPE_MTE2, PIPE_S, LIB_EVENT_ID0);
  const int64_t rows = (broadcast_axes & 1) ? dst->sizes[0] : src->sizes[0];
  const int64_t cols =
      span ? dst->sizes[1]
           : ((broadcast_axes & 2) ? dst->sizes[1] : src->sizes[1]);
  const int64_t srcStep0 = (broadcast_axes & 1) ? 0 : src->strides[0];
  const int64_t srcStep1 = (broadcast_axes & 2) ? 0 : src->strides[1];
  for (int64_t i = 0; i < rows; ++i) {
    for (int64_t j = 0; j < cols; ++j) {
      // Span padding is in the destination view, never before its origin.
      // This branch also handles W=0 without reading the source.
      if (span && (j < lp || j - lp >= src->sizes[1])) {
        *(dst_ptr + i * dst->strides[0] + j * dst->strides[1]) = *pad_value;
      } else {
        *(dst_ptr + i * dst->strides[0] + j * dst->strides[1]) =
            load_gm_scalar<T, DisableDCache>(src_ptr + i * srcStep0 +
                                             (span ? j - lp : j) * srcStep1);
      }
    }
  }
  INTRINSIC(set_flag, PIPE_S, PIPE_MTE2, LIB_EVENT_ID0);
  INTRINSIC(wait_flag, PIPE_S, PIPE_MTE2, LIB_EVENT_ID0);
}

template <typename T, bool DisableDCache = false>
__aiv__ __attribute__((always_inline)) void
load_gm_to_ubuf_3d_by_scalar(memref_t<__gm__ T, 3> *src,
                             memref_t<__ubuf__ T, 3> *dst) {
  auto src_ptr = src->aligned + src->offset;
  auto dst_ptr = dst->aligned + dst->offset;

  for (int i = 0; i < src->sizes[0]; ++i) {
    memref_t<__gm__ T, 2> src_2d{src->allocated,
                                 src->aligned,
                                 src->offset + i * src->strides[0],
                                 {src->sizes[1], src->sizes[2]},
                                 {src->strides[1], src->strides[2]}};
    memref_t<__ubuf__ T, 2> dst_2d{dst->allocated,
                                   dst->aligned,
                                   dst->offset + i * dst->strides[0],
                                   {dst->sizes[1], dst->sizes[2]},
                                   {dst->strides[1], dst->strides[2]}};
    load_gm_to_ubuf_2d_by_scalar<T, DisableDCache>(&src_2d, &dst_2d);
  }
}

/// Scalar fallback for the A6 broadcast and in-row padded forms:
/// \p broadcast_axes names the unit-source axes replicated in place, and
/// \p span writes [lp pad][row][rp pad] inside the destination row. The A3/A5
/// forms use neither, so they keep the two-argument overload above.
template <typename T, bool DisableDCache = false>
__aiv__ __attribute__((always_inline)) void
load_gm_to_ubuf_3d_by_scalar_brc_pad(memref_t<__gm__ T, 3> *src,
                                     memref_t<__ubuf__ T, 3> *dst,
                                     unsigned broadcast_axes = 0,
                                     bool span = false,
                                     int64_t lp = 0, int64_t rp = 0,
                                     const T *pad_value = nullptr) {
  auto src_ptr = src->aligned + src->offset;
  auto dst_ptr = dst->aligned + dst->offset;
  // A span fill writes pad_value at the padding positions, so a span caller
  // must supply one.
  if (span && pad_value == nullptr) {
    __builtin_cce_trap_mov(1);
    return;
  }

  for (int64_t i = 0;
       i < ((broadcast_axes & 1) ? dst->sizes[0] : src->sizes[0]); ++i) {
    memref_t<__gm__ T, 2> src_2d{src->allocated,
                                 src->aligned,
                                 src->offset +
                                     ((broadcast_axes & 1)
                                          ? 0
                                          : i * src->strides[0]),
                                 {src->sizes[1], src->sizes[2]},
                                 {src->strides[1], src->strides[2]}};
    memref_t<__ubuf__ T, 2> dst_2d{dst->allocated,
                                   dst->aligned,
                                   dst->offset + i * dst->strides[0],
                                   {dst->sizes[1], dst->sizes[2]},
                                   {dst->strides[1], dst->strides[2]}};
    load_gm_to_ubuf_2d_by_scalar_brc_pad<T, DisableDCache>(
        &src_2d, &dst_2d, broadcast_axes >> 1, span, lp, rp, pad_value);
  }
}

// TODO: After "removing the extract slice and inserting it into Deinterleave
// on A5", issues may arise such as tail shaft strides not being 1 or block
// misalignment. Temporarily use scalar to circumvent.
// TODO: when multiple cores simultaneously write data to a section of GM buffer
// with cacheline overlapped, the written buffer may be overwritten by following
// cores. Need to use st_dev intrinsic.
template <typename T>
__aiv__ __attribute__((always_inline)) void
store_ubuf_to_gm_1d_by_scalar(memref_t<__ubuf__ T, 1> *src,
                              memref_t<__gm__ T, 1> *dst,
                              AtomicKind atomic_kind = AtomicKind::None) {
  constexpr int bytes = sizeof(T);
  auto src_ptr = src->aligned + src->offset;
  auto dst_ptr = dst->aligned + dst->offset;
  INTRINSIC(set_flag, PIPE_MTE3, PIPE_S, LIB_EVENT_ID0);
  INTRINSIC(wait_flag, PIPE_MTE3, PIPE_S, LIB_EVENT_ID0);
  for (int i = 0; i < src->sizes[0]; i++) {
    __gm__ T *gm_ptr = dst_ptr + i * dst->strides[0];
    __ubuf__ T *ub_ptr = src_ptr + i * src->strides[0];
    // The MTE3 atomic mode does not reach the scalar pipe, so an atomic
    // store has to be issued as such. Falls through to the plain write when
    // the element type has no atomic builtin.
    if (store_gm_atomic<T>(gm_ptr, *ub_ptr, atomic_kind))
      continue;
#if BISHENG_TPL_REGBASE
    if constexpr (bytes == BYTES_B32 || bytes == BYTES_B64) {
      INTRINSIC(st_dev, (T)*ub_ptr, (__gm__ T *)gm_ptr, 0);
    } else if constexpr (bytes == BYTES_B16) {
      auto *ub_ptr_u = reinterpret_cast<__ubuf__ uint16_t *>(ub_ptr);
      auto *gm_ptr_u = reinterpret_cast<__gm__ uint16_t *>(gm_ptr);
      INTRINSIC(st_dev, *ub_ptr_u, gm_ptr_u, 0);
    } else if constexpr (bytes == BYTES_B8) {
      auto *ub_ptr_u = reinterpret_cast<__ubuf__ uint8_t *>(ub_ptr);
      auto *gm_ptr_u = reinterpret_cast<__gm__ uint8_t *>(gm_ptr);
      INTRINSIC(st_dev, *ub_ptr_u, gm_ptr_u, 0);
    }
#else
    *gm_ptr = *ub_ptr;
#endif
  }
  INTRINSIC(set_flag, PIPE_S, PIPE_MTE3, LIB_EVENT_ID0);
  INTRINSIC(wait_flag, PIPE_S, PIPE_MTE3, LIB_EVENT_ID0);
}

// TODO: when multiple cores simultaneously write data to a section of GM buffer
// with cacheline overlapped, the written buffer may be overwritten by following
// cores. Need to use st_dev intrinsic.
template <typename T>
__aiv__ __attribute__((always_inline)) void
store_ubuf_to_gm_2d_by_scalar(memref_t<__ubuf__ T, 2> *src,
                              memref_t<__gm__ T, 2> *dst,
                              AtomicKind atomic_kind = AtomicKind::None) {
  constexpr int bytes = sizeof(T);
  auto src_ptr = src->aligned + src->offset;
  auto dst_ptr = dst->aligned + dst->offset;
  INTRINSIC(set_flag, PIPE_MTE3, PIPE_S, LIB_EVENT_ID0);
  INTRINSIC(wait_flag, PIPE_MTE3, PIPE_S, LIB_EVENT_ID0);
  for (int i = 0; i < src->sizes[0]; i++) {
    for (int j = 0; j < src->sizes[1]; j++) {
      __gm__ T *gm_ptr = dst_ptr + i * dst->strides[0] + j * dst->strides[1];
      __ubuf__ T *ub_ptr = src_ptr + i * src->strides[0] + j * src->strides[1];
      // The MTE3 atomic mode does not reach the scalar pipe, so an atomic
      // store has to be issued as such. Falls through to the plain write when
      // the element type has no atomic builtin.
      if (store_gm_atomic<T>(gm_ptr, *ub_ptr, atomic_kind))
        continue;
#if BISHENG_TPL_REGBASE
      if constexpr (bytes == BYTES_B32 || bytes == BYTES_B64) {
        INTRINSIC(st_dev, (T)*ub_ptr, (__gm__ T *)gm_ptr, 0);
      } else if constexpr (bytes == BYTES_B16) {
        auto *ub_ptr_u = reinterpret_cast<__ubuf__ uint16_t *>(ub_ptr);
        auto *gm_ptr_u = reinterpret_cast<__gm__ uint16_t *>(gm_ptr);
        INTRINSIC(st_dev, *ub_ptr_u, gm_ptr_u, 0);
      } else if constexpr (bytes == BYTES_B8) {
        auto *ub_ptr_u = reinterpret_cast<__ubuf__ uint8_t *>(ub_ptr);
        auto *gm_ptr_u = reinterpret_cast<__gm__ uint8_t *>(gm_ptr);
        INTRINSIC(st_dev, *ub_ptr_u, gm_ptr_u, 0);
      }
#else
      *gm_ptr = *ub_ptr;
#endif
    }
  }
  INTRINSIC(set_flag, PIPE_S, PIPE_MTE3, LIB_EVENT_ID0);
  INTRINSIC(wait_flag, PIPE_S, PIPE_MTE3, LIB_EVENT_ID0);
}

// TODO: when multiple cores simultaneously write data to a section of GM buffer
// with cacheline overlapped, the written buffer may be overwritten by following
// cores. Need to use st_dev intrinsic.
template <typename T>
__aiv__ __attribute__((always_inline)) void
store_ubuf_to_gm_3d_by_scalar(memref_t<__ubuf__ T, 3> *src,
                              memref_t<__gm__ T, 3> *dst) {
  auto src_ptr = src->aligned + src->offset;
  auto dst_ptr = dst->aligned + dst->offset;
  for (int i = 0; i < src->sizes[0]; ++i) {
    memref_t<__ubuf__ T, 2> src_2d{src->allocated,
                                   src->aligned,
                                   src->offset + i * src->strides[0],
                                   {src->sizes[1], src->sizes[2]},
                                   {src->strides[1], src->strides[2]}};
    memref_t<__gm__ T, 2> dst_2d{dst->allocated,
                                 dst->aligned,
                                 dst->offset + i * dst->strides[0],
                                 {dst->sizes[1], dst->sizes[2]},
                                 {dst->strides[1], dst->strides[2]}};
    store_ubuf_to_gm_2d_by_scalar<T>(&src_2d, &dst_2d);
  }
}

/// `load_gm_to_ubuf_intrin_core` with `numBurst = 1, burst_len = size[0] *
/// dtypeBytes` Prerequisites: `strideUB[0] == strideGM[0] == 1`
template <typename T>
__aiv__ __attribute__((always_inline)) void
load_gm_to_ubuf_1d_core_with_contiguous_last_dim(memref_t<__gm__ T, 1> *gm,
                                                 memref_t<__ubuf__ T, 1> *ub,
                                                 int64_t left_padding_num,
                                                 uint8_t l2_cache_ctl) {
  auto src_ptr = gm->aligned + gm->offset;
  auto dst_ptr = ub->aligned + ub->offset;
  const int64_t size0 = gm->sizes[0];
  constexpr int bytes = sizeof(T);

  load_gm_to_ubuf_intrin_core(src_ptr, 0, dst_ptr, 0, 1, size0 * bytes,
                              left_padding_num, 0, 0, l2_cache_ctl);
}

/// Compact GM -> UB load with `burst_len = dtypeBytes`.
/// Prerequisites: `strideUB[0] == 1, strideGM[0] != 1`.
template <typename T, bool DisableDCache = false>
__aiv__ __attribute__((always_inline)) void
load_gm_to_ubuf_1d_core_with_ubuf_contiguous_last_dim(
    memref_t<__gm__ T, 1> *gm, memref_t<__ubuf__ T, 1> *ub,
    int64_t left_padding_num, uint8_t l2_cache_ctl) {
  auto src_ptr = gm->aligned + gm->offset;
  auto dst_ptr = ub->aligned + ub->offset;
  const int64_t size0 = gm->sizes[0];
  const int64_t stride0_gm = gm->strides[0];
  constexpr uint64_t bytes = sizeof(T);

#if BISHENG_TPL_REGBASE
  // src_stride is an unsigned forward byte step; negative or over-limit
  // strides cannot be encoded, fall back to scalar.
  const bool invalid_src_stride =
      stride0_gm <= 0 ||
      static_cast<uint64_t>(stride0_gm) > INTRIN_MAX_STRIDE / bytes;

  if (invalid_src_stride) [[unlikely]] {
    load_gm_to_ubuf_1d_by_scalar<T, DisableDCache>(gm, ub);
    return;
  }
#endif

  constexpr uint16_t num_per_block = INTR_BYTES_PER_BLOCK / bytes;
  constexpr uint16_t aligned_max_burst_cnt =
      FLOOR_FACTOR(INTRIN_MAX_BURST_CNT, num_per_block);
  const uint64_t src_stride = static_cast<uint64_t>(stride0_gm) * bytes;
  const uint64_t src_gap = src_stride - bytes;

  if (size0 <= aligned_max_burst_cnt) [[likely]] {
    // Fast path: a single DMA covers the whole copy. Avoids the non-pow2
    // div/rem and the main loop of the main/tail split below, which cost
    // extra scalar instructions on every call for the small sizes that
    // dominate 1D strided copies.
    load_gm_to_ubuf_intrin_core(src_ptr, 0, dst_ptr, 0,
                                static_cast<uint16_t>(size0), bytes,
                                left_padding_num, src_gap, 0, l2_cache_ctl);
    return;
  }
  const int64_t main_count = size0 / aligned_max_burst_cnt;
  const uint16_t tail_burst_cnt = size0 % aligned_max_burst_cnt;

  for (int64_t i = 0; i < main_count; ++i) {
    const int64_t gm_offset = i * aligned_max_burst_cnt * stride0_gm;
    const int64_t ub_offset = i * aligned_max_burst_cnt;
    // Only the first DMA may write the leading pad: each intrin call with
    // lp != 0 rewrites [ub_offset - lp, ub_offset) with pad elements, which
    // would corrupt the tail of the previous chunk for i > 0.
    load_gm_to_ubuf_intrin_core(src_ptr, gm_offset, dst_ptr, ub_offset,
                                aligned_max_burst_cnt, bytes,
                                i == 0 ? left_padding_num : 0, src_gap, 0,
                                l2_cache_ctl);
  }
  if (tail_burst_cnt > 0) {
    const int64_t gm_offset = main_count * aligned_max_burst_cnt * stride0_gm;
    const int64_t ub_offset = main_count * aligned_max_burst_cnt;
    // Same as above: when no main chunk ran, the tail is the first DMA and
    // owns the leading pad; otherwise pass 0 to avoid overwriting the last
    // main chunk's tail.
    load_gm_to_ubuf_intrin_core(src_ptr, gm_offset, dst_ptr, ub_offset,
                                tail_burst_cnt, bytes,
                                main_count == 0 ? left_padding_num : 0,
                                src_gap, 0, l2_cache_ctl);
  }
}

/// `store_ubuf_to_gm_intrin_core` with `numBurst = 1, burst_len = size[0] *
/// dtypeBytes` Prerequisites: `strideUB[0] == strideGM[0] == 1`
template <typename T>
__aiv__ __attribute__((always_inline)) void
store_ubuf_to_gm_1d_core_with_contiguous_last_dim(memref_t<__ubuf__ T, 1> *ub,
                                                  memref_t<__gm__ T, 1> *gm,
                                                  uint8_t l2_cache_ctl = 0) {
  auto src_ptr = ub->aligned + ub->offset;
  auto dst_ptr = gm->aligned + gm->offset;
  const int64_t size0 = ub->sizes[0];
  constexpr int bytes = sizeof(T);

  store_ubuf_to_gm_intrin_core(src_ptr, 0, dst_ptr, 0, 1, size0 * bytes, 0, 0,
                               l2_cache_ctl);
}

#if BISHENG_TPL_REGBASE
/// 2D GM -> UB core func mainly using DMA
/// Prerequisites: `strideUB[1] == strideGM[1] == 1` and startUBAddr is 32B
/// aligned
/// + `UB|GM stride[0] < size[1] | GM stride[0] > hardware maximum limit`
///   Decompose into for-loop, converting to 1D each time
///   - UB `stride2D[0] * dtypeBytes % 32 == 0`
///      ```
///      for i = [0, size2D[0]) {
///        offset1D = offset2D + i * stride2D[0], size1D = [size2D[1]], stride1D
///        = [stride2D[1]] load_gm_to_ubuf_1d_core_with_contiguous_last_dim
///      }
///      ```
///   - UB `stride2D[0] * dtypeBytes % 32 != 0`
///     `load_gm_to_ubuf_2d_by_scalar`
///     Fall back to looped scalar transfer (~~consider directly delegating to
///     1D scenario, relying on non-aligned starting address handling in 1D
///     scenario function to fall back to looped scalar transfer; no judgment
///     made here, uniformly decompose into for-loop~~, not considered, because
///     looped scalar transfer implementation requires inserting synchronization
///     before and after the for-loop; emitting multi-dimensional loops together
///     is more efficient)
/// + Default (`UB&GM stride[0] >= size[1] & GM stride[0] <= hardware maximum
/// limit`)
///   `numBurst = size[0], burst_len = size[1] * dtypeBytes`
///   - consider `size[0] > hardware-allowed max burst cnt for a single
///   instruction emission`
///     Split `size[0]` into multiple groups of max burst cnt, handle the tail
///     block separately. max burst cnt = 4096, which guarantees UB `stride[0] *
///     max burst cnt * dtypeBytes % 32B == 0`.
///     ```
///     for i = [0, size[0] / max burst cnt) {
///       numBurst = max burst cnt, burst_len = size[1] * dtypeBytes
///       load_gm_to_ubuf_intrin_core
///     }
///     Tail block: numBurst = size[0] % max burst cnt, burst_len = size[1] *
///     dtypeBytes
///                 load_gm_to_ubuf_intrin_core
///     ```
template <typename T, bool DisableDCache = false>
__aiv__ __attribute__((always_inline)) void
load_gm_to_ubuf_2d_core_with_contiguous_last_dim(memref_t<__gm__ T, 2> *gm,
                                                 memref_t<__ubuf__ T, 2> *ub,
                                                 int64_t left_padding_num,
                                                 uint8_t l2_cache_ctl) {
  const int64_t size0 = gm->sizes[0];
  const int64_t size1 = gm->sizes[1];
  const int64_t stride0_gm = gm->strides[0];
  const int64_t stride0_ub = ub->strides[0];
  constexpr int32_t bytes = sizeof(T);
  // Check element strides before calculating byte gaps. Signed reverse
  // strides and very large forward strides must not overflow that arithmetic
  // or reach the unsigned hardware stride fields.
  const bool invalid_src_stride =
      stride0_gm < size1 ||
      static_cast<uint64_t>(stride0_gm) > INTRIN_MAX_STRIDE / bytes;
  if (invalid_src_stride || stride0_ub < size1) [[unlikely]] {
    // special cases of stride, unlikely used
    if (stride0_ub % (INTR_BYTES_PER_BLOCK / bytes) != 0) {
      load_gm_to_ubuf_2d_by_scalar<T, DisableDCache>(gm, ub);
      return;
    }
    // then we ensure call of load_gm_to_ubuf_1d_core_with_contiguous_last_dim
    // with 32B aligned start UB address.
    for (int64_t i = 0; i < size0; i++) {
      memref_t<__gm__ T, 1> gm_1d = {gm->allocated,
                                     gm->aligned,
                                     gm->offset + stride0_gm * i,
                                     {size1},
                                     {1}};
      memref_t<__ubuf__ T, 1> ub_1d = {ub->allocated,
                                       ub->aligned,
                                       ub->offset + stride0_ub * i,
                                       {size1},
                                       {1}};
      load_gm_to_ubuf_1d_core_with_contiguous_last_dim<T>(
          &gm_1d, &ub_1d, left_padding_num, l2_cache_ctl);
    }
    return;
  }

  const int64_t ub_gap = (stride0_ub - size1) * bytes;
  const int64_t gm_gap = (stride0_gm - size1) * bytes;
  // split burst cnt into main and tail part
  auto gm_ptr = gm->aligned + gm->offset;
  auto ub_ptr = ub->aligned + ub->offset;
  const int64_t burst_len = size1 * bytes;
  uint16_t num_per_block = INTR_BYTES_PER_BLOCK / bytes;
  uint16_t alignd_intrin_max_burst_cnt =
      FLOOR_FACTOR(INTRIN_MAX_BURST_CNT, num_per_block);
  const int32_t burst_cnt_main = size0 / alignd_intrin_max_burst_cnt;
  const int32_t burst_cnt_tail = size0 % alignd_intrin_max_burst_cnt;
  if (burst_cnt_main > 0) [[unlikely]] {
    // when 1d->2d, the main_gm_offset maybe larger than 1
    for (int64_t i = 0; i < burst_cnt_main; i++) {
      const int64_t main_gm_offset =
          i * alignd_intrin_max_burst_cnt * stride0_gm;
      const int64_t main_ub_offset =
          i * alignd_intrin_max_burst_cnt * stride0_ub;
      load_gm_to_ubuf_intrin_core<T>(
          gm_ptr, main_gm_offset, ub_ptr, main_ub_offset,
          alignd_intrin_max_burst_cnt, burst_len, left_padding_num, gm_gap,
          ub_gap, l2_cache_ctl);
    }
  }
  if (burst_cnt_tail > 0) [[likely]] {
    // tail part is often used, as tail part can cover more than half of
    // ub size
    const int64_t main_gm_offset =
        burst_cnt_main * alignd_intrin_max_burst_cnt * stride0_gm;
    const int64_t main_ub_offset =
        burst_cnt_main * alignd_intrin_max_burst_cnt * stride0_ub;
    load_gm_to_ubuf_intrin_core<T>(
        gm_ptr, main_gm_offset, ub_ptr, main_ub_offset, burst_cnt_tail,
        burst_len, left_padding_num, gm_gap, ub_gap, l2_cache_ctl);
  }
  return;
}
#else
///========================================
/// m300 arch
///========================================
// Copy 2d, where the last dimension is contiguous i.e. stride1 = 1.
template <typename T, bool DisableDCache = false>
__aiv__ __attribute__((always_inline)) void
load_gm_to_ubuf_2d_core_with_contiguous_last_dim(memref_t<__gm__ T, 2> *gm,
                                                 memref_t<__ubuf__ T, 2> *ub,
                                                 int64_t left_padding_num,
                                                 uint8_t l2_cache_ctl) {
  int64_t size1 = gm->sizes[1];
  int64_t stride0_gm = gm->strides[0];
  int64_t stride0_ub = ub->strides[0];
  constexpr int32_t bytes = sizeof(T);
  const int64_t ub_gap = (stride0_ub - size1) * bytes;
  const int64_t gm_gap = (stride0_gm - size1) * bytes;
  bool is_over_gap = gm_gap > INTRIN_MAX_GAP;
  if (is_over_gap || 0 > ub_gap || 0 > stride0_gm - size1) [[unlikely]] {
    // special cases of stride, unlikely used
    const int64_t size0 = gm->sizes[0];
    for (int64_t i = 0; i < size0; i++) {

      memref_t<__gm__ T, 1> gm_1d = {gm->allocated,
                                     gm->aligned,
                                     gm->offset + stride0_gm * i,
                                     {size1},
                                     {1}};
      memref_t<__ubuf__ T, 1> ub_1d = {ub->allocated,
                                       ub->aligned,
                                       ub->offset + stride0_ub * i,
                                       {size1},
                                       {1}};
      load_gm_to_ubuf_1d_core_with_contiguous_last_dim<T>(
          &gm_1d, &ub_1d, left_padding_num, l2_cache_ctl);
    }
  } else {
    // split burst cnt into main and tail part
    int64_t size0 = gm->sizes[0];
    auto gm_ptr = gm->aligned + gm->offset;
    auto ub_ptr = ub->aligned + ub->offset;
    const int64_t burst_len = size1 * bytes;
    uint16_t num_per_block = INTR_BYTES_PER_BLOCK / sizeof(T);
    uint16_t alignd_intrin_max_burst_cnt =
        FLOOR_FACTOR(INTRIN_MAX_BURST_CNT, num_per_block);
    const int32_t burst_cnt_main = size0 / alignd_intrin_max_burst_cnt;
    const int32_t burst_cnt_tail = size0 % alignd_intrin_max_burst_cnt;
    if (burst_cnt_main > 0) [[unlikely]] {
      // when 1d->2d, the main_gm_offset maybe larger than 1
      for (int64_t i = 0; i < burst_cnt_main; i++) {
        const int64_t main_gm_offset =
            i * alignd_intrin_max_burst_cnt * stride0_gm;
        const int64_t main_ub_offset =
            i * alignd_intrin_max_burst_cnt * stride0_ub;
        load_gm_to_ubuf_intrin_core<T>(
            gm_ptr, main_gm_offset, ub_ptr, main_ub_offset,
            alignd_intrin_max_burst_cnt, burst_len, left_padding_num, gm_gap,
            ub_gap, l2_cache_ctl);
      }
    }
    if (burst_cnt_tail > 0) [[likely]] {
      // tail part is often used, as tail part can cover more than half of
      // ub size
      const int64_t main_gm_offset =
          burst_cnt_main * alignd_intrin_max_burst_cnt * stride0_gm;
      const int64_t main_ub_offset =
          burst_cnt_main * alignd_intrin_max_burst_cnt * stride0_ub;
      load_gm_to_ubuf_intrin_core<T>(
          gm_ptr, main_gm_offset, ub_ptr, main_ub_offset, burst_cnt_tail,
          burst_len, left_padding_num, gm_gap, ub_gap, l2_cache_ctl);
    }
  }
}
#endif

#if BISHENG_TPL_REGBASE
/// 2D UB -> GM core func mainly using DMA
/// Prerequisites: `strideUB[1] == strideGM[1] == 1` and startUBAddr is 32B
/// aligned
/// + `UB|GM stride[0] < size[1] | GM stride[0] > hardware maximum limit`
///   Decompose into for-loop, converting to 1D each time
///   - UB `stride2D[0] * dtypeBytes % 32 == 0`
///      ```
///      for i = [0, size2D[0]) {
///        offset1D = offset2D + i * stride2D[0], size1D = [size2D[1]], stride1D
///        = [stride2D[1]] store_ubuf_to_gm_1d_core_with_contiguous_last_dim
///      }
///      ```
///   - UB `stride2D[0] * dtypeBytes % 32 != 0`
///     Fall back to looped scalar transfer
///     `store_ubuf_to_gm_2d_by_scalar`
/// + Default (`UB&GM stride[0] >= size[1] & GM stride[0] <= hardware maximum
/// limit`)
///   `numBurst = size[0], burst_len = size[1] * dtypeBytes`
///   - consider `size[0] > hardware-allowed max burst cnt for a single
///   instruction emission`
///     Split `size[0]` into multiple groups of max burst cnt, handle the tail
///     block separately. max burst cnt = 4096, which guarantees UB `stride[0] *
///     max burst cnt * dtypeBytes % 32B == 0`.
///     ```
///     for i = [0, size[0] / max burst cnt) {
///       numBurst = max burst cnt, burst_len = size[1] * dtypeBytes
///       store_ubuf_to_gm_intrin_core
///     }
///     Tail block: numBurst = size[0] % max burst cnt, burst_len = size[1] *
///     dtypeBytes
///                 store_ubuf_to_gm_intrin_core
///     ```
template <typename T>
__aiv__ __attribute__((always_inline)) void
store_ubuf_to_gm_2d_core_with_contiguous_last_dim(memref_t<__ubuf__ T, 2> *ub,
                                                  memref_t<__gm__ T, 2> *gm,
                                                  uint8_t l2_cache_ctl = 0) {
  const int64_t size0 = ub->sizes[0];
  const int64_t size1 = ub->sizes[1];
  const int64_t stride0_ub = ub->strides[0];
  const int64_t stride0_gm = gm->strides[0];
  constexpr int32_t bytes = sizeof(T);
  const int64_t ub_gap = (stride0_ub - size1) * bytes;
  const int64_t gm_gap = (stride0_gm - size1) * bytes;
  bool is_over_gap = stride0_gm * bytes > INTRIN_MAX_STRIDE;
  if (is_over_gap || 0 > ub_gap || 0 > gm_gap) [[unlikely]] {
    // unlikely used, special cases of stride
    if (stride0_ub * bytes % INTR_BYTES_PER_BLOCK != 0) {
      store_ubuf_to_gm_2d_by_scalar<T>(ub, gm);
      return;
    }
    // then we ensure call of store_ubuf_to_gm_1d_core_with_contiguous_last_dim
    // with 32B aligned start UB address.
    for (int64_t i = 0; i < size0; i++) {
      memref_t<__ubuf__ T, 1> ub_1d = {ub->allocated,
                                       ub->aligned,
                                       ub->offset + stride0_ub * i,
                                       {size1},
                                       {1}};
      memref_t<__gm__ T, 1> gm_1d = {gm->allocated,
                                     gm->aligned,
                                     gm->offset + stride0_gm * i,
                                     {size1},
                                     {1}};
      store_ubuf_to_gm_1d_core_with_contiguous_last_dim<T>(&ub_1d, &gm_1d,
                                                           l2_cache_ctl);
    }
    return;
  }

  auto ub_ptr = ub->aligned + ub->offset;
  auto gm_ptr = gm->aligned + gm->offset;
  const int64_t burst_len = size1 * bytes;
  uint16_t num_per_block = INTR_BYTES_PER_BLOCK / sizeof(T);
  uint16_t alignd_intrin_max_burst_cnt =
      FLOOR_FACTOR(INTRIN_MAX_BURST_CNT, num_per_block);
  const int32_t burst_cnt_main = size0 / alignd_intrin_max_burst_cnt;
  const int32_t burst_cnt_tail = size0 % alignd_intrin_max_burst_cnt;
  if (burst_cnt_main > 0) [[unlikely]] {
    // when 1d->2d, the main_gm_offset maybe larger than 1
    for (int64_t i = 0; i < burst_cnt_main; i++) {
      const int64_t main_gm_offset =
          i * alignd_intrin_max_burst_cnt * stride0_gm;
      const int64_t main_ub_offset =
          i * alignd_intrin_max_burst_cnt * stride0_ub;
      store_ubuf_to_gm_intrin_core<T>(
          ub_ptr, main_ub_offset, gm_ptr, main_gm_offset,
          alignd_intrin_max_burst_cnt, burst_len, ub_gap, gm_gap, l2_cache_ctl);
    }
  }

  if (burst_cnt_tail > 0) [[likely]] {
    // tail part is often used, as tail part can cover more than half of
    // ub size
    const int64_t main_gm_offset =
        burst_cnt_main * alignd_intrin_max_burst_cnt * stride0_gm;
    const int64_t main_ub_offset =
        burst_cnt_main * alignd_intrin_max_burst_cnt * stride0_ub;
    store_ubuf_to_gm_intrin_core<T>(ub_ptr, main_ub_offset, gm_ptr,
                                    main_gm_offset, burst_cnt_tail, burst_len,
                                    ub_gap, gm_gap, l2_cache_ctl);
  }
}
#else
///========================================
/// m300 arch
///========================================
template <typename T>
__aiv__ __attribute__((always_inline)) void
store_ubuf_to_gm_2d_core_with_contiguous_last_dim(memref_t<__ubuf__ T, 2> *ub,
                                                  memref_t<__gm__ T, 2> *gm) {
  int64_t size1 = ub->sizes[1];
  int64_t stride0_ub = ub->strides[0];
  int64_t stride0_gm = gm->strides[0];
  constexpr int32_t bytes = sizeof(T);
  const int64_t ub_gap = (stride0_ub - size1) * bytes;
  const int64_t gm_gap = (stride0_gm - size1) * bytes;
  bool is_over_gap = gm_gap > INTRIN_MAX_GAP;
  if (is_over_gap || 0 > ub_gap || 0 > stride0_gm - size1) [[unlikely]] {
    // unlikely used, special cases of stride
    const int64_t size0 = ub->sizes[0];
    for (int64_t i = 0; i < size0; i++) {

      memref_t<__ubuf__ T, 1> ub_1d = {ub->allocated,
                                       ub->aligned,
                                       ub->offset + stride0_ub * i,
                                       {size1},
                                       {1}};
      memref_t<__gm__ T, 1> gm_1d = {gm->allocated,
                                     gm->aligned,
                                     gm->offset + stride0_gm * i,
                                     {size1},
                                     {1}};
      store_ubuf_to_gm_1d_core_with_contiguous_last_dim<T>(&ub_1d, &gm_1d);
    }
  } else {
    int64_t size0 = ub->sizes[0];
    auto ub_ptr = ub->aligned + ub->offset;
    auto gm_ptr = gm->aligned + gm->offset;
    const int64_t burst_len = size1 * bytes;
    uint16_t num_per_block = INTR_BYTES_PER_BLOCK / sizeof(T);
    uint16_t alignd_intrin_max_burst_cnt =
        FLOOR_FACTOR(INTRIN_MAX_BURST_CNT, num_per_block);
    const int32_t burst_cnt_main = size0 / alignd_intrin_max_burst_cnt;
    const int32_t burst_cnt_tail = size0 % alignd_intrin_max_burst_cnt;
    if (burst_cnt_main > 0) [[unlikely]] {
      // when 1d->2d, the main_gm_offset maybe larger than 1
      for (int64_t i = 0; i < burst_cnt_main; i++) {
        const int64_t main_gm_offset =
            i * alignd_intrin_max_burst_cnt * stride0_gm;
        const int64_t main_ub_offset =
            i * alignd_intrin_max_burst_cnt * stride0_ub;
        store_ubuf_to_gm_intrin_core<T>(
            ub_ptr, main_ub_offset, gm_ptr, main_gm_offset,
            alignd_intrin_max_burst_cnt, burst_len, ub_gap, gm_gap);
      }
    }

    if (burst_cnt_tail > 0) [[likely]] {
      // tail part is often used, as tail part can cover more than half of
      // ub size
      const int64_t main_gm_offset =
          burst_cnt_main * alignd_intrin_max_burst_cnt * stride0_gm;
      const int64_t main_ub_offset =
          burst_cnt_main * alignd_intrin_max_burst_cnt * stride0_ub;
      store_ubuf_to_gm_intrin_core<T>(ub_ptr, main_ub_offset, gm_ptr,
                                      main_gm_offset, burst_cnt_tail, burst_len,
                                      ub_gap, gm_gap);
    }
  }
}
#endif

#if BISHENG_TPL_REGBASE
/// 3D GM -> UB core func mainly using DMA
/// + `UB&GM stride[1] == stride[2] * size[2]`: dimension 1 is contiguous
///   - Convert to 2D: `offset2D = offset3D, size2D = [size3D[0], size3D[1] *
///   size3D[2]], stride2D = [stride3D[0], stride[2]]`
///     `load_gm_to_ubuf_2d_core_with_contiguous_last_dim`
/// + `UB|GM stride[1] != stride[2] * size[2]`: dimension 1 is non-contiguous
///   + `UB&GM stride[0] == stride[1] * size[1]`: dimension 0 is contiguous
///     - Convert to 2D: `offset2D = offset3D, size2D = [size3D[0] * size3D[1],
///     size3D[2]], stride2D = [stride3D[1], stride[2]]`
///       `load_gm_to_ubuf_2d_core_with_contiguous_last_dim`
///   + `UB|GM stride[0] != stride[1] * size[1]`: dimension 0 is non-contiguous
///     + Decompose into for-loop, converting to 2D each iteration: since both
///     dimension 0 and 1 are non-contiguous anyway, the outer loop can be
///     hoisted along the axis with `min(size3D[0], size3D[1])`.
///       However, the corresponding `stride3D[0]` or `stride3D[1]` must be a
///       multiple of 32B to allow decomposition into a for-loop. Because if not
///       a multiple of 32B, it would fall back to looped scalar transfer; thus
///       the 32B alignment condition takes priority. If stride of dimension 1
///       is a multiple of 32B, then stride of dimension 0 must also be (due to
///       multiplicative relationship). Conversely, if stride of dimension 0 is
///       not a multiple of 32B, stride of dimension 1 cannot be either.
///       Classification as follows:
///       + UB `stride3D[1] * dtypeBytes % 32B == 0`:
///         - `size3D[0] <= size3D[1]`: use dimension 0 as loop axis
///           ```
///           for i = [0, size3D[0]) {
///             offset2D = offset3D + i * stride3D[0], size2D = [size3D[1],
///             size3D[2]], stride2D = [stride3D[1], stride[2]]
///             load_gm_to_ubuf_2d_core_with_contiguous_last_dim
///           }
///           ```
///         - `size3D[0] > size3D[1]`: use dimension 1 as loop axis
///           ```
///           for i = [0, size3D[1]) {
///             offset2D = offset3D + i * stride3D[1], size2D = [size3D[0],
///             size3D[2]], stride2D = [stride3D[0], stride[2]]
///             load_gm_to_ubuf_2d_core_with_contiguous_last_dim
///           }
///           ```
///       + UB `stride3D[1] * dtypeBytes % 32B != 0 && stride3D[0] * dtypeBytes
///       % 32B == 0`: use dimension 0 as loop axis
///         ```
///         for i = [0, size3D[0]) {
///           offset2D = offset3D + i * stride3D[0], size2D = [size3D[1],
///           size3D[2]], stride2D = [stride3D[1], stride[2]]
///           load_gm_to_ubuf_2d_core_with_contiguous_last_dim
///         }
///         ```
///       + UB `stride3D[0] * dtypeBytes % 32B != 0`: no axis with 32B-aligned
///       stride
///         fall back to looped scalar transfer
template <typename T, bool DisableDCache = false>
__aiv__ __attribute__((always_inline)) void
load_gm_to_ubuf_3d_core_with_contiguous_last_dim(memref_t<__gm__ T, 3> *gm,
                                                 memref_t<__ubuf__ T, 3> *ub,
                                                 int64_t left_padding_num,
                                                 uint8_t l2_cache_ctl) {
  int64_t size0 = gm->sizes[0];
  int64_t size1 = gm->sizes[1];
  int64_t size2 = gm->sizes[2];
  int64_t stride0_ub = ub->strides[0];
  int64_t stride1_ub = ub->strides[1];
  int64_t stride0_gm = gm->strides[0];
  int64_t stride1_gm = gm->strides[1];

  if (stride1_ub == size2 && stride1_gm == size2) {
    // deal scenarios where the lower two dimensions can collapse.
    memref_t<__gm__ T, 2> gm_2d{gm->allocated,
                                gm->aligned,
                                gm->offset,
                                {size0, size1 * size2},
                                {stride0_gm, 1}};
    memref_t<__ubuf__ T, 2> ub_2d{ub->allocated,
                                  ub->aligned,
                                  ub->offset,
                                  {size0, size1 * size2},
                                  {stride0_ub, 1}};
    load_gm_to_ubuf_2d_core_with_contiguous_last_dim<T, DisableDCache>(
        &gm_2d, &ub_2d, left_padding_num, l2_cache_ctl);
    return;
  }
  // axis 1 is non-contiguous
  // axis 0 is contiguous
  if (stride0_ub == stride1_ub * size1 && stride0_gm == stride1_gm * size1) {
    memref_t<__gm__ T, 2> gm_2d{gm->allocated,
                                gm->aligned,
                                gm->offset,
                                {size0 * size1, size2},
                                {stride1_gm, 1}};
    memref_t<__ubuf__ T, 2> ub_2d{ub->allocated,
                                  ub->aligned,
                                  ub->offset,
                                  {size0 * size1, size2},
                                  {stride1_ub, 1}};
    load_gm_to_ubuf_2d_core_with_contiguous_last_dim<T, DisableDCache>(
        &gm_2d, &ub_2d, left_padding_num, l2_cache_ctl);
    return;
  }
  // axis 0 is non-contiguous
  constexpr int num_per_block = INTR_BYTES_PER_BLOCK / sizeof(T);
  if (stride0_ub % num_per_block != 0) {
    // stride1_ub is not 32B aligned either
    load_gm_to_ubuf_3d_by_scalar<T, DisableDCache>(gm, ub);
    return;
  }

  if (stride1_ub % num_per_block == 0) {
    // stride0_ub is also 32B aligned
    // then we select min(size0, size1) as the loop axis
    if (size0 <= size1) {
      for (int64_t i = 0; i < size0; ++i) {
        memref_t<__gm__ T, 2> gm_2d{gm->allocated,
                                    gm->aligned,
                                    gm->offset + i * stride0_gm,
                                    {size1, size2},
                                    {stride1_gm, 1}};
        memref_t<__ubuf__ T, 2> ub_2d{ub->allocated,
                                      ub->aligned,
                                      ub->offset + i * stride0_ub,
                                      {size1, size2},
                                      {stride1_ub, 1}};
        load_gm_to_ubuf_2d_core_with_contiguous_last_dim<T, DisableDCache>(
            &gm_2d, &ub_2d, left_padding_num, l2_cache_ctl);
      }
      return;
    }
    // size0 > size1
    for (int64_t i = 0; i < size1; ++i) {
      memref_t<__gm__ T, 2> gm_2d{gm->allocated,
                                  gm->aligned,
                                  gm->offset + i * stride1_gm,
                                  {size0, size2},
                                  {stride0_gm, 1}};
      memref_t<__ubuf__ T, 2> ub_2d{ub->allocated,
                                    ub->aligned,
                                    ub->offset + i * stride1_ub,
                                    {size0, size2},
                                    {stride0_ub, 1}};
      load_gm_to_ubuf_2d_core_with_contiguous_last_dim<T, DisableDCache>(
          &gm_2d, &ub_2d, left_padding_num, l2_cache_ctl);
    }
    return;
  }

  // here the remaining case is stride1_ub % num_per_block != 0 &&
  // stride0_ub % num_per_block == 0.
  // thus we can only loop axis 0
  for (int64_t i = 0; i < size0; ++i) {
    memref_t<__gm__ T, 2> gm_2d{gm->allocated,
                                gm->aligned,
                                gm->offset + i * stride0_gm,
                                {size1, size2},
                                {stride1_gm, 1}};
    memref_t<__ubuf__ T, 2> ub_2d{ub->allocated,
                                  ub->aligned,
                                  ub->offset + i * stride0_ub,
                                  {size1, size2},
                                  {stride1_ub, 1}};
    load_gm_to_ubuf_2d_core_with_contiguous_last_dim<T, DisableDCache>(
        &gm_2d, &ub_2d, left_padding_num, l2_cache_ctl);
  }
  return;
}
#else
///========================================
/// m300 arch
///========================================
// Copy 3d, where the last dim is contiguous i.e. stride2=1
template <typename T, bool DisableDCache = false>
__aiv__ __attribute__((always_inline)) void
load_gm_to_ubuf_3d_core_with_contiguous_last_dim(memref_t<__gm__ T, 3> *gm,
                                                 memref_t<__ubuf__ T, 3> *ub,
                                                 int64_t left_padding_num,
                                                 uint8_t l2_cache_ctl) {
  int64_t size0 = gm->sizes[0];
  int64_t size1 = gm->sizes[1];
  int64_t size2 = gm->sizes[2];
  int64_t stride0_ub = ub->strides[0];
  int64_t stride1_ub = ub->strides[1];
  int64_t stride0_gm = gm->strides[0];
  int64_t stride1_gm = gm->strides[1];

  if (stride1_ub == size2 && stride1_gm == size2) {
    // deal scenarios where the lower two dimensions can collapse.
    memref_t<__gm__ T, 2> gm_2d{gm->allocated,
                                gm->aligned,
                                gm->offset,
                                {size0, size1 * size2},
                                {stride0_gm, 1}};
    memref_t<__ubuf__ T, 2> ub_2d{ub->allocated,
                                  ub->aligned,
                                  ub->offset,
                                  {size0, size1 * size2},
                                  {stride0_ub, 1}};
    load_gm_to_ubuf_2d_core_with_contiguous_last_dim(
        &gm_2d, &ub_2d, left_padding_num, l2_cache_ctl);
    return;
  }

  constexpr int num_per_block = INTR_BYTES_PER_BLOCK / sizeof(T);

  if (size1 == 1 && ub->offset % num_per_block == 0) {
    // Always swap when size1 == 1 to enable coalesced access
    size0 = size1;
    size1 = gm->sizes[0];
    stride0_ub = ub->strides[1];
    stride1_ub = ub->strides[0];
    stride0_gm = gm->strides[1];
    stride1_gm = gm->strides[0];
  } else if (size0 > size1 && stride1_ub % num_per_block == 0) {
    // Optimize memory access pattern by swapping dimensions when beneficial:
    // - Condition 1: size0 > size1
    // - Condition 2: The stride of dim1 in Unified Buffer (UB) is block-aligned
    size0 = size1;
    size1 = gm->sizes[0];
    stride0_ub = ub->strides[1];
    stride1_ub = ub->strides[0];
    stride0_gm = gm->strides[1];
    stride1_gm = gm->strides[0];
  }

  for (int64_t i = 0; i < size0; i++) {
    memref_t<__gm__ T, 2> gm_2d = {gm->allocated,
                                   gm->aligned,
                                   gm->offset + stride0_gm * i,
                                   {size1, size2},
                                   {stride1_gm, 1}};
    memref_t<__ubuf__ T, 2> ub_2d = {ub->allocated,
                                     ub->aligned,
                                     ub->offset + stride0_ub * i,
                                     {size1, size2},
                                     {stride1_ub, 1}};

    load_gm_to_ubuf_2d_core_with_contiguous_last_dim<T, DisableDCache>(
        &gm_2d, &ub_2d, left_padding_num, l2_cache_ctl);
  }
}
#endif

#if BISHENG_TPL_REGBASE
/// 3D UB -> GM core func mainly using DMA
/// + `UB&GM stride[1] == stride[2] * size[2]`: dimension 1 is contiguous
///   - Convert to 2D: `offset2D = offset3D, size2D = [size3D[0], size3D[1] *
///   size3D[2]], stride2D = [stride3D[0], stride[2]]`
///     `store_ubuf_to_gm_2d_core_with_contiguous_last_dim`
/// + `UB|GM stride[1] != stride[2] * size[2]`: dimension 1 is non-contiguous
///   + `UB&GM stride[0] == stride[1] * size[1]`: dimension 0 is contiguous
///     - Convert to 2D: `offset2D = offset3D, size2D = [size3D[0] * size3D[1],
///     size3D[2]], stride2D = [stride3D[1], stride[2]]`
///       `store_ubuf_to_gm_2d_core_with_contiguous_last_dim`
///   + `UB|GM stride[0] != stride[1] * size[1]`: dimension 0 is non-contiguous
///     + Decompose into for-loop, converting to 2D each iteration: since both
///     dimension 0 and 1 are non-contiguous anyway, the outer loop can be
///     hoisted along the axis with `min(size3D[0], size3D[1])`.
///       However, the corresponding `stride3D[0]` or `stride3D[1]` must be a
///       multiple of 32B to allow decomposition into a for-loop. Because if not
///       a multiple of 32B, it would fall back to looped scalar transfer; thus
///       the 32B alignment condition takes priority. If stride of dimension 1
///       is a multiple of 32B, then stride of dimension 0 must also be (due to
///       multiplicative relationship). Conversely, if stride of dimension 0 is
///       not a multiple of 32B, stride of dimension 1 cannot be either.
///       Classification as follows:
///       + UB `stride3D[1] * dtypeBytes % 32B == 0`:
///         - `size3D[0] <= size3D[1]`: use dimension 0 as loop axis
///           ```
///           for i = [0, size3D[0]) {
///             offset2D = offset3D + i * stride3D[0], size2D = [size3D[1],
///             size3D[2]], stride2D = [stride3D[1], stride[2]]
///             store_ubuf_to_gm_2d_core_with_contiguous_last_dim
///           }
///           ```
///         - `size3D[0] > size3D[1]`: use dimension 1 as loop axis
///           ```
///           for i = [0, size3D[1]) {
///             offset2D = offset3D + i * stride3D[1], size2D = [size3D[0],
///             size3D[2]], stride2D = [stride3D[0], stride[2]]
///             store_ubuf_to_gm_2d_core_with_contiguous_last_dim
///           }
///           ```
///       + UB `stride3D[1] * dtypeBytes % 32B != 0 && stride3D[0] * dtypeBytes
///       % 32B == 0`: use dimension 0 as loop axis
///         ```
///         for i = [0, size3D[0]) {
///           offset2D = offset3D + i * stride3D[0], size2D = [size3D[1],
///           size3D[2]], stride2D = [stride3D[1], stride[2]]
///           store_ubuf_to_gm_2d_core_with_contiguous_last_dim
///         }
///         ```
///       + UB `stride3D[0] * dtypeBytes % 32B != 0`: no axis with 32B-aligned
///       stride
///         fall back to looped scalar transfer
template <typename T>
__aiv__ __attribute__((always_inline)) void
store_ubuf_to_gm_3d_core_with_contiguous_last_dim(memref_t<__ubuf__ T, 3> *ub,
                                                  memref_t<__gm__ T, 3> *gm,
                                                  uint8_t l2_cache_ctl = 0) {
  int64_t size0 = ub->sizes[0];
  int64_t size1 = ub->sizes[1];
  int64_t size2 = ub->sizes[2];
  int64_t stride0_ub = ub->strides[0];
  int64_t stride1_ub = ub->strides[1];
  int64_t stride0_gm = gm->strides[0];
  int64_t stride1_gm = gm->strides[1];

  if (stride1_ub == size2 && stride1_gm == size2) {
    // deal scenarios where the lower two dimensions can collapse.
    memref_t<__ubuf__ T, 2> ub_2d{ub->allocated,
                                  ub->aligned,
                                  ub->offset,
                                  {size0, size1 * size2},
                                  {stride0_ub, 1}};
    memref_t<__gm__ T, 2> gm_2d{gm->allocated,
                                gm->aligned,
                                gm->offset,
                                {size0, size1 * size2},
                                {stride0_gm, 1}};
    store_ubuf_to_gm_2d_core_with_contiguous_last_dim<T>(&ub_2d, &gm_2d,
                                                         l2_cache_ctl);
    return;
  }
  // axis 1 is non-contiguous
  // axis 0 is contiguous
  if (stride0_ub == stride1_ub * size1 && stride0_gm == stride1_gm * size1) {
    memref_t<__gm__ T, 2> gm_2d{gm->allocated,
                                gm->aligned,
                                gm->offset,
                                {size0 * size1, size2},
                                {stride1_gm, 1}};
    memref_t<__ubuf__ T, 2> ub_2d{ub->allocated,
                                  ub->aligned,
                                  ub->offset,
                                  {size0 * size1, size2},
                                  {stride1_ub, 1}};
    store_ubuf_to_gm_2d_core_with_contiguous_last_dim<T>(&ub_2d, &gm_2d,
                                                         l2_cache_ctl);
    return;
  }
  // axis 0 is non-contiguous
  constexpr int num_per_block = INTR_BYTES_PER_BLOCK / sizeof(T);
  if (stride0_ub % num_per_block != 0) {
    // stride1_ub is not 32B aligned either
    store_ubuf_to_gm_3d_by_scalar<T>(ub, gm);
    return;
  }

  if (stride1_ub % num_per_block == 0) {
    // stride0_ub is also 32B aligned
    // then we select min(size0, size1) as the loop axis
    if (size0 <= size1) {
      for (int64_t i = 0; i < size0; ++i) {
        memref_t<__gm__ T, 2> gm_2d{gm->allocated,
                                    gm->aligned,
                                    gm->offset + i * stride0_gm,
                                    {size1, size2},
                                    {stride1_gm, 1}};
        memref_t<__ubuf__ T, 2> ub_2d{ub->allocated,
                                      ub->aligned,
                                      ub->offset + i * stride0_ub,
                                      {size1, size2},
                                      {stride1_ub, 1}};
        store_ubuf_to_gm_2d_core_with_contiguous_last_dim<T>(&ub_2d, &gm_2d,
                                                             l2_cache_ctl);
      }
      return;
    }
    // size0 > size1
    for (int64_t i = 0; i < size1; ++i) {
      memref_t<__gm__ T, 2> gm_2d{gm->allocated,
                                  gm->aligned,
                                  gm->offset + i * stride1_gm,
                                  {size0, size2},
                                  {stride0_gm, 1}};
      memref_t<__ubuf__ T, 2> ub_2d{ub->allocated,
                                    ub->aligned,
                                    ub->offset + i * stride1_ub,
                                    {size0, size2},
                                    {stride0_ub, 1}};
      store_ubuf_to_gm_2d_core_with_contiguous_last_dim<T>(&ub_2d, &gm_2d,
                                                           l2_cache_ctl);
    }
    return;
  }

  // here the remaining case is stride1_ub % num_per_block != 0 &&
  // stride0_ub % num_per_block == 0.
  // thus we can only loop axis 0
  for (int64_t i = 0; i < size0; ++i) {
    memref_t<__gm__ T, 2> gm_2d{gm->allocated,
                                gm->aligned,
                                gm->offset + i * stride0_gm,
                                {size1, size2},
                                {stride1_gm, 1}};
    memref_t<__ubuf__ T, 2> ub_2d{ub->allocated,
                                  ub->aligned,
                                  ub->offset + i * stride0_ub,
                                  {size1, size2},
                                  {stride1_ub, 1}};
    store_ubuf_to_gm_2d_core_with_contiguous_last_dim<T>(&ub_2d, &gm_2d,
                                                         l2_cache_ctl);
  }
  return;
}
#else
///========================================
/// m300 arch
///========================================
template <typename T>
__aiv__ __attribute__((always_inline)) void
store_ubuf_to_gm_3d_core_with_contiguous_last_dim(memref_t<__ubuf__ T, 3> *ub,
                                                  memref_t<__gm__ T, 3> *gm) {
  int64_t size0 = ub->sizes[0];
  int64_t size1 = ub->sizes[1];
  int64_t size2 = ub->sizes[2];
  int64_t stride0_ub = ub->strides[0];
  int64_t stride1_ub = ub->strides[1];
  int64_t stride0_gm = gm->strides[0];
  int64_t stride1_gm = gm->strides[1];

  if (stride1_ub == size2 && stride1_gm == size2) {
    // deal scenarios where the lower two dimensions can collapse.
    memref_t<__ubuf__ T, 2> ub_2d{ub->allocated,
                                  ub->aligned,
                                  ub->offset,
                                  {size0, size1 * size2},
                                  {stride0_ub, 1}};
    memref_t<__gm__ T, 2> gm_2d{gm->allocated,
                                gm->aligned,
                                gm->offset,
                                {size0, size1 * size2},
                                {stride0_gm, 1}};
    store_ubuf_to_gm_2d_core_with_contiguous_last_dim(&ub_2d, &gm_2d);
    return;
  }

  if (size0 > size1) {
    size0 = size1;
    size1 = gm->sizes[0];
    stride0_ub = ub->strides[1];
    stride1_ub = ub->strides[0];
    stride0_gm = gm->strides[1];
    stride1_gm = gm->strides[0];
  }

  for (int64_t i = 0; i < size0; i++) {
    memref_t<__ubuf__ T, 2> ub_2d = {ub->allocated,
                                     ub->aligned,
                                     ub->offset + stride0_ub * i,
                                     {size1, size2},
                                     {stride1_ub, 1}};
    memref_t<__gm__ T, 2> gm_2d = {gm->allocated,
                                   gm->aligned,
                                   gm->offset + stride0_gm * i,
                                   {size1, size2},
                                   {stride1_gm, 1}};

    store_ubuf_to_gm_2d_core_with_contiguous_last_dim<T>(&ub_2d, &gm_2d);
  }
}
#endif

template <typename T>
__aicore__ __attribute__((always_inline)) void copy_gm_to_cbuf_intrin_direct(
    __gm__ T *gm_ptr, int64_t gm_offset, __cbuf__ T *cbuf_ptr,
    int64_t cbuf_offset, uint16_t burst_cnt, uint32_t burst_len, pad_t pad_mode,
    uint16_t srcStride, uint16_t dstStride) {

  // Support PAD_NONE mode
  INTRINSIC(copy_gm_to_cbuf, cbuf_ptr + cbuf_offset, gm_ptr + gm_offset, 0,
            burst_cnt, burst_len, srcStride, dstStride, pad_t::PAD_NONE);
}

/// func of copy ub <-> ub intrin for 1d and 2d, all dtypes are supported.
/// eg.
///  if copy 1d, burst_cnt is 1 and gap is 0.
///  if copy 2d, burst_cnt, burst_len and gap are all needed to compute.
template <typename T>
__aiv__ __attribute__((always_inline)) void
copy_ubuf_to_ubuf_intrin_core(__ubuf__ T *dst_ptr, __ubuf__ T *src_ptr,
                              uint16_t burst_cnt, uint32_t burst_len,
                              uint16_t src_stride, uint16_t dst_stride) {
  constexpr int32_t bytes = sizeof(T);
  int16_t src_gap = CEIL_DIV(src_stride, UB_ALIGN_BYTES / bytes) - burst_len;
  int16_t dst_gap = CEIL_DIV(dst_stride, UB_ALIGN_BYTES / bytes) - burst_len;
  INTRINSIC(copy_ubuf_to_ubuf, dst_ptr, src_ptr, 0, // sid
            burst_cnt, burst_len, MAX(src_gap, 0), MAX(dst_gap, 0));
}

#if BISHENG_TPL_REGBASE
/// Requirement: `stride[0] == 1`
/// - `src|dst` starting address not 32B aligned:
/// `vector_dma_unalign_offset_vv_1d_vf`
/// - `src&dst` starting address 32B aligned
///   - size[0] not a multiple of 32B: `vector_dma_unalign_size_vv_1d_vf`
///   - size[0] is a multiple of 32B: `copy_ubuf_to_ubuf_intrin_core`
template <typename T>
__aiv__ __attribute__((always_inline)) void
copy_ubuf_to_ubuf_1d_core_with_contiguous_last_dim(
    memref_t<__ubuf__ T, 1> *src, memref_t<__ubuf__ T, 1> *dst) {
  auto src_ptr = src->aligned + src->offset;
  auto dst_ptr = dst->aligned + dst->offset;
  const int64_t size0 = src->sizes[0];
  constexpr int num_per_block = INTR_BYTES_PER_BLOCK / sizeof(T);
  int burst_len = CEIL_DIV(size0, num_per_block);

  if (!isAddress32ByteAligned(src_ptr) || !isAddress32ByteAligned(dst_ptr)) {
    vector_dma_unalign_offset_vv_1d_vf<T>(src, dst);
    return;
  }
  // src&dst starting addresses are 32B aligned
  if (size0 % num_per_block != 0) {
    vector_dma_unalign_size_vv_1d_vf<T>(src, dst);
    return;
  }

  copy_ubuf_to_ubuf_intrin_core(dst_ptr, src_ptr,
                                1,         // burst_cnt
                                burst_len, // burst_len
                                0,         // src_stride
                                0);        // dst_stride
}
#else
///========================================
/// m300 arch
///========================================
template <typename T>
__aiv__ __attribute__((always_inline)) void
copy_ubuf_to_ubuf_1d_core_with_contiguous_last_dim(
    memref_t<__ubuf__ T, 1> *src, memref_t<__ubuf__ T, 1> *dst) {
  auto src_ptr = src->aligned + src->offset;
  auto dst_ptr = dst->aligned + dst->offset;
  const int64_t size0 = src->sizes[0];
  constexpr int num_per_block = INTR_BYTES_PER_BLOCK / sizeof(T);
  int burst_len = CEIL_DIV(size0, num_per_block);

  if (size0 % num_per_block != 0) {
    // In order to prevent repeated use of vmax/vor instead of copy_ub_to_ub.
    if constexpr (std::is_same<float, T>::value ||
                  std::is_same<half, T>::value) {
      vector_eltwise_vv_1d<VectorOpTy::VMAX, T>(src, src, dst);
    } else {
      vector_eltwise_vv_1d<VectorOpTy::VOR, T>(src, src, dst);
    }
    return;
  }
  copy_ubuf_to_ubuf_intrin_core(dst_ptr, src_ptr,
                                1,         // burst_cnt
                                burst_len, // burst_len
                                0,         // src_stride
                                0);        // dst_stride
}
#endif

/// calculate src_gap and dst_gap for copy ub <-> ub, 2d
template <typename T>
__aiv__ __attribute__((always_inline)) void
copy_ubuf_to_ubuf_2d_intrin_core(memref_t<__ubuf__ T, 2> *src,
                                 memref_t<__ubuf__ T, 2> *dst) {
  int64_t size1 = src->sizes[1];
  int64_t src_stride0 = src->strides[0];
  int64_t dst_stride0 = dst->strides[0];
  constexpr int32_t bytes = sizeof(T);
  const int64_t src_gap = calc_ub_gap<T>(src_stride0, size1);
  const int64_t dst_gap = calc_ub_gap<T>(dst_stride0, size1);
  int64_t size0 = src->sizes[0];
  auto src_ptr = src->aligned + src->offset;
  auto dst_ptr = dst->aligned + dst->offset;
  constexpr int num_per_block = INTR_BYTES_PER_BLOCK / sizeof(T);
  int burst_len = CEIL_DIV(size1, num_per_block);
  const int32_t burst_cnt_main = size0 / INTRIN_MAX_BURST_CNT;
  const int32_t burst_cnt_tail = size0 % INTRIN_MAX_BURST_CNT;
  if (burst_cnt_main > 0) [[unlikely]] {
    // considering the max. ub size, burst_cnt_main can only <= 1
    copy_ubuf_to_ubuf_intrin_core<T>(dst_ptr, src_ptr, INTRIN_MAX_BURST_CNT,
                                     burst_len, src_stride0, dst_stride0);
  }

  if (burst_cnt_tail > 0) [[likely]] {
    // tail part is often used, as tail part can cover more than half of
    // ub size
    const int64_t main_dst_offset =
        burst_cnt_main * INTRIN_MAX_BURST_CNT * dst_stride0;
    const int64_t main_src_offset =
        burst_cnt_main * INTRIN_MAX_BURST_CNT * src_stride0;
    copy_ubuf_to_ubuf_intrin_core<T>(dst_ptr + main_dst_offset,
                                     src_ptr + main_src_offset, burst_cnt_tail,
                                     burst_len, src_stride0, dst_stride0);
  }
}

/// Decompose the 2D src and dst into a single VF scope, invoking
/// `vector_dma_unalign_vv_2d_vf` to process all rows in one VF block.
/// Checks alignment of size[1] to select the template with/without tail
/// handling, and checks repeatTimes parity to select with/without unroll
/// tail handling, eliminating both `if (tailsize > 0)` and `if (j_tail > 0)`
/// branches inside the VF loop.
template <typename T>
__aiv__ __attribute__((always_inline)) void
copy_ubuf_to_ubuf_2d_to_1d_core_with_contiguous_last_dim(
    memref_t<__ubuf__ T, 2> *src, memref_t<__ubuf__ T, 2> *dst) {
  constexpr int num_per_register = REG_REGISTER_SIZE / sizeof(T);
  const int64_t size1 = src->sizes[1];
  const bool hasTail = (size1 % num_per_register != 0);
  const uint16_t repeatTimes = (uint16_t)(size1 / num_per_register);
  const bool hasUnrollTail = (repeatTimes % 2 != 0);
  if (hasTail) {
    if (hasUnrollTail) {
      vector_dma_unalign_vv_2d_vf<T, true, true>(src, dst);
    } else {
      vector_dma_unalign_vv_2d_vf<T, true, false>(src, dst);
    }
  } else {
    if (hasUnrollTail) {
      vector_dma_unalign_vv_2d_vf<T, false, true>(src, dst);
    } else {
      vector_dma_unalign_vv_2d_vf<T, false, false>(src, dst);
    }
  }
}

// Version with "per-raw dispatch" is able to employ DMA copy for
// overlapped perfectly aligned src rows...
// But this is abstact/potential case...
template <typename T>
__aiv__ __attribute__((always_inline)) void
copy_ubuf_to_ubuf_2d_to_1d_core_with_contiguous_last_dim_double_disp(
    memref_t<__ubuf__ T, 2> *src, memref_t<__ubuf__ T, 2> *dst) {
  const int64_t size0 = src->sizes[0];
  const int64_t size1 = src->sizes[1];
  int64_t src_stride0 = src->strides[0];
  int64_t dst_stride0 = dst->strides[0];
  for (int64_t i = 0; i < size0; i++) {
    memref_t<__ubuf__ T, 1> src_1d = {src->allocated,
                                      src->aligned,
                                      src->offset + src_stride0 * i,
                                      {size1},
                                      {1}};
    memref_t<__ubuf__ T, 1> dst_1d = {dst->allocated,
                                      dst->aligned,
                                      dst->offset + dst_stride0 * i,
                                      {size1},
                                      {1}};
    copy_ubuf_to_ubuf_1d_core_with_contiguous_last_dim<T>(&src_1d, &dst_1d);
  }
}

#if BISHENG_TPL_REGBASE
/// Requirement: `stride[1] == 1`
/// - `src|dst` starting address not 32B aligned:
///   - `copy_ubuf_to_ubuf_2d_to_1d_core_with_contiguous_last_dim`
/// - `src&dst` starting address 32B aligned
///   - `src|dst stride[0] < size[1]`: overlap scenario, decompose into loop:
///   `copy_ubuf_to_ubuf_2d_to_1d_core_with_contiguous_last_dim`
///   - `src|dst stride[0] >= size[1]`: default scenario
///     - `src&dst stride[0] == stride[1] * size[1]`: dimension 0 contiguous
///       - Convert to 1D: `offset1D = offset2D, size1D = [size2D[0] *
///       size2D[1]], stride1D = [stride2D[1]]`
///         `copy_ubuf_to_ubuf_1d_core_with_contiguous_last_dim`
///     - `src|dst stride[0] != stride[1] * size[1]`: dimension 0 non-contiguous
///       - `size[1] * dtypeBytes % 32 != 0 || src|dst stride[0] * dtypeBytes %
///       32 != 0`: neither burstLen nor burstGap satisfy 32B alignment,
///       hardware `MOV_UB_TO_UB` instruction cannot be used
///         - `copy_ubuf_to_ubuf_2d_to_1d_core_with_contiguous_last_dim`
///       - Both burstLen and burstGap satisfy 32B alignment:
///       `copy_ubuf_to_ubuf_2d_intrin_core`
/// Note: impl is simplified to merge multiple cases of
/// copy_ubuf_to_ubuf_2d_to_1d_core_with_contiguous_last_dim
template <typename T>
__aiv__ __attribute__((always_inline)) void
copy_ubuf_to_ubuf_2d_core_with_contiguous_last_dim(
    memref_t<__ubuf__ T, 2> *src, memref_t<__ubuf__ T, 2> *dst) {
  auto src_ptr = src->aligned + src->offset;
  auto dst_ptr = dst->aligned + dst->offset;
  const int64_t size0 = src->sizes[0];
  const int64_t size1 = src->sizes[1];
  const int64_t src_stride0 = src->strides[0];
  const int64_t dst_stride0 = dst->strides[0];
  const int64_t src_stride1 = src->strides[1];
  const int64_t dst_stride1 = dst->strides[1];
  constexpr int32_t bytes = sizeof(T);
  constexpr int num_per_block = INTR_BYTES_PER_BLOCK / bytes;
  const int64_t src_gap = calc_ub_gap<T>(src_stride0, size1);
  const int64_t dst_gap = calc_ub_gap<T>(dst_stride0, size1);

  if (0 > src_gap || 0 > dst_gap) [[unlikely]] {
    copy_ubuf_to_ubuf_2d_to_1d_core_with_contiguous_last_dim_double_disp(src,
                                                                         dst);
    return;
  }
  // the start addr is 32B aligned
  if (isAddress32ByteAligned(src_ptr) && isAddress32ByteAligned(dst_ptr)) {
    // axis 0 is contiguous
    if (src_stride0 == src_stride1 * size1 &&
        dst_stride0 == dst_stride1 * size1) {
      memref_t<__ubuf__ T, 1> src_1d = {
          src->allocated, src->aligned, src->offset, {size0 * size1}, {1}};
      memref_t<__ubuf__ T, 1> dst_1d = {
          dst->allocated, dst->aligned, dst->offset, {size0 * size1}, {1}};
      copy_ubuf_to_ubuf_1d_core_with_contiguous_last_dim<T>(&src_1d, &dst_1d);
      return;
    }
    // size & strides are 32B aligned
    if ((src_stride0 % num_per_block == 0 &&
         dst_stride0 % num_per_block == 0) &&
        size1 % num_per_block == 0) {
      copy_ubuf_to_ubuf_2d_intrin_core<T>(src, dst);
      return;
    }
  }
  // remaining cases
  copy_ubuf_to_ubuf_2d_to_1d_core_with_contiguous_last_dim<T>(src, dst);
  return;
}
#else
///========================================
/// m300 arch
///========================================
template <typename T>
__aiv__ __attribute__((always_inline)) void
copy_ubuf_to_ubuf_2d_core_with_contiguous_last_dim(
    memref_t<__ubuf__ T, 2> *src, memref_t<__ubuf__ T, 2> *dst) {
  const int64_t size1 = src->sizes[1];
  const int64_t src_stride0 = src->strides[0];
  const int64_t dst_stride0 = dst->strides[0];
  constexpr int32_t bytes = sizeof(T);
  const int64_t src_gap = calc_ub_gap<T>(src_stride0, size1);
  const int64_t dst_gap = calc_ub_gap<T>(dst_stride0, size1);
  constexpr int num_per_block = INTR_BYTES_PER_BLOCK / sizeof(T);
  auto src_ptr = src->aligned + src->offset;
  auto dst_ptr = dst->aligned + dst->offset;

  if (0 > src_gap || 0 > dst_gap) [[unlikely]] {
    copy_ubuf_to_ubuf_2d_to_1d_core_with_contiguous_last_dim(src, dst);
  } else if (size1 % num_per_block != 0) {
    // In order to prevent repeated use of vmax/vor instead of copy_ub_to_ub.
    if constexpr (std::is_same<float, T>::value ||
                  std::is_same<half, T>::value) {
      vector_eltwise_vv_2d<VectorOpTy::VMAX, T>(src, src, dst);
    } else {
      vector_eltwise_vv_2d<VectorOpTy::VOR, T>(src, src, dst);
    }
  } else {
    copy_ubuf_to_ubuf_2d_intrin_core<T>(src, dst);
  }
}
#endif

/// Directly call `copy_ubuf_to_ubuf_2d_core_with_contiguous_last_dim` in a
/// for-loop, but incorporate logic to select the shorter axis between
/// axis 0 and axis 1 as the loop axis.
template <typename T>
__aiv__ __attribute__((always_inline)) void
copy_ubuf_to_ubuf_3d_core_with_contiguous_last_dim(
    memref_t<__ubuf__ T, 3> *src, memref_t<__ubuf__ T, 3> *dst) {
  const int64_t size0 = src->sizes[0];
  const int64_t size1 = src->sizes[1];
  const int64_t size2 = src->sizes[2];
  constexpr int32_t bytes = sizeof(T);
  const int64_t src_stride0 = src->strides[0];
  const int64_t src_stride1 = src->strides[1];
  const int64_t dst_stride0 = dst->strides[0];
  const int64_t dst_stride1 = dst->strides[1];
  // choose the shorter axis as the loop num
  bool is_repeat_size0 = size0 > size1;
  int repeat_size = is_repeat_size0 ? size0 : size1;
  int64_t loop_num = is_repeat_size0 ? size1 : size0;
  int64_t src_loop_stride = is_repeat_size0 ? src_stride1 : src_stride0;
  int64_t dst_loop_stride = is_repeat_size0 ? dst_stride1 : dst_stride0;
  int64_t src_repeat_stride = is_repeat_size0 ? src_stride0 : src_stride1;
  int64_t dst_repeat_stride = is_repeat_size0 ? dst_stride0 : dst_stride1;

  for (int64_t i = 0; i < loop_num; i++) {
    memref_t<__ubuf__ T, 2> src_2d = {src->allocated,
                                      src->aligned,
                                      src->offset + i * src_loop_stride,
                                      {repeat_size, size2},
                                      {src_repeat_stride, 1}};
    memref_t<__ubuf__ T, 2> dst_2d = {dst->allocated,
                                      dst->aligned,
                                      dst->offset + i * dst_loop_stride,
                                      {repeat_size, size2},
                                      {dst_repeat_stride, 1}};

    copy_ubuf_to_ubuf_2d_core_with_contiguous_last_dim<T>(&src_2d, &dst_2d);
  }
}

#if BISHENG_TPL_REGBASE
/// func of copy ub -> cbuf intrin for 1d and 2d, all dtypes are supported.
/// eg.
///  if copy 1d, burst_cnt is 1 and gap is 0.
///  if copy 2d, burst_cnt, burst_len and gap are all needed to compute.
template <typename T>
__aiv__ __attribute__((always_inline)) void
copy_ubuf_to_cbuf_intrin_core(__cbuf__ T *dst_ptr, __ubuf__ T *src_ptr,
                              uint16_t burst_cnt, uint16_t burst_len,
                              uint16_t src_stride, uint16_t dst_stride) {
  constexpr int32_t bytes = sizeof(T);
  int16_t src_gap = CEIL_DIV(src_stride, UB_ALIGN_BYTES / bytes) - burst_len;
  int16_t dst_gap = CEIL_DIV(dst_stride, L1_ALIGN_BYTES / bytes) - burst_len;
  INTRINSIC(copy_ubuf_to_cbuf, dst_ptr, src_ptr, 0, // sub_blockid
            burst_cnt, burst_len, MAX(src_gap, 0), MAX(dst_gap, 0));
}

template <typename T>
__aiv__ __attribute__((always_inline)) void
copy_ubuf_to_cbuf_1d_core_with_contiguous_last_dim(
    memref_t<__ubuf__ T, 1> *src, memref_t<__cbuf__ T, 1> *dst) {
  auto src_ptr = src->aligned + src->offset;
  auto dst_ptr = dst->aligned + dst->offset;
  const int64_t size0 = src->sizes[0];
  constexpr int num_per_block = INTR_BYTES_PER_BLOCK / sizeof(T);
  uint16_t burst_len = CEIL_DIV(size0, num_per_block);

  // TODO: handle !isAddress32ByteAligned if possible
  copy_ubuf_to_cbuf_intrin_core(dst_ptr, src_ptr,
                                1,         // burst_cnt
                                burst_len, // burst_len
                                0,         // src_stride
                                0);        // dst_stride
}

template <typename T>
__aiv__ __attribute__((always_inline)) void
copy_ubuf_to_cbuf_2d_intrin_core(memref_t<__ubuf__ T, 2> *src,
                                 memref_t<__cbuf__ T, 2> *dst) {
  int64_t size1 = src->sizes[1];
  int64_t src_stride0 = src->strides[0];
  int64_t dst_stride0 = dst->strides[0];
  constexpr int32_t bytes = sizeof(T);
  int64_t size0 = src->sizes[0];
  auto src_ptr = src->aligned + src->offset;
  auto dst_ptr = dst->aligned + dst->offset;
  const int64_t burst_len = CEIL_DIV(size1 * bytes, L1_ALIGN_BYTES);
  const int32_t burst_cnt_main = size0 / INTRIN_MAX_BURST_CNT;
  const int32_t burst_cnt_tail = size0 % INTRIN_MAX_BURST_CNT;
  if (burst_cnt_main > 0) [[unlikely]] {
    copy_ubuf_to_cbuf_intrin_core<T>(dst_ptr, src_ptr,
                                     INTRIN_MAX_BURST_CNT, // burst_cnt
                                     burst_len,            // burst_len
                                     src_stride0,          // src_stride
                                     dst_stride0);         // dst_stride
  }

  if (burst_cnt_tail > 0) [[likely]] {
    const int64_t main_dst_offset =
        burst_cnt_main * INTRIN_MAX_BURST_CNT * dst_stride0;
    const int64_t main_src_offset =
        burst_cnt_main * INTRIN_MAX_BURST_CNT * src_stride0;
    copy_ubuf_to_cbuf_intrin_core<T>(dst_ptr + main_dst_offset,
                                     src_ptr + main_src_offset,
                                     burst_cnt_tail, // burst_cnt
                                     burst_len,      // burst_len
                                     src_stride0,    // src_stride
                                     dst_stride0);   // dst_stride
  }
}

template <typename T>
__aiv__ __attribute__((always_inline)) void
copy_ubuf_to_cbuf_2d_to_1d_core_with_contiguous_last_dim(
    memref_t<__ubuf__ T, 2> *src, memref_t<__cbuf__ T, 2> *dst) {
  const int64_t size0 = src->sizes[0];
  const int64_t size1 = src->sizes[1];
  int64_t src_stride0 = src->strides[0];
  int64_t dst_stride0 = dst->strides[0];
  for (int64_t i = 0; i < size0; i++) {
    memref_t<__ubuf__ T, 1> src_1d = {src->allocated,
                                      src->aligned,
                                      src->offset + src_stride0 * i,
                                      {size1},
                                      {1}};
    memref_t<__cbuf__ T, 1> dst_1d = {dst->allocated,
                                      dst->aligned,
                                      dst->offset + dst_stride0 * i,
                                      {size1},
                                      {1}};
    copy_ubuf_to_cbuf_1d_core_with_contiguous_last_dim<T>(&src_1d, &dst_1d);
  }
}

template <typename T>
__aiv__ __attribute__((always_inline)) void
copy_ubuf_to_cbuf_2d_core_with_contiguous_last_dim(
    memref_t<__ubuf__ T, 2> *src, memref_t<__cbuf__ T, 2> *dst) {
  int64_t size1 = src->sizes[1];
  int64_t src_stride0 = src->strides[0];
  int64_t dst_stride0 = dst->strides[0];
  constexpr int32_t bytes = sizeof(T);
  const int64_t src_gap = calc_ub_gap<T>(src_stride0, size1);
  const int64_t dst_gap = (dst_stride0 - size1) * bytes / L1_ALIGN_BYTES;
  constexpr int num_per_block = INTR_BYTES_PER_BLOCK / sizeof(T);
  auto src_ptr = src->aligned + src->offset;
  auto dst_ptr = dst->aligned + dst->offset;

  if (0 > src_gap || 0 > dst_gap) [[unlikely]] {
    copy_ubuf_to_cbuf_2d_to_1d_core_with_contiguous_last_dim(src, dst);
  } else {
    // TODO: handle !isAddress32ByteAligned if possible
    copy_ubuf_to_cbuf_2d_intrin_core<T>(src, dst);
  }
}

template <typename T>
__aiv__ __attribute__((always_inline)) void
copy_ubuf_to_cbuf_3d_core_with_contiguous_last_dim(
    memref_t<__ubuf__ T, 3> *src, memref_t<__cbuf__ T, 3> *dst) {
  int64_t size0 = src->sizes[0];
  int64_t size1 = src->sizes[1];
  int64_t size2 = src->sizes[2];
  constexpr int32_t bytes = sizeof(T);
  int64_t src_stride0 = src->strides[0];
  int64_t src_stride1 = src->strides[1];
  int64_t dst_stride0 = dst->strides[0];
  int64_t dst_stride1 = dst->strides[1];

  bool is_repeat_size0 = size0 > size1;
  int repeat_size = is_repeat_size0 ? size0 : size1;
  int64_t loop_num = is_repeat_size0 ? size1 : size0;
  int64_t src_loop_stride = is_repeat_size0 ? src_stride1 : src_stride0;
  int64_t dst_loop_stride = is_repeat_size0 ? dst_stride1 : dst_stride0;
  int64_t src_repeat_stride = is_repeat_size0 ? src_stride0 : src_stride1;
  int64_t dst_repeat_stride = is_repeat_size0 ? dst_stride0 : dst_stride1;

  for (int64_t i = 0; i < loop_num; i++) {
    memref_t<__ubuf__ T, 2> src_2d = {src->allocated,
                                      src->aligned,
                                      src->offset + i * src_loop_stride,
                                      {repeat_size, size2},
                                      {src_repeat_stride, 1}};
    memref_t<__cbuf__ T, 2> dst_2d = {dst->allocated,
                                      dst->aligned,
                                      dst->offset + i * dst_loop_stride,
                                      {repeat_size, size2},
                                      {dst_repeat_stride, 1}};

    copy_ubuf_to_cbuf_2d_core_with_contiguous_last_dim<T>(&src_2d, &dst_2d);
  }
}

#if BISHENG_TPL_920R1
// Common <=32-bit emitter shared by the A6 forms: the ordinary load, the
// broadcast load and the in-row padded (span) load. span changes only the
// DMA origin of loop0. A3/A5 build their descriptors in place below.
//
// A loop_desc holds one count per level, and that count applies to both
// sides of the transfer, so it has to be the extent of the source. For an
// ordinary load, and for one with a fused transpose, the extent of the
// destination can still be the extent of the full untrimmed tile. With a
// count taken from there, the transfer extends past the end of the source
// window, and the padding that the caller placed around the valid region is
// overwritten. A broadcast axis is the one exception. On such an axis the
// source extent is 1, as required by the validity check, and the source
// step is 0, so the single element is repeated across the destination. The
// count on a broadcast axis is therefore the extent of the destination.
template <typename T, size_t Rank>
__aiv__ __attribute__((always_inline)) void
load_gm_to_ubuf_by_nddma(memref_t<__gm__ T, Rank> *src,
                         memref_t<__ubuf__ T, Rank> *dst, int64_t lp,
                         int64_t rp, uint32_t pad_bits, uint8_t cache,
                         unsigned axes, bool span, bool first_elem) {
  // Descriptors count 32-bit units: a 64-bit element has to be widened at the
  // call site (see the sizeof(T) == 8 branches), never passed in here.
  static_assert(sizeof(T) <= 4,
                "NDDMA descriptors are 32-bit granular; widen 64-bit types at "
                "the call site");
  using DmaType = std::conditional_t<
#if defined(BSPUB_DAVINCI_BISHENGIR) && BSPUB_DAVINCI_BISHENGIR
      std::is_same_v<T, hifloat8_t> ||
#endif
          std::is_same_v<T, float8_e4m3_t> || std::is_same_v<T, float8_e5m2_t>,
      uint8_t, T>;
  auto *sp = reinterpret_cast<__gm__ DmaType *>(src->aligned + src->offset);
  auto *dp = reinterpret_cast<__ubuf__ DmaType *>(dst->aligned + dst->offset -
                                                  (span ? 0 : lp));
  nddma_desc::loop_desc loop0(
      (axes & (1u << (Rank - 1))) ? dst->sizes[Rank - 1] : src->sizes[Rank - 1],
      dst->strides[Rank - 1],
      (axes & (1u << (Rank - 1))) ? 0 : src->strides[Rank - 1], lp, rp);
  nddma_desc::loop_desc loop1(
      (axes & (1u << (Rank - 2))) ? dst->sizes[Rank - 2] : src->sizes[Rank - 2],
      dst->strides[Rank - 2],
      (axes & (1u << (Rank - 2))) ? 0 : src->strides[Rank - 2]);
  if constexpr (Rank == 2) {
    nddma_desc desc(loop1, loop0);
    if (first_elem) {
      INTRINSIC(nddma_out_to_ub, dp, sp, 0, desc, 0, NEAREST_PADDING, cache);
    } else {
      INTRINSIC(nddma_out_to_ub, dp, sp, 0, desc, pad_bits, CONSTANT_PADDING,
                cache);
    }
  } else {
    nddma_desc::loop_desc loop2((axes & 1) ? dst->sizes[0] : src->sizes[0],
                                dst->strides[0],
                                (axes & 1) ? 0 : src->strides[0]);
    nddma_desc desc(loop2, loop1, loop0);
    if (first_elem) {
      INTRINSIC(nddma_out_to_ub, dp, sp, 0, desc, 0, NEAREST_PADDING, cache);
    } else {
      INTRINSIC(nddma_out_to_ub, dp, sp, 0, desc, pad_bits, CONSTANT_PADDING,
                cache);
    }
  }
}
#endif  // BISHENG_TPL_920R1

template <typename T>
__aiv__ __attribute__((always_inline)) void load_gm_to_ubuf_2d_by_nddma(
    memref_t<__gm__ T, 2> *src, memref_t<__ubuf__ T, 2> *dst, PadMode pad_mode,
    typename PadValueType<T>::type pad_value, int64_t left_padding_num,
    uint8_t l2_cache_ctl, unsigned broadcast_axes = 0) {
  static_assert(
      sizeof(T) <= 8,
      "DMA only supports types up to 64-bit. "
      "Larger types (e.g., long double, __int128) are not supported.");
  // nddma_out_to_ub does not support FP8, and this is only data movement which
  // has no impact on precision. Conversion to U8 is feasible as long as the bit
  // width is the same.
  using DmaType = std::conditional_t<
#if defined(BSPUB_DAVINCI_BISHENGIR) && BSPUB_DAVINCI_BISHENGIR
      std::is_same_v<T, hifloat8_t> ||
#endif
          std::is_same_v<T, float8_e4m3_t> || std::is_same_v<T, float8_e5m2_t>,
      uint8_t, T>;

  // NDDMA expresses padding natively in the descriptor: every loop_desc
  // level carries 8-bit element-granular lp/rp counts, and the pad_val
  // operand (written to the PAD_VAL_NDDMA SPR, a register separate from the
  // MTE set_mov_pad_val SPR) supplies the CONSTANT_PADDING fill. Alignment
  // padding lives on the innermost (loop0) axis: lp is the tile's left
  // padding and rp rounds (lp + size) up to a whole 32B block, mirroring the
  // MTE rightPaddingNum. FirstElem keeps zero counts and NEAREST_PADDING:
  // the exact replication element of the hardware mode is not yet confirmed
  // against the hardware spec, so padded FirstElem loads stay on the scalar
  // path at the call site and this branch preserves the old descriptor.
  //
  // The per-loop placement of the fill (whole-transfer vs per-iteration) is
  // also unconfirmed, so a padded call is sound only when each row's padded
  // span stays inside the row itself. loop0 counts src->sizes[1], so the
  // span is CEIL_FACTOR(lp + src->sizes[1], 32B/sizeof(T)), and the caller
  // must guarantee:
  //   1) dst->strides[0] * sizeof(T) is 32B aligned, and
  //   2) CEIL_FACTOR(lp + src->sizes[1], 32B/sizeof(T)) <= dst->strides[0].
  // Under both, either fill placement yields identical UB contents (the
  // per-row overlap regions are gaps written with the same pad constant);
  // load_gm_to_ubuf_2d_core enforces exactly these gates.
  //
  // Both the gate and the span are therefore measured with the extent of the
  // source. A destination extent below that one is a violation of the
  // contract of the copy, which hivm.hir.load rejects only when the two
  // extents are static (HIVMDMAOps.cpp, "dst last dimension cannot be less
  // than src's"). This path reads no further than the gate admits, so a
  // dynamic extent pair in breach of the contract is bounded by the gate
  // rather than by the relation between the two extents.
  constexpr int64_t npb = UB_ALIGN_BYTES / sizeof(T);
  int64_t lp = 0;
  int64_t rp = 0;
  if (left_padding_num != 0 &&
      (pad_mode == PadMode::Null || pad_mode == PadMode::Value)) {
    lp = left_padding_num;
    // src->sizes[1] elements are transferred on loop0, so the block
    // rounding applies to a padded span measured with that same extent.
    int64_t span = lp + src->sizes[1];
    rp = CEIL_FACTOR(span, npb) - span;
  }
  uint32_t nddma_pad_val = 0;
  if (pad_mode == PadMode::Value) {
    using PadValueT = typename PadValueType<T>::type;
    if constexpr (sizeof(PadValueT) == 1) {
      nddma_pad_val = *((uint8_t *)(&pad_value));
    } else if constexpr (sizeof(PadValueT) == 2) {
      nddma_pad_val = *((uint16_t *)(&pad_value));
    } else {
      // 32-bit element types, and the low half of a 64-bit pattern: the
      // padded b64 transpose path is diverted to scalar at the call site,
      // so the high half never matters here.
      nddma_pad_val = *((uint32_t *)(&pad_value));
    }
  }
  // The fill precedes the data at the DMA start, so the DMA start is the
  // pulled-back address dst->offset - lp, the same address whose 32B
  // alignment the caller verified (mirroring the MTE pull-back).
  __gm__ DmaType *src_ptr =
      reinterpret_cast<__gm__ DmaType *>(src->aligned + src->offset);
  __ubuf__ DmaType *dst_ptr =
      reinterpret_cast<__ubuf__ DmaType *>(dst->aligned + dst->offset - lp);

  if constexpr (sizeof(T) <= 4) {
#if BISHENG_TPL_920R1
    load_gm_to_ubuf_by_nddma<T, 2>(src, dst, lp, rp, nddma_pad_val,
                                   l2_cache_ctl, broadcast_axes, false,
                                   pad_mode == PadMode::FirstElem);
#else
    // A3/A5 keep the descriptor built in place, exactly as before the A6
    // shared emitter existed.
    // One count per loop level applies to both sides, so every count is the
    // extent of the source. See the note on the A6 emitter above.
    nddma_desc::loop_desc loop0(src->sizes[1], dst->strides[1], src->strides[1],
                                lp, rp);
    nddma_desc::loop_desc loop1(src->sizes[0], dst->strides[0],
                                src->strides[0]);
    nddma_desc desc(loop1, loop0);

    if (pad_mode == PadMode::FirstElem) {
      INTRINSIC(nddma_out_to_ub, dst_ptr, src_ptr, 0, desc, 0, NEAREST_PADDING,
                l2_cache_ctl);
    } else {
      INTRINSIC(nddma_out_to_ub, dst_ptr, src_ptr, 0, desc, nddma_pad_val,
                CONSTANT_PADDING, l2_cache_ctl);
    }
#endif
  } else if constexpr (sizeof(T) == 8) {
    // 64-bit version
    using T32 = typename std::conditional<std::is_same_v<T, int64_t>, int32_t,
                                          uint32_t>::type;

    __gm__ T32 *src_32 = reinterpret_cast<__gm__ T32 *>(src_ptr);
    __ubuf__ T32 *dst_32 = reinterpret_cast<__ubuf__ T32 *>(dst_ptr);

    nddma_desc::loop_desc loop0(src->sizes[1] * 2, dst->strides[1] * 2,
                                src->strides[1] * 2, lp * 2, rp * 2);
    nddma_desc::loop_desc loop1(src->sizes[0] * 2, dst->strides[0] * 2,
                                src->strides[0] * 2);
    nddma_desc desc(loop1, loop0);

    if (pad_mode == PadMode::FirstElem) {
      INTRINSIC(nddma_out_to_ub, dst_32, src_32, 0, desc, 0, NEAREST_PADDING,
                l2_cache_ctl);
    } else {
      INTRINSIC(nddma_out_to_ub, dst_32, src_32, 0, desc, nddma_pad_val,
                CONSTANT_PADDING, l2_cache_ctl);
    }
  }
}

template <typename T>
__aiv__ __attribute__((always_inline)) void load_gm_to_ubuf_3d_by_nddma(
    memref_t<__gm__ T, 3> *src, memref_t<__ubuf__ T, 3> *dst,
    uint8_t l2_cache_ctl = 0, unsigned broadcast_axes = 0) {
  static_assert(
      sizeof(T) <= 8,
      "DMA only supports types up to 64-bit. "
      "Larger types (e.g., long double, __int128) are not supported.");

  using DmaType = std::conditional_t<
#if defined(BSPUB_DAVINCI_BISHENGIR) && BSPUB_DAVINCI_BISHENGIR
      std::is_same_v<T, hifloat8_t> ||
#endif
          std::is_same_v<T, float8_e4m3_t> || std::is_same_v<T, float8_e5m2_t>,
      uint8_t, T>;

  __gm__ DmaType *src_ptr =
      reinterpret_cast<__gm__ DmaType *>(src->aligned + src->offset);
  __ubuf__ DmaType *dst_ptr =
      reinterpret_cast<__ubuf__ DmaType *>(dst->aligned + dst->offset);

  if constexpr (sizeof(T) <= 4) {
#if BISHENG_TPL_920R1
    load_gm_to_ubuf_by_nddma<T, 3>(src, dst, 0, 0, 0, l2_cache_ctl,
                                   broadcast_axes, false, true);
#else
    // A3/A5 keep the descriptor built in place, exactly as before the A6
    // shared emitter existed.
    nddma_desc::loop_desc loop0(src->sizes[2], dst->strides[2],
                                src->strides[2]);
    nddma_desc::loop_desc loop1(src->sizes[1], dst->strides[1],
                                src->strides[1]);
    nddma_desc::loop_desc loop2(src->sizes[0], dst->strides[0],
                                src->strides[0]);
    nddma_desc desc(loop2, loop1, loop0);

    INTRINSIC(nddma_out_to_ub, dst_ptr, src_ptr, 0, desc, 0, NEAREST_PADDING,
              0);
#endif
  } else if constexpr (sizeof(T) == 8) {
    // 64-bit version
    using T32 = typename std::conditional<std::is_same_v<T, int64_t>, int32_t,
                                          uint32_t>::type;

    __gm__ T32 *src_32 = reinterpret_cast<__gm__ T32 *>(src_ptr);
    __ubuf__ T32 *dst_32 = reinterpret_cast<__ubuf__ T32 *>(dst_ptr);

    nddma_desc::loop_desc loop0(src->sizes[2] * 2, dst->strides[2] * 2,
                                src->strides[2] * 2);
    nddma_desc::loop_desc loop1(src->sizes[1] * 2, dst->strides[1] * 2,
                                src->strides[1] * 2);
    nddma_desc::loop_desc loop2(src->sizes[0] * 2, dst->strides[0] * 2,
                                src->strides[0] * 2);
    nddma_desc desc(loop2, loop1, loop0);

    INTRINSIC(nddma_out_to_ub, dst_32, src_32, 0, desc, 0, NEAREST_PADDING, 0);
  }
}

#if BISHENG_TPL_920R1
// Validate layout and byte-offset arithmetic before forming pointers. Like
// ordinary loads/copies, allocation validity is the source program contract.
// Both paths below touch only view indices: DMA uses exact W and zero source
// steps on singleton broadcast axes; scalar padding never reads the source.
template <typename T, size_t Rank>
__aiv__ __attribute__((always_inline)) bool
span_layout_valid(int64_t offset, const int64_t *sizes,
                  const int64_t *strides) {
  constexpr int64_t limit = INT64_MAX / sizeof(T);
  if (offset < 0 || offset > limit || strides[Rank - 1] != 1)
    return false;
  bool empty = false;
  for (unsigned i = 0; i < Rank; ++i) {
    if (sizes[i] < 0 || strides[i] < 0)
      return false;
    empty |= sizes[i] == 0;
  }
  // Empty sources have no read interval, including natural zero row strides.
  if (empty)
    return true;
  int64_t extent = 1;
  for (int i = Rank - 1; i >= 0; --i) {
    const int64_t n = sizes[i], step = strides[i];
    if (n < 0 || step < 0 || (i < Rank - 1 && step < extent))
      return false;
    if (n > 1) {
      if (step > (limit - extent) / (n - 1))
        return false;
      extent += (n - 1) * step;
    }
  }
  return extent <= limit - offset;
}

template <typename T, size_t Rank, bool DisableDCache = false>
__aiv__ __attribute__((always_inline)) void
load_gm_to_ubuf_span_core(memref_t<__gm__ T, Rank> *src,
                          memref_t<__ubuf__ T, Rank> *dst, PadMode mode,
                          PadValueT<T> pad, int64_t lp, int64_t rp,
                          EvictionPolicy eviction, unsigned axes) {
  static_assert(Rank == 2 || Rank == 3);
  static_assert(sizeof(T) <= 4);
  if constexpr (std::is_same_v<T, float8_e4m3_t> ||
                std::is_same_v<T, float8_e5m2_t>) {
    // The existing f32 ABI carries zero-extended FP8 bits, not a numerical
    // float. Reuse byte movement on BOTH paths: the SDK forbids FP8 scalar
    // arithmetic/constants, and a numerical cast would change the pad value.
    memref_t<__gm__ uint8_t, Rank> bytes_src{
        reinterpret_cast<__gm__ uint8_t *>(src->allocated),
        reinterpret_cast<__gm__ uint8_t *>(src->aligned), src->offset};
    memref_t<__ubuf__ uint8_t, Rank> bytes_dst{
        reinterpret_cast<__ubuf__ uint8_t *>(dst->allocated),
        reinterpret_cast<__ubuf__ uint8_t *>(dst->aligned), dst->offset};
    for (unsigned i = 0; i < Rank; ++i) {
      bytes_src.sizes[i] = src->sizes[i];
      bytes_src.strides[i] = src->strides[i];
      bytes_dst.sizes[i] = dst->sizes[i];
      bytes_dst.strides[i] = dst->strides[i];
    }
    uint8_t byte = static_cast<uint8_t>(*reinterpret_cast<uint32_t *>(&pad));
    load_gm_to_ubuf_span_core<uint8_t, Rank, DisableDCache>(
        &bytes_src, &bytes_dst, mode, byte, lp, rp, eviction, axes);
  } else {
    const int64_t w = src->sizes[Rank - 1], d = dst->sizes[Rank - 1];
    bool valid = mode == PadMode::Value && lp >= 0 && rp >= 0 && w >= 0 &&
                 d >= 0 && lp <= d && w <= d - lp && rp == d - lp - w &&
                 !(axes >> (Rank - 1)) &&
                 span_layout_valid<T, Rank>(src->offset, src->sizes,
                                            src->strides) &&
                 span_layout_valid<T, Rank>(dst->offset, dst->sizes,
                                            dst->strides);
    bool empty = d == 0;
    bool fields = w > 0 && w <= 0xfffff && lp <= 255 && rp <= 255;
    for (unsigned i = 0; i < Rank - 1; ++i) {
      const bool broadcast = axes & (1u << i);
      valid &= broadcast ? (src->sizes[i] == 1 && dst->sizes[i] >= 1 &&
                            dst->sizes[i] <= 0xfffff)
                         : src->sizes[i] == dst->sizes[i];
      empty |= dst->sizes[i] == 0;
      fields &= dst->sizes[i] <= 0xfffff && dst->strides[i] <= 0xfffff &&
                (broadcast || src->strides[i] <= 0xffffffffLL);
    }
    if (!valid) {
      __builtin_cce_trap_mov(1);
      return;
    }
    if (empty)
      return;
    if (fields) {
      uint32_t bits = 0;
      if constexpr (sizeof(T) == 1)
        bits = *reinterpret_cast<uint8_t *>(&pad);
      else if constexpr (sizeof(T) == 2)
        bits = *reinterpret_cast<uint16_t *>(&pad);
      else
        bits = *reinterpret_cast<uint32_t *>(&pad);
      load_gm_to_ubuf_by_nddma<T, Rank>(src, dst, lp, rp, bits,
                                        static_cast<uint8_t>(eviction), axes,
                                        true, false);
      return;
    }
    // Includes zero W (all pad), wide pad/count/stride fields. The existing
    // scalar helper owns cache reads and MTE2/S event handshakes for both
    // ranks.
    if constexpr (Rank == 2)
      load_gm_to_ubuf_2d_by_scalar_brc_pad<T, DisableDCache>(
          src, dst, axes, true, lp, rp, &pad);
    else
      load_gm_to_ubuf_3d_by_scalar_brc_pad<T, DisableDCache>(
          src, dst, axes, true, lp, rp, &pad);
  }
}

#define REGISTE_DMA_SPAN_LOAD(dim, type)                                       \
  __aiv__ __attribute__((always_inline)) void                                  \
      _mlir_ciface_load_gm_to_ubuf_##dim##d_##type##_span(                     \
          memref_t<__gm__ type, dim> *src, memref_t<__ubuf__ type, dim> *dst,  \
          PadMode mode, PadValueT<type> pad, int64_t lp, int64_t rp,           \
          EvictionPolicy eviction, uint32_t axes) {                           \
    load_gm_to_ubuf_span_core<type, dim>(                                      \
        src, dst, mode, pad, lp, rp, eviction, axes);                          \
  }                                                                            \
  __aiv__ __attribute__((always_inline)) void                                  \
      _mlir_ciface_load_gm_to_ubuf_##dim##d_##type##_span_nocache(             \
          memref_t<__gm__ type, dim> *src, memref_t<__ubuf__ type, dim> *dst,  \
          PadMode mode, PadValueT<type> pad, int64_t lp, int64_t rp,           \
          EvictionPolicy eviction, uint32_t axes) {                           \
    load_gm_to_ubuf_span_core<type, dim, true>(                                \
        src, dst, mode, pad, lp, rp, eviction, axes);                          \
  }
#endif

template <typename T>
__aiv__ __attribute__((always_inline)) void load_gm_to_ubuf_2d_by_nddma(
    memref_t<__gm__ T, 2> *src, memref_t<__ubuf__ T, 2> *dst, PadMode pad_mode,
    typename PadValueType<T>::type pad_value, int64_t left_padding_num,
    uint8_t l2_cache_ctl, unsigned broadcast_axes);

template <typename T>
__aiv__ __attribute__((always_inline)) void
load_gm_to_ubuf_3d_by_nddma(memref_t<__gm__ T, 3> *src,
                            memref_t<__ubuf__ T, 3> *dst, uint8_t l2_cache_ctl,
                            unsigned broadcast_axes);

#endif

template <typename T>
__aiv__ __attribute__((always_inline)) void set_atomic_type() {
  if constexpr (std::is_same<T, bfloat16_t>::value) {
    INTRINSIC_NO_ARGS(set_atomic_bf16);
  } else if constexpr (std::is_same<T, half>::value) {
    INTRINSIC_NO_ARGS(set_atomic_f16);
  } else if constexpr (std::is_same<T, float>::value) {
    INTRINSIC_NO_ARGS(set_atomic_f32);
  } else if constexpr (std::is_same<T, int8_t>::value) {
    INTRINSIC_NO_ARGS(set_atomic_s8);
  } else if constexpr (std::is_same<T, int16_t>::value) {
    INTRINSIC_NO_ARGS(set_atomic_s16);
  } else if constexpr (std::is_same<T, int32_t>::value) {
    INTRINSIC_NO_ARGS(set_atomic_s32);
  } else {
    static_assert("unsupport atomic type");
  }
}

template <typename T>
__aiv__ __attribute__((always_inline)) void
set_atomic_kind(AtomicKind atomic_kind) {
  set_atomic_type<T>();

  if (atomic_kind == AtomicKind::Add) {
    INTRINSIC_NO_ARGS(set_atomic_add);
  }
  if (atomic_kind == AtomicKind::Max) {
    INTRINSIC_NO_ARGS(set_atomic_max);
  }
  if (atomic_kind == AtomicKind::Min) {
    INTRINSIC_NO_ARGS(set_atomic_min);
  } else {
    static_assert("unsupport atomic kind");
  }
}

__aiv__ __attribute__((always_inline)) void
set_store_atomic_none(AtomicKind atomic_kind);

template <typename T>
__aiv__ __attribute__((always_inline)) T set_pad_value_null() {
  if constexpr (std::is_same_v<T, bfloat16_t> || std::is_same_v<T, half>) {
    return {0};
  } else if constexpr (std::is_same_v<T, float>) {
    return 0.0;
  } else if constexpr (std::is_same_v<T, int8_t> ||
                       std::is_same_v<T, uint8_t>) {
    return '\0';
  } else if constexpr (std::is_same_v<T, int16_t> ||
                       std::is_same_v<T, uint16_t> ||
                       std::is_same_v<T, int32_t> ||
                       std::is_same_v<T, uint32_t> ||
                       std::is_same_v<T, int64_t> ||
                       std::is_same_v<T, uint64_t>) {
    return 0;
  } else {
    static_assert("unsupport pad value");
  }
}

#if BISHENG_TPL_REGBASE
/// Rewrite the per-row padding of a b64 UB buffer with pad_value.
///
/// All addressing is anchored at the aligned DMA start
///   base = dst->aligned + dst->offset - left_padding_num,
/// which is 32B aligned by construction of left_padding_num
/// (= dst->offset % num_per_block, guaranteed by the IR layer), even when
/// dst->offset itself is not aligned. In this coordinate system row i holds
/// valid data in [lp + i*stride, lp + i*stride + size).
///
/// Two regions are repaired per row (the MTE writes both with the pad value
/// truncated to the low 32 bits, sign-extended, for b64):
/// - left pad [0, lp) of the row's first block: only the pad lanes are
///   touched (data starts at lane lp), so a single masked store suffices;
/// - tail block [CEIL(lp+size, npb) - npb, CEIL(lp+size, npb)): the valid
///   data inside it is always a prefix, so the final content (data prefix
///   + pad tail) is composed in registers and committed with one store.
///   Never store pad over the valid lanes and restore them afterwards:
///   this repair is not ordered against scalar (S-pipe) readers of the
///   buffer, and they would observe the transient pad as data.
///
/// When the whole row span fits in one block (lp + size <= npb) the tail
/// block is also the first block and its restore mask covers the left pad
/// lanes too; the left-pad rewrite runs before the tail snapshot, so the
/// restore writes back the corrected pad value, not the truncated one.
template <typename T, int DIM,
          typename = std::enable_if_t<std::is_same_v<T, int64_t> ||
                                      std::is_same_v<T, uint64_t>>>
__aiv__ __attribute__((always_inline)) void
apply_padding_b64(memref_t<__ubuf__ T, DIM> *dst, int64_t left_padding_num,
                  int64_t row_base, int64_t pad_value, int64_t repeat) {
  constexpr int num_per_block = INTR_BYTES_PER_BLOCK / sizeof(T);
  int64_t size = dst->sizes[DIM - 1];
  int64_t stride = dst->strides[0];
  // Defensive guard: base below addresses base + i*stride + k*num_per_block,
  // which stays 32B aligned only when left_padding_num stays inside one
  // block and the row stride is a whole number of blocks (multi-row case).
  // NOTE: the only live caller (the C310 contiguous-last-dim path in
  // load_gm_to_ubuf_2d_core) already diverts non-block-aligned row strides
  // to the scalar fallback before entering the vector DMA, so the stride
  // condition here is a last-resort defense, not the primary gate. If it
  // ever fires, skipping the repair (data lanes stay intact) is the safe
  // behavior.
  if (left_padding_num < 0 || left_padding_num >= num_per_block ||
      ((repeat > 1 || row_base > 0) && stride % num_per_block != 0)) {
    return;
  }
  // Per-row span in dma coordinates (relative to the aligned DMA start).
  int64_t data_end = left_padding_num + size;
  int64_t block_end = CEIL_FACTOR(data_end, num_per_block);
  int64_t align_pad = block_end - data_end; // in [0, num_per_block)
  if (align_pad == 0 && left_padding_num == 0) {
    return;
  }
  // 32B aligned DMA start: the address the MTE actually begins writing at.
  // row_base is the first row of this chunk: align_pad_for_load_b64_2d
  // splits tiles taller than INTR_MAX_REPEAT_CNTS (255) into chunks and
  // must repair rows [row_base, row_base + repeat), not restart at row 0
  // (rows 255+ of >255-row tiles kept the MTE-truncated pad otherwise).
  __ubuf__ T *block_ptr =
      dst->aligned + dst->offset - left_padding_num + row_base * stride;
  int shift_num = block_end - num_per_block;
  __VEC_SCOPE__ {
    for (uint16_t i = 0; i < static_cast<uint16_t>(repeat); ++i) {
      // Left-pad rewrite: restore the true 64-bit pad_value in
      // [0, left_padding_num) of the row's first block. Data begins at lane
      // left_padding_num, so the masked store cannot touch it.
      // This MUST run before the tail-block snapshot below: when the whole
      // row span fits in one block (lp + size <= num_per_block) the tail
      // block IS this block and the tail overlay's mask covers [0, lp) as
      // well, so the snapshot must capture the corrected pad for the
      // overlay to write it back instead of the MTE-truncated value.
      if (left_padding_num > 0) {
        __ubuf__ T *first_block_ptr = i * stride + block_ptr;
        uint32_t vl_lp = left_padding_num; // re-init per row (plt consumes)
        vector_bool mask_lpad = plt_2xvl_b64(vl_lp, POST_UPDATE);
        VectorReg<T> v_lpad;
        vdup(v_lpad, pad_value, mask_lpad, MODE_ZEROING);
        vsts(v_lpad, first_block_ptr, 0, mask_lpad);
      }
      if (align_pad == 0) {
        continue; // data fills the tail block completely; nothing to repair
      }
      __ubuf__ T *till_block_ptr =
          i * stride + block_ptr + shift_num; // 32B aligned per guard
      // make mask. The counters MUST be re-initialized per row:
      // plt_2xvl_b64(..., POST_UPDATE) consumes/advances its counter (the
      // chaining convention, cf. ReductionWithIndex), so hoisting these
      // declarations out of the loop leaves rows 1..N with exhausted
      // counters and silently skips their repair.
      uint32_t vl_all = num_per_block;
      uint32_t vl_val = num_per_block - align_pad; // >= 1, no underflow
      vector_bool mask_all = plt_2xvl_b64(vl_all, POST_UPDATE);
      vector_bool mask_val = plt_2xvl_b64(vl_val, POST_UPDATE);
      VectorReg<T> v_src;
      VectorReg<T> v_dst;
      vlds(v_src, till_block_ptr, 0);
      vdup(v_dst, pad_value, mask_all, MODE_ZEROING);
      // Overlay the valid prefix onto the pad vector in registers, then
      // commit the final content with a single store. Storing pad on all
      // lanes first and restoring the valid prefix afterwards (the previous
      // sequence) left a window where the valid lanes hold the pad value.
      // This repair runs on the V pipe while a scalar (S-pipe) consumer of
      // the buffer is not ordered against it: the caller-side event
      // handshake on (V, S) is released by earlier V work, so it cannot
      // cover these stores, and the consumer could read the transient pad
      // value as data. Writing each valid lane with its own snapshot value
      // is idempotent, which closes that window without any fence.
      vmov(v_dst, v_src, mask_val, MODE_MERGING);
      vsts(v_dst, till_block_ptr, 0, mask_all);
    }
  }
}
#else
///========================================
/// m300 arch
///========================================
template <typename T, int DIM,
          typename = std::enable_if_t<std::is_same_v<T, int64_t> ||
                                      std::is_same_v<T, uint64_t>>>
__aiv__ __attribute__((always_inline)) void
apply_padding_b64(memref_t<__ubuf__ T, DIM> *dst, int64_t left_padding_num,
                  int64_t row_base, int64_t pad_value, int64_t repeat) {
  // m300: b64 tail padding repair is not implemented; keep the signature in
  // sync with the C310 variant so shared callers compile on both arches.
}
#endif

#if BISHENG_TPL_REGBASE
#define REGISTE_DMA_LOAD_NOCACHE(dim, type)                                    \
  __aiv__ __attribute__((always_inline)) void                                  \
      _mlir_ciface_load_gm_to_ubuf_##dim##d_##type##_nocache(                  \
          memref_t<__gm__ type, dim> *src, memref_t<__ubuf__ type, dim> *dst,  \
          PadMode pad_mode, PadValueT<type> pad_value,                         \
          int64_t left_padding_num, EvictionPolicy eviction_policy) {          \
    load_gm_to_ubuf_##dim##d_core<type, true>(                                 \
        src, dst, pad_mode, pad_value, left_padding_num, eviction_policy);     \
  }
#else
#define REGISTE_DMA_LOAD_NOCACHE(dim, type)
#endif

#define DECLARE_DMA_LOAD(dim, type)                                            \
  __aiv__ __attribute__((always_inline)) void                                  \
      _mlir_ciface_load_gm_to_ubuf_##dim##d_##type(                            \
          memref_t<__gm__ type, dim> *src, memref_t<__ubuf__ type, dim> *dst,  \
          PadMode pad_mode, type pad_value, int64_t left_padding_num,          \
          EvictionPolicy eviction_policy)

#define REGISTE_DMA_LOAD(dim, type)                                            \
  DECLARE_DMA_LOAD(dim, type) {                                                \
    load_gm_to_ubuf_##dim##d_core<type>(src, dst, pad_mode, pad_value,         \
                                        left_padding_num, eviction_policy);    \
  }                                                                            \
  REGISTE_DMA_LOAD_NOCACHE(dim, type)

#if BISHENG_TPL_REGBASE

#define DECLARE_DMA_LOAD_FP8(dim, type)                                        \
  __aiv__ __attribute__((always_inline)) void                                  \
      _mlir_ciface_load_gm_to_ubuf_##dim##d_##type(                            \
          memref_t<__gm__ type, dim> *src, memref_t<__ubuf__ type, dim> *dst,  \
          PadMode pad_mode, float pad_value, int64_t left_padding_num,         \
          EvictionPolicy eviction_policy)

#define REGISTE_DMA_LOAD_FP8(dim, type)                                        \
  DECLARE_DMA_LOAD_FP8(dim, type) {                                            \
    load_gm_to_ubuf_##dim##d_core<type>(src, dst, pad_mode, pad_value,         \
                                        left_padding_num, eviction_policy);    \
  }                                                                            \
  REGISTE_DMA_LOAD_NOCACHE(dim, type)

#endif

#define DECLARE_DMA_STORE(dim, type)                                           \
  __aiv__ __attribute__((always_inline)) void                                  \
      _mlir_ciface_store_ubuf_to_gm_##dim##d_##type(                           \
          memref_t<__ubuf__ type, dim> *src, memref_t<__gm__ type, dim> *dst,  \
          AtomicKind atomic_kind)

#if BISHENG_TPL_C310
#define REGISTE_DMA_STORE_CACHE(dim, type)                                     \
  __aiv__ __attribute__((always_inline)) void                                  \
      _mlir_ciface_store_ubuf_to_gm_##dim##d_##type##_with_cache(              \
          memref_t<__ubuf__ type, dim> *src, memref_t<__gm__ type, dim> *dst,  \
          AtomicKind atomic_kind, uint32_t l2_cache_ctl) {                     \
    store_ubuf_to_gm_##dim##d_core<type>(src, dst, atomic_kind, l2_cache_ctl); \
  }
#else
#define REGISTE_DMA_STORE_CACHE(dim, type)
#endif

#define REGISTE_DMA_STORE(dim, type)                                           \
  DECLARE_DMA_STORE(dim, type) {                                               \
    store_ubuf_to_gm_##dim##d_core<type>(src, dst, atomic_kind);               \
  }                                                                            \
  REGISTE_DMA_STORE_CACHE(dim, type)

#define REGISTE_DMA_CBUF_COPY(src_scope, dst_scope, dim, type)                 \
  DECLARE_DMA_CBUF_COPY(src_scope, dst_scope, dim, type) {                     \
    copy_##src_scope##_to_##dst_scope##_##dim##d_core<type>(src, dst,          \
                                                            pad_mode);         \
  }

#define DECLARE_DMA_UB_COPY(src_scope, dst_scope, dim, type)                   \
  __aiv__ __attribute__((always_inline)) void                                  \
      _mlir_ciface_copy_##src_scope##_to_##dst_scope##_##dim##d_##type(        \
          memref_t<__##src_scope##__ type, dim> *src,                          \
          memref_t<__##dst_scope##__ type, dim> *dst)

#define REGISTE_DMA_UB_COPY(src_scope, dst_scope, dim, type)                   \
  DECLARE_DMA_UB_COPY(src_scope, dst_scope, dim, type) {                       \
    copy_##src_scope##_to_##dst_scope##_##dim##d_core<type>(src, dst);         \
  }

#define REGISTE_DMA_L1_LOAD(dim, type)                                         \
  DECLARE_DMA_L1_LOAD(dim, type) {                                             \
    load_gm_to_cbuf_##dim##d_core<type>(src, dst, pad_mode);                   \
  }

#define DECLARE_DMA_L1_LOAD(dim, type)                                         \
  __aicore__ __attribute__((always_inline)) void                               \
      _mlir_ciface_load_gm_to_cbuf_##dim##d_##type(                            \
          memref_t<__gm__ type, dim> *src, memref_t<__cbuf__ type, dim> *dst,  \
          pad_t pad_mode)

// clang-format off
#define DECLARE_DMA_L1_LOAD_PREALLOC(dim, type)                                \
  __aicore__ __attribute__((always_inline)) void                               \
  _mlir_ciface_load_gm_to_cbuf_##dim##d_##type##_prealloc(                     \
      memref_t<__gm__ type, dim> *src, memref_t<__cbuf__ type, dim> *dst,      \
      pad_t pad_mode)

#define REGISTE_DMA_L1_LOAD_PREALLOC(dim, type)                                \
  DECLARE_DMA_L1_LOAD_PREALLOC(dim, type) {                                    \
    load_gm_to_cbuf_##dim##d_core<type>(src, dst, pad_mode, true);             \
  }
// clang-format on

extern "C" {
//===-------------------------------------------------------------------===//
// load gm to ub, 1 dim
//===-------------------------------------------------------------------===//
DECLARE_DMA_LOAD(1, int8_t);
DECLARE_DMA_LOAD(1, uint8_t);
DECLARE_DMA_LOAD(1, int16_t);
DECLARE_DMA_LOAD(1, uint16_t);
DECLARE_DMA_LOAD(1, int32_t);
DECLARE_DMA_LOAD(1, uint32_t);
DECLARE_DMA_LOAD(1, int64_t);
DECLARE_DMA_LOAD(1, uint64_t);
DECLARE_DMA_LOAD(1, half);
DECLARE_DMA_LOAD(1, float);
DECLARE_DMA_LOAD(1, bfloat16_t);
#if BISHENG_TPL_REGBASE
#if defined(BSPUB_DAVINCI_BISHENGIR) && BSPUB_DAVINCI_BISHENGIR
DECLARE_DMA_LOAD_FP8(1, hifloat8_t);
#endif
DECLARE_DMA_LOAD_FP8(1, float8_e4m3_t);
DECLARE_DMA_LOAD_FP8(1, float8_e5m2_t);
#endif

//===-------------------------------------------------------------------===//
// load gm to ub, 2 dim
//===-------------------------------------------------------------------===//
DECLARE_DMA_LOAD(2, int8_t);
DECLARE_DMA_LOAD(2, uint8_t);
DECLARE_DMA_LOAD(2, int16_t);
DECLARE_DMA_LOAD(2, uint16_t);
DECLARE_DMA_LOAD(2, int32_t);
DECLARE_DMA_LOAD(2, uint32_t);
DECLARE_DMA_LOAD(2, int64_t);
DECLARE_DMA_LOAD(2, uint64_t);
DECLARE_DMA_LOAD(2, half);
DECLARE_DMA_LOAD(2, float);
DECLARE_DMA_LOAD(2, bfloat16_t);
#if BISHENG_TPL_REGBASE
#if defined(BSPUB_DAVINCI_BISHENGIR) && BSPUB_DAVINCI_BISHENGIR
DECLARE_DMA_LOAD_FP8(2, hifloat8_t);
#endif
DECLARE_DMA_LOAD_FP8(2, float8_e4m3_t);
DECLARE_DMA_LOAD_FP8(2, float8_e5m2_t);
#endif

//===-------------------------------------------------------------------===//
// load gm to ub, 3 dim
//===-------------------------------------------------------------------===//
DECLARE_DMA_LOAD(3, int8_t);
DECLARE_DMA_LOAD(3, uint8_t);
DECLARE_DMA_LOAD(3, int16_t);
DECLARE_DMA_LOAD(3, uint16_t);
DECLARE_DMA_LOAD(3, int32_t);
DECLARE_DMA_LOAD(3, uint32_t);
DECLARE_DMA_LOAD(3, int64_t);
DECLARE_DMA_LOAD(3, uint64_t);
DECLARE_DMA_LOAD(3, half);
DECLARE_DMA_LOAD(3, float);
DECLARE_DMA_LOAD(3, bfloat16_t);
DECLARE_DMA_LOAD(3, int8_t);
DECLARE_DMA_LOAD(3, uint8_t);
#if BISHENG_TPL_REGBASE
#if defined(BSPUB_DAVINCI_BISHENGIR) && BSPUB_DAVINCI_BISHENGIR
DECLARE_DMA_LOAD_FP8(3, hifloat8_t);
#endif
DECLARE_DMA_LOAD_FP8(3, float8_e4m3_t);
DECLARE_DMA_LOAD_FP8(3, float8_e5m2_t);
#endif
//===-------------------------------------------------------------------===//
// load gm to cbuf, 1 dim
//===-------------------------------------------------------------------===//
DECLARE_DMA_L1_LOAD(1, half);
DECLARE_DMA_L1_LOAD_PREALLOC(1, half);
DECLARE_DMA_L1_LOAD(1, float);
DECLARE_DMA_L1_LOAD_PREALLOC(1, float);
DECLARE_DMA_L1_LOAD(1, bfloat16_t);
DECLARE_DMA_L1_LOAD_PREALLOC(1, bfloat16_t);
DECLARE_DMA_L1_LOAD(1, int32_t);
DECLARE_DMA_L1_LOAD_PREALLOC(1, int32_t);
DECLARE_DMA_L1_LOAD(1, uint32_t);
DECLARE_DMA_L1_LOAD_PREALLOC(1, uint32_t);
DECLARE_DMA_L1_LOAD(1, int16_t);
DECLARE_DMA_L1_LOAD_PREALLOC(1, int16_t);
DECLARE_DMA_L1_LOAD(1, uint16_t);
DECLARE_DMA_L1_LOAD_PREALLOC(1, uint16_t);
DECLARE_DMA_L1_LOAD(1, int8_t);
DECLARE_DMA_L1_LOAD_PREALLOC(1, int8_t);
DECLARE_DMA_L1_LOAD(1, uint8_t);
DECLARE_DMA_L1_LOAD_PREALLOC(1, uint8_t);

//===-------------------------------------------------------------------===//
// load gm to cbuf, 1 dim
//===-------------------------------------------------------------------===//
DECLARE_DMA_L1_LOAD(2, half);
DECLARE_DMA_L1_LOAD_PREALLOC(2, half);
DECLARE_DMA_L1_LOAD(2, float);
DECLARE_DMA_L1_LOAD_PREALLOC(2, float);
DECLARE_DMA_L1_LOAD(2, bfloat16_t);
DECLARE_DMA_L1_LOAD_PREALLOC(2, bfloat16_t);
DECLARE_DMA_L1_LOAD(2, int32_t);
DECLARE_DMA_L1_LOAD_PREALLOC(2, int32_t);
DECLARE_DMA_L1_LOAD(2, uint32_t);
DECLARE_DMA_L1_LOAD_PREALLOC(2, uint32_t);
DECLARE_DMA_L1_LOAD(2, int16_t);
DECLARE_DMA_L1_LOAD_PREALLOC(2, int16_t);
DECLARE_DMA_L1_LOAD(2, uint16_t);
DECLARE_DMA_L1_LOAD_PREALLOC(2, uint16_t);
DECLARE_DMA_L1_LOAD(2, int8_t);
DECLARE_DMA_L1_LOAD_PREALLOC(2, int8_t);
DECLARE_DMA_L1_LOAD(2, uint8_t);
DECLARE_DMA_L1_LOAD_PREALLOC(2, uint8_t);

//===-------------------------------------------------------------------===//
// load gm to cbuf, 1 dim
//===-------------------------------------------------------------------===//
DECLARE_DMA_L1_LOAD(3, half);
DECLARE_DMA_L1_LOAD_PREALLOC(3, half);
DECLARE_DMA_L1_LOAD(3, float);
DECLARE_DMA_L1_LOAD_PREALLOC(3, float);
DECLARE_DMA_L1_LOAD(3, bfloat16_t);
DECLARE_DMA_L1_LOAD_PREALLOC(3, bfloat16_t);
DECLARE_DMA_L1_LOAD(3, int32_t);
DECLARE_DMA_L1_LOAD_PREALLOC(3, int32_t);
DECLARE_DMA_L1_LOAD(3, uint32_t);
DECLARE_DMA_L1_LOAD_PREALLOC(3, uint32_t);
DECLARE_DMA_L1_LOAD(3, int16_t);
DECLARE_DMA_L1_LOAD_PREALLOC(3, int16_t);
DECLARE_DMA_L1_LOAD(3, uint16_t);
DECLARE_DMA_L1_LOAD_PREALLOC(3, uint16_t);
DECLARE_DMA_L1_LOAD(3, int8_t);
DECLARE_DMA_L1_LOAD_PREALLOC(3, int8_t);
DECLARE_DMA_L1_LOAD(3, uint8_t);
DECLARE_DMA_L1_LOAD_PREALLOC(3, uint8_t);

//===-------------------------------------------------------------------===//
// store ub to gm, 1 dim
//===-------------------------------------------------------------------===//
DECLARE_DMA_STORE(1, int8_t);
DECLARE_DMA_STORE(1, uint8_t);
DECLARE_DMA_STORE(1, int16_t);
DECLARE_DMA_STORE(1, uint16_t);
DECLARE_DMA_STORE(1, int32_t);
DECLARE_DMA_STORE(1, uint32_t);
DECLARE_DMA_STORE(1, int64_t);
DECLARE_DMA_STORE(1, uint64_t);
DECLARE_DMA_STORE(1, half);
DECLARE_DMA_STORE(1, float);
DECLARE_DMA_STORE(1, bfloat16_t);
#if BISHENG_TPL_REGBASE
#if defined(BSPUB_DAVINCI_BISHENGIR) && BSPUB_DAVINCI_BISHENGIR
DECLARE_DMA_STORE(1, hifloat8_t);
#endif
DECLARE_DMA_STORE(1, float8_e4m3_t);
DECLARE_DMA_STORE(1, float8_e5m2_t);
#endif

//===-------------------------------------------------------------------===//
// store ub to gm, 2 dim
//===-------------------------------------------------------------------===//
DECLARE_DMA_STORE(2, int8_t);
DECLARE_DMA_STORE(2, uint8_t);
DECLARE_DMA_STORE(2, int16_t);
DECLARE_DMA_STORE(2, uint16_t);
DECLARE_DMA_STORE(2, int32_t);
DECLARE_DMA_STORE(2, uint32_t);
DECLARE_DMA_STORE(2, int64_t);
DECLARE_DMA_STORE(2, uint64_t);
DECLARE_DMA_STORE(2, half);
DECLARE_DMA_STORE(2, float);
DECLARE_DMA_STORE(2, bfloat16_t);
#if BISHENG_TPL_REGBASE
#if defined(BSPUB_DAVINCI_BISHENGIR) && BSPUB_DAVINCI_BISHENGIR
DECLARE_DMA_STORE(2, hifloat8_t);
#endif
DECLARE_DMA_STORE(2, float8_e4m3_t);
DECLARE_DMA_STORE(2, float8_e5m2_t);
#endif
//===-------------------------------------------------------------------===//
// store ub to gm, 3 dim
//===-------------------------------------------------------------------===//
DECLARE_DMA_STORE(3, int8_t);
DECLARE_DMA_STORE(3, uint8_t);
DECLARE_DMA_STORE(3, int16_t);
DECLARE_DMA_STORE(3, uint16_t);
DECLARE_DMA_STORE(3, int32_t);
DECLARE_DMA_STORE(3, uint32_t);
DECLARE_DMA_STORE(3, int64_t);
DECLARE_DMA_STORE(3, uint64_t);
DECLARE_DMA_STORE(3, half);
DECLARE_DMA_STORE(3, float);
DECLARE_DMA_STORE(3, bfloat16_t);
#if BISHENG_TPL_REGBASE
#if defined(BSPUB_DAVINCI_BISHENGIR) && BSPUB_DAVINCI_BISHENGIR
DECLARE_DMA_STORE(3, hifloat8_t);
#endif
DECLARE_DMA_STORE(3, float8_e4m3_t);
DECLARE_DMA_STORE(3, float8_e5m2_t);
#endif
//===-------------------------------------------------------------------===//
// ub to ub, 1 dim
//===-------------------------------------------------------------------===//
DECLARE_DMA_UB_COPY(ubuf, ubuf, 1, bool);
DECLARE_DMA_UB_COPY(ubuf, ubuf, 1, int8_t);
DECLARE_DMA_UB_COPY(ubuf, ubuf, 1, uint8_t);
DECLARE_DMA_UB_COPY(ubuf, ubuf, 1, int16_t);
DECLARE_DMA_UB_COPY(ubuf, ubuf, 1, uint16_t);
DECLARE_DMA_UB_COPY(ubuf, ubuf, 1, int32_t);
DECLARE_DMA_UB_COPY(ubuf, ubuf, 1, uint32_t);
DECLARE_DMA_UB_COPY(ubuf, ubuf, 1, int64_t);
DECLARE_DMA_UB_COPY(ubuf, ubuf, 1, uint64_t);
DECLARE_DMA_UB_COPY(ubuf, ubuf, 1, half);
DECLARE_DMA_UB_COPY(ubuf, ubuf, 1, float);
DECLARE_DMA_UB_COPY(ubuf, ubuf, 1, bfloat16_t);
#if BISHENG_TPL_REGBASE
#if defined(BSPUB_DAVINCI_BISHENGIR) && BSPUB_DAVINCI_BISHENGIR
DECLARE_DMA_UB_COPY(ubuf, ubuf, 1, hifloat8_t);
#endif
DECLARE_DMA_UB_COPY(ubuf, ubuf, 1, float8_e4m3_t);
DECLARE_DMA_UB_COPY(ubuf, ubuf, 1, float8_e5m2_t);
#endif

//===-------------------------------------------------------------------===//
// ub to ub, 2 dim
//===-------------------------------------------------------------------===//
DECLARE_DMA_UB_COPY(ubuf, ubuf, 2, bool);
DECLARE_DMA_UB_COPY(ubuf, ubuf, 2, int8_t);
DECLARE_DMA_UB_COPY(ubuf, ubuf, 2, uint8_t);
DECLARE_DMA_UB_COPY(ubuf, ubuf, 2, int16_t);
DECLARE_DMA_UB_COPY(ubuf, ubuf, 2, uint16_t);
DECLARE_DMA_UB_COPY(ubuf, ubuf, 2, int32_t);
DECLARE_DMA_UB_COPY(ubuf, ubuf, 2, uint32_t);
DECLARE_DMA_UB_COPY(ubuf, ubuf, 2, int64_t);
DECLARE_DMA_UB_COPY(ubuf, ubuf, 2, uint64_t);
DECLARE_DMA_UB_COPY(ubuf, ubuf, 2, half);
DECLARE_DMA_UB_COPY(ubuf, ubuf, 2, float);
DECLARE_DMA_UB_COPY(ubuf, ubuf, 2, bfloat16_t);
#if BISHENG_TPL_REGBASE
#if defined(BSPUB_DAVINCI_BISHENGIR) && BSPUB_DAVINCI_BISHENGIR
DECLARE_DMA_UB_COPY(ubuf, ubuf, 2, hifloat8_t);
#endif
DECLARE_DMA_UB_COPY(ubuf, ubuf, 2, float8_e4m3_t);
DECLARE_DMA_UB_COPY(ubuf, ubuf, 2, float8_e5m2_t);
#endif

//===-------------------------------------------------------------------===//
// ub to ub, 3 dim
//===-------------------------------------------------------------------===//
DECLARE_DMA_UB_COPY(ubuf, ubuf, 3, bool);
DECLARE_DMA_UB_COPY(ubuf, ubuf, 3, int8_t);
DECLARE_DMA_UB_COPY(ubuf, ubuf, 3, uint8_t);
DECLARE_DMA_UB_COPY(ubuf, ubuf, 3, int16_t);
DECLARE_DMA_UB_COPY(ubuf, ubuf, 3, uint16_t);
DECLARE_DMA_UB_COPY(ubuf, ubuf, 3, int32_t);
DECLARE_DMA_UB_COPY(ubuf, ubuf, 3, uint32_t);
DECLARE_DMA_UB_COPY(ubuf, ubuf, 3, int64_t);
DECLARE_DMA_UB_COPY(ubuf, ubuf, 3, uint64_t);
DECLARE_DMA_UB_COPY(ubuf, ubuf, 3, half);
DECLARE_DMA_UB_COPY(ubuf, ubuf, 3, float);
DECLARE_DMA_UB_COPY(ubuf, ubuf, 3, bfloat16_t);
#if BISHENG_TPL_REGBASE
#if defined(BSPUB_DAVINCI_BISHENGIR) && BSPUB_DAVINCI_BISHENGIR
DECLARE_DMA_UB_COPY(ubuf, ubuf, 3, hifloat8_t);
#endif
DECLARE_DMA_UB_COPY(ubuf, ubuf, 3, float8_e4m3_t);
DECLARE_DMA_UB_COPY(ubuf, ubuf, 3, float8_e5m2_t);
#endif

#if BISHENG_TPL_REGBASE
//===-------------------------------------------------------------------===//
// ub to cbuf, 1 dim
//===-------------------------------------------------------------------===//
DECLARE_DMA_UB_COPY(ubuf, cbuf, 1, int8_t);
DECLARE_DMA_UB_COPY(ubuf, cbuf, 1, uint8_t);
DECLARE_DMA_UB_COPY(ubuf, cbuf, 1, int16_t);
DECLARE_DMA_UB_COPY(ubuf, cbuf, 1, uint16_t);
DECLARE_DMA_UB_COPY(ubuf, cbuf, 1, int32_t);
DECLARE_DMA_UB_COPY(ubuf, cbuf, 1, uint32_t);
#if defined(BSPUB_DAVINCI_BISHENGIR) && BSPUB_DAVINCI_BISHENGIR
DECLARE_DMA_UB_COPY(ubuf, cbuf, 1, hifloat8_t);
#endif
DECLARE_DMA_UB_COPY(ubuf, cbuf, 1, float8_e4m3_t);
DECLARE_DMA_UB_COPY(ubuf, cbuf, 1, float8_e5m2_t);
DECLARE_DMA_UB_COPY(ubuf, cbuf, 1, half);
DECLARE_DMA_UB_COPY(ubuf, cbuf, 1, float);
DECLARE_DMA_UB_COPY(ubuf, cbuf, 1, bfloat16_t);

//===-------------------------------------------------------------------===//
// ub to cbuf, 2 dim
//===-------------------------------------------------------------------===//
DECLARE_DMA_UB_COPY(ubuf, cbuf, 2, int8_t);
DECLARE_DMA_UB_COPY(ubuf, cbuf, 2, uint8_t);
DECLARE_DMA_UB_COPY(ubuf, cbuf, 2, int16_t);
DECLARE_DMA_UB_COPY(ubuf, cbuf, 2, uint16_t);
DECLARE_DMA_UB_COPY(ubuf, cbuf, 2, int32_t);
DECLARE_DMA_UB_COPY(ubuf, cbuf, 2, uint32_t);
#if defined(BSPUB_DAVINCI_BISHENGIR) && BSPUB_DAVINCI_BISHENGIR
DECLARE_DMA_UB_COPY(ubuf, cbuf, 2, hifloat8_t);
#endif
DECLARE_DMA_UB_COPY(ubuf, cbuf, 2, float8_e4m3_t);
DECLARE_DMA_UB_COPY(ubuf, cbuf, 2, float8_e5m2_t);
DECLARE_DMA_UB_COPY(ubuf, cbuf, 2, half);
DECLARE_DMA_UB_COPY(ubuf, cbuf, 2, float);
DECLARE_DMA_UB_COPY(ubuf, cbuf, 2, bfloat16_t);

//===-------------------------------------------------------------------===//
// ub to cbuf, 3 dim
//===-------------------------------------------------------------------===//
DECLARE_DMA_UB_COPY(ubuf, cbuf, 3, int8_t);
DECLARE_DMA_UB_COPY(ubuf, cbuf, 3, uint8_t);
DECLARE_DMA_UB_COPY(ubuf, cbuf, 3, int16_t);
DECLARE_DMA_UB_COPY(ubuf, cbuf, 3, uint16_t);
DECLARE_DMA_UB_COPY(ubuf, cbuf, 3, int32_t);
DECLARE_DMA_UB_COPY(ubuf, cbuf, 3, uint32_t);
#if defined(BSPUB_DAVINCI_BISHENGIR) && BSPUB_DAVINCI_BISHENGIR
DECLARE_DMA_UB_COPY(ubuf, cbuf, 3, hifloat8_t);
#endif
DECLARE_DMA_UB_COPY(ubuf, cbuf, 3, float8_e4m3_t);
DECLARE_DMA_UB_COPY(ubuf, cbuf, 3, float8_e5m2_t);
DECLARE_DMA_UB_COPY(ubuf, cbuf, 3, half);
DECLARE_DMA_UB_COPY(ubuf, cbuf, 3, float);
DECLARE_DMA_UB_COPY(ubuf, cbuf, 3, bfloat16_t);
#endif
}

#endif // HIVM_MLIR_TEMPLATE_DMA_UTILS_H
