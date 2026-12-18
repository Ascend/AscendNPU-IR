/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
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

#include "Synchronization/SyncUtils.h"

namespace {
#ifndef ENABLE_CPU_TRACE_INTRINSIC
// Delay between unsuccessful GM probes, as in the reference MoE polling loop.
constexpr int kPollBackoffNops = 24;

__aicore__ __attribute__((always_inline)) __gm__ int32_t *
pbarrierSlot(memref_t<__gm__ int32_t, 1> *barriers, int64_t index) {
  return barriers->aligned + barriers->offset + index * barriers->strides[0];
}

__aicore__ __attribute__((always_inline)) int32_t
pbarrierLoadCount(__gm__ int32_t *slot) {
  return static_cast<int32_t>(
      ld_dev(reinterpret_cast<__gm__ uint32_t *>(slot), 0));
}

__aicore__ __attribute__((always_inline)) void
pbarrierAcquire(__gm__ int32_t *slot) {
  // A successful wait acquires payload at addresses unknown to the barrier.
  INTRINSIC(dcci, slot, cache_line_t::ENTIRE_DATA_CACHE);
  INTRINSIC(dsb, DSB_DDR);
}
#endif

__aicore__ __attribute__((always_inline)) void
pbarrier_arrive(memref_t<__gm__ int32_t, 1> *barriers, int64_t index) {
#ifndef ENABLE_CPU_TRACE_INTRINSIC
  // Complete GM-writing pipes before the scalar stream signals the consumer.
  set_flag(PIPE_MTE3, PIPE_S, LIB_EVENT_ID0);
  wait_flag(PIPE_MTE3, PIPE_S, LIB_EVENT_ID0);
#if defined(__DAV_CUBE__)
  // Cube can also publish L0C results to GM through FIX.
  set_flag(PIPE_FIX, PIPE_S, LIB_EVENT_ID0);
  wait_flag(PIPE_FIX, PIPE_S, LIB_EVENT_ID0);
#endif
  INTRINSIC(dsb, DSB_DDR);
  (void)atomicAdd(pbarrierSlot(barriers, index), static_cast<int32_t>(1));
  // A subsequent try_wait on this core must observe its own arrival.
  INTRINSIC(dsb, DSB_DDR);
#endif
}

__aicore__ __attribute__((always_inline)) void
pbarrier_wait(memref_t<__gm__ int32_t, 1> *barriers, int64_t index,
              int32_t threshold) {
#ifndef ENABLE_CPU_TRACE_INTRINSIC
  auto *slot = pbarrierSlot(barriers, index);
  while (pbarrierLoadCount(slot) < threshold) {
    for (int i = 0; i < kPollBackoffNops; ++i)
      asm volatile("nop");
  }
  pbarrierAcquire(slot);
#endif
}

__aicore__ __attribute__((always_inline)) bool
pbarrier_try_wait(memref_t<__gm__ int32_t, 1> *barriers, int64_t index,
                  int32_t threshold) {
#ifdef ENABLE_CPU_TRACE_INTRINSIC
  return false;
#else
  auto *slot = pbarrierSlot(barriers, index);
  bool ready = pbarrierLoadCount(slot) >= threshold;
  if (ready)
    pbarrierAcquire(slot);
  return ready;
#endif
}
} // namespace

extern "C" {
REGISTE_PBARRIER_ARRIVE();
REGISTE_PBARRIER_WAIT();
REGISTE_PBARRIER_TRY_WAIT();
}
