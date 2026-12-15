// REQUIRES: enable-lir-compile
// RUN: split-file %s %t
// RUN: %bisheng_compiler -x cce %t/probe.cpp --cce-aicore-only --cce-generic-addrspace=off --cce-auto-sync=off --cce-aicore-arch=dav-c310-vec -std=c++17 -O2 -c -I %bishengir_src_root -I %bishengir_src_root/lib/Template/lib/RegBase/Vector/include -I %bishengir_src_root/lib/Template/include -o %t/probe.o
// RUN: llvm-nm %t/probe.o | FileCheck %s
// RUN: %bisheng_compiler -x cce -DPLANE_PITCH=20 %t/probe.cpp --cce-aicore-only --cce-generic-addrspace=off --cce-auto-sync=off --cce-aicore-arch=dav-c310-vec -std=c++17 -O2 -c -I %bishengir_src_root -I %bishengir_src_root/lib/Template/lib/RegBase/Vector/include -I %bishengir_src_root/lib/Template/include -o %t/tight.o
// RUN: llvm-nm %t/tight.o | FileCheck %s
// RUN: %bisheng_compiler -x cce -DSYMMETRIC_PAD %t/probe.cpp --cce-aicore-only --cce-generic-addrspace=off --cce-auto-sync=off --cce-aicore-arch=dav-c310-vec -std=c++17 -O2 -c -I %bishengir_src_root -I %bishengir_src_root/lib/Template/lib/RegBase/Vector/include -I %bishengir_src_root/lib/Template/include -o %t/symmetric.o
// RUN: llvm-nm %t/symmetric.o | FileCheck %s --check-prefix=SKIP --implicit-check-not=apply_padding_b64
// SKIP: T probe_tail

// The compiler outlines the tail repair into a vector function. Host llvm-dis
// cannot reliably read this device bitcode, and vendor llvm-link may lack -S.
// CHECK: t {{.*}}apply_padding_b64{{.*}}.vector.thread

//--- probe.cpp
#include "RegBase/DMAUtils.h"
#undef REGISTE_DMA_SPAN_LOAD
#undef REGISTE_DMA_LOAD
#undef REGISTE_DMA_LOAD_FP8
#undef REGISTE_DMA_STORE
#undef REGISTE_DMA_UB_COPY
#define REGISTE_DMA_SPAN_LOAD(dim, type)
#define REGISTE_DMA_LOAD(dim, type)
#define REGISTE_DMA_LOAD_FP8(dim, type)
#define REGISTE_DMA_STORE(dim, type)
#define REGISTE_DMA_UB_COPY(src_scope, dst_scope, dim, type)
#include "lib/Template/lib/RegBase/Vector/Copy3D.cpp"

extern "C" __aiv__ void probe_tail(__gm__ int64_t *src, __ubuf__ int64_t *dst,
                                   bool allOnes) {
  memref_t<__gm__ int64_t, 3> from{src, src, 0, {2, 3, 3}, {9, 3, 1}};
#ifndef PLANE_PITCH
#define PLANE_PITCH 32
#endif
  memref_t<__ubuf__ int64_t, 3> to{dst, dst, 0, {2, 3, 3}, {PLANE_PITCH, 8, 1}};
#ifdef SYMMETRIC_PAD
  const int64_t pad = allOnes ? -1 : 0;
#else
  const int64_t pad = 1;
#endif
  load_gm_to_ubuf_3d_core<int64_t>(&from, &to, PadMode::Value, pad, 0,
                                   EvictionPolicy::EvictFirst);
}
