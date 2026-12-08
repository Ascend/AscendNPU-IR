// REQUIRES: enable-lir-compile
// RUN: sed '/^extern "C" {/,$d' \
// RUN:   %bishengir_src_root/lib/Template/lib/RegBase/Cube/LocalMmadMx.cpp \
// RUN:   > %t.local_mmad_mx.hpp
// RUN: %bisheng_compiler -x cce %s --cce-aicore-only \
// RUN:   --cce-generic-addrspace=off --cce-auto-sync=off \
// RUN:   --cce-aicore-arch=dav-920r1-cube -std=c++17 -O2 -c -emit-llvm \
// RUN:   -include %t.local_mmad_mx.hpp \
// RUN:   -I %bishengir_src_root/lib/Template/lib/RegBase/Cube/include \
// RUN:   -I %bishengir_src_root/lib/Template/include -o %t.920r1.bc
// RUN: llvm-dis %t.920r1.bc -o - | FileCheck %s --check-prefix=CHECK-920R1
// RUN: %bisheng_compiler -x cce %s --cce-aicore-only \
// RUN:   --cce-generic-addrspace=off --cce-auto-sync=off \
// RUN:   --cce-aicore-arch=dav-c310-cube -std=c++17 -O2 -c -emit-llvm \
// RUN:   -include %t.local_mmad_mx.hpp \
// RUN:   -I %bishengir_src_root/lib/Template/lib/RegBase/Cube/include \
// RUN:   -I %bishengir_src_root/lib/Template/include -o %t.c310.bc
// RUN: llvm-dis %t.c310.bc -o - | FileCheck %s --check-prefix=CHECK-C310

// Verify that LocalMmadMx emits the 13-arg mad_mx on dav-920r1-cube (packing
// L0A_MX = L0A / 16 and L0B_MX = L0B / 16 into Xn[63:32]/Xm[63:32], i.e.
// multiplying the L0 ping-pong byte offset by (1 << 28) + 1 = 268435457) while
// dav-c310-cube keeps the 10-arg A5 overload (bias-only packing on Xd).

// CHECK-920R1-LABEL: define {{.*}} @l1_mx_typed_bias(
// CHECK-920R1: shl nuw i64 {{.*}}, 32
// CHECK-920R1: [[P:%[^ ]+]] = mul nuw nsw i64 {{.*}}, 268435457
// CHECK-920R1: [[A:%[^ ]+]] = inttoptr i64 [[P]] to ptr addrspace(3)
// CHECK-920R1: [[B:%[^ ]+]] = inttoptr i64 [[P]] to ptr addrspace(4)
// CHECK-920R1: @llvm.hivm.MMAD.MX.e4m3e4m3(ptr addrspace(5) {{[^,]+}},
// CHECK-920R1-SAME: ptr addrspace(3) [[A]], ptr addrspace(4) [[B]], i64
//
// CHECK-C310-LABEL: define {{.*}} @l1_mx_typed_bias(
// CHECK-C310: shl nuw i64 {{.*}}, 32
// CHECK-C310-NOT: 268435457
// CHECK-C310: call void @llvm.hivm.MMAD.MX.e4m3e4m3(
extern "C" __aicore__ void
l1_mx_typed_bias(__cc__ float *l0C, __cbuf__ float8_e4m3_t *l1A,
                 __cbuf__ float8_e4m3_t *l1B, __cbuf__ ElementMxScaleA *scaleA,
                 __cbuf__ ElementMxScaleB *scaleB, __cbuf__ float *bias,
                 memref_t<int32_t, 0> *pingPongSignal) {
  Catlass::Gemm::L1MxMmad<float8_e4m3_t, float8_e4m3_t, float, float, false,
                          false, false>(
      l0C, l1A, l1B, scaleA, scaleB, bias, 16, 64, 16, 16, 64, 16,
      pingPongSignal, -1, -1, -1, -1, -1, -1, -1, -1, true, true, false, true);
}

// CHECK-920R1-LABEL: define {{.*}} @l1_mx_format_bias(
// CHECK-920R1: shl nuw i64 {{.*}}, 32
// CHECK-920R1: [[P:%[^ ]+]] = mul nuw nsw i64 {{.*}}, 268435457
// CHECK-920R1: [[A:%[^ ]+]] = inttoptr i64 [[P]] to ptr addrspace(3)
// CHECK-920R1: [[B:%[^ ]+]] = inttoptr i64 [[P]] to ptr addrspace(4)
// CHECK-920R1: @llvm.hivm.MMAD.MX.e4m3e4m3(ptr addrspace(5) {{[^,]+}},
// CHECK-920R1-SAME: ptr addrspace(3) [[A]], ptr addrspace(4) [[B]], i64
//
// CHECK-C310-LABEL: define {{.*}} @l1_mx_format_bias(
// CHECK-C310: shl nuw i64 {{.*}}, 32
// CHECK-C310-NOT: 268435457
// CHECK-C310: call void @llvm.hivm.MMAD.MX.e4m3e4m3(
extern "C" __aicore__ void
l1_mx_format_bias(__cc__ float *l0C, __cbuf__ int8_t *l1A, __cbuf__ int8_t *l1B,
                  __cbuf__ ElementMxScaleA *scaleA,
                  __cbuf__ ElementMxScaleB *scaleB, __cbuf__ float *bias,
                  memref_t<int32_t, 0> *pingPongSignal) {
  Catlass::Gemm::L1MxMmad<int8_t, int8_t, float, float, false, false, false>(
      l0C, l1A, l1B, scaleA, scaleB, bias, 16, 64, 16, 16, 64, 16,
      pingPongSignal, -1, -1, -1, -1, -1, -1, -1, -1, true, true, false,
      Catlass::Gemm::HIVMMatmulDataformat::FP8E4M3_T,
      Catlass::Gemm::HIVMMatmulDataformat::FP8E4M3_T, true);
}
