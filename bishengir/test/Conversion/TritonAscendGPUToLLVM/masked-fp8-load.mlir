// RUN: bishengir-opt --allocate-ascend-shared-memory --convert-triton-ascend-gpu-to-llvm %s | FileCheck %s

#blocked = #ttg.blocked<{sizePerThread = [4], threadsPerWarp = [32], warpsPerCTA = [2], order = [0]}>
#dst = #ttg.linear<{register = [[1], [2]], lane = [[4], [8], [16], [32], [128]], warp = [[64]], block = []}>
module attributes {"ttg.simt-optimization-mode" = 900101 : i32,
                   "ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 2 : i32,
                   "ttg.threads-per-warp" = 32 : i32, ttg.shared = 0 : i32} {
  // CHECK-LABEL: @masked_fp8_zero
  // CHECK: ascend_dpx.load {{.*}} -> vector<4xi8>
  // CHECK: llvm.bitcast {{.*}} : i8 to f8E4M3FN
  // CHECK: llvm.bitcast {{.*}} : f8E4M3FN to i8
  // CHECK: llvm.insertelement {{.*}} : vector<4xi8>
  // CHECK: ascend_dpx.store {{.*}} : <3>, vector<4xi8>
  tt.func @masked_fp8_zero(%ptr: !tt.ptr<f8E4M3FN> {tt.divisibility = 16 : i32},
                           %active: i1, %out: !tt.ptr<f8E4M3FN> {tt.divisibility = 16 : i32}) {
    %lanes = tt.make_range {start = 0 : i32, end = 256 : i32} : tensor<256xi32, #blocked>
    %base = tt.splat %ptr : !tt.ptr<f8E4M3FN> -> tensor<256x!tt.ptr<f8E4M3FN>, #blocked>
    %ptrs = tt.addptr %base, %lanes : tensor<256x!tt.ptr<f8E4M3FN>, #blocked>, tensor<256xi32, #blocked>
    %mask = tt.splat %active : i1 -> tensor<256xi1, #blocked>
    %zero = arith.constant dense<0.0> : tensor<256xf8E4M3FN, #blocked>
    %values = tt.load %ptrs, %mask, %zero : tensor<256x!tt.ptr<f8E4M3FN>, #blocked>
    %converted = ttg.convert_layout %values : tensor<256xf8E4M3FN, #blocked> -> tensor<256xf8E4M3FN, #dst>
    %out_lanes = tt.make_range {start = 0 : i32, end = 256 : i32} : tensor<256xi32, #dst>
    %dst = tt.splat %out : !tt.ptr<f8E4M3FN> -> tensor<256x!tt.ptr<f8E4M3FN>, #dst>
    %out_ptrs = tt.addptr %dst, %out_lanes : tensor<256x!tt.ptr<f8E4M3FN>, #dst>, tensor<256xi32, #dst>
    tt.store %out_ptrs, %converted : tensor<256x!tt.ptr<f8E4M3FN>, #dst>
    tt.return
  }

  // CHECK-LABEL: @masked_fp8_dynamic
  // CHECK: llvm.bitcast {{.*}} : f8E5M2 to i8
  // CHECK: ascend_dpx.load {{.*}} -> vector<1xi8>
  // CHECK: llvm.bitcast {{.*}} : vector<1xi8> to f8E5M2
  tt.func @masked_fp8_dynamic(%ptr: !tt.ptr<f8E5M2>, %active: i1,
                              %other: f8E5M2, %out: !tt.ptr<f8E5M2>) {
    %value = tt.load %ptr, %active, %other : !tt.ptr<f8E5M2>
    tt.store %out, %value : !tt.ptr<f8E5M2>
    tt.return
  }
}
