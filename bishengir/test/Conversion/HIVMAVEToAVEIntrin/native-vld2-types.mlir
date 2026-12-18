// RUN: bishengir-opt %s --convert-func-to-llvm --convert-hivmave-to-ave-intrin --reconcile-unrealized-casts --split-input-file | FileCheck %s
// Hardware returns two f32 bit containers; logical integer/16-bit registers
// require bitcasts, rather than changing the intrinsic's fixed ABI.

// CHECK-LABEL: llvm.func @load_f32(
// CHECK: "hivm_regbaseintrins.intr.hivm.vldsx2.v64f32"{{.*}} -> !llvm.struct<(vector<64xf32>, vector<64xf32>)>
func.func @load_f32(%buf: memref<128xf32, 6>, %offset: index) -> (vector<64xf32>, vector<64xf32>) attributes {hivm.vector_function} {
  %a, %b = ave.hir.vload <DINTLV_B32> %buf[%offset] : memref<128xf32, 6> into vector<64xf32>, vector<64xf32>
  return %a, %b : vector<64xf32>, vector<64xf32>
}
// -----

// CHECK-LABEL: llvm.func @load_i32(
// CHECK: "hivm_regbaseintrins.intr.hivm.vldsx2.v64f32"{{.*}} -> !llvm.struct<(vector<64xf32>, vector<64xf32>)>
// CHECK-COUNT-2: llvm.bitcast {{%.*}} : vector<64xf32> to vector<64xi32>
func.func @load_i32(%buf: memref<128xi32, 6>, %offset: index) -> (vector<64xi32>, vector<64xi32>) attributes {hivm.vector_function} {
  %a, %b = ave.hir.vload <DINTLV_B32> %buf[%offset] : memref<128xi32, 6> into vector<64xi32>, vector<64xi32>
  return %a, %b : vector<64xi32>, vector<64xi32>
}
// -----

// CHECK-LABEL: llvm.func @load_f16(
// CHECK: "hivm_regbaseintrins.intr.hivm.vldsx2.v64f32"{{.*}} -> !llvm.struct<(vector<64xf32>, vector<64xf32>)>
// CHECK-COUNT-2: llvm.bitcast {{%.*}} : vector<64xf32> to vector<128xf16>
func.func @load_f16(%buf: memref<256xf16, 6>, %offset: index) -> (vector<128xf16>, vector<128xf16>) attributes {hivm.vector_function} {
  %a, %b = ave.hir.vload <DINTLV_B16> %buf[%offset] : memref<256xf16, 6> into vector<128xf16>, vector<128xf16>
  return %a, %b : vector<128xf16>, vector<128xf16>
}
// -----

// CHECK-LABEL: llvm.func @load_bf16(
// CHECK: "hivm_regbaseintrins.intr.hivm.vldsx2.v64f32"{{.*}} -> !llvm.struct<(vector<64xf32>, vector<64xf32>)>
// CHECK-COUNT-2: llvm.bitcast {{%.*}} : vector<64xf32> to vector<128xbf16>
func.func @load_bf16(%buf: memref<256xbf16, 6>, %offset: index) -> (vector<128xbf16>, vector<128xbf16>) attributes {hivm.vector_function} {
  %a, %b = ave.hir.vload <DINTLV_B16> %buf[%offset] : memref<256xbf16, 6> into vector<128xbf16>, vector<128xbf16>
  return %a, %b : vector<128xbf16>, vector<128xbf16>
}
// -----

// CHECK-LABEL: llvm.func @load_i16(
// CHECK: "hivm_regbaseintrins.intr.hivm.vldsx2.v64f32"{{.*}} -> !llvm.struct<(vector<64xf32>, vector<64xf32>)>
// CHECK-COUNT-2: llvm.bitcast {{%.*}} : vector<64xf32> to vector<128xi16>
func.func @load_i16(%buf: memref<256xi16, 6>, %offset: index) -> (vector<128xi16>, vector<128xi16>) attributes {hivm.vector_function} {
  %a, %b = ave.hir.vload <DINTLV_B16> %buf[%offset] : memref<256xi16, 6> into vector<128xi16>, vector<128xi16>
  return %a, %b : vector<128xi16>, vector<128xi16>
}
// -----

// CHECK-LABEL: llvm.func @load_unaligned_b16(
// CHECK: intr.hivm.vldas
// CHECK: intr.hivm.vldus.post
// CHECK: llvm.getelementptr {{.*}}[1]{{.*}}vector<128xi16>
// CHECK: intr.hivm.vldas
// CHECK: intr.hivm.vldus.post
// CHECK: intr.hivm.vdintlv
func.func @load_unaligned_b16(%buf: memref<512xi16, 6>, %offset: index) -> (vector<128xi16>, vector<128xi16>) attributes {hivm.vector_function} {
  %a, %b = ave.hir.vload <DINTLV_B16> %buf[%offset] {ave.unaligned_ub_access = #ave.unaligned_ub_access} : memref<512xi16, 6> into vector<128xi16>, vector<128xi16>
  return %a, %b : vector<128xi16>, vector<128xi16>
}
