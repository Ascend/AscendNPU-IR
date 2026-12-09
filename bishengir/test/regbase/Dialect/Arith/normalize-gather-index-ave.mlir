// RUN: bishengir-opt -normalize-arith -convert-vector-to-hivmave \
// RUN:   -convert-arith-to-hivmave %s -split-input-file | FileCheck %s

// The unit test in NormalizeArith.mlir stops after -normalize-arith, which
// only proves the rewrite happened. These cases run the AVE conversion that
// used to reject the original IR, so an index vector that survives the
// rewrite is caught here instead of at "illegal arith.constant".

// -----

// CHECK-LABEL: gather_index_constant_f32
// f32 elements take a 32-bit offset; the constant is rebuilt as i32 and the
// gather lowers instead of failing.
// CHECK: ave.hir.vgather {{.*}} vector<8xi32>, vector<8xi1> into vector<8xf32>
func.func @gather_index_constant_f32(%src: memref<64xf32, #hivm.address_space<ub>>, %dst: memref<8xf32, #hivm.address_space<ub>>) attributes {hivm.vector_function} {
  %zero = arith.constant dense<0.0> : vector<8xf32>
  %idx = arith.constant dense<[0, 7, 14, 21, 28, 35, 42, 49]> : vector<8xindex>
  %c0 = arith.constant 0 : index
  %mask = vector.constant_mask [8] : vector<8xi1>
  %0 = vector.gather %src[%c0] [%idx], %mask, %zero : memref<64xf32, #hivm.address_space<ub>>, vector<8xindex>, vector<8xi1>, vector<8xf32> into vector<8xf32>
  vector.transfer_write %0, %dst[%c0], %mask {in_bounds = [true]} : vector<8xf32>, memref<8xf32, #hivm.address_space<ub>>
  return
}

// -----

// CHECK-LABEL: gather_index_constant_f16
// f16 elements take a 16-bit offset (__VF_VGATHER2(half, f16, u16, f16, v128)).
// CHECK: ave.hir.vgather {{.*}} vector<8xi16>, vector<8xi1> into vector<8xf16>
func.func @gather_index_constant_f16(%src: memref<64xf16, #hivm.address_space<ub>>, %dst: memref<8xf16, #hivm.address_space<ub>>) attributes {hivm.vector_function} {
  %zero = arith.constant dense<0.0> : vector<8xf16>
  %idx = arith.constant dense<[0, 1, 2, 3, 4, 5, 6, 7]> : vector<8xindex>
  %c0 = arith.constant 0 : index
  %mask = vector.constant_mask [8] : vector<8xi1>
  %0 = vector.gather %src[%c0] [%idx], %mask, %zero : memref<64xf16, #hivm.address_space<ub>>, vector<8xindex>, vector<8xi1>, vector<8xf16> into vector<8xf16>
  vector.transfer_write %0, %dst[%c0], %mask {in_bounds = [true]} : vector<8xf16>, memref<8xf16, #hivm.address_space<ub>>
  return
}

// -----

// CHECK-LABEL: gather_index_step_f32
// A materialized vector.step index lowers just like an explicit constant.
// CHECK: ave.hir.vgather {{.*}} vector<64xi32>, vector<64xi1> into vector<64xf32>
func.func @gather_index_step_f32(%src: memref<64xf32, #hivm.address_space<ub>>, %dst: memref<64xf32, #hivm.address_space<ub>>) attributes {hivm.vector_function} {
  %zero = arith.constant dense<0.0> : vector<64xf32>
  %c0 = arith.constant 0 : index
  %mask = vector.constant_mask [64] : vector<64xi1>
  %step = vector.step : vector<64xindex>
  %0 = vector.gather %src[%c0] [%step], %mask, %zero : memref<64xf32, #hivm.address_space<ub>>, vector<64xindex>, vector<64xi1>, vector<64xf32> into vector<64xf32>
  vector.transfer_write %0, %dst[%c0], %mask {in_bounds = [true]} : vector<64xf32>, memref<64xf32, #hivm.address_space<ub>>
  return
}

// -----

// CHECK-LABEL: gather_index_broadcast_f32
// A scalar index broadcast lowers to ave.hir.broadcast plus the gather.
// CHECK: index_cast {{.*}} : index to i32
// CHECK: ave.hir.scalar_broadcast {{.*}} i32 -> vector<64xi32>
// CHECK: ave.hir.vgather {{.*}} vector<64xi32>, vector<64xi1> into vector<64xf32>
func.func @gather_index_broadcast_f32(%src: memref<64xf32, #hivm.address_space<ub>>, %dst: memref<64xf32, #hivm.address_space<ub>>, %i: index) attributes {hivm.vector_function} {
  %zero = arith.constant dense<0.0> : vector<64xf32>
  %c0 = arith.constant 0 : index
  %mask = vector.constant_mask [64] : vector<64xi1>
  %bc = vector.broadcast %i : index to vector<64xindex>
  %0 = vector.gather %src[%c0] [%bc], %mask, %zero : memref<64xf32, #hivm.address_space<ub>>, vector<64xindex>, vector<64xi1>, vector<64xf32> into vector<64xf32>
  vector.transfer_write %0, %dst[%c0], %mask {in_bounds = [true]} : vector<64xf32>, memref<64xf32, #hivm.address_space<ub>>
  return
}
