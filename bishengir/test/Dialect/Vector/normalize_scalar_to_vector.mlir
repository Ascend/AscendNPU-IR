// RUN: bishengir-opt %s -normalize-vector | FileCheck %s

func.func @test_scalar_to_vector(%arg3: f32, %arg4: f32, %arg5: f32, %arg14: memref<64xf32, #hivm.address_space<ub>>) attributes {hivm.func_core_type = #hivm.func_core_type<AIV>, hivm.vector_function, no_inline} {
  %c0 = arith.constant 0 : index
  // CHECK: vector.broadcast {{.*}} f32 to vector<64xf32>
  // CHECK: math.absf {{.*}} vector<64xf32>
  // CHECK: vector.broadcast {{.*}} vector<64xf32>
  // CHECK: mathExt.divfhp {{.*}} vector<64xf32>
  // CHECK: math.round {{.*}} vector<64xf32>
  %1 = math.absf %arg3 : f32
  %2 = mathExt.divfhp %1, %arg4 : f32
  %3 = math.round %2 {enable_saturate = false, round_mode = #hfusion.round_mode<trunc>, unsigned_mode = #hfusion.unsigned_mode<si2si>} : f32
  %4 = arith.mulf %3, %arg4 : f32
  %5 = arith.subf %1, %4 : f32
  %6 = arith.mulf %5, %arg5 : f32
  %7 = vector.broadcast %6 : f32 to vector<64xf32>
  vector.transfer_write %7, %arg14[%c0] {in_bounds = [true]} : vector<64xf32>, memref<64xf32, #hivm.address_space<ub>>
  return
}

// -----
func.func @test_sqrtfhp_scalar_to_vector(%arg0: f32, %arg1: memref<64xf32, #hivm.address_space<ub>>) attributes {hivm.func_core_type = #hivm.func_core_type<AIV>, hivm.vector_function, no_inline} {
  %c0 = arith.constant 0 : index
  // CHECK-LABEL: @test_sqrtfhp_scalar_to_vector
  // CHECK: vector.broadcast %arg0 : f32 to vector<64xf32>
  // CHECK: mathExt.sqrtfhp {{.*}} : vector<64xf32>
  // CHECK-NOT: mathExt.sqrtfhp {{.*}} : f32
  %0 = mathExt.sqrtfhp %arg0 : f32
  %1 = vector.broadcast %0 : f32 to vector<64xf32>
  vector.transfer_write %1, %arg1[%c0] {in_bounds = [true]} : vector<64xf32>, memref<64xf32, #hivm.address_space<ub>>
  return
}

// -----
func.func @test_unary_followed_by_broadcast(%arg0: f32, %arg1: memref<64xf32, #hivm.address_space<ub>>) attributes {hivm.func_core_type = #hivm.func_core_type<AIV>, hivm.vector_function, no_inline} {
  %c0 = arith.constant 0 : index
  // CHECK-LABEL: @test_unary_followed_by_broadcast
  // CHECK: vector.broadcast %arg0 : f32 to vector<64xf32>
  // CHECK: math.absf {{.*}} : vector<64xf32>
  // CHECK-NOT: unrealized_conversion_cast
  // CHECK-NOT: vector.broadcast {{.*}} vector<64xf32>
  %0 = math.absf %arg0 : f32
  %1 = vector.broadcast %0 : f32 to vector<64xf32>
  vector.transfer_write %1, %arg1[%c0] {in_bounds = [true]} : vector<64xf32>, memref<64xf32, #hivm.address_space<ub>>
  return
}

// -----
func.func @test_multiple_broadcast_users(%arg0: f32, %arg1: memref<64xf32, #hivm.address_space<ub>>, %arg2: memref<64xf32, #hivm.address_space<ub>>) attributes {hivm.func_core_type = #hivm.func_core_type<AIV>, hivm.vector_function, no_inline} {
  %c0 = arith.constant 0 : index
  // CHECK-LABEL: @test_multiple_broadcast_users
  // CHECK: vector.broadcast %arg0 : f32 to vector<64xf32>
  // CHECK: math.log {{.*}} : vector<64xf32>
  // CHECK-NOT: unrealized_conversion_cast
  // CHECK-NOT: vector.broadcast {{.*}} vector<64xf32>
  %0 = math.log %arg0 : f32
  %1 = vector.broadcast %0 : f32 to vector<64xf32>
  %2 = vector.broadcast %0 : f32 to vector<64xf32>
  vector.transfer_write %1, %arg1[%c0] {in_bounds = [true]} : vector<64xf32>, memref<64xf32, #hivm.address_space<ub>>
  vector.transfer_write %2, %arg2[%c0] {in_bounds = [true]} : vector<64xf32>, memref<64xf32, #hivm.address_space<ub>>
  return
}

// -----
func.func @test_round_with_attributes(%arg0: f32, %arg1: memref<64xf32, #hivm.address_space<ub>>) attributes {hivm.func_core_type = #hivm.func_core_type<AIV>, hivm.vector_function, no_inline} {
  %c0 = arith.constant 0 : index
  // CHECK-LABEL: @test_round_with_attributes
  // CHECK: vector.broadcast %arg0 : f32 to vector<64xf32>
  // CHECK: math.round {{.*}} {enable_saturate = false, round_mode = #hfusion.round_mode<trunc>, unsigned_mode = #hfusion.unsigned_mode<si2si>} : vector<64xf32>
  %0 = math.round %arg0 {enable_saturate = false, round_mode = #hfusion.round_mode<trunc>, unsigned_mode = #hfusion.unsigned_mode<si2si>} : f32
  %1 = vector.broadcast %0 : f32 to vector<64xf32>
  vector.transfer_write %1, %arg1[%c0] {in_bounds = [true]} : vector<64xf32>, memref<64xf32, #hivm.address_space<ub>>
  return
}

// -----
func.func @test_fma_scalar_to_vector(%arg0: f32, %arg1: f32, %arg2: f32, %arg14: memref<64xf32, #hivm.address_space<ub>>) attributes {hivm.func_core_type = #hivm.func_core_type<AIV>, hivm.vector_function, no_inline} {
  %c0 = arith.constant 0 : index
  // CHECK: vector.broadcast {{.*}} f32 to vector<64xf32>
  // CHECK: math.absf {{.*}} : vector<64xf32>
  // CHECK: vector.broadcast {{.*}} f32 to vector<64xf32>
  // CHECK: vector.broadcast {{.*}} f32 to vector<64xf32>
  // CHECK: math.fma {{.*}} {{.*}} {{.*}} : vector<64xf32>
  %0 = math.absf %arg1 : f32
  %1 = math.fma %arg0, %0, %arg2 : f32
  %2 = vector.broadcast %1 : f32 to vector<64xf32>
  vector.transfer_write %2, %arg14[%c0] {in_bounds = [true]} : vector<64xf32>, memref<64xf32, #hivm.address_space<ub>>
  return
}

// -----

// Scalar bit-twiddling chain (Triton absf lowering) ending in a
// `vector.broadcast` sink. The chain must be vectorized as a whole so the
// scalar `arith.bitcast f32 <-> i32` does not survive to LLVM lowering
// (the AIC vec backend cannot select `i32 = bitcast f32`).
// CHECK-LABEL: @test_scalar_bitcast_chain_broadcast
// CHECK: vector.broadcast %arg0 : f32 to vector<64xf32>
// CHECK: arith.bitcast {{.*}} : vector<64xf32> to vector<64xi32>
// CHECK: arith.andi {{.*}} : vector<64xi32>
// CHECK: arith.addi {{.*}} : vector<64xi32>
// CHECK: arith.bitcast {{.*}} : vector<64xi32> to vector<64xf32>
// CHECK: math.absf {{.*}} : vector<64xf32>
// CHECK: arith.bitcast {{.*}} : vector<64xf32> to vector<64xi32>
// CHECK: arith.minsi {{.*}} : vector<64xi32>
// CHECK-NOT: arith.bitcast {{.*}} f32 to i32
// CHECK-NOT: arith.bitcast {{.*}} i32 to f32
func.func @test_scalar_bitcast_chain_broadcast(%arg0: f32, %arg1: i32, %arg2: i32, %arg3: i32, %arg4: memref<64xi32, #hivm.address_space<ub>>) attributes {hivm.func_core_type = #hivm.func_core_type<AIV>, hivm.vector_function, no_inline} {
  %c0 = arith.constant 0 : index
  %0 = arith.bitcast %arg0 : f32 to i32
  %1 = arith.andi %0, %arg1 : i32
  %2 = arith.addi %1, %arg2 : i32
  %3 = arith.bitcast %2 : i32 to f32
  %4 = math.absf %3 : f32
  %5 = arith.bitcast %4 : f32 to i32
  %6 = arith.minsi %5, %arg3 : i32
  %7 = vector.broadcast %6 : i32 to vector<64xi32>
  vector.transfer_write %7, %arg4[%c0] {in_bounds = [true]} : vector<64xi32>, memref<64xi32, #hivm.address_space<ub>>
  return
}

// -----

// Triton absf lowering variant where the bit-twiddling chain feeds a
// `vector.broadcast` through an `arith.select` (instead of the broadcast
// directly sinking the bitcast). Without extending the chain pattern to
// select/cmpi, the scalar `arith.bitcast f32 -> i32` survives to LLVM
// lowering and the AIC vec backend cannot select it.
// CHECK-LABEL: @test_scalar_bitcast_chain_via_select
// CHECK: vector.broadcast %arg0 : f32 to vector<64xf32>
// CHECK: arith.bitcast {{.*}} : vector<64xf32> to vector<64xi32>
// CHECK: arith.andi {{.*}} : vector<64xi32>
// CHECK: arith.addi {{.*}} : vector<64xi32>
// CHECK: arith.minsi {{.*}} : vector<64xi32>
// CHECK: arith.maxsi {{.*}} : vector<64xi32>
// CHECK: arith.cmpi {{.*}} : vector<64xi32>
// CHECK: arith.select {{.*}} : vector<64xi1>, vector<64xf32>
// CHECK-NOT: arith.bitcast {{.*}} f32 to i32
// CHECK-NOT: arith.bitcast {{.*}} i32 to f32
func.func @test_scalar_bitcast_chain_via_select(%arg0: f32, %arg1: i32, %arg2: i32, %arg3: i32, %arg4: i32, %arg5: f32, %arg6: memref<64xf32, #hivm.address_space<ub>>) attributes {hivm.func_core_type = #hivm.func_core_type<AIV>, hivm.vector_function, no_inline} {
  %c0 = arith.constant 0 : index
  %0 = arith.bitcast %arg0 : f32 to i32
  %1 = arith.andi %0, %arg1 : i32
  %2 = arith.addi %1, %arg2 : i32
  %3 = arith.minsi %2, %arg3 : i32
  %4 = arith.maxsi %3, %arg4 : i32
  %5 = arith.cmpi ne, %4, %arg4 : i32
  %6 = arith.select %5, %arg5, %arg0 : f32
  %7 = vector.broadcast %6 : f32 to vector<64xf32>
  vector.transfer_write %7, %arg6[%c0] {in_bounds = [true]} : vector<64xf32>, memref<64xf32, #hivm.address_space<ub>>
  return
}

// -----
// Constant side operands of a scalar chain must be broadcast, not left as
// unrealized_conversion_cast (which cannot be lowered to LLVM).
func.func @test_scalar_chain_with_constants(%arg0: f32, %arg1: memref<64xf32, #hivm.address_space<ub>>) attributes {hivm.func_core_type = #hivm.func_core_type<AIV>, hivm.vector_function, no_inline} {
  %c0 = arith.constant 0 : index
  %cst = arith.constant 0xFF800000 : f32
  %c_mask = arith.constant 2147483647 : i32
  %c_off = arith.constant -2139095040 : i32
  %c1 = arith.constant 1 : i32
  %c0_i32 = arith.constant 0 : i32
  // CHECK-LABEL: @test_scalar_chain_with_constants
  // CHECK-NOT: unrealized_conversion_cast
  // CHECK: arith.select {{.*}} : vector<64xi1>, vector<64xf32>
  %0 = arith.bitcast %arg0 : f32 to i32
  %1 = arith.andi %0, %c_mask : i32
  %2 = arith.addi %1, %c_off : i32
  %3 = arith.minsi %2, %c1 : i32
  %4 = arith.maxsi %3, %c0_i32 : i32
  %5 = arith.cmpi ne, %4, %c0_i32 : i32
  %6 = arith.select %5, %cst, %arg0 : f32
  %7 = vector.broadcast %6 : f32 to vector<64xf32>
  vector.transfer_write %7, %arg1[%c0] {in_bounds = [true]} : vector<64xf32>, memref<64xf32, #hivm.address_space<ub>>
  return
}

// -----

// A scalar arith.cmpf feeding an arith.select has to stay scalar: this pass
// does not vectorize arith.select, so replacing the i1 compare result with a
// vector<64xi1> one would leave the select with a vector condition next to its
// f32 operands, which does not verify.
// CHECK-LABEL: @test_scalar_cmpf_feeding_select
// CHECK: arith.cmpf une, %{{.*}}, %{{.*}} : f32
// CHECK: arith.select %{{.*}}, %{{.*}}, %{{.*}} : f32
// CHECK-NOT: arith.cmpf {{.*}} : vector<64xf32>
func.func @test_scalar_cmpf_feeding_select(%arg0: f32, %arg1: f32, %arg2: memref<64xf32, #hivm.address_space<ub>>) attributes {hivm.func_core_type = #hivm.func_core_type<AIV>, hivm.vector_function, no_inline} {
  %c0 = arith.constant 0 : index
  %cst = arith.constant 0.000000e+00 : f32
  %0 = arith.cmpf une, %arg0, %arg0 : f32
  %1 = arith.select %0, %arg1, %arg0 : f32
  %2 = vector.broadcast %1 : f32 to vector<64xf32>
  %3 = vector.transfer_read %arg2[%c0], %cst {in_bounds = [true]} : memref<64xf32, #hivm.address_space<ub>>, vector<64xf32>
  %4 = arith.maximumf %3, %2 : vector<64xf32>
  vector.transfer_write %4, %arg2[%c0] {in_bounds = [true]} : vector<64xf32>, memref<64xf32, #hivm.address_space<ub>>
  return
}
