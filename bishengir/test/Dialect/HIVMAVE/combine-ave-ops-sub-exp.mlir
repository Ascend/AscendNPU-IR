// RUN: bishengir-opt -hacc-append-device-spec=target=Ascend950PR_9589 -combine-ave-ops %s -split-input-file | FileCheck %s
// exp(0.0 - x): the zero minuend must not fuse into vexpdif, because the
// instruction mis-evaluates that form on Ascend950. The explicit vsub + vexp
// pair is kept instead.
// CHECK-LABEL: func.func @sub_exp_zero_splat
// CHECK-NOT: ave.hir.vexpdif
// CHECK: ave.hir.vsub
// CHECK: ave.hir.vexp %
func.func @sub_exp_zero_splat(%x: vector<64xf32>) -> vector<64xf32> {
  %mask = ave.hir.pge <ALL> : vector<64xi1>
  %zero = arith.constant dense<0.0> : vector<64xf32>
  %sub = ave.hir.vsub %zero, %x, %mask : vector<64xf32>, vector<64xi1>
  %exp = ave.hir.vexp %sub, %mask : vector<64xf32>, vector<64xi1>
  return %exp : vector<64xf32>
}

// -----
// The same zero minuend produced by scalar_broadcast (the form triton/arith
// lowering emits) must be suppressed as well.
// CHECK-LABEL: func.func @sub_exp_zero_broadcast
// CHECK-NOT: ave.hir.vexpdif
// CHECK: ave.hir.scalar_broadcast
// CHECK: ave.hir.vsub
// CHECK: ave.hir.vexp %
func.func @sub_exp_zero_broadcast(%x: vector<64xf32>) -> vector<64xf32> {
  %mask = ave.hir.pge <ALL> : vector<64xi1>
  %c0 = arith.constant 0.0 : f32
  %zero = ave.hir.scalar_broadcast %c0 : f32 -> vector<64xf32>
  %sub = ave.hir.vsub %zero, %x, %mask : vector<64xf32>, vector<64xi1>
  %exp = ave.hir.vexp %sub, %mask : vector<64xf32>, vector<64xi1>
  return %exp : vector<64xf32>
}

// -----
// A non-zero minuend (softmax's exp(x - max)) must still fuse, so the guard does
// not silently remove the optimization for the common form.
// CHECK-LABEL: func.func @sub_exp_nonzero_lhs
// CHECK-NOT: ave.hir.vsub
// CHECK: ave.hir.vexpdif
func.func @sub_exp_nonzero_lhs(%x: vector<64xf32>, %max: vector<64xf32>) -> vector<64xf32> {
  %mask = ave.hir.pge <ALL> : vector<64xi1>
  %sub = ave.hir.vsub %x, %max, %mask : vector<64xf32>, vector<64xi1>
  %exp = ave.hir.vexp %sub, %mask : vector<64xf32>, vector<64xi1>
  return %exp : vector<64xf32>
}

// -----

// A negative zero splat is a zero minuend as well: the fusion must not
// introduce a signed-zero change through vexpdif.
// CHECK-LABEL: func.func @sub_exp_negative_zero_splat
// CHECK: %[[ZERO:.*]] = arith.constant dense<-0.000000e+00>
// CHECK: %[[SUB:.*]] = ave.hir.vsub %[[ZERO]],
// CHECK: ave.hir.vexp %[[SUB]]
// CHECK-NOT: ave.hir.vexpdif
func.func @sub_exp_negative_zero_splat(%x: vector<64xf32>) -> vector<64xf32> {
  %0 = ave.hir.pge <ALL> : vector<64xi1>
  %zero = arith.constant dense<-0.0> : vector<64xf32>
  %1 = ave.hir.vsub %zero, %x, %0 : vector<64xf32>, vector<64xi1>
  %2 = ave.hir.vexp %1, %0 : vector<64xf32>, vector<64xi1>
  return %2 : vector<64xf32>
}

// -----

// The masked broadcast form (vdups.z) of a zero scalar is covered too.
// CHECK-LABEL: func.func @sub_exp_zero_masked_broadcast
// CHECK: %[[CST:.*]] = arith.constant 0.000000e+00 : f32
// CHECK: %[[BRC:.*]] = ave.hir.broadcast %[[CST]],
// CHECK: %[[SUB:.*]] = ave.hir.vsub %[[BRC]],
// CHECK: ave.hir.vexp %[[SUB]]
// CHECK-NOT: ave.hir.vexpdif
func.func @sub_exp_zero_masked_broadcast(%x: vector<64xf32>) -> vector<64xf32> {
  %0 = ave.hir.pge <ALL> : vector<64xi1>
  %c0 = arith.constant 0.0 : f32
  %b = ave.hir.broadcast %c0, %0 : f32, vector<64xi1> -> vector<64xf32>
  %1 = ave.hir.vsub %b, %x, %0 : vector<64xf32>, vector<64xi1>
  %2 = ave.hir.vexp %1, %0 : vector<64xf32>, vector<64xi1>
  return %2 : vector<64xf32>
}

// -----

// Inactive lanes are zeroed; active lanes carry the broadcast negative zero.
// CHECK-LABEL: func.func @sub_exp_negative_zero_masked_broadcast
// CHECK: %[[BRC:.*]] = ave.hir.broadcast
// CHECK: %[[SUB:.*]] = ave.hir.vsub %[[BRC]],
// CHECK: ave.hir.vexp %[[SUB]]
func.func @sub_exp_negative_zero_masked_broadcast(%x: vector<64xf32>, %mask: vector<64xi1>) -> vector<64xf32> {
  %c0 = arith.constant -0.0 : f32
  %b = ave.hir.broadcast %c0, %mask : f32, vector<64xi1> -> vector<64xf32>
  %sub = ave.hir.vsub %b, %x, %mask : vector<64xf32>, vector<64xi1>
  %exp = ave.hir.vexp %sub, %mask : vector<64xf32>, vector<64xi1>
  return %exp : vector<64xf32>
}

// -----

// Looking through a broadcast must still distinguish a nonzero constant.
// CHECK-LABEL: func.func @sub_exp_nonzero_broadcast
// CHECK: %[[BRC:.*]] = ave.hir.scalar_broadcast
// CHECK: ave.hir.vexpdif %[[BRC]],
func.func @sub_exp_nonzero_broadcast(%x: vector<64xf32>, %mask: vector<64xi1>) -> vector<64xf32> {
  %one = arith.constant 1.0 : f32
  %b = ave.hir.scalar_broadcast %one : f32 -> vector<64xf32>
  %sub = ave.hir.vsub %b, %x, %mask : vector<64xf32>, vector<64xi1>
  %exp = ave.hir.vexp %sub, %mask : vector<64xf32>, vector<64xi1>
  return %exp : vector<64xf32>
}
