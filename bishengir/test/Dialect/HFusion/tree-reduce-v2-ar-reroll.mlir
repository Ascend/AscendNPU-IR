// RUN: bishengir-opt --tree-reduce-v2="enable-ar reroll-ar-leaves" %s | FileCheck %s
// RUN: bishengir-opt --tree-reduce-v2="enable-ar" %s | FileCheck %s --check-prefix=UNROLLED

// Tests for the re-rolled AR fused-initial-stage leaf emission
// (buildARReductionStage, reroll-ar-leaves).  The unrolled form keeps all 16
// radix-16 leaves live at once, which costs 34 vector stack slots (8960 B) and
// overflows the 8 KB VF stack on bisheng builds without dynamic machine
// scheduling.  The re-roll folds half the leaves per iteration instead, so
// only 8 are live.
//
// The two leaf groups are INTERLEAVED, not two contiguous halves: the halving
// tree's first level pairs p_i with p_{i+8}, which already crosses the
// midpoint, so summing p_0..p_7 and p_8..p_15 separately would build a
// different tree and change the sum.  With the interleaved split the emitted
// expression tree is identical to the unrolled one, so the result is
// bit-for-bit the same.
//
// Each case below pins a different tail shape, since the per-leaf tail
// handling is classified at compile time from the span of leaf indices an
// iteration can reach:
//
//   * @reroll_tail_zero      dimR = 1024,  tailR = 0      -> head only
//   * @reroll_straddle_first dimR = 16448, tailVecs = 1    -> first span straddles
//   * @reroll_min_and_head   dimR = 20480, tailVecs = 64   -> affine.min then head only
//   * @reroll_straddle_last  dimR = 31740, tailVecs = 240  -> affine.min then last span straddles
//
// Only f16/bf16 inputs reach the fused initial stage; an f32 input is folded
// in place and takes the unfused path.

module {
  // dimR = 1024: base = 16, firstStageVecs = 1, no tail.  Every leaf is a bare
  // head read, so no mask, no affine.min and no clamp are emitted.
  //
  // CHECK-LABEL: func.func @reroll_tail_zero(
  // CHECK: tensor.empty() : tensor<2x64xf32>
  // CHECK: %[[C2:.*]] = arith.constant 2 : index
  // CHECK: scf.for {{.*}} to %[[C2]] step {{.*}} -> (tensor<2x64xf32>) {
  // CHECK-COUNT-8: vector.transfer_read {{.*}} : tensor<1x1024xf16>, vector<64xf16>
  // CHECK-NOT: vector.create_mask
  // CHECK-NOT: affine.min
  // The 8-leaf subtree costs 7 adds, then the 2 subtree results cost 1 more.
  // CHECK-COUNT-7: arith.addf {{.*}} : vector<64xf32>
  // CHECK: tensor.insert_slice {{.*}} : tensor<64xf32> into tensor<2x64xf32>
  // CHECK: scf.yield {{.*}} : tensor<2x64xf32>
  // CHECK: arith.addf {{.*}} : vector<64xf32>
  //
  // UNROLLED-LABEL: func.func @reroll_tail_zero(
  // UNROLLED-NOT: tensor.empty() : tensor<2x64xf32>
  func.func @reroll_tail_zero(%arg0: tensor<1x1024xf16>, %arg1: tensor<1xf32>) -> tensor<1xf32>
      attributes {hivm.vector_function, no_inline} {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %zh = arith.constant 0.0 : f16
    %z = arith.constant 0.0 : f32
    %0 = scf.for %i = %c0 to %c1 step %c1 iter_args(%acc = %arg1) -> tensor<1xf32> {
      %vh = vector.transfer_read %arg0[%c0, %c0], %zh : tensor<1x1024xf16>, vector<1x1024xf16>
      %v = arith.extf %vh : vector<1x1024xf16> to vector<1x1024xf32>
      %a = vector.transfer_read %acc[%c0], %z : tensor<1xf32>, vector<1xf32>
      %m = vector.multi_reduction <add>, %v, %a [1] : vector<1x1024xf32> to vector<1xf32>
      %w = vector.transfer_write %m, %acc[%c0] : vector<1xf32>, tensor<1xf32>
      scf.yield %w : tensor<1xf32>
    }
    return %0 : tensor<1xf32>
  }

  // dimR = 16448: tailR = 64, tailVecs = 1, firstStageVecs = 16.  Only the
  // first span [j=0,1] can touch the tail, and it straddles the end of it, so
  // exactly one clamped read is emitted (minui on the source vector, maxsi
  // then minsi on the lane count) and no affine.min at all.
  //
  // CHECK-LABEL: func.func @reroll_straddle_first(
  // CHECK: tensor.empty() : tensor<2x64xf32>
  // CHECK: scf.for {{.*}} -> (tensor<2x64xf32>) {
  // CHECK: arith.minui
  // CHECK: arith.maxsi
  // CHECK: arith.minsi
  // CHECK: vector.create_mask
  // CHECK-NOT: affine.min
  // CHECK: scf.yield {{.*}} : tensor<2x64xf32>
  func.func @reroll_straddle_first(%arg0: tensor<1x16448xf16>, %arg1: tensor<1xf32>) -> tensor<1xf32>
      attributes {hivm.vector_function, no_inline} {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %zh = arith.constant 0.0 : f16
    %z = arith.constant 0.0 : f32
    %0 = scf.for %i = %c0 to %c1 step %c1 iter_args(%acc = %arg1) -> tensor<1xf32> {
      %v = vector.transfer_read %arg0[%c0, %c0], %zh : tensor<1x16448xf16>, vector<1x16448xf16>
      %p = arith.extf %v : vector<1x16448xf16> to vector<1x16448xf32>
      %a = vector.transfer_read %acc[%c0], %z : tensor<1xf32>, vector<1xf32>
      %m = vector.multi_reduction <add>, %p, %a [1] : vector<1x16448xf32> to vector<1xf32>
      %w = vector.transfer_write %m, %acc[%c0] : vector<1xf32>, tensor<1xf32>
      scf.yield %w : tensor<1xf32>
    }
    return %0 : tensor<1xf32>
  }

  // dimR = 20480: tailR = 4096, tailVecs = 64, firstStageVecs = 16.  The first
  // two spans lie wholly inside the tail and use affine.min; the remaining six
  // are past it and are head-only.  No span straddles, so no clamp is emitted.
  //
  // CHECK-LABEL: func.func @reroll_min_and_head(
  // CHECK: tensor.empty() : tensor<2x64xf32>
  // CHECK: scf.for {{.*}} -> (tensor<2x64xf32>) {
  // CHECK-COUNT-2: affine.min
  // CHECK-NOT: affine.min
  // CHECK-NOT: arith.minui
  // CHECK: scf.yield {{.*}} : tensor<2x64xf32>
  func.func @reroll_min_and_head(%arg0: tensor<1x20480xf16>, %arg1: tensor<1xf32>) -> tensor<1xf32>
      attributes {hivm.vector_function, no_inline} {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %zh = arith.constant 0.0 : f16
    %z = arith.constant 0.0 : f32
    %0 = scf.for %i = %c0 to %c1 step %c1 iter_args(%acc = %arg1) -> tensor<1xf32> {
      %vh = vector.transfer_read %arg0[%c0, %c0], %zh : tensor<1x20480xf16>, vector<1x20480xf16>
      %v = arith.extf %vh : vector<1x20480xf16> to vector<1x20480xf32>
      %a = vector.transfer_read %acc[%c0], %z : tensor<1xf32>, vector<1xf32>
      %m = vector.multi_reduction <add>, %v, %a [1] : vector<1x20480xf32> to vector<1xf32>
      %w = vector.transfer_write %m, %acc[%c0] : vector<1xf32>, tensor<1xf32>
      scf.yield %w : tensor<1xf32>
    }
    return %0 : tensor<1xf32>
  }

  // dimR = 31740: tailR = 15356, tailVecs = 240, firstStageVecs = 16.  This is
  // the shape that overflowed the VF stack.  Seven spans sit inside the tail
  // and use affine.min; the eighth straddles its end and uses the clamp.  The
  // leaf offsets within an iteration step by 2 * firstStageVecs = 32 vectors,
  // which is what makes the two groups interleaved rather than contiguous.
  //
  // CHECK-LABEL: func.func @reroll_straddle_last(
  // CHECK: tensor.empty() : tensor<2x1024xf32>
  // CHECK: tensor.empty() : tensor<2x64xf32>
  // CHECK: %[[CG:.*]] = arith.constant 2 : index
  // CHECK: scf.for %[[IVG:.*]] = {{.*}} to %[[CG]] step {{.*}} iter_args({{.*}}) -> (tensor<2x64xf32>) {
  // CHECK: %[[BASE:.*]] = arith.muli %[[IVG]], %{{.*}} : index
  // Leaf j = ivG + 2 * g, i.e. the vector offset steps by 2 * firstStageVecs
  // = 32 between the leaves of one iteration.  That stride is what makes the
  // two groups interleaved; a contiguous split would step by 1.
  // CHECK: arith.addi %[[BASE]], %{{.*}} : index
  // CHECK: affine.min
  // CHECK: arith.constant 32 : index
  // CHECK: arith.addi %[[BASE]], %{{.*}} : index
  // Seven spans lie inside the tail (one affine.min each), the eighth clamps.
  // CHECK-COUNT-6: affine.min
  // CHECK: arith.minui
  // CHECK: arith.maxsi
  // CHECK: arith.minsi
  // The slot is written by dimension index -- no offset multiply.
  // CHECK: tensor.insert_slice %{{.*}} into %{{.*}}[%[[IVG]], 0] [1, 64] [1, 1] : tensor<64xf32> into tensor<2x64xf32>
  // CHECK: scf.yield {{.*}} : tensor<2x64xf32>
  // The combine reads both slots by dimension index and folds them with the
  // single add halving_2 collapses to.
  // CHECK: tensor.extract_slice %{{.*}}[%{{.*}}, 0] [1, 64] [1, 1] : tensor<2x64xf32> to tensor<64xf32>
  // CHECK: tensor.extract_slice %{{.*}}[%{{.*}}, 0] [1, 64] [1, 1] : tensor<2x64xf32> to tensor<64xf32>
  // CHECK: arith.addf {{.*}} : vector<64xf32>
  // CHECK: vector.transfer_write {{.*}} : vector<64xf32>, tensor<64xf32>
  //
  // Without the option the same function keeps all 16 leaves unrolled: no
  // scratch tensor, and the register tree is 15 adds in a row.
  // UNROLLED-LABEL: func.func @reroll_straddle_last(
  // UNROLLED-NOT: tensor.empty() : tensor<2x64xf32>
  // UNROLLED-COUNT-15: affine.min
  func.func @reroll_straddle_last(%arg0: tensor<2x31740xf16>, %arg1: tensor<2xf32>) -> tensor<2xf32>
      attributes {hivm.vector_function, no_inline} {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %zh = arith.constant 0.0 : f16
    %z = arith.constant 0.0 : f32
    %0 = scf.for %i = %c0 to %c1 step %c1 iter_args(%acc = %arg1) -> tensor<2xf32> {
      %v = vector.transfer_read %arg0[%c0, %c0], %zh : tensor<2x31740xf16>, vector<2x31740xf16>
      %p = arith.extf %v : vector<2x31740xf16> to vector<2x31740xf32>
      %a = vector.transfer_read %acc[%c0], %z : tensor<2xf32>, vector<2xf32>
      %m = vector.multi_reduction <add>, %p, %a [1] : vector<2x31740xf32> to vector<2xf32>
      %w = vector.transfer_write %m, %acc[%c0] : vector<2xf32>, tensor<2xf32>
      scf.yield %w : tensor<2xf32>
    }
    return %0 : tensor<2xf32>
  }
}
