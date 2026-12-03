// RUN: bishengir-opt -normalize-arith %s -split-input-file | FileCheck %s

// -----

// CHECK-LABEL: cast_i1_to_f16
func.func @cast_i1_to_f16(%arg0: memref<2x8x1024xf32, #hivm.address_space<ub>>, %arg1: memref<2x8x1024xf32, #hivm.address_space<ub>>, %arg2: memref<2x8x1024xf32, #hivm.address_space<ub>>) attributes {hivm.vector_function} {
  // CHECK: arith.constant dense<1.000000e+00> : vector<1x1x64xf16>
  // CHECK: arith.constant dense<0.000000e+00> : vector<1x1x64xf16>
  %cst = arith.constant 0.000000e+00 : f32
  %c1 = arith.constant 1 : index
  %c2 = arith.constant 2 : index
  %c0 = arith.constant 0 : index
  %c8 = arith.constant 8 : index
  %c64 = arith.constant 64 : index
  %c1024 = arith.constant 1024 : index
  scf.for %arg3 = %c0 to %c2 step %c1 {
    scf.for %arg4 = %c0 to %c8 step %c1 {
      scf.for %arg5 = %c0 to %c1024 step %c64 {
        %subview = memref.subview %arg0[%arg3, %arg4, %arg5] [1, 1, 64] [1, 1, 1] : memref<2x8x1024xf32, #hivm.address_space<ub>> to memref<1x1x64xf32, strided<[8192, 1024, 1], offset: ?>, #hivm.address_space<ub>>
        %subview_0 = memref.subview %arg1[%arg3, %arg4, %arg5] [1, 1, 64] [1, 1, 1] : memref<2x8x1024xf32, #hivm.address_space<ub>> to memref<1x1x64xf32, strided<[8192, 1024, 1], offset: ?>, #hivm.address_space<ub>>
        %subview_1 = memref.subview %arg2[%arg3, %arg4, %arg5] [1, 1, 64] [1, 1, 1] : memref<2x8x1024xf32, #hivm.address_space<ub>> to memref<1x1x64xf32, strided<[8192, 1024, 1], offset: ?>, #hivm.address_space<ub>>
        %0 = vector.transfer_read %subview[%c0, %c0, %c0], %cst {in_bounds = [true, true, true]} : memref<1x1x64xf32, strided<[8192, 1024, 1], offset: ?>, #hivm.address_space<ub>>, vector<1x1x64xf32>
        %1 = vector.transfer_read %subview_0[%c0, %c0, %c0], %cst {in_bounds = [true, true, true]} : memref<1x1x64xf32, strided<[8192, 1024, 1], offset: ?>, #hivm.address_space<ub>>, vector<1x1x64xf32>
        %2 = arith.cmpf ogt, %0, %1 : vector<1x1x64xf32>
        // CHECK-NO: arith.uitofp
        // CHECK: arith.select
        %3 = arith.uitofp %2 : vector<1x1x64xi1> to vector<1x1x64xf16>
        %4 = arith.extf %3 : vector<1x1x64xf16> to vector<1x1x64xf32>
        vector.transfer_write %4, %subview_1[%c0, %c0, %c0] {in_bounds = [true, true, true]} : vector<1x1x64xf32>, memref<1x1x64xf32, strided<[8192, 1024, 1], offset: ?>, #hivm.address_space<ub>>
      }
    }
  }
  return
}

// -----

// CHECK-LABEL: cast_i1_to_bf16
func.func @cast_i1_to_bf16(%arg0: memref<2x8x1024xbf16, #hivm.address_space<ub>>, %arg1: memref<2x8x1024xbf16, #hivm.address_space<ub>>, %arg2: memref<2x8x1024xbf16, #hivm.address_space<ub>>) attributes {hivm.vector_function} {
  // CHECK: arith.constant dense<1.000000e+00> : vector<1x1x64xf32>
  // CHECK-NEXT: arith.constant dense<0.000000e+00> : vector<1x1x64xf32>
  %cst = arith.constant 0.000000e+00 : bf16
  %c1 = arith.constant 1 : index
  %c2 = arith.constant 2 : index
  %c0 = arith.constant 0 : index
  %c8 = arith.constant 8 : index
  %c64 = arith.constant 64 : index
  %c1024 = arith.constant 1024 : index
  scf.for %arg3 = %c0 to %c2 step %c1 {
    scf.for %arg4 = %c0 to %c8 step %c1 {
      scf.for %arg5 = %c0 to %c1024 step %c64 {
        %subview = memref.subview %arg0[%arg3, %arg4, %arg5] [1, 1, 64] [1, 1, 1] : memref<2x8x1024xbf16, #hivm.address_space<ub>> to memref<1x1x64xbf16, strided<[8192, 1024, 1], offset: ?>, #hivm.address_space<ub>>
        %subview_0 = memref.subview %arg1[%arg3, %arg4, %arg5] [1, 1, 64] [1, 1, 1] : memref<2x8x1024xbf16, #hivm.address_space<ub>> to memref<1x1x64xbf16, strided<[8192, 1024, 1], offset: ?>, #hivm.address_space<ub>>
        %subview_1 = memref.subview %arg2[%arg3, %arg4, %arg5] [1, 1, 64] [1, 1, 1] : memref<2x8x1024xbf16, #hivm.address_space<ub>> to memref<1x1x64xbf16, strided<[8192, 1024, 1], offset: ?>, #hivm.address_space<ub>>
        %0 = vector.transfer_read %subview[%c0, %c0, %c0], %cst {in_bounds = [true, true, true]} : memref<1x1x64xbf16, strided<[8192, 1024, 1], offset: ?>, #hivm.address_space<ub>>, vector<1x1x64xbf16>
        %1 = vector.transfer_read %subview_0[%c0, %c0, %c0], %cst {in_bounds = [true, true, true]} : memref<1x1x64xbf16, strided<[8192, 1024, 1], offset: ?>, #hivm.address_space<ub>>, vector<1x1x64xbf16>
        %2 = arith.extf %1 : vector<1x1x64xbf16> to vector<1x1x64xf32>
        %3 = arith.extf %0 : vector<1x1x64xbf16> to vector<1x1x64xf32>
        %4 = arith.cmpf olt, %3, %2 : vector<1x1x64xf32>
        // CHECK-NO: arith.uitofp
        // CHECK: arith.select {{.*}} : vector<1x1x64xi1>, vector<1x1x64xf32>
        // CHECK-NEXT: arith.truncf {{.*}} : vector<1x1x64xf32> to vector<1x1x64xbf16>
        %5 = arith.uitofp %4 : vector<1x1x64xi1> to vector<1x1x64xbf16>
        vector.transfer_write %5, %subview_1[%c0, %c0, %c0] {in_bounds = [true, true, true]} : vector<1x1x64xbf16>, memref<1x1x64xbf16, strided<[8192, 1024, 1], offset: ?>, #hivm.address_space<ub>>
      }
    }
  }
  return
}

// -----

// CHECK-LABEL: gather_index_vector_constant
// The gather index vector must not keep the index element type: index is not a
// valid HIVM tile element type, so an index-typed constant fails
// ConvertArithToHIVMAVE. f32 elements take a 32-bit offset.
// CHECK-NOT: vector<8xindex>
// CHECK: arith.constant dense<[0, 7, 14, 21, 28, 35, 42, 49]> : vector<8xi32>
// AVE: ave.hir.vgather {{.*}} vector<8xi32>, vector<8xi1> into vector<8xf32>
func.func @gather_index_vector_constant(%src: memref<64xf32, #hivm.address_space<ub>>, %dst: memref<8xf32, #hivm.address_space<ub>>) attributes {hivm.vector_function} {
  %zero = arith.constant dense<0.0> : vector<8xf32>
  %idx = arith.constant dense<[0, 7, 14, 21, 28, 35, 42, 49]> : vector<8xindex>
  %c0 = arith.constant 0 : index
  %mask = vector.constant_mask [8] : vector<8xi1>
  %0 = vector.gather %src[%c0] [%idx], %mask, %zero : memref<64xf32, #hivm.address_space<ub>>, vector<8xindex>, vector<8xi1>, vector<8xf32> into vector<8xf32>
  vector.transfer_write %0, %dst[%c0], %mask {in_bounds = [true]} : vector<8xf32>, memref<8xf32, #hivm.address_space<ub>>
  return
}

// -----

// CHECK-LABEL: gather_index_vector_constant_negative
// Index elements are stored 64 bits wide, so i32 rebuilds truncate. A negative
// offset must survive the truncation as a negative i32, which a zero-only test
// cannot observe.
// CHECK-NOT: vector<8xindex>
// CHECK: arith.constant dense<[0, -1, -2, -3, -4, -5, -6, -7]> : vector<8xi32>
func.func @gather_index_vector_constant_negative(%src: memref<64xf32, #hivm.address_space<ub>>, %dst: memref<8xf32, #hivm.address_space<ub>>) attributes {hivm.vector_function} {
  %zero = arith.constant dense<0.0> : vector<8xf32>
  %idx = arith.constant dense<[0, -1, -2, -3, -4, -5, -6, -7]> : vector<8xindex>
  %c0 = arith.constant 0 : index
  %mask = vector.constant_mask [1] : vector<8xi1>
  %0 = vector.gather %src[%c0] [%idx], %mask, %zero : memref<64xf32, #hivm.address_space<ub>>, vector<8xindex>, vector<8xi1>, vector<8xf32> into vector<8xf32>
  vector.transfer_write %0, %dst[%c0], %mask {in_bounds = [true]} : vector<8xf32>, memref<8xf32, #hivm.address_space<ub>>
  return
}

// -----

// CHECK-LABEL: gather_index_vector_constant_out_of_range
// An offset the index width cannot hold means the index vector is already
// wrong. Leave it alone rather than wrap it: the later legalization error is
// preferable to gathering from a truncated address.
// CHECK: arith.constant dense<[0, 2147483648]> : vector<2xindex>
// CHECK: vector.gather {{.*}} vector<2xindex>
func.func @gather_index_vector_constant_out_of_range(%src: memref<64xf32, #hivm.address_space<ub>>, %dst: memref<2xf32, #hivm.address_space<ub>>) attributes {hivm.vector_function} {
  %zero = arith.constant dense<0.0> : vector<2xf32>
  %idx = arith.constant dense<[0, 2147483648]> : vector<2xindex>
  %c0 = arith.constant 0 : index
  %mask = vector.constant_mask [1] : vector<2xi1>
  %0 = vector.gather %src[%c0] [%idx], %mask, %zero : memref<64xf32, #hivm.address_space<ub>>, vector<2xindex>, vector<2xi1>, vector<2xf32> into vector<2xf32>
  vector.transfer_write %0, %dst[%c0], %mask {in_bounds = [true]} : vector<2xf32>, memref<2xf32, #hivm.address_space<ub>>
  return
}

// -----

// CHECK-LABEL: gather_index_vector_constant_f16
// A 16-bit element takes a 16-bit offset; the hardware interface is width
// dependent (__VF_VGATHER2(half, f16, u16, f16, v128)).
// CHECK-NOT: vector<8xindex>
// CHECK: arith.constant dense<[0, 1, 2, 3, 4, 5, 6, 7]> : vector<8xi16>
// AVE: ave.hir.vgather {{.*}} vector<8xi16>, vector<8xi1> into vector<8xf16>
func.func @gather_index_vector_constant_f16(%src: memref<64xf16, #hivm.address_space<ub>>, %dst: memref<8xf16, #hivm.address_space<ub>>) attributes {hivm.vector_function} {
  %zero = arith.constant dense<0.0> : vector<8xf16>
  %idx = arith.constant dense<[0, 1, 2, 3, 4, 5, 6, 7]> : vector<8xindex>
  %c0 = arith.constant 0 : index
  %mask = vector.constant_mask [8] : vector<8xi1>
  %0 = vector.gather %src[%c0] [%idx], %mask, %zero : memref<64xf16, #hivm.address_space<ub>>, vector<8xindex>, vector<8xi1>, vector<8xf16> into vector<8xf16>
  vector.transfer_write %0, %dst[%c0], %mask {in_bounds = [true]} : vector<8xf16>, memref<8xf16, #hivm.address_space<ub>>
  return
}

// -----

// CHECK-LABEL: gather_index_vector_constant_i8
// 8-bit elements also take a 16-bit offset, which is what the B8 gather path
// already assumes.
// CHECK-NOT: vector<8xindex>
// CHECK: arith.constant dense<[0, 1, 2, 3, 4, 5, 6, 7]> : vector<8xi16>
func.func @gather_index_vector_constant_i8(%src: memref<64xi8, #hivm.address_space<ub>>, %dst: memref<8xi8, #hivm.address_space<ub>>) attributes {hivm.vector_function} {
  %zero = arith.constant dense<0> : vector<8xi8>
  %idx = arith.constant dense<[0, 1, 2, 3, 4, 5, 6, 7]> : vector<8xindex>
  %c0 = arith.constant 0 : index
  %mask = vector.constant_mask [8] : vector<8xi1>
  %0 = vector.gather %src[%c0] [%idx], %mask, %zero : memref<64xi8, #hivm.address_space<ub>>, vector<8xindex>, vector<8xi1>, vector<8xi8> into vector<8xi8>
  vector.transfer_write %0, %dst[%c0], %mask {in_bounds = [true]} : vector<8xi8>, memref<8xi8, #hivm.address_space<ub>>
  return
}

// -----

// CHECK-LABEL: gather_index_vector_step
// vector.step only accepts index, so it is materialized as a constant over the
// whole lane range.
// CHECK-NOT: vector.step
// CHECK-NOT: vector<64xindex>
// CHECK: arith.constant dense<[0, 1, 2, 3,
// CHECK-SAME: 61, 62, 63]> : vector<64xi32>
func.func @gather_index_vector_step(%src: memref<64xf32, #hivm.address_space<ub>>, %dst: memref<64xf32, #hivm.address_space<ub>>) attributes {hivm.vector_function} {
  %zero = arith.constant dense<0.0> : vector<64xf32>
  %c0 = arith.constant 0 : index
  %mask = vector.constant_mask [64] : vector<64xi1>
  %step = vector.step : vector<64xindex>
  %0 = vector.gather %src[%c0] [%step], %mask, %zero : memref<64xf32, #hivm.address_space<ub>>, vector<64xindex>, vector<64xi1>, vector<64xf32> into vector<64xf32>
  vector.transfer_write %0, %dst[%c0], %mask {in_bounds = [true]} : vector<64xf32>, memref<64xf32, #hivm.address_space<ub>>
  return
}

// -----

// CHECK-LABEL: gather_index_vector_broadcast
// CHECK-NOT: vector.broadcast {{.*}} : index to vector<64xindex>
// CHECK: index_cast {{.*}} : index to i32
// CHECK-NEXT: vector.broadcast {{.*}} : i32 to vector<64xi32>
func.func @gather_index_vector_broadcast(%src: memref<64xf32, #hivm.address_space<ub>>, %dst: memref<64xf32, #hivm.address_space<ub>>, %i: index) attributes {hivm.vector_function} {
  %zero = arith.constant dense<0.0> : vector<64xf32>
  %c0 = arith.constant 0 : index
  %mask = vector.constant_mask [64] : vector<64xi1>
  %bc = vector.broadcast %i : index to vector<64xindex>
  %0 = vector.gather %src[%c0] [%bc], %mask, %zero : memref<64xf32, #hivm.address_space<ub>>, vector<64xindex>, vector<64xi1>, vector<64xf32> into vector<64xf32>
  vector.transfer_write %0, %dst[%c0], %mask {in_bounds = [true]} : vector<64xf32>, memref<64xf32, #hivm.address_space<ub>>
  return
}

// -----

// CHECK-LABEL: gather_index_block_argument
// The index vector may be a block argument, in which case there is no
// producer to rebuild. It must be left alone instead of dereferencing a null
// operation.
// CHECK: vector.gather {{.*}} vector<64xindex>
func.func @gather_index_block_argument(%src: memref<64xf32, #hivm.address_space<ub>>, %idx: vector<64xindex>, %mask: vector<64xi1>, %pass: vector<64xf32>) -> vector<64xf32> attributes {hivm.vector_function} {
  %c0 = arith.constant 0 : index
  %0 = vector.gather %src[%c0] [%idx], %mask, %pass : memref<64xf32, #hivm.address_space<ub>>, vector<64xindex>, vector<64xi1>, vector<64xf32> into vector<64xf32>
  return %0 : vector<64xf32>
}

// -----

// CHECK-LABEL: gather_index_scalable
// A scalable vector has no fixed lane count, so there is nothing to
// materialize. Leave it instead of building a fixed-width constant whose value
// and result types disagree.
// CHECK: arith.constant dense<0> : vector<[4]xindex>
func.func @gather_index_scalable(%src: memref<?xf32>, %mask: vector<[4]xi1>, %pass: vector<[4]xf32>) -> vector<[4]xf32> attributes {hivm.vector_function} {
  %c0 = arith.constant 0 : index
  %idx = arith.constant dense<0> : vector<[4]xindex>
  %0 = vector.gather %src[%c0] [%idx], %mask, %pass : memref<?xf32>, vector<[4]xindex>, vector<[4]xi1>, vector<[4]xf32> into vector<[4]xf32>
  return %0 : vector<[4]xf32>
}

// -----

// CHECK-LABEL: gather_index_in_vector_mask
// A vector.mask region holds only the masked operation and its terminator, so
// the replacement producers are materialized outside the mask.
// CHECK: index_cast {{.*}} : index to i32
// CHECK: vector.mask
// CHECK: vector.gather
func.func @gather_index_in_vector_mask(%src: memref<64xf32, #hivm.address_space<ub>>, %i: index, %m: vector<64xi1>) -> vector<64xf32> attributes {hivm.vector_function} {
  %zero = arith.constant dense<0.0> : vector<64xf32>
  %c0 = arith.constant 0 : index
  %bc = vector.broadcast %i : index to vector<64xindex>
  %0 = vector.mask %m { vector.gather %src[%c0] [%bc], %m, %zero : memref<64xf32, #hivm.address_space<ub>>, vector<64xindex>, vector<64xi1>, vector<64xf32> into vector<64xf32> } : vector<64xi1> -> vector<64xf32>
  return %0 : vector<64xf32>
}
