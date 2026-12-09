// RUN: bishengir-opt %s -arith-vector-mask-analyze -convert-vector-to-hivmave | FileCheck %s

module attributes {hacc.target = #hacc.target<"Ascend950">} {
  // Returning the result leaves the gather without a reusable consumer mask.
  // CHECK-LABEL: func.func @no_consumer_mask(
  // CHECK: %[[READ:[a-zA-Z0-9_]+]] = ave.hir.pge <VL8>
  // CHECK: ave.hir.vgather {{.*}}, %[[READ]] :
  func.func @no_consumer_mask(%src: memref<8xf32, #hivm.address_space<ub>>, %indices: vector<64xi32>, %scratch: memref<64xi32, #hivm.address_space<ub>>) -> vector<64xf32> attributes {hivm.vector_function} {
    %c0 = arith.constant 0 : index
    %zero = arith.constant dense<0.0> : vector<64xf32>
    %mask = vector.constant_mask [8] : vector<64xi1>
    vector.transfer_write %indices, %scratch[%c0], %mask {in_bounds = [true]} : vector<64xi32>, memref<64xi32, #hivm.address_space<ub>>
    %g = vector.gather %src[%c0] [%indices], %mask, %zero : memref<8xf32, #hivm.address_space<ub>>, vector<64xi32>, vector<64xi1>, vector<64xf32> into vector<64xf32>
    return %g : vector<64xf32>
  }

  // A full consumer mask must also preserve the explicit read predicate.
  // CHECK-LABEL: func.func @all_true_consumer_mask(
  // CHECK-DAG: %[[READ:[a-zA-Z0-9_]+]], %{{.*}} = ave.hir.plt
  // CHECK-DAG: %[[WRITE:[a-zA-Z0-9_]+]] = ave.hir.pge <ALL>
  // CHECK: %[[RESULT:[a-zA-Z0-9_]+]] = ave.hir.vgather {{.*}}, %[[READ]] :
  // CHECK: annotation.mark %[[RESULT]] {reached_mask_ops_idx = {{[0-9]+}} : i32} keys = ["reached_mask_value"] values = [%[[WRITE]] : vector<64xi1>]
  func.func @all_true_consumer_mask(%src: memref<64xf32, #hivm.address_space<ub>>, %indices: vector<64xi32>, %scratch: memref<64xi32, #hivm.address_space<ub>>, %dest: memref<64xf32, #hivm.address_space<ub>>, %count: index) attributes {hivm.vector_function} {
    %c0 = arith.constant 0 : index
    %zero = arith.constant dense<0.0> : vector<64xf32>
    %read = vector.create_mask %count : vector<64xi1>
    %write = vector.constant_mask [64] : vector<64xi1>
    vector.transfer_write %indices, %scratch[%c0], %read {in_bounds = [true]} : vector<64xi32>, memref<64xi32, #hivm.address_space<ub>>
    %g = vector.gather %src[%c0] [%indices], %read, %zero : memref<64xf32, #hivm.address_space<ub>>, vector<64xi32>, vector<64xi1>, vector<64xf32> into vector<64xf32>
    vector.transfer_write %g, %dest[%c0], %write {in_bounds = [true]} : vector<64xf32>, memref<64xf32, #hivm.address_space<ub>>
    return
  }

  // Keep using the inferred predicate for a partial consumer.
  // CHECK-LABEL: func.func @reuse_partial_consumer_mask(
  // CHECK-DAG: %[[WRITE:[a-zA-Z0-9_]+]] = ave.hir.pge <VL16>
  // CHECK: %[[RESULT:[a-zA-Z0-9_]+]] = ave.hir.vgather {{.*}}, %[[WRITE]] :
  // CHECK: ave.hir.masked_store {{.*}}, %[[WRITE]], %[[RESULT]] :
  func.func @reuse_partial_consumer_mask(%src: memref<64xf32, #hivm.address_space<ub>>, %indices: vector<64xi32>, %scratch: memref<64xi32, #hivm.address_space<ub>>, %dest: memref<64xf32, #hivm.address_space<ub>>) attributes {hivm.vector_function} {
    %c0 = arith.constant 0 : index
    %zero = arith.constant dense<0.0> : vector<64xf32>
    %read = vector.constant_mask [32] : vector<64xi1>
    %write = vector.constant_mask [16] : vector<64xi1>
    vector.transfer_write %indices, %scratch[%c0], %read {in_bounds = [true]} : vector<64xi32>, memref<64xi32, #hivm.address_space<ub>>
    %g = vector.gather %src[%c0] [%indices], %read, %zero : memref<64xf32, #hivm.address_space<ub>>, vector<64xi32>, vector<64xi1>, vector<64xf32> into vector<64xf32>
    vector.transfer_write %g, %dest[%c0], %write {in_bounds = [true]} : vector<64xf32>, memref<64xf32, #hivm.address_space<ub>>
    return
  }
}
