// RUN: bishengir-opt %s --hivm-vectorize=phase=tensor -split-input-file 2>&1 \
// RUN:   | FileCheck %s --check-prefix=REMARK
// RUN: bishengir-opt %s --hivm-vectorize=phase=tensor -split-input-file \
// RUN:   | FileCheck %s --check-prefix=IR
// RUN: bishengir-opt %s --hivm-vectorize=phase=tensor -split-input-file \
// RUN:   --canonicalize --hfusion-simplify-vf-arg --canonicalize \
// RUN:   --bufferize-module-op --verify-each | FileCheck %s --check-prefix=BUF

// The tensor phase runs the embedded transform sequence: partition, outline,
// lift, vectorize, cleanup and result selection. A supported group is
// published as a vector function.

module {
  func.func @elementwise(%a: tensor<512xf32>, %b: tensor<512xf32>,
                         %init: tensor<512xf32>) -> tensor<512xf32> {
    %sum = hivm.hir.vadd ins(%a, %b : tensor<512xf32>, tensor<512xf32>)
        outs(%init : tensor<512xf32>) -> tensor<512xf32>
    return %sum : tensor<512xf32>
  }
}

// REMARK: remark: selected transaction ticket 1 with cost
// IR-LABEL: func.func private @elementwise_fused_0
// IR-SAME: attributes {hivm.vector_function, no_inline}
// IR: scf.for
// IR: vector.transfer_read
// IR: arith.addf {{.*}} : vector<64xf32>
// IR-NOT: linalg.
// IR-LABEL: func.func @elementwise(
// IR: call @elementwise_fused_0
// IR-NOT: hivm.hir.vadd

// -----

// The tensor phase also materializes static sliced/reshaped call operands so
// the vector function receives a stable buffer.

module {
  func.func private @vf(%src: tensor<8xf32>) -> tensor<8xf32>
      attributes {hivm.vector_function, no_inline} {
    %c0 = arith.constant 0 : index
    %cst = arith.constant 0.0 : f32
    %v = vector.transfer_read %src[%c0], %cst {in_bounds = [true]}
        : tensor<8xf32>, vector<8xf32>
    %r = vector.transfer_write %v, %src[%c0] {in_bounds = [true]}
        : vector<8xf32>, tensor<8xf32>
    return %r : tensor<8xf32>
  }
  func.func @caller(%arg: tensor<32xf32>) -> tensor<8xf32> {
    %slice = tensor.extract_slice %arg[0] [8] [1]
        : tensor<32xf32> to tensor<8xf32>
    %r = call @vf(%slice) {hivm.vector_function, no_inline}
        : (tensor<8xf32>) -> tensor<8xf32>
    return %r : tensor<8xf32>
  }
}

// REMARK: remark: no transaction candidate published
// IR-LABEL: func.func @caller(
// IR: %[[SLICE:.*]] = tensor.extract_slice
// IR-NEXT: %[[COPY:.*]] = bufferization.alloc_tensor() copy(%[[SLICE]])
// IR-NEXT: call @vf(%[[COPY]])

// -----

// Fold both i16 splats so the masked select needs no global buffers.
module attributes {hacc.target = #hacc.target<"Ascend960DT_968B7">} {
  func.func @select_splats(%pred: tensor<16xi1>, %in: tensor<16xf32>,
                           %init: tensor<16xf32>) -> tensor<16xf32> {
    %one = arith.constant dense<1> : tensor<16xi16>
    %zero = arith.constant dense<0> : tensor<16xi16>
    %c0 = arith.constant 0 : i16
    %val = arith.constant 1.0 : f32
    %tmp = tensor.empty() : tensor<16xi16>
    %mask = tensor.empty() : tensor<16xi1>
    %a = hivm.hir.vsel ins(%pred, %one, %zero : tensor<16xi1>, tensor<16xi16>, tensor<16xi16>)
        outs(%tmp : tensor<16xi16>) -> tensor<16xi16>
    %b = hivm.hir.vcmp ins(%a, %c0 : tensor<16xi16>, i16)
        outs(%mask : tensor<16xi1>) compare_mode = <ne> -> tensor<16xi1>
    %c = hivm.hir.vsel ins(%b, %val, %in : tensor<16xi1>, f32, tensor<16xf32>)
        outs(%init : tensor<16xf32>) -> tensor<16xf32>
    return %c : tensor<16xf32>
  }
}

// IR-LABEL: func.func private @select_splats_fused_0(
// IR-NOT: arith.constant {{.*}} : tensor<16xi16>
// IR: vector.constant_mask [16] : vector<64xi1>
// IR: vector.transfer_read {{.*}} : tensor<16xi1>, vector<64xi1>
// IR-NOT: vector.transfer_read {{.*}} : tensor<16xi16>
// IR: vector.transfer_write {{.*}} : vector<64xi16>, tensor<16xi16>
// BUF-LABEL: module attributes {hacc.target
// BUF-NOT: memref.global
// BUF-LABEL: func.func private @select_splats_fused_0(
// BUF-NOT: memref.get_global
// BUF: vector.transfer_read {{.*}} : memref<16xi1,
// BUF-NOT: vector.transfer_read {{.*}} : memref<16xi16
// BUF: vector.transfer_read {{.*}} : memref<16xf32,
// BUF: arith.select {{.*}} : vector<64xi1>, vector<64xf32>
