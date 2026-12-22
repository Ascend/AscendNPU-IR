// RUN: bishengir-opt %s -guard-cv-pipeline-ub="simt-vf-dynamic-size=1" -verify-each | FileCheck %s --check-prefix=OVERFLOW
// RUN: bishengir-opt %s -guard-cv-pipeline-ub="simt-vf-dynamic-size=2" -verify-each | FileCheck %s --check-prefix=FITS

// The stage 0 use extends the 640-byte allocation from two slots to four.
// The full allocation exceeds the 2 KiB budget and fits in 4 KiB.
// OVERFLOW-LABEL: func.func @forwarded_alias
// OVERFLOW-NOT: scope.scope
// OVERFLOW-NOT: hivm.preload_num
// OVERFLOW-NOT: hivm.cv_pipelined_loop
// OVERFLOW: return %
// FITS-LABEL: func.func @forwarded_alias
// FITS: scope.scope
// FITS: hivm.preload_num = 3
// FITS: hivm.cv_pipelined_loop
module attributes {hacc.target = #hacc.target<"Ascend950">} {
  func.func @forwarded_alias(%input: tensor<160x1xf32>, %replacement: tensor<1xf32>) -> tensor<1xf32>
      attributes {hivm.func_core_type = #hivm.func_core_type<MIX>} {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c4 = arith.constant 4 : index
    %out = scf.for %iv = %c0 to %c4 step %c1 iter_args(%acc = %replacement) -> tensor<1xf32> {
      %score = scope.scope : () -> tensor<160x1xf32> {
        scope.return %input : tensor<160x1xf32>
      } {hivm.preload_num = 3 : i32, no_inline}
      %forwarded = scope.scope : () -> tensor<1xf32> {
        %flat = tensor.collapse_shape %score [[0, 1]] : tensor<160x1xf32> into tensor<160xf32>
        %view = tensor.extract_slice %flat[0] [1] [1] : tensor<160xf32> to tensor<1xf32>
        %updated = tensor.insert_slice %replacement into %view[0] [1] [1] : tensor<1xf32> into tensor<1xf32>
        scope.return %updated : tensor<1xf32>
      } {hivm.preload_num = 2 : i32, no_inline}
      %used = scope.scope : () -> tensor<1xf32> {
        %sum = arith.addf %forwarded, %acc : tensor<1xf32>
        scope.return %sum : tensor<1xf32>
      } {hivm.preload_num = 0 : i32, no_inline}
      scf.yield %used : tensor<1xf32>
    } {hivm.cv_pipelined_loop}
    return %out : tensor<1xf32>
  }
}
