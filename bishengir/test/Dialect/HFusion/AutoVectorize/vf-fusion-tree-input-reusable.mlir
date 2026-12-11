// RUN: bishengir-opt --hacc-append-device-spec="target=Ascend910_9579" --vf-fusion="fusion-mode=max-parallel" --split-input-file %s | FileCheck %s

// The freeze step of vf-fusion attests input exclusivity for the in-place
// RA tree (hfusion.tree_input_reusable) at the only point where every
// consumer of the input's memory is visible: before any outlining.  Only
// op-produced exclusive roots are attested — an argument root of the kernel
// entry is a host-visible input, and a value with a consumer outside the
// reduce's own view chain is shared — both stay unattested.

// Exclusive op-produced input: the elementwise result feeds exactly one
// reduce; the attestation lands next to the selection attribute.
// CHECK: {{hfusion.re(gular|gister)_tree_reduction_selected, hfusion.tree_input_reusable}}
module {
  func.func @exclusive_input(%arg0: tensor<128x128xf32>) -> tensor<128xf32> attributes {SyncBlockLockArgIdx = 0 : i64, WorkspaceArgIdx = 1 : i64, hacc.entry, hacc.function_kind = #hacc.function_kind<DEVICE>, mix_mode = "aiv", parallel_mode = "simd"} {
    %cst = arith.constant 0.000000e+00 : f32
    %empty0 = tensor.empty() : tensor<128x128xf32>
    %t = linalg.elemwise_binary {fun = #linalg.binary_fn<add>} ins(%arg0, %arg0 : tensor<128x128xf32>, tensor<128x128xf32>) outs(%empty0 : tensor<128x128xf32>) -> tensor<128x128xf32>
    %empty1 = tensor.empty() : tensor<128xf32>
    %init = linalg.fill ins(%cst : f32) outs(%empty1 : tensor<128xf32>) -> tensor<128xf32>
    %reduced = linalg.reduce ins(%t : tensor<128x128xf32>) outs(%init : tensor<128xf32>) dimensions = [0]
      (%in: f32, %acc: f32) {
        %0 = arith.addf %in, %acc : f32
        linalg.yield %0 : f32
      }
    return %reduced : tensor<128xf32>
  }
}

// -----

// Shared input: two reduces consume the same elementwise result; the walk
// sees the sibling reduce outside each one's chain, so neither is attested.
// CHECK-NOT: hfusion.tree_input_reusable
module {
  func.func @shared_input(%arg0: tensor<128x128xf32>) -> (tensor<128xf32>, tensor<128xf32>) attributes {SyncBlockLockArgIdx = 0 : i64, WorkspaceArgIdx = 1 : i64, hacc.entry, hacc.function_kind = #hacc.function_kind<DEVICE>, mix_mode = "aiv", parallel_mode = "simd"} {
    %cst = arith.constant 0.000000e+00 : f32
    %empty0 = tensor.empty() : tensor<128x128xf32>
    %t = linalg.elemwise_binary {fun = #linalg.binary_fn<add>} ins(%arg0, %arg0 : tensor<128x128xf32>, tensor<128x128xf32>) outs(%empty0 : tensor<128x128xf32>) -> tensor<128x128xf32>
    %empty1 = tensor.empty() : tensor<128xf32>
    %init0 = linalg.fill ins(%cst : f32) outs(%empty1 : tensor<128xf32>) -> tensor<128xf32>
    %empty2 = tensor.empty() : tensor<128xf32>
    %init1 = linalg.fill ins(%cst : f32) outs(%empty2 : tensor<128xf32>) -> tensor<128xf32>
    %reduced = linalg.reduce ins(%t : tensor<128x128xf32>) outs(%init0 : tensor<128xf32>) dimensions = [0]
      (%in: f32, %acc: f32) {
        %0 = arith.addf %in, %acc : f32
        linalg.yield %0 : f32
      }
    %reduced_0 = linalg.reduce ins(%t : tensor<128x128xf32>) outs(%init1 : tensor<128xf32>) dimensions = [0]
      (%in: f32, %acc: f32) {
        %0 = arith.addf %in, %acc : f32
        linalg.yield %0 : f32
      }
    return %reduced, %reduced_0 : tensor<128xf32>, tensor<128xf32>
  }
}

// -----

// Argument root: the reduce consumes the kernel entry's argument directly —
// host-visible memory, never attested, whatever the in-function view says.
// CHECK-NOT: hfusion.tree_input_reusable
module {
  func.func @arg_root(%arg0: tensor<128x128xf32>) -> tensor<128xf32> attributes {SyncBlockLockArgIdx = 0 : i64, WorkspaceArgIdx = 1 : i64, hacc.entry, hacc.function_kind = #hacc.function_kind<DEVICE>, mix_mode = "aiv", parallel_mode = "simd"} {
    %cst = arith.constant 0.000000e+00 : f32
    %empty1 = tensor.empty() : tensor<128xf32>
    %init = linalg.fill ins(%cst : f32) outs(%empty1 : tensor<128xf32>) -> tensor<128xf32>
    %reduced = linalg.reduce ins(%arg0 : tensor<128x128xf32>) outs(%init : tensor<128xf32>) dimensions = [0]
      (%in: f32, %acc: f32) {
        %0 = arith.addf %in, %acc : f32
        linalg.yield %0 : f32
      }
    return %reduced : tensor<128xf32>
  }
}
