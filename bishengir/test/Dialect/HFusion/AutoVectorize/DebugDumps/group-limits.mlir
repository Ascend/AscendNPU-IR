// REQUIRES: asserts
// RUN: bishengir-opt %s -hfusion-auto-vectorize-v2="emit-transform-sequence=true max-fused-ops=1" \
// RUN:   -debug-only=av2-fusion-debug -o /dev/null 2>&1 | FileCheck %s --check-prefix=OPS --strict-whitespace
// RUN: bishengir-opt %s -hfusion-auto-vectorize-v2="emit-transform-sequence=true enable-vf-stack-limit=true" \
// RUN:   -debug-only=av2-fusion-debug -o /dev/null 2>&1 | FileCheck %s --check-prefix=STACK --strict-whitespace

// OPS:         {{^}}  Try to fuse Op=#2 as a sibling
// OPS:         {{^}}      Group=[#1] rejected. Reason: Operation limit reached
// OPS-NEXT:    {{^}}        Operation limit: 1{{$}}

// STACK:       {{^}}  Try to fuse Op=#2 as a sibling
// STACK:       {{^}}      Group=[#1] rejected. Reason: Vector function stack limit exceeded
// STACK-NEXT:  {{^}}        Stack slots: 52 required, 40 allowed
func.func @stack_limit(%arg0: tensor<64xi64>, %arg1: tensor<64xi64>,
                      %arg2: tensor<64xi64>, %arg3: tensor<64xi64>,
                      %arg4: tensor<64xi64>, %arg5: tensor<64xi64>)
    -> (tensor<64xi64>, tensor<64xi64>)
    attributes {hacc.entry, hacc.function_kind = #hacc.function_kind<DEVICE>} {
  %0 = tensor.empty() : tensor<64xi64>
  %1 = linalg.generic {
      indexing_maps = [affine_map<(d0)->(d0)>, affine_map<(d0)->(d0)>,
                       affine_map<(d0)->(d0)>, affine_map<(d0)->(d0)>],
      iterator_types = ["parallel"]
    } ins(%arg0, %arg1, %arg2 : tensor<64xi64>, tensor<64xi64>, tensor<64xi64>)
      outs(%0 : tensor<64xi64>) {
  ^bb0(%in: i64, %in_0: i64, %in_1: i64, %out: i64):
    %3 = arith.addi %in, %in_0 : i64
    %4 = arith.addi %3, %in_1 : i64
    linalg.yield %4 : i64
  } -> tensor<64xi64>
  %2 = linalg.generic {
      indexing_maps = [affine_map<(d0)->(d0)>, affine_map<(d0)->(d0)>,
                       affine_map<(d0)->(d0)>, affine_map<(d0)->(d0)>],
      iterator_types = ["parallel"]
    } ins(%arg3, %arg4, %arg5 : tensor<64xi64>, tensor<64xi64>, tensor<64xi64>)
      outs(%0 : tensor<64xi64>) {
  ^bb0(%in: i64, %in_0: i64, %in_1: i64, %out: i64):
    %3 = arith.addi %in, %in_0 : i64
    %4 = arith.addi %3, %in_1 : i64
    linalg.yield %4 : i64
  } -> tensor<64xi64>
  return %1, %2 : tensor<64xi64>, tensor<64xi64>
}
