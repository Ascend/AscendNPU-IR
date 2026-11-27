// RUN: bishengir-compile --force-explicit-load-transpose=true --help | FileCheck %s --check-prefix=CLI
// RUN: bishengir-opt %s --pass-pipeline='builtin.module(func.func(sink-transpose))' | FileCheck %s

// CLI: --force-explicit-load-transpose

// A non-self-inverse permutation; the inserted axes of %v are reordered.
// CHECK-LABEL: func.func @rank_four
// CHECK-NOT: linalg.transpose
// CHECK: %[[SUM:.*]] = arith.addi %arg0, %arg1 : tensor<2x3x5x7xi32>
// CHECK: %[[B:.*]] = linalg.broadcast ins(%arg2 : tensor<2x7xi32>) {{.*}}tensor<2x3x5x7xi32>) dimensions = [1, 2]
// CHECK: %[[PRODUCT:.*]] = arith.muli %[[SUM]], %[[B]] : tensor<2x3x5x7xi32>
// CHECK: %[[W:.*]] = linalg.broadcast ins(%arg3 : tensor<2x3xi32>) {{.*}}tensor<2x3x5x7xi32>) dimensions = [2, 3]
// CHECK: %[[DIFF:.*]] = arith.subi %[[PRODUCT]], %[[W]] : tensor<2x3x5x7xi32>
// CHECK: %[[T:.*]] = linalg.transpose ins(%[[DIFF]] : tensor<2x3x5x7xi32>) {{.*}} permutation = [2, 0, 3, 1]{{ *$}}
// CHECK: return %[[T]]
func.func @rank_four(%a: tensor<2x3x5x7xi32>, %b: tensor<2x3x5x7xi32>, %v: tensor<2x7xi32>, %w: tensor<2x3xi32>) -> tensor<5x2x7x3xi32> {
  %e = tensor.empty() : tensor<5x2x7x3xi32>
  %ta = linalg.transpose ins(%a : tensor<2x3x5x7xi32>) outs(%e : tensor<5x2x7x3xi32>) permutation = [2, 0, 3, 1] {implicit_load_permute}
  %tb = linalg.transpose ins(%b : tensor<2x3x5x7xi32>) outs(%e : tensor<5x2x7x3xi32>) permutation = [2, 0, 3, 1] {implicit_load_permute}
  %sum = arith.addi %ta, %tb : tensor<5x2x7x3xi32>
  %broadcast = linalg.broadcast ins(%v : tensor<2x7xi32>) outs(%e : tensor<5x2x7x3xi32>) dimensions = [0, 3]
  %product = arith.muli %sum, %broadcast : tensor<5x2x7x3xi32>
  %other = linalg.broadcast ins(%w : tensor<2x3xi32>) outs(%e : tensor<5x2x7x3xi32>) dimensions = [0, 2]
  %difference = arith.subi %product, %other : tensor<5x2x7x3xi32>
  return %difference : tensor<5x2x7x3xi32>
}

// One marked operand, dynamic extents, repeated use and a new element type.
// CHECK-LABEL: func.func @dynamic
// CHECK-NOT: linalg.transpose
// CHECK: %[[D:.*]] = arith.addf %arg0, %arg0 : tensor<?x7xf16>
// CHECK: %[[B:.*]] = linalg.broadcast {{.*}}tensor<?x7xf16>) dimensions = [0]
// CHECK: %[[P:.*]] = arith.mulf %[[D]], %[[B]] : tensor<?x7xf16>
// CHECK: %[[F:.*]] = arith.extf %[[P]] : tensor<?x7xf16> to tensor<?x7xf32>
// CHECK: %[[A:.*]] = math.absf %[[F]] : tensor<?x7xf32>
// CHECK: linalg.transpose ins(%[[A]] : tensor<?x7xf32>) {{.*}}tensor<7x?xf32>) permutation = [1, 0]
func.func @dynamic(%a: tensor<?x7xf16>, %v: tensor<7xf16>, %n: index) -> tensor<7x?xf32> {
  %e = tensor.empty(%n) : tensor<7x?xf16>
  %t = linalg.transpose ins(%a : tensor<?x7xf16>) outs(%e : tensor<7x?xf16>) permutation = [1, 0] {implicit_load_permute}
  %d = arith.addf %t, %t : tensor<7x?xf16>
  %b = linalg.broadcast ins(%v : tensor<7xf16>) outs(%e : tensor<7x?xf16>) dimensions = [1]
  %p = arith.mulf %d, %b : tensor<7x?xf16>
  %f = arith.extf %p : tensor<7x?xf16> to tensor<7x?xf32>
  %abs = math.absf %f : tensor<7x?xf32>
  return %abs : tensor<7x?xf32>
}

// An unmarked input, incompatible permutations and an external use each
// form a layout boundary, even when static sizes happen to all be equal.
// CHECK-LABEL: func.func @boundaries
// CHECK: %[[T1:.*]] = linalg.transpose {{.*}} permutation = [2, 0, 1] {{.*}}implicit_load_permute
// CHECK: %[[T2:.*]] = linalg.transpose {{.*}} permutation = [1, 2, 0] {{.*}}implicit_load_permute
// CHECK: %[[M:.*]] = arith.addf %[[T1]], %[[T2]]
// CHECK: %[[U:.*]] = linalg.transpose {{.*}} permutation = [2, 0, 1]
// CHECK: %[[N:.*]] = arith.negf %[[U]]
// CHECK: %[[S:.*]] = linalg.transpose {{.*}}implicit_load_permute
// CHECK: %[[F:.*]] = arith.negf %[[S]]
// CHECK: return %[[M]], %[[N]], %[[S]], %[[F]]
func.func @boundaries(%a: tensor<3x3x3xf32>) -> (tensor<3x3x3xf32>, tensor<3x3x3xf32>, tensor<3x3x3xf32>, tensor<3x3x3xf32>) {
  %e = tensor.empty() : tensor<3x3x3xf32>
  %t1 = linalg.transpose ins(%a : tensor<3x3x3xf32>) outs(%e : tensor<3x3x3xf32>) permutation = [2, 0, 1] {implicit_load_permute}
  %t2 = linalg.transpose ins(%a : tensor<3x3x3xf32>) outs(%e : tensor<3x3x3xf32>) permutation = [1, 2, 0] {implicit_load_permute}
  %m = arith.addf %t1, %t2 : tensor<3x3x3xf32>
  %u = linalg.transpose ins(%a : tensor<3x3x3xf32>) outs(%e : tensor<3x3x3xf32>) permutation = [2, 0, 1]
  %n = arith.negf %u : tensor<3x3x3xf32>
  %shared = linalg.transpose ins(%a : tensor<3x3x3xf32>) outs(%e : tensor<3x3x3xf32>) permutation = [2, 0, 1] {implicit_load_permute}
  %f = arith.negf %shared : tensor<3x3x3xf32>
  return %m, %n, %shared, %f : tensor<3x3x3xf32>, tensor<3x3x3xf32>, tensor<3x3x3xf32>, tensor<3x3x3xf32>
}

// Remapping the inserted axis alone would silently transpose the bias.
// CHECK-LABEL: func.func @reordered_bias
// CHECK: %[[T:.*]] = linalg.transpose {{.*}}implicit_load_permute
// CHECK: %[[B:.*]] = linalg.broadcast {{.*}} dimensions = [2]
// CHECK: arith.addf %[[T]], %[[B]] : tensor<5x7x2xf32>
func.func @reordered_bias(%a: tensor<7x2x5xf32>, %bias: tensor<5x7xf32>) -> tensor<5x7x2xf32> {
  %e = tensor.empty() : tensor<5x7x2xf32>
  %t = linalg.transpose ins(%a : tensor<7x2x5xf32>) outs(%e : tensor<5x7x2xf32>) permutation = [2, 0, 1] {implicit_load_permute}
  %b = linalg.broadcast ins(%bias : tensor<5x7xf32>) outs(%e : tensor<5x7x2xf32>) dimensions = [2]
  %z = arith.addf %t, %b : tensor<5x7x2xf32>
  return %z : tensor<5x7x2xf32>
}

// Both branches consume the same square and bias. Rebuild each once and share
// the single exit transpose, including multiple logical uses of that exit.
// CHECK-LABEL: func.func @diamond
// CHECK-NOT: linalg.transpose
// CHECK: %[[S:.*]] = arith.mulf %arg0, %arg0 : tensor<2x7xf32>
// CHECK: %[[B:.*]] = linalg.broadcast {{.*}}tensor<2x7xf32>) dimensions = [0]
// CHECK: %[[L:.*]] = arith.subf %[[S]], %[[B]] : tensor<2x7xf32>
// CHECK: %[[R:.*]] = arith.addf %[[S]], %[[B]] : tensor<2x7xf32>
// CHECK: %[[JOIN:.*]] = arith.mulf %[[L]], %[[R]] : tensor<2x7xf32>
// CHECK: %[[RESTORED:.*]] = linalg.transpose ins(%[[JOIN]] : tensor<2x7xf32>)
// CHECK: return %[[RESTORED]], %[[RESTORED]]
func.func @diamond(%x: tensor<2x7xf32>, %bias: tensor<7xf32>) -> (tensor<7x2xf32>, tensor<7x2xf32>) {
  %empty = tensor.empty() : tensor<7x2xf32>
  %t = linalg.transpose ins(%x : tensor<2x7xf32>) outs(%empty : tensor<7x2xf32>) permutation = [1, 0] {implicit_load_permute}
  %sq = arith.mulf %t, %t : tensor<7x2xf32>
  %b = linalg.broadcast ins(%bias : tensor<7xf32>) outs(%empty : tensor<7x2xf32>) dimensions = [1]
  %l = arith.subf %sq, %b : tensor<7x2xf32>
  %r = arith.addf %sq, %b : tensor<7x2xf32>
  %y = arith.mulf %l, %r : tensor<7x2xf32>
  return %y, %y : tensor<7x2xf32>, tensor<7x2xf32>
}

// A late raw tensor input vetoes the *entire* component, including its
// otherwise eligible prefix and the sibling that depends only on its root.
// CHECK-LABEL: func.func @bad_leaf
// CHECK: %[[T:.*]] = linalg.transpose {{.*}}implicit_load_permute
// CHECK: %[[P:.*]] = arith.negf %[[T]] : tensor<7x2xf32>
// CHECK: %[[L:.*]] = math.absf %[[P]] : tensor<7x2xf32>
// CHECK: %[[R:.*]] = arith.addf %[[P]], %arg1 : tensor<7x2xf32>
// CHECK: arith.subf %[[L]], %[[R]] : tensor<7x2xf32>
func.func @bad_leaf(%x: tensor<2x7xf32>, %raw: tensor<7x2xf32>) -> tensor<7x2xf32> {
  %empty = tensor.empty() : tensor<7x2xf32>
  %t = linalg.transpose ins(%x : tensor<2x7xf32>) outs(%empty : tensor<7x2xf32>) permutation = [1, 0] {implicit_load_permute}
  %p = arith.negf %t : tensor<7x2xf32>
  %l = math.absf %p : tensor<7x2xf32>
  %r = arith.addf %p, %raw : tensor<7x2xf32>
  %y = arith.subf %l, %r : tensor<7x2xf32>
  return %y : tensor<7x2xf32>
}

// With two independent live-outs, restoring both still removes two input
// transposes. Do not restore the common intermediate between the branches.
// CHECK-LABEL: func.func @two_exits
// CHECK-NOT: linalg.transpose
// CHECK: %[[P:.*]] = arith.addf %arg0, %arg1 : tensor<2x7xf32>
// CHECK: %[[L:.*]] = arith.subf %[[P]], %arg2 : tensor<2x7xf32>
// CHECK: %[[TL:.*]] = linalg.transpose ins(%[[L]] : tensor<2x7xf32>)
// CHECK: %[[R:.*]] = arith.mulf %[[P]], %arg3 : tensor<2x7xf32>
// CHECK: %[[TR:.*]] = linalg.transpose ins(%[[R]] : tensor<2x7xf32>)
// CHECK: return %[[TL]], %[[TR]]
func.func @two_exits(%a: tensor<2x7xf32>, %b: tensor<2x7xf32>, %c: tensor<2x7xf32>, %d: tensor<2x7xf32>) -> (tensor<7x2xf32>,tensor<7x2xf32>) {
  %e = tensor.empty() : tensor<7x2xf32>
  %ta = linalg.transpose ins(%a : tensor<2x7xf32>) outs(%e : tensor<7x2xf32>) permutation = [1, 0] {implicit_load_permute}
  %tb = linalg.transpose ins(%b : tensor<2x7xf32>) outs(%e : tensor<7x2xf32>) permutation = [1, 0] {implicit_load_permute}
  %p = arith.addf %ta, %tb : tensor<7x2xf32>
  %tc = linalg.transpose ins(%c : tensor<2x7xf32>) outs(%e : tensor<7x2xf32>) permutation = [1, 0] {implicit_load_permute}
  %l = arith.subf %p, %tc : tensor<7x2xf32>
  %td = linalg.transpose ins(%d : tensor<2x7xf32>) outs(%e : tensor<7x2xf32>) permutation = [1, 0] {implicit_load_permute}
  %r = arith.mulf %p, %td : tensor<7x2xf32>
  return %l, %r : tensor<7x2xf32>, tensor<7x2xf32>
}

// A common cut before the fork costs one transpose. Pushing through both
// leaves independently would require two.
// CHECK-LABEL: func.func @shared_exit
// CHECK-NOT: linalg.transpose
// CHECK: %[[P:.*]] = arith.addf %arg0, %arg1 : tensor<2x7xf32>
// CHECK: %[[T:.*]] = linalg.transpose ins(%[[P]] : tensor<2x7xf32>)
// CHECK: %[[L:.*]] = arith.negf %[[T]] : tensor<7x2xf32>
// CHECK: %[[R:.*]] = math.absf %[[T]] : tensor<7x2xf32>
// CHECK: return %[[L]], %[[R]]
func.func @shared_exit(%a: tensor<2x7xf32>, %b: tensor<2x7xf32>) -> (tensor<7x2xf32>,tensor<7x2xf32>) {
  %e = tensor.empty() : tensor<7x2xf32>
  %ta = linalg.transpose ins(%a : tensor<2x7xf32>) outs(%e : tensor<7x2xf32>) permutation = [1, 0] {implicit_load_permute}
  %tb = linalg.transpose ins(%b : tensor<2x7xf32>) outs(%e : tensor<7x2xf32>) permutation = [1, 0] {implicit_load_permute}
  %p = arith.addf %ta, %tb : tensor<7x2xf32>
  %l = arith.negf %p : tensor<7x2xf32>
  %r = math.absf %p : tensor<7x2xf32>
  return %l, %r : tensor<7x2xf32>, tensor<7x2xf32>
}

// One boundary input may be another's destination. Erase them in reverse block
// order so a chain of any length is cleaned up in a single sweep, and so the
// result does not depend on which operand discover() met first.
// CHECK-LABEL: func.func @init_chain
// CHECK-NOT: implicit_load_permute
// CHECK: %[[S:.*]] = arith.addf %arg0, %arg1 : tensor<2x3xf32>
// CHECK: %[[T:.*]] = arith.addf %[[S]], %arg2 : tensor<2x3xf32>
// CHECK: linalg.transpose ins(%[[T]] : tensor<2x3xf32>)
func.func @init_chain(%a: tensor<2x3xf32>, %b: tensor<2x3xf32>, %c: tensor<2x3xf32>,
                      %e: tensor<3x2xf32>) -> tensor<3x2xf32> {
  %t1 = linalg.transpose ins(%a : tensor<2x3xf32>) outs(%e : tensor<3x2xf32>) permutation = [1, 0] {implicit_load_permute}
  %t2 = linalg.transpose ins(%b : tensor<2x3xf32>) outs(%t1 : tensor<3x2xf32>) permutation = [1, 0] {implicit_load_permute}
  %t3 = linalg.transpose ins(%c : tensor<2x3xf32>) outs(%t2 : tensor<3x2xf32>) permutation = [1, 0] {implicit_load_permute}
  %z = arith.addf %t1, %t2 : tensor<3x2xf32>
  %w = arith.addf %z, %t3 : tensor<3x2xf32>
  return %w : tensor<3x2xf32>
}

// rewrite() clones in block order, which is a valid schedule only where a
// definition precedes its uses. A graph region may place a use first, so leave
// such a component alone rather than cloning against a half-filled mapping.
// CHECK-LABEL: func.func @graph_region
// CHECK: ml_program.subgraph @g
// CHECK-NEXT: %[[T:.*]] = linalg.transpose {{.*}}implicit_load_permute
// CHECK-NEXT: %[[Q:.*]] = arith.addi %[[P:.*]], %[[T]]
// CHECK-NEXT: %[[P]] = arith.muli %[[T]], %[[T]]
// CHECK-NEXT: ml_program.output %[[Q]]
func.func @graph_region() {
  builtin.module {
    ml_program.subgraph @g(%a: tensor<2x3xi32>, %e: tensor<3x2xi32>) -> tensor<3x2xi32> {
      %t = linalg.transpose ins(%a : tensor<2x3xi32>) outs(%e : tensor<3x2xi32>) permutation = [1, 0] {implicit_load_permute}
      %q = arith.addi %p, %t : tensor<3x2xi32>
      %p = arith.muli %t, %t : tensor<3x2xi32>
      ml_program.output %q : tensor<3x2xi32>
    }
  }
  return
}
