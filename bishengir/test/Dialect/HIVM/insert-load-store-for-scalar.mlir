// RUN: bishengir-opt -hivm-insert-load-store-for-scalar %s -split-input-file -verify-diagnostics --canonicalize-ext | FileCheck %s

// CHECK-LABEL: @extract_i1_for_cube_init
// CHECK: tensor.extract
// CHECK-SAME: tensor<16x16xi1>
// CHECK: hivm.hir.store
// CHECK-SAME: tensor<1xi8>
// CHECK-SAME: "hivm.inserted-store"
// CHECK: DuplicateTensorExtractForCube::replacementLabel
// CHECK: hivm.hir.mmadL1
func.func @extract_i1_for_cube_init(
    %arg0: tensor<16x16xf16>, %arg1: tensor<16x16xf16>,
    %lhs: tensor<16x16xf16>, %rhs: tensor<16x16xf16>,
    %out: memref<16x16xf32>) {
  %c0 = arith.constant 0 : index
  %c16 = arith.constant 16 : index
  %cmp_empty = tensor.empty() : tensor<16x16xi1>
  %cmp = hivm.hir.vcmp ins(%arg0, %arg1 : tensor<16x16xf16>, tensor<16x16xf16>) outs(%cmp_empty : tensor<16x16xi1>) compare_mode = <lt> -> tensor<16x16xi1>
  %cond = tensor.extract %cmp[%c0, %c0] {hivm.tcore_type = #hivm.tcore_type<VECTOR>} : tensor<16x16xi1>
  %cube_empty = tensor.empty() : tensor<16x16xf32>
  %res = hivm.hir.mmadL1 ins(%lhs, %rhs, %cond, %c16, %c16, %c16 : tensor<16x16xf16>, tensor<16x16xf16>, i1, index, index, index) outs(%cube_empty : tensor<16x16xf32>) -> tensor<16x16xf32>
  hivm.hir.store ins(%res : tensor<16x16xf32>) outs(%out : memref<16x16xf32>)
  return
}
// -----

// CHECK-LABEL: @extract_for_index_use
// CHECK: %[[EXTRACT:.*]] = tensor.extract
// CHECK-SAME: tensor<16xi64>
// CHECK: %[[IDX:.*]] = arith.index_cast %[[EXTRACT]]
// CHECK-SAME: i64 to index
// CHECK-NOT: inserted-store
// CHECK: memref.load %{{.*}}[%[[IDX]]]
// CHECK-SAME: memref<16xf32>
func.func @extract_for_index_use(
    %indices: tensor<16xi64>, %data: memref<16xf32>,
    %lhs: tensor<16x16xf32>, %rhs: tensor<16x16xf32>,
    %out: memref<16x16xf32>) -> f32 {
  %c0 = arith.constant 0 : index
  %c16 = arith.constant 16 : index
  %true = arith.constant true
  %cube_empty = tensor.empty() : tensor<16x16xf32>
  %res = hivm.hir.mmadL1 ins(%lhs, %rhs, %true, %c16, %c16, %c16 : tensor<16x16xf32>, tensor<16x16xf32>, i1, index, index, index) outs(%cube_empty : tensor<16x16xf32>) -> tensor<16x16xf32>
  hivm.hir.store ins(%res : tensor<16x16xf32>) outs(%out : memref<16x16xf32>)
  %raw_index = tensor.extract %indices[%c0] : tensor<16xi64>
  %idx = arith.index_cast %raw_index : i64 to index
  %value = memref.load %data[%idx] : memref<16xf32>
  return %value : f32
}

// -----

// CHECK-LABEL: @extract_i1_direct_load_for_cube_init
// CHECK: bufferization.to_tensor
// CHECK: tensor.extract
// CHECK-SAME: tensor<16x16xi1>
// CHECK: hivm.hir.mmadL1
func.func @extract_i1_direct_load_for_cube_init(
    %src: memref<16x16xi1>, %lhs: tensor<16x16xf16>, %rhs: tensor<16x16xf16>,
    %out: memref<16x16xf32>) {
  %c0 = arith.constant 0 : index
  %c16 = arith.constant 16 : index
  %alloc = memref.alloc() : memref<16x16xi1>
  hivm.hir.load ins(%src : memref<16x16xi1>) outs(%alloc : memref<16x16xi1>)
  %tensor = bufferization.to_tensor %alloc restrict writable : memref<16x16xi1>
  %cond = tensor.extract %tensor[%c0, %c0] {hivm.tcore_type = #hivm.tcore_type<VECTOR>} : tensor<16x16xi1>
  %cube_empty = tensor.empty() : tensor<16x16xf32>
  %res = hivm.hir.mmadL1 ins(%lhs, %rhs, %cond, %c16, %c16, %c16 : tensor<16x16xf16>, tensor<16x16xf16>, i1, index, index, index) outs(%cube_empty : tensor<16x16xf32>) -> tensor<16x16xf32>
  hivm.hir.store ins(%res : tensor<16x16xf32>) outs(%out : memref<16x16xf32>)
  return
}

// -----

// CHECK-LABEL: @extract_for_while_condition
// CHECK: scf.while (%[[COND:[^ ]+]] =
// CHECK: scf.condition(%[[COND]])
// CHECK: %[[SRC:.*]] = tensor.extract
// CHECK: %[[BYTE:.*]] = arith.extui %[[SRC]] : i1 to i8
// CHECK: %[[WS:.*]] = memref_ext.alloc_workspace() : memref<1xi8>
// CHECK: %[[DST:.*]] = bufferization.to_tensor %[[WS]]
// CHECK: %[[EMPTY:.*]] = tensor.empty() : tensor<1xi8>
// CHECK: %[[PACK:.*]] = tensor.insert %[[BYTE]] into %[[EMPTY]]
// CHECK: %[[STORE:.*]] = hivm.hir.store ins(%[[PACK]] : tensor<1xi8>) outs(%[[DST]] : tensor<1xi8>) {"hivm.inserted-store"}
// CHECK: annotation.mark %[[STORE]] {hivm.tcore_type = #hivm.tcore_type<VECTOR>}
// CHECK: %[[READ:.*]] = tensor.extract %[[STORE]][{{.*}}] {"DuplicateTensorExtractForCube::newExtractLabel"
// CHECK: %[[FLAG:.*]] = arith.trunci %[[READ]] : i8 to i1
// CHECK: annotation.mark %[[SRC]] {"DuplicateTensorExtractForCube::replacementLabel" = 1 : i32} keys = [] values = [%[[FLAG]] : i1]
// CHECK: scf.yield %[[SRC]] : i1
module attributes {hacc.target = #hacc.target<"Ascend950">} {
  func.func @extract_for_while_condition(
      %flags: tensor<16x16xf16>, %lhs: tensor<16x16xf16>, %rhs: tensor<16x16xf16>,
      %out: memref<16x16xf32>, %initial: i1) {
    %c0 = arith.constant 0 : index
    %c16 = arith.constant 16 : index
    %true = arith.constant true
    %empty = tensor.empty() : tensor<16x16xf32>
    %result = scf.while (%flag = %initial) : (i1) -> i1 {
      scf.condition(%flag) %flag : i1
    } do {
    ^bb0(%flag: i1):
      %res = hivm.hir.mmadL1 ins(%lhs, %rhs, %true, %c16, %c16, %c16 : tensor<16x16xf16>, tensor<16x16xf16>, i1, index, index, index) outs(%empty : tensor<16x16xf32>) -> tensor<16x16xf32>
      hivm.hir.store ins(%res : tensor<16x16xf32>) outs(%out : memref<16x16xf32>)
      %tmp = tensor.empty() : tensor<16x16xi1>
      %copy = hivm.hir.vcmp ins(%flags, %lhs : tensor<16x16xf16>, tensor<16x16xf16>) outs(%tmp : tensor<16x16xi1>) compare_mode = <lt> -> tensor<16x16xi1>
      %next = tensor.extract %copy[%c0, %c0] {hivm.tcore_type = #hivm.tcore_type<VECTOR>} : tensor<16x16xi1>
      scf.yield %next : i1
    }
    return
  }
}

// -----

// CHECK-LABEL: @while_forward_to_body
// CHECK: scf.while
// CHECK: %[[SRC:.*]] = tensor.extract
// CHECK: %[[BYTE:.*]] = arith.extui %[[SRC]] : i1 to i8
// CHECK: %[[WS:.*]] = memref_ext.alloc_workspace() : memref<1xi8>
// CHECK: %[[DST:.*]] = bufferization.to_tensor %[[WS]]
// CHECK: %[[EMPTY:.*]] = tensor.empty() : tensor<1xi8>
// CHECK: %[[PACK:.*]] = tensor.insert %[[BYTE]] into %[[EMPTY]]
// CHECK: %[[STORE:.*]] = hivm.hir.store ins(%[[PACK]] : tensor<1xi8>) outs(%[[DST]] : tensor<1xi8>) {"hivm.inserted-store"}
// CHECK: annotation.mark %[[STORE]] {hivm.tcore_type = #hivm.tcore_type<VECTOR>}
// CHECK: %[[READ:.*]] = tensor.extract %[[STORE]][{{.*}}] {"DuplicateTensorExtractForCube::newExtractLabel"
// CHECK: %[[FLAG:.*]] = arith.trunci %[[READ]] : i8 to i1
// CHECK: annotation.mark %[[SRC]] {"DuplicateTensorExtractForCube::replacementLabel" = 1 : i32} keys = [] values = [%[[FLAG]] : i1]
// CHECK: scf.condition({{.*}}) %{{[^,]+}}, %[[SRC]] : index, i1
// CHECK: ^bb0(%{{[^:]+}}: index, %[[BODY:[^:]+]]: i1):
// CHECK: hivm.hir.mmadL1 ins(%{{[^,]+}}, %{{[^,]+}}, %[[BODY]],
module attributes {hacc.target = #hacc.target<"Ascend950">} {
  func.func @while_forward_to_body(
      %src: memref<16x16xi1>, %lhs: tensor<16x16xf16>, %rhs: tensor<16x16xf16>,
      %out: memref<16x16xf32>, %initial: i1, %limit: index) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c16 = arith.constant 16 : index
    %empty = tensor.empty() : tensor<16x16xf32>
    %r:2 = scf.while (%i = %c0, %carry = %initial) : (index, i1) -> (index, i1) {
      %run = arith.cmpi ult, %i, %limit : index
      %flags = bufferization.to_tensor %src restrict writable : memref<16x16xi1>
      %next = tensor.extract %flags[%c0, %c0] {hivm.tcore_type = #hivm.tcore_type<VECTOR>} : tensor<16x16xi1>
      scf.condition(%run) %i, %next : index, i1
    } do {
    ^bb0(%j: index, %flag: i1):
      %res = hivm.hir.mmadL1 ins(%lhs, %rhs, %flag, %c16, %c16, %c16 : tensor<16x16xf16>, tensor<16x16xf16>, i1, index, index, index) outs(%empty : tensor<16x16xf32>) -> tensor<16x16xf32>
      hivm.hir.store ins(%res : tensor<16x16xf32>) outs(%out : memref<16x16xf32>)
      %k = arith.addi %j, %c1 : index
      scf.yield %k, %initial : index, i1
    }
    return
  }
}

// -----

// CHECK-LABEL: @while_forward_to_result
// CHECK: %[[LOOP:.*]]:2 = scf.while
// CHECK: %[[SRC:.*]] = tensor.extract
// CHECK: %[[BYTE:.*]] = arith.extui %[[SRC]] : i1 to i8
// CHECK: %[[WS:.*]] = memref_ext.alloc_workspace() : memref<1xi8>
// CHECK: %[[DST:.*]] = bufferization.to_tensor %[[WS]]
// CHECK: %[[EMPTY:.*]] = tensor.empty() : tensor<1xi8>
// CHECK: %[[PACK:.*]] = tensor.insert %[[BYTE]] into %[[EMPTY]]
// CHECK: %[[STORE:.*]] = hivm.hir.store ins(%[[PACK]] : tensor<1xi8>) outs(%[[DST]] : tensor<1xi8>) {"hivm.inserted-store"}
// CHECK: annotation.mark %[[STORE]] {hivm.tcore_type = #hivm.tcore_type<VECTOR>}
// CHECK: %[[READ:.*]] = tensor.extract %[[STORE]][{{.*}}] {"DuplicateTensorExtractForCube::newExtractLabel"
// CHECK: %[[FLAG:.*]] = arith.trunci %[[READ]] : i8 to i1
// CHECK: annotation.mark %[[SRC]] {"DuplicateTensorExtractForCube::replacementLabel" = 1 : i32} keys = [] values = [%[[FLAG]] : i1]
// CHECK: scf.condition({{.*}}) %{{[^,]+}}, %[[SRC]] : index, i1
// CHECK: hivm.hir.mmadL1 ins(%{{[^,]+}}, %{{[^,]+}}, %[[LOOP]]#1,
module attributes {hacc.target = #hacc.target<"Ascend950">} {
  func.func @while_forward_to_result(
      %src: memref<16x16xi1>, %lhs: tensor<16x16xf16>, %rhs: tensor<16x16xf16>,
      %out: memref<16x16xf32>, %initial: i1, %limit: index) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c16 = arith.constant 16 : index
    %empty = tensor.empty() : tensor<16x16xf32>
    %r:2 = scf.while (%i = %c0, %carry = %initial) : (index, i1) -> (index, i1) {
      %run = arith.cmpi ult, %i, %limit : index
      %flags = bufferization.to_tensor %src restrict writable : memref<16x16xi1>
      %next = tensor.extract %flags[%c0, %c0] {hivm.tcore_type = #hivm.tcore_type<VECTOR>} : tensor<16x16xi1>
      scf.condition(%run) %i, %next : index, i1
    } do {
    ^bb0(%j: index, %flag: i1):
      %k = arith.addi %j, %c1 : index
      scf.yield %k, %initial : index, i1
    }
    %res = hivm.hir.mmadL1 ins(%lhs, %rhs, %r#1, %c16, %c16, %c16 : tensor<16x16xf16>, tensor<16x16xf16>, i1, index, index, index) outs(%empty : tensor<16x16xf32>) -> tensor<16x16xf32>
    hivm.hir.store ins(%res : tensor<16x16xf32>) outs(%out : memref<16x16xf32>)
    return
  }
}

// -----

// The pass conservatively stages the yielded flag because the cube consumes
// the loop result at the same position. The condition forwards %initial.
// CHECK-LABEL: @while_unrelated_yield
// CHECK-SAME: %[[INITIAL:[[:alnum:]_]+]]: i1
// CHECK: %[[SRC:.*]] = tensor.extract
// CHECK: %[[BYTE:.*]] = arith.extui %[[SRC]] : i1 to i8
// CHECK: %[[WS:.*]] = memref_ext.alloc_workspace() : memref<1xi8>
// CHECK: %[[DST:.*]] = bufferization.to_tensor %[[WS]]
// CHECK: %[[PACK:.*]] = tensor.insert %[[BYTE]]
// CHECK: %[[STORE:.*]] = hivm.hir.store ins(%[[PACK]] : tensor<1xi8>) outs(%[[DST]] : tensor<1xi8>) {"hivm.inserted-store"}
// CHECK: %[[READ:.*]] = tensor.extract %[[STORE]]
// CHECK-SAME: "DuplicateTensorExtractForCube::newExtractLabel"
// CHECK: %[[FLAG:.*]] = arith.trunci %[[READ]] : i8 to i1
// CHECK: annotation.mark %[[SRC]] {"DuplicateTensorExtractForCube::replacementLabel"
// CHECK-SAME: values = [%[[FLAG]] : i1]
// CHECK: hivm.hir.mmadL1 ins(%{{[^,]+}}, %{{[^,]+}}, %[[INITIAL]],
// CHECK: return
func.func @while_unrelated_yield(
    %src: memref<16x16xi1>, %lhs: tensor<16x16xf16>, %rhs: tensor<16x16xf16>,
    %out: memref<16x16xf32>, %initial: i1, %limit: index) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c16 = arith.constant 16 : index
  %empty = tensor.empty() : tensor<16x16xf32>
  %r:2 = scf.while (%i = %c0, %carry = %initial) : (index, i1) -> (index, i1) {
    %run = arith.cmpi ult, %i, %limit : index
    scf.condition(%run) %i, %initial : index, i1
  } do {
  ^bb0(%j: index, %flag: i1):
    %flags = bufferization.to_tensor %src restrict writable : memref<16x16xi1>
    %next = tensor.extract %flags[%c0, %c0] {hivm.tcore_type = #hivm.tcore_type<VECTOR>} : tensor<16x16xi1>
    %k = arith.addi %j, %c1 : index
    scf.yield %k, %next : index, i1
  }
  %res = hivm.hir.mmadL1 ins(%lhs, %rhs, %r#1, %c16, %c16, %c16 : tensor<16x16xf16>, tensor<16x16xf16>, i1, index, index, index) outs(%empty : tensor<16x16xf32>) -> tensor<16x16xf32>
  hivm.hir.store ins(%res : tensor<16x16xf32>) outs(%out : memref<16x16xf32>)
  return
}

// -----

// CHECK-LABEL: @for_yield_to_iter_arg
// CHECK: scf.for {{.*}} iter_args(%[[ITER:[^ ]+]] =
// CHECK: hivm.hir.mmadL1 ins(%{{[^,]+}}, %{{[^,]+}}, %[[ITER]],
// CHECK: %[[SRC:.*]] = tensor.extract
// CHECK: %[[BYTE:.*]] = arith.extui %[[SRC]] : i1 to i8
// CHECK: %[[WS:.*]] = memref_ext.alloc_workspace() : memref<1xi8>
// CHECK: %[[DST:.*]] = bufferization.to_tensor %[[WS]]
// CHECK: %[[EMPTY:.*]] = tensor.empty() : tensor<1xi8>
// CHECK: %[[PACK:.*]] = tensor.insert %[[BYTE]] into %[[EMPTY]]
// CHECK: %[[STORE:.*]] = hivm.hir.store ins(%[[PACK]] : tensor<1xi8>) outs(%[[DST]] : tensor<1xi8>) {"hivm.inserted-store"}
// CHECK: annotation.mark %[[STORE]] {hivm.tcore_type = #hivm.tcore_type<VECTOR>}
// CHECK: %[[READ:.*]] = tensor.extract %[[STORE]][{{.*}}] {"DuplicateTensorExtractForCube::newExtractLabel"
// CHECK: %[[FLAG:.*]] = arith.trunci %[[READ]] : i8 to i1
// CHECK: annotation.mark %[[SRC]] {"DuplicateTensorExtractForCube::replacementLabel" = 1 : i32} keys = [] values = [%[[FLAG]] : i1]
// CHECK: scf.yield %[[SRC]] : i1
func.func @for_yield_to_iter_arg(
    %src: memref<16x16xi1>, %lhs: tensor<16x16xf16>, %rhs: tensor<16x16xf16>,
    %out: memref<16x16xf32>, %initial: i1, %limit: index) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c16 = arith.constant 16 : index
  %empty = tensor.empty() : tensor<16x16xf32>
  %r = scf.for %i = %c0 to %limit step %c1 iter_args(%flag = %initial) -> i1 {
    %res = hivm.hir.mmadL1 ins(%lhs, %rhs, %flag, %c16, %c16, %c16 : tensor<16x16xf16>, tensor<16x16xf16>, i1, index, index, index) outs(%empty : tensor<16x16xf32>) -> tensor<16x16xf32>
    hivm.hir.store ins(%res : tensor<16x16xf32>) outs(%out : memref<16x16xf32>)
    %flags = bufferization.to_tensor %src restrict writable : memref<16x16xi1>
    %next = tensor.extract %flags[%c0, %c0] {hivm.tcore_type = #hivm.tcore_type<VECTOR>} : tensor<16x16xi1>
    scf.yield %next : i1
  }
  return
}

// -----

// CHECK-LABEL: @for_yield_to_result
// CHECK: %[[LOOP:.*]] = scf.for
// CHECK: %[[SRC:.*]] = tensor.extract
// CHECK: %[[BYTE:.*]] = arith.extui %[[SRC]] : i1 to i8
// CHECK: %[[WS:.*]] = memref_ext.alloc_workspace() : memref<1xi8>
// CHECK: %[[DST:.*]] = bufferization.to_tensor %[[WS]]
// CHECK: %[[EMPTY:.*]] = tensor.empty() : tensor<1xi8>
// CHECK: %[[PACK:.*]] = tensor.insert %[[BYTE]] into %[[EMPTY]]
// CHECK: %[[STORE:.*]] = hivm.hir.store ins(%[[PACK]] : tensor<1xi8>) outs(%[[DST]] : tensor<1xi8>) {"hivm.inserted-store"}
// CHECK: annotation.mark %[[STORE]] {hivm.tcore_type = #hivm.tcore_type<VECTOR>}
// CHECK: %[[READ:.*]] = tensor.extract %[[STORE]][{{.*}}] {"DuplicateTensorExtractForCube::newExtractLabel"
// CHECK: %[[FLAG:.*]] = arith.trunci %[[READ]] : i8 to i1
// CHECK: annotation.mark %[[SRC]] {"DuplicateTensorExtractForCube::replacementLabel" = 1 : i32} keys = [] values = [%[[FLAG]] : i1]
// CHECK: scf.yield %[[SRC]] : i1
// CHECK: hivm.hir.mmadL1 ins(%{{[^,]+}}, %{{[^,]+}}, %[[LOOP]],
func.func @for_yield_to_result(
    %src: memref<16x16xi1>, %lhs: tensor<16x16xf16>, %rhs: tensor<16x16xf16>,
    %out: memref<16x16xf32>, %initial: i1, %limit: index) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c16 = arith.constant 16 : index
  %empty = tensor.empty() : tensor<16x16xf32>
  %r = scf.for %i = %c0 to %limit step %c1 iter_args(%flag = %initial) -> i1 {
    %flags = bufferization.to_tensor %src restrict writable : memref<16x16xi1>
    %next = tensor.extract %flags[%c0, %c0] {hivm.tcore_type = #hivm.tcore_type<VECTOR>} : tensor<16x16xi1>
    scf.yield %next : i1
  }
  %res = hivm.hir.mmadL1 ins(%lhs, %rhs, %r, %c16, %c16, %c16 : tensor<16x16xf16>, tensor<16x16xf16>, i1, index, index, index) outs(%empty : tensor<16x16xf32>) -> tensor<16x16xf32>
  hivm.hir.store ins(%res : tensor<16x16xf32>) outs(%out : memref<16x16xf32>)
  return
}

// -----

// A cube operation after the loop does not depend on its predicate.
// CHECK-LABEL: @while_predicate_without_cube_body
// CHECK: %[[PRED:.*]] = tensor.extract
// CHECK-NOT: hivm.inserted-store
// CHECK: scf.condition(%[[PRED]])
// CHECK: hivm.hir.mmadL1
module attributes {hacc.target = #hacc.target<"Ascend950">} {
  func.func @while_predicate_without_cube_body(
      %src: memref<16xi1>, %lhs: tensor<16x16xf16>, %rhs: tensor<16x16xf16>,
      %out: memref<16x16xf32>, %initial: index, %init_acc: i1) -> index {
    %c1 = arith.constant 1 : index
    %c16 = arith.constant 16 : index
    %r = scf.while (%i = %initial) : (index) -> index {
      %flags = bufferization.to_tensor %src restrict : memref<16xi1>
      %run = tensor.extract %flags[%i] {hivm.tcore_type = #hivm.tcore_type<VECTOR>} : tensor<16xi1>
      scf.condition(%run) %i : index
    } do {
    ^bb0(%j: index):
      %next = arith.addi %j, %c1 : index
      scf.yield %next : index
    }
    %empty = tensor.empty() : tensor<16x16xf32>
    %res = hivm.hir.mmadL1 ins(%lhs, %rhs, %init_acc, %c16, %c16, %c16 : tensor<16x16xf16>, tensor<16x16xf16>, i1, index, index, index) outs(%empty : tensor<16x16xf32>) -> tensor<16x16xf32>
    hivm.hir.store ins(%res : tensor<16x16xf32>) outs(%out : memref<16x16xf32>)
    return %r : index
  }
}

// -----

// Only the first forwarded flag feeds the cube operation. The extracted
// second flag reaches the scalar return through the other result.
// CHECK-LABEL: @while_forward_unrelated_flag
// CHECK: %[[FLAG:.*]] = tensor.extract
// CHECK-NOT: hivm.inserted-store
// CHECK: scf.condition({{.*}}) %[[FLAG]] : i1
// CHECK: hivm.hir.mmadL1
module attributes {hacc.target = #hacc.target<"Ascend950">} {
  func.func @while_forward_unrelated_flag(
      %src: memref<16xi1>, %lhs: tensor<16x16xf16>, %rhs: tensor<16x16xf16>,
      %out: memref<16x16xf32>, %run: i1, %init_acc: i1) -> i1 {
    %c0 = arith.constant 0 : index
    %c16 = arith.constant 16 : index
    %false = arith.constant false
    %empty = tensor.empty() : tensor<16x16xf32>
    %r:2 = scf.while (%again = %run) : (i1) -> (i1, i1) {
      %flags = bufferization.to_tensor %src restrict : memref<16xi1>
      %flag = tensor.extract %flags[%c0] {hivm.tcore_type = #hivm.tcore_type<VECTOR>} : tensor<16xi1>
      scf.condition(%again) %init_acc, %flag : i1, i1
    } do {
    ^bb0(%acc: i1, %unused: i1):
      %res = hivm.hir.mmadL1 ins(%lhs, %rhs, %acc, %c16, %c16, %c16 : tensor<16x16xf16>, tensor<16x16xf16>, i1, index, index, index) outs(%empty : tensor<16x16xf32>) -> tensor<16x16xf32>
      hivm.hir.store ins(%res : tensor<16x16xf32>) outs(%out : memref<16x16xf32>)
      scf.yield %false : i1
    }
    return %r#1 : i1
  }
}

// -----

// CHECK-LABEL: @for_yield_with_independent_cube
// CHECK-NOT: memref_ext.alloc_workspace
// CHECK: return
module attributes {hacc.target = #hacc.target<"Ascend950">} {
  func.func @for_yield_with_independent_cube(
      %src: memref<16x16xi1>, %lhs: tensor<16x16xf16>, %rhs: tensor<16x16xf16>,
      %out: memref<16x16xf32>, %initial: i1, %limit: index) -> i1 {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c16 = arith.constant 16 : index
    %empty = tensor.empty() : tensor<16x16xf32>
    %r = scf.for %i = %c0 to %limit step %c1 iter_args(%flag = %initial) -> i1 {
      %res = hivm.hir.mmadL1 ins(%lhs, %rhs, %initial, %c16, %c16, %c16 : tensor<16x16xf16>, tensor<16x16xf16>, i1, index, index, index) outs(%empty : tensor<16x16xf32>) -> tensor<16x16xf32>
      hivm.hir.store ins(%res : tensor<16x16xf32>) outs(%out : memref<16x16xf32>)
      %flags = bufferization.to_tensor %src restrict writable : memref<16x16xi1>
      %next = tensor.extract %flags[%c0, %c0] {hivm.tcore_type = #hivm.tcore_type<VECTOR>} : tensor<16x16xi1>
      scf.yield %next : i1
    }
    return %r : i1
  }
}

// -----

// Each control operand independently determines whether the cube body runs.
// CHECK-LABEL: @for_cube_control_operands
// CHECK-COUNT-3: {"hivm.inserted-store"}
// CHECK: scf.for
// CHECK: hivm.hir.mmadL1
module attributes {hacc.target = #hacc.target<"Ascend950">} {
  func.func @for_cube_control_operands(
      %src: memref<3xi32>, %lhs: tensor<16x16xf16>, %rhs: tensor<16x16xf16>,
      %out: memref<16x16xf32>, %init: i1) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    %c16 = arith.constant 16 : index
    %controls = bufferization.to_tensor %src restrict : memref<3xi32>
    %a = tensor.extract %controls[%c0] {hivm.tcore_type = #hivm.tcore_type<VECTOR>} : tensor<3xi32>
    %b = tensor.extract %controls[%c1] {hivm.tcore_type = #hivm.tcore_type<VECTOR>} : tensor<3xi32>
    %c = tensor.extract %controls[%c2] {hivm.tcore_type = #hivm.tcore_type<VECTOR>} : tensor<3xi32>
    %lb = arith.index_cast %a : i32 to index
    %ub = arith.index_cast %b : i32 to index
    %step = arith.index_cast %c : i32 to index
    %empty = tensor.empty() : tensor<16x16xf32>
    scf.for %i = %lb to %ub step %step {
      %res = hivm.hir.mmadL1 ins(%lhs, %rhs, %init, %c16, %c16, %c16 : tensor<16x16xf16>, tensor<16x16xf16>, i1, index, index, index) outs(%empty : tensor<16x16xf32>) -> tensor<16x16xf32>
      hivm.hir.store ins(%res : tensor<16x16xf32>) outs(%out : memref<16x16xf32>)
    }
    return
  }
}

// -----

// Only the second iter_arg feeds the cube op. The first feeds a scalar return.
// CHECK-LABEL: @for_cube_iter_args
// CHECK: %[[FIRST:.*]] = tensor.extract
// CHECK-NOT: hivm.inserted-store
// CHECK: %[[SECOND:.*]] = tensor.extract
// CHECK: arith.extui %[[SECOND]]
// CHECK: {"hivm.inserted-store"}
// CHECK-NOT: hivm.inserted-store
// CHECK: scf.for {{.*}} iter_args({{.*}} = %[[FIRST]], {{.*}} = %[[SECOND]])
module attributes {hacc.target = #hacc.target<"Ascend950">} {
  func.func @for_cube_iter_args(
      %src: memref<2xi1>, %lhs: tensor<16x16xf16>, %rhs: tensor<16x16xf16>,
      %out: memref<16x16xf32>, %next: i1, %limit: index) -> i1 {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c16 = arith.constant 16 : index
    %flags = bufferization.to_tensor %src restrict : memref<2xi1>
    %first = tensor.extract %flags[%c0] {hivm.tcore_type = #hivm.tcore_type<VECTOR>} : tensor<2xi1>
    %second = tensor.extract %flags[%c1] {hivm.tcore_type = #hivm.tcore_type<VECTOR>} : tensor<2xi1>
    %empty = tensor.empty() : tensor<16x16xf32>
    %r:2 = scf.for %i = %c0 to %limit step %c1 iter_args(%a = %first, %b = %second) -> (i1, i1) {
      %res = hivm.hir.mmadL1 ins(%lhs, %rhs, %b, %c16, %c16, %c16 : tensor<16x16xf16>, tensor<16x16xf16>, i1, index, index, index) outs(%empty : tensor<16x16xf32>) -> tensor<16x16xf32>
      hivm.hir.store ins(%res : tensor<16x16xf32>) outs(%out : memref<16x16xf32>)
      scf.yield %next, %next : i1, i1
    }
    return %r#0 : i1
  }
}

// -----

// CHECK-LABEL: @for_bound_without_cube
// CHECK: %[[RAW:.*]] = tensor.extract
// CHECK-NOT: hivm.inserted-store
// CHECK: %[[LB:.*]] = arith.index_cast %[[RAW]]
// CHECK: scf.for {{.*}} = %[[LB]] to
module attributes {hacc.target = #hacc.target<"Ascend950">} {
  func.func @for_bound_without_cube(%src: memref<1xi32>, %out: memref<?xindex>, %ub: index) {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %bounds = bufferization.to_tensor %src restrict : memref<1xi32>
    %raw = tensor.extract %bounds[%c0] {hivm.tcore_type = #hivm.tcore_type<VECTOR>} : tensor<1xi32>
    %lb = arith.index_cast %raw : i32 to index
    scf.for %i = %lb to %ub step %c1 {
      memref.store %i, %out[%i] : memref<?xindex>
    }
    return
  }
}
