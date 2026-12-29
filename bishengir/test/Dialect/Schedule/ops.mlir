// RUN: bishengir-opt %s | bishengir-opt | FileCheck %s --implicit-check-not=" args(" --implicit-check-not="^bb0"
// RUN: bishengir-opt %s --mlir-print-op-generic | FileCheck %s --check-prefix=GENERIC
// RUN: bishengir-opt %s --cse | bishengir-opt | FileCheck %s --check-prefix=CSE

// CHECK-LABEL: func.func @transfer(
// CHECK-SAME: %[[COUNT:[^:]+]]: index
func.func @transfer(%n: index, %src: memref<?xi32>, %tmp: memref<?xi32>, %dst: memref<?xi32>) {
  // CHECK: sched.pipeline %[[IV:[a-z0-9_]+]] in %[[COUNT]] {
  sched.pipeline %n {
  ^bb0(%iv: index):
    // CHECK: sched.stage offset 0 issue_order 0
    // CHECK-NEXT: reads(%[[SRC:.*]] : memref<?xi32>)
    // CHECK-NEXT: writes(%[[TMP:.*]] : memref<?xi32>)
    // CHECK-NEXT: inputs() {
    // CHECK-NEXT: %[[VAL:.*]] = memref.load %[[SRC]][%[[IV]]]
    // CHECK-NEXT: memref.store %[[VAL]], %[[TMP]][%[[IV]]]
    // The parser still accepts inputs first and an explicit block.
    sched.stage offset 0 issue_order 0 inputs() reads(%src : memref<?xi32>) writes(%tmp : memref<?xi32>) {
    ^bb0(%i: index, %in: memref<?xi32>, %out: memref<?xi32>):
      %v = memref.load %in[%i] : memref<?xi32>
      memref.store %v, %out[%i] : memref<?xi32>
    }
    // CHECK: sched.stage offset 2 issue_order 1
    // CHECK-NEXT: reads(%[[TMP]] : memref<?xi32>)
    // CHECK-NEXT: writes(%{{.*}} : memref<?xi32>)
    // CHECK-NEXT: inputs()
    sched.stage offset 2 issue_order 1
      reads(%tmp : memref<?xi32>)
      writes(%dst : memref<?xi32>)
      inputs() {
    ^bb0(%i: index, %in: memref<?xi32>, %out: memref<?xi32>):
      %v = memref.load %in[%i] : memref<?xi32>
      memref.store %v, %out[%i] : memref<?xi32>
    }
  }
  return
}

// An ordinary buffer may occur once on each side of a read-modify-write.
// CHECK-LABEL: func.func @untimed
func.func @untimed(%n: index, %enabled: i1, %state: memref<?xi32>) {
  sched.pipeline %n {
  ^bb0(%iv: index):
    // CHECK: sched.stage
    // CHECK-NEXT: reads(%[[STATE:.*]] : memref<?xi32>)
    // CHECK-NEXT: writes(%[[STATE]] : memref<?xi32>)
    // CHECK-NEXT: inputs(%{{.*}} : i1)
    // CHECK-NEXT: ^bb0(%{{.*}}: index, %{{.*}}: i1, %{{.*}}: memref<?xi32>, %{{.*}}: memref<?xi32>):
    sched.stage
      reads(%state : memref<?xi32>)
      writes(%state : memref<?xi32>)
      inputs(%enabled : i1) {
    ^bb0(%i: index, %run: i1, %in: memref<?xi32>, %out: memref<?xi32>):
      scf.if %run {
        %v = memref.load %in[%i] : memref<?xi32>
        %sum = arith.addi %v, %v : i32
        memref.store %sum, %out[%i] : memref<?xi32>
      }
    }
  }
  return
}

// CHECK-LABEL: func.func @reordered_stages
func.func @reordered_stages(%n: index) {
  sched.pipeline %n {
  ^bb0(%iv: index):
    // CHECK: sched.stage offset 0 issue_order 1
    sched.stage offset 0 issue_order 1
      reads()
      writes()
      inputs() {
    ^bb0(%i: index):
    }
    // CHECK: sched.stage offset 1 issue_order 0
    sched.stage offset 1 issue_order 0
      reads()
      writes()
      inputs() {
    ^bb0(%i: index):
    }
  }
  return
}

// CHECK-LABEL: func.func @stage_argument_names
func.func @stage_argument_names(%n: index, %src0: memref<?xi32>, %src1: memref<?xi32>, %dst0: memref<?xi32>, %dst1: memref<?xi32>) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  sched.pipeline %n {
  ^bb0(%pipelineIndex: index):
    // CHECK: sched.stage
    // CHECK-NEXT: reads(%{{.*}}, %[[B:.*]] : {{.*}})
    // CHECK-NEXT: writes(%{{.*}}, %[[D:.*]] :
    // CHECK-NEXT: inputs(%{{.*}}, %{{.*}} : index, index)
    sched.stage
      reads(%src0, %src1 : memref<?xi32>, memref<?xi32>)
      writes(%dst0, %dst1 : memref<?xi32>, memref<?xi32>)
      inputs(%c0, %c1 : index, index) {
    ^bb0(%index: index, %x: index, %y: index, %a: memref<?xi32>, %b: memref<?xi32>, %c: memref<?xi32>, %d: memref<?xi32>):
      %v = memref.load %a[%x] : memref<?xi32>
      memref.store %v, %c[%y] : memref<?xi32>
      %one = arith.constant 1 : index
      sched.pipeline %one {
      ^bb0(%innerIndex: index):
        // CHECK: sched.stage
        // CHECK-NEXT: reads(%[[B]] : memref<?xi32>)
        // CHECK-NEXT: writes(%[[D]] : memref<?xi32>)
        // CHECK-NEXT: inputs() {
        // CHECK-NEXT: memref.copy %[[B]], %[[D]]
        sched.stage
          reads(%b : memref<?xi32>)
          writes(%d : memref<?xi32>)
          inputs() {
        ^bb0(%j: index, %read: memref<?xi32>, %write: memref<?xi32>):
          memref.copy %read, %write : memref<?xi32> to memref<?xi32>
        }
      }
    }
  }
  return
}

// CHECK-LABEL: func.func @zero_trip_count
func.func @zero_trip_count() {
  // CHECK: %[[ZERO:.*]] = arith.constant 0 : index
  %c0 = arith.constant 0 : index
  // CHECK: sched.pipeline %{{.*}} in %[[ZERO]] {
  sched.pipeline %c0 {
  ^bb0(%iv: index):
    sched.stage
      reads()
      writes()
      inputs() {
    ^bb0(%i: index):
    }
  }
  return
}

// CHECK-LABEL: func.func @scalar_state
func.func @scalar_state(%n: index, %init: i32, %flag: i1) -> (i32, i1) {
  // CHECK: %[[R:.*]]:2 = sched.pipeline %{{.*}} in %{{.*}} iter_args(%[[X:.*]] = %{{.*}}, %[[Y:.*]] = %{{.*}}) -> (i32, i1)
  %result:2 = sched.pipeline %iv in %n iter_args(%x = %init, %y = %flag) -> (i32, i1) {
    // CHECK: %[[INC:.*]] = sched.stage offset 1
    // CHECK-NEXT: reads()
    // CHECK-NEXT: writes()
    // CHECK-NEXT: inputs(%[[X]] : i32) -> (i32) {
    %inc = sched.stage offset 1
      reads()
      writes()
      inputs(%x : i32) -> (i32) {
      %one = arith.constant 1 : i32
      %next = arith.addi %x, %one : i32
      sched.yield %next : i32
    }
    // CHECK: %[[V:.*]] = sched.stage offset 1
    // CHECK-NEXT: reads()
    // CHECK-NEXT: writes()
    // CHECK-NEXT: inputs(%[[INC]], %[[Y]] : i32, i1)
    %v = sched.stage offset 1
      reads()
      writes()
      inputs(%inc, %y : i32, i1) -> (i1) {
      %zero = arith.constant 0 : i32
      %nz = arith.cmpi ne, %inc, %zero : i32
      %next = arith.andi %nz, %y : i1
      sched.yield %next : i1
    }
    // CHECK: sched.yield %[[INC]], %[[V]] : i32, i1
    sched.yield %inc, %v : i32, i1
  }
  // CHECK: return %[[R]]#0, %[[R]]#1
  return %result#0, %result#1 : i32, i1
}

// The read in round k consumes the value from round k-1.
// CHECK-LABEL: func.func @previous_round
func.func @previous_round(%n: index, %init: index) -> index {
  %out = sched.pipeline %iv in %n iter_args(%x = %init) -> (index) {
    sched.stage offset 0 issue_order 0
      reads()
      writes()
      inputs(%x : index) {}
    %v = sched.stage offset 0 issue_order 1
      reads()
      writes()
      inputs() -> (index) {
      sched.yield %iv : index
    }
    sched.yield %v : index
  }
  return %out : index
}

// Scalar feedback through two iter_args. The consumer can issue first because
// x(i+2) comes from v(i). Compare @forwarded_scalar in invalid.mlir.
// CHECK-LABEL: func.func @two_round_feedback(
func.func @two_round_feedback(%n: index, %dst: memref<?xindex>) {
  // CHECK: sched.pipeline %[[IV:.*]] in %{{.*}} iter_args(%[[X:[a-z0-9_]+]] = %{{.*}}, %[[Y:[a-z0-9_]+]] = %{{.*}})
  %r:2 = sched.pipeline %iv in %n iter_args(%x = %n, %y = %n) -> (index, index) {
    // CHECK: sched.stage offset 0 issue_order 0
    // CHECK: inputs(%[[X]] : index)
    sched.stage offset 0 issue_order 0
      reads()
      writes(%dst : memref<?xindex>)
      inputs(%x : index) {
      memref.store %x, %dst[%iv] : memref<?xindex>
    }
    // CHECK: %[[V:[a-z0-9_]+]] = sched.stage offset 0 issue_order 1
    %v = sched.stage offset 0 issue_order 1
      reads()
      writes()
      inputs() -> (index) {
      // CHECK: sched.yield %[[IV]] : index
      sched.yield %iv : index
    }
    // CHECK: sched.yield %[[Y]], %[[V]] : index, index
    sched.yield %y, %v : index, index
  }
  return
}

// CHECK-LABEL: func.func @preload_buffer
func.func @preload_buffer(%n: index, %src: memref<16x32xf32>, %dst: memref<16x32xf32>) {
  sched.pipeline %iv in %n {
    // CHECK: %[[T:.*]] = memref.alloc()
    %tile = memref.alloc() : memref<16x32xf32>
    annotation.mark %tile {mem_unique} : memref<16x32xf32>
    // CHECK: sched.stage offset 0
    // CHECK-NEXT: reads(%[[S:.*]] : memref<16x32xf32>)
    // CHECK-NEXT: writes(%[[T]] : memref<16x32xf32>)
    // CHECK-NEXT: inputs() {
    // CHECK-NEXT: %[[V:.*]] = bufferization.to_tensor %[[S]] restrict
    // CHECK-NEXT: bufferization.materialize_in_destination %[[V]] in writable %[[T]]
    sched.stage offset 0
      reads(%src : memref<16x32xf32>)
      writes(%tile : memref<16x32xf32>)
      inputs() {
      %v = bufferization.to_tensor %src restrict : memref<16x32xf32>
      bufferization.materialize_in_destination %v in writable %tile : (tensor<16x32xf32>, memref<16x32xf32>) -> ()
    }
    // CHECK: sched.stage offset 2
    // CHECK-NEXT: reads(%[[T]] : memref<16x32xf32>)
    // CHECK-NEXT: writes(%[[DST:.*]] : memref<16x32xf32>)
    // CHECK-NEXT: inputs() {
    // CHECK-NEXT: memref.copy %[[T]], %[[DST]]
    sched.stage offset 2
      reads(%tile : memref<16x32xf32>)
      writes(%dst : memref<16x32xf32>)
      inputs() {
      memref.copy %tile, %dst : memref<16x32xf32> to memref<16x32xf32>
    }
  }
  return
}

// CHECK-LABEL: func.func @forwarded_state
func.func @forwarded_state(%n: index, %x: f32, %y: f32) -> (f32, f32) {
  %v:2 = sched.pipeline %iv in %n iter_args(%a = %x, %b = %y) -> (f32, f32) {
    sched.stage
      reads()
      writes()
      inputs(%a : f32) {}
    // CHECK: sched.yield %{{.*}}, %{{.*}} : f32, f32
    sched.yield %b, %a : f32, f32
  }
  return %v#0, %v#1 : f32, f32
}

// Same offset and placement. The producer has the lower issue rank.
// CHECK-LABEL: func.func @direct_bindings
// GENERIC-LABEL: sym_name = "direct_bindings"
func.func @direct_bindings(%n: index, %state: memref<?xi32>, %dst: memref<?xi32>) {
  // CHECK: sched.pipeline %[[I:.*]] in
  sched.pipeline %iv in %n {
    // CHECK: %[[PAIR:.*]]:2 = sched.stage offset 0 issue_order 0
    %pair:2 = sched.stage offset 0 issue_order 0
      reads()
      writes()
      inputs() -> (i32, i32)
      attributes {hivm.tcore_type = #hivm.tcore_type<VECTOR>} {
      %a = arith.index_cast %iv : index to i32
      %b = arith.addi %a, %a : i32
      sched.yield %a, %b : i32, i32
    }
    // CHECK: sched.stage offset 0 issue_order 1
    // CHECK-NEXT: reads(%[[BUF:.*]] : memref<?xi32>)
    // CHECK-NEXT: writes(%[[BUF]], %[[OUT:.*]] :
    // CHECK-NEXT: inputs(%[[PAIR]]#1, %[[PAIR]]#0, %[[PAIR]]#1 : i32, i32, i32)
    // GENERIC: "sched.stage"
    // GENERIC: "sched.stage"
    // GENERIC-NEXT: ^bb0(%{{.*}}: index, %{{.*}}: i32, %{{.*}}: i32, %{{.*}}: i32, %[[LOCAL:[a-z0-9_]+]]: memref<?xi32>, %{{[a-z0-9_]+}}: memref<?xi32>, %{{[a-z0-9_]+}}: memref<?xi32>):
    sched.stage offset 0 issue_order 1
      reads(%state : memref<?xi32>)
      writes(%state, %dst : memref<?xi32>, memref<?xi32>)
      inputs(%pair#1, %pair#0, %pair#1 : i32, i32, i32)
      attributes {hivm.tcore_type = #hivm.tcore_type<VECTOR>} {
      // CHECK: memref.load %[[BUF]][%[[I]]]
      // CHECK: arith.subi %[[PAIR]]#1, %[[PAIR]]#0
      // CHECK: memref.store %{{.*}}, %[[BUF]][%[[I]]]
      // CHECK: memref.store %{{.*}}, %[[OUT]][%[[I]]]
      // GENERIC: "memref.load"(%[[LOCAL]],
      // GENERIC: "memref.store"(%{{.*}}, %[[LOCAL]],
      %old = memref.load %state[%iv] : memref<?xi32>
      %diff = arith.subi %pair#1, %pair#0 : i32
      %new = arith.addi %old, %diff : i32
      memref.store %new, %state[%iv] : memref<?xi32>
      memref.store %old, %dst[%iv] : memref<?xi32>
    }
  }
  return
}

// Without explicit ranks the earlier CUBE stage can feed the later one.
// CHECK-LABEL: func.func @cube_scalar_ir_order
func.func @cube_scalar_ir_order(%n: index, %dst: memref<?xindex>) {
  sched.pipeline %iv in %n {
    // CHECK: %[[ID:.*]] = sched.stage offset 1
    // CHECK-NEXT: reads()
    // CHECK-NEXT: writes()
    // CHECK-NEXT: inputs()
    %id = sched.stage offset 1
      reads()
      writes()
      inputs() -> (index)
      attributes {hivm.tcore_type = #hivm.tcore_type<CUBE>} {
      sched.yield %iv : index
    }
    // CHECK: sched.stage offset 1
    // CHECK-NEXT: reads()
    // CHECK-NEXT: writes(%{{.*}} : memref<?xindex>)
    // CHECK-NEXT: inputs(%[[ID]] : index)
    sched.stage offset 1
      reads()
      writes(%dst : memref<?xindex>)
      inputs(%id : index)
      attributes {hivm.tcore_type = #hivm.tcore_type<CUBE>} {
      memref.store %id, %dst[%iv] : memref<?xindex>
    }
  }
  return
}

// InsertLoadStoreForMixCV preserves the one-element reduction result.
// NormalizeWorkspaceStore makes the workspace destination explicit before
// staging. Only the CUBE stage needs to extract the scalar.
// CHECK-LABEL: func.func @vector_sum_to_cube
func.func @vector_sum_to_cube(%n: index, %src: memref<16xf32>, %dst: memref<?xf32>) {
  sched.pipeline %iv in %n {
    // CHECK: %[[WS:.*]] = memref_ext.alloc_workspace() : memref<1xf32>
    %ws = memref_ext.alloc_workspace() : memref<1xf32>
    // CHECK: sched.stage offset 0 issue_order 0
    // CHECK-NEXT: reads(%{{.*}} : memref<16xf32>)
    // CHECK-NEXT: writes(%[[WS]] : memref<1xf32>)
    // CHECK-NEXT: inputs()
    // CHECK-NEXT: attributes {hivm.tcore_type = #hivm.tcore_type<VECTOR>
    sched.stage offset 0 issue_order 0
      reads(%src : memref<16xf32>)
      writes(%ws : memref<1xf32>)
      inputs()
      attributes {hivm.tcore_type = #hivm.tcore_type<VECTOR>} {
      // CHECK: %[[SUM:.*]] = hivm.hir.vreduce <sum>
      // CHECK-NEXT: hivm.hir.store ins(%[[SUM]] : tensor<1xf32>) outs(%[[WS]] : memref<1xf32>)
      %x = bufferization.to_tensor %src restrict : memref<16xf32>
      %init = tensor.empty() : tensor<1xf32>
      %sum = hivm.hir.vreduce <sum> ins(%x : tensor<16xf32>) outs(%init : tensor<1xf32>) reduce_dims = [0] -> tensor<1xf32>
      hivm.hir.store ins(%sum : tensor<1xf32>) outs(%ws : memref<1xf32>) {"hivm.inserted-store", hivm.tcore_type = #hivm.tcore_type<VECTOR>}
    }
    // CHECK: sched.stage offset 0 issue_order 1
    // CHECK-NEXT: reads(%[[WS]] : memref<1xf32>)
    // CHECK-NEXT: writes(%{{.*}} : memref<?xf32>)
    // CHECK-NEXT: inputs()
    // CHECK-NEXT: attributes {hivm.tcore_type = #hivm.tcore_type<CUBE>
    sched.stage offset 0 issue_order 1
      reads(%ws : memref<1xf32>)
      writes(%dst : memref<?xf32>)
      inputs()
      attributes {hivm.tcore_type = #hivm.tcore_type<CUBE>} {
      // CHECK: %[[VIEW:.*]] = bufferization.to_tensor %[[WS]] restrict writable : memref<1xf32>
      // CHECK-NEXT: %[[SCALAR:.*]] = tensor.extract %[[VIEW]][%{{.*}}] : tensor<1xf32>
      // CHECK-NEXT: memref.store %[[SCALAR]],
      %c0 = arith.constant 0 : index
      %view = bufferization.to_tensor %ws restrict writable : memref<1xf32>
      %scalar = tensor.extract %view[%c0] : tensor<1xf32>
      memref.store %scalar, %dst[%iv] : memref<?xf32>
    }
  }
  return
}

// With different offsets, keep the VECTOR reduction in tensor form until
// the consumer needs the scalar. No cross-core workspace is needed.
// CHECK-LABEL: func.func @vector_sum_to_vector
func.func @vector_sum_to_vector(%n: index, %src: memref<16xf32>, %dst: memref<?xf32>) {
  sched.pipeline %iv in %n {
    // CHECK: %[[TILE:.*]] = memref.alloc() : memref<1xf32>
    %tile = memref.alloc() : memref<1xf32>
    // CHECK: sched.stage offset 0
    // CHECK-NEXT: reads(%{{.*}} : memref<16xf32>)
    // CHECK-NEXT: writes(%[[TILE]] : memref<1xf32>)
    // CHECK-NEXT: inputs()
    // CHECK-NEXT: attributes {hivm.tcore_type = #hivm.tcore_type<VECTOR>
    sched.stage offset 0
      reads(%src : memref<16xf32>)
      writes(%tile : memref<1xf32>)
      inputs()
      attributes {hivm.tcore_type = #hivm.tcore_type<VECTOR>} {
      // CHECK: %[[RED:.*]] = hivm.hir.vreduce <sum>
      // CHECK-NEXT: bufferization.materialize_in_destination %[[RED]] in writable %[[TILE]]
      %x = bufferization.to_tensor %src restrict : memref<16xf32>
      %init = tensor.empty() : tensor<1xf32>
      %sum = hivm.hir.vreduce <sum> ins(%x : tensor<16xf32>) outs(%init : tensor<1xf32>) reduce_dims = [0] -> tensor<1xf32>
      bufferization.materialize_in_destination %sum in writable %tile : (tensor<1xf32>, memref<1xf32>) -> ()
    }
    // CHECK: sched.stage offset 2
    // CHECK-NEXT: reads(%[[TILE]] : memref<1xf32>)
    // CHECK-NEXT: writes(%{{.*}} : memref<?xf32>)
    // CHECK-NEXT: inputs()
    // CHECK-NEXT: attributes {hivm.tcore_type = #hivm.tcore_type<VECTOR>
    sched.stage offset 2
      reads(%tile : memref<1xf32>)
      writes(%dst : memref<?xf32>)
      inputs()
      attributes {hivm.tcore_type = #hivm.tcore_type<VECTOR>} {
      // CHECK: %[[T:.*]] = bufferization.to_tensor %[[TILE]] restrict : memref<1xf32>
      // CHECK-NEXT: %[[ELEM:.*]] = tensor.extract %[[T]][%{{.*}}] : tensor<1xf32>
      // CHECK-NEXT: memref.store %[[ELEM]],
      %c0 = arith.constant 0 : index
      %view = bufferization.to_tensor %tile restrict : memref<1xf32>
      %scalar = tensor.extract %view[%c0] : tensor<1xf32>
      memref.store %scalar, %dst[%iv] : memref<?xf32>
    }
  }
  return
}

// Convert the invariant tensor once. Both stages read its buffer.
// CHECK-LABEL: func.func @external_tensor(
// GENERIC-LABEL: sym_name = "external_tensor"
func.func @external_tensor(%n: index, %x: tensor<16xf32>, %dst: memref<16xf32>) {
  // CHECK: %[[EXT:.*]] = bufferization.to_memref
  %ext = bufferization.to_memref %x : memref<16xf32>
  sched.pipeline %iv in %n {
    // CHECK: %[[B:.*]] = memref.alloc()
    %buf = memref.alloc() : memref<16xf32>
    // CHECK: reads(%[[EXT]] :
    // CHECK-NEXT: writes(%[[B]] :
    // CHECK-NEXT: inputs()
    // CHECK: bufferization.to_tensor %[[EXT]]
    // GENERIC: "sched.stage"
    // GENERIC-NEXT: ^bb0(%{{.*}}: index, %[[LOCAL:[a-z0-9_]+]]: memref<16xf32>, %{{.*}}: memref<16xf32>):
    // GENERIC: "bufferization.to_tensor"(%[[LOCAL]])
    sched.stage offset 0
      reads(%ext : memref<16xf32>)
      writes(%buf : memref<16xf32>)
      inputs() {
      %v = bufferization.to_tensor %ext : memref<16xf32>
      %sum = arith.addf %v, %v : tensor<16xf32>
      bufferization.materialize_in_destination %sum in writable %buf : (tensor<16xf32>, memref<16xf32>) -> ()
    }
    // CHECK: reads(%[[B]], %[[EXT]] :
    // CHECK-NEXT: writes(%{{.*}} :
    // CHECK-NEXT: inputs()
    // CHECK: bufferization.to_tensor %[[EXT]]
    sched.stage offset 1
      reads(%buf, %ext : memref<16xf32>, memref<16xf32>)
      writes(%dst : memref<16xf32>)
      inputs() {
      %t = bufferization.to_tensor %buf : memref<16xf32>
      %v = bufferization.to_tensor %ext : memref<16xf32>
      %diff = arith.subf %t, %v : tensor<16xf32>
      bufferization.materialize_in_destination %diff in writable %dst : (tensor<16xf32>, memref<16xf32>) -> ()
    }
  }
  return
}

// Both member scopes use the same scratch buffer. Its allocation and mark
// stay in the pipeline, and only the enclosing stage binds the buffer.
// CHECK-LABEL: func.func @merged_stage(
func.func @merged_stage(%n: index, %src: memref<16xf32>, %dst: memref<16xf32>) {
  sched.pipeline %iv in %n {
    // CHECK: %[[TMP:.*]] = memref.alloc()
    // CHECK-NEXT: annotation.mark %[[TMP]] {mem_unique}
    %tmp = memref.alloc() : memref<16xf32>
    annotation.mark %tmp {mem_unique} : memref<16xf32>
    // CHECK-NEXT: sched.stage offset 1
    // CHECK-NEXT: reads(%{{.*}}, %[[TMP]] :
    // CHECK-NEXT: writes(%{{.*}}, %[[TMP]] :
    // CHECK-NEXT: inputs()
    // CHECK-NEXT: attributes {cv_merged_scope} {
    sched.stage offset 1
      reads(%src, %tmp : memref<16xf32>, memref<16xf32>)
      writes(%dst, %tmp : memref<16xf32>, memref<16xf32>)
      inputs()
      attributes {cv_merged_scope} {
      scope.scope : () -> () {
        // CHECK: memref.copy %{{.*}}, %[[TMP]]
        memref.copy %src, %tmp : memref<16xf32> to memref<16xf32>
        scope.return
      } {hivm.loop_core_type = #hivm.tcore_type<VECTOR>}
      scope.scope : () -> () {
        // CHECK: memref.copy %[[TMP]], %{{.*}}
        memref.copy %tmp, %dst : memref<16xf32> to memref<16xf32>
        scope.return
      } {hivm.loop_core_type = #hivm.tcore_type<CUBE>}
    }
  }
  return
}

// The outer read and write arguments name the same buffer, but must stay
// distinct inside the nested pipeline's read list.
// CHECK-LABEL: func.func @nested_bindings(
// CHECK: ^bb0(%{{.*}}: index, %[[R:.*]]: memref<index>, %[[W:.*]]: memref<index>):
// CHECK: reads(%[[R]], %[[W]] :
// CHECK-NEXT: writes(%[[W]] :
func.func @nested_bindings(%n: index, %b: memref<index>) {
  sched.pipeline %iv in %n {
    sched.stage inputs() reads(%b : memref<index>) writes(%b : memref<index>) {
    ^bb0(%i: index, %r: memref<index>, %w: memref<index>):
      sched.pipeline %j in %i {
        sched.stage inputs() reads(%r, %w : memref<index>, memref<index>) writes(%w : memref<index>) {
          %x = memref.load %r[] : memref<index>
          %y = memref.load %w[] : memref<index>
          %sum = arith.addi %x, %y : index
          memref.store %sum, %w[] : memref<index>
        }
      }
    }
  }
  return
}

// Two originally distinct operands become the same SSA value under CSE.
// CSE-LABEL: func.func @merged_casts(
// CSE: %[[CAST:.*]] = memref.cast
// CSE: reads(%[[CAST]] :
// CSE-NEXT: writes(%[[CAST]] :
// CSE: ^bb0(%{{.*}}: index, %[[READ:.*]]: memref<?xi32>, %[[WRITE:.*]]: memref<?xi32>):
// CSE: memref.load %[[READ]][
// CSE: memref.store %{{.*}}, %[[WRITE]][
func.func @merged_casts(%n: index, %src: memref<16xi32>) {
  %a = memref.cast %src : memref<16xi32> to memref<?xi32>
  %b = memref.cast %src : memref<16xi32> to memref<?xi32>
  sched.pipeline %iv in %n {
    sched.stage reads(%a : memref<?xi32>) writes(%b : memref<?xi32>) inputs() {
      %x = memref.load %a[%iv] : memref<?xi32>
      %y = arith.addi %x, %x : i32
      memref.store %y, %b[%iv] : memref<?xi32>
    }
  }
  return
}
