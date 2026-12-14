// RUN: bishengir-opt %s | bishengir-opt | FileCheck %s

// CHECK-LABEL: func.func @transfer(
// CHECK-SAME: %[[COUNT:[^:]+]]: index
func.func @transfer(%n: index, %src: memref<?xi32>, %tmp: memref<?xi32>, %dst: memref<?xi32>) {
  // CHECK: sched.pipeline %[[COUNT]] {
  sched.pipeline %n {
  ^bb0(%iv: index):
    // CHECK: sched.stage offset 0 issue_order 0 inputs() reads({{.*}}) writes(
    // CHECK-NEXT: ^bb0(%iv{{(_[0-9]+)?}}: index, %r0: memref<?xi32>, %w0: memref<?xi32>):
    sched.stage offset 0 issue_order 0 inputs() reads(%src : memref<?xi32>) writes(%tmp : memref<?xi32>) {
    ^bb0(%i: index, %in: memref<?xi32>, %out: memref<?xi32>):
      %v = memref.load %in[%i] : memref<?xi32>
      memref.store %v, %out[%i] : memref<?xi32>
    }
    // CHECK: sched.stage offset 2 issue_order 1 inputs() reads({{.*}}) writes(
    sched.stage offset 2 issue_order 1 inputs() reads(%tmp : memref<?xi32>) writes(%dst : memref<?xi32>) {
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
    // CHECK: sched.stage inputs({{.*}}) reads({{.*}}) writes(
    sched.stage inputs(%enabled : i1) reads(%state : memref<?xi32>) writes(%state : memref<?xi32>) {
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
    sched.stage offset 0 issue_order 1 inputs() reads() writes() {
    ^bb0(%i: index):
    }
    // CHECK: sched.stage offset 1 issue_order 0
    sched.stage offset 1 issue_order 0 inputs() reads() writes() {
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
    // CHECK: sched.stage inputs(
    // CHECK-NEXT: ^bb0(%iv{{(_[0-9]+)?}}: index, %i0: index, %i1: index, %r0: memref<?xi32>, %r1: memref<?xi32>, %w0: memref<?xi32>, %w1: memref<?xi32>):
    sched.stage inputs(%c0, %c1 : index, index) reads(%src0, %src1 : memref<?xi32>, memref<?xi32>) writes(%dst0, %dst1 : memref<?xi32>, memref<?xi32>) {
    ^bb0(%index: index, %x: index, %y: index, %a: memref<?xi32>, %b: memref<?xi32>, %c: memref<?xi32>, %d: memref<?xi32>):
      %v = memref.load %a[%x] : memref<?xi32>
      memref.store %v, %c[%y] : memref<?xi32>
      %one = arith.constant 1 : index
      sched.pipeline %one {
      ^bb0(%innerIndex: index):
        // CHECK: sched.stage inputs() reads(%r1 : memref<?xi32>) writes(%w1 : memref<?xi32>)
        // CHECK-NEXT: ^bb0(%iv_{{[0-9]+}}: index, %r0_{{[0-9]+}}: memref<?xi32>, %w0_{{[0-9]+}}: memref<?xi32>):
        sched.stage inputs() reads(%b : memref<?xi32>) writes(%d : memref<?xi32>) {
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
  // CHECK: sched.pipeline %[[ZERO]] {
  sched.pipeline %c0 {
  ^bb0(%iv: index):
    sched.stage inputs() reads() writes() {
    ^bb0(%i: index):
    }
  }
  return
}
