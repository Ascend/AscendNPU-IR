// RUN: bishengir-opt %s -split-input-file -verify-diagnostics

// 1. Pipeline structure

// 1.1 A pipeline needs at least one stage.
func.func @no_stages(%n: index, %state: memref<i32>) {
  // expected-error @+1 {{at least one stage}}
  sched.pipeline %n {
  ^bb0(%iv: index):
  }
  return
}

// -----

// 1.2 The logical induction variable must have index type.
func.func @pipeline_iv(%n: index, %state: memref<i32>) {
  // expected-error @+1 {{one index block argument}}
  sched.pipeline %n {
  ^bb0(%iv: i32):
    sched.stage inputs() reads() writes() {
    ^bb0(%i: index):
    }
  }
  return
}

// -----

// 1.3 Computation belongs inside a stage.
func.func @free_computation(%n: index, %state: memref<i32>) {
  // expected-error @+1 {{only sched.stage}}
  sched.pipeline %n {
  ^bb0(%iv: index):
    %idx = arith.constant 1 : index
    sched.stage inputs() reads() writes() {
    ^bb0(%i: index):
    }
  }
  return
}

// -----

// 2. Pipeline storage

// 2.1 A local allocation requires a static size.
func.func @dynamic_pipeline_storage(%n: index) {
  sched.pipeline %iv in %n {
    // expected-error @+1 {{pipeline-local storage must be static}}
    %buf = memref.alloc(%n) : memref<?xi32>
    sched.stage inputs() reads() writes() {}
  }
  return
}

// -----

// 2.2 Workspace dimensions must be static.
func.func @dynamic_workspace(%n: index) {
  sched.pipeline %iv in %n {
    // expected-error @+1 {{pipeline-local workspace requires a static shape}}
    %ws = memref_ext.alloc_workspace(%n) : memref<?xf32>
    sched.stage inputs() reads() writes() {}
  }
  return
}

// -----

// 3. Stage arguments and ports

// 3.1 The explicit block omits the argument for %n after the IV.
func.func @wrong_arg_count(%n: index) {
  sched.pipeline %iv in %n {
    // expected-error @+1 {{region arguments must match}}
    sched.stage inputs(%n : index) reads() writes() {
    ^bb0(%i: index):
    }
  }
  return
}

// -----

// 3.2 The write argument type must match the declared buffer.
func.func @bad_port_type(%n: index, %state: memref<i32>) {
  sched.pipeline %n {
  ^bb0(%iv: index):
    // expected-error @+1 {{region arguments must match}}
    sched.stage inputs() reads() writes(%state : memref<i32>) {
    ^bb0(%i: index, %a: memref<i64>):
    }
  }
  return
}

// -----

// 3.3 A buffer cannot appear twice in the same port list.
func.func @duplicate_port(%n: index, %state: memref<i32>) {
  sched.pipeline %n {
  ^bb0(%iv: index):
    // expected-error @+1 {{distinct ports}}
    sched.stage inputs() reads(%state, %state : memref<i32>, memref<i32>) writes() {
    ^bb0(%i: index, %a: memref<i32>, %b: memref<i32>):
    }
  }
  return
}

// -----

// 3.4 A read port requires a memref.
func.func @tensor_read_port(%n: index, %t: tensor<16xf32>) {
  sched.pipeline %iv in %n {
    // expected-error @+1 {{operand #0 must be}}
    sched.stage inputs() reads(%t : tensor<16xf32>) writes() {}
  }
  return
}

// -----

// 3.5 A write port requires a memref.
func.func @tensor_write_port(%n: index, %t: tensor<16xf32>) {
  sched.pipeline %iv in %n {
    // expected-error @+1 {{operand #0 must be}}
    sched.stage inputs() reads() writes(%t : tensor<16xf32>) {}
  }
  return
}

// -----

// 3.6 A tensor cannot be a scalar input.
func.func @tensor_input(%n: index, %t: tensor<16xf32>) {
  sched.pipeline %iv in %n {
    // expected-error @+1 {{index or integer or floating-point, but got 'tensor<16xf32>'}}
    sched.stage reads() writes() inputs(%t : tensor<16xf32>) {}
  }
  return
}

// -----

// 3.7 A memref must use a read or write port.
func.func @memref_input(%n: index, %buf: memref<i32>) {
  sched.pipeline %iv in %n {
    // expected-error @+1 {{index or integer or floating-point, but got 'memref<i32>'}}
    sched.stage inputs(%buf : memref<i32>) reads() writes() {}
  }
  return
}

// -----

// 4. Stage isolation

// 4.1 An external memref must be declared.
func.func @implicit_capture(%n: index, %state: memref<i32>) {
  sched.pipeline %n {
  ^bb0(%iv: index):
    // expected-note @+1 {{required by region isolation constraints}}
    sched.stage inputs() reads() writes() {
    ^bb0(%i: index):
      // expected-error @+1 {{using value defined outside the region}}
      %v = memref.load %state[] : memref<i32>
    }
  }
  return
}

// -----

// 4.2 An external tensor cannot be captured.
func.func @implicit_tensor_capture(%n: index, %t: tensor<16xf32>) {
  sched.pipeline %iv in %n {
    // expected-note @+1 {{required by region isolation constraints}}
    sched.stage inputs() reads() writes() {
      // expected-error @+1 {{using value defined outside the region}}
      %v = arith.negf %t : tensor<16xf32>
    }
  }
  return
}

// -----

// 4.3 A pipeline iter_arg must be declared as a stage input.
func.func @undeclared_scalar(%n: index) {
  %v = sched.pipeline %iv in %n iter_args(%x = %n) -> (index) {
    // expected-note @+1 {{required by region isolation constraints}}
    sched.stage inputs() reads() writes() {
      // expected-error @+1 {{using value defined outside the region}}
      %sum = arith.addi %x, %iv : index
    }
    sched.yield %x : index
  }
  return
}

// -----

// 4.4 Nested regions must respect stage isolation.
func.func @undeclared_nested_buffer(%n: index, %flag: i1, %src: memref<?xi32>) {
  sched.pipeline %iv in %n {
    // expected-note @+1 {{required by region isolation constraints}}
    sched.stage inputs(%flag : i1) reads() writes() {
      scf.if %flag {
        // expected-error @+1 {{using value defined outside the region}}
        %v = memref.load %src[%iv] : memref<?xi32>
      }
    }
  }
  return
}

// -----

// 5. Results and loop feedback

// 5.1 Pipeline state must be scalar.
func.func @tensor_iter_arg(%n: index, %init: tensor<i32>) {
  // expected-error @+1 {{operand #1 must be}}
  %r = sched.pipeline %iv in %n iter_args(%x = %init) -> (tensor<i32>) {
    sched.stage inputs() reads() writes() {}
  }
  return
}

// -----

// 5.2 Stage results must be scalar.
func.func @tensor_result(%n: index) {
  sched.pipeline %iv in %n {
    // expected-error @+1 {{result #0 must be}}
    %v = sched.stage inputs() reads() writes() -> (tensor<i32>) {}
  }
  return
}

// -----

// 5.3 Only sched.yield may explicitly terminate a stage.
func.func @explicit_terminator(%n: index, %state: memref<i32>) {
  sched.pipeline %n {
  ^bb0(%iv: index):
    // expected-error @+1 {{terminator}}
    sched.stage inputs() reads() writes() {
    ^bb0(%i: index):
      vector.yield
    }
  }
  return
}

// -----

// 5.4 A stage with results must yield them.
func.func @missing_stage_yield(%n: index) {
  sched.pipeline %iv in %n {
    // expected-error @+1 {{requires sched.yield}}
    %v = sched.stage inputs() reads() writes() -> (index) {}
  }
  return
}

// -----

// 5.5 Stage yield types must match the results.
func.func @bad_stage_yield(%n: index) {
  sched.pipeline %iv in %n {
    %v = sched.stage inputs() reads() writes() -> (i32) {
      // expected-error @+1 {{operands must match the parent result types}}
      sched.yield %iv : index
    }
  }
  return
}

// -----

// 5.6 A pipeline with results must yield them.
func.func @missing_pipeline_yield(%n: index) {
  // expected-error @+1 {{requires sched.yield}}
  %v = sched.pipeline %iv in %n iter_args(%x = %n) -> (index) {
    sched.stage inputs() reads() writes() {}
  }
  return
}

// -----

// 5.7 LoopLikeOpInterface checks the feedback type.
func.func @wrong_yield(%n: index) {
  // expected-error @+1 {{region iter_arg and 0-th yielded value have different type}}
  %v = sched.pipeline %iv in %n iter_args(%x = %n) -> (index) {
    %a = sched.stage inputs() reads() writes() -> (i32) {
      %c0 = arith.constant 0 : i32
      sched.yield %c0 : i32
    }
    sched.yield %a : i32
  }
  return
}

// -----

// 6. Timing and issue order

// 6.1 Offsets cannot be negative.
func.func @negative_offset(%n: index, %state: memref<i32>) {
  sched.pipeline %n {
  ^bb0(%iv: index):
    // expected-error @+1 {{attribute 'offset' failed to satisfy constraint}}
    sched.stage offset -1 inputs() reads() writes() {
    ^bb0(%i: index):
    }
  }
  return
}

// -----

// 6.2 All stages must agree on whether to specify offsets.
func.func @mixed_timing(%n: index, %state: memref<i32>) {
  sched.pipeline %n {
  ^bb0(%iv: index):
    sched.stage offset 0 inputs() reads() writes() {
    ^bb0(%i: index):
    }
    // expected-error @+1 {{cannot mix timed and untimed stages}}
    sched.stage inputs() reads() writes() {
    ^bb0(%i: index):
    }
  }
  return
}

// -----

// 6.3 An untimed stage cannot specify issue_order.
func.func @untimed_order(%n: index, %state: memref<i32>) {
  sched.pipeline %n {
  ^bb0(%iv: index):
    // expected-error @+1 {{issue_order requires a timed pipeline}}
    sched.stage issue_order 0 inputs() reads() writes() {
    ^bb0(%i: index):
    }
  }
  return
}

// -----

// 6.4 Explicit ranks must cover every stage.
func.func @partial_order(%n: index, %state: memref<i32>) {
  sched.pipeline %n {
  ^bb0(%iv: index):
    sched.stage offset 0 issue_order 1 inputs() reads() writes() {
    ^bb0(%i: index):
    }
    // expected-error @+1 {{specify issue_order on every stage or none}}
    sched.stage offset 1 inputs() reads() writes() {
    ^bb0(%i: index):
    }
  }
  return
}

// -----

// 6.5 Issue ranks must be unique.
func.func @duplicate_order(%n: index, %state: memref<i32>) {
  sched.pipeline %n {
  ^bb0(%iv: index):
    sched.stage offset 0 issue_order 0 inputs() reads() writes() {
    ^bb0(%i: index):
    }
    // expected-error @+1 {{issue_order must be unique}}
    sched.stage offset 1 issue_order 0 inputs() reads() writes() {
    ^bb0(%i: index):
    }
  }
  return
}

// -----

// 6.6 Issue ranks must be in range.
func.func @sparse_order(%n: index, %state: memref<i32>) {
  sched.pipeline %n {
  ^bb0(%iv: index):
    // expected-error @+1 {{issue_order must be in [0, 1)}}
    sched.stage offset 0 issue_order 4 inputs() reads() writes() {
    ^bb0(%i: index):
    }
  }
  return
}

// -----

// 6.7 Issue order must preserve conflicting buffer accesses.
func.func @reordered_conflict(%n: index, %state: memref<i32>) {
  sched.pipeline %n {
  ^bb0(%iv: index):
    sched.stage offset 0 issue_order 1 inputs() reads(%state : memref<i32>) writes() {
    ^bb0(%i: index, %r: memref<i32>):
      %v = memref.load %r[] : memref<i32>
    }
    // In iteration i, the first stage must read the old %state[] before the
    // second stage overwrites it. These ranks would issue the write first.
    // expected-error @+1 {{issue_order reverses conflicting accesses}}
    sched.stage offset 0 issue_order 0 inputs() reads() writes(%state : memref<i32>) {
    ^bb0(%i: index, %w: memref<i32>):
      %v = arith.constant 0 : i32
      memref.store %v, %w[] : memref<i32>
    }
  }
  return
}

// -----

// 7. Scalar dependencies

// 7.1 Direct scalar transfers require matching offsets.
func.func @scalar_offset(%n: index) {
  sched.pipeline %iv in %n {
    %v = sched.stage offset 0 inputs() reads() writes() -> (index) {
      sched.yield %iv : index
    }
    // expected-error @+1 {{scalar transfer across offsets}}
    sched.stage offset 1 inputs(%v : index) reads() writes() {}
  }
  return
}

// -----

// 7.2 Valid ranks cannot compensate for different offsets.
func.func @scalar_different_offsets_with_order(%n: index) {
  sched.pipeline %iv in %n {
    %v = sched.stage offset 0 issue_order 0 inputs() reads() writes() -> (index) {
      sched.yield %iv : index
    }
    // expected-error @+1 {{scalar transfer across offsets}}
    sched.stage offset 1 issue_order 1 inputs(%v : index) reads() writes() {}
  }
  return
}

// -----

// 7.3 The producer must issue first within an iteration.
func.func @scalar_order(%n: index) {
  sched.pipeline %iv in %n {
    %v = sched.stage offset 0 issue_order 1 inputs() reads() writes() -> (index) {
      sched.yield %iv : index
    }
    // expected-error @+1 {{issue_order reverses a scalar dependency}}
    sched.stage offset 0 issue_order 0 inputs(%v : index) reads() writes() {}
  }
  return
}

// -----

// 7.4 Forwarding v(i) through y(i+1) to x(i+2) still requires matching offsets.
// The producer issues in round i+1 and the consumer in i+2. The extra round
// does not allow a direct SSA transfer across offsets.
func.func @forwarded_scalar(%n: index) {
  %r:2 = sched.pipeline %iv in %n iter_args(%x = %n, %y = %n) -> (index, index) {
    // expected-error @+1 {{scalar transfer across offsets}}
    sched.stage offset 0 inputs(%x : index) reads() writes() {}
    %v = sched.stage offset 1 inputs() reads() writes() -> (index) {
      sched.yield %iv : index
    }
    sched.yield %y, %v : index, index
  }
  return
}
