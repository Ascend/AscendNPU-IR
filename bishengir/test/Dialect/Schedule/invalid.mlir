// RUN: bishengir-opt %s -split-input-file -verify-diagnostics

func.func @no_stages(%n: index, %state: memref<i32>) {
  // expected-error @+1 {{at least one stage}}
  sched.pipeline %n {
  ^bb0(%iv: index):
  }
  return
}

// -----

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
