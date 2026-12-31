// RUN: bishengir-opt %s -split-input-file -verify-diagnostics

func.func @local_scratch_and_read_modify_write(%n: index, %state: memref<?xi32>) {
  sched.pipeline %n {
  ^bb0(%iv: index):
    sched.stage inputs() reads(%state : memref<?xi32>) writes(%state : memref<?xi32>) {
    ^bb0(%i: index, %r: memref<?xi32>, %w: memref<?xi32>):
      %tmp = memref.alloc() : memref<i32>
      %x = memref.load %r[%i] : memref<?xi32>
      memref.store %x, %tmp[] : memref<i32>
      %v = memref.load %tmp[] : memref<i32>
      %old = memref.atomic_rmw addi %v, %w[%i] : (i32, memref<?xi32>) -> i32
      memref.dealloc %tmp : memref<i32>
    }
  }
  return
}

// -----

func.func @store_to_read_port(%n: index, %buffer: memref<i32>) {
  sched.pipeline %n {
  ^bb0(%iv: index):
    sched.stage inputs() reads(%buffer : memref<i32>) writes() {
    ^bb0(%i: index, %r: memref<i32>):
      %v = arith.constant 7 : i32
      // expected-error @+1 {{requires a writes declaration}}
      memref.store %v, %r[] : memref<i32>
    }
  }
  return
}

// -----

func.func @load_from_write_port(%n: index, %buffer: memref<i32>) {
  sched.pipeline %n {
  ^bb0(%iv: index):
    sched.stage inputs() reads() writes(%buffer : memref<i32>) {
    ^bb0(%i: index, %w: memref<i32>):
      // expected-error @+1 {{requires a reads declaration}}
      %v = memref.load %w[] : memref<i32>
    }
  }
  return
}

// -----

func.func @store_through_view_in_if(%n: index, %run: i1, %buffer: memref<8xi32>) {
  sched.pipeline %n {
  ^bb0(%iv: index):
    sched.stage inputs(%run : i1) reads(%buffer : memref<8xi32>) writes() {
    ^bb0(%i: index, %cond: i1, %r: memref<8xi32>):
      %cast = memref.cast %r : memref<8xi32> to memref<?xi32>
      %view = memref.subview %cast[1] [4] [1] : memref<?xi32> to memref<4xi32, strided<[1], offset: 1>>
      scf.if %cond {
        %v = arith.constant 7 : i32
        // expected-error @+1 {{requires a writes declaration}}
        memref.store %v, %view[%i] : memref<4xi32, strided<[1], offset: 1>>
      }
    }
  }
  return
}

// -----

func.func @atomic_requires_read(%n: index, %buffer: memref<?xi32>) {
  sched.pipeline %n {
  ^bb0(%iv: index):
    sched.stage inputs() reads() writes(%buffer : memref<?xi32>) {
    ^bb0(%i: index, %w: memref<?xi32>):
      %v = arith.constant 7 : i32
      // expected-error @+1 {{requires a reads declaration}}
      %old = memref.atomic_rmw addi %v, %w[%i] : (i32, memref<?xi32>) -> i32
    }
  }
  return
}

// -----

func.func private @opaque(memref<i32>)
func.func @call_with_port(%n: index, %buffer: memref<i32>) {
  sched.pipeline %n {
  ^bb0(%iv: index):
    sched.stage inputs() reads(%buffer : memref<i32>) writes(%buffer : memref<i32>) {
    ^bb0(%i: index, %r: memref<i32>, %w: memref<i32>):
      // expected-error @+1 {{cannot verify accesses to its memref operands}}
      func.call @opaque(%r) : (memref<i32>) -> ()
    }
  }
  return
}

// -----

func.func @free_borrowed_port(%n: index, %buffer: memref<i32>) {
  sched.pipeline %n {
  ^bb0(%iv: index):
    sched.stage inputs() reads(%buffer : memref<i32>) writes(%buffer : memref<i32>) {
    ^bb0(%i: index, %r: memref<i32>, %w: memref<i32>):
      // expected-error @+1 {{cannot allocate or free a stage buffer port}}
      memref.dealloc %w : memref<i32>
    }
  }
  return
}

// -----

// One operation can read one port and write a different port.
func.func @copy_between_ports(%n: index, %src: memref<8xi32>, %dst: memref<8xi32>) {
  sched.pipeline %n {
  ^bb0(%iv: index):
    sched.stage inputs() reads(%src : memref<8xi32>) writes(%dst : memref<8xi32>) {
    ^bb0(%i: index, %input: memref<8xi32>, %output: memref<8xi32>):
      %axis = arith.constant 0 : index
      %extent = memref.dim %output, %axis : memref<8xi32>
      %r = memref.subview %input[0] [4] [1] : memref<8xi32> to memref<4xi32, strided<[1]>>
      %w = memref.subview %output[0] [4] [1] : memref<8xi32> to memref<4xi32, strided<[1]>>
      memref.copy %r, %w : memref<4xi32, strided<[1]>> to memref<4xi32, strided<[1]>>
    }
  }
  return
}

// -----

// View construction and reading shape metadata do not access buffer contents.
func.func @metadata_only_read_port(%n: index, %buffer: memref<8xi32>) {
  sched.pipeline %n {
  ^bb0(%iv: index):
    // expected-error @+1 {{reads operand #0 has no Read effect}}
    sched.stage inputs() reads(%buffer : memref<8xi32>) writes() {
    ^bb0(%i: index, %r: memref<8xi32>):
      %d = arith.constant 0 : index
      %view = memref.cast %r : memref<8xi32> to memref<?xi32>
      %size = memref.dim %view, %d : memref<?xi32>
    }
  }
  return
}

// -----

// A write to one output cannot justify declaring another output.
func.func @unused_write_port(%n: index, %lhs: memref<i32>, %rhs: memref<i32>) {
  sched.pipeline %n {
  ^bb0(%iv: index):
    // expected-error @+1 {{writes operand #1 has no Write effect}}
    sched.stage inputs() reads() writes(%lhs, %rhs : memref<i32>, memref<i32>) {
    ^bb0(%i: index, %w0: memref<i32>, %w1: memref<i32>):
      %v = arith.constant 1 : i32
      memref.store %v, %w0[] : memref<i32>
    }
  }
  return
}

// -----

func.func @declared_read_modify_write_only_reads(%n: index, %state: memref<i32>) {
  sched.pipeline %n {
  ^bb0(%iv: index):
    // expected-error @+1 {{writes operand #0 has no Write effect}}
    sched.stage inputs() reads(%state : memref<i32>) writes(%state : memref<i32>) {
    ^bb0(%i: index, %r: memref<i32>, %w: memref<i32>):
      %v = memref.load %r[] : memref<i32>
    }
  }
  return
}

// -----

// The outer stage obtains its read and write from the verified inner stage.
func.func @nested_stage_effects(%n: index, %src: memref<i32>, %dst: memref<i32>) {
  sched.pipeline %n {
  ^bb0(%iv: index):
    sched.stage inputs() reads(%src : memref<i32>) writes(%dst : memref<i32>) {
    ^bb0(%i: index, %in: memref<i32>, %out: memref<i32>):
      %one = arith.constant 1 : index
      sched.pipeline %one {
      ^bb0(%innerIv: index):
        sched.stage inputs() reads(%in : memref<i32>) writes(%out : memref<i32>) {
        ^bb0(%j: index, %r: memref<i32>, %w: memref<i32>):
          %v = memref.load %r[] : memref<i32>
          memref.store %v, %w[] : memref<i32>
        }
      }
    }
  }
  return
}

// -----

func.func @select_between_ports(%n: index, %cond: i1, %lhs: memref<i32>, %rhs: memref<i32>) {
  sched.pipeline %n {
  ^bb0(%iv: index):
    sched.stage inputs(%cond : i1) reads(%lhs, %rhs : memref<i32>, memref<i32>) writes() {
    ^bb0(%i: index, %choose: i1, %a: memref<i32>, %b: memref<i32>):
      %selected = arith.select %choose, %a, %b : memref<i32>
      %value = memref.load %selected[] : memref<i32>
    }
  }
  return
}

// -----

func.func @select_write_ports_and_private_buffer(%n: index, %first: i1, %use_port: i1, %lhs: memref<1xi32>, %rhs: memref<1xi32>) {
  sched.pipeline %n {
  ^bb0(%iv: index):
    sched.stage inputs(%first, %use_port : i1, i1) reads() writes(%lhs, %rhs : memref<1xi32>, memref<1xi32>) {
    ^bb0(%i: index, %choose: i1, %external: i1, %a: memref<1xi32>, %b: memref<1xi32>):
      %local = memref.alloca() : memref<1xi32>
      %port = arith.select %choose, %a, %b : memref<1xi32>
      %dst = arith.select %external, %port, %local : memref<1xi32>
      %view = memref.cast %dst : memref<1xi32> to memref<?xi32>
      %c0 = arith.constant 0 : index
      %value = arith.constant 7 : i32
      memref.store %value, %view[%c0] : memref<?xi32>
    }
  }
  return
}

// -----

func.func @selected_store_requires_both_write_ports(%n: index, %cond: i1, %src: memref<i32>, %dst: memref<i32>) {
  sched.pipeline %n {
  ^bb0(%iv: index):
    sched.stage inputs(%cond : i1) reads(%src : memref<i32>) writes(%dst : memref<i32>) {
    ^bb0(%i: index, %choose: i1, %r: memref<i32>, %w: memref<i32>):
      %selected = arith.select %choose, %w, %r : memref<i32>
      %value = memref.load %r[] : memref<i32>
      // expected-error @+1 {{requires a writes declaration}}
      memref.store %value, %selected[] : memref<i32>
    }
  }
  return
}

// -----

memref.global "private" @buffer : memref<i32>
func.func @select_with_undeclared_buffer(%n: index, %cond: i1, %src: memref<i32>) {
  sched.pipeline %n {
  ^bb0(%iv: index):
    sched.stage inputs(%cond : i1) reads(%src : memref<i32>) writes() {
    ^bb0(%i: index, %choose: i1, %r: memref<i32>):
      %global = memref.get_global @buffer : memref<i32>
      %selected = arith.select %choose, %global, %r : memref<i32>
      // expected-error @+1 {{cannot verify which stage port or local allocation the accessed memref belongs to}}
      %value = memref.load %selected[] : memref<i32>
    }
  }
  return
}

// -----

// MMAD accumulates into its destination when init_condition is false.
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  func.func @loop_accumulator(%n: index, %a: memref<16x16xf16>, %b: memref<16x16xf16>) {
    %state = memref.alloc() : memref<16x16xf32, #hivm.address_space<cc>>
    sched.pipeline %iv in %n {
      sched.stage offset 0 inputs()
          reads(%a, %b, %state : memref<16x16xf16>, memref<16x16xf16>, memref<16x16xf32, #hivm.address_space<cc>>)
          writes(%state : memref<16x16xf32, #hivm.address_space<cc>>)
          attributes {hivm.tcore_type = #hivm.tcore_type<CUBE>} {
        %c16 = arith.constant 16 : index
        %c0 = arith.constant 0 : index
        %init = arith.cmpi eq, %iv, %c0 : index
        %left = bufferization.to_tensor %a : memref<16x16xf16>
        %right = bufferization.to_tensor %b : memref<16x16xf16>
        hivm.hir.mmadL1 ins(%left, %right, %init, %c16, %c16, %c16 : tensor<16x16xf16>, tensor<16x16xf16>, i1, index, index, index)
            outs(%state : memref<16x16xf32, #hivm.address_space<cc>>)
      }
    }
    return
  }
}

// -----

func.func @write_only_store(%n: index, %state: memref<i32>) {
  sched.pipeline %iv in %n {
    // expected-error @+1 {{reads operand #0 has no Read effect}}
    sched.stage inputs() reads(%state : memref<i32>) writes(%state : memref<i32>) {
      %zero = arith.constant 0 : i32
      memref.store %zero, %state[] : memref<i32>
    }
  }
  return
}

// -----

// GM operands are visible on the ports, including writes through a cast.
func.func @external_io(%n: index, %src: memref<?xi32>, %dst: memref<8xi32>) {
  sched.pipeline %iv in %n {
    sched.stage reads(%src : memref<?xi32>) writes(%dst : memref<8xi32>) inputs() {
      %v = memref.load %src[%iv] : memref<?xi32>
      %view = memref.cast %dst : memref<8xi32> to memref<?xi32>
      memref.store %v, %view[%iv] : memref<?xi32>
    }
  }
  return
}

// -----

// A write-only DPS destination cannot justify a read port.
func.func @overwrite(%n: index, %src: memref<16xf32>, %dst: memref<16xf32>) {
  sched.pipeline %iv in %n {
    // expected-error @+1 {{reads operand #1 has no Read effect}}
    sched.stage reads(%src, %dst : memref<16xf32>, memref<16xf32>) writes(%dst : memref<16xf32>) inputs() {
      hivm.hir.vabs ins(%src : memref<16xf32>) outs(%dst : memref<16xf32>)
    }
  }
  return
}

// -----

// Nested stage effects are checked at the outer stage boundary.
func.func @nested_input(%n: index, %buf: memref<index>) {
  sched.pipeline %iv in %n {
    sched.stage inputs() reads(%buf : memref<index>) writes() {
      sched.pipeline %j in %iv {
        // expected-error @+1 {{requires a writes declaration}}
        sched.stage reads() writes(%buf : memref<index>) inputs() {
          memref.store %j, %buf[] : memref<index>
        }
      }
    }
  }
  return
}

// -----

// The VECTOR reduction in iteration i controls the CUBE accumulation in
// the next issue round. The workspace is backed by an external argument.
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  func.func @vector_sum_controls_mmad(%n: index, %base: memref<?xi8>,
                                      %src: memref<16xf32>,
                                      %a: memref<16x16xf16>, %b: memref<16x16xf16>,
                                      %acc: memref<16x16xf32, #hivm.address_space<cc>>) {
    sched.pipeline %iv in %n {
      %ws = memref_ext.alloc_workspace() from %base : from memref<?xi8> to memref<1xf32>
      annotation.mark %ws {hivm.multi_buffer = 2 : i32} : memref<1xf32>
      sched.stage offset 0 reads(%src : memref<16xf32>) writes(%ws : memref<1xf32>) inputs()
          attributes {hivm.tcore_type = #hivm.tcore_type<VECTOR>} {
        %x = bufferization.to_tensor %src restrict : memref<16xf32>
        %init = tensor.empty() : tensor<1xf32>
        %sum = hivm.hir.vreduce <sum> ins(%x : tensor<16xf32>) outs(%init : tensor<1xf32>) reduce_dims = [0] -> tensor<1xf32>
        hivm.hir.store ins(%sum : tensor<1xf32>) outs(%ws : memref<1xf32>) {"hivm.inserted-store", hivm.tcore_type = #hivm.tcore_type<VECTOR>}
      }
      sched.stage offset 1 inputs()
          reads(%a, %b, %ws, %acc : memref<16x16xf16>, memref<16x16xf16>, memref<1xf32>, memref<16x16xf32, #hivm.address_space<cc>>)
          writes(%acc : memref<16x16xf32, #hivm.address_space<cc>>)
          attributes {hivm.tcore_type = #hivm.tcore_type<CUBE>} {
        %zero = arith.constant 0.0 : f32
        %c0 = arith.constant 0 : index
        %c16 = arith.constant 16 : index
        %view = bufferization.to_tensor %ws restrict writable : memref<1xf32>
        %sum = tensor.extract %view[%c0] : tensor<1xf32>
        %reset = arith.cmpf ogt, %sum, %zero : f32
        %first = arith.cmpi eq, %iv, %c0 : index
        %init = arith.ori %first, %reset : i1
        %lhs = bufferization.to_tensor %a : memref<16x16xf16>
        %rhs = bufferization.to_tensor %b : memref<16x16xf16>
        hivm.hir.mmadL1 ins(%lhs, %rhs, %init, %c16, %c16, %c16 : tensor<16x16xf16>, tensor<16x16xf16>, i1, index, index, index)
            outs(%acc : memref<16x16xf32, #hivm.address_space<cc>>)
      }
    }
    return
  }
}

// -----

// A computed scalar already has the element type, so it can be stored directly.
func.func @vector_scalar_slot(%n: index, %src: memref<?xf32>, %dst: memref<?xf32>) {
  sched.pipeline %iv in %n {
    %slot = memref.alloc() : memref<f32>
    sched.stage offset 0 reads(%src : memref<?xf32>) writes(%slot : memref<f32>) inputs()
        attributes {hivm.tcore_type = #hivm.tcore_type<VECTOR>} {
      %x = memref.load %src[%iv] : memref<?xf32>
      %square = arith.mulf %x, %x : f32
      memref.store %square, %slot[] : memref<f32>
    }
    sched.stage offset 1 reads(%slot : memref<f32>) writes(%dst : memref<?xf32>) inputs()
        attributes {hivm.tcore_type = #hivm.tcore_type<VECTOR>} {
      %value = memref.load %slot[] : memref<f32>
      memref.store %value, %dst[%iv] : memref<?xf32>
    }
  }
  return
}

// -----

!cc = memref<16x16xf32, #hivm.address_space<cc>>
!ab = memref<16x16xf16>
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  func.func @missing_accumulator_read(%n: index, %a: !ab, %b: !ab, %state: !cc) {
    sched.pipeline %iv in %n {
      sched.stage reads(%a, %b : !ab, !ab) writes(%state : !cc) inputs() {
        %c16 = arith.constant 16 : index
        %c0 = arith.constant 0 : index
        %init = arith.cmpi eq, %iv, %c0 : index
        %left = bufferization.to_tensor %a : !ab
        %right = bufferization.to_tensor %b : !ab
        // expected-error @+1 {{requires a reads declaration}}
        hivm.hir.mmadL1 ins(%left, %right, %init, %c16, %c16, %c16 : tensor<16x16xf16>, tensor<16x16xf16>, i1, index, index, index)
            outs(%state : !cc)
      }
    }
    return
  }

  func.func @reset_accumulator(%n: index, %a: !ab, %b: !ab, %state: !cc) {
    sched.pipeline %iv in %n {
      sched.stage reads(%a, %b : !ab, !ab) writes(%state : !cc) inputs() {
        %c16 = arith.constant 16 : index
        %init = arith.constant true
        %left = bufferization.to_tensor %a : !ab
        %right = bufferization.to_tensor %b : !ab
        hivm.hir.mmadL1 ins(%left, %right, %init, %c16, %c16, %c16 : tensor<16x16xf16>, tensor<16x16xf16>, i1, index, index, index)
            outs(%state : !cc)
      }
    }
    return
  }
}

// -----

// All local matmul variants expose the old accumulator through the interface.
!ab = memref<16x16xi8>
!scale = memref<16xi8>
!cc = memref<16x16xf32>
func.func @mx_accumulator(%n: index, %a: !ab, %b: !ab, %s: !scale, %c: !cc) {
  sched.pipeline %iv in %n {
    sched.stage reads(%a, %b, %s : !ab, !ab, !scale) writes(%c : !cc) inputs(%n : index) {
      %init = arith.constant false
      // expected-error @+1 {{requires a reads declaration}}
      hivm.hir.mmadmxL1 ins(%a, %b, %s, %s, %init, %n, %n, %n : !ab, !ab, !scale, !scale, i1, index, index, index)
          outs(%c : !cc)
    }
  }
  return
}
