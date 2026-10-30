// REQUIRES: enable_triton_ir_compiless
// RUN: bishengir-opt %s --infer-simt-vf-memory-effect --split-input-file | FileCheck %s

// TTIR pointer arithmetic must trace back through the frontend's memref bridge.
// The index buffer contributes addresses, but the store writes only %output.
// CHECK-LABEL: func.func @indexed_copy(
// CHECK-SAME: %{{.*}}: memref<?xf32> {hivm.memory_effect = #hivm.memory_effect<read>}
// CHECK-SAME: %{{.*}}: memref<?xi32> {hivm.memory_effect = #hivm.memory_effect<read>}
// CHECK-SAME: %{{.*}}: memref<?xf32> {hivm.memory_effect = #hivm.memory_effect<write>}
func.func @indexed_copy(%input: memref<?xf32>, %indices: memref<?xi32>,
                        %output: memref<?xf32>)
    attributes {hivm.vf_mode = #hivm.vf_mode<SIMT>} {
  %ip = builtin.unrealized_conversion_cast %input : memref<?xf32> to !tt.ptr<f32>
  %xp = builtin.unrealized_conversion_cast %indices : memref<?xi32> to !tt.ptr<i32>
  %op = builtin.unrealized_conversion_cast %output : memref<?xf32> to !tt.ptr<f32>
  %range = tt.make_range {start = 0 : i32, end = 128 : i32} : tensor<128xi32>
  %xps = tt.splat %xp : !tt.ptr<i32> -> tensor<128x!tt.ptr<i32>>
  %xptrs = tt.addptr %xps, %range : tensor<128x!tt.ptr<i32>>, tensor<128xi32>
  %offsets = tt.load %xptrs : tensor<128x!tt.ptr<i32>>
  %ips = tt.splat %ip : !tt.ptr<f32> -> tensor<128x!tt.ptr<f32>>
  %iptrs = tt.addptr %ips, %offsets : tensor<128x!tt.ptr<f32>>, tensor<128xi32>
  %value = tt.load %iptrs : tensor<128x!tt.ptr<f32>>
  %ops = tt.splat %op : !tt.ptr<f32> -> tensor<128x!tt.ptr<f32>>
  %optrs = tt.addptr %ops, %offsets : tensor<128x!tt.ptr<f32>>, tensor<128xi32>
  tt.store %optrs, %value : tensor<128x!tt.ptr<f32>>
  return
}

// -----

// Both selected roots are read, and a later write to %a merges its effect.
// CHECK-LABEL: func.func @selected_in_place(
// CHECK-SAME: %{{.*}}: memref<?xf32> {hivm.memory_effect = #hivm.memory_effect<read_write>}
// CHECK-SAME: %{{.*}}: memref<?xf32> {hivm.memory_effect = #hivm.memory_effect<read>}
func.func @selected_in_place(%a: memref<?xf32>, %b: memref<?xf32>, %cond: i1)
    attributes {hivm.vf_mode = #hivm.vf_mode<SIMT>} {
  %ap = builtin.unrealized_conversion_cast %a : memref<?xf32> to !tt.ptr<f32>
  %bp = builtin.unrealized_conversion_cast %b : memref<?xf32> to !tt.ptr<f32>
  %selected = arith.select %cond, %ap, %bp : !tt.ptr<f32>
  %value = tt.load %selected : !tt.ptr<f32>
  tt.store %ap, %value : !tt.ptr<f32>
  return
}

// -----

// Atomics both read and write their destination even without separate loads.
// CHECK-LABEL: func.func @atomic_accesses(
// CHECK-SAME: %{{[^: ]+}}: memref<?xi32> {hivm.memory_effect = #hivm.memory_effect<read_write>}
// CHECK-SAME: %{{[^: ]+}}: memref<?xi32> {hivm.memory_effect = #hivm.memory_effect<read_write>}
func.func @atomic_accesses(%rmw: memref<?xi32>, %cas: memref<?xi32>)
    attributes {hivm.vf_mode = #hivm.vf_mode<SIMT>} {
  %rp = builtin.unrealized_conversion_cast %rmw : memref<?xi32> to !tt.ptr<i32>
  %cp = builtin.unrealized_conversion_cast %cas : memref<?xi32> to !tt.ptr<i32>
  %zero = arith.constant 0 : i32
  %one = arith.constant 1 : i32
  %old_rmw = tt.atomic_rmw add, relaxed, gpu, %rp, %one : (!tt.ptr<i32>, i32) -> i32
  %old_cas = tt.atomic_cas acq_rel, gpu, %cp, %zero, %one : (!tt.ptr<i32>, i32, i32) -> i32
  return
}

// -----

// A load followed by an atomic write must not make its caller's buffer read-only.
// CHECK-LABEL: func.func @atomic_caller(
// CHECK-NOT: read_only
// CHECK: call @read_then_atomic
func.func @atomic_caller(%tensor: tensor<128xf32>) {
  %buffer = bufferization.to_memref %tensor : memref<128xf32>
  call @read_then_atomic(%buffer) : (memref<128xf32>) -> ()
  return
}

// CHECK-LABEL: func.func @read_then_atomic(
// CHECK-SAME: %{{.*}}: memref<128xf32> {hivm.memory_effect = #hivm.memory_effect<read_write>}
func.func @read_then_atomic(%buffer: memref<128xf32>)
    attributes {hivm.vf_mode = #hivm.vf_mode<SIMT>} {
  %ptr = builtin.unrealized_conversion_cast %buffer : memref<128xf32> to !tt.ptr<f32>
  %value = tt.load %ptr : !tt.ptr<f32>
  %old = tt.atomic_rmw fadd, relaxed, gpu, %ptr, %value : (!tt.ptr<f32>, f32) -> f32
  return
}

// -----

// The pointer recurrence may reach both its initial buffer and a yielded root.
// CHECK-LABEL: func.func @loop_carried_pointer(
// CHECK-SAME: %{{[^: ]+}}: memref<?xf32> {hivm.memory_effect = #hivm.memory_effect<read_write>}
// CHECK-SAME: %{{[^: ]+}}: memref<?xf32> {hivm.memory_effect = #hivm.memory_effect<read_write>}
func.func @loop_carried_pointer(%a: memref<?xf32>, %b: memref<?xf32>,
                                %count: index, %cond: i1)
    attributes {hivm.vf_mode = #hivm.vf_mode<SIMT>} {
  %ap = builtin.unrealized_conversion_cast %a : memref<?xf32> to !tt.ptr<f32>
  %bp = builtin.unrealized_conversion_cast %b : memref<?xf32> to !tt.ptr<f32>
  %zero = arith.constant 0 : index
  %step = arith.constant 1 : index
  %offset = arith.constant 1 : i32
  %one = arith.constant 1.0 : f32
  %end = scf.for %i = %zero to %count step %step iter_args(%ptr = %ap) -> (!tt.ptr<f32>) {
    %value = tt.load %ptr : !tt.ptr<f32>
    %updated = arith.addf %value, %one : f32
    tt.store %ptr, %updated : !tt.ptr<f32>
    %next = tt.addptr %ptr, %offset : !tt.ptr<f32>, i32
    %selected = arith.select %cond, %next, %bp : !tt.ptr<f32>
    scf.yield %selected : !tt.ptr<f32>
  }
  return
}

// -----

// A result can be the initial pointer (zero trips) or the yielded pointer.
// CHECK-LABEL: func.func @loop_result_pointer(
// CHECK-SAME: %{{[^: ]+}}: memref<?xf32> {hivm.memory_effect = #hivm.memory_effect<write>}
// CHECK-SAME: %{{[^: ]+}}: memref<?xf32> {hivm.memory_effect = #hivm.memory_effect<write>}
func.func @loop_result_pointer(%a: memref<?xf32>, %b: memref<?xf32>, %count: index)
    attributes {hivm.vf_mode = #hivm.vf_mode<SIMT>} {
  %ap = builtin.unrealized_conversion_cast %a : memref<?xf32> to !tt.ptr<f32>
  %bp = builtin.unrealized_conversion_cast %b : memref<?xf32> to !tt.ptr<f32>
  %zero = arith.constant 0 : index
  %step = arith.constant 1 : index
  %one = arith.constant 1.0 : f32
  %end:2 = scf.for %i = %zero to %count step %step iter_args(%unused = %bp, %ptr = %ap) -> (!tt.ptr<f32>, !tt.ptr<f32>) {
    scf.yield %unused, %bp : !tt.ptr<f32>, !tt.ptr<f32>
  }
  tt.store %end#1, %one : !tt.ptr<f32>
  return
}
