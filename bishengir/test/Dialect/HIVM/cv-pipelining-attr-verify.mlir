// RUN: bishengir-opt %s -split-input-file -verify-diagnostics

// -----// Positive: cv_pipelined_loop marks a pipelined loop //-----
func.func @pos_cv_pipelined_loop() {
  %c0 = arith.constant 0 : index
  %cN = arith.constant 100 : index
  %c1 = arith.constant 1 : index
  scf.for %i = %c0 to %cN step %c1 {
  } {hivm.cv_pipelined_loop}
  return
}

// -----// Negative: cv_pipelined_loop on a carrier outside the whitelist //-----
func.func @neg_cv_pipelined_loop_on_constant() {
  // expected-error@+1 {{'hivm.cv_pipelined_loop' cannot be attached to 'arith.constant'}}
  %c0 = arith.constant {hivm.cv_pipelined_loop} 0 : index
  return
}

// -----// Negative: cv_pipelined_loop must be a unit attribute //-----
func.func @neg_cv_pipelined_loop_not_unit() {
  %c0 = arith.constant 0 : index
  %cN = arith.constant 100 : index
  %c1 = arith.constant 1 : index
  // expected-error@+1 {{'hivm.cv_pipelined_loop' must be a unit attribute}}
  scf.for %i = %c0 to %cN step %c1 {
  } {hivm.cv_pipelined_loop = 1 : i32}
  return
}

// -----// Positive: preload_local_buffer marks a local buffer //-----
func.func @pos_preload_local_buffer() {
  %buf = memref.alloc() : memref<8x4xf32>
  annotation.mark %buf {hivm.preload_local_buffer} : memref<8x4xf32>
  return
}

// -----// Positive: preload_local_buffer directly on a pointer_cast //-----
func.func @pos_preload_local_buffer_on_pointer_cast() {
  %c127_i64 = arith.constant 127 : i64
  %c1 = arith.constant 1 : index
  %buf = hivm.hir.pointer_cast(%c127_i64) [%c1] {hivm.preload_local_buffer} : memref<?xi8>
  return
}

// -----// Negative: preload_local_buffer on a carrier outside the whitelist //-----
func.func @neg_preload_local_buffer_on_constant() {
  // expected-error@+1 {{'hivm.preload_local_buffer' cannot be attached to 'arith.constant'}}
  %c0 = arith.constant {hivm.preload_local_buffer} 0 : index
  return
}

// -----// Negative: preload_local_buffer must be a unit attribute //-----
func.func @neg_preload_local_buffer_not_unit() {
  %buf = memref.alloc() : memref<8x4xf32>
  // expected-error@+1 {{'hivm.preload_local_buffer' must be a unit attribute}}
  annotation.mark %buf {hivm.preload_local_buffer = 1 : i32} : memref<8x4xf32>
  return
}

// -----// Positive: cv_pipelined_multi_buffer on the mark of a workspace slot //-----
func.func @pos_cv_pipelined_multi_buffer() {
  %buf = memref.alloc() : memref<8x4xf32>
  annotation.mark %buf {hivm.cv_pipelined_multi_buffer} : memref<8x4xf32>
  return
}

// -----// Negative: cv_pipelined_multi_buffer on a carrier outside the whitelist //-----
func.func @neg_cv_pipelined_multi_buffer_on_constant() {
  // expected-error@+1 {{'hivm.cv_pipelined_multi_buffer' cannot be attached to 'arith.constant'}}
  %c0 = arith.constant {hivm.cv_pipelined_multi_buffer} 0 : index
  return
}

// -----// Negative: cv_pipelined_multi_buffer must be a unit attribute //-----
func.func @neg_cv_pipelined_multi_buffer_not_unit() {
  %buf = memref.alloc() : memref<8x4xf32>
  // expected-error@+1 {{'hivm.cv_pipelined_multi_buffer' must be a unit attribute}}
  annotation.mark %buf {hivm.cv_pipelined_multi_buffer = 1 : i32} : memref<8x4xf32>
  return
}

// -----// Positive: independent_preload_prefix on a split-off scope //-----
func.func @pos_independent_preload_prefix() {
  scope.scope : () -> () {
    scope.return
  } {hivm.independent_preload_prefix}
  return
}

// -----// Negative: independent_preload_prefix on a carrier outside the whitelist //-----
func.func @neg_independent_preload_prefix_on_constant() {
  // expected-error@+1 {{'hivm.independent_preload_prefix' cannot be attached to 'arith.constant'}}
  %c0 = arith.constant {hivm.independent_preload_prefix} 0 : index
  return
}

// -----// Negative: independent_preload_prefix must be a unit attribute //-----
func.func @neg_independent_preload_prefix_not_unit() {
  // expected-error@+1 {{'hivm.independent_preload_prefix' must be a unit attribute}}
  scope.scope : () -> () {
    scope.return
  } {hivm.independent_preload_prefix = 1 : i32}
  return
}

// -----// Positive: preload_workspace on the defining op of the workspace //-----
func.func @pos_preload_workspace() {
  %buf = memref.alloc() {hivm.preload_workspace} : memref<8x4xf32>
  return
}

// -----// Negative: preload_workspace must be a unit attribute //-----
func.func @neg_preload_workspace_not_unit() {
  // expected-error@+1 {{'hivm.preload_workspace' must be a unit attribute}}
  %buf = memref.alloc() {hivm.preload_workspace = 1 : i32} : memref<8x4xf32>
  return
}

// -----// Positive: load_preload on the independent Load scope it describes //-----
func.func @pos_load_preload() {
  scope.scope : () -> () {
    scope.return
  } {hivm.load_preload = 1 : i32, no_inline}
  return
}

// -----// Negative: load_preload must be an integer attribute //-----
func.func @neg_load_preload_not_int() {
  // expected-error@+1 {{'hivm.load_preload' must be an integer attribute}}
  scope.scope : () -> () {
    scope.return
  } {hivm.load_preload = "x"}
  return
}

// -----// Negative: load_preload only on scope.scope //-----
func.func @neg_load_preload_on_constant() {
  // expected-error@+1 {{'hivm.load_preload' cannot be attached to 'arith.constant'}}
  %c1 = arith.constant {hivm.load_preload = 1 : i32} 1 : index
  return
}

// -----// Positive: has_loop_carried_dep as a unit flag on a scope //-----
func.func @pos_has_loop_carried_dep() {
  scope.scope : () -> () {
    scope.return
  } {hivm.has_loop_carried_dep}
  return
}

// -----// Negative: has_loop_carried_dep must be a unit attribute //-----
func.func @neg_has_loop_carried_dep_not_unit() {
  // expected-error@+1 {{'hivm.has_loop_carried_dep' must be a unit attribute}}
  scope.scope : () -> () {
    scope.return
  } {hivm.has_loop_carried_dep = 1 : i32}
  return
}

// -----// Negative: has_loop_carried_dep only on scope.scope //-----
func.func @neg_has_loop_carried_dep_on_constant() {
  // expected-error@+1 {{'hivm.has_loop_carried_dep' cannot be attached to 'arith.constant'}}
  %c1 = arith.constant {hivm.has_loop_carried_dep} 1 : index
  return
}

// -----// Positive: legacy-cv-pipeline marks a loop pipelined by legacy CVPipelining //-----
func.func @pos_legacy_cv_pipeline() {
  %c0 = arith.constant 0 : index
  %cN = arith.constant 100 : index
  %c1 = arith.constant 1 : index
  scf.for %i = %c0 to %cN step %c1 {
  } {"hivm.legacy-cv-pipeline"}
  return
}

// -----// Negative: legacy-cv-pipeline on a carrier outside the whitelist //-----
func.func @neg_legacy_cv_pipeline_on_constant() {
  // expected-error@+1 {{'hivm.legacy-cv-pipeline' cannot be attached to 'arith.constant'}}
  %c0 = arith.constant {"hivm.legacy-cv-pipeline"} 0 : index
  return
}

// -----// Negative: legacy-cv-pipeline must be a unit attribute //-----
func.func @neg_legacy_cv_pipeline_not_unit() {
  %c0 = arith.constant 0 : index
  %cN = arith.constant 100 : index
  %c1 = arith.constant 1 : index
  // expected-error@+1 {{'hivm.legacy-cv-pipeline' must be a unit attribute}}
  scf.for %i = %c0 to %cN step %c1 {
  } {"hivm.legacy-cv-pipeline" = 1 : i32}
  return
}

// -----// Positive: cube_only / vec_only mark an scf.if that only contains one core type //-----
func.func @pos_core_only_marks(%cond: i1) {
  %c = arith.constant 0.0 : f32
  %a = scf.if %cond -> (f32) {
    scf.yield %c : f32
  } else {
    scf.yield %c : f32
  } {hivm.cube_only}
  %b = scf.if %cond -> (f32) {
    scf.yield %c : f32
  } else {
    scf.yield %c : f32
  } {hivm.vec_only}
  return
}

// -----// Negative: cube_only on a carrier outside the whitelist //-----
func.func @neg_cube_only_on_constant() {
  // expected-error@+1 {{'hivm.cube_only' cannot be attached to 'arith.constant'}}
  %c0 = arith.constant {hivm.cube_only} 0 : index
  return
}

// -----// Negative: vec_only must be a unit attribute //-----
func.func @neg_vec_only_not_unit() {
  %cond = arith.constant true
  %c = arith.constant 0.0 : f32
  // expected-error@+1 {{'hivm.vec_only' must be a unit attribute}}
  %a = scf.if %cond -> (f32) {
    scf.yield %c : f32
  } else {
    scf.yield %c : f32
  } {hivm.vec_only = 1 : i32}
  return
}

// -----// Positive: inserted-copy marks a copy emitted by the mix-CV load/store insertion //-----
func.func @pos_inserted_copy(%src: tensor<32xf32>) {
  %dst = memref.alloc() : memref<32xf32, #hivm.address_space<cbuf>>
  hivm.hir.copy ins(%src : tensor<32xf32>) outs(%dst : memref<32xf32, #hivm.address_space<cbuf>>) {"hivm.inserted-copy"}
  return
}

// -----// Negative: inserted-copy on a carrier outside the whitelist //-----
func.func @neg_inserted_copy_on_constant() {
  // expected-error@+1 {{'hivm.inserted-copy' cannot be attached to 'arith.constant'}}
  %c0 = arith.constant {"hivm.inserted-copy"} 0 : index
  return
}

// -----// Negative: inserted-copy must be a unit attribute //-----
func.func @neg_inserted_copy_not_unit(%src: tensor<32xf32>) {
  %dst = memref.alloc() : memref<32xf32, #hivm.address_space<cbuf>>
  // expected-error@+1 {{'hivm.inserted-copy' must be a unit attribute}}
  hivm.hir.copy ins(%src : tensor<32xf32>) outs(%dst : memref<32xf32, #hivm.address_space<cbuf>>) {"hivm.inserted-copy" = 1 : i32}
  return
}

// -----// Positive: inserted-load marks a load emitted by the mix-CV load/store insertion //-----
func.func @pos_inserted_load(%src: tensor<16x16xf32>) {
  %dst = tensor.empty() : tensor<16x16xf32>
  %t = hivm.hir.load ins(%src : tensor<16x16xf32>) outs(%dst : tensor<16x16xf32>) {"hivm.inserted-load"} -> tensor<16x16xf32>
  return
}

// -----// Negative: inserted-load on a carrier outside the whitelist //-----
func.func @neg_inserted_load_on_store(%src: tensor<16x16xf32>) {
  %dst = tensor.empty() : tensor<16x16xf32>
  // expected-error@+1 {{'hivm.inserted-load' cannot be attached to 'hivm.hir.store'}}
  %t = hivm.hir.store ins(%src : tensor<16x16xf32>) outs(%dst : tensor<16x16xf32>) {"hivm.inserted-load"} -> tensor<16x16xf32>
  return
}

// -----// Negative: inserted-load must be a unit attribute //-----
func.func @neg_inserted_load_not_unit(%src: tensor<16x16xf32>) {
  %dst = tensor.empty() : tensor<16x16xf32>
  // expected-error@+1 {{'hivm.inserted-load' must be a unit attribute}}
  %t = hivm.hir.load ins(%src : tensor<16x16xf32>) outs(%dst : tensor<16x16xf32>) {"hivm.inserted-load" = 1 : i32} -> tensor<16x16xf32>
  return
}

// -----// Positive: inserted-store marks a store emitted by the mix-CV load/store insertion //-----
func.func @pos_inserted_store(%src: tensor<16x16xf32>) {
  %dst = tensor.empty() : tensor<16x16xf32>
  %t = hivm.hir.store ins(%src : tensor<16x16xf32>) outs(%dst : tensor<16x16xf32>) {"hivm.inserted-store"} -> tensor<16x16xf32>
  return
}

// -----// Negative: inserted-store on a carrier outside the whitelist //-----
func.func @neg_inserted_store_on_load(%src: tensor<16x16xf32>) {
  %dst = tensor.empty() : tensor<16x16xf32>
  // expected-error@+1 {{'hivm.inserted-store' cannot be attached to 'hivm.hir.load'}}
  %t = hivm.hir.load ins(%src : tensor<16x16xf32>) outs(%dst : tensor<16x16xf32>) {"hivm.inserted-store"} -> tensor<16x16xf32>
  return
}

// -----// Negative: inserted-store must be a unit attribute //-----
func.func @neg_inserted_store_not_unit(%src: tensor<16x16xf32>) {
  %dst = tensor.empty() : tensor<16x16xf32>
  // expected-error@+1 {{'hivm.inserted-store' must be a unit attribute}}
  %t = hivm.hir.store ins(%src : tensor<16x16xf32>) outs(%dst : tensor<16x16xf32>) {"hivm.inserted-store" = 1 : i32} -> tensor<16x16xf32>
  return
}

// -----// Positive: tightly_coupled_buffer marks a CV tightly coupled buffer //-----
func.func @pos_tightly_coupled_buffer() {
  %buf = memref.alloc() : memref<16xf32>
  annotation.mark %buf {hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<0>} : memref<16xf32>
  return
}

// -----// Negative: tightly_coupled_buffer on a carrier outside the whitelist //-----
func.func @neg_tightly_coupled_buffer_on_alloc() {
  // expected-error@+1 {{'hivm.tightly_coupled_buffer' cannot be attached to 'memref.alloc'}}
  %buf = memref.alloc() {hivm.tightly_coupled_buffer = #hivm.tightly_coupled_buffer<0>} : memref<16xf32>
  return
}

// -----// Negative: tightly_coupled_buffer must be a #hivm.tightly_coupled_buffer value //-----
func.func @neg_tightly_coupled_buffer_not_tcb() {
  %buf = memref.alloc() : memref<16xf32>
  // expected-error@+1 {{'hivm.tightly_coupled_buffer' must be a #hivm.tightly_coupled_buffer<...> value (a buffer id)}}
  annotation.mark %buf {hivm.tightly_coupled_buffer = 1 : i32} : memref<16xf32>
  return
}

// -----// Positive: tcore_type_marker records the core type of a marked value //-----
func.func @pos_tcore_type_marker(%value: i32) {
  annotation.mark %value {hivm.tcore_type_marker = #hivm.tcore_type_marker<VECTOR>} : i32
  return
}

// -----// Negative: tcore_type_marker on a carrier outside the whitelist //-----
func.func @neg_tcore_type_marker_on_constant() {
  // expected-error@+1 {{'hivm.tcore_type_marker' cannot be attached to 'arith.constant'}}
  %c0 = arith.constant {hivm.tcore_type_marker = #hivm.tcore_type_marker<VECTOR>} 0 : index
  return
}

// -----// Negative: tcore_type_marker must be a #hivm.tcore_type_marker value //-----
func.func @neg_tcore_type_marker_not_marker(%value: i32) {
  // expected-error@+1 {{'hivm.tcore_type_marker' must be a #hivm.tcore_type_marker<...> value (a core type)}}
  annotation.mark %value {hivm.tcore_type_marker = 1 : i32} : i32
  return
}

// -----// Positive: inserted-tensor marks a tensor.empty emitted by the mix-CV load/store insertion //-----
func.func @pos_inserted_tensor() -> tensor<16xf32> {
  %t = tensor.empty() {"hivm.inserted-tensor"} : tensor<16xf32>
  return %t : tensor<16xf32>
}

// -----// Negative: inserted-tensor on a carrier outside the whitelist //-----
func.func @neg_inserted_tensor_on_alloc() {
  // expected-error@+1 {{'hivm.inserted-tensor' cannot be attached to 'memref.alloc'}}
  %buf = memref.alloc() {"hivm.inserted-tensor"} : memref<16xf32>
  return
}

// -----// Negative: inserted-tensor must be a unit attribute //-----
func.func @neg_inserted_tensor_not_unit() -> tensor<16xf32> {
  // expected-error@+1 {{'hivm.inserted-tensor' must be a unit attribute}}
  %t = tensor.empty() {"hivm.inserted-tensor" = 1 : i32} : tensor<16xf32>
  return %t : tensor<16xf32>
}

// -----// Positive: multi_buffer gives the slot count of a multi-buffered preload buffer //-----
func.func @pos_multi_buffer() {
  %a = memref.alloc() : memref<16xf32>
  %b = memref.alloc() : memref<16xf32>
  annotation.mark %a {hivm.multi_buffer = 1 : i32} : memref<16xf32>
  annotation.mark %b {hivm.multi_buffer = 2 : i32} : memref<16xf32>
  return
}

// -----// Negative: multi_buffer must be >= 1 //-----
func.func @neg_multi_buffer_zero() {
  %buf = memref.alloc() : memref<16xf32>
  // expected-error@+1 {{'hivm.multi_buffer' must be >= 1, got 0}}
  annotation.mark %buf {hivm.multi_buffer = 0 : i32} : memref<16xf32>
  return
}

// -----// Negative: multi_buffer must be an i32 integer attribute //-----
func.func @neg_multi_buffer_not_i32() {
  %buf = memref.alloc() : memref<16xf32>
  // expected-error@+1 {{'hivm.multi_buffer' must be an i32 integer attribute}}
  annotation.mark %buf {hivm.multi_buffer = 2 : i64} : memref<16xf32>
  return
}

// -----// Negative: multi_buffer on a carrier outside the whitelist //-----
func.func @neg_multi_buffer_on_alloc() {
  // expected-error@+1 {{'hivm.multi_buffer' cannot be attached to 'memref.alloc'}}
  %buf = memref.alloc() {hivm.multi_buffer = 2 : i32} : memref<16xf32>
  return
}
