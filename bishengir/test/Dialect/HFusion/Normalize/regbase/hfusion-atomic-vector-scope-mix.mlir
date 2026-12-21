// RUN: bishengir-opt %s -hacc-append-device-spec=target=Ascend950PR_9589 --hfusion-normalize-ops -hivm-split-mix-kernel | FileCheck %s

// A mix kernel's software atomic decompose is a vector scope. Without it, the
// staging memref.copy is CUBE_OR_VECTOR and the cube clone keeps a cbuf-to-cbuf
// copy that CopyOp::getPipe rejects during plan-memory.

// CHECK-LABEL: func.func @mix_atomic_cas_mix_aic
// CHECK-NOT: scope.scope
// CHECK-NOT: memref.copy
// CHECK: symbol = "mmad"
// CHECK: return
// CHECK-LABEL: func.func @mix_atomic_cas_mix_aiv
// CHECK-NOT: symbol = "mmad"
// CHECK: scope.scope : () -> () {
// CHECK: memref.copy
// CHECK: scope.return
// CHECK: } {hivm.allow_flatten, hivm.tcore_type = #hivm.tcore_type<VECTOR>}

// CHECK-LABEL: func.func @mix_atomic_or_mix_aic
// CHECK-NOT: scope.scope
// CHECK-NOT: memref.copy
// CHECK: symbol = "mmad"
// CHECK: return
// CHECK-LABEL: func.func @mix_atomic_or_mix_aiv
// CHECK-NOT: symbol = "mmad"
// CHECK: scope.scope : () -> () {
// CHECK: memref.copy
// CHECK: scope.return
// CHECK: } {hivm.allow_flatten, hivm.tcore_type = #hivm.tcore_type<VECTOR>}

module attributes {hacc.target = #hacc.target<"Ascend950PR_9589">} {
  func.func @mix_atomic_cas(%arg0: memref<?xi8> {hacc.arg_type = #hacc.arg_type<sync_block_lock>}, %gm: memref<16x16xi32>) attributes {SyncBlockLockArgIdx = 0 : i64, hivm.func_core_type = #hivm.func_core_type<MIX>, mix_mode = "mix"} {
    %c0_i32 = arith.constant 0 : i32
    %cmp = memref.alloc() : memref<16x16xi32>
    %new = memref.alloc() : memref<16x16xi32>
    linalg.fill ins(%c0_i32 : i32) outs(%cmp : memref<16x16xi32>)
    linalg.fill ins(%c0_i32 : i32) outs(%new : memref<16x16xi32>)
    hivm.hir.custom {hivm.pipe = #hivm.pipe<PIPE_S>, hivm.tcore_type = #hivm.tcore_type<CUBE>, symbol = "mmad"} "mmad"
    hfusion.atomic_cas ins(%cmp, %new : memref<16x16xi32>, memref<16x16xi32>) outs(%gm : memref<16x16xi32>)
    return
  }

  func.func @mix_atomic_or(%arg0: memref<?xi8> {hacc.arg_type = #hacc.arg_type<sync_block_lock>}, %gm: memref<16x16xi32>) attributes {SyncBlockLockArgIdx = 0 : i64, hivm.func_core_type = #hivm.func_core_type<MIX>, mix_mode = "mix"} {
    %c0_i32 = arith.constant 0 : i32
    %src = memref.alloc() : memref<16x16xi32>
    linalg.fill ins(%c0_i32 : i32) outs(%src : memref<16x16xi32>)
    hivm.hir.custom {hivm.pipe = #hivm.pipe<PIPE_S>, hivm.tcore_type = #hivm.tcore_type<CUBE>, symbol = "mmad"} "mmad"
    hfusion.store {atomic_kind = #hfusion.atomic_kind<or>} ins(%src : memref<16x16xi32>) outs(%gm : memref<16x16xi32>)
    return
  }
}
