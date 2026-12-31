// RUN: bishengir-opt %s -hivm-bmu-plan=enabled -split-input-file -verify-diagnostics | FileCheck %s
// design: bmu#r.diagnose

// The plan reports why a buffer stays on the static plan, so that the
// structure, multi-buffer, pipe and capacity cases can be told apart without
// reading the pass source (design r.diagnose).

// -----

// An allocation with no writer has no pipe to be ordered with.
module attributes {hacc.target = #hacc.target<"Ascend960">, dlti.target_system_spec = #dlti.target_system_spec<"NPU" : #hacc.target_device_spec<#dlti.dl_entry<"UB_SIZE", 3080192 : i32>, #dlti.dl_entry<"L1_SIZE", 4194304 : i32>, #dlti.dl_entry<"L0C_SIZE", 2097152 : i32>, #dlti.dl_entry<"UB_ALIGN_SIZE", 256 : i32>, #dlti.dl_entry<"L1_ALIGN_SIZE", 256 : i32>, #dlti.dl_entry<"L0C_ALIGN_SIZE", 4096 : i32>>>} {
  // CHECK-LABEL: func.func @no_writer
  // CHECK-NOT: bmu.region_alloc
  // expected-remark@+1 {{bmu plan: the allocation has no writer pipe for the ubuf buffer; keeping the static plan for it}}
  func.func @no_writer(%dst : memref<16x16x16xf16, #hivm.address_space<gm>>) attributes {hacc.entry, hacc.function_kind = #hacc.function_kind<DEVICE>, hivm.func_core_type = #hivm.func_core_type<AIV>} {
    %lbWar = arith.constant 0 : index
    %stepWar = arith.constant 1 : index
    %ubWar = arith.constant 8 : index
    scf.for %iterWar = %lbWar to %ubWar step %stepWar {
      %ub = memref.alloc() : memref<16x16x16xf16, #hivm.address_space<ub>>
      hivm.hir.store ins(%ub : memref<16x16x16xf16, #hivm.address_space<ub>>)
                     outs(%dst : memref<16x16x16xf16, #hivm.address_space<gm>>)
    }
    return
  }
}

// -----

// An allocation that escapes its block through a terminator is not structurally
// claimable: the release would free memory that is read after the loop.
module attributes {hacc.target = #hacc.target<"Ascend960">, dlti.target_system_spec = #dlti.target_system_spec<"NPU" : #hacc.target_device_spec<#dlti.dl_entry<"UB_SIZE", 3080192 : i32>, #dlti.dl_entry<"L1_SIZE", 4194304 : i32>, #dlti.dl_entry<"L0C_SIZE", 2097152 : i32>, #dlti.dl_entry<"UB_ALIGN_SIZE", 256 : i32>, #dlti.dl_entry<"L1_ALIGN_SIZE", 256 : i32>, #dlti.dl_entry<"L0C_ALIGN_SIZE", 4096 : i32>>>} {
  // CHECK-LABEL: func.func @escaping_alloc
  // CHECK-NOT: bmu.region_alloc
  // expected-remark@+1 {{bmu plan: the allocation is not structurally claimable (escape, nested region or dynamic size) for the ubuf buffer; keeping the static plan for it}}
  func.func @escaping_alloc(%lb : index, %ubBound : index, %step : index,
                            %init : memref<16x16x16xf16, #hivm.address_space<ub>>) attributes {hacc.entry, hacc.function_kind = #hacc.function_kind<DEVICE>, hivm.func_core_type = #hivm.func_core_type<AIV>} {
    %res = scf.for %i = %lb to %ubBound step %step
        iter_args(%it = %init) -> (memref<16x16x16xf16, #hivm.address_space<ub>>) {
      %ub = memref.alloc() : memref<16x16x16xf16, #hivm.address_space<ub>>
      scf.yield %ub : memref<16x16x16xf16, #hivm.address_space<ub>>
    }
    return
  }
}

// -----

// A marked buffer carried across iterations keeps its slots, and the remark says
// that the veto was the marking rather than the structure.
module attributes {hacc.target = #hacc.target<"Ascend960">, dlti.target_system_spec = #dlti.target_system_spec<"NPU" : #hacc.target_device_spec<#dlti.dl_entry<"UB_SIZE", 3080192 : i32>, #dlti.dl_entry<"L1_SIZE", 4194304 : i32>, #dlti.dl_entry<"L0C_SIZE", 2097152 : i32>, #dlti.dl_entry<"UB_ALIGN_SIZE", 256 : i32>, #dlti.dl_entry<"L1_ALIGN_SIZE", 256 : i32>, #dlti.dl_entry<"L0C_ALIGN_SIZE", 4096 : i32>>>} {
  // CHECK-LABEL: func.func @multi_buffer_loop_carried
  // CHECK-NOT: bmu.region_alloc
  // expected-remark@+1 {{bmu plan: the multi-buffer marking is not foldable (loop-carried, preload or while condition region) for the ubuf buffer; keeping the static plan for it}}
  func.func @multi_buffer_loop_carried(%lb : index, %ubBound : index, %step : index) attributes {hacc.entry, hacc.function_kind = #hacc.function_kind<DEVICE>, hivm.func_core_type = #hivm.func_core_type<AIV>} {
    %lbWar = arith.constant 0 : index
    %stepWar = arith.constant 1 : index
    %ubWar = arith.constant 8 : index
    scf.for %iterWar = %lbWar to %ubWar step %stepWar {
      %empty = memref.alloc() : memref<16x16x16xf16, #hivm.address_space<ub>>
      annotation.mark %empty {hivm.multi_buffer = 2 : i32} : memref<16x16x16xf16, #hivm.address_space<ub>>
      %res = scf.for %i = %lb to %ubBound step %step
          iter_args(%it = %empty) -> (memref<16x16x16xf16, #hivm.address_space<ub>>) {
        scf.yield %it : memref<16x16x16xf16, #hivm.address_space<ub>>
      }
    }
    return
  }
}

// -----

// A footprint that exceeds the ring is the capacity class, and the remark
// reports a failed subset layout.
module attributes {hacc.target = #hacc.target<"Ascend960">, dlti.target_system_spec = #dlti.target_system_spec<"NPU" : #hacc.target_device_spec<#dlti.dl_entry<"UB_SIZE", 3080192 : i32>, #dlti.dl_entry<"L1_SIZE", 4194304 : i32>, #dlti.dl_entry<"L0C_SIZE", 2097152 : i32>, #dlti.dl_entry<"UB_ALIGN_SIZE", 256 : i32>, #dlti.dl_entry<"L1_ALIGN_SIZE", 256 : i32>, #dlti.dl_entry<"L0C_ALIGN_SIZE", 4096 : i32>>>} {
  // CHECK-LABEL: func.func @capacity_exceeded
  // CHECK-NOT: bmu.region_alloc
  // expected-remark@+1 {{bmu plan: the folded UB subset has no valid layout}}
  func.func @capacity_exceeded(%src : memref<64x64x30xf16, #hivm.address_space<gm>>,
                               %dst : memref<64x64x30xf16, #hivm.address_space<gm>>) attributes {hacc.entry, hacc.function_kind = #hacc.function_kind<DEVICE>, hivm.func_core_type = #hivm.func_core_type<AIV>} {
    %lbWar = arith.constant 0 : index
    %stepWar = arith.constant 1 : index
    %ubWar = arith.constant 8 : index
    scf.for %iterWar = %lbWar to %ubWar step %stepWar {
      %a = memref.alloc() : memref<64x64x30xf16, #hivm.address_space<ub>>
      %b = memref.alloc() : memref<64x64x30xf16, #hivm.address_space<ub>>
      hivm.hir.load ins(%src : memref<64x64x30xf16, #hivm.address_space<gm>>)
                    outs(%a : memref<64x64x30xf16, #hivm.address_space<ub>>)
      hivm.hir.load ins(%src : memref<64x64x30xf16, #hivm.address_space<gm>>)
                    outs(%b : memref<64x64x30xf16, #hivm.address_space<ub>>)
      hivm.hir.vadd ins(%a, %b : memref<64x64x30xf16, #hivm.address_space<ub>>, memref<64x64x30xf16, #hivm.address_space<ub>>)
                    outs(%a : memref<64x64x30xf16, #hivm.address_space<ub>>)
      hivm.hir.store ins(%a : memref<64x64x30xf16, #hivm.address_space<ub>>)
                     outs(%dst : memref<64x64x30xf16, #hivm.address_space<gm>>)
    }
    return
  }
}

// -----

// A dynamically sized allocation makes the whole function unanalysable, which is
// reported once at the function.
module attributes {hacc.target = #hacc.target<"Ascend960">, dlti.target_system_spec = #dlti.target_system_spec<"NPU" : #hacc.target_device_spec<#dlti.dl_entry<"UB_SIZE", 3080192 : i32>, #dlti.dl_entry<"L1_SIZE", 4194304 : i32>, #dlti.dl_entry<"L0C_SIZE", 2097152 : i32>, #dlti.dl_entry<"UB_ALIGN_SIZE", 256 : i32>, #dlti.dl_entry<"L1_ALIGN_SIZE", 256 : i32>, #dlti.dl_entry<"L0C_ALIGN_SIZE", 4096 : i32>>>} {
  // CHECK-LABEL: func.func @dynamic_size
  // CHECK-NOT: bmu.region_alloc
  // expected-remark@+1 {{bmu plan: the function contains an allocation outside the planned spaces or with a dynamic size or unsupported layout, so the whole function keeps the static plan}}
  func.func @dynamic_size(%n : index, %src : memref<?xf16, #hivm.address_space<gm>>,
                          %dst : memref<?xf16, #hivm.address_space<gm>>) attributes {hacc.entry, hacc.function_kind = #hacc.function_kind<DEVICE>, hivm.func_core_type = #hivm.func_core_type<AIV>} {
    %ub = memref.alloc(%n) : memref<?xf16, #hivm.address_space<ub>>
    hivm.hir.load ins(%src : memref<?xf16, #hivm.address_space<gm>>)
                  outs(%ub : memref<?xf16, #hivm.address_space<ub>>)
    hivm.hir.store ins(%ub : memref<?xf16, #hivm.address_space<ub>>)
                   outs(%dst : memref<?xf16, #hivm.address_space<gm>>)
    return
  }
  // Without a UB allocation, a dynamic L1 allocation is left to PlanMemory.
  // CHECK-LABEL: func.func @dynamic_l1_without_ub
  // CHECK: memref.alloc
  // CHECK-NOT: bmu.
  // CHECK: return
  func.func @dynamic_l1_without_ub(%n : index) attributes {hacc.entry, hacc.function_kind = #hacc.function_kind<DEVICE>, hivm.func_core_type = #hivm.func_core_type<AIV>} {
    %l1 = memref.alloc(%n) : memref<?xf16, #hivm.address_space<cbuf>>
    return
  }

  // With UB present, a dynamic L1 allocation still vetoes the whole function.
  // CHECK-LABEL: func.func @dynamic_l1_with_ub
  // CHECK-NOT: bmu.
  // CHECK: memref.alloc() : memref<16xf16, #hivm.address_space<ub>>
  // CHECK-NOT: bmu.
  // CHECK: return
  // expected-remark@+1 {{bmu plan: the function contains an allocation outside the planned spaces or with a dynamic size or unsupported layout, so the whole function keeps the static plan}}
  func.func @dynamic_l1_with_ub(%n : index) attributes {hacc.entry, hacc.function_kind = #hacc.function_kind<DEVICE>, hivm.func_core_type = #hivm.func_core_type<AIV>} {
    %ub = memref.alloc() : memref<16xf16, #hivm.address_space<ub>>
    %l1 = memref.alloc(%n) : memref<?xf16, #hivm.address_space<cbuf>>
    return
  }
}

// -----

// Prefer the inner loop and charge the outer allocation to the window.
module attributes {hacc.target = #hacc.target<"Ascend960">, dlti.target_system_spec = #dlti.target_system_spec<"NPU" : #hacc.target_device_spec<#dlti.dl_entry<"UB_SIZE", 3080192 : i32>, #dlti.dl_entry<"L1_SIZE", 4194304 : i32>, #dlti.dl_entry<"L0C_SIZE", 2097152 : i32>, #dlti.dl_entry<"UB_ALIGN_SIZE", 256 : i32>, #dlti.dl_entry<"L1_ALIGN_SIZE", 256 : i32>, #dlti.dl_entry<"L0C_ALIGN_SIZE", 4096 : i32>>>} {
  // CHECK-LABEL: func.func @nested_anchors_fall_back
  // 46 | 46 << 8 | 46 << 16 | 48 << 24
  // CHECK: arith.constant 808332846 : i64
  // CHECK: scf.for
  // CHECK: memref.alloc() : memref<16x16x16xf16, #hivm.address_space<ub>>
  // CHECK: scf.for
  // CHECK: bmu.region_alloc{{.*}}seg = 0{{.*}}size = 1
  func.func @nested_anchors_fall_back(%lb : index, %ubBound : index, %step : index,
                          %s0 : memref<16x16x16xf16, #hivm.address_space<gm>>,
                          %d0 : memref<16x16x16xf16, #hivm.address_space<gm>>,
                          %s1 : memref<16x16x16xf16, #hivm.address_space<gm>>,
                          %d1 : memref<16x16x16xf16, #hivm.address_space<gm>>) attributes {hacc.entry, hacc.function_kind = #hacc.function_kind<DEVICE>, hivm.func_core_type = #hivm.func_core_type<AIV>} {
    scf.for %i = %lb to %ubBound step %step {
      %a = memref.alloc() : memref<16x16x16xf16, #hivm.address_space<ub>>
      hivm.hir.load ins(%s0 : memref<16x16x16xf16, #hivm.address_space<gm>>)
                    outs(%a : memref<16x16x16xf16, #hivm.address_space<ub>>)
      hivm.hir.store ins(%a : memref<16x16x16xf16, #hivm.address_space<ub>>)
                     outs(%d0 : memref<16x16x16xf16, #hivm.address_space<gm>>)
      scf.for %j = %lb to %ubBound step %step {
        %b = memref.alloc() : memref<16x16x16xf16, #hivm.address_space<ub>>
        hivm.hir.load ins(%s1 : memref<16x16x16xf16, #hivm.address_space<gm>>)
                      outs(%b : memref<16x16x16xf16, #hivm.address_space<ub>>)
        hivm.hir.store ins(%b : memref<16x16x16xf16, #hivm.address_space<ub>>)
                       outs(%d1 : memref<16x16x16xf16, #hivm.address_space<gm>>)
      }
    }
    return
  }
}

// -----

module attributes {hacc.target = #hacc.target<"Ascend960">, dlti.target_system_spec = #dlti.target_system_spec<"NPU" : #hacc.target_device_spec<#dlti.dl_entry<"UB_SIZE", 3080192 : i32>, #dlti.dl_entry<"L1_SIZE", 4194304 : i32>, #dlti.dl_entry<"L0C_SIZE", 2097152 : i32>, #dlti.dl_entry<"UB_ALIGN_SIZE", 256 : i32>, #dlti.dl_entry<"L1_ALIGN_SIZE", 256 : i32>, #dlti.dl_entry<"L0C_ALIGN_SIZE", 4096 : i32>>>} {
  // Resolve the leaf writer even when it runs in a nested loop.
  // CHECK-LABEL: func.func @nested_region_writer
  // CHECK: bmu.region_alloc{{.*}}seg = 0{{.*}}size = 6
  // CHECK: bmu.region_free
  func.func @nested_region_writer(%src : memref<4x6144xf16, #hivm.address_space<gm>>,
                                  %dst : memref<4x6144xf16, #hivm.address_space<gm>>) attributes {hacc.entry, hacc.function_kind = #hacc.function_kind<DEVICE>, hivm.func_core_type = #hivm.func_core_type<AIV>} {
    %c0 = arith.constant 0 : index
    %c8 = arith.constant 8 : index
    %c1 = arith.constant 1 : index
    %lbWar = arith.constant 0 : index
    %stepWar = arith.constant 1 : index
    %ubWar = arith.constant 8 : index
    scf.for %iterWar = %lbWar to %ubWar step %stepWar {
      %outer = memref.alloc() : memref<4x6144xf16, #hivm.address_space<ub>>
      scf.for %i = %c0 to %c8 step %c1 {
        scf.for %j = %c0 to %c8 step %c1 {
          hivm.hir.load ins(%src : memref<4x6144xf16, #hivm.address_space<gm>>) outs(%outer : memref<4x6144xf16, #hivm.address_space<ub>>)
          hivm.hir.store ins(%outer : memref<4x6144xf16, #hivm.address_space<ub>>) outs(%dst : memref<4x6144xf16, #hivm.address_space<gm>>)
        }
      }
    }
    return
  }
}
