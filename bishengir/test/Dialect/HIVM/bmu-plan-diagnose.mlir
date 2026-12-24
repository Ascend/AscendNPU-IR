// RUN: bishengir-opt %s -hivm-bmu-plan=enabled -split-input-file -verify-diagnostics | FileCheck %s
// design: bmu#r.diagnose

// The plan reports why a buffer stays on the static plan, so that the
// structure, multi-buffer, pipe and capacity cases can be told apart without
// reading the pass source (design r.diagnose).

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
