// RUN: bishengir-opt %s -hivm-bmu-plan=enabled -split-input-file | FileCheck %s --check-prefix=PLAN

// design: bmu#wp.byte-offset-region bmu#s.3.3.5

// Two live 4 KiB buffers fit in one 8 KiB slice in this synthetic spec.
module attributes {hacc.target = #hacc.target<"Ascend960">, dlti.target_system_spec = #dlti.target_system_spec<"NPU" : #hacc.target_device_spec<#dlti.dl_entry<"UB_SIZE", 3080192 : i32>, #dlti.dl_entry<"L1_SIZE", 4194304 : i32>, #dlti.dl_entry<"L0C_SIZE", 2097152 : i32>, #dlti.dl_entry<"UB_ALIGN_SIZE", 256 : i32>, #dlti.dl_entry<"L1_ALIGN_SIZE", 256 : i32>, #dlti.dl_entry<"L0C_ALIGN_SIZE", 4096 : i32>>>} {
  // PLAN-LABEL: func.func @compact_8k_slice
  // PLAN: %[[R:.*]] = bmu.region_alloc {{.*}}size = 1 : i64
  // PLAN-DAG: bmu.region_addr(%[[R]]) {offset = 0 : i64}
  // PLAN-DAG: bmu.region_addr(%[[R]]) {offset = 4096 : i64}
  // PLAN: bmu.region_free(%[[R]])
  func.func @compact_8k_slice(%src : memref<1024xf32, #hivm.address_space<gm>>,
                  %dst : memref<1024xf32, #hivm.address_space<gm>>) attributes {hacc.entry, hacc.function_kind = #hacc.function_kind<DEVICE>, hivm.func_core_type = #hivm.func_core_type<AIV>} {
    %lbWar = arith.constant 0 : index
    %stepWar = arith.constant 1 : index
    %ubWar = arith.constant 8 : index
    scf.for %iterWar = %lbWar to %ubWar step %stepWar {
      %a = memref.alloc() : memref<1024xf32, #hivm.address_space<ub>>
      %b = memref.alloc() : memref<1024xf32, #hivm.address_space<ub>>
      hivm.hir.load ins(%src : memref<1024xf32, #hivm.address_space<gm>>)
                    outs(%a : memref<1024xf32, #hivm.address_space<ub>>)
      hivm.hir.load ins(%src : memref<1024xf32, #hivm.address_space<gm>>)
                    outs(%b : memref<1024xf32, #hivm.address_space<ub>>)
      hivm.hir.store ins(%a : memref<1024xf32, #hivm.address_space<ub>>)
                     outs(%dst : memref<1024xf32, #hivm.address_space<gm>>)
      hivm.hir.store ins(%b : memref<1024xf32, #hivm.address_space<ub>>)
                     outs(%dst : memref<1024xf32, #hivm.address_space<gm>>)
    }
    return
  }
}

// -----

// The public 312 KiB planning budget does not change the physical 8 KiB slice.
module attributes {hacc.target = #hacc.target<"Ascend960">, dlti.target_system_spec = #dlti.target_system_spec<"NPU" : #hacc.target_device_spec<#dlti.dl_entry<"UB_SIZE", 2555904 : i32>, #dlti.dl_entry<"L1_SIZE", 4194304 : i32>, #dlti.dl_entry<"L0C_SIZE", 2097152 : i32>, #dlti.dl_entry<"UB_ALIGN_SIZE", 256 : i32>, #dlti.dl_entry<"L1_ALIGN_SIZE", 256 : i32>, #dlti.dl_entry<"L0C_ALIGN_SIZE", 4096 : i32>>>} {
  // PLAN-LABEL: func.func @compact_ascend960_slice
  // PLAN: %[[R:.*]] = bmu.region_alloc {{.*}}size = 1 : i64
  // PLAN-DAG: bmu.region_addr(%[[R]]) {offset = 0 : i64}
  // PLAN-DAG: bmu.region_addr(%[[R]]) {offset = 2048 : i64}
  // PLAN: bmu.region_free(%[[R]])
  func.func @compact_ascend960_slice(%src : memref<512xf32, #hivm.address_space<gm>>,
                  %dst : memref<512xf32, #hivm.address_space<gm>>) attributes {hacc.entry, hacc.function_kind = #hacc.function_kind<DEVICE>, hivm.func_core_type = #hivm.func_core_type<AIV>} {
    %lbWar = arith.constant 0 : index
    %stepWar = arith.constant 1 : index
    %ubWar = arith.constant 8 : index
    scf.for %iterWar = %lbWar to %ubWar step %stepWar {
      %a = memref.alloc() : memref<512xf32, #hivm.address_space<ub>>
      %b = memref.alloc() : memref<512xf32, #hivm.address_space<ub>>
      hivm.hir.load ins(%src : memref<512xf32, #hivm.address_space<gm>>)
                    outs(%a : memref<512xf32, #hivm.address_space<ub>>)
      hivm.hir.load ins(%src : memref<512xf32, #hivm.address_space<gm>>)
                    outs(%b : memref<512xf32, #hivm.address_space<ub>>)
      hivm.hir.store ins(%a : memref<512xf32, #hivm.address_space<ub>>)
                     outs(%dst : memref<512xf32, #hivm.address_space<gm>>)
      hivm.hir.store ins(%b : memref<512xf32, #hivm.address_space<ub>>)
                     outs(%dst : memref<512xf32, #hivm.address_space<gm>>)
    }
    return
  }
}

// -----

// Disjoint lifetimes would share a byte offset, but both members are written by
// the DMA pipe: a ring slot is only reusable after the earlier member's release,
// so the DMA rule keeps them apart (design 3.3.5).
module attributes {hacc.target = #hacc.target<"Ascend960">, dlti.target_system_spec = #dlti.target_system_spec<"NPU" : #hacc.target_device_spec<#dlti.dl_entry<"UB_SIZE", 3080192 : i32>, #dlti.dl_entry<"L1_SIZE", 4194304 : i32>, #dlti.dl_entry<"L0C_SIZE", 2097152 : i32>, #dlti.dl_entry<"UB_ALIGN_SIZE", 256 : i32>, #dlti.dl_entry<"L1_ALIGN_SIZE", 256 : i32>, #dlti.dl_entry<"L0C_ALIGN_SIZE", 4096 : i32>>>} {
  // PLAN-LABEL: func.func @dma_members_keep_disjoint_offsets
  // PLAN: %[[R:.*]] = bmu.region_alloc {{.*}}size = 1 : i64
  // PLAN-DAG: bmu.region_addr(%[[R]]) {offset = 0 : i64}
  // PLAN-DAG: bmu.region_addr(%[[R]]) {offset = 4096 : i64}
  // PLAN: bmu.region_free(%[[R]])
  func.func @dma_members_keep_disjoint_offsets(%src : memref<1024xf32, #hivm.address_space<gm>>,
                  %dst : memref<1024xf32, #hivm.address_space<gm>>) attributes {hacc.entry, hacc.function_kind = #hacc.function_kind<DEVICE>, hivm.func_core_type = #hivm.func_core_type<AIV>} {
    %lbWar = arith.constant 0 : index
    %stepWar = arith.constant 1 : index
    %ubWar = arith.constant 8 : index
    scf.for %iterWar = %lbWar to %ubWar step %stepWar {
      %a = memref.alloc() : memref<1024xf32, #hivm.address_space<ub>>
      %b = memref.alloc() : memref<1024xf32, #hivm.address_space<ub>>
      hivm.hir.load ins(%src : memref<1024xf32, #hivm.address_space<gm>>)
                    outs(%a : memref<1024xf32, #hivm.address_space<ub>>)
      hivm.hir.store ins(%a : memref<1024xf32, #hivm.address_space<ub>>)
                     outs(%dst : memref<1024xf32, #hivm.address_space<gm>>)
      hivm.hir.load ins(%src : memref<1024xf32, #hivm.address_space<gm>>)
                    outs(%b : memref<1024xf32, #hivm.address_space<ub>>)
      hivm.hir.store ins(%b : memref<1024xf32, #hivm.address_space<ub>>)
                     outs(%dst : memref<1024xf32, #hivm.address_space<gm>>)
    }
    return
  }
}
