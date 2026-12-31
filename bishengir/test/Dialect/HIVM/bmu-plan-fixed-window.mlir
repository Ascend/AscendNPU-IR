// RUN: bishengir-opt %s -hivm-bmu-plan=enabled -split-input-file -verify-diagnostics | FileCheck %s
// RUN: bishengir-opt %s -split-input-file -hivm-bmu-plan=enabled 2>/dev/null | sed -n '/func.func @window_excludes_reserved_slice/,$p' > %t.on
// RUN: bishengir-opt %s -split-input-file -hivm-bmu-plan 2>/dev/null | sed -n '/func.func @window_excludes_reserved_slice/,$p' > %t.off
// RUN: FileCheck %s --check-prefix=REJECT < %t.on
// RUN: diff %t.on %t.off

// A static remainder reserves a window. Ring capacity is capped at 48 slices.
module attributes {hacc.target = #hacc.target<"Ascend960">, dlti.target_system_spec = #dlti.target_system_spec<"NPU" : #hacc.target_device_spec<#dlti.dl_entry<"UB_SIZE", 3080192 : i32>, #dlti.dl_entry<"L1_SIZE", 4194304 : i32>, #dlti.dl_entry<"L0C_SIZE", 2097152 : i32>, #dlti.dl_entry<"UB_ALIGN_SIZE", 256 : i32>, #dlti.dl_entry<"L1_ALIGN_SIZE", 256 : i32>, #dlti.dl_entry<"L0C_ALIGN_SIZE", 4096 : i32>>>} {
  // CHECK-LABEL: func.func @mixed_ring_and_window
  // 45 | 45 << 8 | 45 << 16 | 48 << 24
  // CHECK: arith.constant 808267053 : i64
  // CHECK: bmu.set_segm
  // CHECK: scf.for
  // CHECK: bmu.region_alloc{{.*}}seg = 0{{.*}}size = 5
  // CHECK: bmu.region_free
  // The conditional allocation keeps the static plan: it has no anchor to
  // release on, so it belongs to the reserved window.
  // CHECK: scf.if
  // CHECK: memref.alloc() : memref<1024xbf16, #hivm.address_space<ub>>
  func.func @mixed_ring_and_window(%lb : index, %ub : index, %step : index,
                                   %src : memref<18432xbf16, #hivm.address_space<gm>>,
                                   %dst : memref<18432xbf16, #hivm.address_space<gm>>,
                                   %smallSrc : memref<1024xbf16, #hivm.address_space<gm>>,
                                   %smallDst : memref<1024xbf16, #hivm.address_space<gm>>,
                                   %cond : i1) attributes {hacc.entry, hacc.function_kind = #hacc.function_kind<DEVICE>, hivm.func_core_type = #hivm.func_core_type<AIV>} {
    scf.for %i = %lb to %ub step %step {
      %loop = memref.alloc() : memref<18432xbf16, #hivm.address_space<ub>>
      hivm.hir.load ins(%src : memref<18432xbf16, #hivm.address_space<gm>>)
                    outs(%loop : memref<18432xbf16, #hivm.address_space<ub>>)
      hivm.hir.store ins(%loop : memref<18432xbf16, #hivm.address_space<ub>>)
                     outs(%dst : memref<18432xbf16, #hivm.address_space<gm>>)
    }
    scf.if %cond {
      %inIf = memref.alloc() : memref<1024xbf16, #hivm.address_space<ub>>
      hivm.hir.load ins(%smallSrc : memref<1024xbf16, #hivm.address_space<gm>>)
                    outs(%inIf : memref<1024xbf16, #hivm.address_space<ub>>)
      hivm.hir.store ins(%inIf : memref<1024xbf16, #hivm.address_space<ub>>)
                     outs(%smallDst : memref<1024xbf16, #hivm.address_space<gm>>)
    }
    return
  }
}

// -----

module attributes {hacc.target = #hacc.target<"Ascend960">, dlti.target_system_spec = #dlti.target_system_spec<"NPU" : #hacc.target_device_spec<#dlti.dl_entry<"UB_SIZE", 3080192 : i32>, #dlti.dl_entry<"L1_SIZE", 4194304 : i32>, #dlti.dl_entry<"L0C_SIZE", 2097152 : i32>, #dlti.dl_entry<"UB_ALIGN_SIZE", 256 : i32>, #dlti.dl_entry<"L1_ALIGN_SIZE", 256 : i32>, #dlti.dl_entry<"L0C_ALIGN_SIZE", 4096 : i32>>>} {
  // expected-remark@+1 {{the static remainder does not fit into the reserved window}}
  func.func @no_window_left(%lb : index, %ub : index, %step : index,
                            %src : memref<98304xbf16, #hivm.address_space<gm>>,
                            %dst : memref<98304xbf16, #hivm.address_space<gm>>,
                            %smallSrc : memref<1024xbf16, #hivm.address_space<gm>>,
                            %smallDst : memref<1024xbf16, #hivm.address_space<gm>>,
                            %cond : i1) attributes {hacc.entry, hacc.function_kind = #hacc.function_kind<DEVICE>, hivm.func_core_type = #hivm.func_core_type<AIV>} {
    // CHECK-LABEL: func.func @no_window_left
    // CHECK-NOT: bmu.
    // CHECK: memref.alloc()
    scf.for %i = %lb to %ub step %step {
      %loop = memref.alloc() : memref<98304xbf16, #hivm.address_space<ub>>
      hivm.hir.load ins(%src : memref<98304xbf16, #hivm.address_space<gm>>)
                    outs(%loop : memref<98304xbf16, #hivm.address_space<ub>>)
      hivm.hir.store ins(%loop : memref<98304xbf16, #hivm.address_space<ub>>)
                     outs(%dst : memref<98304xbf16, #hivm.address_space<gm>>)
    }
    scf.if %cond {
      %inIf = memref.alloc() : memref<1024xbf16, #hivm.address_space<ub>>
      hivm.hir.load ins(%smallSrc : memref<1024xbf16, #hivm.address_space<gm>>)
                    outs(%inIf : memref<1024xbf16, #hivm.address_space<ub>>)
      hivm.hir.store ins(%inIf : memref<1024xbf16, #hivm.address_space<ub>>)
                     outs(%smallDst : memref<1024xbf16, #hivm.address_space<gm>>)
    }
    return
  }
}

// -----

module attributes {hacc.target = #hacc.target<"Ascend960">, dlti.target_system_spec = #dlti.target_system_spec<"NPU" : #hacc.target_device_spec<#dlti.dl_entry<"UB_SIZE", 3080192 : i32>, #dlti.dl_entry<"L1_SIZE", 4194304 : i32>, #dlti.dl_entry<"L0C_SIZE", 2097152 : i32>, #dlti.dl_entry<"UB_ALIGN_SIZE", 256 : i32>, #dlti.dl_entry<"L1_ALIGN_SIZE", 256 : i32>, #dlti.dl_entry<"L0C_ALIGN_SIZE", 4096 : i32>>>} {
  // CHECK-LABEL: func.func @two_instances_fill_ring
  // CHECK: arith.constant 808464432 : i64
  // CHECK: bmu.set_segm
  // CHECK: bmu.region_alloc{{.*}}buffer = #bmu.buffer<ubuf>{{.*}}size = 24 : i64}
  // CHECK: bmu.region_free
  // CHECK-NOT: memref.alloc
  func.func @two_instances_fill_ring(%src : memref<98304xbf16, #hivm.address_space<gm>>,
                                     %dst : memref<98304xbf16, #hivm.address_space<gm>>) attributes {hacc.entry, hacc.function_kind = #hacc.function_kind<DEVICE>, hivm.func_core_type = #hivm.func_core_type<AIV>} {
    %lbWar = arith.constant 0 : index
    %stepWar = arith.constant 1 : index
    %ubWar = arith.constant 8 : index
    scf.for %iterWar = %lbWar to %ubWar step %stepWar {
      %ub = memref.alloc() : memref<98304xbf16, #hivm.address_space<ub>>
      hivm.hir.load ins(%src : memref<98304xbf16, #hivm.address_space<gm>>)
                    outs(%ub : memref<98304xbf16, #hivm.address_space<ub>>)
      hivm.hir.store ins(%ub : memref<98304xbf16, #hivm.address_space<ub>>)
                     outs(%dst : memref<98304xbf16, #hivm.address_space<gm>>)
    }
    return
  }
}

// -----

module attributes {hacc.target = #hacc.target<"Ascend960">, dlti.target_system_spec = #dlti.target_system_spec<"NPU" : #hacc.target_device_spec<#dlti.dl_entry<"UB_SIZE", 3080192 : i32>, #dlti.dl_entry<"L1_SIZE", 4194304 : i32>, #dlti.dl_entry<"L0C_SIZE", 2097152 : i32>, #dlti.dl_entry<"UB_ALIGN_SIZE", 256 : i32>, #dlti.dl_entry<"L1_ALIGN_SIZE", 256 : i32>, #dlti.dl_entry<"L0C_ALIGN_SIZE", 4096 : i32>>>} {
  // expected-remark@+1 {{the folded UB subset has no valid layout}}
  func.func @isolate_49_slices(%src : memref<200704xbf16, #hivm.address_space<gm>>,
                               %dst : memref<200704xbf16, #hivm.address_space<gm>>) attributes {hacc.entry, hacc.function_kind = #hacc.function_kind<DEVICE>, hivm.func_core_type = #hivm.func_core_type<AIV>} {
    // CHECK-LABEL: func.func @isolate_49_slices
    // CHECK-NOT: bmu.
    // CHECK: memref.alloc() : memref<200704xbf16, #hivm.address_space<ub>>
    %lbWar = arith.constant 0 : index
    %stepWar = arith.constant 1 : index
    %ubWar = arith.constant 8 : index
    scf.for %iterWar = %lbWar to %ubWar step %stepWar {
      %ub = memref.alloc() : memref<200704xbf16, #hivm.address_space<ub>>
      hivm.hir.load ins(%src : memref<200704xbf16, #hivm.address_space<gm>>)
                    outs(%ub : memref<200704xbf16, #hivm.address_space<ub>>)
      hivm.hir.store ins(%ub : memref<200704xbf16, #hivm.address_space<ub>>)
                     outs(%dst : memref<200704xbf16, #hivm.address_space<gm>>)
    }
    return
  }
}

// -----

// A two-trip inner loop wins. Its outer allocation reserves one static slice.
module attributes {hacc.target = #hacc.target<"Ascend960">, dlti.target_system_spec = #dlti.target_system_spec<"NPU" : #hacc.target_device_spec<#dlti.dl_entry<"UB_SIZE", 3080192 : i32>, #dlti.dl_entry<"L1_SIZE", 4194304 : i32>, #dlti.dl_entry<"L0C_SIZE", 2097152 : i32>, #dlti.dl_entry<"UB_ALIGN_SIZE", 256 : i32>, #dlti.dl_entry<"L1_ALIGN_SIZE", 256 : i32>, #dlti.dl_entry<"L0C_ALIGN_SIZE", 4096 : i32>>>} {
  // CHECK-LABEL: func.func @nested_phase(
  // CHECK: arith.constant 808332846 : i64
  // CHECK: bmu.set_segm
  // CHECK: scf.for
  // CHECK-NOT: bmu.region_alloc
  // CHECK: memref.alloc() : memref<4096xbf16
  // CHECK: scf.for
  // CHECK: %[[R:.*]] = bmu.region_alloc{{.*}}size = 2 : i64
  // CHECK-NOT: bmu.region_alloc
  // CHECK: bmu.region_free(%[[R]])
  // CHECK-NOT: bmu.region_free
  // CHECK: return
  func.func @nested_phase(%outerSrc : memref<4096xbf16, #hivm.address_space<gm>>,
                          %outerDst : memref<4096xbf16, #hivm.address_space<gm>>,
                          %innerSrc : memref<8192xbf16, #hivm.address_space<gm>>,
                          %innerDst : memref<8192xbf16, #hivm.address_space<gm>>) attributes {hacc.entry, hacc.function_kind = #hacc.function_kind<DEVICE>, hivm.func_core_type = #hivm.func_core_type<AIV>} {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    scf.for %i = %c0 to %c2 step %c1 {
      %outer = memref.alloc() : memref<4096xbf16, #hivm.address_space<ub>>
      hivm.hir.load ins(%outerSrc : memref<4096xbf16, #hivm.address_space<gm>>)
                    outs(%outer : memref<4096xbf16, #hivm.address_space<ub>>)
      scf.for %j = %c0 to %c2 step %c1 {
        %inner = memref.alloc() : memref<8192xbf16, #hivm.address_space<ub>>
        hivm.hir.load ins(%innerSrc : memref<8192xbf16, #hivm.address_space<gm>>)
                      outs(%inner : memref<8192xbf16, #hivm.address_space<ub>>)
        hivm.hir.store ins(%inner : memref<8192xbf16, #hivm.address_space<ub>>)
                       outs(%innerDst : memref<8192xbf16, #hivm.address_space<gm>>)
      }
      hivm.hir.store ins(%outer : memref<4096xbf16, #hivm.address_space<ub>>)
                     outs(%outerDst : memref<4096xbf16, #hivm.address_space<gm>>)
    }
    return
  }
}

// -----

// Increasing the inner trip count does not change the selected layout.
module attributes {hacc.target = #hacc.target<"Ascend960">, dlti.target_system_spec = #dlti.target_system_spec<"NPU" : #hacc.target_device_spec<#dlti.dl_entry<"UB_SIZE", 3080192 : i32>, #dlti.dl_entry<"L1_SIZE", 4194304 : i32>, #dlti.dl_entry<"L0C_SIZE", 2097152 : i32>, #dlti.dl_entry<"UB_ALIGN_SIZE", 256 : i32>, #dlti.dl_entry<"L1_ALIGN_SIZE", 256 : i32>, #dlti.dl_entry<"L0C_ALIGN_SIZE", 4096 : i32>>>} {
  func.func @nested_long_loop(%outerSrc : memref<4096xbf16, #hivm.address_space<gm>>,
                                     %outerDst : memref<4096xbf16, #hivm.address_space<gm>>,
                                     %innerSrc : memref<8192xbf16, #hivm.address_space<gm>>,
                                     %innerDst : memref<8192xbf16, #hivm.address_space<gm>>) attributes {hacc.entry, hacc.function_kind = #hacc.function_kind<DEVICE>, hivm.func_core_type = #hivm.func_core_type<AIV>} {
    // CHECK-LABEL: func.func @nested_long_loop
    // 46 | 46 << 8 | 46 << 16 | 48 << 24
    // CHECK: arith.constant 808332846 : i64
    // CHECK: scf.for
    // CHECK: memref.alloc() : memref<4096xbf16, #hivm.address_space<ub>>
    // CHECK: scf.for
    // CHECK: bmu.region_alloc{{.*}}seg = 0{{.*}}size = 2
    // CHECK: bmu.region_free
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    %c12 = arith.constant 12 : index
    scf.for %i = %c0 to %c2 step %c1 {
      %outer = memref.alloc() : memref<4096xbf16, #hivm.address_space<ub>>
      hivm.hir.load ins(%outerSrc : memref<4096xbf16, #hivm.address_space<gm>>)
                    outs(%outer : memref<4096xbf16, #hivm.address_space<ub>>)
      scf.for %j = %c0 to %c12 step %c1 {
        %inner = memref.alloc() : memref<8192xbf16, #hivm.address_space<ub>>
        hivm.hir.load ins(%innerSrc : memref<8192xbf16, #hivm.address_space<gm>>)
                      outs(%inner : memref<8192xbf16, #hivm.address_space<ub>>)
        hivm.hir.store ins(%inner : memref<8192xbf16, #hivm.address_space<ub>>)
                       outs(%innerDst : memref<8192xbf16, #hivm.address_space<gm>>)
      }
      hivm.hir.store ins(%outer : memref<4096xbf16, #hivm.address_space<ub>>)
                     outs(%outerDst : memref<4096xbf16, #hivm.address_space<gm>>)
    }
    return
  }
}

// -----

// A 25-slice inner allocation cannot rotate twice. Retry the outer loop,
// charging the original inner slot and the compiler-reserved top slice.
module attributes {hacc.target = #hacc.target<"Ascend960">, dlti.target_system_spec = #dlti.target_system_spec<"NPU" : #hacc.target_device_spec<#dlti.dl_entry<"UB_SIZE", 3080192 : i32>, #dlti.dl_entry<"L1_SIZE", 4194304 : i32>, #dlti.dl_entry<"L0C_SIZE", 2097152 : i32>, #dlti.dl_entry<"UB_ALIGN_SIZE", 256 : i32>, #dlti.dl_entry<"L1_ALIGN_SIZE", 256 : i32>, #dlti.dl_entry<"L0C_ALIGN_SIZE", 4096 : i32>>>} {
  func.func @retry_outer_loop(%outerSrc : memref<4096xbf16, #hivm.address_space<gm>>,
                                     %outerDst : memref<4096xbf16, #hivm.address_space<gm>>,
                                     %innerSrc : memref<102400xbf16, #hivm.address_space<gm>>,
                                     %innerDst : memref<102400xbf16, #hivm.address_space<gm>>) attributes {hacc.entry, hacc.function_kind = #hacc.function_kind<DEVICE>, hivm.func_core_type = #hivm.func_core_type<AIV>} {
    // CHECK-LABEL: func.func @retry_outer_loop
    // CHECK: arith.constant 806753814 : i64
    // CHECK: scf.for
    // CHECK: %[[OUTER:.*]] = bmu.region_alloc{{.*}}size = 1
    // CHECK: scf.for
    // CHECK-NOT: bmu.region_alloc
    // CHECK: memref.alloc() : memref<102400xbf16
    // CHECK: bmu.region_free(%[[OUTER]])
    // CHECK-NOT: bmu.region_free
    // CHECK: return
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    %c12 = arith.constant 12 : index
    scf.for %i = %c0 to %c2 step %c1 {
      %outer = memref.alloc() : memref<4096xbf16, #hivm.address_space<ub>>
      hivm.hir.load ins(%outerSrc : memref<4096xbf16, #hivm.address_space<gm>>)
                    outs(%outer : memref<4096xbf16, #hivm.address_space<ub>>)
      scf.for %j = %c0 to %c12 step %c1 {
        %inner = memref.alloc() : memref<102400xbf16, #hivm.address_space<ub>>
        hivm.hir.load ins(%innerSrc : memref<102400xbf16, #hivm.address_space<gm>>)
                      outs(%inner : memref<102400xbf16, #hivm.address_space<ub>>)
        hivm.hir.store ins(%inner : memref<102400xbf16, #hivm.address_space<ub>>)
                       outs(%innerDst : memref<102400xbf16, #hivm.address_space<gm>>)
      }
      hivm.hir.store ins(%outer : memref<4096xbf16, #hivm.address_space<ub>>)
                     outs(%outerDst : memref<4096xbf16, #hivm.address_space<gm>>)
    }
    return
  }
}

// -----

// The reserved window is charged in bytes, so a multi-buffer member that stays
// static costs both of its slots and the alignment padding between them. Here
// the ring group leaves one usable slice, the marked member needs two slots, and the
// buffer therefore keeps the static plan instead of being split.
module attributes {hacc.target = #hacc.target<"Ascend960">, dlti.target_system_spec = #dlti.target_system_spec<"NPU" : #hacc.target_device_spec<#dlti.dl_entry<"UB_SIZE", 3080192 : i32>, #dlti.dl_entry<"L1_SIZE", 4194304 : i32>, #dlti.dl_entry<"L0C_SIZE", 2097152 : i32>, #dlti.dl_entry<"UB_ALIGN_SIZE", 256 : i32>, #dlti.dl_entry<"L1_ALIGN_SIZE", 256 : i32>, #dlti.dl_entry<"L0C_ALIGN_SIZE", 4096 : i32>>>} {
  // expected-remark@+1 {{the static remainder does not fit into the reserved window}}
  func.func @window_counts_multi_buffer_slots(%lb : index, %ub : index, %step : index,
                                              %cond : i1,
                                              %src : memref<94208xbf16, #hivm.address_space<gm>>,
                                              %dst : memref<94208xbf16, #hivm.address_space<gm>>,
                                              %smallSrc : memref<4096xbf16, #hivm.address_space<gm>>,
                                              %smallDst : memref<4096xbf16, #hivm.address_space<gm>>) attributes {hacc.entry, hacc.function_kind = #hacc.function_kind<DEVICE>, hivm.func_core_type = #hivm.func_core_type<AIV>} {
    // CHECK-LABEL: func.func @window_counts_multi_buffer_slots
    // CHECK-NOT: bmu.
    // CHECK: memref.alloc() : memref<94208xbf16, #hivm.address_space<ub>>
    scf.for %i = %lb to %ub step %step {
      %loop = memref.alloc() : memref<94208xbf16, #hivm.address_space<ub>>
      hivm.hir.load ins(%src : memref<94208xbf16, #hivm.address_space<gm>>)
                    outs(%loop : memref<94208xbf16, #hivm.address_space<ub>>)
      hivm.hir.store ins(%loop : memref<94208xbf16, #hivm.address_space<ub>>)
                     outs(%dst : memref<94208xbf16, #hivm.address_space<gm>>)
    }
    scf.if %cond {
      %inIf = memref.alloc() : memref<4096xbf16, #hivm.address_space<ub>>
      annotation.mark %inIf {hivm.multi_buffer = 2 : i32} : memref<4096xbf16, #hivm.address_space<ub>>
      hivm.hir.load ins(%smallSrc : memref<4096xbf16, #hivm.address_space<gm>>)
                    outs(%inIf : memref<4096xbf16, #hivm.address_space<ub>>)
      hivm.hir.store ins(%inIf : memref<4096xbf16, #hivm.address_space<ub>>)
                     outs(%smallDst : memref<4096xbf16, #hivm.address_space<gm>>)
    }
    return
  }
}

// -----

// Two segment configurations of the same buffer make the accepted tails and the
// configuration in effect at the allocations disagree, so the buffer keeps the
// static plan even though the first one would have matched.
module attributes {hacc.target = #hacc.target<"Ascend960">, dlti.target_system_spec = #dlti.target_system_spec<"NPU" : #hacc.target_device_spec<#dlti.dl_entry<"UB_SIZE", 3080192 : i32>, #dlti.dl_entry<"L1_SIZE", 4194304 : i32>, #dlti.dl_entry<"L0C_SIZE", 2097152 : i32>, #dlti.dl_entry<"UB_ALIGN_SIZE", 256 : i32>, #dlti.dl_entry<"L1_ALIGN_SIZE", 256 : i32>, #dlti.dl_entry<"L0C_ALIGN_SIZE", 4096 : i32>>>} {
  // expected-remark@+1 {{the existing ubuf segment configuration is incompatible}}
  func.func @ambiguous_segment_configuration(%lb : index, %ub : index, %step : index,
                                             %src : memref<4096xbf16, #hivm.address_space<gm>>,
                                             %dst : memref<4096xbf16, #hivm.address_space<gm>>) attributes {hacc.entry, hacc.function_kind = #hacc.function_kind<DEVICE>, hivm.func_core_type = #hivm.func_core_type<AIV>} {
    // CHECK-LABEL: func.func @ambiguous_segment_configuration
    // CHECK-NOT: bmu.region_alloc
    // CHECK: memref.alloc() : memref<4096xbf16, #hivm.address_space<ub>>
    %seg48 = arith.constant 808464432 : i64
    bmu.set_segm(%seg48) {buffer = #bmu.buffer<ubuf>} : i64
    %seg40 = arith.constant 808464424 : i64
    bmu.set_segm(%seg40) {buffer = #bmu.buffer<ubuf>} : i64
    scf.for %i = %lb to %ub step %step {
      %loop = memref.alloc() : memref<4096xbf16, #hivm.address_space<ub>>
      hivm.hir.load ins(%src : memref<4096xbf16, #hivm.address_space<gm>>)
                    outs(%loop : memref<4096xbf16, #hivm.address_space<ub>>)
      hivm.hir.store ins(%loop : memref<4096xbf16, #hivm.address_space<ub>>)
                     outs(%dst : memref<4096xbf16, #hivm.address_space<gm>>)
    }
    return
  }
}

// -----

// Two 23-slice instances leaves only one usable static slice. The static member
// starts legally in that slice, but its last two bytes would enter slice 47.
module attributes {hacc.target = #hacc.target<"Ascend960">, dlti.target_system_spec = #dlti.target_system_spec<"NPU" : #hacc.target_device_spec<#dlti.dl_entry<"UB_SIZE", 2555904 : i32>, #dlti.dl_entry<"L1_SIZE", 4194304 : i32>, #dlti.dl_entry<"L0C_SIZE", 2097152 : i32>, #dlti.dl_entry<"UB_ALIGN_SIZE", 256 : i32>, #dlti.dl_entry<"L1_ALIGN_SIZE", 256 : i32>, #dlti.dl_entry<"L0C_ALIGN_SIZE", 4096 : i32>>>} {
  // expected-remark@+1 {{the static remainder does not fit into the reserved window}}
  func.func @window_excludes_reserved_slice(%lb : index, %ub : index, %step : index,
                                             %cond : i1,
                                             %src : memref<94208xbf16, #hivm.address_space<gm>>,
                                             %dst : memref<94208xbf16, #hivm.address_space<gm>>,
                                             %smallSrc : memref<4097xbf16, #hivm.address_space<gm>>,
                                             %smallDst : memref<4097xbf16, #hivm.address_space<gm>>) attributes {hacc.entry, hacc.function_kind = #hacc.function_kind<DEVICE>, hivm.func_core_type = #hivm.func_core_type<AIV>} {
    // REJECT: func.func @window_excludes_reserved_slice
    // CHECK-LABEL: func.func @window_excludes_reserved_slice
    // CHECK-NOT: bmu.
    // CHECK: memref.alloc() : memref<94208xbf16, #hivm.address_space<ub>>
    scf.for %i = %lb to %ub step %step {
      %loop = memref.alloc() : memref<94208xbf16, #hivm.address_space<ub>>
      hivm.hir.load ins(%src : memref<94208xbf16, #hivm.address_space<gm>>)
                    outs(%loop : memref<94208xbf16, #hivm.address_space<ub>>)
      hivm.hir.store ins(%loop : memref<94208xbf16, #hivm.address_space<ub>>)
                     outs(%dst : memref<94208xbf16, #hivm.address_space<gm>>)
    }
    scf.if %cond {
      %static = memref.alloc() : memref<4097xbf16, #hivm.address_space<ub>>
      hivm.hir.load ins(%smallSrc : memref<4097xbf16, #hivm.address_space<gm>>)
                    outs(%static : memref<4097xbf16, #hivm.address_space<ub>>)
      hivm.hir.store ins(%static : memref<4097xbf16, #hivm.address_space<ub>>)
                     outs(%smallDst : memref<4097xbf16, #hivm.address_space<gm>>)
    }
    return
  }
}

// -----

// The loop could use the ring in isolation. The preassigned UB slot is
// outside the static planner's placement, so retain the complete static IR.
module attributes {hacc.target = #hacc.target<"Ascend960">, dlti.target_system_spec = #dlti.target_system_spec<"NPU" : #hacc.target_device_spec<#dlti.dl_entry<"UB_SIZE", 2555904 : i32>, #dlti.dl_entry<"UB_ALIGN_SIZE", 256 : i32>>>} {
  // REJECT-LABEL: func.func @preassigned_ub_slot
  // CHECK-LABEL: func.func @preassigned_ub_slot
  // CHECK-NOT: bmu.
  // CHECK: hivm.hir.pointer_cast
  // CHECK-NOT: bmu.
  // CHECK: memref.alloc
  // CHECK-NOT: bmu.
  // CHECK: return
  // expected-remark@+1 {{the function contains a preassigned UB address; keeping the static plan}}
  func.func @preassigned_ub_slot(%lb : index, %ub : index, %step : index,
                                %src : memref<4096xbf16, #hivm.address_space<gm>>,
                                %dst : memref<4096xbf16, #hivm.address_space<gm>>) attributes {hacc.entry, hacc.function_kind = #hacc.function_kind<DEVICE>, hivm.func_core_type = #hivm.func_core_type<AIV>} {
    %zero = arith.constant 0 : i64
    %static = hivm.hir.pointer_cast(%zero) : memref<4096xbf16, #hivm.address_space<ub>>
    hivm.hir.load ins(%src : memref<4096xbf16, #hivm.address_space<gm>>)
                  outs(%static : memref<4096xbf16, #hivm.address_space<ub>>)
    scf.for %i = %lb to %ub step %step {
      %loop = memref.alloc() : memref<4096xbf16, #hivm.address_space<ub>>
      hivm.hir.load ins(%src : memref<4096xbf16, #hivm.address_space<gm>>)
                    outs(%loop : memref<4096xbf16, #hivm.address_space<ub>>)
      hivm.hir.store ins(%loop : memref<4096xbf16, #hivm.address_space<ub>>)
                     outs(%dst : memref<4096xbf16, #hivm.address_space<gm>>)
    }
    hivm.hir.store ins(%static : memref<4096xbf16, #hivm.address_space<ub>>)
                   outs(%dst : memref<4096xbf16, #hivm.address_space<gm>>)
    return
  }
}
