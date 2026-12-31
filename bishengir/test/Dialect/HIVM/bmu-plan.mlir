// RUN: bishengir-opt %s -hivm-bmu-plan=enabled -split-input-file | FileCheck %s

// A standalone UB allocation becomes a region.
// CHECK-LABEL: func.func @claim_single_block
// CHECK: bmu.set_segm
// CHECK: bmu.region_alloc{{.*}}buffer = #bmu.buffer<ubuf>{{.*}}size = 1
// CHECK: hivm.hir.pointer_cast
// CHECK: bmu.region_free
module attributes {hacc.target = #hacc.target<"Ascend960">, dlti.target_system_spec = #dlti.target_system_spec<"NPU" : #hacc.target_device_spec<#dlti.dl_entry<"UB_SIZE", 3080192 : i32>, #dlti.dl_entry<"L1_SIZE", 4194304 : i32>, #dlti.dl_entry<"L0C_SIZE", 2097152 : i32>, #dlti.dl_entry<"UB_ALIGN_SIZE", 256 : i32>, #dlti.dl_entry<"L1_ALIGN_SIZE", 256 : i32>, #dlti.dl_entry<"L0C_ALIGN_SIZE", 4096 : i32>>>} {
  func.func @claim_single_block(%src : memref<16x16x16xf16, #hivm.address_space<gm>>,
                                %dst : memref<16x16x16xf16, #hivm.address_space<gm>>) attributes {hacc.entry, hacc.function_kind = #hacc.function_kind<DEVICE>, hivm.func_core_type = #hivm.func_core_type<AIV>} {
    // The ring is configured by the pass: one segment owning the whole ring.
    // 8192 bytes need one slice of 8192 bytes, and the handle is the buffer:
    // the statically addressed allocation is gone.
    %lbWar = arith.constant 0 : index
    %stepWar = arith.constant 1 : index
    %ubWar = arith.constant 8 : index
    scf.for %iterWar = %lbWar to %ubWar step %stepWar {
      %ub = memref.alloc() : memref<16x16x16xf16, #hivm.address_space<ub>>
      hivm.hir.load ins(%src : memref<16x16x16xf16, #hivm.address_space<gm>>)
                    outs(%ub : memref<16x16x16xf16, #hivm.address_space<ub>>)
      hivm.hir.store ins(%ub : memref<16x16x16xf16, #hivm.address_space<ub>>)
                     outs(%dst : memref<16x16x16xf16, #hivm.address_space<gm>>)
      // The free is emitted in front of the block terminator and consumes the same
      // handle.
    }
    return
  }
}

// -----

// A repeating region must tile its segment. A footprint of 20 does not divide
// the ring, so the segment keeps two slots (capacity 40) and each iteration
// advances the pointer by its footprint.
// CHECK-LABEL: func.func @loop_footprint_does_not_divide
// CHECK: arith.constant 808464424 : i64
// CHECK: bmu.set_segm
// CHECK: bmu.region_alloc{{.*}}buffer = #bmu.buffer<ubuf>{{.*}}size = 20
// CHECK: hivm.hir.pointer_cast
// CHECK: bmu.region_free
module attributes {hacc.target = #hacc.target<"Ascend960">, dlti.target_system_spec = #dlti.target_system_spec<"NPU" : #hacc.target_device_spec<#dlti.dl_entry<"UB_SIZE", 3080192 : i32>, #dlti.dl_entry<"L1_SIZE", 4194304 : i32>, #dlti.dl_entry<"L0C_SIZE", 2097152 : i32>, #dlti.dl_entry<"UB_ALIGN_SIZE", 256 : i32>, #dlti.dl_entry<"L1_ALIGN_SIZE", 256 : i32>, #dlti.dl_entry<"L0C_ALIGN_SIZE", 4096 : i32>>>} {
  func.func @loop_footprint_does_not_divide(%lb : index, %ubBound : index, %step : index,
                                            %src : memref<64x64x20xf16, #hivm.address_space<gm>>,
                                            %dst : memref<64x64x20xf16, #hivm.address_space<gm>>) attributes {hacc.entry, hacc.function_kind = #hacc.function_kind<DEVICE>, hivm.func_core_type = #hivm.func_core_type<AIV>} {
    scf.for %i = %lb to %ubBound step %step {
      %ub = memref.alloc() : memref<64x64x20xf16, #hivm.address_space<ub>>
      hivm.hir.load ins(%src : memref<64x64x20xf16, #hivm.address_space<gm>>)
                    outs(%ub : memref<64x64x20xf16, #hivm.address_space<ub>>)
      hivm.hir.store ins(%ub : memref<64x64x20xf16, #hivm.address_space<ub>>)
                     outs(%dst : memref<64x64x20xf16, #hivm.address_space<gm>>)
    }
    return
  }
}

// -----

// L0C stays on the static path.
// CHECK-LABEL: func.func @claim_l0c_alloc
// CHECK-NOT: bmu.region_alloc{{.*}}buffer = #bmu.buffer<cc>
// CHECK-NOT: bmu.set_segm
// CHECK: memref.alloc() : memref<16x16x16xf32, #hivm.address_space<cc>>
module attributes {dlti.target_system_spec = #dlti.target_system_spec<"NPU" : #hacc.target_device_spec<#dlti.dl_entry<"UB_SIZE", 3080192 : i32>, #dlti.dl_entry<"L1_SIZE", 4194304 : i32>, #dlti.dl_entry<"L0C_SIZE", 2097152 : i32>, #dlti.dl_entry<"UB_ALIGN_SIZE", 256 : i32>, #dlti.dl_entry<"L1_ALIGN_SIZE", 256 : i32>, #dlti.dl_entry<"L0C_ALIGN_SIZE", 4096 : i32>>>} {
  func.func @claim_l0c_alloc(%src : memref<16x16x16xf32, #hivm.address_space<gm>>,
                             %dst : memref<16x16x16xf16, #hivm.address_space<gm>>) attributes {hacc.entry, hacc.function_kind = #hacc.function_kind<DEVICE>, hivm.func_core_type = #hivm.func_core_type<AIV>} {
    %cc = memref.alloc() : memref<16x16x16xf32, #hivm.address_space<cc>>
    hivm.hir.load ins(%src : memref<16x16x16xf32, #hivm.address_space<gm>>)
                  outs(%cc : memref<16x16x16xf32, #hivm.address_space<cc>>)
    hivm.hir.fixpipe {pre_quant = #hivm.fixpipe_pre_quant_mode<F322F16>}
                     ins(%cc : memref<16x16x16xf32, #hivm.address_space<cc>>)
                     outs(%dst : memref<16x16x16xf16, #hivm.address_space<gm>>)
    return
  }
}

// -----

// A compatible configuration can be reused.
// CHECK-LABEL: func.func @existing_config_respected
// CHECK: bmu.set_segm
// CHECK-NOT: bmu.set_segm
// CHECK: bmu.region_alloc{{.*}}buffer = #bmu.buffer<ubuf>{{.*}}size = 1
// CHECK: hivm.hir.pointer_cast
// CHECK: bmu.region_free
module attributes {hacc.target = #hacc.target<"Ascend960">, dlti.target_system_spec = #dlti.target_system_spec<"NPU" : #hacc.target_device_spec<#dlti.dl_entry<"UB_SIZE", 3080192 : i32>, #dlti.dl_entry<"L1_SIZE", 4194304 : i32>, #dlti.dl_entry<"L0C_SIZE", 2097152 : i32>, #dlti.dl_entry<"UB_ALIGN_SIZE", 256 : i32>, #dlti.dl_entry<"L1_ALIGN_SIZE", 256 : i32>, #dlti.dl_entry<"L0C_ALIGN_SIZE", 4096 : i32>>>} {
  func.func @existing_config_respected(%src : memref<16x16x16xf16, #hivm.address_space<gm>>,
                                       %dst : memref<16x16x16xf16, #hivm.address_space<gm>>) attributes {hacc.entry, hacc.function_kind = #hacc.function_kind<DEVICE>, hivm.func_core_type = #hivm.func_core_type<AIV>} {
    %segm = arith.constant 808464432 : i64
    bmu.set_segm(%segm) {buffer = #bmu.buffer<ubuf>} : i64
    %lbWar = arith.constant 0 : index
    %stepWar = arith.constant 1 : index
    %ubWar = arith.constant 8 : index
    scf.for %iterWar = %lbWar to %ubWar step %stepWar {
      %ub = memref.alloc() : memref<16x16x16xf16, #hivm.address_space<ub>>
      hivm.hir.load ins(%src : memref<16x16x16xf16, #hivm.address_space<gm>>)
                    outs(%ub : memref<16x16x16xf16, #hivm.address_space<ub>>)
      hivm.hir.store ins(%ub : memref<16x16x16xf16, #hivm.address_space<ub>>)
                     outs(%dst : memref<16x16x16xf16, #hivm.address_space<gm>>)
    }
    return
  }
}

// -----

// An incompatible configuration prevents the UB claim.
// CHECK-LABEL: func.func @incompatible_config_falls_back
// CHECK: bmu.set_segm
// CHECK-NOT: bmu.region_alloc
// CHECK: memref.alloc()
// CHECK-NOT: bmu.region_alloc
module attributes {hacc.target = #hacc.target<"Ascend960">, dlti.target_system_spec = #dlti.target_system_spec<"NPU" : #hacc.target_device_spec<#dlti.dl_entry<"UB_SIZE", 3080192 : i32>, #dlti.dl_entry<"L1_SIZE", 4194304 : i32>, #dlti.dl_entry<"L0C_SIZE", 2097152 : i32>, #dlti.dl_entry<"UB_ALIGN_SIZE", 256 : i32>, #dlti.dl_entry<"L1_ALIGN_SIZE", 256 : i32>, #dlti.dl_entry<"L0C_ALIGN_SIZE", 4096 : i32>>>} {
  func.func @incompatible_config_falls_back(%src : memref<16x16x16xf16, #hivm.address_space<gm>>,
                                            %dst : memref<16x16x16xf16, #hivm.address_space<gm>>) attributes {hacc.entry, hacc.function_kind = #hacc.function_kind<DEVICE>, hivm.func_core_type = #hivm.func_core_type<AIV>} {
    %segm = arith.constant 808464400 : i64
    bmu.set_segm(%segm) {buffer = #bmu.buffer<ubuf>} : i64
    %lbWar = arith.constant 0 : index
    %stepWar = arith.constant 1 : index
    %ubWar = arith.constant 8 : index
    scf.for %iterWar = %lbWar to %ubWar step %stepWar {
      %ub = memref.alloc() : memref<16x16x16xf16, #hivm.address_space<ub>>
      hivm.hir.load ins(%src : memref<16x16x16xf16, #hivm.address_space<gm>>)
                    outs(%ub : memref<16x16x16xf16, #hivm.address_space<ub>>)
      hivm.hir.store ins(%ub : memref<16x16x16xf16, #hivm.address_space<ub>>)
                     outs(%dst : memref<16x16x16xf16, #hivm.address_space<gm>>)
    }
    return
  }
}

// -----

// A provably iteration-local multi-buffer allocation can be folded.
// CHECK-LABEL: func.func @multi_buffer_alloc
// CHECK: bmu.set_segm
// CHECK: bmu.region_alloc{{.*}}buffer = #bmu.buffer<ubuf>{{.*}}size = 1
// CHECK: hivm.hir.pointer_cast
// CHECK-NOT: hivm.multi_buffer
// CHECK: bmu.region_free
module attributes {hacc.target = #hacc.target<"Ascend960">, dlti.target_system_spec = #dlti.target_system_spec<"NPU" : #hacc.target_device_spec<#dlti.dl_entry<"UB_SIZE", 3080192 : i32>, #dlti.dl_entry<"L1_SIZE", 4194304 : i32>, #dlti.dl_entry<"L0C_SIZE", 2097152 : i32>, #dlti.dl_entry<"UB_ALIGN_SIZE", 256 : i32>, #dlti.dl_entry<"L1_ALIGN_SIZE", 256 : i32>, #dlti.dl_entry<"L0C_ALIGN_SIZE", 4096 : i32>>>} {
  func.func @multi_buffer_alloc(%src : memref<16x16x16xf16, #hivm.address_space<gm>>,
                                %dst : memref<16x16x16xf16, #hivm.address_space<gm>>) attributes {hacc.entry, hacc.function_kind = #hacc.function_kind<DEVICE>, hivm.func_core_type = #hivm.func_core_type<AIV>} {
    %lbWar = arith.constant 0 : index
    %stepWar = arith.constant 1 : index
    %ubWar = arith.constant 8 : index
    scf.for %iterWar = %lbWar to %ubWar step %stepWar {
      %ub = memref.alloc() : memref<16x16x16xf16, #hivm.address_space<ub>>
      annotation.mark %ub {hivm.multi_buffer = 2 : i32} : memref<16x16x16xf16, #hivm.address_space<ub>>
      hivm.hir.load ins(%src : memref<16x16x16xf16, #hivm.address_space<gm>>)
                    outs(%ub : memref<16x16x16xf16, #hivm.address_space<ub>>)
      hivm.hir.store ins(%ub : memref<16x16x16xf16, #hivm.address_space<ub>>)
                     outs(%dst : memref<16x16x16xf16, #hivm.address_space<gm>>)
    }
    return
  }
}

// -----

// A known non-A6 device stays on the static path.
// CHECK-LABEL: func.func @non_a6_target_keeps_static_plan
// CHECK-NOT: bmu.region_alloc
// CHECK-NOT: bmu.set_segm
// CHECK: memref.alloc()
module attributes {hacc.target = #hacc.target<"Ascend910B1">} {
  func.func @non_a6_target_keeps_static_plan(%src : memref<16x16x16xf16, #hivm.address_space<gm>>,
                                             %dst : memref<16x16x16xf16, #hivm.address_space<gm>>) attributes {hacc.entry, hacc.function_kind = #hacc.function_kind<DEVICE>, hivm.func_core_type = #hivm.func_core_type<AIV>} {
    %lbWar = arith.constant 0 : index
    %stepWar = arith.constant 1 : index
    %ubWar = arith.constant 8 : index
    scf.for %iterWar = %lbWar to %ubWar step %stepWar {
      %ub = memref.alloc() : memref<16x16x16xf16, #hivm.address_space<ub>>
      hivm.hir.load ins(%src : memref<16x16x16xf16, #hivm.address_space<gm>>)
                    outs(%ub : memref<16x16x16xf16, #hivm.address_space<ub>>)
      hivm.hir.store ins(%ub : memref<16x16x16xf16, #hivm.address_space<ub>>)
                     outs(%dst : memref<16x16x16xf16, #hivm.address_space<gm>>)
    }
    return
  }
}

// -----

// The device spec's UB budget alone does not identify the ring geometry.
// CHECK-LABEL: func.func @d3_degrade_notarget
// CHECK-NOT: bmu.
// CHECK: memref.alloc
// CHECK-NOT: bmu.
// CHECK: return
module attributes {dlti.target_system_spec = #dlti.target_system_spec<"NPU" : #hacc.target_device_spec<#dlti.dl_entry<"AI_CORE_COUNT", 64 : i32>, #dlti.dl_entry<"CUBE_CORE_COUNT", 64 : i32>, #dlti.dl_entry<"VECTOR_CORE_COUNT", 64 : i32>, #dlti.dl_entry<"UB_SIZE", 3080192 : i32>, #dlti.dl_entry<"L1_SIZE", 4194304 : i32>, #dlti.dl_entry<"L0A_SIZE", 524288 : i32>, #dlti.dl_entry<"L0B_SIZE", 524288 : i32>, #dlti.dl_entry<"L0C_SIZE", 2097152 : i32>, #dlti.dl_entry<"UB_ALIGN_SIZE", 256 : i32>, #dlti.dl_entry<"L1_ALIGN_SIZE", 256 : i32>, #dlti.dl_entry<"L0C_ALIGN_SIZE", 4096 : i32>, #dlti.dl_entry<"MINIMAL_D_CACHE_SIZE", 262144 : i32>, #dlti.dl_entry<"MAXIMUM_D_CACHE_SIZE", 983040 : i32>, #dlti.dl_entry<"ARCH", "dav-920r1">>>} {
  func.func @d3_degrade_notarget(%src : memref<4096xbf16, #hivm.address_space<gm>>,
                                 %dst : memref<4096xbf16, #hivm.address_space<gm>>) attributes {hacc.entry, hacc.function_kind = #hacc.function_kind<DEVICE>, hivm.func_core_type = #hivm.func_core_type<AIV>} {
    %c0 = arith.constant 0 : index
    %c8 = arith.constant 8 : index
    %c1 = arith.constant 1 : index
    scf.for %i = %c0 to %c8 step %c1 {
      %ub = memref.alloc() {alignment = 64 : i64} : memref<4096xbf16, #hivm.address_space<ub>>
      hivm.hir.load ins(%src : memref<4096xbf16, #hivm.address_space<gm>>) outs(%ub : memref<4096xbf16, #hivm.address_space<ub>>)
      hivm.hir.store ins(%ub : memref<4096xbf16, #hivm.address_space<ub>>) outs(%dst : memref<4096xbf16, #hivm.address_space<gm>>)
      scf.yield
    }
    return
  }
}

// -----

// Without a device spec the slice size is unknown.
module {
  // CHECK-LABEL: func.func @no_device_spec
  // CHECK-NOT: bmu.
  // CHECK: memref.alloc
  // CHECK: return

  func.func @no_device_spec(%src : memref<256xf32, #hivm.address_space<gm>>,
                            %dst : memref<256xf32, #hivm.address_space<gm>>) attributes {hacc.entry, hacc.function_kind = #hacc.function_kind<DEVICE>, hivm.func_core_type = #hivm.func_core_type<AIV>} {
    %ub = memref.alloc() : memref<256xf32, #hivm.address_space<ub>>
    hivm.hir.load ins(%src : memref<256xf32, #hivm.address_space<gm>>)
                  outs(%ub : memref<256xf32, #hivm.address_space<ub>>)
    hivm.hir.store ins(%ub : memref<256xf32, #hivm.address_space<ub>>)
                   outs(%dst : memref<256xf32, #hivm.address_space<gm>>)
    return
  }
}

// -----

// A one-time entry allocation has no cross-iteration WAR.
// CHECK-LABEL: func.func @entry_only
// CHECK-NOT: bmu.
// CHECK: memref.alloc
// CHECK-NOT: bmu.
// CHECK: return
module attributes {hacc.target = #hacc.target<"Ascend960">, dlti.target_system_spec = #dlti.target_system_spec<"NPU" : #hacc.target_device_spec<#dlti.dl_entry<"UB_SIZE", 3080192 : i32>, #dlti.dl_entry<"L1_SIZE", 4194304 : i32>, #dlti.dl_entry<"L0C_SIZE", 2097152 : i32>, #dlti.dl_entry<"UB_ALIGN_SIZE", 256 : i32>, #dlti.dl_entry<"L1_ALIGN_SIZE", 256 : i32>, #dlti.dl_entry<"L0C_ALIGN_SIZE", 4096 : i32>>>} {
  func.func @entry_only(%src : memref<16x16x16xf16, #hivm.address_space<gm>>,
                                %dst : memref<16x16x16xf16, #hivm.address_space<gm>>) attributes {hacc.entry, hacc.function_kind = #hacc.function_kind<DEVICE>, hivm.func_core_type = #hivm.func_core_type<AIV>} {
    %ub = memref.alloc() : memref<16x16x16xf16, #hivm.address_space<ub>>
    hivm.hir.load ins(%src : memref<16x16x16xf16, #hivm.address_space<gm>>)
                  outs(%ub : memref<16x16x16xf16, #hivm.address_space<ub>>)
    hivm.hir.store ins(%ub : memref<16x16x16xf16, #hivm.address_space<ub>>)
                   outs(%dst : memref<16x16x16xf16, #hivm.address_space<gm>>)
    return
  }
}

// -----

module attributes {hacc.target = #hacc.target<"Ascend960">, dlti.target_system_spec = #dlti.target_system_spec<"NPU" : #hacc.target_device_spec<#dlti.dl_entry<"UB_SIZE", 3080192 : i32>, #dlti.dl_entry<"L1_SIZE", 4194304 : i32>, #dlti.dl_entry<"L0C_SIZE", 2097152 : i32>, #dlti.dl_entry<"UB_ALIGN_SIZE", 256 : i32>, #dlti.dl_entry<"L1_ALIGN_SIZE", 256 : i32>, #dlti.dl_entry<"L0C_ALIGN_SIZE", 4096 : i32>>>} {
  // CHECK-LABEL: func.func @manual_ring
  // CHECK-NOT: bmu.region_alloc
  // CHECK: memref.alloc
  // CHECK-NOT: bmu.region_alloc
  // CHECK: return
  func.func @manual_ring(%src : memref<1024xf16, #hivm.address_space<gm>>, %dst : memref<1024xf16, #hivm.address_space<gm>>) attributes {hacc.entry, hacc.function_kind = #hacc.function_kind<DEVICE>, hivm.func_core_type = #hivm.func_core_type<AIV>} {
    %zero = arith.constant 0 : index
    %one = arith.constant 1 : index
    %slot = bmu.alloc_imm {buffer = #bmu.buffer<ubuf>, pipe = #bmu.pipe<PIPE_V>, seg = 0 : i64, size = 1 : i64} : () -> memref<1024xf16, #hivm.address_space<ub>>
    %n = arith.constant 8 : index
    scf.for %i = %zero to %n step %one {
      %buf = memref.alloc() : memref<1024xf16, #hivm.address_space<ub>>
      hivm.hir.load ins(%src : memref<1024xf16, #hivm.address_space<gm>>) outs(%buf : memref<1024xf16, #hivm.address_space<ub>>)
      hivm.hir.store ins(%buf : memref<1024xf16, #hivm.address_space<ub>>) outs(%dst : memref<1024xf16, #hivm.address_space<gm>>)
    }
    bmu.free_imm(%slot) {buffer = #bmu.buffer<ubuf>, pipe = #bmu.pipe<PIPE_V>, size = 1 : i64} : memref<1024xf16, #hivm.address_space<ub>>
    return
  }

  // CHECK-LABEL: func.func @unsigned_limit
  // CHECK: scf.for
  // CHECK: bmu.region_alloc
  // CHECK: bmu.region_free
  // CHECK: return
  func.func @unsigned_limit(%src : memref<1024xf16, #hivm.address_space<gm>>, %dst : memref<1024xf16, #hivm.address_space<gm>>, %n : index) attributes {hacc.entry, hacc.function_kind = #hacc.function_kind<DEVICE>, hivm.func_core_type = #hivm.func_core_type<AIV>} {
    %zero = arith.constant 0 : index
    %one = arith.constant 1 : index
    %limit = arith.constant -1 : index
    %cond = arith.cmpi ult, %n, %limit : index
    scf.if %cond {
      scf.for %i = %zero to %n step %one {
        %buf = memref.alloc() : memref<1024xf16, #hivm.address_space<ub>>
        hivm.hir.load ins(%src : memref<1024xf16, #hivm.address_space<gm>>) outs(%buf : memref<1024xf16, #hivm.address_space<ub>>)
        hivm.hir.store ins(%buf : memref<1024xf16, #hivm.address_space<ub>>) outs(%dst : memref<1024xf16, #hivm.address_space<gm>>)
      }
    }
    return
  }

  // CHECK-LABEL: func.func @truncated_guard
  // CHECK: scf.for
  // CHECK: bmu.region_alloc
  // CHECK: bmu.region_free
  // CHECK: return
  func.func @truncated_guard(%src : memref<1024xf16, #hivm.address_space<gm>>, %dst : memref<1024xf16, #hivm.address_space<gm>>, %n : index) attributes {hacc.entry, hacc.function_kind = #hacc.function_kind<DEVICE>, hivm.func_core_type = #hivm.func_core_type<AIV>} {
    %zero = arith.constant 0 : index
    %one = arith.constant 1 : index
    %small = arith.index_cast %n : index to i32
    %limit = arith.constant 1 : i32
    %cond = arith.cmpi sle, %small, %limit : i32
    scf.if %cond {
      scf.for %i = %zero to %n step %one {
        %buf = memref.alloc() : memref<1024xf16, #hivm.address_space<ub>>
        hivm.hir.load ins(%src : memref<1024xf16, #hivm.address_space<gm>>) outs(%buf : memref<1024xf16, #hivm.address_space<ub>>)
        hivm.hir.store ins(%buf : memref<1024xf16, #hivm.address_space<ub>>) outs(%dst : memref<1024xf16, #hivm.address_space<gm>>)
      }
    }
    return
  }

  // CHECK-LABEL: func.func @wide_distance
  // CHECK: scf.for
  // CHECK: bmu.region_alloc
  // CHECK: bmu.region_free
  // CHECK: return
  func.func @wide_distance(%src : memref<1024xf16, #hivm.address_space<gm>>, %dst : memref<1024xf16, #hivm.address_space<gm>>) attributes {hacc.entry, hacc.function_kind = #hacc.function_kind<DEVICE>, hivm.func_core_type = #hivm.func_core_type<AIV>} {
    %zero = arith.constant 0 : index
    %one = arith.constant 1 : index
    %n = arith.constant 9223372036854775807 : index
    scf.for %i = %zero to %n step %one {
      %buf = memref.alloc() : memref<1024xf16, #hivm.address_space<ub>>
      hivm.hir.load ins(%src : memref<1024xf16, #hivm.address_space<gm>>) outs(%buf : memref<1024xf16, #hivm.address_space<ub>>)
      hivm.hir.store ins(%buf : memref<1024xf16, #hivm.address_space<ub>>) outs(%dst : memref<1024xf16, #hivm.address_space<gm>>)
    }
    return
  }

  // CHECK-LABEL: func.func @conditional_predecessor
  // CHECK-NOT: bmu.region_alloc
  // CHECK: memref.alloc
  // CHECK-NOT: bmu.region_alloc
  // CHECK: return
  func.func @conditional_predecessor(%src : memref<1024xf16, #hivm.address_space<gm>>, %dst : memref<1024xf16, #hivm.address_space<gm>>, %a : i1, %b : i1) attributes {hacc.entry, hacc.function_kind = #hacc.function_kind<DEVICE>, hivm.func_core_type = #hivm.func_core_type<AIV>} {
    %zero = arith.constant 0 : index
    %one = arith.constant 1 : index
    %n = arith.constant 8 : index
    scf.for %i = %zero to %n step %one {
      %buf = memref.alloc() : memref<1024xf16, #hivm.address_space<ub>>
      scf.if %a {
        hivm.hir.load ins(%src : memref<1024xf16, #hivm.address_space<gm>>) outs(%buf : memref<1024xf16, #hivm.address_space<ub>>)
      }
      scf.if %b {
        hivm.hir.load ins(%src : memref<1024xf16, #hivm.address_space<gm>>) outs(%buf : memref<1024xf16, #hivm.address_space<ub>>)
      } else {
        %fill = arith.constant 0.0 : f16
        hivm.hir.vbrc ins(%fill : f16) outs(%buf : memref<1024xf16, #hivm.address_space<ub>>)
      }
      hivm.hir.store ins(%buf : memref<1024xf16, #hivm.address_space<ub>>) outs(%dst : memref<1024xf16, #hivm.address_space<gm>>)
    }
    return
  }
}

// -----

module attributes {hacc.target = #hacc.target<"Ascend960">, dlti.target_system_spec = #dlti.target_system_spec<"NPU" : #hacc.target_device_spec<#dlti.dl_entry<"UB_SIZE", 3080192 : i32>, #dlti.dl_entry<"L1_SIZE", 4194304 : i32>, #dlti.dl_entry<"L0C_SIZE", 2097152 : i32>, #dlti.dl_entry<"UB_ALIGN_SIZE", 256 : i32>, #dlti.dl_entry<"L1_ALIGN_SIZE", 256 : i32>, #dlti.dl_entry<"L0C_ALIGN_SIZE", 4096 : i32>>>} {
  // The shape `compute_slot_mapping` has: the guarded loop runs one iteration
  // because `end - start <= 256` is exactly its step, while the `else` branch
  // keeps a long loop that is still worth claiming. Only the short branch goes
  // back to the static plan.
  // CHECK-LABEL: func.func @adaptive_short_loop_stays_static
  // CHECK: scf.if
  // CHECK-NOT: bmu.region_alloc
  // CHECK: } else {
  // CHECK: bmu.region_alloc{{.*}}buffer = #bmu.buffer<ubuf>{{.*}}size = {{[0-9]+}}
  // CHECK: bmu.region_free
  func.func @adaptive_short_loop_stays_static(%lb : index, %ub : index,
                                              %src : memref<1024xbf16, #hivm.address_space<gm>>,
                                              %dst : memref<1024xbf16, #hivm.address_space<gm>>)
      attributes {hacc.entry, hacc.function_kind = #hacc.function_kind<DEVICE>, hivm.func_core_type = #hivm.func_core_type<AIV>} {
    %c256 = arith.constant 256 : index
    %c1024 = arith.constant 1024 : index
    %range = arith.subi %ub, %lb : index
    %fits = arith.cmpi sle, %range, %c256 : index
    scf.if %fits {
      scf.for %i = %lb to %ub step %c256 {
        %a = memref.alloc() : memref<1024xbf16, #hivm.address_space<ub>>
        hivm.hir.load ins(%src : memref<1024xbf16, #hivm.address_space<gm>>) outs(%a : memref<1024xbf16, #hivm.address_space<ub>>)
        hivm.hir.store ins(%a : memref<1024xbf16, #hivm.address_space<ub>>) outs(%dst : memref<1024xbf16, #hivm.address_space<gm>>)
      }
    } else {
      scf.for %j = %lb to %ub step %c1024 {
        %b = memref.alloc() : memref<1024xbf16, #hivm.address_space<ub>>
        hivm.hir.load ins(%src : memref<1024xbf16, #hivm.address_space<gm>>) outs(%b : memref<1024xbf16, #hivm.address_space<ub>>)
        hivm.hir.store ins(%b : memref<1024xbf16, #hivm.address_space<ub>>) outs(%dst : memref<1024xbf16, #hivm.address_space<gm>>)
      }
    }
    return
  }
}
