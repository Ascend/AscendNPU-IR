// RUN: bishengir-opt %s -hacc-append-device-spec=target=Ascend960 -hivm-bmu-plan=enabled -hivm-plan-memory -split-input-file | FileCheck %s
// RUN: bishengir-opt %s -hacc-append-device-spec=target=Ascend960 -hivm-plan-memory -split-input-file > %t.baseline
// RUN: bishengir-opt %s -hacc-append-device-spec=target=Ascend960 -hivm-bmu-plan -hivm-plan-memory -split-input-file > %t.disabled
// RUN: diff %t.baseline %t.disabled
// design: bmu#s.3.3.5 bmu#s.3.3.9
// RUN: bishengir-opt %s -hacc-append-device-spec=target=Ascend960 -hivm-bmu-plan -hivm-plan-memory -split-input-file | FileCheck %s --check-prefix=DISABLED

// The BMU plan claims UB while the static planner still addresses L1.
// With BMU disabled, both buffers receive static addresses.

// An 8 KiB member occupies one physical Ascend960 slice.
// CHECK-LABEL: func.func @claimed_buffers_leave_the_planner_alone
// CHECK-NOT: bmu.region_alloc{{.*}}buffer = #bmu.buffer<cbuf>
// CHECK: bmu.set_segm
// CHECK: bmu.region_alloc{{.*}}buffer = #bmu.buffer<ubuf>{{.*}}size = 1
// CHECK: hivm.hir.pointer_cast(%c0_i64) : memref<16x16x16xf16, #hivm.address_space<cbuf>>
// CHECK: hivm.hir.pointer_cast
// CHECK: bmu.region_free

module attributes {dlti.target_system_spec = #dlti.target_system_spec<"NPU" : #hacc.target_device_spec<#dlti.dl_entry<"UB_SIZE", 3080192 : i32>, #dlti.dl_entry<"L1_SIZE", 4194304 : i32>, #dlti.dl_entry<"L0C_SIZE", 2097152 : i32>, #dlti.dl_entry<"UB_ALIGN_SIZE", 256 : i32>, #dlti.dl_entry<"L1_ALIGN_SIZE", 256 : i32>, #dlti.dl_entry<"L0C_ALIGN_SIZE", 4096 : i32>>>} {
  // DISABLED-LABEL: func.func @claimed_buffers_leave_the_planner_alone
  func.func @claimed_buffers_leave_the_planner_alone(%src : memref<16x16x16xf16, #hivm.address_space<gm>>,
                                                    %dst : memref<16x16x16xf16, #hivm.address_space<gm>>) attributes {hacc.entry, hacc.function_kind = #hacc.function_kind<DEVICE>, hivm.func_core_type = #hivm.func_core_type<AIV>} {
    // DISABLED-NOT: bmu.region_alloc
    // DISABLED-NOT: bmu.set_segm
    // DISABLED-DAG: hivm.hir.pointer_cast({{.*}}) : memref<16x16x16xf16, #hivm.address_space<ub>>
    // DISABLED-DAG: hivm.hir.pointer_cast({{.*}}) : memref<16x16x16xf16, #hivm.address_space<cbuf>>
    %lbWar = arith.constant 0 : index
    %stepWar = arith.constant 1 : index
    %ubWar = arith.constant 8 : index
    scf.for %iterWar = %lbWar to %ubWar step %stepWar {
      %ub = memref.alloc() : memref<16x16x16xf16, #hivm.address_space<ub>>
      %l1 = memref.alloc() : memref<16x16x16xf16, #hivm.address_space<cbuf>>
      hivm.hir.load ins(%src : memref<16x16x16xf16, #hivm.address_space<gm>>)
                    outs(%ub : memref<16x16x16xf16, #hivm.address_space<ub>>)
      hivm.hir.store ins(%ub : memref<16x16x16xf16, #hivm.address_space<ub>>)
                     outs(%dst : memref<16x16x16xf16, #hivm.address_space<gm>>)
      hivm.hir.load ins(%src : memref<16x16x16xf16, #hivm.address_space<gm>>)
                    outs(%l1 : memref<16x16x16xf16, #hivm.address_space<cbuf>>)
      hivm.hir.nz2nd ins(%l1 : memref<16x16x16xf16, #hivm.address_space<cbuf>>)
                      outs(%dst : memref<16x16x16xf16, #hivm.address_space<gm>>)
    }
    return
  }
}

// -----

module {
  // DISABLED-LABEL: func.func @addressed_pointer_cast
  func.func @addressed_pointer_cast(%src : memref<256xf32, #hivm.address_space<gm>>,
                                    %dst : memref<256xf32, #hivm.address_space<gm>>) attributes {hacc.entry, hacc.function_kind = #hacc.function_kind<DEVICE>, hivm.func_core_type = #hivm.func_core_type<AIV>} {
    // DISABLED: bmu.alloc_region_imm
    %base = bmu.alloc_region_imm {buffer = #bmu.buffer<ubuf>, pipe = #bmu.pipe<PIPE_MTE2>, seg = 0 : i64, size = 1 : i64} : () -> i64
    // DISABLED: hivm.hir.pointer_cast
    %pre = hivm.hir.pointer_cast(%base) : memref<256xf32, #hivm.address_space<ub>>
    hivm.hir.load ins(%src : memref<256xf32, #hivm.address_space<gm>>) outs(%pre : memref<256xf32, #hivm.address_space<ub>>)
    %ub = memref.alloc() : memref<256xf32, #hivm.address_space<ub>>
    hivm.hir.load ins(%src : memref<256xf32, #hivm.address_space<gm>>) outs(%ub : memref<256xf32, #hivm.address_space<ub>>)
    hivm.hir.store ins(%ub : memref<256xf32, #hivm.address_space<ub>>) outs(%dst : memref<256xf32, #hivm.address_space<gm>>)
    // DISABLED-NOT: memref.alloc
    // DISABLED: bmu.free_region_imm
    bmu.free_region_imm(%base) {buffer = #bmu.buffer<ubuf>, pipe = #bmu.pipe<PIPE_MTE3>, size = 1 : i64} : i64
    return
  }
}

// -----

// A static allocation still needs planning when BMU owns the loop scratch.
// CHECK-LABEL: func.func @ring_scratch_with_static_window
// CHECK: bmu.region_alloc
// CHECK: %[[SCRATCH:[^ ]+]] = hivm.hir.pointer_cast({{.*}}) : memref<4xf32, #hivm.address_space<ub>>
// CHECK: hivm.hir.vcumsum
// CHECK-SAME: temp_buffer(%[[SCRATCH]] :
// CHECK: bmu.region_free
// CHECK: scf.if
// CHECK: hivm.hir.pointer_cast({{.*}}) : memref<32xf32, #hivm.address_space<ub>>
module {
  func.func @ring_scratch_with_static_window(%lb : index, %ub : index, %step : index, %cond : i1,
      %src : memref<64xf32, #hivm.address_space<gm>>, %dst : memref<64xf32, #hivm.address_space<gm>>,
      %static_src : memref<32xf32, #hivm.address_space<gm>>, %static_dst : memref<32xf32, #hivm.address_space<gm>>)
      attributes {hacc.entry, hacc.function_kind = #hacc.function_kind<DEVICE>, hivm.func_core_type = #hivm.func_core_type<AIV>} {
    scf.for %i = %lb to %ub step %step {
      %in = memref.alloc() : memref<64xf32, #hivm.address_space<ub>>
      %out = memref.alloc() : memref<64xf32, #hivm.address_space<ub>>
      %tmp = memref.alloc() : memref<4xf32, #hivm.address_space<ub>>
      hivm.hir.load ins(%src : memref<64xf32, #hivm.address_space<gm>>) outs(%in : memref<64xf32, #hivm.address_space<ub>>)
      hivm.hir.vcumsum {hivm.vf_mode = #hivm.vf_mode<SIMT>} ins(%in : memref<64xf32, #hivm.address_space<ub>>) outs(%out : memref<64xf32, #hivm.address_space<ub>>) temp_buffer(%tmp : memref<4xf32, #hivm.address_space<ub>>) cum_dims = [0] reverse = false
      hivm.hir.store ins(%out : memref<64xf32, #hivm.address_space<ub>>) outs(%dst : memref<64xf32, #hivm.address_space<gm>>)
    }
    scf.if %cond {
      %static = memref.alloc() : memref<32xf32, #hivm.address_space<ub>>
      hivm.hir.load ins(%static_src : memref<32xf32, #hivm.address_space<gm>>) outs(%static : memref<32xf32, #hivm.address_space<ub>>)
      hivm.hir.store ins(%static : memref<32xf32, #hivm.address_space<ub>>) outs(%static_dst : memref<32xf32, #hivm.address_space<gm>>)
    }
    return
  }
}
