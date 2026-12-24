// RUN: bishengir-opt %s -pass-pipeline="builtin.module(func.func(hivm-bmu-plan{enabled=true}))" -split-input-file | FileCheck %s --implicit-check-not=hivm.hir.set_flag --implicit-check-not=hivm.hir.wait_flag --implicit-check-not=hivm.hir.pipe_barrier

// CHECK-LABEL: func.func @v_writer
// CHECK: %[[VW_REGION:.*]] = bmu.region_alloc {buffer = #bmu.buffer<ubuf>, pipe = #bmu.pipe<PIPE_V>, seg = 0 : i64, size = 1 : i64} : () -> !bmu.region
// CHECK: %[[VW_ADDR:.*]] = bmu.region_addr(%[[VW_REGION]])
// CHECK: %[[VW_VIEW:.*]] = hivm.hir.pointer_cast(%[[VW_ADDR]]) : memref<2048xf32, #hivm.address_space<ub>>
// CHECK: call @vf_write(%[[VW_VIEW]])
// CHECK: bmu.region_free(%[[VW_REGION]]) {pipe = #bmu.pipe<PIPE_MTE3>} : !bmu.region
module attributes {hacc.target = #hacc.target<"Ascend960">, dlti.target_system_spec = #dlti.target_system_spec<"NPU" : #hacc.target_device_spec<#dlti.dl_entry<"UB_SIZE", 3080192 : i32>, #dlti.dl_entry<"L1_SIZE", 4194304 : i32>, #dlti.dl_entry<"L0C_SIZE", 2097152 : i32>, #dlti.dl_entry<"UB_ALIGN_SIZE", 256 : i32>, #dlti.dl_entry<"L1_ALIGN_SIZE", 256 : i32>, #dlti.dl_entry<"L0C_ALIGN_SIZE", 4096 : i32>>>} {
  func.func private @vf_write(%dst: memref<2048xf32, #hivm.address_space<ub>>) attributes {hivm.vector_function, no_inline} {
    %c0 = arith.constant 0 : index
    %value = arith.constant 0.0 : f32
    memref.store %value, %dst[%c0] : memref<2048xf32, #hivm.address_space<ub>>
    return
  }

  func.func @v_writer(%src: memref<2048xf32, #hivm.address_space<gm>>,
                      %dst: memref<2048xf32, #hivm.address_space<gm>>) attributes {hacc.entry, hacc.function_kind = #hacc.function_kind<DEVICE>, hivm.func_core_type = #hivm.func_core_type<AIV>} {
    %lbWar = arith.constant 0 : index
    %stepWar = arith.constant 1 : index
    %ubWar = arith.constant 8 : index
    scf.for %iterWar = %lbWar to %ubWar step %stepWar {
      %ub = memref.alloc() : memref<2048xf32, #hivm.address_space<ub>>
      func.call @vf_write(%ub) : (memref<2048xf32, #hivm.address_space<ub>>) -> ()
      hivm.hir.store ins(%ub : memref<2048xf32, #hivm.address_space<ub>>)
                     outs(%dst : memref<2048xf32, #hivm.address_space<gm>>)
    }
    return
  }
}

// CHECK-LABEL: func.func @v_reader
// CHECK: %[[VR_REGION:.*]] = bmu.region_alloc {buffer = #bmu.buffer<ubuf>, pipe = #bmu.pipe<PIPE_MTE2>, seg = 0 : i64, size = 1 : i64} : () -> !bmu.region
// CHECK: hivm.hir.load
// CHECK: call @vf_read
// CHECK: hivm.hir.store
// CHECK: bmu.region_free(%[[VR_REGION]]) {pipe = #bmu.pipe<PIPE_MTE3>} : !bmu.region

// -----

module attributes {hacc.target = #hacc.target<"Ascend960">, dlti.target_system_spec = #dlti.target_system_spec<"NPU" : #hacc.target_device_spec<#dlti.dl_entry<"UB_SIZE", 3080192 : i32>, #dlti.dl_entry<"L1_SIZE", 4194304 : i32>, #dlti.dl_entry<"L0C_SIZE", 2097152 : i32>, #dlti.dl_entry<"UB_ALIGN_SIZE", 256 : i32>, #dlti.dl_entry<"L1_ALIGN_SIZE", 256 : i32>, #dlti.dl_entry<"L0C_ALIGN_SIZE", 4096 : i32>>>} {
  func.func private @vf_read(%src: memref<2048xf32, #hivm.address_space<ub>>) attributes {hivm.vector_function, no_inline} {
    %c0 = arith.constant 0 : index
    %value = memref.load %src[%c0] : memref<2048xf32, #hivm.address_space<ub>>
    return
  }

  func.func @v_reader(%src: memref<2048xf32, #hivm.address_space<gm>>,
                      %dst: memref<2048xf32, #hivm.address_space<gm>>) attributes {hacc.entry, hacc.function_kind = #hacc.function_kind<DEVICE>, hivm.func_core_type = #hivm.func_core_type<AIV>} {
    %lbWar = arith.constant 0 : index
    %stepWar = arith.constant 1 : index
    %ubWar = arith.constant 8 : index
    scf.for %iterWar = %lbWar to %ubWar step %stepWar {
      %ub = memref.alloc() : memref<2048xf32, #hivm.address_space<ub>>
      hivm.hir.load ins(%src : memref<2048xf32, #hivm.address_space<gm>>)
                    outs(%ub : memref<2048xf32, #hivm.address_space<ub>>)
      func.call @vf_read(%ub) : (memref<2048xf32, #hivm.address_space<ub>>) -> ()
      hivm.hir.store ins(%ub : memref<2048xf32, #hivm.address_space<ub>>)
                     outs(%dst : memref<2048xf32, #hivm.address_space<gm>>)
    }
    return
  }

  // A later vector read extends the lifetime but does not change the release pipe.
  // CHECK-LABEL: func.func @store_then_v_reader
  // CHECK: %[[R:.*]] = bmu.region_alloc
  // CHECK: hivm.hir.store
  // CHECK: call @vf_read
  // CHECK: bmu.region_free(%[[R]]) {pipe = #bmu.pipe<PIPE_MTE3>}
  func.func @store_then_v_reader(%src: memref<2048xf32, #hivm.address_space<gm>>,
                      %dst: memref<2048xf32, #hivm.address_space<gm>>) attributes {hacc.entry, hacc.function_kind = #hacc.function_kind<DEVICE>, hivm.func_core_type = #hivm.func_core_type<AIV>} {
    %lbWar = arith.constant 0 : index
    %stepWar = arith.constant 1 : index
    %ubWar = arith.constant 8 : index
    scf.for %iterWar = %lbWar to %ubWar step %stepWar {
      %ub = memref.alloc() : memref<2048xf32, #hivm.address_space<ub>>
      hivm.hir.load ins(%src : memref<2048xf32, #hivm.address_space<gm>>)
                    outs(%ub : memref<2048xf32, #hivm.address_space<ub>>)
      hivm.hir.store ins(%ub : memref<2048xf32, #hivm.address_space<ub>>)
                     outs(%dst : memref<2048xf32, #hivm.address_space<gm>>)
      func.call @vf_read(%ub) : (memref<2048xf32, #hivm.address_space<ub>>) -> ()
    }
    return
  }
}

// The vector-only loop must leave the ring available to the DMA loop.
// CHECK-LABEL: func.func @read_write
// CHECK: scf.for
// CHECK-NOT: bmu.region_alloc
// CHECK: memref.alloc
// CHECK: call @vf_read_write
// CHECK: scf.for
// CHECK: %[[RW_REGION:.*]] = bmu.region_alloc
// CHECK: bmu.region_addr(%[[RW_REGION]])
// CHECK: hivm.hir.load
// CHECK: %[[SCRATCH:.*]] = bmu.region_addr(%[[RW_REGION]])
// CHECK: %[[VIEW:.*]] = hivm.hir.pointer_cast(%[[SCRATCH]])
// CHECK: call @vf_read_write(%[[VIEW]])
// CHECK: hivm.hir.store
// CHECK: bmu.region_free(%[[RW_REGION]])

// -----

module attributes {hacc.target = #hacc.target<"Ascend960">, dlti.target_system_spec = #dlti.target_system_spec<"NPU" : #hacc.target_device_spec<#dlti.dl_entry<"UB_SIZE", 3080192 : i32>, #dlti.dl_entry<"L1_SIZE", 4194304 : i32>, #dlti.dl_entry<"L0C_SIZE", 2097152 : i32>, #dlti.dl_entry<"UB_ALIGN_SIZE", 256 : i32>, #dlti.dl_entry<"L1_ALIGN_SIZE", 256 : i32>, #dlti.dl_entry<"L0C_ALIGN_SIZE", 4096 : i32>>>} {
  func.func private @vf_read_write(%buffer: memref<2048xf32, #hivm.address_space<ub>>) attributes {hivm.vector_function, no_inline} {
    %c0 = arith.constant 0 : index
    %init = arith.constant 0.0 : f32
    memref.store %init, %buffer[%c0] : memref<2048xf32, #hivm.address_space<ub>>
    %value = memref.load %buffer[%c0] : memref<2048xf32, #hivm.address_space<ub>>
    memref.store %value, %buffer[%c0] : memref<2048xf32, #hivm.address_space<ub>>
    return
  }

  func.func @read_write(%dst: memref<2048xf32, #hivm.address_space<gm>>) attributes {hacc.entry, hacc.function_kind = #hacc.function_kind<DEVICE>, hivm.func_core_type = #hivm.func_core_type<AIV>} {
    %lbWar = arith.constant 0 : index
    %stepWar = arith.constant 1 : index
    %ubWar = arith.constant 8 : index
    scf.for %iterWar = %lbWar to %ubWar step %stepWar {
      %ub = memref.alloc() : memref<2048xf32, #hivm.address_space<ub>>
      func.call @vf_read_write(%ub) : (memref<2048xf32, #hivm.address_space<ub>>) -> ()
    }
    scf.for %i = %lbWar to %ubWar step %stepWar {
      %tmp = memref.alloc() : memref<2048xf32, #hivm.address_space<ub>>
      hivm.hir.load ins(%dst : memref<2048xf32, #hivm.address_space<gm>>)
                    outs(%tmp : memref<2048xf32, #hivm.address_space<ub>>)
      %scratch = memref.alloc() : memref<2048xf32, #hivm.address_space<ub>>
      func.call @vf_read_write(%scratch) : (memref<2048xf32, #hivm.address_space<ub>>) -> ()
      hivm.hir.store ins(%tmp : memref<2048xf32, #hivm.address_space<ub>>)
                     outs(%dst : memref<2048xf32, #hivm.address_space<gm>>)
    }
    return
  }
}

// CHECK-LABEL: func.func @view_write
// CHECK: %[[VIEWW_REGION:.*]] = bmu.region_alloc {buffer = #bmu.buffer<ubuf>, pipe = #bmu.pipe<PIPE_V>, seg = 0 : i64, size = 2 : i64} : () -> !bmu.region
// CHECK: %[[VIEWW_VIEW:.*]] = hivm.hir.pointer_cast
// CHECK: %[[VIEWW_SUB:.*]] = memref.subview %[[VIEWW_VIEW]]
// CHECK: call @vf_write_2048(%[[VIEWW_SUB]])
// CHECK: bmu.region_free(%[[VIEWW_REGION]]) {pipe = #bmu.pipe<PIPE_MTE3>} : !bmu.region

// -----

module attributes {hacc.target = #hacc.target<"Ascend960">, dlti.target_system_spec = #dlti.target_system_spec<"NPU" : #hacc.target_device_spec<#dlti.dl_entry<"UB_SIZE", 3080192 : i32>, #dlti.dl_entry<"L1_SIZE", 4194304 : i32>, #dlti.dl_entry<"L0C_SIZE", 2097152 : i32>, #dlti.dl_entry<"UB_ALIGN_SIZE", 256 : i32>, #dlti.dl_entry<"L1_ALIGN_SIZE", 256 : i32>, #dlti.dl_entry<"L0C_ALIGN_SIZE", 4096 : i32>>>} {
  func.func private @vf_write_2048(%dst: memref<2048xf32, strided<[1]>, #hivm.address_space<ub>>) attributes {hivm.vector_function, no_inline} {
    %c0 = arith.constant 0 : index
    %value = arith.constant 0.0 : f32
    memref.store %value, %dst[%c0] : memref<2048xf32, strided<[1]>, #hivm.address_space<ub>>
    return
  }

  func.func @view_write(%dst: memref<4096xf32, #hivm.address_space<gm>>) attributes {hacc.entry, hacc.function_kind = #hacc.function_kind<DEVICE>, hivm.func_core_type = #hivm.func_core_type<AIV>} {
    %lbWar = arith.constant 0 : index
    %stepWar = arith.constant 1 : index
    %ubWar = arith.constant 8 : index
    scf.for %iterWar = %lbWar to %ubWar step %stepWar {
      %ub = memref.alloc() : memref<4096xf32, #hivm.address_space<ub>>
      %sub = memref.subview %ub[0] [2048] [1] : memref<4096xf32, #hivm.address_space<ub>> to memref<2048xf32, strided<[1]>, #hivm.address_space<ub>>
      func.call @vf_write_2048(%sub) : (memref<2048xf32, strided<[1]>, #hivm.address_space<ub>>) -> ()
      hivm.hir.store ins(%ub : memref<4096xf32, #hivm.address_space<ub>>)
                     outs(%dst : memref<4096xf32, #hivm.address_space<gm>>)
    }
    return
  }
}

// CHECK-LABEL: func.func @unannotated_external
// CHECK-NOT: bmu.

// -----

module attributes {hacc.target = #hacc.target<"Ascend960">, dlti.target_system_spec = #dlti.target_system_spec<"NPU" : #hacc.target_device_spec<#dlti.dl_entry<"UB_SIZE", 3080192 : i32>, #dlti.dl_entry<"L1_SIZE", 4194304 : i32>, #dlti.dl_entry<"L0C_SIZE", 2097152 : i32>, #dlti.dl_entry<"UB_ALIGN_SIZE", 256 : i32>, #dlti.dl_entry<"L1_ALIGN_SIZE", 256 : i32>, #dlti.dl_entry<"L0C_ALIGN_SIZE", 4096 : i32>>>} {
  func.func private @vf_external(%buffer: memref<2048xf32, #hivm.address_space<ub>>) attributes {hivm.vector_function, no_inline}

  func.func @unannotated_external(%dst: memref<2048xf32, #hivm.address_space<gm>>) attributes {hacc.entry, hacc.function_kind = #hacc.function_kind<DEVICE>, hivm.func_core_type = #hivm.func_core_type<AIV>} {
    %lbWar = arith.constant 0 : index
    %stepWar = arith.constant 1 : index
    %ubWar = arith.constant 8 : index
    scf.for %iterWar = %lbWar to %ubWar step %stepWar {
      %ub = memref.alloc() : memref<2048xf32, #hivm.address_space<ub>>
      func.call @vf_external(%ub) : (memref<2048xf32, #hivm.address_space<ub>>) -> ()
      hivm.hir.store ins(%ub : memref<2048xf32, #hivm.address_space<ub>>)
                     outs(%dst : memref<2048xf32, #hivm.address_space<gm>>)
    }
    return
  }
}

// CHECK-LABEL: func.func @unknown_callee
// CHECK-NOT: bmu.

// -----

module attributes {hacc.target = #hacc.target<"Ascend960">, dlti.target_system_spec = #dlti.target_system_spec<"NPU" : #hacc.target_device_spec<#dlti.dl_entry<"UB_SIZE", 3080192 : i32>, #dlti.dl_entry<"L1_SIZE", 4194304 : i32>, #dlti.dl_entry<"L0C_SIZE", 2097152 : i32>, #dlti.dl_entry<"UB_ALIGN_SIZE", 256 : i32>, #dlti.dl_entry<"L1_ALIGN_SIZE", 256 : i32>, #dlti.dl_entry<"L0C_ALIGN_SIZE", 4096 : i32>>>} {
  func.func private @plain_helper(%buffer: memref<2048xf32, #hivm.address_space<ub>>)

  func.func @unknown_callee(%dst: memref<2048xf32, #hivm.address_space<gm>>) attributes {hacc.entry, hacc.function_kind = #hacc.function_kind<DEVICE>, hivm.func_core_type = #hivm.func_core_type<AIV>} {
    %lbWar = arith.constant 0 : index
    %stepWar = arith.constant 1 : index
    %ubWar = arith.constant 8 : index
    scf.for %iterWar = %lbWar to %ubWar step %stepWar {
      %ub = memref.alloc() : memref<2048xf32, #hivm.address_space<ub>>
      func.call @plain_helper(%ub) : (memref<2048xf32, #hivm.address_space<ub>>) -> ()
      hivm.hir.store ins(%ub : memref<2048xf32, #hivm.address_space<ub>>)
                     outs(%dst : memref<2048xf32, #hivm.address_space<gm>>)
    }
    return
  }
}

// CHECK-LABEL: func.func @nested_unknown
// CHECK-NOT: bmu.

// -----

module attributes {hacc.target = #hacc.target<"Ascend960">, dlti.target_system_spec = #dlti.target_system_spec<"NPU" : #hacc.target_device_spec<#dlti.dl_entry<"UB_SIZE", 3080192 : i32>, #dlti.dl_entry<"L1_SIZE", 4194304 : i32>, #dlti.dl_entry<"L0C_SIZE", 2097152 : i32>, #dlti.dl_entry<"UB_ALIGN_SIZE", 256 : i32>, #dlti.dl_entry<"L1_ALIGN_SIZE", 256 : i32>, #dlti.dl_entry<"L0C_ALIGN_SIZE", 4096 : i32>>>} {
  func.func private @nested_helper(%buffer: memref<2048xf32, #hivm.address_space<ub>>)

  func.func private @vf_nested(%buffer: memref<2048xf32, #hivm.address_space<ub>>) attributes {hivm.vector_function, no_inline} {
    func.call @nested_helper(%buffer) : (memref<2048xf32, #hivm.address_space<ub>>) -> ()
    return
  }

  func.func @nested_unknown(%dst: memref<2048xf32, #hivm.address_space<gm>>) attributes {hacc.entry, hacc.function_kind = #hacc.function_kind<DEVICE>, hivm.func_core_type = #hivm.func_core_type<AIV>} {
    %lbWar = arith.constant 0 : index
    %stepWar = arith.constant 1 : index
    %ubWar = arith.constant 8 : index
    scf.for %iterWar = %lbWar to %ubWar step %stepWar {
      %ub = memref.alloc() : memref<2048xf32, #hivm.address_space<ub>>
      func.call @vf_nested(%ub) : (memref<2048xf32, #hivm.address_space<ub>>) -> ()
      hivm.hir.store ins(%ub : memref<2048xf32, #hivm.address_space<ub>>)
                     outs(%dst : memref<2048xf32, #hivm.address_space<gm>>)
    }
    return
  }
}

// -----
// The unbound read/write effects of debug cannot prove an empty VF summary.
// CHECK-LABEL: func.func @unbound_effect
// CHECK-NOT: bmu.
// CHECK: memref.alloc
// CHECK: call @vf_debug
// CHECK-NOT: bmu.
// CHECK: return
module attributes {hacc.target = #hacc.target<"Ascend960">, dlti.target_system_spec = #dlti.target_system_spec<"NPU" : #hacc.target_device_spec<#dlti.dl_entry<"UB_SIZE", 3080192 : i32>, #dlti.dl_entry<"L1_SIZE", 4194304 : i32>, #dlti.dl_entry<"L0C_SIZE", 2097152 : i32>, #dlti.dl_entry<"UB_ALIGN_SIZE", 256 : i32>, #dlti.dl_entry<"L1_ALIGN_SIZE", 256 : i32>, #dlti.dl_entry<"L0C_ALIGN_SIZE", 4096 : i32>>>} {
  func.func private @vf_debug(%src: memref<2048xf32, #hivm.address_space<ub>>) attributes {hivm.vector_function, no_inline} {
    hivm.hir.debug {debugtype = "print", hex = false, prefix = ""} %src : memref<2048xf32, #hivm.address_space<ub>>
    return
  }

  func.func @unbound_effect(%src: memref<2048xf32, #hivm.address_space<gm>>,
                      %dst: memref<2048xf32, #hivm.address_space<gm>>) attributes {hacc.entry, hacc.function_kind = #hacc.function_kind<DEVICE>, hivm.func_core_type = #hivm.func_core_type<AIV>} {
    %lbWar = arith.constant 0 : index
    %stepWar = arith.constant 1 : index
    %ubWar = arith.constant 8 : index
    scf.for %iterWar = %lbWar to %ubWar step %stepWar {
      %ub = memref.alloc() : memref<2048xf32, #hivm.address_space<ub>>
      hivm.hir.load ins(%src : memref<2048xf32, #hivm.address_space<gm>>)
                    outs(%ub : memref<2048xf32, #hivm.address_space<ub>>)
      func.call @vf_debug(%ub) : (memref<2048xf32, #hivm.address_space<ub>>) -> ()
      hivm.hir.store ins(%ub : memref<2048xf32, #hivm.address_space<ub>>)
                     outs(%dst : memref<2048xf32, #hivm.address_space<gm>>)
    }
    return
  }
}

// -----

// The same VF sees different actuals at each call. The scratch buffer
// occupies both operand positions and needs both directions to be claimed.
// CHECK-LABEL: func.func @vf_operand_mapping
// CHECK: %[[REG:.*]] = bmu.region_alloc {{.*}}pipe = #bmu.pipe<PIPE_MTE2>
// CHECK: bmu.region_addr(%[[REG]])
// CHECK: %[[IN:.*]] = hivm.hir.pointer_cast
// CHECK: hivm.hir.load
// CHECK: bmu.region_addr(%[[REG]])
// CHECK: %[[OUT:.*]] = hivm.hir.pointer_cast
// CHECK: call @copy_vf(%[[IN]], %[[OUT]])
// CHECK: call @copy_vf(%[[OUT]], %[[IN]])
// CHECK: bmu.region_addr(%[[REG]])
// CHECK: %[[TMP:.*]] = hivm.hir.pointer_cast
// CHECK: call @init_vf(%[[TMP]], %[[TMP]])
// CHECK: call @declared(%[[OUT]])
// CHECK: hivm.hir.store ins(%[[OUT]]
// CHECK: bmu.region_free(%[[REG]]) {pipe = #bmu.pipe<PIPE_MTE3>}
!ub = memref<2048xf32, #hivm.address_space<ub>>
!gm = memref<2048xf32, #hivm.address_space<gm>>
module attributes {hacc.target = #hacc.target<"Ascend960">, dlti.target_system_spec = #dlti.target_system_spec<"NPU" : #hacc.target_device_spec<#dlti.dl_entry<"UB_SIZE", 3080192 : i32>, #dlti.dl_entry<"L1_SIZE", 4194304 : i32>, #dlti.dl_entry<"L0C_SIZE", 2097152 : i32>, #dlti.dl_entry<"UB_ALIGN_SIZE", 256 : i32>, #dlti.dl_entry<"L1_ALIGN_SIZE", 256 : i32>, #dlti.dl_entry<"L0C_ALIGN_SIZE", 4096 : i32>>>} {
  func.func private @copy_vf(%src: !ub, %dst: !ub) attributes {hivm.vector_function} {
    %c0 = arith.constant 0 : index
    %pad = arith.constant 0.0 : f32
    %x = vector.transfer_read %src[%c0], %pad : !ub, vector<64xf32>
    vector.transfer_write %x, %dst[%c0] : vector<64xf32>, !ub
    return
  }

  func.func private @declared(!ub {hivm.memory_effect = #hivm.memory_effect<read>}) attributes {hivm.vector_function}

  func.func private @init_vf(%dst: !ub, %src: !ub) attributes {hivm.vector_function} {
    %c0 = arith.constant 0 : index
    %zero = arith.constant 0.0 : f32
    memref.store %zero, %dst[%c0] : !ub
    %view = memref.subview %src[0] [4] [1] : !ub to memref<4xf32, strided<[1]>, #hivm.address_space<ub>>
    %x = memref.load %view[%c0] : memref<4xf32, strided<[1]>, #hivm.address_space<ub>>
    return
  }

  func.func @vf_operand_mapping(%src: !gm, %dst: !gm) attributes {hacc.entry, hacc.function_kind = #hacc.function_kind<DEVICE>, hivm.func_core_type = #hivm.func_core_type<AIV>} {
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c8 = arith.constant 8 : index
    scf.for %i = %c0 to %c8 step %c1 {
      %out = memref.alloc() : !ub
      %in = memref.alloc() : !ub
      %tmp = memref.alloc() : !ub
      hivm.hir.load ins(%src : !gm) outs(%in : !ub)
      func.call @copy_vf(%in, %out) : (!ub, !ub) -> ()
      func.call @copy_vf(%out, %in) : (!ub, !ub) -> ()
      func.call @init_vf(%tmp, %tmp) : (!ub, !ub) -> ()
      func.call @declared(%out) : (!ub) -> ()
      hivm.hir.store ins(%out : !ub) outs(%dst : !gm)
    }
    return
  }
}
