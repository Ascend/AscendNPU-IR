// RUN: bishengir-opt %s -auto-blockify-parallel-loop="enable-continuous-binding=true" -split-input-file -verify-diagnostics | FileCheck %s
// CHECK: "VECTOR_CORE_COUNT", [[Physical_num:[0-9]+]]
// CHECK: annotation.mark %[[Upper_bound:.*]] {logical_block_num}
// CHECK: %[[Block_idx_i64:.*]] = hivm.hir.get_block_idx
// CHECK: %[[Physical:.*]] = arith.constant [[Physical_num]] : i32
// CHECK: %[[One:.*]] = arith.constant 1 : i32
// CHECK: %[[Block_idx_i32:.*]] = arith.trunci %[[Block_idx_i64]]
// CHECK: %[[Chunk:.*]] = arith.ceildivsi %[[Upper_bound]], %[[Physical]] : i32
// CHECK: %[[Start:.*]] = arith.muli %[[Block_idx_i32]], %[[Chunk]] : i32
// CHECK: %[[REM:.*]] = arith.subi %[[Upper_bound]], %[[Start]] : i32
// CHECK: %[[SPAN:.*]] = arith.minsi %[[REM]], %[[Chunk]] : i32
// CHECK: %[[Loop_upper:.*]] = arith.addi %[[Start]], %[[SPAN]] : i32
// The step is the block size constant, so the pass must not emit a second
// constant of value one here: an extra one shifts the SSA names of every
// constant in the module and breaks the checks of other tests.
// CHECK-NOT: arith.constant 1 : i32
// The loop steps by one, so the step is the constant one captured above.
// CHECK: scf.for %{{.*}} = %[[Start]] to %[[Loop_upper]] step %[[One]] : i32
// CHECK: hivm.hir.store {{.*}} {autoblockify.dma}
// CHECK: autoblockify.subloop
module attributes {dlti.target_system_spec = #dlti.target_system_spec<"NPU" : #hacc.target_device_spec<#dlti.dl_entry<"AI_CORE_COUNT", 28 : i32>, #dlti.dl_entry<"CUBE_CORE_COUNT", 28 : i32>, #dlti.dl_entry<"VECTOR_CORE_COUNT", 56 : i32>, #dlti.dl_entry<"UB_SIZE", 1572864 : i32>, #dlti.dl_entry<"L1_SIZE", 4194304 : i32>, #dlti.dl_entry<"L0A_SIZE", 524288 : i32>, #dlti.dl_entry<"L0B_SIZE", 524288 : i32>, #dlti.dl_entry<"L0C_SIZE", 1048576 : i32>, #dlti.dl_entry<"UB_ALIGN_SIZE", 256 : i32>, #dlti.dl_entry<"L1_ALIGN_SIZE", 256 : i32>, #dlti.dl_entry<"L0C_ALIGN_SIZE", 4096 : i32>>>, hivm.module_core_type = #hivm.module_core_type<AIV>} {
  func.func @add_kernel(%arg0: i64 {hacc.arg_type = #hacc.arg_type<ffts_base_address>}, %arg1: memref<?xi8> {hacc.arg_type = #hacc.arg_type<workspace>}, %arg2: memref<?xf32> {tt.divisibility = 16 : i32}, %arg3: memref<?xf32> {tt.divisibility = 16 : i32}, %arg4: memref<?xf32> {tt.divisibility = 16 : i32}, %arg5: i32 {tt.divisibility = 16 : i32}, %arg6: i32, %arg7: i32, %arg8: i32) attributes {WorkspaceArgIdx = 0 : i64, func_dyn_memref_args = dense<[false, true, true, true, true, false, false, false, false]> : vector<9xi1>, hacc.entry, hacc.function_kind = #hacc.function_kind<DEVICE>, hivm.func_core_type = #hivm.func_core_type<AIV>} {
    %c1024 = arith.constant 1024 : index
    %c1024_i32 = arith.constant 1024 : i32
    %c0 = arith.constant 0 : index
    hivm.hir.set_mask_norm
    %0 = arith.muli %arg6, %arg7 : i32
    %1 = arith.muli %0, %arg8 : i32
    annotation.mark %1 {logical_block_num} : i32
    %2 = hivm.hir.get_block_idx -> i64
    %3 = arith.trunci %2 : i64 to i32
    %4 = arith.muli %arg8, %arg7 : i32
    %5 = arith.divsi %3, %4 : i32
    %6 = arith.remsi %5, %arg6 : i32
    %7 = arith.muli %6, %c1024_i32 : i32
    %8 = arith.index_cast %7 : i32 to index
    %reinterpret_cast = memref.reinterpret_cast %arg2 to offset: [%8], sizes: [1024], strides: [1] : memref<?xf32> to memref<1024xf32, strided<[1], offset: ?>>
    %alloc = memref.alloc() : memref<1024xf32>
    %9 = arith.addi %8, %c1024 : index
    %10 = arith.index_cast %arg5 : i32 to index
    %11 = arith.maxsi %8, %10 : index
    %12 = arith.minsi %9, %11 : index
    %13 = arith.subi %12, %8 : index
    %subview = memref.subview %reinterpret_cast[0] [%13] [1] : memref<1024xf32, strided<[1], offset: ?>> to memref<?xf32, strided<[1], offset: ?>>
    %subview_0 = memref.subview %alloc[0] [%13] [1] : memref<1024xf32> to memref<?xf32, strided<[1]>>
    hivm.hir.load ins(%subview : memref<?xf32, strided<[1], offset: ?>>) outs(%subview_0 : memref<?xf32, strided<[1]>>) left_padding_num = %c0 : index init_out_buffer = false
    %14 = bufferization.to_tensor %alloc restrict writable : memref<1024xf32>
    %reinterpret_cast_1 = memref.reinterpret_cast %arg3 to offset: [%8], sizes: [1024], strides: [1] : memref<?xf32> to memref<1024xf32, strided<[1], offset: ?>>
    %alloc_2 = memref.alloc() : memref<1024xf32>
    %subview_3 = memref.subview %reinterpret_cast_1[0] [%13] [1] : memref<1024xf32, strided<[1], offset: ?>> to memref<?xf32, strided<[1], offset: ?>>
    %subview_4 = memref.subview %alloc_2[0] [%13] [1] : memref<1024xf32> to memref<?xf32, strided<[1]>>
    hivm.hir.load ins(%subview_3 : memref<?xf32, strided<[1], offset: ?>>) outs(%subview_4 : memref<?xf32, strided<[1]>>) left_padding_num = %c0 : index init_out_buffer = false
    %15 = bufferization.to_tensor %alloc_2 restrict writable : memref<1024xf32>
    %16 = tensor.empty() : tensor<1024xf32>
    %17 = hivm.hir.vadd ins(%14, %15 : tensor<1024xf32>, tensor<1024xf32>) outs(%16 : tensor<1024xf32>) -> tensor<1024xf32>
    %reinterpret_cast_5 = memref.reinterpret_cast %arg4 to offset: [%8], sizes: [1024], strides: [1] : memref<?xf32> to memref<1024xf32, strided<[1], offset: ?>>
    %extracted_slice = tensor.extract_slice %17[0] [%13] [1] : tensor<1024xf32> to tensor<?xf32>
    %subview_6 = memref.subview %reinterpret_cast_5[0] [%13] [1] : memref<1024xf32, strided<[1], offset: ?>> to memref<?xf32, strided<[1], offset: ?>>
    hivm.hir.store ins(%extracted_slice : tensor<?xf32>) outs(%subview_6 : memref<?xf32, strided<[1], offset: ?>>)
    return
  }
}
// -----

// Regression: this kernel was AIV before hivm.core_ratio forced it to MIX,
// and it must keep stepping by the Vector count.
// CHECK-LABEL: func.func @blockify_ratio_0_1(
// CHECK:         %[[PHYS:.*]] = arith.constant 56 : i32
// CHECK:         %[[ONE:.*]] = arith.constant 1 : i32
// CHECK:         %[[CHUNK:.*]] = arith.ceildivsi %{{.*}}, %[[PHYS]] : i32
// CHECK:         %[[START:.*]] = arith.muli %{{.*}}, %[[CHUNK]] : i32
// CHECK: %[[REM:.*]] = arith.subi %{{.*}}, %[[START]] : i32
// CHECK: %[[SPAN:.*]] = arith.minsi %[[REM]], %[[CHUNK]] : i32
// CHECK: %[[UPPER:.*]] = arith.addi %[[START]], %[[SPAN]] : i32
// CHECK:         scf.for %{{.*}} = %[[START]] to %[[UPPER]] step %[[ONE]] : i32
module attributes {dlti.target_system_spec = #dlti.target_system_spec<"NPU" : #hacc.target_device_spec<#dlti.dl_entry<"AI_CORE_COUNT", 28 : i32>, #dlti.dl_entry<"CUBE_CORE_COUNT", 28 : i32>, #dlti.dl_entry<"VECTOR_CORE_COUNT", 56 : i32>, #dlti.dl_entry<"UB_SIZE", 1572864 : i32>, #dlti.dl_entry<"L1_SIZE", 4194304 : i32>, #dlti.dl_entry<"L0A_SIZE", 524288 : i32>, #dlti.dl_entry<"L0B_SIZE", 524288 : i32>, #dlti.dl_entry<"L0C_SIZE", 1048576 : i32>, #dlti.dl_entry<"UB_ALIGN_SIZE", 256 : i32>, #dlti.dl_entry<"L1_ALIGN_SIZE", 256 : i32>, #dlti.dl_entry<"L0C_ALIGN_SIZE", 4096 : i32>>>, hivm.module_core_type = #hivm.module_core_type<MIX>} {
  func.func @blockify_ratio_0_1(%n: i32) attributes {hacc.entry, hacc.function_kind = #hacc.function_kind<DEVICE>, hivm.core_ratio = #hivm.core_ratio<0, 1>, hivm.func_core_type = #hivm.func_core_type<MIX>} {
    annotation.mark %n {logical_block_num} : i32
    %0 = hivm.hir.get_block_idx -> i64
    return
  }
}

// -----

// Cube-only blocks.
// CHECK-LABEL: func.func @blockify_ratio_1_0(
// CHECK:         %[[PHYS:.*]] = arith.constant 28 : i32
// CHECK:         %[[ONE:.*]] = arith.constant 1 : i32
// CHECK:         %[[CHUNK:.*]] = arith.ceildivsi %{{.*}}, %[[PHYS]] : i32
// CHECK:         %[[START:.*]] = arith.muli %{{.*}}, %[[CHUNK]] : i32
// CHECK: %[[REM:.*]] = arith.subi %{{.*}}, %[[START]] : i32
// CHECK: %[[SPAN:.*]] = arith.minsi %[[REM]], %[[CHUNK]] : i32
// CHECK: %[[UPPER:.*]] = arith.addi %[[START]], %[[SPAN]] : i32
// CHECK:         scf.for %{{.*}} = %[[START]] to %[[UPPER]] step %[[ONE]] : i32
module attributes {dlti.target_system_spec = #dlti.target_system_spec<"NPU" : #hacc.target_device_spec<#dlti.dl_entry<"AI_CORE_COUNT", 28 : i32>, #dlti.dl_entry<"CUBE_CORE_COUNT", 28 : i32>, #dlti.dl_entry<"VECTOR_CORE_COUNT", 56 : i32>, #dlti.dl_entry<"UB_SIZE", 1572864 : i32>, #dlti.dl_entry<"L1_SIZE", 4194304 : i32>, #dlti.dl_entry<"L0A_SIZE", 524288 : i32>, #dlti.dl_entry<"L0B_SIZE", 524288 : i32>, #dlti.dl_entry<"L0C_SIZE", 1048576 : i32>, #dlti.dl_entry<"UB_ALIGN_SIZE", 256 : i32>, #dlti.dl_entry<"L1_ALIGN_SIZE", 256 : i32>, #dlti.dl_entry<"L0C_ALIGN_SIZE", 4096 : i32>>>, hivm.module_core_type = #hivm.module_core_type<MIX>} {
  func.func @blockify_ratio_1_0(%n: i32) attributes {hacc.entry, hacc.function_kind = #hacc.function_kind<DEVICE>, hivm.core_ratio = #hivm.core_ratio<1, 0>, hivm.func_core_type = #hivm.func_core_type<MIX>} {
    annotation.mark %n {logical_block_num} : i32
    %0 = hivm.hir.get_block_idx -> i64
    return
  }
}

// -----

// One Vector core per block, but blocks are still Cube-counted.
// CHECK-LABEL: func.func @blockify_ratio_1_1(
// CHECK:         %[[PHYS:.*]] = arith.constant 28 : i32
// CHECK:         %[[ONE:.*]] = arith.constant 1 : i32
// CHECK:         %[[CHUNK:.*]] = arith.ceildivsi %{{.*}}, %[[PHYS]] : i32
// CHECK:         %[[START:.*]] = arith.muli %{{.*}}, %[[CHUNK]] : i32
// CHECK: %[[REM:.*]] = arith.subi %{{.*}}, %[[START]] : i32
// CHECK: %[[SPAN:.*]] = arith.minsi %[[REM]], %[[CHUNK]] : i32
// CHECK: %[[UPPER:.*]] = arith.addi %[[START]], %[[SPAN]] : i32
// CHECK:         scf.for %{{.*}} = %[[START]] to %[[UPPER]] step %[[ONE]] : i32
module attributes {dlti.target_system_spec = #dlti.target_system_spec<"NPU" : #hacc.target_device_spec<#dlti.dl_entry<"AI_CORE_COUNT", 28 : i32>, #dlti.dl_entry<"CUBE_CORE_COUNT", 28 : i32>, #dlti.dl_entry<"VECTOR_CORE_COUNT", 56 : i32>, #dlti.dl_entry<"UB_SIZE", 1572864 : i32>, #dlti.dl_entry<"L1_SIZE", 4194304 : i32>, #dlti.dl_entry<"L0A_SIZE", 524288 : i32>, #dlti.dl_entry<"L0B_SIZE", 524288 : i32>, #dlti.dl_entry<"L0C_SIZE", 1048576 : i32>, #dlti.dl_entry<"UB_ALIGN_SIZE", 256 : i32>, #dlti.dl_entry<"L1_ALIGN_SIZE", 256 : i32>, #dlti.dl_entry<"L0C_ALIGN_SIZE", 4096 : i32>>>, hivm.module_core_type = #hivm.module_core_type<MIX>} {
  func.func @blockify_ratio_1_1(%n: i32) attributes {hacc.entry, hacc.function_kind = #hacc.function_kind<DEVICE>, hivm.core_ratio = #hivm.core_ratio<1, 1>, hivm.func_core_type = #hivm.func_core_type<MIX>} {
    annotation.mark %n {logical_block_num} : i32
    %0 = hivm.hir.get_block_idx -> i64
    return
  }
}

// -----

// Two Vector cores per block, addressed by sub-block index.
// CHECK-LABEL: func.func @blockify_ratio_1_2(
// CHECK:         %[[PHYS:.*]] = arith.constant 28 : i32
// CHECK:         %[[ONE:.*]] = arith.constant 1 : i32
// CHECK:         %[[CHUNK:.*]] = arith.ceildivsi %{{.*}}, %[[PHYS]] : i32
// CHECK:         %[[START:.*]] = arith.muli %{{.*}}, %[[CHUNK]] : i32
// CHECK: %[[REM:.*]] = arith.subi %{{.*}}, %[[START]] : i32
// CHECK: %[[SPAN:.*]] = arith.minsi %[[REM]], %[[CHUNK]] : i32
// CHECK: %[[UPPER:.*]] = arith.addi %[[START]], %[[SPAN]] : i32
// CHECK:         scf.for %{{.*}} = %[[START]] to %[[UPPER]] step %[[ONE]] : i32
module attributes {dlti.target_system_spec = #dlti.target_system_spec<"NPU" : #hacc.target_device_spec<#dlti.dl_entry<"AI_CORE_COUNT", 28 : i32>, #dlti.dl_entry<"CUBE_CORE_COUNT", 28 : i32>, #dlti.dl_entry<"VECTOR_CORE_COUNT", 56 : i32>, #dlti.dl_entry<"UB_SIZE", 1572864 : i32>, #dlti.dl_entry<"L1_SIZE", 4194304 : i32>, #dlti.dl_entry<"L0A_SIZE", 524288 : i32>, #dlti.dl_entry<"L0B_SIZE", 524288 : i32>, #dlti.dl_entry<"L0C_SIZE", 1048576 : i32>, #dlti.dl_entry<"UB_ALIGN_SIZE", 256 : i32>, #dlti.dl_entry<"L1_ALIGN_SIZE", 256 : i32>, #dlti.dl_entry<"L0C_ALIGN_SIZE", 4096 : i32>>>, hivm.module_core_type = #hivm.module_core_type<MIX>} {
  func.func @blockify_ratio_1_2(%n: i32) attributes {hacc.entry, hacc.function_kind = #hacc.function_kind<DEVICE>, hivm.core_ratio = #hivm.core_ratio<1, 2>, hivm.func_core_type = #hivm.func_core_type<MIX>} {
    annotation.mark %n {logical_block_num} : i32
    %0 = hivm.hir.get_block_idx -> i64
    return
  }
}

// -----

// A MIX func with no ratio keeps the historical 1:2 default, so nothing changes
// for kernels predating this attribute.
// CHECK-LABEL: func.func @blockify_mix_no_ratio(
// CHECK:         %[[PHYS:.*]] = arith.constant 28 : i32
// CHECK:         %[[ONE:.*]] = arith.constant 1 : i32
// CHECK:         %[[CHUNK:.*]] = arith.ceildivsi %{{.*}}, %[[PHYS]] : i32
// CHECK:         %[[START:.*]] = arith.muli %{{.*}}, %[[CHUNK]] : i32
// CHECK: %[[REM:.*]] = arith.subi %{{.*}}, %[[START]] : i32
// CHECK: %[[SPAN:.*]] = arith.minsi %[[REM]], %[[CHUNK]] : i32
// CHECK: %[[UPPER:.*]] = arith.addi %[[START]], %[[SPAN]] : i32
// CHECK:         scf.for %{{.*}} = %[[START]] to %[[UPPER]] step %[[ONE]] : i32
module attributes {dlti.target_system_spec = #dlti.target_system_spec<"NPU" : #hacc.target_device_spec<#dlti.dl_entry<"AI_CORE_COUNT", 28 : i32>, #dlti.dl_entry<"CUBE_CORE_COUNT", 28 : i32>, #dlti.dl_entry<"VECTOR_CORE_COUNT", 56 : i32>, #dlti.dl_entry<"UB_SIZE", 1572864 : i32>, #dlti.dl_entry<"L1_SIZE", 4194304 : i32>, #dlti.dl_entry<"L0A_SIZE", 524288 : i32>, #dlti.dl_entry<"L0B_SIZE", 524288 : i32>, #dlti.dl_entry<"L0C_SIZE", 1048576 : i32>, #dlti.dl_entry<"UB_ALIGN_SIZE", 256 : i32>, #dlti.dl_entry<"L1_ALIGN_SIZE", 256 : i32>, #dlti.dl_entry<"L0C_ALIGN_SIZE", 4096 : i32>>>, hivm.module_core_type = #hivm.module_core_type<MIX>} {
  func.func @blockify_mix_no_ratio(%n: i32) attributes {hacc.entry, hacc.function_kind = #hacc.function_kind<DEVICE>, hivm.func_core_type = #hivm.func_core_type<MIX>} {
    annotation.mark %n {logical_block_num} : i32
    %0 = hivm.hir.get_block_idx -> i64
    return
  }
}

// -----

// Only non-atomic stores and fixpipes at a block-indexed offset are marked.
// CHECK-LABEL: func.func @mark_blockify_dmas(
// CHECK:         %[[ONE:.*]] = arith.constant 1 : i32
// CHECK:         scf.for %{{.*}} = %{{.*}} to %{{.*}} step %[[ONE]] : i32
// CHECK:         hivm.hir.store ins({{[^{]*}}) {autoblockify.dma}
// CHECK:         hivm.hir.store ins({{[^{]*}}){{$}}
// CHECK:         hivm.hir.store ins({{[^{]*}}) atomic = <add>
// CHECK:         hivm.hir.set_atomic kind = <add>
// CHECK-NEXT:    hivm.hir.store ins({{[^{]*}}){{$}}
// CHECK-NEXT:    hivm.hir.set_atomic kind = <none>
// CHECK:         hivm.hir.fixpipe {autoblockify.dma, {{.*}}}
// CHECK:         hivm.hir.set_atomic kind = <add>
// CHECK-NEXT:    hivm.hir.fixpipe {dma_mode
// CHECK-NEXT:    hivm.hir.set_atomic kind = <none>
// CHECK:         hivm.hir.store ins({{[^{]*}}){{$}}
// CHECK:         autoblockify.subloop
module attributes {dlti.target_system_spec = #dlti.target_system_spec<"NPU" : #hacc.target_device_spec<#dlti.dl_entry<"AI_CORE_COUNT", 28 : i32>, #dlti.dl_entry<"CUBE_CORE_COUNT", 28 : i32>, #dlti.dl_entry<"VECTOR_CORE_COUNT", 56 : i32>, #dlti.dl_entry<"UB_SIZE", 1572864 : i32>, #dlti.dl_entry<"L1_SIZE", 4194304 : i32>, #dlti.dl_entry<"L0A_SIZE", 524288 : i32>, #dlti.dl_entry<"L0B_SIZE", 524288 : i32>, #dlti.dl_entry<"L0C_SIZE", 1048576 : i32>, #dlti.dl_entry<"UB_ALIGN_SIZE", 256 : i32>, #dlti.dl_entry<"L1_ALIGN_SIZE", 256 : i32>, #dlti.dl_entry<"L0C_ALIGN_SIZE", 4096 : i32>>>, hivm.module_core_type = #hivm.module_core_type<AIC>} {
  func.func @mark_blockify_dmas(%arg0: memref<?xf32>, %arg1: memref<?xf32>, %arg2: memref<?xf32>, %arg3: memref<?xf32>, %arg4: memref<?xf32>, %arg5: memref<?xf32>, %n: i32) attributes {hacc.entry, hacc.function_kind = #hacc.function_kind<DEVICE>, hivm.func_core_type = #hivm.func_core_type<AIC>} {
    %c0 = arith.constant 0 : index
    %c256_i32 = arith.constant 256 : i32
    annotation.mark %n {logical_block_num} : i32
    %0 = hivm.hir.get_block_idx -> i64
    %1 = arith.trunci %0 : i64 to i32
    %2 = arith.muli %1, %c256_i32 : i32
    %3 = arith.index_cast %2 : i32 to index
    %src = tensor.empty() : tensor<256xf32>
    %acc = tensor.empty() : tensor<16x16xf32>
    // Block-indexed store.
    %indexed = memref.reinterpret_cast %arg0 to offset: [%3], sizes: [256], strides: [1] : memref<?xf32> to memref<256xf32, strided<[1], offset: ?>>
    hivm.hir.store ins(%src : tensor<256xf32>) outs(%indexed : memref<256xf32, strided<[1], offset: ?>>)
    // Every block stores to the same GM.
    %fixed = memref.reinterpret_cast %arg1 to offset: [%c0], sizes: [256], strides: [1] : memref<?xf32> to memref<256xf32, strided<[1], offset: ?>>
    hivm.hir.store ins(%src : tensor<256xf32>) outs(%fixed : memref<256xf32, strided<[1], offset: ?>>)
    // Atomic store.
    %atomic = memref.reinterpret_cast %arg2 to offset: [%3], sizes: [256], strides: [1] : memref<?xf32> to memref<256xf32, strided<[1], offset: ?>>
    hivm.hir.store ins(%src : tensor<256xf32>) outs(%atomic : memref<256xf32, strided<[1], offset: ?>>) atomic = <add>
    // Plain store in atomic mode.
    %mode = memref.reinterpret_cast %arg3 to offset: [%3], sizes: [256], strides: [1] : memref<?xf32> to memref<256xf32, strided<[1], offset: ?>>
    hivm.hir.set_atomic kind = <add>[type = f32]
    hivm.hir.store ins(%src : tensor<256xf32>) outs(%mode : memref<256xf32, strided<[1], offset: ?>>)
    hivm.hir.set_atomic kind = <none>[type = f32]
    // Block-indexed fixpipe.
    %fix = memref.reinterpret_cast %arg4 to offset: [%3], sizes: [16, 16], strides: [16, 1] : memref<?xf32> to memref<16x16xf32, strided<[16, 1], offset: ?>>
    hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>} ins(%acc : tensor<16x16xf32>) outs(%fix : memref<16x16xf32, strided<[16, 1], offset: ?>>)
    // Fixpipe in atomic mode.
    %fix_atomic = memref.reinterpret_cast %arg5 to offset: [%3], sizes: [16, 16], strides: [16, 1] : memref<?xf32> to memref<16x16xf32, strided<[16, 1], offset: ?>>
    hivm.hir.set_atomic kind = <add>[type = f32]
    hivm.hir.fixpipe {dma_mode = #hivm.dma_mode<nz2nd>} ins(%acc : tensor<16x16xf32>) outs(%fix_atomic : memref<16x16xf32, strided<[16, 1], offset: ?>>)
    hivm.hir.set_atomic kind = <none>[type = f32]
    // Block-indexed view of a buffer that is not a kernel argument.
    %alloc = memref.alloc() : memref<4096xf32>
    %local = memref.subview %alloc[%3] [256] [1] : memref<4096xf32> to memref<256xf32, strided<[1], offset: ?>>
    hivm.hir.store ins(%src : tensor<256xf32>) outs(%local : memref<256xf32, strided<[1], offset: ?>>)
    return
  }
}

// -----

// A grouped block (auto_blockify_size > 1) first reduces the logical block
// count to block groups; the contiguous range is then derived from the group
// count, so each core still owns one contiguous run of groups.
// CHECK-LABEL: func.func @blockify_group_size(
// CHECK:         annotation.mark %[[N:.*]] {logical_block_num}
// CHECK:         %[[PHYS:.*]] = arith.constant 56 : i32
// CHECK:         %[[GROUP:.*]] = arith.constant 4 : i32
// CHECK:         %[[GROUPS:.*]] = arith.ceildivsi %[[N]], %[[GROUP]] : i32
// CHECK:         %[[IDX:.*]] = arith.trunci %{{.*}} : i64 to i32
// CHECK:         %[[CHUNK:.*]] = arith.ceildivsi %[[GROUPS]], %[[PHYS]] : i32
// CHECK:         %[[START:.*]] = arith.muli %[[IDX]], %[[CHUNK]] : i32
// CHECK: %[[REM:.*]] = arith.subi %[[GROUPS]], %[[START]] : i32
// CHECK: %[[SPAN:.*]] = arith.minsi %[[REM]], %[[CHUNK]] : i32
// CHECK: %[[UPPER:.*]] = arith.addi %[[START]], %[[SPAN]] : i32
// CHECK:         %[[ONE:.*]] = arith.constant 1 : i32
// CHECK:         scf.for %{{.*}} = %[[START]] to %[[UPPER]] step %[[ONE]] : i32
module attributes {dlti.target_system_spec = #dlti.target_system_spec<"NPU" : #hacc.target_device_spec<#dlti.dl_entry<"AI_CORE_COUNT", 28 : i32>, #dlti.dl_entry<"CUBE_CORE_COUNT", 28 : i32>, #dlti.dl_entry<"VECTOR_CORE_COUNT", 56 : i32>, #dlti.dl_entry<"UB_SIZE", 1572864 : i32>, #dlti.dl_entry<"L1_SIZE", 4194304 : i32>, #dlti.dl_entry<"L0A_SIZE", 524288 : i32>, #dlti.dl_entry<"L0B_SIZE", 524288 : i32>, #dlti.dl_entry<"L0C_SIZE", 1048576 : i32>, #dlti.dl_entry<"UB_ALIGN_SIZE", 256 : i32>, #dlti.dl_entry<"L1_ALIGN_SIZE", 256 : i32>, #dlti.dl_entry<"L0C_ALIGN_SIZE", 4096 : i32>>>, hivm.module_core_type = #hivm.module_core_type<AIV>} {
  func.func @blockify_group_size(%n: i32) attributes {hacc.entry, hacc.function_kind = #hacc.function_kind<DEVICE>, hivm.func_core_type = #hivm.func_core_type<AIV>, auto_blockify_size = 4 : i32} {
    annotation.mark %n {logical_block_num} : i32
    %0 = hivm.hir.get_block_idx -> i64
    return
  }
}

// -----

// Fewer logical blocks than physical cores: the pass still emits the same
// clamped range, and cores whose start is past the logical block count run an
// empty loop.
// CHECK-LABEL: func.func @blockify_small_logical(
// CHECK:         %[[C16:.*]] = arith.constant 16 : i32
// CHECK:         annotation.mark %[[N:.*]] {logical_block_num}
// CHECK:         %[[PHYS:.*]] = arith.constant 56 : i32
// CHECK:         %[[ONE:.*]] = arith.constant 1 : i32
// CHECK:         %[[CHUNK:.*]] = arith.ceildivsi %[[N]], %[[PHYS]] : i32
// CHECK:         %[[START:.*]] = arith.muli %{{.*}}, %[[CHUNK]] : i32
// CHECK: %[[REM:.*]] = arith.subi %[[N]], %[[START]] : i32
// CHECK: %[[SPAN:.*]] = arith.minsi %[[REM]], %[[CHUNK]] : i32
// CHECK: %[[UPPER:.*]] = arith.addi %[[START]], %[[SPAN]] : i32
// CHECK:         scf.for %{{.*}} = %[[START]] to %[[UPPER]] step %[[ONE]] : i32
module attributes {dlti.target_system_spec = #dlti.target_system_spec<"NPU" : #hacc.target_device_spec<#dlti.dl_entry<"AI_CORE_COUNT", 28 : i32>, #dlti.dl_entry<"CUBE_CORE_COUNT", 28 : i32>, #dlti.dl_entry<"VECTOR_CORE_COUNT", 56 : i32>, #dlti.dl_entry<"UB_SIZE", 1572864 : i32>, #dlti.dl_entry<"L1_SIZE", 4194304 : i32>, #dlti.dl_entry<"L0A_SIZE", 524288 : i32>, #dlti.dl_entry<"L0B_SIZE", 524288 : i32>, #dlti.dl_entry<"L0C_SIZE", 1048576 : i32>, #dlti.dl_entry<"UB_ALIGN_SIZE", 256 : i32>, #dlti.dl_entry<"L1_ALIGN_SIZE", 256 : i32>, #dlti.dl_entry<"L0C_ALIGN_SIZE", 4096 : i32>>>, hivm.module_core_type = #hivm.module_core_type<AIV>} {
  func.func @blockify_small_logical() attributes {hacc.entry, hacc.function_kind = #hacc.function_kind<DEVICE>, hivm.func_core_type = #hivm.func_core_type<AIV>} {
    %c16_i32 = arith.constant 16 : i32
    annotation.mark %c16_i32 {logical_block_num} : i32
    %0 = hivm.hir.get_block_idx -> i64
    return
  }
}

// -----

// Kernels without a block index do not need a blockify loop and stay unchanged.
// CHECK-LABEL: func.func @blockify_no_block_idx(
// CHECK-NOT:     scf.for
// CHECK:         return
module attributes {dlti.target_system_spec = #dlti.target_system_spec<"NPU" : #hacc.target_device_spec<#dlti.dl_entry<"AI_CORE_COUNT", 28 : i32>, #dlti.dl_entry<"CUBE_CORE_COUNT", 28 : i32>, #dlti.dl_entry<"VECTOR_CORE_COUNT", 56 : i32>, #dlti.dl_entry<"UB_SIZE", 1572864 : i32>, #dlti.dl_entry<"L1_SIZE", 4194304 : i32>, #dlti.dl_entry<"L0A_SIZE", 524288 : i32>, #dlti.dl_entry<"L0B_SIZE", 524288 : i32>, #dlti.dl_entry<"L0C_SIZE", 1048576 : i32>, #dlti.dl_entry<"UB_ALIGN_SIZE", 256 : i32>, #dlti.dl_entry<"L1_ALIGN_SIZE", 256 : i32>, #dlti.dl_entry<"L0C_ALIGN_SIZE", 4096 : i32>>>, hivm.module_core_type = #hivm.module_core_type<AIV>} {
  func.func @blockify_no_block_idx(%n: i32) attributes {hacc.entry, hacc.function_kind = #hacc.function_kind<DEVICE>, hivm.func_core_type = #hivm.func_core_type<AIV>} {
    annotation.mark %n {logical_block_num} : i32
    return
  }
}

// -----
// Zero logical blocks produce an empty loop on every physical core.
// CHECK-LABEL: func.func @blockify_zero_logical(
// CHECK:         %[[ZERO:.*]] = arith.constant 0 : i32
// CHECK:         annotation.mark %[[ZERO]] {logical_block_num}
// CHECK:         %[[PHYS:.*]] = arith.constant 56 : i32
// CHECK:         %[[ONE:.*]] = arith.constant 1 : i32
// CHECK:         %[[CHUNK:.*]] = arith.ceildivsi %[[ZERO]], %[[PHYS]] : i32
// CHECK:         %[[START:.*]] = arith.muli %{{.*}}, %[[CHUNK]] : i32
// CHECK:         %[[REM:.*]] = arith.subi %[[ZERO]], %[[START]] : i32
// CHECK:         %[[SPAN:.*]] = arith.minsi %[[REM]], %[[CHUNK]] : i32
// CHECK:         %[[END:.*]] = arith.addi %[[START]], %[[SPAN]] : i32
// CHECK:         scf.for %{{.*}} = %[[START]] to %[[END]] step %[[ONE]] : i32
module attributes {dlti.target_system_spec = #dlti.target_system_spec<"NPU" : #hacc.target_device_spec<#dlti.dl_entry<"AI_CORE_COUNT", 28 : i32>, #dlti.dl_entry<"CUBE_CORE_COUNT", 28 : i32>, #dlti.dl_entry<"VECTOR_CORE_COUNT", 56 : i32>, #dlti.dl_entry<"UB_SIZE", 1572864 : i32>, #dlti.dl_entry<"L1_SIZE", 4194304 : i32>, #dlti.dl_entry<"L0A_SIZE", 524288 : i32>, #dlti.dl_entry<"L0B_SIZE", 524288 : i32>, #dlti.dl_entry<"L0C_SIZE", 1048576 : i32>, #dlti.dl_entry<"UB_ALIGN_SIZE", 256 : i32>, #dlti.dl_entry<"L1_ALIGN_SIZE", 256 : i32>, #dlti.dl_entry<"L0C_ALIGN_SIZE", 4096 : i32>>>, hivm.module_core_type = #hivm.module_core_type<AIV>} {
  func.func @blockify_zero_logical() attributes {hacc.entry, hacc.function_kind = #hacc.function_kind<DEVICE>, hivm.func_core_type = #hivm.func_core_type<AIV>} {
    %c0_i32 = arith.constant 0 : i32
    annotation.mark %c0_i32 {logical_block_num} : i32
    %0 = hivm.hir.get_block_idx -> i64
    return
  }
}

// -----
// Near INT_MAX, start + chunk would overflow i32 for the last physical cores.
// Clamp the run length before adding it to the lower bound.
// CHECK-LABEL: func.func @blockify_int_max_bound(
// CHECK:         %[[N:.*]] = arith.constant 2147483647 : i32
// CHECK:         annotation.mark %[[N]] {logical_block_num}
// CHECK:         %[[PHYS:.*]] = arith.constant 56 : i32
// CHECK:         %[[ONE:.*]] = arith.constant 1 : i32
// CHECK:         %[[CHUNK:.*]] = arith.ceildivsi %[[N]], %[[PHYS]] : i32
// CHECK:         %[[START:.*]] = arith.muli %{{.*}}, %[[CHUNK]] : i32
// CHECK:         %[[REM:.*]] = arith.subi %[[N]], %[[START]] : i32
// CHECK:         %[[SPAN:.*]] = arith.minsi %[[REM]], %[[CHUNK]] : i32
// CHECK:         %[[END:.*]] = arith.addi %[[START]], %[[SPAN]] : i32
// CHECK:         scf.for %{{.*}} = %[[START]] to %[[END]] step %[[ONE]] : i32
module attributes {dlti.target_system_spec = #dlti.target_system_spec<"NPU" : #hacc.target_device_spec<#dlti.dl_entry<"AI_CORE_COUNT", 28 : i32>, #dlti.dl_entry<"CUBE_CORE_COUNT", 28 : i32>, #dlti.dl_entry<"VECTOR_CORE_COUNT", 56 : i32>, #dlti.dl_entry<"UB_SIZE", 1572864 : i32>, #dlti.dl_entry<"L1_SIZE", 4194304 : i32>, #dlti.dl_entry<"L0A_SIZE", 524288 : i32>, #dlti.dl_entry<"L0B_SIZE", 524288 : i32>, #dlti.dl_entry<"L0C_SIZE", 1048576 : i32>, #dlti.dl_entry<"UB_ALIGN_SIZE", 256 : i32>, #dlti.dl_entry<"L1_ALIGN_SIZE", 256 : i32>, #dlti.dl_entry<"L0C_ALIGN_SIZE", 4096 : i32>>>, hivm.module_core_type = #hivm.module_core_type<AIV>} {
  func.func @blockify_int_max_bound() attributes {hacc.entry, hacc.function_kind = #hacc.function_kind<DEVICE>, hivm.func_core_type = #hivm.func_core_type<AIV>} {
    %c2147483647 = arith.constant 2147483647 : i32
    annotation.mark %c2147483647 {logical_block_num} : i32
    %0 = hivm.hir.get_block_idx -> i64
    return
  }
}

// -----
// A sync-block critical section still needs a loop after canonicalization
// erases get_block_idx; opt-in binding keeps the loop contiguous.
// CHECK-LABEL: func.func @blockify_lock_without_program_id_contiguous(
// CHECK:         %[[IDX:.*]] = hivm.hir.get_block_idx
// CHECK:         %[[PHYS:.*]] = arith.constant 56 : i32
// CHECK:         %[[ONE:.*]] = arith.constant 1 : i32
// CHECK:         %[[CHUNK:.*]] = arith.ceildivsi
// CHECK:         %[[START:.*]] = arith.muli
// CHECK:         %[[REM:.*]] = arith.subi
// CHECK:         %[[SPAN:.*]] = arith.minsi
// CHECK:         %[[END:.*]] = arith.addi
// CHECK:         scf.for %{{.*}} = %[[START]] to %[[END]] step %[[ONE]] : i32
// CHECK:           hivm.hir.sync_block_lock
module attributes {dlti.target_system_spec = #dlti.target_system_spec<"NPU" : #hacc.target_device_spec<#dlti.dl_entry<"AI_CORE_COUNT", 28 : i32>, #dlti.dl_entry<"CUBE_CORE_COUNT", 28 : i32>, #dlti.dl_entry<"VECTOR_CORE_COUNT", 56 : i32>, #dlti.dl_entry<"UB_SIZE", 1572864 : i32>, #dlti.dl_entry<"L1_SIZE", 4194304 : i32>, #dlti.dl_entry<"L0A_SIZE", 524288 : i32>, #dlti.dl_entry<"L0B_SIZE", 524288 : i32>, #dlti.dl_entry<"L0C_SIZE", 1048576 : i32>, #dlti.dl_entry<"UB_ALIGN_SIZE", 256 : i32>, #dlti.dl_entry<"L1_ALIGN_SIZE", 256 : i32>, #dlti.dl_entry<"L0C_ALIGN_SIZE", 4096 : i32>>>, hivm.module_core_type = #hivm.module_core_type<AIV>} {
  func.func @blockify_lock_without_program_id_contiguous(%n: i32, %lock: memref<1xi64>) attributes {hacc.entry, hacc.function_kind = #hacc.function_kind<DEVICE>, hivm.func_core_type = #hivm.func_core_type<AIV>} {
    annotation.mark %n {logical_block_num} : i32
    hivm.hir.sync_block_lock {ordering = #hivm.ordering<unordered>} lock_var(%lock : memref<1xi64>)
    hivm.hir.sync_block_unlock {ordering = #hivm.ordering<unordered>} lock_var(%lock : memref<1xi64>)
    return
  }
}

// -----
// A hardware atomic store also gets the opt-in contiguous loop.
// CHECK-LABEL: func.func @blockify_atomic_without_program_id_contiguous(
// CHECK:         %[[IDX:.*]] = hivm.hir.get_block_idx
// CHECK:         %[[PHYS:.*]] = arith.constant 56 : i32
// CHECK:         %[[ONE:.*]] = arith.constant 1 : i32
// CHECK:         %[[CHUNK:.*]] = arith.ceildivsi
// CHECK:         %[[START:.*]] = arith.muli
// CHECK:         %[[REM:.*]] = arith.subi
// CHECK:         %[[SPAN:.*]] = arith.minsi
// CHECK:         %[[END:.*]] = arith.addi
// CHECK:         scf.for %{{.*}} = %[[START]] to %[[END]] step %[[ONE]] : i32
// CHECK:           hivm.hir.store {{.*}} atomic = <add>
module attributes {dlti.target_system_spec = #dlti.target_system_spec<"NPU" : #hacc.target_device_spec<#dlti.dl_entry<"AI_CORE_COUNT", 28 : i32>, #dlti.dl_entry<"CUBE_CORE_COUNT", 28 : i32>, #dlti.dl_entry<"VECTOR_CORE_COUNT", 56 : i32>, #dlti.dl_entry<"UB_SIZE", 1572864 : i32>, #dlti.dl_entry<"L1_SIZE", 4194304 : i32>, #dlti.dl_entry<"L0A_SIZE", 524288 : i32>, #dlti.dl_entry<"L0B_SIZE", 524288 : i32>, #dlti.dl_entry<"L0C_SIZE", 1048576 : i32>, #dlti.dl_entry<"UB_ALIGN_SIZE", 256 : i32>, #dlti.dl_entry<"L1_ALIGN_SIZE", 256 : i32>, #dlti.dl_entry<"L0C_ALIGN_SIZE", 4096 : i32>>>, hivm.module_core_type = #hivm.module_core_type<AIV>} {
  func.func @blockify_atomic_without_program_id_contiguous(%n: i32, %src: memref<1xi32>, %dst: memref<1xi32>) attributes {hacc.entry, hacc.function_kind = #hacc.function_kind<DEVICE>, hivm.func_core_type = #hivm.func_core_type<AIV>} {
    annotation.mark %n {logical_block_num} : i32
    hivm.hir.store ins(%src : memref<1xi32>) outs(%dst : memref<1xi32>) atomic = <add>
    return
  }
}
