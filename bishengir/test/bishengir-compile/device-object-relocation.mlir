// REQUIRES: enable-lir-compile, enable_triton_ir_compiless
// RUN: rm -rf %t && split-file %s %t
// RUN: %bisheng_llvm_link %t/empty.ll -o %t/empty.bc
// RUN: bishengir-compile %t/helper.mlir --target=Ascend950PR_9579 \
// RUN:   --enable-hfusion-compile=true --enable-triton-kernel-compile=true \
// RUN:   --disable-ffts --link-aicore-bitcode=%t/empty.bc \
// RUN:   --enable-bin-relocation=false -o %t/helper.o
// RUN: llvm-readelf -h %t/helper.o | FileCheck %s --check-prefix=RELOC
// RUN: llvm-nm --defined-only %t/helper.o | FileCheck %s --check-prefix=DEFINED
// RUN: bishengir-compile %t/caller.mlir --target=Ascend950PR_9579 \
// RUN:   --enable-hfusion-compile=true --enable-triton-kernel-compile=true \
// RUN:   --disable-ffts --link-aicore-bitcode=%t/empty.bc \
// RUN:   --enable-bin-relocation=false -o %t/caller.o
// RUN: llvm-nm --undefined-only %t/caller.o | FileCheck %s --check-prefix=UNDEFINED
// RUN: not bishengir-compile %t/caller.mlir --target=Ascend950PR_9579 \
// RUN:   --enable-hfusion-compile=true --enable-triton-kernel-compile=true \
// RUN:   --disable-ffts --link-aicore-bitcode=%t/empty.bc -o %t/final.o 2>&1 \
// RUN:   | FileCheck %s --check-prefix=LINK

// RELOC: Type: {{ *}}REL (
// DEFINED: T _mlir_ciface_external_helper
// UNDEFINED: U _mlir_ciface_external_helper
// LINK: undefined symbol: _mlir_ciface_external_helper

//--- helper.mlir
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  func.func @_mlir_ciface_external_helper(%arg: i32) attributes {
    export_device, hacc.function_kind = #hacc.function_kind<DEVICE>,
    mix_mode = "aiv", parallel_mode = "simd"
  } {
    return
  }
}

//--- caller.mlir
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  func.func @caller(%sync: memref<?xi8>, %workspace: memref<?xi8>, %arg: i32,
      %nx: i32, %ny: i32, %nz: i32, %x: i32, %y: i32, %z: i32) attributes {
    SyncBlockLockArgIdx = 0 : i64, WorkspaceArgIdx = 1 : i64,
    global_kernel = "local", mix_mode = "aiv", parallel_mode = "simd"
  } {
    hivm.hir.custom {already_sub_block_bound, arg_attrs = [], hivm.pipe = #hivm.pipe<PIPE_S>,
      hivm.tcore_type = #hivm.tcore_type<VECTOR>, hivm.vf_mode = #hivm.vf_mode<SIMD>,
      symbol = "external_helper"} "call_helper" ins(%arg : i32)
    return
  }
}

//--- empty.ll
source_filename = "empty"
