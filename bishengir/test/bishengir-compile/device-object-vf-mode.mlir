// Copyright 2025 Huawei Technologies Co., Ltd.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//    http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
//
// REQUIRES: enable-lir-compile, enable_triton_ir_compiless
//
// The scalar call ABI is identical in every case. Only imported
// objects need their VF requirements forwarded to the kernel.
//
// RUN: mkdir -p %t
// RUN: sed 's/device_object = "a", //; /device_object = "b"/d' %s > %t/plain.mlir
// RUN: sed '/device_object = "b"/d' %s > %t/simt.mlir
// RUN: sed '/device_object = "a"/d' %s > %t/simd.mlir
// RUN: sed 's/vf_mode<SIMT>/vf_mode<MIX>/; /device_object = "b"/d' %s > %t/mix.mlir
// RUN: bishengir-compile %t/plain.mlir --target=Ascend950PR_9579 \
// RUN:   --enable-hfusion-compile --enable-triton-kernel-compile --disable-ffts \
// RUN:   --enable-bin-relocation=false --save-temps=%t -o %t/plain.o
// RUN: FileCheck %s --check-prefix=PLAIN --input-file=%t/plain.ll
// RUN: bishengir-compile %t/simd.mlir --target=Ascend950PR_9579 \
// RUN:   --enable-hfusion-compile --enable-triton-kernel-compile --disable-ffts \
// RUN:   --enable-bin-relocation=false --save-temps=%t -o %t/simd.o
// RUN: FileCheck %s --check-prefix=SIMD --input-file=%t/simd.ll --implicit-check-not=kernel_with_simt
// RUN: bishengir-compile %t/simt.mlir --target=Ascend950PR_9579 \
// RUN:   --enable-hfusion-compile --enable-triton-kernel-compile --disable-ffts \
// RUN:   --enable-bin-relocation=false --save-temps=%t -o %t/simt.o
// RUN: FileCheck %s --check-prefix=SIMT --input-file=%t/simt.ll --implicit-check-not=kernel_with_simd
// RUN: bishengir-compile %t/mix.mlir --target=Ascend950PR_9579 \
// RUN:   --enable-hfusion-compile --enable-triton-kernel-compile --disable-ffts \
// RUN:   --enable-bin-relocation=false --save-temps=%t -o %t/mix.o
// RUN: FileCheck %s --check-prefix=BOTH --input-file=%t/mix.ll
// RUN: bishengir-compile %s --target=Ascend950PR_9579 \
// RUN:   --enable-hfusion-compile --enable-triton-kernel-compile --disable-ffts \
// RUN:   --enable-bin-relocation=false --save-temps=%t -o %t/pair.o
// RUN: FileCheck %s --check-prefix=BOTH --input-file=%t/pair.ll

// PLAIN: call void @_mlir_ciface_first
// PLAIN-NOT: kernel_with_
// SIMD: !{ptr @caller, !"kernel_with_simd", i32 1}
// SIMT: !{ptr @caller, !"kernel_with_simt", i32 1}
// BOTH-DAG: !{ptr @caller, !"kernel_with_simd", i32 1}
// BOTH-DAG: !{ptr @caller, !"kernel_with_simt", i32 1}

module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  func.func @caller(%sync: memref<?xi8>, %workspace: memref<?xi8>, %arg: i32,
      %nx: i32, %ny: i32, %nz: i32, %x: i32, %y: i32, %z: i32) attributes {
    SyncBlockLockArgIdx = 0 : i64, WorkspaceArgIdx = 1 : i64,
    global_kernel = "local", mix_mode = "aiv", parallel_mode = "mix_simd_simt"
  } {
    hivm.hir.custom {device_object = "a", already_sub_block_bound, arg_attrs = [], hivm.pipe = #hivm.pipe<PIPE_S>, hivm.tcore_type = #hivm.tcore_type<VECTOR>, hivm.vf_mode = #hivm.vf_mode<SIMT>, symbol = "first"} "call_first" ins(%arg : i32)
    hivm.hir.custom {device_object = "b", already_sub_block_bound, arg_attrs = [], hivm.pipe = #hivm.pipe<PIPE_S>, hivm.tcore_type = #hivm.tcore_type<VECTOR>, hivm.vf_mode = #hivm.vf_mode<SIMD>, symbol = "second"} "call_second" ins(%arg : i32)
    return
  }
}
