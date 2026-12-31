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

// RUN: bishengir-opt --adapt-gpu-kernel --split-input-file --verify-diagnostics %s | FileCheck %s --implicit-check-not=hacc.entry --implicit-check-not=hivm_regbaseintrins.kernel --implicit-check-not=get_block_idx

// The wrapper keeps even unused caller arguments. Only the VF may prune them.
// CHECK-LABEL: llvm.func @helper(
// CHECK-SAME: %[[ADDR:.*]]: i64 {tt.divisibility = 16 : i32}, %{{[^:]+}}: i32) attributes {export_device, hacc.function_kind = #hacc.function_kind<DEVICE>
// CHECK: launch_func @helper_vf_simt
// CHECK-SAME: args(%[[ADDR]], %{{.*}}) : i64, !llvm.ptr<6>
// CHECK-LABEL: llvm.func @helper_vf_simt(
// CHECK-NOT: export_device
// CHECK-SAME: #hivm_regbaseintrins.simt_entry<128>
module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">,
                   "ttg.super-block-factor" = 1 : ui32,
                   "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 32 : i32} {
  llvm.func @helper(%addr: i64 {tt.divisibility = 16 : i32}, %unused: i32, %global: !llvm.ptr<1>, %profile: !llvm.ptr<1>)
      attributes {export_device, nvvm.kernel = 1 : ui1} {
    %ptr = llvm.inttoptr %addr : i64 to !llvm.ptr<1>
    %v = llvm.mlir.constant(1 : i32) : i32
    llvm.store %v, %ptr : i32, !llvm.ptr<1>
    llvm.return
  }
}

// -----

module {
  // expected-error@+1 {{SIMT device exports cannot use global or profiling scratch memory}}
  llvm.func @scratch(%global: !llvm.ptr<1>, %profile: !llvm.ptr<1>)
      attributes {export_device, nvvm.kernel = 1 : ui1} {
    %v = llvm.mlir.constant(1 : i32) : i32
    llvm.store %v, %global : i32, !llvm.ptr<1>
    llvm.return
  }
}

// -----

module attributes {"ttg.super-block-factor" = 2 : ui32} {
  // expected-error@+1 {{SIMT device exports require one program per call}}
  llvm.func @superblock(%global: !llvm.ptr<1>, %profile: !llvm.ptr<1>)
      attributes {export_device, nvvm.kernel = 1 : ui1} {
    llvm.return
  }
}
