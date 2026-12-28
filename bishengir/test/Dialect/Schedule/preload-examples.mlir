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

// RUN: bishengir-opt %s --canonicalize | bishengir-opt | FileCheck %s --check-prefix=CANON

// Deleting both loads drops the unused port entirely and leaves a single
// write port for the buffer that was read and written.
// CANON-LABEL: func.func @drop_read(
// CANON-SAME: %{{.*}}: index, %[[A:.*]]: memref<index>, %{{.*}}: memref<index>
// CANON: reads()
// CANON-NEXT: writes(%[[A]] : memref<index>)
// CANON-NEXT: inputs()
// CANON: memref.store %{{.*}}, %[[A]][]
func.func @drop_read(%n: index, %a: memref<index>, %dead: memref<index>) {
  sched.pipeline %iv in %n {
    sched.stage reads(%a, %dead : memref<index>, memref<index>) writes(%a : memref<index>) inputs() {
      %unused = memref.load %a[] : memref<index>
      %other = memref.load %dead[] : memref<index>
      memref.store %iv, %a[] : memref<index>
    }
  }
  return
}
