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

// RUN: bishengir-opt %s | bishengir-opt | FileCheck %s
// RUN: bishengir-opt %s --canonicalize | bishengir-opt | FileCheck %s --check-prefix=CANON
// RUN: bishengir-opt %s --mlir-print-op-generic | bishengir-opt | FileCheck %s

// Reduced Schedule IR from the Preload V2 examples in #1415. Exercise port
// bindings after both round trips. Copies stand in for tile computations.
!tile = memref<16xf32>
!ub = memref<16xf32, #hivm.address_space<ub>>
!cbuf = memref<16xf32, #hivm.address_space<cbuf>>

// The accumulator survives the loop. The Cube result is local to one trip.
// CHECK-LABEL: func.func @chunk_fwd_kernel_h(
// CHECK: %[[ACC:[a-zA-Z0-9_]+]] = memref.alloc()
// CHECK: bufferization.materialize_in_destination %{{.*}} in writable %[[ACC]]
// CHECK: sched.pipeline
// CHECK: %[[TILE:[a-zA-Z0-9_]+]] = memref.alloc()
// CHECK: writes(%[[TILE]] :
// CHECK: reads(%[[ACC]], %[[TILE]] :
// CHECK-NEXT: writes(%[[ACC]] :
// CHECK: %[[OLD:[a-zA-Z0-9_]+]] = bufferization.to_tensor %[[ACC]] :
// CHECK: %[[SUM:[a-zA-Z0-9_]+]] = arith.addf %[[OLD]],
// CHECK: bufferization.materialize_in_destination %[[SUM]] in writable %[[ACC]]
// CHECK: %[[OUT:[a-zA-Z0-9_]+]] = bufferization.to_tensor %[[ACC]] :
// CHECK: return %[[OUT]]
func.func @chunk_fwd_kernel_h(%n: index, %init: tensor<16xf32>, %src: !tile) -> tensor<16xf32> {
  %acc = memref.alloc() : !tile
  bufferization.materialize_in_destination %init in writable %acc : (tensor<16xf32>, !tile) -> ()
  sched.pipeline %iv in %n {
    %tmp = memref.alloc() : !ub
    sched.stage offset 0
      reads(%src : !tile)
      writes(%tmp : !ub)
      inputs()
      attributes {hivm.tcore_type = #hivm.tcore_type<CUBE>} {
      memref.copy %src, %tmp : !tile to !ub
    }
    sched.stage offset 1
      reads(%acc, %tmp : !tile, !ub)
      writes(%acc : !tile)
      inputs()
      attributes {hivm.tcore_type = #hivm.tcore_type<VECTOR>} {
      %old = bufferization.to_tensor %acc : !tile
      %v = bufferization.to_tensor %tmp : !ub
      %sum = arith.addf %old, %v : tensor<16xf32>
      bufferization.materialize_in_destination %sum in writable %acc : (tensor<16xf32>, !tile) -> ()
    }
  }
  %out = bufferization.to_tensor %acc : !tile
  return %out : tensor<16xf32>
}

// Bind the UB allocation at the port and create its view in the consumer.
// CHECK-LABEL: func.func @chunk_h_fwd_kernel(
// CHECK: writes(%[[CB:[a-zA-Z0-9_]+]] : memref<16xf32, #hivm.address_space<cbuf>>)
// CHECK: reads(%[[CB]] :
// CHECK-NEXT: writes(%[[UB:[a-zA-Z0-9_]+]] : memref<16xf32, #hivm.address_space<ub>>)
// CHECK: reads(%[[UB]] :
// CHECK: %[[VIEW:[a-zA-Z0-9_]+]] = memref.memory_space_cast %[[UB]] :
// CHECK-NEXT: memref.copy %[[VIEW]],
func.func @chunk_h_fwd_kernel(%n: index, %src: !tile, %dst: !tile) {
  sched.pipeline %iv in %n {
    %cb = memref.alloc() : !cbuf
    sched.stage offset 0
      reads(%src : !tile)
      writes(%cb : !cbuf)
      inputs()
      attributes {hivm.tcore_type = #hivm.tcore_type<VECTOR>} {
      memref.copy %src, %cb : !tile to !cbuf
    }
    %ub = memref.alloc() : !ub
    sched.stage offset 1
      reads(%cb : !cbuf)
      writes(%ub : !ub)
      inputs()
      attributes {hivm.tcore_type = #hivm.tcore_type<CUBE>} {
      memref.copy %cb, %ub : !cbuf to !ub
    }
    sched.stage offset 2
      reads(%ub : !ub)
      writes(%dst : !tile)
      inputs()
      attributes {hivm.tcore_type = #hivm.tcore_type<VECTOR>} {
      %view = memref.memory_space_cast %ub : !ub to !tile
      memref.copy %view, %dst : !tile to !tile
    }
  }
  return
}

// GKA yields (new, old_current). Save old_current before replacing it.
// CHECK-LABEL: func.func @chunk_gka_solve_fwd_kernel_npu(
// CHECK-SAME: %{{.*}}: index, %[[X:[a-zA-Z0-9_]+]]: tensor<16xf32>, %[[CUR:[a-zA-Z0-9_]+]]: memref<16xf32>, %[[PREV:[a-zA-Z0-9_]+]]: memref<16xf32>
// CHECK: %[[EXT:[a-zA-Z0-9_]+]] = bufferization.to_memref %[[X]]
// CHECK: reads(%[[EXT]] :
// CHECK: writes(%[[IN:[a-zA-Z0-9_]+]] :
// CHECK: %[[TMP:[a-zA-Z0-9_]+]] = memref.alloc()
// CHECK-NEXT: annotation.mark %[[TMP]]
// CHECK-NEXT: sched.stage offset 1
// CHECK-NEXT: reads(%[[IN]], %[[CUR]], %[[PREV]], %[[EXT]], %[[TMP]] :
// CHECK-NEXT: writes(%[[CUR]], %[[PREV]], %[[TMP]] :
// CHECK-NEXT: inputs()
// CHECK-NEXT: attributes {cv_merged_scope}
// CHECK: memref.copy %[[PREV]], %[[TMP]]
// CHECK: "vf-scope"
// CHECK: memref.copy %[[CUR]], %[[PREV]]
// CHECK-NEXT: bufferization.materialize_in_destination %{{.*}} in writable %[[CUR]]
func.func @chunk_gka_solve_fwd_kernel_npu(%n: index, %x: tensor<16xf32>, %cur: !tile, %prev: !tile) {
  %ext = bufferization.to_memref %x : !tile
  sched.pipeline %iv in %n {
    %in = memref.alloc() : !tile
    sched.stage offset 0
      reads(%ext : !tile)
      writes(%in : !tile)
      inputs()
      attributes {hivm.tcore_type = #hivm.tcore_type<VECTOR>} {
      memref.copy %ext, %in : !tile to !tile
    }
    %tmp = memref.alloc() : !tile
    annotation.mark %tmp {mem_unique} : !tile
    sched.stage offset 1
      reads(%in, %cur, %prev, %ext, %tmp : !tile, !tile, !tile, !tile, !tile)
      writes(%cur, %prev, %tmp : !tile, !tile, !tile)
      inputs()
      attributes {cv_merged_scope} {
      scope.scope : () -> () {
        memref.copy %prev, %tmp : !tile to !tile
        scope.return
      } {hivm.loop_core_type = #hivm.tcore_type<CUBE>}
      %new = scope.scope : () -> tensor<16xf32> {
        %a = bufferization.to_tensor %tmp : !tile
        %b = bufferization.to_tensor %in : !tile
        %sum = arith.addf %a, %b : tensor<16xf32>
        %external = bufferization.to_tensor %ext : !tile
        %result = arith.addf %sum, %external : tensor<16xf32>
        scope.return %result : tensor<16xf32>
      } {hivm.loop_core_type = #hivm.tcore_type<VECTOR>, "vf-scope"}
      memref.copy %cur, %prev : !tile to !tile
      bufferization.materialize_in_destination %new in writable %cur : (tensor<16xf32>, !tile) -> ()
    }
  }
  return
}

// With multibuffer=1 state and scratch both need read/write ports.
// CHECK-LABEL: func.func @gka_multibuffer_1(
// CHECK: %[[SCRATCH:[a-zA-Z0-9_]+]] = memref.alloc()
// CHECK: reads(%[[STATE:[a-zA-Z0-9_]+]], %[[SCRATCH]] :
// CHECK-NEXT: writes(%[[STATE]], %[[SCRATCH]] :
// CHECK-NEXT: inputs()
// CHECK-NEXT: attributes {cv_merged_scope, hivm.tcore_type = #hivm.tcore_type<CUBE_AND_VECTOR>}
// CHECK: memref.copy %[[STATE]], %[[SCRATCH]]
// CHECK: memref.copy %[[SCRATCH]], %[[STATE]]
func.func @gka_multibuffer_1(%n: index, %state: !tile) {
  sched.pipeline %iv in %n {
    %tmp = memref.alloc() : !ub
    annotation.mark %tmp {mem_unique} : !ub
    sched.stage offset 0
      reads(%state, %tmp : !tile, !ub)
      writes(%state, %tmp : !tile, !ub)
      inputs()
      attributes {cv_merged_scope, hivm.tcore_type = #hivm.tcore_type<CUBE_AND_VECTOR>} {
      scope.scope : () -> () {
        memref.copy %state, %tmp : !tile to !ub
        scope.return
      } {hivm.loop_core_type = #hivm.tcore_type<CUBE>}
      scope.scope : () -> () {
        memref.copy %tmp, %state : !ub to !tile
        scope.return
      } {hivm.loop_core_type = #hivm.tcore_type<VECTOR>, "vf-scope"}
    }
  }
  return
}

// In prefill, the scale skips Cube and reaches the final Vector directly.
// CHECK-LABEL: func.func @prefill_bnsd_score_attn_kernel(
// CHECK: sched.stage offset 2
// CHECK: writes(%[[CBUF:[a-zA-Z0-9_]+]], %[[SCALE:[a-zA-Z0-9_]+]] :
// CHECK: sched.stage offset 3
// CHECK-NEXT: reads(%[[CBUF]] :
// CHECK-NEXT: writes(%[[RESULT:[a-zA-Z0-9_]+]] :
// CHECK: sched.stage offset 4
// CHECK-NEXT: reads(%[[SCALE]], %[[RESULT]] :
func.func @prefill_bnsd_score_attn_kernel(%n: index, %src: !tile, %dst: !tile) {
  sched.pipeline %iv in %n {
    %cb = memref.alloc() : !cbuf
    %scale = memref.alloc() : !tile
    %result = memref.alloc() : !ub
    sched.stage offset 2
      reads(%src : !tile)
      writes(%cb, %scale : !cbuf, !tile)
      inputs()
      attributes {hivm.tcore_type = #hivm.tcore_type<VECTOR>} {
      memref.copy %src, %cb : !tile to !cbuf
      memref.copy %src, %scale : !tile to !tile
    }
    sched.stage offset 3
      reads(%cb : !cbuf)
      writes(%result : !ub)
      inputs()
      attributes {hivm.tcore_type = #hivm.tcore_type<CUBE>} {
      memref.copy %cb, %result : !cbuf to !ub
    }
    sched.stage offset 4
      reads(%scale, %result : !tile, !ub)
      writes(%dst : !tile)
      inputs()
      attributes {hivm.tcore_type = #hivm.tcore_type<VECTOR>} {
      %a = bufferization.to_tensor %scale : !tile
      %b = bufferization.to_tensor %result : !ub
      %scaled = arith.mulf %a, %b : tensor<16xf32>
      bufferization.materialize_in_destination %scaled in writable %dst : (tensor<16xf32>, !tile) -> ()
    }
  }
  return
}

// With multibuffer=2 the CBUF is private to the mixed stage. The scale and
// result still cross a stage boundary. Mixed placement alone adds no merge tag.
// CHECK-LABEL: func.func @prefill_multibuffer_2(
// CHECK: %[[LOCAL:[a-zA-Z0-9_]+]] = memref.alloc() : memref<16xf32, #hivm.address_space<cbuf>>
// CHECK: sched.stage offset 2
// CHECK-NEXT: reads(%{{.*}}, %[[LOCAL]] :
// CHECK-NEXT: writes(%[[S:[a-zA-Z0-9_]+]], %[[R:[a-zA-Z0-9_]+]], %[[LOCAL]] :
// CHECK-NEXT: inputs()
// CHECK-NEXT: attributes {hivm.tcore_type = #hivm.tcore_type<CUBE_AND_VECTOR>}
// CHECK: memref.copy %{{.*}}, %[[LOCAL]]
// CHECK: memref.copy %[[LOCAL]], %[[R]]
// CHECK: sched.stage offset 3
// CHECK-NEXT: reads(%[[S]], %[[R]] :
func.func @prefill_multibuffer_2(%n: index, %src: !tile, %dst: !tile) {
  sched.pipeline %iv in %n {
    %cb = memref.alloc() : !cbuf
    annotation.mark %cb {mem_unique} : !cbuf
    %scale = memref.alloc() : !tile
    %result = memref.alloc() : !ub
    sched.stage offset 2
      reads(%src, %cb : !tile, !cbuf)
      writes(%scale, %result, %cb : !tile, !ub, !cbuf)
      inputs()
      attributes {hivm.tcore_type = #hivm.tcore_type<CUBE_AND_VECTOR>} {
      scope.scope : () -> () {
        memref.copy %src, %cb : !tile to !cbuf
        memref.copy %src, %scale : !tile to !tile
        scope.return
      } {hivm.loop_core_type = #hivm.tcore_type<VECTOR>, "vf-scope"}
      memref.copy %cb, %result : !cbuf to !ub
    }
    sched.stage offset 3
      reads(%scale, %result : !tile, !ub)
      writes(%dst : !tile)
      inputs()
      attributes {hivm.tcore_type = #hivm.tcore_type<VECTOR>} {
      %a = bufferization.to_tensor %scale : !tile
      %b = bufferization.to_tensor %result : !ub
      %scaled = arith.mulf %a, %b : tensor<16xf32>
      bufferization.materialize_in_destination %scaled in writable %dst : (tensor<16xf32>, !tile) -> ()
    }
  }
  return
}

// KDA starts two independent states at the same value. The second pipeline
// indexes the suffix starting at i_i + 1 using its own logical IV.
// CHECK-LABEL: func.func @chunk_kda_bwd_kernel_intra(
// CHECK: %[[A:[a-zA-Z0-9_]+]] = memref.alloc()
// CHECK: %[[B:[a-zA-Z0-9_]+]] = memref.alloc()
// CHECK: bufferization.materialize_in_destination %[[INIT:[a-zA-Z0-9_]+]] in writable %[[A]]
// CHECK: bufferization.materialize_in_destination %[[INIT]] in writable %[[B]]
// CHECK: sched.pipeline %{{.*}} in %[[I:[a-zA-Z0-9_]+]] {
// CHECK: reads(%[[A]], %[[B]] :
// CHECK-NEXT: writes(%[[A]], %[[B]] :
// CHECK: %[[LB:[a-zA-Z0-9_]+]] = arith.addi %[[I]],
// CHECK: %[[DIFF:[a-zA-Z0-9_]+]] = arith.subi %{{.*}}, %[[LB]]
// CHECK: %[[TRIPS:[a-zA-Z0-9_]+]] = arith.maxsi %[[DIFF]],
// CHECK: sched.pipeline %[[IV:[a-zA-Z0-9_]+]] in %[[TRIPS]] {
// CHECK: writes(%[[DST:[a-zA-Z0-9_]+]] :
// CHECK-NEXT: inputs(%[[LB]] : index)
// CHECK: %[[J:[a-zA-Z0-9_]+]] = arith.addi %[[LB]], %[[IV]]
// CHECK: memref.store %[[J]], %[[DST]][%[[J]]]
func.func @chunk_kda_bwd_kernel_intra(%i: index, %end: index, %init: tensor<16xf32>,
                                      %dst: memref<?xindex>) -> (tensor<16xf32>, tensor<16xf32>) {
  %a = memref.alloc() : !tile
  %b = memref.alloc() : !tile
  bufferization.materialize_in_destination %init in writable %a : (tensor<16xf32>, !tile) -> ()
  bufferization.materialize_in_destination %init in writable %b : (tensor<16xf32>, !tile) -> ()
  sched.pipeline %iv in %i {
    sched.stage offset 1
      reads(%a, %b : !tile, !tile)
      writes(%a, %b : !tile, !tile)
      inputs()
      attributes {hivm.tcore_type = #hivm.tcore_type<CUBE>} {
      %x = bufferization.to_tensor %a : !tile
      %y = bufferization.to_tensor %b : !tile
      %sum = arith.addf %x, %y : tensor<16xf32>
      %diff = arith.subf %x, %y : tensor<16xf32>
      bufferization.materialize_in_destination %sum in writable %a : (tensor<16xf32>, !tile) -> ()
      bufferization.materialize_in_destination %diff in writable %b : (tensor<16xf32>, !tile) -> ()
    }
  }
  %zero = arith.constant 0 : index
  %one = arith.constant 1 : index
  %lb = arith.addi %i, %one : index
  %len = arith.subi %end, %lb : index
  %trips = arith.maxsi %len, %zero : index
  sched.pipeline %iv in %trips {
    sched.stage offset 0
      reads()
      writes(%dst : memref<?xindex>)
      inputs(%lb : index) {
      %j = arith.addi %lb, %iv : index
      memref.store %j, %dst[%j] : memref<?xindex>
    }
  }
  %outA = bufferization.to_tensor %a : !tile
  %outB = bufferization.to_tensor %b : !tile
  return %outA, %outB : tensor<16xf32>, tensor<16xf32>
}

// The second fused loop starts at -16 with step 16. One UB tile reaches
// both offsets 2 and 4. Another buffer spans the entire range 0 through 6.
// CHECK-LABEL: func.func @fused_chunk_based_bwd_kernel(
// CHECK: %[[START:[a-zA-Z0-9_-]+]] = arith.constant -16 : index
// CHECK: %[[STEP:[a-zA-Z0-9_]+]] = arith.constant 16 : index
// CHECK: sched.pipeline %[[IDX:[a-zA-Z0-9_]+]] in
// CHECK: writes(%[[LONG:[a-zA-Z0-9_]+]] :
// CHECK: %[[DELTA:[a-zA-Z0-9_]+]] = arith.muli %[[IDX]], %[[STEP]]
// CHECK: %[[POS:[a-zA-Z0-9_]+]] = arith.addi %[[START]], %[[DELTA]]
// CHECK: memref.store %[[POS]], %[[LONG]]
// CHECK: sched.stage offset 1
// CHECK: writes(%[[SHARED:[a-zA-Z0-9_]+]] :
// CHECK: sched.stage offset 2
// CHECK-NEXT: reads(%[[SHARED]] :
// CHECK: sched.stage offset 4
// CHECK-NEXT: reads(%[[SHARED]] :
// CHECK: sched.stage offset 6
// CHECK-NEXT: reads(%[[LONG]] :
// CHECK: memref.load %[[LONG]]
func.func @fused_chunk_based_bwd_kernel(%n: index, %src: !tile, %first: !tile,
                                       %last: !tile, %positions: memref<?xindex>) {
  %lb = arith.constant -16 : index
  %step = arith.constant 16 : index
  sched.pipeline %iv in %n {
    %position = memref.alloc() : memref<index>
    %ub = memref.alloc() : !ub
    sched.stage offset 0
      reads()
      writes(%position : memref<index>)
      inputs(%lb, %step : index, index) {
      %delta = arith.muli %iv, %step : index
      %pos = arith.addi %lb, %delta : index
      memref.store %pos, %position[] : memref<index>
    }
    sched.stage offset 1
      reads(%src : !tile)
      writes(%ub : !ub)
      inputs()
      attributes {hivm.tcore_type = #hivm.tcore_type<CUBE>} {
      memref.copy %src, %ub : !tile to !ub
    }
    sched.stage offset 2
      reads(%ub : !ub)
      writes(%first : !tile)
      inputs()
      attributes {hivm.tcore_type = #hivm.tcore_type<VECTOR>} {
      memref.copy %ub, %first : !ub to !tile
    }
    sched.stage offset 4
      reads(%ub : !ub)
      writes(%last : !tile)
      inputs()
      attributes {hivm.tcore_type = #hivm.tcore_type<VECTOR>} {
      memref.copy %ub, %last : !ub to !tile
    }
    sched.stage offset 6
      reads(%position : memref<index>)
      writes(%positions : memref<?xindex>)
      inputs() {
      %pos = memref.load %position[] : memref<index>
      memref.store %pos, %positions[%iv] : memref<?xindex>
    }
  }
  return
}

// DPLR has no iter_args. The first Vector both writes and reads a tile,
// which also bypasses Cube. The last Vector declares the GM output in writes.
// CHECK-LABEL: func.func @chunk_dplr_bwd_kernel_intra_tensorcore(
// CHECK-SAME: %{{.*}}: index, %{{.*}}: i1, %{{.*}}: tensor<16xf32>, %[[GM:[a-zA-Z0-9_]+]]: memref<16xf32>
// CHECK: sched.pipeline %{{.*}} in %{{.*}} {
// CHECK: reads(%[[SKIP:[a-zA-Z0-9_]+]], %{{.*}} :
// CHECK-NEXT: writes(%[[SKIP]], %[[L1:[a-zA-Z0-9_]+]] :
// CHECK: %[[CHOICE:[a-zA-Z0-9_]+]] = scf.if
// CHECK: bufferization.materialize_in_destination %[[CHOICE]] in writable %[[SKIP]]
// CHECK-NEXT: memref.copy %[[SKIP]], %[[L1]]
// CHECK: reads(%[[L1]] :
// CHECK-NEXT: writes(%[[PART:[a-zA-Z0-9_]+]] :
// CHECK: sched.stage offset 2
// CHECK-NEXT: reads(%[[SKIP]], %[[PART]] :
// CHECK-NEXT: writes(%[[GM]] :
// CHECK-NEXT: inputs()
// CHECK: bufferization.materialize_in_destination %{{.*}} in writable %[[GM]]
func.func @chunk_dplr_bwd_kernel_intra_tensorcore(%n: index, %cond: i1,
                                                  %x: tensor<16xf32>, %dst: !tile) {
  %ext = bufferization.to_memref %x : !tile
  sched.pipeline %iv in %n {
    %skip = memref.alloc() : !tile
    %cb = memref.alloc() : !cbuf
    %ub = memref.alloc() : !ub
    sched.stage offset 0
      reads(%skip, %ext : !tile, !tile)
      writes(%skip, %cb : !tile, !cbuf)
      inputs(%cond : i1)
      attributes {hivm.tcore_type = #hivm.tcore_type<VECTOR>} {
      %input = bufferization.to_tensor %ext : !tile
      %v = scf.if %cond -> tensor<16xf32> {
        scf.yield %input : tensor<16xf32>
      } else {
        %neg = arith.negf %input : tensor<16xf32>
        scf.yield %neg : tensor<16xf32>
      }
      bufferization.materialize_in_destination %v in writable %skip : (tensor<16xf32>, !tile) -> ()
      memref.copy %skip, %cb : !tile to !cbuf
    }
    sched.stage offset 1
      reads(%cb : !cbuf)
      writes(%ub : !ub)
      inputs()
      attributes {hivm.tcore_type = #hivm.tcore_type<CUBE>} {
      memref.copy %cb, %ub : !cbuf to !ub
    }
    sched.stage offset 2
      reads(%skip, %ub : !tile, !ub)
      writes(%dst : !tile)
      inputs()
      attributes {hivm.tcore_type = #hivm.tcore_type<VECTOR>} {
      %a = bufferization.to_tensor %skip : !tile
      %b = bufferization.to_tensor %ub : !ub
      %sum = arith.addf %a, %b : tensor<16xf32>
      bufferization.materialize_in_destination %sum in writable %dst : (tensor<16xf32>, !tile) -> ()
    }
  }
  return
}

// Mixed state after L0C bufferization: the accumulator uses buffer ports.
// Only the scalar count goes through the stage and pipeline results.
!acc = memref<16x16xf32, #hivm.address_space<cc>>
!operand = memref<16x16xf16>
// CHECK-LABEL: func.func @l0c_scalar_feedback(
// CHECK-SAME: %{{.*}}: index, %[[CC:[a-zA-Z0-9_]+]]: memref<16x16xf32, #hivm.address_space<cc>>
// CHECK: %[[LAST:[a-zA-Z0-9_]+]] = sched.pipeline %{{.*}} in %{{.*}} iter_args(%[[COUNT:[a-zA-Z0-9_]+]] = %{{.*}}) -> (i32)
// CHECK-NEXT: %[[NEXT:[a-zA-Z0-9_]+]] = sched.stage offset 0 issue_order 0
// CHECK-NEXT: reads(%[[CC]], %{{.*}} :
// CHECK-NEXT: writes(%[[CC]] :
// CHECK-NEXT: inputs(%[[COUNT]], %{{.*}}) -> (i32)
// CHECK: %[[UPDATED:[a-zA-Z0-9_]+]] = scf.if
// CHECK: hivm.hir.mmadL1 {{.*}}outs(%[[CC]] :
// CHECK: arith.addi %[[COUNT]],
// CHECK: scf.yield %[[COUNT]] : i32
// CHECK: sched.yield %[[UPDATED]] : i32
// CHECK: sched.stage offset 0 issue_order 1
// CHECK: writes(%[[LOG:[a-zA-Z0-9_]+]] :
// CHECK-NEXT: inputs(%[[NEXT]] : i32)
// CHECK: memref.store %[[NEXT]], %[[LOG]]
// CHECK: sched.yield %[[NEXT]] : i32
// CHECK: return %[[LAST]] : i32
func.func @l0c_scalar_feedback(%n: index, %acc: !acc, %enabled: i1,
                               %a: !operand, %b: !operand, %log: memref<?xi32>) -> i32 {
  %zero = arith.constant 0 : i32
  %last = sched.pipeline %iv in %n iter_args(%count = %zero) -> (i32) {
    %next = sched.stage offset 0 issue_order 0
      reads(%acc, %a, %b : !acc, !operand, !operand)
      writes(%acc : !acc)
      inputs(%count, %enabled : i32, i1) -> (i32)
      attributes {hivm.tcore_type = #hivm.tcore_type<CUBE>} {
      %updated = scf.if %enabled -> i32 {
        %false = arith.constant false
        %c16 = arith.constant 16 : index
        %lhs = bufferization.to_tensor %a : !operand
        %rhs = bufferization.to_tensor %b : !operand
        hivm.hir.mmadL1 ins(%lhs, %rhs, %false, %c16, %c16, %c16 :
            tensor<16x16xf16>, tensor<16x16xf16>, i1, index, index, index) outs(%acc : !acc)
        %one = arith.constant 1 : i32
        %inc = arith.addi %count, %one : i32
        scf.yield %inc : i32
      } else {
        scf.yield %count : i32
      }
      sched.yield %updated : i32
    }
    // Use the same result in this trip and as feedback to the next trip.
    sched.stage offset 0 issue_order 1
      reads()
      writes(%log : memref<?xi32>)
      inputs(%next : i32)
      attributes {hivm.tcore_type = #hivm.tcore_type<CUBE>} {
      memref.store %next, %log[%iv] : memref<?xi32>
    }
    sched.yield %next : i32
  }
  return %last : i32
}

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
