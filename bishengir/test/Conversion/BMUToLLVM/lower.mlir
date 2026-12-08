// RUN: bishengir-opt %s -convert-bmu-to-llvm -split-input-file | FileCheck %s
// design: bmu#s.3.2.1

// Test that BMU (an A6 feature) semantic ops are lowered to intrinsic wrappers.
// A non-BT handle is a memref, so an allocation materializes a memref descriptor
// around the allocated pointer and a free extracts that pointer back; this is
// what makes the handle an LLVM-level memref. BT handles are i64 scalars and
// need no descriptor. All integer types are i64, FREE has no seg, and ALLOC
// parameter order is (size, seg, pipe).

// CHECK-LABEL: func.func @test_alloc_free_reg_ub
func.func @test_alloc_free_reg_ub(%size : i64) {
  // CHECK: %[[PTR:.*]] = "bmu.intr.hivm.BUF.ALLOC.REG.UB"(%{{.*}}) <{pipe = 0 : i64, seg = 0 : i64}> : (i64) -> !llvm.ptr<6>
  %addr = bmu.alloc_reg(%size) {buffer = #bmu.buffer<ubuf>, pipe = #bmu.pipe<PIPE_S>, seg = 0 : i64} : i64 -> memref<8xf32, #hivm.address_space<ub>>
  // The allocated pointer becomes allocatedPtr and alignedPtr of the descriptor.
  // CHECK: %[[DESC:.*]] = llvm.mlir.undef : !llvm.struct<(ptr<6>, ptr<6>, i64, array<1 x i64>, array<1 x i64>)>
  // CHECK: llvm.insertvalue %[[PTR]], %[[DESC]][0]
  // CHECK: llvm.insertvalue %[[PTR]], %{{.*}}[1]
  // CHECK: llvm.insertvalue %{{.*}}, %{{.*}}[2]
  // CHECK: llvm.insertvalue %{{.*}}, %{{.*}}[3, 0]
  // CHECK: llvm.insertvalue %{{.*}}, %{{.*}}[4, 0]
  // The free takes the descriptor's allocatedPtr.
  // CHECK: %[[OWNED:.*]] = llvm.extractvalue %{{.*}}[0] : !llvm.struct<(ptr<6>, ptr<6>, i64, array<1 x i64>, array<1 x i64>)>
  // CHECK: "bmu.intr.hivm.BUF.FREE.REG.UB"(%[[OWNED]], %{{.*}}) <{pipe = 0 : i64}> : (!llvm.ptr<6>, i64) -> ()
  bmu.free_reg(%addr, %size) {buffer = #bmu.buffer<ubuf>, pipe = #bmu.pipe<PIPE_S>} : memref<8xf32, #hivm.address_space<ub>>, i64
  return
}

// -----

// CHECK-LABEL: func.func @test_alloc_free_imm_cbuf
func.func @test_alloc_free_imm_cbuf() {
  // CHECK: %[[PTR:.*]] = "bmu.intr.hivm.BUF.ALLOC.IMM.L1"() <{pipe = 1 : i64, seg = 0 : i64, size = 4 : i64}> : () -> !llvm.ptr<2>
  %addr = bmu.alloc_imm {buffer = #bmu.buffer<cbuf>, pipe = #bmu.pipe<PIPE_V>, seg = 0 : i64, size = 4 : i64} : () -> memref<4xi16, #hivm.address_space<cbuf>>
  // CHECK: llvm.mlir.undef : !llvm.struct<(ptr<2>, ptr<2>, i64, array<1 x i64>, array<1 x i64>)>
  // CHECK: llvm.insertvalue %[[PTR]], %{{.*}}[0]
  // CHECK: %[[OWNED:.*]] = llvm.extractvalue %{{.*}}[0]
  // CHECK: "bmu.intr.hivm.BUF.FREE.IMM.L1"(%[[OWNED]]) <{pipe = 1 : i64, size = 4 : i64}> : (!llvm.ptr<2>) -> ()
  bmu.free_imm(%addr) {buffer = #bmu.buffer<cbuf>, pipe = #bmu.pipe<PIPE_V>, size = 4 : i64} : memref<4xi16, #hivm.address_space<cbuf>>
  return
}

// -----

// BT is the exception: the allocation is an i64 scalar address, so there is no
// descriptor to build or unwrap.
// CHECK-LABEL: func.func @test_alloc_free_reg_bt
func.func @test_alloc_free_reg_bt(%size : i64) {
  // CHECK: %[[ADDR:.*]] = "bmu.intr.hivm.BUF.ALLOC.REG.BT"(%{{.*}}) <{pipe = 0 : i64, seg = 0 : i64}> : (i64) -> i64
  %addr = bmu.alloc_reg(%size) {buffer = #bmu.buffer<bt>, pipe = #bmu.pipe<PIPE_S>, seg = 0 : i64} : i64 -> i64
  // CHECK-NOT: llvm.insertvalue
  // CHECK-NOT: llvm.extractvalue
  // CHECK: "bmu.intr.hivm.BUF.FREE.REG.BT"(%[[ADDR]], %{{.*}}) <{pipe = 0 : i64}> : (i64, i64) -> ()
  bmu.free_reg(%addr, %size) {buffer = #bmu.buffer<bt>, pipe = #bmu.pipe<PIPE_S>} : i64, i64
  return
}

// -----

// CHECK-LABEL: func.func @test_set_segm_lower
func.func @test_set_segm_lower(%val : i64) {
  // CHECK: "bmu.intr.hivm.SET.BMU.SEGM.UB"
  // CHECK-SAME: (%{{.*}}) : (i64) -> ()
  bmu.set_segm(%val) {buffer = #bmu.buffer<ubuf>} : i64
  return
}

// -----

// CHECK-LABEL: func.func @test_get_segm_lower
func.func @test_get_segm_lower() -> i64 {
  // CHECK: "bmu.intr.hivm.GET.BMU.SEGM.L0C"
  // CHECK-SAME: : () -> i64
  %val = bmu.get_segm {buffer = #bmu.buffer<cc>} : () -> i64
  return %val : i64
}

// -----

// Test every buffer type: the wrapper name and its address space come from the
// buffer, not from the op result type.
// CHECK-LABEL: func.func @test_all_buffers_alloc_reg
func.func @test_all_buffers_alloc_reg(%size : i64) {
  // CHECK: "bmu.intr.hivm.BUF.ALLOC.REG.UB"(%{{.*}}) <{pipe = 0 : i64, seg = 0 : i64}> : (i64) -> !llvm.ptr<6>
  %0 = bmu.alloc_reg(%size) {buffer = #bmu.buffer<ubuf>, pipe = #bmu.pipe<PIPE_S>, seg = 0 : i64} : i64 -> memref<8xf32, #hivm.address_space<ub>>
  // CHECK: "bmu.intr.hivm.BUF.ALLOC.REG.L1"(%{{.*}}) <{pipe = 0 : i64, seg = 0 : i64}> : (i64) -> !llvm.ptr<2>
  %1 = bmu.alloc_reg(%size) {buffer = #bmu.buffer<cbuf>, pipe = #bmu.pipe<PIPE_S>, seg = 0 : i64} : i64 -> memref<8xf32, #hivm.address_space<cbuf>>
  // CHECK: "bmu.intr.hivm.BUF.ALLOC.REG.L0A"(%{{.*}}) <{pipe = 0 : i64, seg = 0 : i64}> : (i64) -> !llvm.ptr<3>
  %2 = bmu.alloc_reg(%size) {buffer = #bmu.buffer<ca>, pipe = #bmu.pipe<PIPE_S>, seg = 0 : i64} : i64 -> memref<8xf32, #hivm.address_space<ca>>
  // CHECK: "bmu.intr.hivm.BUF.ALLOC.REG.L0B"(%{{.*}}) <{pipe = 0 : i64, seg = 0 : i64}> : (i64) -> !llvm.ptr<4>
  %3 = bmu.alloc_reg(%size) {buffer = #bmu.buffer<cb>, pipe = #bmu.pipe<PIPE_S>, seg = 0 : i64} : i64 -> memref<8xf32, #hivm.address_space<cb>>
  // CHECK: "bmu.intr.hivm.BUF.ALLOC.REG.L0C"(%{{.*}}) <{pipe = 0 : i64, seg = 0 : i64}> : (i64) -> !llvm.ptr<5>
  %4 = bmu.alloc_reg(%size) {buffer = #bmu.buffer<cc>, pipe = #bmu.pipe<PIPE_S>, seg = 0 : i64} : i64 -> memref<8xf32, #hivm.address_space<cc>>
  // CHECK: "bmu.intr.hivm.BUF.ALLOC.REG.FB"(%{{.*}}) <{pipe = 0 : i64, seg = 0 : i64}> : (i64) -> !llvm.ptr<7>
  %5 = bmu.alloc_reg(%size) {buffer = #bmu.buffer<fbuf>, pipe = #bmu.pipe<PIPE_S>, seg = 0 : i64} : i64 -> memref<8xf32, #hivm.address_space<fixbuf>>
  // CHECK: "bmu.intr.hivm.BUF.ALLOC.REG.BT"(%{{.*}}) <{pipe = 0 : i64, seg = 0 : i64}> : (i64) -> i64
  %6 = bmu.alloc_reg(%size) {buffer = #bmu.buffer<bt>, pipe = #bmu.pipe<PIPE_S>, seg = 0 : i64} : i64 -> i64
  return
}
// -----

// A region allocation lowers to the slice allocation intrinsic plus a pointer to
// integer cast, because the region base is an i64 byte address (design 3.3.6);
// the free is the reverse. No region-specific hardware intrinsic is involved.
// CHECK-LABEL: func.func @test_region_alloc_free_ub
func.func @test_region_alloc_free_ub() {
  // CHECK: %[[PTR:.*]] = "bmu.intr.hivm.BUF.ALLOC.IMM.UB"() <{pipe = 0 : i64, seg = 0 : i64, size = 3 : i64}> : () -> !llvm.ptr<6>
  // CHECK: %[[BASE:.*]] = llvm.ptrtoint %[[PTR]] : !llvm.ptr<6> to i64
  %base = bmu.alloc_region_imm {buffer = #bmu.buffer<ubuf>, pipe = #bmu.pipe<PIPE_S>, seg = 0 : i64, size = 3 : i64} : () -> i64
  // CHECK: %[[BACK:.*]] = llvm.inttoptr %[[BASE]] : i64 to !llvm.ptr<6>
  // CHECK: "bmu.intr.hivm.BUF.FREE.IMM.UB"(%[[BACK]]) <{pipe = 0 : i64, size = 3 : i64}> : (!llvm.ptr<6>) -> ()
  bmu.free_region_imm(%base) {buffer = #bmu.buffer<ubuf>, pipe = #bmu.pipe<PIPE_S>, size = 3 : i64} : i64
  return
}
// -----

// The immediate variants have a BT case as well: a BT allocation is an i64
// scalar address, so no descriptor is built and no pointer is extracted.
// CHECK-LABEL: func.func @test_alloc_free_imm_bt
func.func @test_alloc_free_imm_bt() {
  // CHECK: %[[ADDR:.*]] = "bmu.intr.hivm.BUF.ALLOC.IMM.BT"() <{pipe = 0 : i64, seg = 0 : i64, size = 2 : i64}> : () -> i64
  %addr = bmu.alloc_imm {buffer = #bmu.buffer<bt>, pipe = #bmu.pipe<PIPE_S>, seg = 0 : i64, size = 2 : i64} : () -> i64
  // CHECK-NOT: llvm.mlir.undef
  // CHECK: "bmu.intr.hivm.BUF.FREE.IMM.BT"(%[[ADDR]]) <{pipe = 0 : i64, size = 2 : i64}> : (i64) -> ()
  bmu.free_imm(%addr) {buffer = #bmu.buffer<bt>, pipe = #bmu.pipe<PIPE_S>, size = 2 : i64} : i64
  return
}
// -----

// A region of L1 (cbuf): the wrapper name and its address space come from the
// buffer, and the cast pair is the same as for UB.
// CHECK-LABEL: func.func @test_region_alloc_free_cbuf
func.func @test_region_alloc_free_cbuf() {
  // CHECK: %[[PTR:.*]] = "bmu.intr.hivm.BUF.ALLOC.IMM.L1"() <{pipe = 1 : i64, seg = 0 : i64, size = 4 : i64}> : () -> !llvm.ptr<2>
  // CHECK: %[[BASE:.*]] = llvm.ptrtoint %[[PTR]] : !llvm.ptr<2> to i64
  %base = bmu.alloc_region_imm {buffer = #bmu.buffer<cbuf>, pipe = #bmu.pipe<PIPE_V>, seg = 0 : i64, size = 4 : i64} : () -> i64
  // CHECK: %[[BACK:.*]] = llvm.inttoptr %[[BASE]] : i64 to !llvm.ptr<2>
  // CHECK: "bmu.intr.hivm.BUF.FREE.IMM.L1"(%[[BACK]]) <{pipe = 1 : i64, size = 4 : i64}> : (!llvm.ptr<2>) -> ()
  bmu.free_region_imm(%base) {buffer = #bmu.buffer<cbuf>, pipe = #bmu.pipe<PIPE_V>, size = 4 : i64} : i64
  return
}
