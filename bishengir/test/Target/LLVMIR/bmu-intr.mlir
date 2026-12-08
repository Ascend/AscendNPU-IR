// RUN: bishengir-translate --mlir-to-llvmir -split-input-file %s | FileCheck %s
// design: bmu#s.3.2.1

// Test that BMU (an A6 feature) intrinsic wrappers export to llvm.hivm calls.
// Non-BT buffers allocate/free a pointer in the buffer's address space; BT is
// addressed by an i64 scalar (proto "ULi") and has no address space.
// The wrapper name maps one-to-one to the LLVM intrinsic name:
// bmu.intr.hivm.BUF.ALLOC.REG.UB becomes llvm.hivm.BUF.ALLOC.REG.UB, etc.

// CHECK-LABEL: define void @test_ubuf_alloc_free
llvm.func @test_ubuf_alloc_free(%size: i64) {
  // CHECK: %[[PTR:.*]] = call ptr addrspace(6) @llvm.hivm.BUF.ALLOC.REG.UB(i64 %{{.*}}, i64 0, i64 0)
  %0 = "bmu.intr.hivm.BUF.ALLOC.REG.UB"(%size) <{pipe = 0 : i64, seg = 0 : i64}> : (i64) -> !llvm.ptr<6>
  // CHECK: call void @llvm.hivm.BUF.FREE.REG.UB(ptr addrspace(6) %[[PTR]], i64 %{{.*}}, i64 0)
  "bmu.intr.hivm.BUF.FREE.REG.UB"(%0, %size) <{pipe = 0 : i64}> : (!llvm.ptr<6>, i64) -> ()
  llvm.return
}

// -----

// CHECK-LABEL: define void @test_cbuf_alloci_freei
llvm.func @test_cbuf_alloci_freei() {
  // CHECK: %[[PTR:.*]] = call ptr addrspace(2) @llvm.hivm.BUF.ALLOC.IMM.L1(i64 4, i64 0, i64 1)
  %0 = "bmu.intr.hivm.BUF.ALLOC.IMM.L1"() <{pipe = 1 : i64, seg = 0 : i64, size = 4 : i64}> : () -> !llvm.ptr<2>
  // CHECK: call void @llvm.hivm.BUF.FREE.IMM.L1(ptr addrspace(2) %[[PTR]], i64 4, i64 1)
  "bmu.intr.hivm.BUF.FREE.IMM.L1"(%0) <{pipe = 1 : i64, size = 4 : i64}> : (!llvm.ptr<2>) -> ()
  llvm.return
}

// -----

// BT is the exception: llvm.hivm.BUF.ALLOC.REG.BT returns i64 and
// llvm.hivm.BUF.FREE.REG.BT takes an i64 address.
// CHECK-LABEL: define void @test_bt_alloc_free
llvm.func @test_bt_alloc_free(%size: i64) {
  // CHECK: %[[ADDR:.*]] = call i64 @llvm.hivm.BUF.ALLOC.REG.BT(i64 %{{.*}}, i64 0, i64 0)
  %0 = "bmu.intr.hivm.BUF.ALLOC.REG.BT"(%size) <{pipe = 0 : i64, seg = 0 : i64}> : (i64) -> i64
  // CHECK: call void @llvm.hivm.BUF.FREE.REG.BT(i64 %[[ADDR]], i64 %{{.*}}, i64 0)
  "bmu.intr.hivm.BUF.FREE.REG.BT"(%0, %size) <{pipe = 0 : i64}> : (i64, i64) -> ()
  llvm.return
}

// -----

// CHECK-LABEL: define void @test_segm
llvm.func @test_segm(%val: i64) {
  // CHECK: call void @llvm.hivm.SET.BMU.SEGM.UB(i64 %{{.*}})
  "bmu.intr.hivm.SET.BMU.SEGM.UB"(%val) : (i64) -> ()
  // CHECK: %[[SEGM:.*]] = call i64 @llvm.hivm.GET.BMU.SEGM.L0C()
  %0 = "bmu.intr.hivm.GET.BMU.SEGM.L0C"() : () -> i64
  llvm.return
}
