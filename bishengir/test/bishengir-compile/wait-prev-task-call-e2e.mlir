// REQUIRES: hivmc
// UNSUPPORTED: bishengir_published
//
// End-to-end check for the call-based wait_prev_task interface on Ascend960:
//   bishengir input (func.call) -> HFusion/ConvertToHIVM -> hivm.hir.wait_prev_task
//   -> llvm.hivm.WAIT.PREV.TASK -> bisheng backend (with --early-start-enable=false).
//
// RUN: mkdir -p %t.d
// RUN: bishengir-compile %s --target=Ascend960 -enable-hfusion-compile=false \
// RUN:   -enable-hivm-compile=true --save-temps=%t.d -o %t.d/out.o
// RUN: FileCheck --input-file=%t.d/module.hivm.opt.mlir %s --check-prefix=HIVM
// RUN: FileCheck --input-file=%t.d/out.ll %s --check-prefix=LLVM

// HIVM-LABEL: func.func @k
// HIVM: hivm.hir.wait_prev_task[{{.*}}] : i64
// LLVM: call void @llvm.hivm.WAIT.PREV.TASK(i64 1)

func.func private @hivm_wait_prev_task(i64)

func.func @k(%arg0: memref<8xf32, #hivm.address_space<gm>>)
    attributes {hacc.function_kind = #hacc.function_kind<DEVICE>} {
  %c1 = arith.constant 1 : i64
  func.call @hivm_wait_prev_task(%c1) : (i64) -> ()
  return
}
