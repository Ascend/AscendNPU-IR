// RUN: bishengir-opt %s -hacc-append-device-spec=target=Ascend950PR_9589 -convert-hivm-to-std | FileCheck %s

// PBarrier ops become calls to the C++ templates, matched by symbol name.
// `llvm.emit_c_interface` is what makes the linker look for
// _mlir_ciface_pbarrier_*.

module attributes {hivm.module_core_type = #hivm.module_core_type<MIX>} {
  // CHECK-LABEL: func.func @pbarrier_lowering
  func.func @pbarrier_lowering(%bars: memref<?xi32, strided<[16]>>, %idx: index,
                               %dyn: i32) -> i1
      attributes {hivm.func_core_type = #hivm.func_core_type<AIV>} {
    // A static threshold is materialized as a constant, since the template
    // signature always takes a value.
    // CHECK: %[[C20:.*]] = arith.constant 20 : i32

    // CHECK: call @pbarrier_arrive(%{{.*}}, %{{.*}}) :
    hivm.hir.pbarrier_arrive %bars[%idx] : memref<?xi32, strided<[16]>>

    // CHECK: call @pbarrier_wait(%{{.*}}, %{{.*}}, %[[C20]]) :
    hivm.hir.pbarrier_wait %bars[%idx], threshold = 20
              : memref<?xi32, strided<[16]>>

    // A dynamic threshold is forwarded as an operand.
    // CHECK: call @pbarrier_wait(%{{.*}}, %{{.*}}, %arg2) :
    hivm.hir.pbarrier_wait %bars[%idx], threshold = %dyn
              : memref<?xi32, strided<[16]>>

    // try_wait yields readiness, so the call's result replaces the op.
    // CHECK: %[[R:.*]] = call @pbarrier_try_wait(%{{.*}}, %{{.*}}, %[[C20]]) :
    %ready = hivm.hir.pbarrier_try_wait %bars[%idx], threshold = 20
              : memref<?xi32, strided<[16]>> -> i1

    // CHECK: return %[[R]] : i1
    return %ready : i1
  }

// CHECK-DAG: func.func private @pbarrier_arrive({{.*}}) attributes {{{.*}}hivm.func_core_type = #hivm.func_core_type<AIC_OR_AIV>{{.*}}llvm.emit_c_interface}
// CHECK-DAG: func.func private @pbarrier_wait({{.*}}, i32) attributes {{{.*}}hivm.func_core_type = #hivm.func_core_type<AIC_OR_AIV>{{.*}}llvm.emit_c_interface}
// CHECK-DAG: func.func private @pbarrier_try_wait({{.*}}, i32) -> i1 attributes {{{.*}}hivm.func_core_type = #hivm.func_core_type<AIC_OR_AIV>{{.*}}llvm.emit_c_interface}

  // CHECK-LABEL: func.func @from_workspace
  func.func @from_workspace(%buf: memref<?xi8>, %count: index, %idx: index)
      attributes {hivm.func_core_type = #hivm.func_core_type<AIC>} {
    // CHECK: memref.view
    // CHECK: memref.reinterpret_cast {{.*}}sizes: [%arg1], strides: [32]
    // CHECK: call @pbarrier_arrive
    %bars = hivm.hir.create_pbarriers from %buf, %count
              : from memref<?xi8> to memref<?xi32, strided<[32]>>
    hivm.hir.pbarrier_arrive %bars[%idx] : memref<?xi32, strided<[32]>>
    return
  }
}
