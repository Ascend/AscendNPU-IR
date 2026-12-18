// RUN: not bishengir-opt %s -hacc-append-device-spec=target=Ascend910B1 \
// RUN:     -convert-hivm-to-std -convert-hivm-to-llvm 2>&1 | FileCheck %s

// RUN: not bishengir-opt %s -hacc-append-device-spec=target=Ascend960 \
// RUN:     -convert-hivm-to-std 2>&1 | FileCheck %s

// Device templates are supplied only for dav-c310. Neither an older
// memory-based target nor a newer register-based target can call them.
// CHECK: error: failed to legalize operation 'hivm.hir.pbarrier_arrive' that was explicitly marked illegal

module attributes {hivm.module_core_type = #hivm.module_core_type<MIX>} {
  func.func @pbarrier_on_membase(%bars: memref<?xi32, strided<[16]>>,
                                 %idx: index)
      attributes {hivm.func_core_type = #hivm.func_core_type<AIV>} {
    hivm.hir.pbarrier_arrive %bars[%idx] : memref<?xi32, strided<[16]>>
    return
  }
}
