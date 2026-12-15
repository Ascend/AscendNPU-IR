// RUN: rm -rf %t && mkdir -p %t && cd %t && bishengir-opt %s -hacc-append-device-spec=target=Ascend910B1 -hivm-plan-memory=enable-memory-display=true -o /dev/null && FileCheck %s < memory_info.json
// RUN: rm -rf %t && mkdir -p %t && cd %t && bishengir-opt %s -hacc-append-device-spec=target=Ascend950PR_950z -hivm-plan-memory=enable-memory-display=true -o /dev/null && FileCheck %s < memory_info.json

// CHECK: "KernelName": "test_memory_display_dedup"
// CHECK: "memory_info_array": [
// Both inplace-merged buffers in rootStorageEntry must be emitted once.
// CHECK: "buffer": "{{.*}}memref<64xf16, #hivm.address_space<ub>>"
// CHECK: "buffer": "{{.*}}memref<64xf16, #hivm.address_space<ub>>"
// Multi-buffered alloc must be emitted only once with both ping/pong offsets.
// CHECK: "buffer": "{{.*}}memref<128xf16, #hivm.address_space<ub>>"
// CHECK: "offset": [
// CHECK-NEXT: {{[0-9]+}},
// CHECK-NEXT: {{[0-9]+}}
// CHECK-NOT: memref<128xf16
// CHECK: "scope": "ub"
// CHECK: "status": "success"

module {
  func.func @test_memory_display_dedup(
      %gm_s_in : memref<64xf16, #hivm.address_space<gm>>,
      %gm_s_out : memref<64xf16, #hivm.address_space<gm>>,
      %gm_m_in : memref<128xf16, #hivm.address_space<gm>>,
      %gm_m_out : memref<128xf16, #hivm.address_space<gm>>) {
    %root_in = memref.alloc() : memref<64xf16, #hivm.address_space<ub>>
    %root_out = memref.alloc() : memref<64xf16, #hivm.address_space<ub>>
    hivm.hir.load ins(%gm_s_in : memref<64xf16, #hivm.address_space<gm>>)
                  outs(%root_in : memref<64xf16, #hivm.address_space<ub>>)
    hivm.hir.vadd ins(%root_in, %root_in : memref<64xf16, #hivm.address_space<ub>>,
                      memref<64xf16, #hivm.address_space<ub>>)
                  outs(%root_out : memref<64xf16, #hivm.address_space<ub>>)
    hivm.hir.store ins(%root_out : memref<64xf16, #hivm.address_space<ub>>)
                   outs(%gm_s_out : memref<64xf16, #hivm.address_space<gm>>)

    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c4 = arith.constant 4 : index
    scf.for %i = %c0 to %c4 step %c1 {
      %mb = memref.alloc() : memref<128xf16, #hivm.address_space<ub>>
      annotation.mark %mb {hivm.multi_buffer = 2 : i32} : memref<128xf16, #hivm.address_space<ub>>
      hivm.hir.load ins(%gm_m_in : memref<128xf16, #hivm.address_space<gm>>)
                    outs(%mb : memref<128xf16, #hivm.address_space<ub>>)
      hivm.hir.store ins(%mb : memref<128xf16, #hivm.address_space<ub>>)
                     outs(%gm_m_out : memref<128xf16, #hivm.address_space<gm>>)
    }
    return
  }
}
