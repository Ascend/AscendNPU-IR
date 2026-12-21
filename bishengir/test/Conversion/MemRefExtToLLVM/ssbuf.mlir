// RUN: bishengir-opt %s --canonicalize --cse --loop-invariant-code-motion | FileCheck %s --check-prefix=VOL
// RUN: bishengir-opt %s --canonicalize --cse --loop-invariant-code-motion --expand-strided-metadata --lower-affine --convert-scf-to-cf --convert-hivm-to-llvm --convert-memref-ext-to-llvm --reconcile-unrealized-casts | FileCheck %s --implicit-check-not=builtin.unrealized_conversion_cast

// A polling read stays in the loop and cannot merge with an adjacent read.
// Element indices and nonzero memref offsets must survive LLVM conversion.
// CHECK-LABEL: llvm.func @poll(
// CHECK: llvm.inttoptr {{.*}} to !llvm.ptr<11>
// CHECK: llvm.store %{{.*}} : i32, !llvm.ptr<11>
// CHECK: llvm.store volatile {{.*}} : i32, !llvm.ptr<11>
// CHECK: llvm.cond_br
// CHECK: llvm.load volatile {{.*}} : !llvm.ptr<11> -> i64
// CHECK: llvm.load volatile {{.*}} : !llvm.ptr<11> -> i64
// CHECK: llvm.add
// VOL-LABEL: func.func @poll(
// VOL: scf.for
// VOL-COUNT-2: memref_ext.load volatile
// VOL: scf.yield
module {
  func.func @poll(%n: index, %initial: i64) -> i64 {
    %addr = arith.constant 64 : i64
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %word = arith.constant 7 : i32
    %words = hivm.hir.pointer_cast(%addr) : memref<4xi32, #hivm.address_space<ssbuf>>
    %pairs = hivm.hir.pointer_cast(%addr) : memref<2xi64, #hivm.address_space<ssbuf>>
    %slot = memref.subview %words[2] [1] [1] : memref<4xi32, #hivm.address_space<ssbuf>> to memref<1xi32, strided<[1], offset: 2>, #hivm.address_space<ssbuf>>
    memref_ext.store %word, %words[%c0] : memref<4xi32, #hivm.address_space<ssbuf>>
    memref_ext.store volatile %word, %slot[%c0] : memref<1xi32, strided<[1], offset: 2>, #hivm.address_space<ssbuf>>
    %result = scf.for %i = %c0 to %n step %c1 iter_args(%sum = %initial) -> i64 {
      %a = memref_ext.load volatile %pairs[%c1] : memref<2xi64, #hivm.address_space<ssbuf>>
      %b = memref_ext.load volatile %pairs[%c1] : memref<2xi64, #hivm.address_space<ssbuf>>
      %next = arith.addi %a, %b : i64
      scf.yield %next : i64
    }
    return %result : i64
  }
}
