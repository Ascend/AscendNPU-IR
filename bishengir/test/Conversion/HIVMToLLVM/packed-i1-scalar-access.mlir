// RUN: bishengir-opt %s -split-input-file -convert-hivm-to-llvm -canonicalize -cse -reconcile-unrealized-casts | FileCheck %s
// RUN: sed 's/Ascend950/Ascend910B1/g' %s | bishengir-opt -split-input-file -convert-hivm-to-llvm -canonicalize -cse -reconcile-unrealized-casts | FileCheck %s
// RUN: sed 's/Ascend950/Ascend910_9362/g' %s | bishengir-opt -split-input-file -convert-hivm-to-llvm -canonicalize -cse -reconcile-unrealized-casts | FileCheck %s

module attributes {hacc.target = #hacc.target<"Ascend950">} {
  // The dynamic descriptor offset and both index/stride products form one bit position.
  // CHECK-LABEL: llvm.func @read_bit
  // CHECK: [[D0:%[0-9]+]] = llvm.mul %arg7, %arg5
  // CHECK: [[A:%[0-9]+]] = llvm.add %arg2, [[D0]]
  // CHECK: [[D1:%[0-9]+]] = llvm.mul %arg8, %arg6
  // CHECK: [[POS:%[0-9]+]] = llvm.add [[A]], [[D1]]
  // CHECK: [[OFF:%[0-9]+]] = llvm.ashr [[POS]],
  // CHECK: [[PTR:%[0-9]+]] = llvm.getelementptr %arg1[{{ *}}[[OFF]]] : {{.*}}, i8
  // CHECK: [[LANE:%[0-9]+]] = llvm.and [[POS]],
  // CHECK: [[SHIFT:%[0-9]+]] = llvm.trunc [[LANE]] : i64 to i8
  // CHECK: [[BYTE:%[0-9]+]] = llvm.load [[PTR]] {{.*}}nontemporal{{.*}} -> i8
  // CHECK: [[SHIFTED:%[0-9]+]] = llvm.lshr [[BYTE]], [[SHIFT]]
  // CHECK: llvm.trunc [[SHIFTED]] : i8 to i1
  func.func @read_bit(%b: memref<?x?xi1, strided<[?, ?], offset: ?>, #hivm.address_space<ub>>, %i: index, %j: index) -> i1 {
    %v = memref.load %b[%i, %j] {nontemporal = true} : memref<?x?xi1, strided<[?, ?], offset: ?>, #hivm.address_space<ub>>
    return %v : i1
  }

  // A view starting at bit 7 crosses a byte boundary at index 1.
  // CHECK-LABEL: llvm.func @write_bit
  // CHECK-DAG: [[SEVEN:%[0-9]+]] = llvm.mlir.constant(7 : i64)
  // CHECK-DAG: [[THREE:%[0-9]+]] = llvm.mlir.constant(3 : i64)
  // CHECK: [[POS:%[0-9]+]] = llvm.add {{%[0-9]+}}, [[SEVEN]]
  // CHECK: [[OFF:%[0-9]+]] = llvm.ashr [[POS]], [[THREE]]
  // CHECK: [[PTR:%[0-9]+]] = llvm.getelementptr %arg1[{{ *}}[[OFF]]] : {{.*}}, i8
  // CHECK: [[LANE:%[0-9]+]] = llvm.and [[POS]], [[SEVEN]]
  // CHECK: [[SHIFT:%[0-9]+]] = llvm.trunc [[LANE]] : i64 to i8
  // CHECK: [[OLD:%[0-9]+]] = llvm.load [[PTR]] {{.*}} -> i8
  // CHECK: [[BYTE:%[0-9]+]] = llvm.freeze [[OLD]]
  // CHECK: [[MASK:%[0-9]+]] = llvm.shl {{.*}}, [[SHIFT]]
  // CHECK: [[INV:%[0-9]+]] = llvm.xor [[MASK]],
  // CHECK: [[CLEAR:%[0-9]+]] = llvm.and [[BYTE]], [[INV]]
  // CHECK: [[BITS:%[0-9]+]] = llvm.shl {{.*}}, [[SHIFT]]
  // CHECK: [[RESULT:%[0-9]+]] = llvm.or [[CLEAR]], [[BITS]]
  // CHECK: llvm.store [[RESULT]], [[PTR]] {{.*}}nontemporal
  func.func @write_bit(%b: memref<16xi1, strided<[1], offset: 7>, #hivm.address_space<ub>>, %i: index, %v: i1) {
    memref.store %v, %b[%i] {nontemporal = true} : memref<16xi1, strided<[1], offset: 7>, #hivm.address_space<ub>>
    return
  }

  // CHECK-LABEL: llvm.func @gm_bits
  // CHECK: llvm.load {{.*}} -> i1
  // CHECK: llvm.store {{.*}} : i1, !llvm.ptr<1>
  func.func @gm_bits(%b: memref<16xi1, #hivm.address_space<gm>>, %i: index, %v: i1) -> i1 {
    %old = memref.load %b[%i] : memref<16xi1, #hivm.address_space<gm>>
    memref.store %v, %b[%i] : memref<16xi1, #hivm.address_space<gm>>
    return %old : i1
  }

  // The general scalar rule is restricted to packed predicates.
  // CHECK-LABEL: llvm.func @ub_bytes
  // CHECK: llvm.load {{.*}} -> i8
  // CHECK: llvm.store {{.*}} : i8, !llvm.ptr<6>
  func.func @ub_bytes(%b: memref<16xi8, #hivm.address_space<ub>>, %i: index, %v: i8) -> i8 {
    %old = memref.load %b[%i] : memref<16xi8, #hivm.address_space<ub>>
    memref.store %v, %b[%i] : memref<16xi8, #hivm.address_space<ub>>
    return %old : i8
  }

  // SIMT lanes are outside the scalar AIV update rule.
  // CHECK-LABEL: llvm.func @simt_access
  // CHECK: llvm.load {{.*}} -> i1
  // CHECK: llvm.store {{.*}} : i1, !llvm.ptr<6>
  func.func @simt_access(%b: memref<16xi1, #hivm.address_space<ub>>, %i: index, %v: i1) -> i1 attributes {hivm_regbaseintrins.cconv = #hivm_regbaseintrins.simt_callable} {
    %old = memref.load %b[%i] : memref<16xi1, #hivm.address_space<ub>>
    memref.store %v, %b[%i] : memref<16xi1, #hivm.address_space<ub>>
    return %old : i1
  }
}

// -----

module attributes {hacc.target = #hacc.target<"Ascend960">} {
  // CHECK-LABEL: llvm.func @other_target
  // CHECK: llvm.load {{.*}} -> i1
  // CHECK: llvm.store {{.*}} : i1, !llvm.ptr<6>
  func.func @other_target(%b: memref<16xi1, #hivm.address_space<ub>>, %i: index, %v: i1) -> i1 {
    %old = memref.load %b[%i] : memref<16xi1, #hivm.address_space<ub>>
    memref.store %v, %b[%i] : memref<16xi1, #hivm.address_space<ub>>
    return %old : i1
  }
}
