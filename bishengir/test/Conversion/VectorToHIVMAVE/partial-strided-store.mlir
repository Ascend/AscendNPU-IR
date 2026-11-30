// RUN: split-file %s %t
// RUN: bishengir-opt %t/stores.mlir -hacc-append-device-spec=target=Ascend960DT_968B7 -convert-vector-to-hivmave -canonicalize | FileCheck %s --check-prefixes=COMMON,NATIVE
// RUN: bishengir-opt %t/stores.mlir -hacc-append-device-spec=target=Ascend950PR_9579 -convert-vector-to-hivmave -canonicalize | FileCheck %s --check-prefixes=COMMON,LEGACY
// RUN: bishengir-opt %t/stores.mlir -hacc-append-device-spec=target=Ascend910_9391 -convert-vector-to-hivmave -canonicalize | FileCheck %s --check-prefixes=COMMON,LEGACY
// RUN: bishengir-opt %t/overflow.mlir -hacc-append-device-spec=target=Ascend960DT_968B7 -convert-vector-to-hivmave -verify-diagnostics

//--- stores.mlir
// Store a transposed column of eight floats into a pitched buffer. Both the
// runtime base and the inactive lanes above the first eight must survive.
// COMMON-LABEL: func.func @transpose_column(
// NATIVE-DAG: %[[STEP:.+]] = arith.constant 8 : i32
// NATIVE: %[[MASK:.+]] = ave.hir.pge <VL8> : vector<64xi1>
// NATIVE: %[[LANE:.+]] = ave.hir.vci
// NATIVE: %[[OFFSET:.+]] = ave.hir.vmuls %[[LANE]], %[[STEP]], %[[MASK]]
// NATIVE: ave.hir.vscatter %arg0[%arg2] [%[[OFFSET]]], %[[MASK]]
// LEGACY: ave.hir.masked_store <NORM_B32>
func.func @transpose_column(%dst: memref<?xf32, strided<[8], offset: ?>, #hivm.address_space<ub>>, %value: vector<8xf32>, %base: index) {
  vector.transfer_write %value, %dst[%base] {in_bounds = [true]} : vector<8xf32>, memref<?xf32, strided<[8], offset: ?>, #hivm.address_space<ub>>
  return
}

// COMMON-LABEL: func.func @dense(
// COMMON: ave.hir.masked_store <NORM_B32>
func.func @dense(%dst: memref<?xf32, #hivm.address_space<ub>>, %value: vector<8xf32>, %base: index) {
  vector.transfer_write %value, %dst[%base] {in_bounds = [true]} : vector<8xf32>, memref<?xf32, #hivm.address_space<ub>>
  return
}

// COMMON-LABEL: func.func @full_register(
// NATIVE: %[[P:.+]] = ave.hir.pge <ALL> : vector<128xi1>
// NATIVE: ave.hir.vscatter %arg0[%arg2] {{.*}}, %[[P]]
// LEGACY: ave.hir.masked_store <NORM_B16>
func.func @full_register(%dst: memref<?xf16, strided<[16]>, #hivm.address_space<ub>>, %value: vector<128xf16>, %base: index) {
  vector.transfer_write %value, %dst[%base] {in_bounds = [true]} : vector<128xf16>, memref<?xf16, strided<[16]>, #hivm.address_space<ub>>
  return
}

//--- overflow.mlir
func.func @halfword_span(%dst: memref<?xf16, strided<[9363]>, #hivm.address_space<ub>>, %value: vector<8xf16>, %base: index) {
  // expected-error @+2 {{strided UB store element offset exceeds the unsigned 16-bit scatter index}}
  // expected-error @+1 {{failed to legalize operation 'vector.transfer_write'}}
  vector.transfer_write %value, %dst[%base] {in_bounds = [true]} : vector<8xf16>, memref<?xf16, strided<[9363]>, #hivm.address_space<ub>>
  return
}
