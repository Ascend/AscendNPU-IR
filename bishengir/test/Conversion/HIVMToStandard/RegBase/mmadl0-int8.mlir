// RUN: bishengir-opt %s -convert-hivm-to-std -canonicalize -cse | FileCheck %s
// RUN: sed 's/ENABLED_WITH_UPDATE/RESERVED/g' %s | not bishengir-opt -convert-hivm-to-std 2>&1 | FileCheck %s --check-prefix=FLAG
// RUN: sed 's/constant 64 : index/constant 48 : index/g' %s | not bishengir-opt -convert-hivm-to-std 2>&1 | FileCheck %s --check-prefix=K
// RUN: sed 's/k_part_actual = 64/k_part_actual = 63/g' %s | not bishengir-opt -convert-hivm-to-std 2>&1 | FileCheck %s --check-prefix=TAIL
// RUN: sed 's/x16xi32/x16xf32/g' %s | not bishengir-opt -convert-hivm-to-std 2>&1 | FileCheck %s --check-prefix=ACC
// RUN: sed 's/, is_transposed = true//g;s/m = 32}/m = 16}/g' %s | not bishengir-opt -convert-hivm-to-std 2>&1 | FileCheck %s --check-prefix=N
// N: 'hivm.hir.l12l0' op requires N to be a multiple of 32 for non-transposed i8 copies to cb
// FLAG: 'hivm.hir.mmadL0' op does not support the RESERVED unit flag mode
// K: 'hivm.hir.mmadL0' op requires K to be a multiple of 32 for i8 inputs, got 48
// TAIL: 'hivm.hir.l12l0' op requires one full K tile with K divisible by 32 for i8 elements
// ACC: 'hivm.hir.mmadL0' op requires an i32 accumulator for i8 inputs

module attributes {hacc.target = #hacc.target<"Ascend950PR_9589">} {
  // CHECK-LABEL: func.func @copy_i8
  func.func @copy_i8(%src: memref<2x4x16x32xi8, #hivm.address_space<cbuf>>,
                     %a: memref<2x2x16x32xi8, #hivm.address_space<ca>>,
                     %b: memref<2x2x16x32xi8, #hivm.address_space<cb>>) {
    // CHECK: call @l12l0_cbuf_to_ca_int8_t(
    hivm.hir.l12l0 ins(%src : memref<2x4x16x32xi8, #hivm.address_space<cbuf>>)
      outs(%a : memref<2x2x16x32xi8, #hivm.address_space<ca>>)
      {k_part_idx = 0, k_part = 64, k_part_ceil = 64, k_part_loop = 1, k_part_actual = 64, m = 32}
    // CHECK: call @l12l0_cbuf_to_cb_int8_t_transpose(
    hivm.hir.l12l0 ins(%src : memref<2x4x16x32xi8, #hivm.address_space<cbuf>>)
      outs(%b : memref<2x2x16x32xi8, #hivm.address_space<cb>>)
      {k_part_idx = 0, k_part = 64, k_part_ceil = 64, k_part_loop = 1, k_part_actual = 64, m = 32, is_transposed = true}
    return
  }

  // CHECK-LABEL: func.func @mmad_i8
  func.func @mmad_i8(%a: memref<2x2x16x32xi8, #hivm.address_space<ca>>,
                     %b: memref<2x2x16x32xi8, #hivm.address_space<cb>>,
                     %c: memref<2x2x16x16xi32, #hivm.address_space<cc>>) {
    %mn = arith.constant 32 : index
    %k = arith.constant 64 : index
    %false = arith.constant false
    %true = arith.constant true
    // CHECK-DAG: %[[ZERO:.*]] = arith.constant 0 : i64
    // CHECK-DAG: %[[ONE:.*]] = arith.constant 1 : i64
    // CHECK-DAG: %[[TWO:.*]] = arith.constant 2 : i64
    // CHECK-DAG: %[[THREE:.*]] = arith.constant 3 : i64
    // CHECK: call @mmadl0_int8_t_to_int32_t({{.*}}, %[[ONE]], %[[ZERO]])
    hivm.hir.mmadL0 ins(%a, %b, %mn, %k, %mn, %false, %false, %true :
      memref<2x2x16x32xi8, #hivm.address_space<ca>>, memref<2x2x16x32xi8, #hivm.address_space<cb>>, index, index, index, i1, i1, i1)
      outs(%c : memref<2x2x16x16xi32, #hivm.address_space<cc>>)
    // CHECK: call @mmadl0_int8_t_to_int32_t({{.*}}, %[[ZERO]], %[[TWO]])
    hivm.hir.mmadL0 ins(%a, %b, %mn, %k, %mn, %false, %false, %false :
      memref<2x2x16x32xi8, #hivm.address_space<ca>>, memref<2x2x16x32xi8, #hivm.address_space<cb>>, index, index, index, i1, i1, i1)
      outs(%c : memref<2x2x16x16xi32, #hivm.address_space<cc>>)
      unit_flag_mode([#hivm.unit_flag<ENABLED_WITHOUT_UPDATE>])
    // CHECK: call @mmadl0_int8_t_to_int32_t({{.*}}, %[[ZERO]], %[[THREE]])
    hivm.hir.mmadL0 ins(%a, %b, %mn, %k, %mn, %false, %false, %false :
      memref<2x2x16x32xi8, #hivm.address_space<ca>>, memref<2x2x16x32xi8, #hivm.address_space<cb>>, index, index, index, i1, i1, i1)
      outs(%c : memref<2x2x16x16xi32, #hivm.address_space<cc>>)
      unit_flag_mode([#hivm.unit_flag<ENABLED_WITH_UPDATE>])
    return
  }
}
