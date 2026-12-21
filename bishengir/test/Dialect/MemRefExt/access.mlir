// RUN: bishengir-opt %s -mlir-print-op-generic | bishengir-opt | FileCheck %s --check-prefix=PRINT
// RUN: bishengir-opt %s -cse -canonicalize | FileCheck %s --check-prefix=OPT

// On SSBUF, an unused ordinary load can be removed. Both volatile reads of
// the same location must survive even when their results are unused.
// PRINT-LABEL: func.func @ssbuf
// PRINT: memref_ext.load %[[MEM:.*]][] : memref<i32, #hivm.address_space<ssbuf>>
// PRINT-NEXT: %{{.*}} = memref_ext.load volatile %[[MEM]][]
// PRINT-NEXT: %{{.*}} = memref_ext.load volatile %[[MEM]][]
// PRINT-LABEL: func.func @stores
// PRINT: memref_ext.store %[[VAL:.*]], %[[BUF:.*]][] : memref<i32, #hivm.address_space<ssbuf>>
// PRINT-NEXT: memref_ext.store volatile %[[VAL]], %[[BUF]][]
// OPT-LABEL: func.func @ssbuf
// OPT-NOT: memref_ext.load %
// OPT: memref_ext.load volatile %[[MEM:.*]][] : memref<i32, #hivm.address_space<ssbuf>>
// OPT-NEXT: %{{.*}} = memref_ext.load volatile %[[MEM]][]
// OPT-NEXT: return
func.func @ssbuf(%mem: memref<i32, #hivm.address_space<ssbuf>>) {
  %unused = memref_ext.load %mem[] : memref<i32, #hivm.address_space<ssbuf>>
  %a = memref_ext.load volatile %mem[] : memref<i32, #hivm.address_space<ssbuf>>
  %b = memref_ext.load volatile %mem[] : memref<i32, #hivm.address_space<ssbuf>>
  return
}

func.func @stores(%mem: memref<i32, #hivm.address_space<ssbuf>>, %value: i32) {
  memref_ext.store %value, %mem[] : memref<i32, #hivm.address_space<ssbuf>>
  memref_ext.store volatile %value, %mem[] : memref<i32, #hivm.address_space<ssbuf>>
  return
}
