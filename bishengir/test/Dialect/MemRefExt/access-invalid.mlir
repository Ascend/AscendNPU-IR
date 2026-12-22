// RUN: bishengir-opt %s -verify-diagnostics

func.func @bad_load_rank(%m: memref<?xi32>) -> i32 {
  // expected-error@+1 {{expected one index per memref dimension}}
  %v = memref_ext.load %m[] : memref<?xi32>
  return %v : i32
}
