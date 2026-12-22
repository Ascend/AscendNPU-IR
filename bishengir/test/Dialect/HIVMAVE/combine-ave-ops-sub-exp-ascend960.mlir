// RUN: bishengir-opt -hacc-append-device-spec=target=Ascend960 -combine-ave-ops %s -split-input-file | FileCheck %s

// Only Ascend950 mis-evaluates the zero-minuend vexpdif form; Ascend960 keeps
// the existing fusion.
// CHECK-LABEL: func.func @sub_exp_zero_splat_ascend960
// CHECK: ave.hir.vexpdif
module attributes {hacc.target = #hacc.target<"Ascend960">} {
  func.func @sub_exp_zero_splat_ascend960(%x: vector<64xf32>) -> vector<64xf32> {
    %mask = ave.hir.pge <ALL> : vector<64xi1>
    %zero = arith.constant dense<0.0> : vector<64xf32>
    %sub = ave.hir.vsub %zero, %x, %mask : vector<64xf32>, vector<64xi1>
    %exp = ave.hir.vexp %sub, %mask : vector<64xf32>, vector<64xi1>
    return %exp : vector<64xf32>
  }
}
