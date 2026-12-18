// REQUIRES: enable_triton_ir_compiless, enable-lir-compile
// RUN: mkdir -p %t.sbf16 %t.sbf64 %t.nw2 %t.nw4
// 1. Single-warp SBF=16 compiles cleanly within --simt-stack-limit=1152 and honors num_warps=1.
// RUN: bishengir-compile %S/Inputs/simt-collective-sampler-2048.ttir --target=Ascend950 --custom-aic-number=28 --custom-aiv-number=56 --enable-hivm-compile=false --enable-triton-ir-compile --pure-simt --num-warps=1 --threads-per-warp=32 --shared-mem-dynamic-size=122880 --enable-auto-blockify-loop --super-block-factor=16 --simt-stack-limit=1152 --triton-metadata-output=%t.sbf16.json --save-temps=%t.sbf16 -o %t.sbf16/kernel.o
// RUN: FileCheck %s --check-prefix=ONE-WARP < %t.sbf16.json
// 2. High-occupancy autotuner directive SBF=64 (16-VGPR cap per warp) ALSO compiles cleanly within --simt-stack-limit=1152 thanks to TTGIR collective strip-mining (untiled spills 1232 B > 1152 B).
// RUN: bishengir-compile %S/Inputs/simt-collective-sampler-2048.ttir --target=Ascend950 --custom-aic-number=28 --custom-aiv-number=56 --enable-hivm-compile=false --enable-triton-ir-compile --pure-simt --num-warps=1 --threads-per-warp=32 --shared-mem-dynamic-size=122880 --enable-auto-blockify-loop --super-block-factor=64 --simt-stack-limit=1152 --triton-metadata-output=%t.sbf64.json --save-temps=%t.sbf64 -o %t.sbf64/kernel.o
// RUN: FileCheck %s --check-prefix=ONE-WARP < %t.sbf64.json
// 3. Explicit multi-warp directives (num_warps=2 and num_warps=4) are strictly honored without compiler overrides.
// RUN: bishengir-compile %S/Inputs/simt-collective-sampler-2048.ttir --target=Ascend950 --custom-aic-number=28 --custom-aiv-number=56 --enable-hivm-compile=false --enable-triton-ir-compile --pure-simt --num-warps=2 --threads-per-warp=32 --shared-mem-dynamic-size=122880 --enable-auto-blockify-loop --super-block-factor=8 --triton-metadata-output=%t.nw2.json --save-temps=%t.nw2 -o %t.nw2/kernel.o
// RUN: FileCheck %s --check-prefix=TWO-WARP < %t.nw2.json
// RUN: bishengir-compile %s --target=Ascend950 --custom-aic-number=28 --custom-aiv-number=56 --enable-hivm-compile=false --enable-triton-ir-compile --pure-simt --num-warps=4 --threads-per-warp=32 --shared-mem-dynamic-size=122880 --enable-auto-blockify-loop --super-block-factor=1 --triton-metadata-output=%t.nw4.json --save-temps=%t.nw4 -o %t.nw4/kernel.o
// RUN: FileCheck %s --check-prefix=FOUR-WARP < %t.nw4.json

// ONE-WARP: "num_warps":{{ *}}1
// TWO-WARP: "num_warps":{{ *}}2
// FOUR-WARP: "num_warps":{{ *}}4

module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  tt.func public @escaping_scan_keeps_four_warps(
      %in: !tt.ptr<f32> {tt.divisibility = 16 : i32},
      %out: !tt.ptr<f32> {tt.divisibility = 16 : i32}) {
    %offs = tt.make_range {end = 2048 : i32, start = 0 : i32} : tensor<2048xi32>
    %in_splat = tt.splat %in : !tt.ptr<f32> -> tensor<2048x!tt.ptr<f32>>
    %in_ptrs = tt.addptr %in_splat, %offs : tensor<2048x!tt.ptr<f32>>, tensor<2048xi32>
    %vals = tt.load %in_ptrs : tensor<2048x!tt.ptr<f32>>
    %cdf = "tt.scan"(%vals) <{axis = 0 : i32, reverse = false}> ({
    ^bb0(%a: f32, %b: f32):
      %s = arith.addf %a, %b : f32
      tt.scan.return %s : f32
    }) : (tensor<2048xf32>) -> tensor<2048xf32>
    %out_splat = tt.splat %out : !tt.ptr<f32> -> tensor<2048x!tt.ptr<f32>>
    %out_ptrs = tt.addptr %out_splat, %offs : tensor<2048x!tt.ptr<f32>>, tensor<2048xi32>
    tt.store %out_ptrs, %cdf : tensor<2048x!tt.ptr<f32>>
    tt.return
  }
}
