// REQUIRES: enable_triton_ir_compiless, enable-lir-compile
// RUN: mkdir -p %t.positive %t.negative
// RUN: bishengir-compile %S/Inputs/request-warp-layout-positive.ttir --target=Ascend950 --custom-aic-number=28 --custom-aiv-number=56 --enable-hivm-compile=false --enable-triton-ir-compile --pure-simt --num-warps=2 --threads-per-warp=32 --shared-mem-dynamic-size=122880 --enable-auto-blockify-loop --super-block-factor=8 --triton-metadata-output=%t.positive.json --save-temps=%t.positive -o %t.positive/kernel.o > %t.positive.log 2>&1
// RUN: FileCheck %s --check-prefix=POSITIVE < %t.positive/kernel.ll
// RUN: FileCheck %s --check-prefix=ONE-WARP < %t.positive.json
// RUN: bishengir-compile %s --target=Ascend950 --custom-aic-number=28 --custom-aiv-number=56 --enable-hivm-compile=false --enable-triton-ir-compile --pure-simt --num-warps=2 --threads-per-warp=32 --shared-mem-dynamic-size=122880 --enable-auto-blockify-loop --super-block-factor=8 --triton-metadata-output=%t.negative.json --save-temps=%t.negative -o %t.negative/kernel.o > %t.negative.log 2>&1
// RUN: FileCheck %s --check-prefix=NEGATIVE --implicit-check-not=_bishengir_guarded_native_u32_remainder < %t.negative/kernel.ll
// RUN: FileCheck %s --check-prefix=TWO-WARP < %t.negative.json
// RUN: %python %S/Inputs/request-warp-layout-rejections.py --compiler bishengir-compile --input %S/Inputs/request-warp-layout-positive.ttir --output-dir %t.rejections -- --target=Ascend950 --custom-aic-number=28 --custom-aiv-number=56 --enable-hivm-compile=false --enable-triton-ir-compile --pure-simt --num-warps=2 --threads-per-warp=32 --shared-mem-dynamic-size=122880 --enable-auto-blockify-loop --super-block-factor=8

// The synthetic fixture contains both supported selection idioms and uses
// 128 lanes in each stage. The unrelated single-store module below and sampler near misses
// keep their original two-warp lowering.

// POSITIVE: define internal {{.*}}@_bishengir_guarded_native_u32_remainder
// POSITIVE: urem i32
// ONE-WARP: "num_warps":{{ *}}1

// NEGATIVE: @unrelated_program(
// TWO-WARP: "num_warps":{{ *}}2

module attributes {hacc.target = #hacc.target<"Ascend950PR_9579">} {
  tt.func public @unrelated_program(%out: !tt.ptr<i32> {tt.divisibility = 16 : i32}) {
    %id = tt.get_program_id x : i32
    %ptr = tt.addptr %out, %id : !tt.ptr<i32>, i32
    tt.store %ptr, %id : !tt.ptr<i32>
    tt.return
  }
}
