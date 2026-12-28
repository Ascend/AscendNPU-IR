// Deliberately overflow UB so PlanMemory reports the effective SIMT budget
// in bits. Out-of-range CLI values must instead fail its range check.
// DEFINE: %{compile} = not bishengir-compile %s --use-pipeline-version=1 --enable-hfusion-compile=false --enable-hivm-compile=true --disable-ffts --enable-static-bare-ptr -o %t.o
// DEFINE: %{compile-v2} = not bishengir-compile %s --use-pipeline-version=2 --enable-hfusion-compile=false --enable-hivm-compile=true --disable-ffts --enable-static-bare-ptr -o %t.o
// RUN: %{compile-v2} --target=Ascend960 2>&1 | FileCheck %s --check-prefix=A6
// RUN: %{compile-v2} --target=Ascend960 --simt-vf-dynamic-size=288 2>&1 | FileCheck %s --check-prefix=V2-EXPLICIT
// RUN: %{compile-v2} --target=Ascend960 --simt-vf-dynamic-size=216 2>&1 | FileCheck %s --check-prefix=BELOW-MIN
// RUN: %{compile-v2} --target=Ascend960 --simt-vf-dynamic-size=255 2>&1 | FileCheck %s --check-prefix=LOW
// V2-EXPLICIT: ub overflow, requires {{[0-9]+}} bits while 2359296 bits available!
// RUN: %{compile} --target=Ascend950PR_9579 2>&1 | FileCheck %s --check-prefix=A5
// RUN: %{compile} --target=Ascend950PR_9579 --simt-vf-dynamic-size=128 2>&1 | FileCheck %s --check-prefix=A5-MIN
// RUN: %{compile} --target=Ascend960 2>&1 | FileCheck %s --check-prefix=A6
// RUN: %{compile} --target=Ascend960DT_968B7 --simt-vf-dynamic-size=216 2>&1 | FileCheck %s --check-prefix=BELOW-MIN
// RUN: %{compile} --target=Ascend960 --simt-vf-dynamic-size=256 2>&1 | FileCheck %s --check-prefix=A6-MIN
// RUN: %{compile} --target=Ascend960 --simt-vf-dynamic-size=255 2>&1 | FileCheck %s --check-prefix=LOW
// RUN: %{compile} --target=Ascend960 --simt-vf-dynamic-size=345 2>&1 | FileCheck %s --check-prefix=HIGH

// A5: ub overflow, requires {{[0-9]+}} bits while 1769472 bits available!
// A5-MIN: ub overflow, requires {{[0-9]+}} bits while 1048576 bits available!
// A6: ub overflow, requires {{[0-9]+}} bits while 2818048 bits available!
// A6-MIN: ub overflow, requires {{[0-9]+}} bits while 2097152 bits available!
// BELOW-MIN: SimtVFDynamicSize have to in range [256, 344], but got 216!
// LOW: SimtVFDynamicSize have to in range [256, 344], but got 255!
// HIGH: SimtVFDynamicSize have to in range [256, 344], but got 345!

!gm = memref<262144xf16, #hivm.address_space<gm>>
!ub = memref<262144xf16, #hivm.address_space<ub>>
func.func @simt_budget(%src: !gm, %out: !gm)
    attributes {hacc.entry, hacc.function_kind = #hacc.function_kind<DEVICE>,
                hivm.func_core_type = #hivm.func_core_type<AIV>,
                hivm.vf_mode = #hivm.vf_mode<MIX>} {
  %tile = memref.alloc() : !ub
  hivm.hir.load ins(%src : !gm) outs(%tile : !ub)
  hivm.hir.store ins(%tile : !ub) outs(%out : !gm)
  return
}
