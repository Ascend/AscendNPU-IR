// RUN: bishengir-translate -mlir-to-llvmir %s | FileCheck %s

// By translation time the MIX kernel has already been split and every
// device function carries the authoritative hivm.func_core_type attribute,
// which alone determines the -cube/-vec core suffix appended to the
// function's target-cpu. Only dav-920r1 is suffixed; other targets (e.g.
// dav-c310) keep their bare target-cpu.

module attributes {hivm.module_core_type = #hivm.module_core_type<MIX>} {
  // AIC copy of a MIX kernel.
  // CHECK: define void @mix_kernel_mix_aic() #[[AIC:[0-9]+]] {
  llvm.func @mix_kernel_mix_aic() attributes {hivm.func_core_type = #hivm.func_core_type<AIC>, hivm_regbaseintrins.target = #hivm_regbaseintrins.target<"dav-920r1">} {
    llvm.return
  }

  // The attribute also covers outlined helpers whose names no longer end
  // with the SplitMixKernel suffix.
  // CHECK: define void @mix_kernel_mix_aiv_outlined_vf_0() #[[AIV:[0-9]+]] {
  llvm.func @mix_kernel_mix_aiv_outlined_vf_0() attributes {hivm.func_core_type = #hivm.func_core_type<AIV>, hivm_regbaseintrins.target = #hivm_regbaseintrins.target<"dav-920r1">} {
    llvm.return
  }

  // A5 targets are not suffixed and keep the bare target-cpu.
  // CHECK: define void @simt_kernel() #[[A5:[0-9]+]] {
  llvm.func @simt_kernel() attributes {hivm.func_core_type = #hivm.func_core_type<AIV>, hivm_regbaseintrins.target = #hivm_regbaseintrins.target<"dav-c310">} {
    llvm.return
  }

  // No core-type attribute: keep the bare target.
  // CHECK: define void @other_func() #[[PLAIN:[0-9]+]] {
  llvm.func @other_func() attributes {hivm_regbaseintrins.target = #hivm_regbaseintrins.target<"dav-920r1">} {
    llvm.return
  }
}

// CHECK-DAG: attributes #[[AIC]] = { "target-cpu"="dav-920r1-cube" "target-features"="+dav-920r1-cube" }
// CHECK-DAG: attributes #[[AIV]] = { "target-cpu"="dav-920r1-vec" "target-features"="+dav-920r1-vec" }
// CHECK-DAG: attributes #[[A5]] = { "target-cpu"="dav-c310" "target-features"="+dav-c310" }
// CHECK-DAG: attributes #[[PLAIN]] = { "target-cpu"="dav-920r1" "target-features"="+dav-920r1" }
