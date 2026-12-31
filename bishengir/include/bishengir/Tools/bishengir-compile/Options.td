//===- Options.td - BiShengIR Compile-related Options ---------*-tablegen-*-==//
//
// Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//    http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
//
//===----------------------------------------------------------------------===//

#ifndef BISHENGIR_TOOLS_BISHENGIR_COMPILE_OPTIONS_TD
#define BISHENGIR_TOOLS_BISHENGIR_COMPILE_OPTIONS_TD

include "bishengir/Tools/ConfigOptions/Options.td"

class BiShengIRCompileOpt<
  string desc,
  string ty,
  string defaultVal
> : Option {
  let description = desc;
  let type = ty;
  let defaultValue = defaultVal;
  string compileConfigName = "BiShengIRCompileMainConfig";
}

class BiShengIRCompileListOpt<
  string desc,
  string ty
> : ListOption {
  let description = desc;
  let type = ty;
  let defaultValue = "";
  string compileConfigName = "BiShengIRCompileMainConfig";
}

class BiShengIRCompileInternalStateOpt<
  string desc,
  string ty,
  string defaultVal
> : BiShengIRCompileOpt<desc, ty, defaultVal>, InternalStateOption;

//===----------------------------------------------------------------------===//
// Shared / Public Options
// Ordered to match A3's bishengir-compile/Options.td.
//===----------------------------------------------------------------------===//

//===----------------------------------------------------------------------===//
// Feature Control Options
//===----------------------------------------------------------------------===//

class FeatureControlOptions<
  string desc,
  string ty,
  string defaultVal
> : BiShengIRCompileOpt<desc, ty, defaultVal> {
  let compileOptionCategories = ["featCtrlCategory"];
}

def EnableTritonKernelCompile : FeatureControlOptions<
  "Enable Triton kernel compilation.",
  "bool",
  "false"
> {
  let passGroup = ["HFUSION", "HIVM", "HFUSION_TO_HIVM"];
  bit isSharedWithDownstreamToolchain = 1;
}

def EnableTlaMode : FeatureControlOptions<
  "Enable TLA affinity pipeline for NPU IR.",
  "bool",
  "false"
> {
  let optionScope = ["A5_ONLY"];
  let passGroup = ["HIVM"];
}

def EnableBf16 : FeatureControlOptions<
  "Enable native BF16 arithmetic instructions on Ascend 950.",
  "bool",
  "false"
> {
  let optionScope = ["A5_ONLY"];
  let passGroup = ["HFUSION"];
}

def ForceExplicitLoadTranspose : FeatureControlOptions<
  "Sink TA-marked load transposes through tensor elementwise ops.",
  "bool",
  "false"
> {
  let optionScope = ["A5_ONLY"];
}

def EnableTlaCvPipelining : FeatureControlOptions<
  "Expand staged TLA loops through native preload in affinity mode.",
  "bool",
  "false"
> {
  let optionScope = ["A5_ONLY"];
}

def EnableUbufSaving : FeatureControlOptions<
  "Enable ub buffer saving mode.",
  "bool",
  "false"
>{
  let optionScope = ["A3_ONLY"];
  let passGroup = ["HFUSION", "HIVM", "HFUSION_TO_HIVM"];
}

def DisableSizeAlignForCast : FeatureControlOptions<
  "Disable VCast alloc size alignment and use new temp buffer scheme (s32/s16->s8).",
  "bool",
  "false"
>{
  let optionScope = ["A3_ONLY"];
  let passGroup = ["HFUSION", "HIVM", "HFUSION_TO_HIVM"];
}

#ifdef BISHENGIR_ENABLE_TORCH_CONVERSIONS
def EnableTorchCompile : FeatureControlOptions<
  "Enable Torch-MLIR compilation.",
  "bool",
  "false"
> {
  let optionScope = ["A3_ONLY"];
  let passGroup = ["HFUSION"];
}
#endif

def EnableHIVMCompile : FeatureControlOptions<
  "Enable BiShengHIR HIVM compilation.",
  "bool",
  "true"
>;

def UsePipelineVersion
    : FeatureControlOptions<"Select the HIVM pipeline version: 0 = target "
                            "default (v1), 1 = v1, 2 = v2.",
                            "int", "0">;

def EnableHfusionCompile : FeatureControlOptions<
  "Enable BiShengHIR HFusion compilation.",
  "bool",
  "false"
>;

def EnableLayoutOptimization : FeatureControlOptions<
  "Enable layout optimization (insert/propagate convert_layout around cube ops).",
  "bool",
  "true"
> {
  let passGroup = ["HFUSION", "HIVM"];
}

def EnableSymbolAnalysis : FeatureControlOptions<
  "Enable symbol analysis.",
  "bool",
  "false"
> {
  let optionScope = ["A3_ONLY"];
  let passGroup = ["HFUSION"];
}

def EnableMultiKernel : FeatureControlOptions<
  "When disabled, graph must fuse as single kernel;"
  "when enabled, outline multiple kernels.",
  "bool",
  "false"
> {
  let optionScope = ["A3_ONLY"];
  let passGroup = ["HFUSION"];
}

def EnableManageHostResources : FeatureControlOptions<
  "Enable managing resource for Host functions.",
  "bool",
  "false"
> {
  let optionScope = ["A3_ONLY"];
  let passGroup = ["HFUSION"];
}

def EnableStaticBarePtr : FeatureControlOptions<
  "Enable generating bare ptr calling convention for static shaped kernels.",
  "bool",
  "true"
> {
  let emitGetterSetter = 0;
  bit isSharedWithDownstreamToolchain = 1;
}

def EnableBinRelocation : FeatureControlOptions<
  "Enable binary relocation.",
  "bool",
  "true"
> {
  bit isSharedWithDownstreamToolchain = 1;
}


#ifdef BISHENGIR_ENABLE_TORCH_CONVERSIONS
def EnsureNoImplicitBroadcast : FeatureControlOptions<
  "Whether to ensure that there is no implicit broadcast "
  "semantics. If there is a dynamic to dynamic dim "
  "broadcast, raise a runtime error.",
  "bool",
  "false"
> {
  let optionScope = ["A3_ONLY"];
  let passGroup = ["HFUSION"];
}
#endif

def EnableLIRCompile : FeatureControlOptions<
  "Enable BiShengLIR compilation.",
  "bool",
  "true"
> {
  let emitGetterSetter = 0;
  bit isSharedWithDownstreamToolchain = 1;
}

def DisableAutoInjectBlockSync : FeatureControlOptions<
  "Disable generating blocksync wait/set by injectBlockSync pass.",
  "bool",
  "false"
> {
  let passGroup = ["HIVM"];
}

def EnableHIVMGraphSyncSolver : FeatureControlOptions<
  "Use hivm graph-sync-solver instead of inject-sync.",
  "bool",
  "true"
> {
  let passGroup = ["HIVM"];
}

def EnableHIVMBufIntraCoreGSS : FeatureControlOptions<
  "Use hivm buf-intra-core-gss (GET_BUF/RLS_BUF) instead of "
  "graph-sync-solver for intra-core auto-sync.",
  "bool",
  "false"
> {
  let passGroup = ["HIVM"];
}

def HIVMBufSolverVersion
    : FeatureControlOptions<
          "Select the intra-core buffer synchronization solver implementation.",
          "std::string", "\"v2\""> {
  let passGroup = ["HIVM"];
}

def HIVMSyncSolverVersion
    : FeatureControlOptions<
          "Specify the version of hivm sync-solver used for auto-sync passes.",
          "std::string", "\"v2\""> {
  let passGroup = ["HIVM"];
}

def DisableAutoCVWorkSpaceManage : FeatureControlOptions<
  "In combination with the disableAutoInjectBlockSync option.",
  "bool",
  "false"
> {
  let optionScope = ["A3_ONLY"];
  let passGroup = ["HFUSION", "HIVM"];
}

def EnableHIVMCrossCoreGSS : FeatureControlOptions<
  "Use hivm cross-core graph-sync-solver instead of inject-block-sync.",
  "bool",
  "true"
> {
  let passGroup = ["HFUSION", "HIVM"];
}

def EnableHIVMDelayedCrossCoreGSS : FeatureControlOptions<
  "Use hivm delayed cross-core graph-sync-solver instead of inject-block-sync.",
  "bool",
  "true"
> {
  let passGroup = ["HFUSION", "HIVM"];
}

def DisableHIVMAutoInjectSync : FeatureControlOptions<
  "Disable auto inject sync intra core.",
  "bool",
  "false"
> {
  let passGroup = ["HFUSION", "HIVM"];
}

def DisableHIVMTensorCompile : FeatureControlOptions<
  "Disable BiShengHIR HIVM Tensor compilation.",
  "bool",
  "false"
> {
  let optionScope = ["A3_ONLY"];
  let passGroup = ["HFUSION", "HIVM"];
}

def EnableFastDiv : FeatureControlOptions<
  "Enable conversion of div with constant denominator into mul "
  "excluding cases when reciprocal value is denormal or inf value",
  "bool",
  "true"
> {
  let passGroup = ["HFUSION"];
}

def EnableDivRemPow2
    : FeatureControlOptions<
          "Enable strength reduction of integer div/div_unsigned/mod/modui "
          "with "
          "a power-of-two constant divisor into shift/and ops (regbased "
          "Ascend950 only)",
          "bool", "true"> {
  let passGroup = ["HFUSION"];
}

def EnableLegacyInsertLoadStoreForMixCV : FeatureControlOptions<
  "Use legacy InsertLoadStoreForMixCV.",
  "bool",
  "false"
> {
  let passGroup = ["HIVM"];
}

//===----------------------------------------------------------------------===//
// DFX Control Options
//===----------------------------------------------------------------------===//

class DFXControlOptions<
  string desc,
  string ty,
  string defaultVal
> : BiShengIRCompileOpt<desc, ty, defaultVal> {
  let compileOptionCategories = ["dfxCtrlCategory"];
  let passGroup = ["HFUSION", "HIVM"];
}

def EnableSanitizer : DFXControlOptions<
  "Enable ascend sanitizer.",
  "bool",
  "false"
> {
  bit isSharedWithDownstreamToolchain = 1;
}

def EnableDebugVariables : DFXControlOptions<
  "Enable ascend debug variables.",
  "bool",
  "false"
> {
  bit isSharedWithDownstreamToolchain = 1;
}

def EnableMemoryDisplay : DFXControlOptions<
  "Enable ascend memory display tools.",
  "bool",
  "false"
>;

def EnableDebugInfo : DFXControlOptions<
  "Enable debug info.",
  "bool",
  "false"
> {
  bit isSharedWithDownstreamToolchain = 1;
}

#ifndef BISHENGIR_PUBLISH
def EnableCpuTraceIntrinsic : DFXControlOptions<
  "Enable to generate host-accepted IR by eliminating HIVM special traits.",
  "bool",
  "false"
> {
  bit isSharedWithDownstreamToolchain = 1;
}
#endif

def InjectIRFromFile : DFXControlOptions<
  "Path to IR file for debug: load functions from this file and replace "
  "matching functions in the current module (inject-ir pass).",
  "std::string",
  "\"\""
> {
  let passGroup = ["HFUSION", "HIVM"];
}

def SaveTemps : DFXControlOptions<
  "Save intermediate compilation results to specified directory.",
  "std::string",
  "\"\""
> {
  bit isSharedWithDownstreamToolchain = 1;
}

//===----------------------------------------------------------------------===//
// General Optimization Control Options
//===----------------------------------------------------------------------===//

class GeneralOptimizationControlOptions<
  string desc,
  string ty,
  string defaultVal
> : BiShengIRCompileOpt<desc, ty, defaultVal> {
  let compileOptionCategories = ["generalOptCategory"];
}

def EnableAutoMultiBuffer : GeneralOptimizationControlOptions<
  "Enable auto multi buffer.",
  "bool",
  "true"
> {
  let passGroup = ["HFUSION", "HIVM"];
}

def LimitAutoMultiBufferOnlyForLocalBuffer
    : GeneralOptimizationControlOptions<
          "DEPRECATED (removed in BiShengIR 1.4.0): when "
          "enable-auto-multi-buffer = true, "
          "limit it only to work for local buffer (disables GM workspace "
          "multi-buffer). "
          "Use --multibuffer-mode and set gm=1. A3 default gm=4, A5 default "
          "gm=2.",
          "bool", "false"> {
  let passGroup = ["HIVM"];
}

def EnableTuningMode : GeneralOptimizationControlOptions<
  "Enable tuning mode and will not try compile multi times in case of plan memory failure",
  "bool",
  "false"
>;

def BlockDim : GeneralOptimizationControlOptions<
  "Number of blocks to use",
  "unsigned",
  "1"
> {
  let passGroup = ["HFUSION"];
}

//===----------------------------------------------------------------------===//
// HFusion Optimization Control Options
//===----------------------------------------------------------------------===//

class HFusionOptimizationControlOptions<
  string desc,
  string ty,
  string defaultVal
> : BiShengIRCompileOpt<desc, ty, defaultVal> {
  let passGroup = ["HFUSION"];
  let compileOptionCategories = ["hfusionOptCategory"];
}

def EnableDeterministicComputing : HFusionOptimizationControlOptions<
  "If enabled, the computation result is deterministic. If "
  "disabled, we will enable extra optimizations that might "
  "boost performance, e.g. bind reduce to multiple cores. "
  "However, the result will be non-deterministic.",
  "bool",
  "true"
> {
  let optionScope = ["A3_ONLY"];
}

def EnableOpsReorder : HFusionOptimizationControlOptions<
  "Enable ops reorder to opt pipeline.",
  "bool",
  "true"
>;

def EnableLoopInvariantPromotion : HFusionOptimizationControlOptions<
  "Enable the loop-invariant-promotion pass",
  "bool",
  "true"
>;

def EnableVFUnrollAndForward : HFusionOptimizationControlOptions<
  "Enable the vf-unroll-and-forward pass",
  "bool",
  "true"
>;

def HfusionMaxHorizontalFusionSize : HFusionOptimizationControlOptions<
  "Number of horizontal fusion attempt (Default: unlimited).",
  "int32_t",
  "-1"
> {
  let optionScope = ["A3_ONLY"];
}

def HfusionMaxBufferCountTuning : HFusionOptimizationControlOptions<
  "Max buffer count tuning in HFusion auto schedule.",
  "int64_t",
  "0"
> {
  let optionScope = ["A3_ONLY"];
}

def CubeTilingTuning : BiShengIRCompileListOpt<
  "Cube block size tuning in HFusion auto schedule",
  "int64_t"
> {
  let optionScope = ["A3_ONLY"];
  let passGroup = ["HFUSION"];
  let compileOptionCategories = ["hfusionOptCategory"];
}

def enableHfusionCountBufferDmaOpt : HFusionOptimizationControlOptions<
  "If enabled, the buffer used by DMA operations will not "
  "be reused by Vector operations.",
  "bool",
  "false"
> {
  let optionScope = ["A3_ONLY"];
}

//===----------------------------------------------------------------------===//
// HIVM Optimization Control Options
//===----------------------------------------------------------------------===//

class HIVMOptimizationControlOptions<
  string desc,
  string ty,
  string defaultVal
> : BiShengIRCompileOpt<desc, ty, defaultVal> {
  let compileOptionCategories = ["hivmOptCategory"];
  let passGroup = ["HIVM"];
}

def LimitAutoMultiBufferOfLocalBuffer
    : HIVMOptimizationControlOptions<
          "DEPRECATED (removed in BiShengIR 1.4.0): when "
          "enable-auto-multi-buffer = true, "
          "limit local buffer mode. Use --multibuffer-mode and set l0c=1 for "
          "no-l0c, "
          "or l0c>1 for no-limit.",
          "MultiBufferStrategy", "MultiBufferStrategy::CUBE_NO_L0C"> {
  let additionalOptFlags = [{
llvm::cl::values(
  clEnumValN(MultiBufferStrategy::NO_LIMIT, "no-limit", "No limit"),
  clEnumValN(MultiBufferStrategy::CUBE_NO_L0C, "no-l0c", "Disable l0c multi buffer")
)
  }];
}

// Vector-side fine-grained multi-buffer disable. AND-combines with
// LimitAutoMultiBufferOfLocalBuffer / LimitAutoMultiBufferBuffer: when true,
// Load/Store UB marks are skipped regardless of the broader strategy.
// RegBase compile-time fallback flips this on "ub overflow" so a retry can
// keep Cube L1/L0C multi-buffer. L1/L0C overflow uses the coarse
// enable-auto-multi-buffer switch instead.
def DisableMultiBufferOnUB : HIVMOptimizationControlOptions<
  "Disable auto multi-buffer for UB (Vector) buffers (gates Load/Store mark).",
  "bool",
  "false"
>;

def LimitAutoMultiBufferBuffer
    : HIVMOptimizationControlOptions<
          "DEPRECATED (removed in BiShengIR 1.4.0): when "
          "enable-auto-multi-buffer = true, "
          "limit it to only cube, only vector or no limit. TableGen/CLI "
          "default is "
          "only-cube (A3/membase); Ascend950/RegBase applies no-limit when "
          "this flag is "
          "not explicitly set. Use --multibuffer-mode instead "
          "(only-cube: ub=1; only-vector: l1=1,l0c=1; no-limit: keep l1/ub > "
          "1).",
          "MultiBufferStrategy", "MultiBufferStrategy::ONLY_CUBE"> {
  let additionalOptFlags = [{
llvm::cl::values(
    clEnumValN(MultiBufferStrategy::NO_LIMIT, "no-limit", "No limit"),
    clEnumValN(MultiBufferStrategy::ONLY_CUBE, "only-cube", "Limit to only cube"),
    clEnumValN(MultiBufferStrategy::ONLY_VECTOR, "only-vector", "Limit to only vector")
)
  }];
}

def MultibufferMode
    : HIVMOptimizationControlOptions<
          "Per-level multi-buffer counts: [(gm, N), (l1, N), (l0c, N), (ub, "
          "N)]. "
          "N>1 enables that memory space with N slots; N=1 disables it; N=0 is "
          "an "
          "error. Empty preserves the deprecated limit-auto-multi-buffer-* "
          "behavior; "
          "typical MixedCV defaults are A3: gm=4,l1=2,l0c=1,ub=1 and "
          "A5: gm=2,l1=2,l0c=1,ub=2.",
          "std::string", "\"\"">;

def PlanMemoryStrategy : HIVMOptimizationControlOptions<
  "Plan memory strategy for storage entry reorder.",
  "mlir::hivm::PlanMemoryStrategy",
  "mlir::hivm::PlanMemoryStrategy::DEFAULT"
> {
  let additionalOptFlags = [{
llvm::cl::values(
  clEnumValN(mlir::hivm::PlanMemoryStrategy::DEFAULT, "default",
             "Keep original storage entry order without sorting"),
  clEnumValN(mlir::hivm::PlanMemoryStrategy::LARGEST_FIRST, "largest-first",
             "Sort storage entries by const bits descending, allocate larger buffer first")
)
  }];
}

def PlanMemoryUBCopyBankMode : HIVMOptimizationControlOptions<
  "PlanMemory UB-to-UB copy bank conflict avoidance mode.",
  "mlir::hivm::PlanMemoryUBCopyBankMode",
  "mlir::hivm::PlanMemoryUBCopyBankMode::OFF"
> {
  let additionalOptFlags = [{
llvm::cl::values(
  clEnumValN(mlir::hivm::PlanMemoryUBCopyBankMode::OFF, "off",
             "Disable bank conflict avoidance"),
  clEnumValN(mlir::hivm::PlanMemoryUBCopyBankMode::PREFER, "prefer",
             "Avoid bank conflicts when possible"),
  clEnumValN(mlir::hivm::PlanMemoryUBCopyBankMode::REQUIRE, "require",
             "Require bank constraints visible during planning")
)
  }];
}

def EnableAutoBindSubBlock : HIVMOptimizationControlOptions<
  "Enable auto bind sub block.",
  "bool",
  "true"
>;

def SkipHIVMBindSubBlockPass : HIVMOptimizationControlOptions<
  "Skip the hivm-bind-sub-block pass.",
  "bool",
  "false"
>;

def EnableCodeMotion : HIVMOptimizationControlOptions<
  "Enable code-motion/subset-hoist.",
  "bool",
  "true"
>;

def EnableHIVMInjectBarrierAllSync : HIVMOptimizationControlOptions<
  "Enable barrier all mode for HIVM inject sync.",
  "bool",
  "false"
> {
  bit isSharedWithDownstreamToolchain = 1;
}

def EnableHIVMUnitFlagSync : HIVMOptimizationControlOptions<
  "Enable inject sync pass to use unit-flag modes for synchronization.",
  "bool",
  "false"
>;

def EnableHIVMBatchMatmul : HIVMOptimizationControlOptions<
  "Lower a RegBase batch matmul as one batched mmad macro instead of tiling "
  "it into a loop over the batch dimension. Keeps the batched operands "
  "resident in L1 and drains L0C with a single ND_PARA fixpipe.",
  "bool",
  "false"
>;

def EnableHIVMAssumeAliveLoops : HIVMOptimizationControlOptions<
  "Assume that all loops (forOp whileOp) will execute at least once.",
  "bool",
  "false"
> {
  let optionScope = ["A3_ONLY"];
}

def EnableHIVMInjectBlockAllSync : HIVMOptimizationControlOptions<
  "Enable inject all block sync for HIVM inject block sync.",
  "bool",
  "false"
>;

def SetWorkspaceMultibuffer : HIVMOptimizationControlOptions<
  "Override number of multibuffers for workspace. "
  "TableGen/CLI default is 4 (A3); Ascend950/RegBase applies 2 "
  "(double-buffer) when this flag is not explicitly set.",
  "unsigned",
  "4"
>;

def EnableHIVMGlobalWorkspaceReuse : HIVMOptimizationControlOptions<
  "Enable global workspace reuse.",
  "bool",
  "false"
>;

def EnableHIVMAutoCVBalance : HIVMOptimizationControlOptions<
  "Enable balancing during cv-pipelining.",
  "bool",
  "false"
>;

def EnableLazyLoading : HIVMOptimizationControlOptions<
  "Enable lazy loading in CV pipelining to reduce buffer expansion.",
  "bool",
  "true"
>;

def SetCVPipelineMode : HIVMOptimizationControlOptions<
  "Cube-Vector pipelining mode.",
  "CVPipelineMode",
  "CVPipelineMode::Unroll"
> {
  let additionalOptFlags = [{
llvm::cl::values(
  clEnumValN(CVPipelineMode::Off, "off", "Disable Cube-Vector pipelining"),
  clEnumValN(CVPipelineMode::Unroll, "unroll", "Standard unroll-mode pipelining"),
  clEnumValN(CVPipelineMode::Skew, "skew", "Skew/preload-mode pipelining"),
  clEnumValN(CVPipelineMode::Dynamic, "dynamic", "Dynamic-mode pipelining(developing)")
)
  }];
}

def EnableSchedulerAlg
    : HIVMOptimizationControlOptions<
          "Select the CV-pipelining scheduler algorithm (skew mode only).",
          "CVSchedulerMode",
          "CVSchedulerMode::Default"> {
  let additionalOptFlags = [{
llvm::cl::values(
  clEnumValN(CVSchedulerMode::Default, "default",
             "Default WorklistBuilder-based partitioning"),
  clEnumValN(CVSchedulerMode::Sms, "sms",
             "SMS stage-level scheduling partitioning")
)
  }];
}

def SmsFailOnFallback
    : HIVMOptimizationControlOptions<
          "When true, treat SMS scheduler failure as a compilation error "
          "instead of silently falling back to the default scheduler. "
          "Useful for batch testing SMS enablement rates.",
          "bool", "false">;

def EnablePreload : BiShengIRCompileOpt<
  "Enable preload (skew mode) for CV-pipelining.",
  "bool",
  "false"
> {
  let passGroup = ["HIVM"];
  let compileOptionCategories = ["hivmOptCategory"];
}

def EnablePreAllocation
    : BiShengIRCompileOpt<"Open the MTE2 ROB pre-allocation control bit on "
                          "every eligible DMA op in "
                          "every function. Global performance knob layered on "
                          "top of the per-function "
                          "hivm.pre_allocation opt-in.",
                          "bool", "false"> {
  let compileOptionCategories = ["hivmOptCategory"];
}

def EnableHIVMAutoStorageAlign : HIVMOptimizationControlOptions<
  "Enable mark/enable storage align.",
  "bool",
  "true"
>;

def EnableHivmNd2nzOnVector : HIVMOptimizationControlOptions<
  "Enable nd2nz on vector.",
  "bool",
  "false"
>;

def EnableAutoBlockifyLoop : HIVMOptimizationControlOptions<
  "Enable auto loop on blocks for all parallel.",
  "bool",
  "false"
>;

def EnableContiguousAutoBlockifyLoop : HIVMOptimizationControlOptions<
  "Bind each physical core to a contiguous logical block range in "
  "AutoBlockifyParallelLoop (requires enable-auto-blockify-loop).",
  "bool",
  "false"
>;

def SuperBlockFactor : HIVMOptimizationControlOptions<
  "The factor of super-blocking (must be a power of 2, >= 1). "
  "1 means no super-blocking.",
  "unsigned",
  "1"
>;

def SuperBlockBarrier : HIVMOptimizationControlOptions<
  "Enable/disable super-block barrier lowering.",
  "bool",
  "false"
>;

def TileMixVectorLoop : HIVMOptimizationControlOptions<
  "The trip count of the tiled vector loop for mix kernels.",
  "unsigned",
  "2"
>;

def TileMixCubeLoop : HIVMOptimizationControlOptions<
  "The trip count of the tiled cube loop for mix kernels.",
  "unsigned",
  "2"
>;

def AdaptiveTileMixLoop : HIVMOptimizationControlOptions<
  "Adaptively select the mix loop trip count so that local buffer usage "
  "stays within capacity.",
  "bool",
  "false"
>;

def TileMixMaxLoop : HIVMOptimizationControlOptions<
  "Upper bound of the adaptive mix loop trip count.",
  "unsigned",
  "16"
>;

//===----------------------------------------------------------------------===//
// Target Options
//===----------------------------------------------------------------------===//

def Target : BiShengIRCompileOpt<
  "Target device name.",
  "mlir::hacc::TargetDevice",
  "mlir::hacc::TargetDevice::Ascend910B1"
> {
  let additionalOptFlags = [{
llvm::cl::values(
  #define TO_STRING(x) #x
  #define REGISTER_TARGET(TARGET)                                              \
  clEnumValN(mlir::hacc::TargetDevice::TARGET, TO_STRING(TARGET),              \
             TO_STRING(TARGET))
                // Ascend910B series
                REGISTER_TARGET(Ascend910B1), REGISTER_TARGET(Ascend910B2),
                REGISTER_TARGET(Ascend910B3), REGISTER_TARGET(Ascend910B4),
                clEnumValN(mlir::hacc::TargetDevice::Ascend910B4_1,
                              "Ascend910B4-1", "Ascend910B4-1"),
                REGISTER_TARGET(Ascend910B2C),
                // Ascend910_93 series
                REGISTER_TARGET(Ascend910_9362), REGISTER_TARGET(Ascend910_9363),
                REGISTER_TARGET(Ascend910_9372),
                REGISTER_TARGET(Ascend910_9381), REGISTER_TARGET(Ascend910_9382),
                REGISTER_TARGET(Ascend910_9391), REGISTER_TARGET(Ascend910_9392),
                // Ascend950 generic
                REGISTER_TARGET(Ascend950),
                // Ascend910_95 series
                REGISTER_TARGET(Ascend910_950z), REGISTER_TARGET(Ascend910_9579),
                REGISTER_TARGET(Ascend910_957b), REGISTER_TARGET(Ascend910_957d),
                REGISTER_TARGET(Ascend910_9581), REGISTER_TARGET(Ascend910_9589),
                REGISTER_TARGET(Ascend910_958a), REGISTER_TARGET(Ascend910_958b),
                REGISTER_TARGET(Ascend910_9599),
                // Ascend950PR series
                REGISTER_TARGET(Ascend950PR_950z), REGISTER_TARGET(Ascend950PR_9579),
                REGISTER_TARGET(Ascend950PR_9579x), REGISTER_TARGET(Ascend950PR_957a),
                REGISTER_TARGET(Ascend950PR_957b), REGISTER_TARGET(Ascend950PR_957c),
                REGISTER_TARGET(Ascend950PR_957d), REGISTER_TARGET(Ascend950PR_9589),
                REGISTER_TARGET(Ascend950PR_958a), REGISTER_TARGET(Ascend950PR_958b),
                REGISTER_TARGET(Ascend950PR_958c), REGISTER_TARGET(Ascend950PR_958d),
                REGISTER_TARGET(Ascend950PR_9599), REGISTER_TARGET(Ascend950PR_959a),
                REGISTER_TARGET(Ascend950PR_959b), REGISTER_TARGET(Ascend950PR_957bx),
                REGISTER_TARGET(Ascend950PR_958bx),
                // Ascend950DT series
                REGISTER_TARGET(Ascend950DT_950x), REGISTER_TARGET(Ascend950DT_950y),
                REGISTER_TARGET(Ascend950DT_9571), REGISTER_TARGET(Ascend950DT_9572),
                REGISTER_TARGET(Ascend950DT_9572x),
                REGISTER_TARGET(Ascend950DT_9573), REGISTER_TARGET(Ascend950DT_9574),
                REGISTER_TARGET(Ascend950DT_9575), REGISTER_TARGET(Ascend950DT_9576),
                REGISTER_TARGET(Ascend950DT_9577), REGISTER_TARGET(Ascend950DT_9578),
                REGISTER_TARGET(Ascend950DT_9581), REGISTER_TARGET(Ascend950DT_9581x),
                REGISTER_TARGET(Ascend950DT_9582), REGISTER_TARGET(Ascend950DT_9582x),
                REGISTER_TARGET(Ascend950DT_9583), REGISTER_TARGET(Ascend950DT_9584),
                REGISTER_TARGET(Ascend950DT_9585), REGISTER_TARGET(Ascend950DT_9586),
                REGISTER_TARGET(Ascend950DT_9587), REGISTER_TARGET(Ascend950DT_9588),
                REGISTER_TARGET(Ascend950DT_9591), REGISTER_TARGET(Ascend950DT_9592),
                REGISTER_TARGET(Ascend950DT_9595), REGISTER_TARGET(Ascend950DT_9596),
                REGISTER_TARGET(Ascend950DT_95A1), REGISTER_TARGET(Ascend950DT_95A2),
                // Ascend960 series
                REGISTER_TARGET(Ascend960),
                // Ascend960DT series
                REGISTER_TARGET(Ascend960DT_969B5), REGISTER_TARGET(Ascend960DT_969B6),
                REGISTER_TARGET(Ascend960DT_968B7), REGISTER_TARGET(Ascend960DT_966B7),
                REGISTER_TARGET(Ascend960DT_966B8), REGISTER_TARGET(Ascend960DT_961BY),
                REGISTER_TARGET(Ascend960DT_961BZ),
                // Ascend960PR series
                REGISTER_TARGET(Ascend960PR_969A1), REGISTER_TARGET(Ascend960PR_964A1),
                REGISTER_TARGET(Ascend960PR_936A1),
                REGISTER_TARGET(Unknown)
  #undef REGISTER_TARGET
  #undef TO_STRING
)
  }];
  let compileOptionCategories = ["targetCategory"];
  let passGroup = ["HIVM"];
  bit isSharedWithDownstreamToolchain = 1;
}

def CustomAICNumber : BiShengIRCompileOpt<
  "Custom amount of aic cores to use. Must be strictly positive. The target's real number is used when not specified. Required for targets without default core counts.",
  "int32_t",
  "-1"
>;

def CustomAIVNumber : BiShengIRCompileOpt<
  "Custom amount of aiv cores to use. Must be strictly positive. The target's real number is used when not specified. Required for targets without default core counts.",
  "int32_t",
  "-1"
>;

//===----------------------------------------------------------------------===//
// Other Options
//===----------------------------------------------------------------------===//

/// Allow operation with no registered dialects.
/// This option is for convenience during testing only and discouraged in
/// general.
def AllowUnregisteredDialects : BiShengIRCompileOpt<
  "Allow operation with unregistered dialects.",
  "bool",
  "false"
>;

def HIVMCVersion : BiShengIRCompileOpt<
  "Version string for hivmc to resolve backward compatibility.",
  "std::string",
  ""
> {
  let passGroup = ["HFUSION", "HIVM"];
}

def HIVMCArgs : BiShengIRCompileListOpt<
  "List of arguments passed to hivmc.",
  "std::string"
>;

def LinkAicoreBitcode : BiShengIRCompileListOpt<
  "Aicore bitcode file(s) to link. Accepts one or more absolute paths, "
  "comma-separated. Passed to hivmc as --link-aicore-bitcode.",
  "std::string"
> {
  let compileOptionCategories = ["targetCategory"];
  bit isSharedWithDownstreamToolchain = 1;
}

def EnableOptimizedMetaop
    : BiShengIRCompileOpt<
          "Enable optimized (O2) template bitcode; false selects the "
          "unoptimized "
          "O0 variant. true attaches the matching ../lib/meta_op.*.O2.bc and "
          "../lib/host.O2.bc files to the module.",
          "bool", "true"> {
  let compileOptionCategories = ["targetCategory"];
}

/// Note that we don't own `mlir-print-ir-after-all` and
/// `mlir-print-ir-before-all` as they are upstream options.
/// We add it here because we can capture their values and forward
/// them to `hivmc` tool.
def MlirPrintIrAfterAll : BiShengIRCompileOpt<
  "Print IR after each pass.",
  "bool",
  "false"
> {
  let emitOptionRegistration = 0;
  let externalStorage = 0;
  bit isSharedWithDownstreamToolchain = 1;
}

def MlirPrintIrBeforeAll : BiShengIRCompileOpt<
  "Print IR before each pass.",
  "bool",
  "false"
> {
  let emitOptionRegistration = 0;
  let externalStorage = 0;
  bit isSharedWithDownstreamToolchain = 1;
}

def AppendBishengOptions : BiShengIRCompileOpt<
  "Append options when calling bisheng.",
  "std::string",
  "\"\""
> {
  bit isSharedWithDownstreamToolchain = 1;
}

class SIMTOptimizationControlOptions<
  string desc,
  string ty,
  string defaultVal
> : BiShengIRCompileOpt<desc, ty, defaultVal> {
  let compileOptionCategories = ["simtOptCategory"];
}

class ProtonOptions<
  string desc,
  string ty,
  string defaultVal
> : BiShengIRCompileOpt<desc, ty, defaultVal>, ExternalStateOption {
  let compileOptionCategories = ["protonCategory"];
  bit isSharedWithDownstreamToolchain = 0;
}

class ProtonFieldOption<
  string desc,
  string ty,
  string defaultVal,
  string fieldName
> : ProtonOptions<desc, ty, defaultVal> {
  let externalStateObject = "protonGPUCompileConfig";
  let externalStateField = fieldName;
}

//===----------------------------------------------------------------------===//
// A5-only Options
//===----------------------------------------------------------------------===//
let optionScope = ["A5_ONLY"] in {

//===----------------------------------------------------------------------===//
// Feature Control Options
//===----------------------------------------------------------------------===//

#ifdef BISHENGIR_ENABLE_TRITON_COMPILE
def EnableTritonIRCompile : FeatureControlOptions<
  "Enable compile from Triton dialect",
  "bool",
  "false"
> {
  bit isSharedWithDownstreamToolchain = 1;
}
#endif

def DisableTightCoupledBuffer
    : FeatureControlOptions<"Disable Tight Coupled Buffer Allocation", "bool",
                            "false"> {
  let passGroup = ["HFUSION", "HIVM"];
}

def EnableMixedCV : FeatureControlOptions<
  "Enable mixed CV compilation",
  "bool",
  "false"
> {
  let passGroup = ["HFUSION", "HIVM"];
  let additionalOptFlags = [{
llvm::cl::Hidden,
    llvm::cl::callback([](const bool &) {
      llvm::errs() << "[WARNING] --enable-mixed-cv is deprecated.\n";
    })
  }];
}

def DisableTightlyCoupledBufferReuse : FeatureControlOptions<
  "disable tightly coupled buffer reuse",
  "bool",
  "false"
> {
  let passGroup = ["HIVM"];
}

def DisableVFReachableCheck : FeatureControlOptions<
  "disable VF reachable check",
  "bool",
  "false"
> {
  let passGroup = ["HIVM"];
}

def EnableVFOperandSubstitution : FeatureControlOptions<
  "enable VF callsite operand substitution (reuse a VF input buffer for its "
  "output when the input is a dynamic select)",
  "bool",
  "false"
> {
  // Frontend-only: this gates the HIVM pipeline insertion point and must not be
  // forwarded or registered as a downstream hivmc option.
  let passGroup = ["HIVM"];
}

def DisableFFTS : FeatureControlOptions<
  "Force disabling FFTS.",
  "bool",
  "false"
> {
  let passGroup = ["HFUSION"];
}

def DisableFMA : FeatureControlOptions<
  "Force disabling FMA.",
  "bool",
  "false"
> {
  bit isSharedWithDownstreamToolchain = 1;
}

def DisableHfusionVectorize : FeatureControlOptions<
  "Disable hfusion auto vectorize.",
  "bool",
  "false"
> {
  let passGroup = ["HFUSION"];
}

def PureSimt : FeatureControlOptions<
  "Full SIMT compile.",
  "bool",
  "false"
> {
  bit isSharedWithDownstreamToolchain = 1;
}

def SimtVFDynamicSize : FeatureControlOptions<
  "Dynamic UB size (KiB) for SIMT VF. Defaults to 216 on Ascend950 and "
  "344 on Ascend960.",
  "int",
  "216"
> {
  let passGroup = ["HIVM"];
}

def EnableSimtVFSubTiling : FeatureControlOptions<
  "Enable SIMT VF sub-tiling after split-simt-module.",
  "bool",
  "false"
> {
  let passGroup = ["HIVM"];
}

def SimtVFSubTilingMaxTileSize : FeatureControlOptions<
  "Maximum tile size kept inside SIMT VF after sub-tiling.",
  "int",
  "64"
> {
  let passGroup = ["HIVM"];
}

def SimtTritonGrid : BiShengIRCompileListOpt<
  "Grid dimensions (e.g., -simt-triton-grid=2,2,2). Default is 1.",
  "int64_t"
>;

def OnlyRunHIVMPipeline : FeatureControlOptions<
  "Only run BiShengHIR HIVM pipeline",
  "bool",
  "false"
>;

def EnableTreeReduce : FeatureControlOptions<
  "Enable tree reduce",
  "bool",
  "true"
> {
  let passGroup = ["HFUSION"];
}

def EnableTreeReduceV2 : FeatureControlOptions<
  "Enable tree reduce v2",
  "bool",
  "false"
> {
  let passGroup = ["HFUSION"];
}

def SkipScope : FeatureControlOptions<
  "Skip passes like flattenOps when scope exists",
  "bool",
  "true"
> {
  let passGroup = ["HFUSION"];
}

def EnableAutoVectorizeV2 : FeatureControlOptions<
  "Enable auto vectorize v2",
  "bool",
  "true"
> {
  let passGroup = ["HFUSION"];
}

def EnableVFFusion : FeatureControlOptions<
  "Enable vf fusion",
  "bool",
  "true"
> {
  let passGroup = ["HFUSION"];
}

def EnableVFStackLimit : FeatureControlOptions<
  "Enable conservative vector function stack slot limit",
  "bool",
  "false"
> {
  let passGroup = ["HFUSION"];
}

def EnableVFStackOverflowRetry
    : FeatureControlOptions<"Automatically retry with enable-vf-stack-limit "
                            "when the bisheng device compile fails",
                            "bool", "true">;

def VfFusionMode : FeatureControlOptions<
  "VF fusion mode(max-parallel | all-op |). default is max-parallel",
  "mlir::analysis::FusionMode",
  "mlir::analysis::FusionMode::MaxParallel"
> {
  let passGroup = ["HFUSION"];
  let additionalOptFlags = [{
llvm::cl::values(
  clEnumValN(mlir::analysis::FusionMode::MaxParallel, "max-parallel",
             "Fuse for max parallel"),
  clEnumValN(mlir::analysis::FusionMode::AllOp, "all-op",
             "Fuse all vector operations"),
  clEnumValN(mlir::analysis::FusionMode::UBAwareOp, "ub-aware-op",
             "Fuse with UB budget awareness")
)
  }];
}

def EnableTreeReduceMode : FeatureControlOptions<
  "TreeReduce processing mode. Also controls which reduce-sum ops are "
  "skipped in VFFusion pass to avoid conflicts.",
  "mlir::hfusion::TreeReduceMode",
  "mlir::hfusion::TreeReduceMode::RA"
> {
  let passGroup = ["HFUSION"];
  let additionalOptFlags = [{
llvm::cl::values(
  clEnumValN(mlir::hfusion::TreeReduceMode::Off, "off",
             "Disable TreeReduce RA/AR processing"),
  clEnumValN(mlir::hfusion::TreeReduceMode::RA, "ra",
             "Enable TreeReduce RA (row-reduction, dim=0) processing"),
  clEnumValN(mlir::hfusion::TreeReduceMode::AR, "ar",
             "Enable TreeReduce AR (column-reduction, dim=1) processing"),
  clEnumValN(mlir::hfusion::TreeReduceMode::All, "all",
             "Enable TreeReduce RA and AR processing")
)
  }];
}

def HfusionEnableCrossIfFusion : FeatureControlOptions<
  "Enable fusion op cross region-bearing op in AutoVectorizeV2",
  "bool",
  "false"
> {
  let passGroup = ["HFUSION"];
}

def HfusionEnableMultipleConsumerFusion : FeatureControlOptions<
  "Enable multiple consumer fusion in AutoVectorizeV2",
  "bool",
  "true"
> {
  let passGroup = ["HFUSION"];
}

def EnableHighPrecision : FeatureControlOptions<
  "Enable high precision calculation for sin/cos in HFusion",
  "bool",
  "true"
> {
  let passGroup = ["HFUSION"];
}

def SaveLinkedIR : FeatureControlOptions<
  "Enable saving linked IR before compile to binary",
  "bool",
  "false"
> {
  bit isSharedWithDownstreamToolchain = 1;
}

#ifdef BISHENGIR_ENABLE_TRITON_COMPILE
def NumWarps : FeatureControlOptions<
  "Number of warps",
  "int32_t",
  "4"
> {
  bit isSharedWithDownstreamToolchain = 1;
}

def ThreadsPerWarp : FeatureControlOptions<
  "Number of threads per warp",
  "int32_t",
  "32"
> {
  bit isSharedWithDownstreamToolchain = 1;
}

#endif

def SharedMemDynamicSize : FeatureControlOptions<
  "Dynamic size of shared memory (in bytes)",
  "int32_t",
  "122880"
> {
  bit isSharedWithDownstreamToolchain = 1;
}

def EnableSimdSimtMixCompile : HIVMOptimizationControlOptions<
  "Enable simd-simt mix kernel compile",
  "bool",
  "false"
> {
  let passGroup = [];
  bit isSharedWithDownstreamToolchain = 0;
}

//===----------------------------------------------------------------------===//
// DFX Control Options
//===----------------------------------------------------------------------===//

def EnablePrintMemoryAllocatedSize : DFXControlOptions<
  "Enable print memory allocated size",
  "bool",
  "false"
> {
  let passGroup = ["HIVM"];
}

def PrintPassId : DFXControlOptions<
  "Print pass ID before each pass",
  "bool",
  "false"
>;

def VerifyEach : DFXControlOptions<
  "Verify the IR after every pass. When disabled (default), the IR is only "
  "verified once after the last pass of each pipeline.",
  "bool",
  "false"
>;

def EnableLibCallNoInline : DFXControlOptions<
  "Mark the library-call function declarations generated during HIVM-to-"
  "Standard conversion as hacc.noinline instead of hacc.always_inline. "
  "Enabled by default on RegBase and disabled by default on membase.",
  "bool",
  "false"
>;

def InjectIrBefore : DFXControlOptions<
  "Inject IR from file before a specific pass. Format: pass_id@file_path",
  "std::string",
  "\"\""
>;

def InjectIrAfter : DFXControlOptions<
  "Inject IR from file after a specific pass. Format: pass_id@file_path",
  "std::string",
  "\"\""
>;

//===----------------------------------------------------------------------===//
// General Optimization Control Options
//===----------------------------------------------------------------------===//

def EnableDropUnitDims : GeneralOptimizationControlOptions<
  "Enable drop-unit-dims pass",
  "bool",
  "true"
> {
  let passGroup = ["HFUSION"];
}

def EnableFlatten : GeneralOptimizationControlOptions<
  "Enable flatten pass",
  "bool",
  "true"
> {
  let passGroup = ["HFUSION"];
}

def EnableFuseReductionIntoLoop : GeneralOptimizationControlOptions<
  "Fuse post-loop sums into the loop (allows floating-point reassociation)",
  "bool",
  "false"
> {
  let passGroup = ["HFUSION"];
}

def FuseReductionIntoLoopMode : GeneralOptimizationControlOptions<
  "Loop initializer handling when fusion is enabled: zero-only or late",
  "bishengir::FuseReductionIntoLoopMode",
  "bishengir::FuseReductionIntoLoopMode::ZeroOnly"
> {
  let passGroup = ["HFUSION"];
  let additionalOptFlags = [{
llvm::cl::values(
  clEnumValN(bishengir::FuseReductionIntoLoopMode::ZeroOnly, "zero-only",
             "Fuse only known-zero initializers"),
  clEnumValN(bishengir::FuseReductionIntoLoopMode::Late, "late",
             "Reduce the initializer after the loop")
)
  }];
}

def SimtOptimizationMode : GeneralOptimizationControlOptions<
  "set bishengir simt optimization modes",
  "uint32_t",
  "900101"
> {
  bit isSharedWithDownstreamToolchain = 1;
}

def EnableCGroupingDotTileLowering : GeneralOptimizationControlOptions<
  "Enable C-grouping dot marking, tiling, and FMA-layout lowering",
  "bool",
  "false"
> {
  bit isSharedWithDownstreamToolchain = 0;
}

def EnableVfMergeLevel : GeneralOptimizationControlOptions<
  "Enable vector function merge with level",
  "int32_t",
  "1"
> {
  let passGroup = ["HIVM"];
}

//===----------------------------------------------------------------------===//
// HFusion Optimization Control Options
//===----------------------------------------------------------------------===//

def HfusionMaxFusedOpsInAutoVectorizeV2 : HFusionOptimizationControlOptions<
  "Maximum number of ops to fuse in AutoVectorizeV2 (Default: pass default)",
  "int32_t",
  "-1"
> {
  let passGroup = ["HFUSION"];
}

def HfusionMaxFusedElementwiseOps : HFusionOptimizationControlOptions<
  "Maximum number of elementwise ops to fuse in PreVectorizationFusion (Default: unlimited)",
  "int32_t",
  "-1"
> {
  let passGroup = ["HFUSION"];
}

def EnableScalarPromotion : HFusionOptimizationControlOptions<
  "Lift intermediate scalar chains onto tensor<1xelem>.",
  "bool",
  "true"
>;

def EnableLegalizeScalarFP8 : HFusionOptimizationControlOptions<
  "Work around backend FP8 phi limitations after HFusion Normalize. "
  "Disable to test native backend support.",
  "bool",
  "true"
>;

//===----------------------------------------------------------------------===//
// HIVM Optimization Control Options
//===----------------------------------------------------------------------===//

def EnableHivmUbRowGatherFallbackLoop : HIVMOptimizationControlOptions<
  "Emit the paired-row fallback as a nested two-lane parallel loop",
  "bool",
  "false"
> {
  let passGroup = ["HIVM"];
}

def EnableFusedMultiplyAdd : HIVMOptimizationControlOptions<
  "Enable fused multiply add",
  "bool",
  "false"
> {
  let passGroup = ["HIVM"];
}

def EnableI1BlockPromotion : HIVMOptimizationControlOptions<
  "Promote loop-invariant predicate blocks to registers.",
  "bool",
  "true"
> {
  let passGroup = ["HIVM"];
}

def EnableAveLoopOptimize : HIVMOptimizationControlOptions<
  "Enable AVE small-width loop optimization.",
  "bool",
  "true"
> {
  let passGroup = ["HIVM"];
}

def FoldScalarSub : HIVMOptimizationControlOptions<
  "Fold a vector-vector subtract of a broadcast scalar into a vector-scalar "
  "add of the negated scalar.",
  "bool",
  "false"
> {
  let passGroup = ["HIVM"];
}

def MaxReductionSplit : HIVMOptimizationControlOptions<
  "Max split times for reductionLoop.",
  "int",
  "1"
> {
  let passGroup = ["HIVM"];
}

def InlineQuantScaleInFixpipe : HIVMOptimizationControlOptions<
  "Inline scalar quant scale from vmul into fixpipe op during inline-fixpipe pass.",
  "bool",
  "false"
> {
  let passGroup = ["HIVM"];
}

def DecoupledMemoryComputeScheduling : HIVMOptimizationControlOptions<
  "Enable decoupled memory and compute scheduling for Cube loads (RegBase only).",
  "bool",
  "true"
>;

def UsePipelinev2 : HIVMOptimizationControlOptions<
  "Enable pipeline v2 for all kernels, overriding the registered-kernel "
  "v1 default (RegBase only).",
  "bool",
  "false"
>;

//===----------------------------------------------------------------------===//
// SIMT / Proton / Other Options
//===----------------------------------------------------------------------===//

def TritonMetadataOutput : BiShengIRCompileOpt<
  "File to dump triton metadata. -- means stdout",
  "std::string",
  "\"\""
> {
  bit isSharedWithDownstreamToolchain = 1;
}

def ProtonMetadataOutput
    : BiShengIRCompileOpt<
          "File to dump A5 Proton scope metadata. -- means stdout",
          "std::string", "\"\""> {
  bit isSharedWithDownstreamToolchain = 0;
}

def DisableDecomposeReduction : SIMTOptimizationControlOptions<
  "Disable SIMT decompose reduction pass",
  "bool",
  "false"
> {
  bit isSharedWithDownstreamToolchain = 1;
}

def DisableReorderInstruction : SIMTOptimizationControlOptions<
  "Disable reorder instruction pass",
  "bool",
  "false"
> {
  bit isSharedWithDownstreamToolchain = 1;
}

def DisableSliceOptimizations : SIMTOptimizationControlOptions<
  "Disable RewriteSliceOpToMemoryOps pass",
  "bool",
  "false"
> {
  bit isSharedWithDownstreamToolchain = 0;
}

def EnableSinkDPXLoad : SIMTOptimizationControlOptions<
  "Enable post-lowering instruction scheduling that reduces register pressure by interleaving load-compute-store chains",
  "bool",
  "true"
> {
  bit isSharedWithDownstreamToolchain = 0;
}

def KTileSize : SIMTOptimizationControlOptions<
  "Custom tile size for k tiling (must perfectly divide K)",
  "int",
  "2"
> {
  bit isSharedWithDownstreamToolchain = 0;
}

def EnableGlobalScratchAllocation : SIMTOptimizationControlOptions<
  "Enable global scratch allocation",
  "bool",
  "false"
> {
  bit isSharedWithDownstreamToolchain = 0;
}

def EnableOptimizeMath : SIMTOptimizationControlOptions<
  "Enable optimize math pass",
  "bool",
  "false"
> {
  bit isSharedWithDownstreamToolchain = 0;
}

def EnableSIMTFastDiv : SIMTOptimizationControlOptions<
  "Enable SIMT fast division optimization",
  "bool",
  "true"
> {
  bit isSharedWithDownstreamToolchain = 1;
}

def EnableSIMTDeviceDebug : SIMTOptimizationControlOptions<
  "Enable SIMT device print and assert lowering",
  "bool",
  "true"
> {
  bit isSharedWithDownstreamToolchain = 0;
}

//===----------------------------------------------------------------------===//
// Proton Options
//===----------------------------------------------------------------------===//

def ProtonEnableCollectionGuards
    : BiShengIRCompileOpt<"Emit experimental A5 Proton collector drains "
                          "(delays and reserved markers).",
                          "bool", "true"> {
  let compileOptionCategories = ["protonCategory"];
  let passGroup = ["HFUSION_TO_HIVM"];
  bit isSharedWithDownstreamToolchain = 1;
}

#ifdef BISHENGIR_ENABLE_TRITON_COMPILE
def ProtonMetricType : ProtonFieldOption<
  "The performance counter metric type we are profiling",
  "proton::MetricType",
  "proton::MetricType::CYCLE",
  "metricType"
> {
  let additionalOptFlags = [{
llvm::cl::values(
  clEnumValN(proton::MetricType::CYCLE, "cycle", "Cycle")
)
  }];
}

def ProtonSamplingStrategy : ProtonFieldOption<
  "Profiling sampling strategy",
  "proton::SamplingStrategy",
  "proton::SamplingStrategy::NONE",
  "samplingStrategy"
> {
  let additionalOptFlags = [{
llvm::cl::values(
  clEnumValN(proton::SamplingStrategy::NONE, "none", "No Sampling"),
  clEnumValN(proton::SamplingStrategy::SELECTIVE, "selective",
             "Selective Sampling")
)
  }];
}

def ProtonSamplingOptions : ProtonFieldOption<
  "Profiling sampling options",
  "std::string",
  "\"\"",
  "samplingOptions"
>;

def ProtonGranularity : ProtonFieldOption<
  "Profiling granularity: warp, warp_group, or cta",
  "proton::gpu::Granularity",
  "proton::gpu::Granularity::WARP",
  "granularity"
> {
  let additionalOptFlags = [{
llvm::cl::values(
  clEnumValN(proton::gpu::Granularity::THREAD, "thread", "Thread"),
  clEnumValN(proton::gpu::Granularity::WARP, "warp", "Warp"),
  clEnumValN(proton::gpu::Granularity::WARP_2, "warp-2", "2 Warps"),
  clEnumValN(proton::gpu::Granularity::WARP_4, "warp-4", "4 Warps"),
  clEnumValN(proton::gpu::Granularity::WARP_8, "warp-8", "8 Warps"),
  clEnumValN(proton::gpu::Granularity::CTA, "cta", "CTA"),
  clEnumValN(proton::gpu::Granularity::WARP_GROUP, "warp-group",
             "Warp Group"),
  clEnumValN(proton::gpu::Granularity::WARP_GROUP_2, "warp-group-2",
             "2 Warp Groups"),
  clEnumValN(proton::gpu::Granularity::WARP_GROUP_4, "warp-group-4",
             "4 Warp Groups"),
  clEnumValN(proton::gpu::Granularity::WARP_GROUP_8, "warp-group-8",
             "8 Warp Groups")
)
  }];
}

def ProtonBufferStrategy : ProtonFieldOption<
  "Profiler buffer recording strategy (circular or flush)",
  "proton::gpu::BufferStrategy",
  "proton::gpu::BufferStrategy::CIRCULAR",
  "bufferStrategy"
> {
  let additionalOptFlags = [{
llvm::cl::values(
  clEnumValN(proton::gpu::BufferStrategy::CIRCULAR, "circular",
             "Circular Buffer"),
  clEnumValN(proton::gpu::BufferStrategy::FLUSH, "flush", "Flush Buffer")
)
  }];
}

def ProtonBufferType : ProtonFieldOption<
  "Internal buffer type (SHARED, GLOBAL) that stores the profiling data",
  "proton::gpu::BufferType",
  "proton::gpu::BufferType::SHARED",
  "bufferType"
> {
  let additionalOptFlags = [{
llvm::cl::values(
  clEnumValN(proton::gpu::BufferType::SHARED, "shared", "Shared Memory"),
  clEnumValN(proton::gpu::BufferType::GLOBAL, "global", "Global Memory")
)
  }];
}

def ProtonBufferSize : ProtonFieldOption<
  "Internal buffer byte size that stores the profiling data. 0 means auto-size based on the device's `maxSharedMemSize`",
  "int32_t",
  "0",
  "bufferSize"
>;

def ProtonMaxSharedMem : ProtonFieldOption<
  "Maximum available shared memory size per CTA",
  "int32_t",
  "32768",
  "maxSharedMemSize"
>;

def ProtonProfileScratchSize : ProtonFieldOption<
  "Profiler global scratch memory size per CTA",
  "int64_t",
  "32768",
  "profileScratchSize"
>;

def ProtonProfileScratchAlignment : ProtonFieldOption<
  "Profiler global scratch memory alignment",
  "int32_t",
  "128",
  "profileScratchAlignment"
>;

def ProtonClkExt : ProtonFieldOption<
  "Use long clock if true, otherwise use 32-bit clock",
  "bool",
  "false",
  "clockExtension"
>;
#endif

def EnableDirectHIVMLowering : BiShengIRCompileOpt<
  "enable-direct-hivm-lowering",
  "bool",
  "false"
> {
  let passGroup = ["HIVM"];
}

// These A5-specific compile states are still real options/config entries and
// therefore stay in Options.td, even though they are not currently surfaced as
// normal generated CLI/pass options.
def CompileHost : BiShengIRCompileInternalStateOpt<
  "Compile host-side code path.",
  "bool",
  "false"
>;

def LowerToLLVM : BiShengIRCompileInternalStateOpt<
  "Enable lowering to LLVM.",
  "bool",
  "true"
> {
  bit isSharedWithDownstreamToolchain = 1;
}

def HostOutputFile : BiShengIRCompileInternalStateOpt<
  "Host output file path.",
  "std::string",
  "\"-\""
> {
  bit isSharedWithDownstreamToolchain = 1;
}

def DeviceMaxInputParamSizeInBytes : BiShengIRCompileInternalStateOpt<
  "Device max input parameter size in bytes.",
  "size_t",
  "1536"
>;

def SimtStackLimit : BiShengIRCompileInternalStateOpt<
  "Per-thread stack size limit (bytes) for SIMT kernels. The compiler fails "
  "compilation if a kernel's per-thread stack usage exceeds this limit. If "
  "unset, the check is skipped — Triton-Ascend owns the policy (env var, "
  "default) and always forwards a resolved value. Set to a negative value "
  "to disable the check; 0 is a valid (strict) limit.",
  "int32_t",
  "-1"
> {
  bit isSharedWithDownstreamToolchain = 1;
}

def UseDPX : BiShengIRCompileOpt<
  "Enable SIMT lowering through DPX Dialect.",
  "bool",
  "true"
> {
  bit isSharedWithDownstreamToolchain = 1;
}

def SetMaxPipelineMultibuffer : HIVMOptimizationControlOptions<
  "Maximum number of multibuffers for pipeline staging. ",
  "unsigned",
  "0"
>;

} // let optionScope = ["A5_ONLY"]

#endif // BISHENGIR_TOOLS_BISHENGIR_COMPILE_OPTIONS_TD
