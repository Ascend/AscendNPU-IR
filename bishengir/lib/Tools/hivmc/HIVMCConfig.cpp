//===------------- HIVMCConfig.cpp - HIVMC Compile Config -----*- C++-*----===//
//
// Copyright 2025 Huawei Technologies Co., Ltd.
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
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

// TODO: change to use Options.td to determine whether to pass the argument
// to hivmc, currently use full bishengir-compile options
#include "bishengir/Config/bishengir-config.h"
#include "bishengir/Tools/hivmc/Config.h"
#include "bishengir/Tools/hivmc/HIVMC.h"

#include "llvm/ADT/STLExtras.h" // interleaveComma
#include "llvm/Support/CommandLine.h"
#include "llvm/Support/Debug.h"
#include "llvm/Support/Error.h"
#include "llvm/Support/ErrorHandling.h" // report_fatal_error
#include "llvm/Support/ManagedStatic.h"
#include <unordered_map>
#include <functional>

using namespace bishengir;
using namespace llvm;

namespace {

static cl::OptionCategory featCtrlCategory("HIVMC Feature Control Options");
static cl::OptionCategory dfxCtrlCategory("HIVMC DFX Control Options");
static cl::OptionCategory
    generalOptCategory("HIVMC General Optimization Options");
static cl::OptionCategory
    hfusionOptCategory("HIVMC HFusion Optimization Options");
static cl::OptionCategory hivmOptCategory("HIVMC HIVM Optimization Options");
static cl::OptionCategory targetCategory("HIVMC Target Options");
static cl::OptionCategory
    simtOptCategory("HIVMC SIMT Optimization Options");

/// This class is intended to manage the handling of command line options for
/// creating bishengir-compile config. This is a singleton.
/// Options that are not exposed to the user should not be added here.
struct HIVMCMainConfigCLOptions : public HIVMCMainConfig {
  HIVMCMainConfigCLOptions() {
    // These options are static but all uses ExternalStorage to initialize the
    // members of the parent class. This is unusual but since this class is a
    // singleton it basically attaches command line option to the singleton
    // members.

    // -------------------------------------------------------------------------//
    //                       Feature control options
    // -------------------------------------------------------------------------//

#if BISHENGIR_ENABLE_TORCH_CONVERSIONS
    static cl::opt<bool, /*ExternalStorage=*/true> enableTorchCompile(
        "enable-torch-compile", cl::desc("Enable compile from Torch dialect"),
        cl::location(enableTorchCompileFlag), cl::init(false),
        cl::cat(featCtrlCategory));
#endif

    // keeping flag so hivmc doesn't die when bishengir-hivmc-compile
    // passes triton related flags to it
    static cl::opt<bool, /*ExternalStorage=*/true> enableTritonIRCompile(
        "enable-triton-ir-compile",
        cl::desc("Enable compile from Triton dialect"),
        cl::location(enableTritonIRCompileFlag), cl::init(false),
        cl::cat(featCtrlCategory));

    static cl::opt<bool, /*ExternalStorage=*/true> enableLayoutOptimization(
        "enable-layout-optimization", cl::desc("Enable Layout Optimization"),
        cl::location(enableLayoutOptimizationFlag), cl::init(false));

    static cl::opt<bool, /*ExternalStorage=*/true> enableMixedCV(
        "enable-mixed-cv", cl::desc("Enable mixed CV compilation"),
        cl::location(enableMixedCVFlag), cl::init(false));

    static cl::opt<bool, /*ExternalStorage=*/true> enableTritonKernelCompile(
        "enable-triton-kernel-compile",
        cl::desc("Enable Triton kernel compile (lowered from triton-adaptor)"),
        cl::location(enableTritonKernelCompileFlag), cl::init(false),
        cl::cat(featCtrlCategory));

    static cl::opt<bool, /*ExternalStorage=*/true> disableFFTS(
        "disable-ffts", cl::desc("Force disabling FFTS."),
        cl::location(disableFFTSFlag), cl::init(false));

    static cl::opt<bool, /*ExternalStorage=*/true> disableFMA(
        "disable-fma", cl::desc("Force disabling FMA."),
        cl::location(disableFMAFlag), cl::init(false));

    static cl::opt<bool, /*ExternalStorage=*/true> disableHFusionVectorize(
        "disable-hfusion-vectorize",
        cl::desc("Disable hfusion auto vectorize."),
        cl::location(disableHFusionVectorizeFlag), cl::init(false));

    static cl::opt<bool, /*ExternalStorage=*/true> enableFullSIMT(
        "pure-simt", cl::desc("SIMT only compile."),
        cl::location(enableSIMTOnlyFlag), cl::init(false));

    static cl::opt<int, /*ExternalStorage=*/true> simtVFDynamicSize(
        "simt-vf-dynamic-size",
        cl::desc("Dynamic ub size(KB) for simt VF. Default is 216."),
        cl::location(simtVFDynamicSizeFlag), cl::init(216));

    static cl::list<int64_t> gridDim(
        "simt-triton-grid",
        cl::CommaSeparated, // allow comma-separated like 2,2,2
        cl::desc(
            "Grid dimensions (e.g., -simt-triton-grid=2,2,2). Default is 1."),
        cl::ZeroOrMore);
    gridDimCLPtr = std::addressof(gridDim);

    static cl::opt<bool, /*ExternalStorage=*/true> enableHFusionCompile(
        "enable-hfusion-compile", cl::desc("Enable BiShengHIR HFusion compile"),
        cl::location(enableHFusionCompileFlag), cl::init(false),
        cl::cat(featCtrlCategory));

    static cl::opt<bool, /*ExternalStorage=*/true> enableHIVMCompile(
        "enable-hivm-compile", cl::desc("Enable BiShengHIR HIVM compile"),
        cl::location(enableHIVMCompileFlag), cl::init(true),
        cl::cat(featCtrlCategory));

#if (!BISHENGIR_PUBLISH)
    static cl::opt<bool, /*ExternalStorage=*/true> enableLIRCompile(
        "enable-lir-compile", cl::desc("Enable BiShengLIR compile"),
        cl::location(enableLIRCompileFlag), cl::init(true),
        cl::cat(featCtrlCategory));
#endif

    // TODO: remove it after changing -enable-lir-compile to control if compile
    // lowering hivm to binary.
    static cl::opt<bool, /*ExternalStorage=*/true> onlyRunHIVMPipeline(
        "only-run-hivm-pipeline", cl::desc("Only run BiShengHIR HIVM pipeline"),
        cl::location(onlyRunHIVMPipelineFlag), cl::init(false),
        cl::cat(featCtrlCategory));

    static cl::opt<bool, /*ExternalStorage=*/true> enableManageHostResources(
        "enable-manage-host-resources",
        cl::desc("Enable managing resource for Host functions"),
        cl::location(enableManageHostResourcesFlag), cl::init(false),
        cl::cat(featCtrlCategory));

    static cl::opt<bool, /*ExternalStorage=*/true> enableStaticBarePtr(
        "enable-static-bare-ptr",
        cl::desc("Enable generating bare ptr calling convention for static "
                 "shaped kernels"),
        cl::location(enableStaticBarePtrFlag), cl::init(true),
        cl::cat(featCtrlCategory));

    static cl::opt<bool, /*ExternalStorage=*/true> enableBinRelocation(
        "enable-bin-relocation", cl::desc("Enable binary relocation"),
        cl::location(enableBinRelocationFlag), cl::init(true),
        cl::cat(featCtrlCategory));

    static cl::opt<bool, /*ExternalStorage=*/true> enableSymbolAnalysis(
        "enable-symbol-analysis", cl::desc("Enable symbol analysis"),
        cl::location(enableSymbolAnalysisFlag), cl::init(false),
        cl::cat(featCtrlCategory));

    static cl::opt<bool, /*ExternalStorage=*/true> enableVFFusion(
        "enable-vf-fusion", cl::desc("Enable vf fusion"),
        cl::location(enableVFFusionFlag), cl::init(false),
        cl::cat(featCtrlCategory));

    static cl::opt<bool, /*ExternalStorage=*/true> enableTreeReduce(
        "enable-tree-reduce", cl::desc("Enable tree reduce"),
        cl::location(enableTreeReduceFlag), cl::init(false),
        cl::cat(featCtrlCategory));

    static cl::opt<bool, /*ExternalStorage=*/true> skipScope(
        "skip-scope", cl::desc("Skip passes like flattenOps when scope exists"),
        cl::location(skipScopeFlag), cl::init(true), cl::cat(featCtrlCategory));

    static cl::opt<bool, /*ExternalStorage=*/true> enableAutoVectorizeV2(
        "enable-auto-vectorize-v2", cl::desc("Enable auto vectorize v2"),
        cl::location(enableAutoVectorizeV2Flag), cl::init(false),
        cl::cat(featCtrlCategory));

    static cl::opt<bool, /*ExternalStorage=*/true> enableHighPrecision(
        "enable-high-precision",
        cl::desc("Enable high precision calculation for sin/cos in HFusion"),
        cl::location(enableHighPrecisionFlag), cl::init(false),
        cl::cat(featCtrlCategory));

#if BISHENGIR_ENABLE_TORCH_CONVERSIONS
    static cl::opt<bool, /*ExternalStorage=*/true> ensureNoImplicitBroadcast(
        "ensure-no-implicit-broadcast",
        cl::desc("Whether to ensure that there is no implicit broadcast "
                 "semantics. If there is a dynamic to dynamic dim "
                 "broadcast, raise a runtime error."),
        cl::location(ensureNoImplicitBroadcastFlag), cl::init(false),
        cl::cat(featCtrlCategory));
#endif

    static cl::opt<bool, /*ExternalStorage=*/true> saveLinkedIR(
        "save-linked-ir",
        cl::desc("Enable saving linked IR before compile to binary"),
        cl::location(this->saveLinkedIR), cl::init(false));

    static cl::opt<bool, /*ExternalStorage=*/true> enableMultiKernel(
        "enable-hfusion-multi-kernel",
        cl::desc("When disabled, graph must fuse as single kernel; when "
                 "enabled, outline multiple kernels."),
        cl::location(enableMultiKernelFlag), cl::init(false),
        cl::cat(featCtrlCategory));

    static cl::opt<int32_t, /*ExternalStorage=*/true> numWarps(
        "num-warps", cl::desc("Number of warps"), cl::location(numWarpsFlag),
        cl::init(4), cl::cat(featCtrlCategory));

    static cl::opt<int32_t, /*ExternalStorage=*/true> threadsPerWarp(
        "threads-per-warp", cl::desc("Number of threads per warp"),
        cl::location(threadsPerWarpFlag), cl::init(32),
        cl::cat(featCtrlCategory));

    static cl::opt<int32_t, /*ExternalStorage=*/true> sharedDynamicSize(
        "shared-mem-dynamic-size",
        cl::desc("Dynamic size of shared memory (in bytes)"),
        cl::location(sharedDynamicSizeFlag), cl::init(122880),
        cl::cat(featCtrlCategory));

    // -------------------------------------------------------------------------//
    //                           DFX control options
    // -------------------------------------------------------------------------//

#if (!BISHENGIR_PUBLISH)
    static cl::opt<bool, /*ExternalStorage=*/true> enableCpuTraceIntrinsic(
        "enable-cpu-trace-intrinsic",
        cl::desc("Enable to generate host-accepted IR by eliminating HIVM "
                 "special traits"),
        cl::location(enableCpuTraceIntrinsicFlag), cl::init(false),
        cl::cat(dfxCtrlCategory));
#endif
    static cl::opt<std::string, /*ExternalStorage=*/true> enableSaveTemps(
        "save-temps",
	cl::desc("Save intermediate compilation results to specified directory"),
        cl::location(saveTempsFlag), cl::init(""),
        cl::cat(dfxCtrlCategory));
    static cl::opt<bool, /*ExternalStorage=*/true> protonEnableCollectionGuards(
        "proton-enable-collection-guards",
        cl::desc("Emit experimental A5 Proton collector drains (delays and "
                 "reserved markers)."),
        cl::location(protonEnableCollectionGuardsFlag), cl::init(true),
        cl::cat(dfxCtrlCategory));

    static cl::opt<bool, /*ExternalStorage=*/true> enableSanitizer(
        "enable-sanitizer", cl::desc("Enable ascend sanitizer"),
        cl::location(enableSanitizerFlag), cl::init(false),
        cl::cat(dfxCtrlCategory));

    static cl::opt<bool, /*ExternalStorage=*/true> enableDebugVariables(
        "enable-debug-variables", cl::desc("Enable debug variables"),
        cl::location(enableDebugVariablesFlag), cl::init(false),
        cl::cat(dfxCtrlCategory));

    static cl::opt<bool, /*ExternalStorage=*/true> enableDebugInfo(
        "enable-debug-info", cl::desc("Enable debug info"),
        cl::location(enableDebugInfoFlag), cl::init(false),
        cl::cat(dfxCtrlCategory));

    static cl::opt<bool, /*ExternalStorage=*/true>
        enablePrintMemoryAllocatedSize(
            "enable-print-memory-allocated-size",
            cl::desc("Enable print memory allocated size"),
            cl::location(enablePrintMemoryAllocatedSizeFlag), cl::init(false),
            cl::cat(dfxCtrlCategory));

    // -------------------------------------------------------------------------//
    //                        Output setting options
    // -------------------------------------------------------------------------//

    static cl::opt<std::string, /*ExternalStorage=*/true> outputFile(
        "o", cl::desc("Specify output bin name"), cl::location(outputFileFlag),
        cl::init("-"));

    // -------------------------------------------------------------------------//
    //                  General optimization control options
    // -------------------------------------------------------------------------//

    static cl::opt<bool, /*ExternalStorage=*/true> enableAutoMultiBuffer(
        "enable-auto-multi-buffer", cl::desc("Enable auto multi buffer"),
        cl::location(enableAutoMultiBufferFlag), cl::init(false),
        cl::cat(generalOptCategory));

    static cl::opt<bool, /*ExternalStorage=*/true> enableDropUnitDims(
        "enable-drop-unit-dims", cl::desc("Enable drop-unit-dims pass"),
        cl::location(enableDropUnitDimsFlag), cl::init(true),
        cl::cat(generalOptCategory));

    static cl::opt<bool, /*ExternalStorage=*/true> enableFlatten(
        "enable-flatten", cl::desc("Enable flatten pass"),
        cl::location(enableFlattenFlag), cl::init(true),
        cl::cat(generalOptCategory));

    static cl::opt<int, /*ExternalStorage=*/true> simtOptimizationMode(
            "simt-optimization-mode",
            cl::desc("set simt optimiation mode"),
            cl::location(simtOptimizationModeFlag), cl::init(900101));

    static cl::alias enableBishengirSimtOptimization(
            "enable-bishengir-simt-optimization",
            cl::desc("alias for simt-optimziation-mode"),
            cl::aliasopt(simtOptimizationMode));

    static cl::opt<int32_t> simtStackLimitOpt(
    "simt-stack-limit",
    cl::desc("Per-thread stack size limit (bytes) for SIMT kernels. The "
             "compiler fails compilation if a kernel's per-thread stack "
             "usage exceeds this limit. If unset, the check is skipped "
             "— Triton-Ascend owns the policy (env var, default) and "
             "always forwards a resolved value. Set to a negative value "
             "to disable the check; 0 is a valid (strict) limit."),
    cl::value_desc("bytes-per-thread"),
    cl::callback([this](const int32_t &v) {
      this->simtStackLimitFlag = v;   // populate the std::optional<int32_t>
    }));

    static cl::opt<std::string, /*ExternalStorage=*/true> tritonMetadataOutput(
        "triton-metadata-output",
        cl::desc("File to dump triton metadata. -- means stdout"),
        cl::location(tritonMetadataOutputPath), cl::init(""));

    static cl::opt<bool, /*ExternalStorage=*/true> enableSIMTFastDiv(
        "enable-simt-fast-div",
        cl::desc("Enable SIMT fast division optimization"),
        cl::location(enableSIMTFastDivFlag), cl::init(false),
        cl::cat(simtOptCategory));

    static cl::opt<bool, /*ExternalStorage=*/true> disableDecomposeReduction(
        "disable-decompose-reduction",
        cl::desc("Disable SIMT decompose reduction pass"),
        cl::location(disableDecomposeReductionFlag), cl::init(false),
        cl::cat(simtOptCategory));

    static cl::opt<bool, /*ExternalStorage=*/true> disableReorderInstruction(
        "disable-reorder-instruction",
        cl::desc("Disable SIMT reorder instruction pass"),
        cl::location(disableReorderInstructionFlag), cl::init(false),
        cl::cat(simtOptCategory));

    static cl::opt<bool, /*ExternalStorage=*/true> enableSimtReorderInstruction(
        "enable-simt-reorder-instruction",
        cl::desc("Enable SIMT reorder instruction pattern"),
        cl::location(enableSimtReorderInstructionFlag), cl::init(false),
        cl::cat(simtOptCategory));

    static cl::opt<bool, /*ExternalStorage=*/true>
        limitAutoMultiBufferOnlyForLocalBuffer(
            "limit-auto-multi-buffer-only-for-local-buffer",
            cl::desc("When enable-auto-multi-buffer = true, limit it only "
                     "work for local buffer"),
            cl::location(limitAutoMultiBufferOnlyForLocalBufferFlag),
            cl::init(true), cl::cat(generalOptCategory));

    static cl::opt<MultiBufferStrategy, /*ExternalStorage=*/true>
        limitAutoMultiBufferOfLocalBuffer(
            "limit-auto-multi-buffer-of-local-buffer",
            cl::desc("When enable-auto-multi-buffer = true, limit local buffer "
                     "mode"),
            cl::location(limitAutoMultiBufferOfLocalBufferFlag),
            cl::init(MultiBufferStrategy::CUBE_NO_L0C),
            cl::values(clEnumValN(MultiBufferStrategy::NO_LIMIT, "no-limit",
                                  "No limit"),
                       clEnumValN(MultiBufferStrategy::CUBE_NO_L0C, "no-l0c",
                                  "Disable l0c multi buffer")),
            cl::cat(generalOptCategory));

    static cl::opt<MultiBufferStrategy, /*ExternalStorage=*/true>
        limitMixAutoMultiBufferBuffer(
            "limit-auto-multi-buffer-buffer",
            cl::desc("When enable-auto-multi-buffer = true, limit it only-only "
                     "only-cube, only-vector Or no limit"),
            cl::location(limitMixAutoMultiBufferBufferFlag),
            cl::init(MultiBufferStrategy::ONLY_CUBE),
            cl::values(clEnumValN(MultiBufferStrategy::NO_LIMIT, "no-limit",
                                  "No limit"),
                       clEnumValN(MultiBufferStrategy::ONLY_CUBE, "only-cube",
                                  "Limit to only cube"),
                       clEnumValN(MultiBufferStrategy::ONLY_VECTOR,
                                  "only-vector", "Limit to only vector")),
            cl::cat(generalOptCategory));

    static cl::opt<unsigned, /*ExternalStorage=*/true> workspaceMultiBufferNum(
        "set-workspace-multibuffer",
        cl::desc(
            "Override number of multibuffers for workspace, defaults to 2"),
        cl::location(workspaceMultiBufferNumFlag), cl::init(2),
        cl::cat(generalOptCategory));

    static cl::opt<bool, /*ExternalStorage=*/true> enableAutoBindSubBlock(
        "enable-auto-bind-sub-block", cl::desc("Enable auto bind sub block"),
        cl::location(enableAutoBindSubBlockFlag), cl::init(true),
        cl::cat(generalOptCategory));

    static cl::opt<bool, /*ExternalStorage=*/true> enableDeterministicComputing(
        "enable-deterministic-computing",
        cl::desc("If enabled, the computation result is deterministic. If "
                 "disabled, we will enable extra optimizations that might "
                 "boost performance, e.g. bind reduce to multiple cores. "
                 "However, the result will be non-deterministic."),
        cl::location(enableDeterministicComputingFlag), cl::init(true),
        cl::cat(generalOptCategory));

    static cl::opt<bool, /*ExternalStorage=*/true> enableCodeMotion(
        "enable-code-motion", cl::desc("Enable code-motion/subset-hoist"),
        cl::location(enableCodeMotionFlag), cl::init(true),
        cl::cat(generalOptCategory));

    static cl::opt<bool, /*ExternalStorage=*/true> enableOpsReorder(
        "enable-ops-reorder", cl::desc("Enable ops reorder to opt pipeline"),
        cl::location(enableOpsReorderFlag), cl::init(true),
        cl::cat(generalOptCategory));

    static cl::opt<bool, /*ExternalStorage=*/true> enableTuningMode(
        "enable-tuning-mode",
        cl::desc("Enable tuning mode and will not try compile multi times in "
                 "case of plan memory failure"),
        cl::location(enableTuningModeFlag), cl::init(false),
        cl::cat(generalOptCategory));

    static cl::opt<unsigned, /*ExternalStorage=*/true> blockDim(
        "block-dim", cl::desc("Number of blocks to use"),
        cl::location(blockDimFlag), cl::init(1), cl::cat(generalOptCategory));

    static cl::opt<int32_t, /*ExternalStorage=*/true> enableVfMergeLevel(
        "enable-vf-merge-level",
        cl::desc("Enable vector function merge with level"),
        cl::location(enableVfMergeLevelFlag), cl::init(1));

    // -------------------------------------------------------------------------//
    //                  HFusion optimization control options
    // -------------------------------------------------------------------------//

    static cl::opt<int32_t, /*ExternalStorage=*/true> maxHorizontalFusionSize(
        "hfusion-max-horizontal-fusion-size",
        cl::desc("Number of horizontal fusion attempt (Default: unlimited)"),
        cl::location(maxHorizontalFusionSizeFlag), cl::init(-1),
        cl::cat(hfusionOptCategory));

    static cl::opt<int32_t, /*ExternalStorage=*/true> maxFusedElementwiseOps(
        "hfusion-max-fused-elementwise-ops",
        cl::desc("Maximum number of elementwise ops to fuse in "
                 "PreVectorizationFusion (Default: unlimited)"),
        cl::location(maxFusedElementwiseOpsFlag), cl::init(-1),
        cl::cat(hfusionOptCategory));

    static cl::opt<int32_t, /*ExternalStorage=*/true>
        maxFusedOpsInAutoVectorizeV2(
            "hfusion-max-fused-ops-in-auto-vectorize-v2",
            cl::desc("Maximum number of ops to fuse in AutoVectorizeV2 "
                     "(Default: pass default)"),
            cl::location(maxFusedOpsInAutoVectorizeV2Flag), cl::init(-1),
            cl::cat(hfusionOptCategory));

    static cl::opt<bool, /*ExternalStorage=*/true> enableCountBufferDmaOpt(
        "enable-hfusion-count-buffer-dma-opt",
        cl::desc("If enabled, the buffer used by DMA operations will not "
                 "be reused by Vector operations"),
        cl::location(enableCountBufferDmaOptFlag), cl::init(false),
        cl::cat(hfusionOptCategory));

    static cl::opt<int64_t, /*ExternalStorage=*/true> maxBufferCntTuning(
        "hfusion-max-buffer-count-tuning",
        cl::desc("Max buffer count tuning in HFusion auto schedule"),
        cl::location(maxBufferCntTuningFlag), cl::init(0),
        cl::cat(hfusionOptCategory));

    static cl::list<int64_t> cubeTilingTuning(
        "hfusion-cube-tiling-tuning",
        cl::desc("Cube block size tuning in HFusion auto schedule"),
        cl::CommaSeparated, cl::cat(hfusionOptCategory));
    cubeTilingTuningCLPtr = std::addressof(cubeTilingTuning);

    static cl::opt<bool, /*ExternalStorage=*/true>
        enableHIVMInjectBarrierAllSync(
            "enable-hivm-inject-barrier-all-sync",
            cl::desc("Enable barrier all mode for HIVM inject sync"),
            cl::location(enableHIVMInjectBarrierAllSyncFlag), cl::init(false),
            cl::cat(hivmOptCategory));

    static cl::opt<bool, /*ExternalStorage=*/true> enableInjectBlockAllSync(
        "enable-hivm-inject-block-all-sync",
        cl::desc("Enable inject all block sync for HIVM inject block sync"),
        cl::location(enableInjectBlockAllSyncFlag), cl::init(false),
        cl::cat(hivmOptCategory));

    static cl::opt<bool, /*ExternalStorage=*/true> disableAutoInjectBlockSync(
        "disable-auto-inject-block-sync",
        cl::desc("Disable auto generating sync block wait/set by "
                 "InjectBlockSync pass"),
        cl::location(disableAutoInjectBlockSyncFlag), cl::init(false),
        cl::cat(hivmOptCategory));

    static cl::opt<bool, /*ExternalStorage=*/true> enableHIVMGraphSyncSolver(
        "enable-hivm-graph-sync-solver",
        cl::desc("Enable HIVM Graph-Sync-Solver pass to do auto-sync."),
        cl::location(enableHIVMGraphSyncSolverFlag), cl::init(false),
        cl::cat(hivmOptCategory));

    static cl::opt<bool, /*ExternalStorage=*/true> enableUnitFlagSync(
        "enable-hivm-unit-flag-sync",
        cl::desc("Enable inject sync pass to use unit-flag modes for "
                 "synchronization"),
        cl::location(enableUnitFlagSyncFlag), cl::init(false));

    static cl::opt<bool, /*ExternalStorage=*/true> enableAutoCVBalance(
        "enable-hivm-auto-cv-balance",
        cl::desc("Enable balancing during cv-pipelining"),
        cl::location(enableAutoCVBalanceFlag), cl::init(true),
        cl::cat(hivmOptCategory));

    static cl::opt<bool, /*ExternalStorage=*/true> enableGlobalWorkspaceReuse(
        "enable-hivm-global-workspace-reuse",
        cl::desc("Enable global workspace reuse"),
        cl::location(enableGlobalWorkspaceReuseFlag), cl::init(false),
        cl::cat(hivmOptCategory));

    static cl::opt<bool, /*ExternalStorage=*/true> enableAutoStorageAlign(
        "enable-hivm-auto-storage-align",
        cl::desc("Enable mark/enable storage align"),
        cl::location(enableAutoStorageAlignFlag), cl::init(true),
        cl::cat(hivmOptCategory));

    static cl::opt<bool, /*ExternalStorage=*/true> enableFusedMultiplyAdd(
        "enable-fused-multiply-add", cl::desc("Enable fused multiply add"),
        cl::location(enableFusedMultiplyAddFlag), cl::init(false),
        cl::cat(hivmOptCategory));

    static cl::opt<bool, /*ExternalStorage=*/true> enableND2NZOnVector(
        "enable-hivm-nd2nz-on-vector", cl::desc("Enable nd2nz on vector"),
        cl::location(enableND2NZOnVectorFlag), cl::init(false),
        cl::cat(hivmOptCategory));

    static cl::opt<bool, /*ExternalStorage=*/true> enableAutoBlockifyLoop(
        "enable-auto-blockify-loop",
        cl::desc("Enable auto loop on blocks for all parallel"),
        cl::location(enableAutoBlockifyLoopFlag), cl::init(false),
        cl::cat(hivmOptCategory));

    static cl::opt<int, /*ExternalStorage=*/true> maxReductionSplitNum(
        "max-reduction-split", cl::desc("Max split times for reductionLoop."),
        cl::location(maxReductionSplitNumFlag), cl::init(1),
        cl::cat(hivmOptCategory));

    // -------------------------------------------------------------------------//
    //                            Target options
    // -------------------------------------------------------------------------//

    static cl::opt<mlir::hacc::TargetDevice, /*ExternalStorage=*/true> target(
        "target", cl::desc("Target device name"),
        cl::location(targetBackendFlag),
        cl::init(mlir::hacc::TargetDevice::Unknown),
        cl::values(
#define TO_STRING(x) #x
#define REGISTER_TARGET(TARGET)                                                \
  clEnumValN(mlir::hacc::TargetDevice::TARGET, TO_STRING(TARGET),              \
             TO_STRING(TARGET))
            // Ascend910B series
            REGISTER_TARGET(Ascend910B1), REGISTER_TARGET(Ascend910B2),
            REGISTER_TARGET(Ascend910B3), REGISTER_TARGET(Ascend910B4),
            // Ascend910_93 series
            REGISTER_TARGET(Ascend910_9362), REGISTER_TARGET(Ascend910_9372),
            REGISTER_TARGET(Ascend910_9381), REGISTER_TARGET(Ascend910_9382),
            REGISTER_TARGET(Ascend910_9391), REGISTER_TARGET(Ascend910_9392),
            // Ascend310B series
            REGISTER_TARGET(Ascend310B1), REGISTER_TARGET(Ascend310B2),
            REGISTER_TARGET(Ascend310B3), REGISTER_TARGET(Ascend310B4),
            // Ascend950 series
            REGISTER_TARGET(Ascend950), REGISTER_TARGET(Ascend910_950z),
            REGISTER_TARGET(Ascend910_9579), REGISTER_TARGET(Ascend910_957b),
            REGISTER_TARGET(Ascend910_957d), REGISTER_TARGET(Ascend910_9581),
            REGISTER_TARGET(Ascend910_9589), REGISTER_TARGET(Ascend910_958a),
            REGISTER_TARGET(Ascend910_958b), REGISTER_TARGET(Ascend910_9599),
            REGISTER_TARGET(Ascend950PR_950z),
            REGISTER_TARGET(Ascend950PR_9579),
            REGISTER_TARGET(Ascend950PR_9579x),
            REGISTER_TARGET(Ascend950PR_957a),
            REGISTER_TARGET(Ascend950PR_957b),
            REGISTER_TARGET(Ascend950PR_957c),
            REGISTER_TARGET(Ascend950PR_957d),
            REGISTER_TARGET(Ascend950PR_9589),
            REGISTER_TARGET(Ascend950PR_958a),
            REGISTER_TARGET(Ascend950PR_958b),
            REGISTER_TARGET(Ascend950PR_958c),
            REGISTER_TARGET(Ascend950PR_958d),
            REGISTER_TARGET(Ascend950PR_9599),
            REGISTER_TARGET(Ascend950PR_959a),
            REGISTER_TARGET(Ascend950PR_959b),
            REGISTER_TARGET(Ascend950PR_957bx),
            REGISTER_TARGET(Ascend950PR_958bx),
            REGISTER_TARGET(Ascend950DT_950x),
            REGISTER_TARGET(Ascend950DT_950y),
            REGISTER_TARGET(Ascend950DT_9571),
            REGISTER_TARGET(Ascend950DT_9572),
            REGISTER_TARGET(Ascend950DT_9573),
            REGISTER_TARGET(Ascend950DT_9574),
            REGISTER_TARGET(Ascend950DT_9575),
            REGISTER_TARGET(Ascend950DT_9576),
            REGISTER_TARGET(Ascend950DT_9577),
            REGISTER_TARGET(Ascend950DT_9578),
            REGISTER_TARGET(Ascend950DT_9581),
            REGISTER_TARGET(Ascend950DT_9581x),
            REGISTER_TARGET(Ascend950DT_9582),
            REGISTER_TARGET(Ascend950DT_9582x),
            REGISTER_TARGET(Ascend950DT_9583),
            REGISTER_TARGET(Ascend950DT_9584),
            REGISTER_TARGET(Ascend950DT_9585),
            REGISTER_TARGET(Ascend950DT_9586),
            REGISTER_TARGET(Ascend950DT_9587),
            REGISTER_TARGET(Ascend950DT_9588),
            REGISTER_TARGET(Ascend950DT_9591),
            REGISTER_TARGET(Ascend950DT_9592),
            REGISTER_TARGET(Ascend950DT_9595),
            REGISTER_TARGET(Ascend950DT_9596),
            REGISTER_TARGET(Ascend950DT_95A1),
            REGISTER_TARGET(Ascend950DT_95A2),
            REGISTER_TARGET(Ascend950DT_9572x),
            // Ascend960DT series
            REGISTER_TARGET(Ascend960), REGISTER_TARGET(Ascend960DT_969B5),
            REGISTER_TARGET(Ascend960DT_969B6),
            REGISTER_TARGET(Ascend960DT_968B7),
            REGISTER_TARGET(Ascend960DT_966B7),
            REGISTER_TARGET(Ascend960DT_966B8),
            REGISTER_TARGET(Ascend960DT_961BY),
            REGISTER_TARGET(Ascend960DT_961BZ),
            // Ascend960PR series
            REGISTER_TARGET(Ascend960PR_969A1),
            REGISTER_TARGET(Ascend960PR_964A1),
            REGISTER_TARGET(Ascend960PR_936A1), REGISTER_TARGET(Unknown)
#undef REGISTER_TARGET
#undef TO_STRING
                ),
        cl::cat(targetCategory));

    // -------------------------------------------------------------------------//
    //                       Extra device/host BC options                            //
    // -------------------------------------------------------------------------//

    static cl::opt<std::string, /*ExternalStorage=*/true> extraDeviceBC(
        "link-aicore-bitcode",
        cl::desc("Extra device bitcode files to link (comma-separated)"),
        cl::value_desc("path1.bc,path2.bc"),
        cl::location(extraDeviceBCRawFlag),
        cl::init(""),
        cl::cat(targetCategory));

    static cl::opt<std::string, /*ExternalStorage=*/true> extraHostBC(
        "link-host-bitcode",
        cl::desc("Extra host bitcode files to link (comma-separated)"),
        cl::value_desc("path1.bc,path2.bc"),
        cl::location(extraHostBCRawFlag),
        cl::init(""),
        cl::cat(targetCategory));

    // -------------------------------------------------------------------------//
    //                            Other options
    // -------------------------------------------------------------------------//

    static cl::opt<bool, /*ExternalStorage=*/true> allowUnregisteredDialects(
        "allow-unregistered-dialect",
        cl::desc("Allow operation with no registered dialects"),
        cl::location(allowUnregisteredDialectsFlag), cl::init(false));

    // when enableSanitizer is true, enable printDebugInfoOpt
    auto &opts = cl::getRegisteredOptions();
    if ((enableSanitizer || enableDebugInfo) &&
        (opts.count("mlir-print-debuginfo") != 0)) {
      static_cast<cl::opt<bool> *>(opts["mlir-print-debuginfo"])
          ->setValue(true);
    }

    static cl::opt<bool, /*ExternalStorage=*/true> useDPX(
        "use-dpx", cl::desc("Enable SIMT lowering through DPX Dialect."),
        cl::location(useDPXFlag), cl::init(true));

    static cl::opt<std::string, /*ExternalStorage=*/true> appendBishengOptions(
        "append-bisheng-options",
        cl::desc("Append options when calling bisheng"),
        cl::location(appendBishengOptionsFlag), cl::init(""));

    static llvm::cl::opt<std::string, /*ExternalStorage=*/true>
        debugLlvmActions("debug-llvm", llvm::cl::desc("Debug LLVM action list"),
                         cl::location(debugLLVMActions), cl::init(""));

    static llvm::cl::opt<std::string, /*ExternalStorage=*/true>
        debugLlvmCacheFilePath("debug-llvm-cache-file-path",
                               llvm::cl::desc("Debug LLVM cache file path"),
                               cl::location(debugLLVMCacheFilePath),
                               cl::init(""));
  }

  /// Set the callback to get the tiling tuning.
  void setCubeTilingTuningCallback();
  void setGridDimCallback();

  /// Pointer to static cubeTilingTuning variable in constructor.
  cl::list<int64_t> *cubeTilingTuningCLPtr = nullptr;
  cl::list<int64_t> *gridDimCLPtr = nullptr;
};
} // namespace

ManagedStatic<HIVMCMainConfigCLOptions> clOptionsConfig;

void HIVMCMainConfig::registerCLOptions() {
  // Make sure that the options struct has been initialized.
  *clOptionsConfig;

  clOptionsConfig->setCubeTilingTuningCallback();
  clOptionsConfig->setGridDimCallback();
}

HIVMCMainConfig HIVMCMainConfig::createFromCLOptions() {
  // Enforce <= 3 items
  if (clOptionsConfig->gridDimFlags.size() > 3) {
    report_fatal_error(
        "Invalid --simt-triton-grid: at most 3 elements allowed x,y,z.\n");
  }
  clOptionsConfig->setCubeTilingTuningCallback();
  StringTmpPath path(clOptionsConfig->outputFile());
  llvm::cantFail(llvm::errorCodeToError(hivmcCanonicalizePath(path)),
                 "failed to canonicalize output file path.");
  clOptionsConfig->setOutputFile(path.str().str());

  // Parse comma-separated extra device BC paths
  std::string extraDeviceBcStr = clOptionsConfig->extraDeviceBCRawFlag;
  if (!extraDeviceBcStr.empty()) {
    std::vector<std::string> paths;
    llvm::StringRef str(extraDeviceBcStr);
    llvm::StringRef token;
    while (!str.empty()) {
      std::tie(token, str) = str.split(',');
      if (!token.empty())
        paths.push_back(token.str());
    }
    clOptionsConfig->setExtraDeviceBCPaths(paths);
  }

  // Parse comma-separated extra host BC paths
  std::string extraHostBcStr = clOptionsConfig->extraHostBCRawFlag;
  if (!extraHostBcStr.empty()) {
    std::vector<std::string> paths;
    llvm::StringRef str(extraHostBcStr);
    llvm::StringRef token;
    while (!str.empty()) {
      std::tie(token, str) = str.split(',');
      if (!token.empty())
        paths.push_back(token.str());
    }
    clOptionsConfig->setExtraHostBCPaths(paths);
  }

  return *clOptionsConfig;
}

void HIVMCMainConfigCLOptions::setCubeTilingTuningCallback() {
  if (this->cubeTilingTuningCLPtr)
    this->cubeTilingTuningCLPtr->setCallback(
        [&](int64_t tiling) { this->cubeTilingTuningFlags.push_back(tiling); });
}

void HIVMCMainConfigCLOptions::setGridDimCallback() {
  if (this->gridDimCLPtr)
    this->gridDimCLPtr->setCallback(
        [&](int64_t grid) { this->gridDimFlags.push_back(grid); });
}
