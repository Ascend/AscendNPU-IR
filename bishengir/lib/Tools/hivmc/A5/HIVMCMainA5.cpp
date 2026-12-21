
//===-------- HIVMCMainA5.cpp - HIVMC A5 Compile Tool Support
// C++-*--------------==//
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

#include "bishengir/Dialect/HACC/Utils/Utils.h"
#include "bishengir/Dialect/HIVM/IR/HIVM.h"
#include "bishengir/Dialect/Triton/Pipelines/Passes.h"
#include "bishengir/Pass/PassManager.h"
#include "bishengir/Tools/bishengir-compile/BiShengIRCompile.h"
#include "bishengir/Tools/hivmc/AdapterSanitizer.h"
#include "bishengir/Tools/hivmc/BishengAsyncRuntime.h"
#include "bishengir/Tools/hivmc/BishengLlcBridge.h"
#include "bishengir/Tools/hivmc/Config.h"
#include "bishengir/Tools/hivmc/HIVMCA5.h"
#include "bishengir/Tools/hivmc/PassPipelineA5.h"
#include "llvm/IR/Module.h"
#include "llvm/Object/ObjectFile.h"
#include "llvm/Support/DataExtractor.h"
#include "llvm/Support/FormatVariadic.h"
#include "llvm/Support/MemoryBuffer.h"

#include "bishengir/Dialect/HIVMRegbaseIntrins/IR/HIVMRegbaseIntrins.h"

#include <optional>
#include <thread>
#include <vector>

#define DEBUG_TYPE "bishengir-compile"
#define LDBG(X) LLVM_DEBUG(llvm::dbgs() << X << "\n")

using namespace bishengir;
using namespace llvm;
using namespace mlir;
using namespace object;

namespace {

// A device compile failed for a reason the driver cannot act on, in some
// stage or tool that has already reported the details on stderr. Carries no
// message of its own and is never inspected: callers only ever tell it apart
// from a VF stack overflow, through bishengir::isVFStackOverflowError().
//
// Neither error here is ever logged or turned into an error code, because
// every one of them is classified and then consumed while the stage that
// raised it has already printed its own diagnostics. log() and
// convertToErrorCode() are implemented only because ErrorInfoBase declares
// them pure virtual; their text reaches no output, so do not phrase a
// user-facing message as if it did.
class DeviceCompileError : public llvm::ErrorInfo<DeviceCompileError> {
public:
  static char ID;

  void log(llvm::raw_ostream &os) const override {
    os << "device compile failed";
  }
  std::error_code convertToErrorCode() const override {
    return llvm::inconvertibleErrorCode();
  }
};

// A device kernel's outlined vector function is taken to have overflowed the
// VF stack; see where it is raised for how that is inferred. Private to this
// file: callers ask bishengir::isVFStackOverflowError() instead of naming the
// class, which keeps the one distinction they need out of the error taxonomy.
class VFStackOverflowError : public llvm::ErrorInfo<VFStackOverflowError> {
public:
  static char ID;

  void log(llvm::raw_ostream &os) const override {
    os << "vector function exceeded the VF stack";
  }
  std::error_code convertToErrorCode() const override {
    return llvm::inconvertibleErrorCode();
  }
};

char DeviceCompileError::ID = 0;
char VFStackOverflowError::ID = 0;

// Reduces the per-kernel failures of one device compile to the single one the
// caller can act on: a VF stack overflow wins over any other failure, since a
// mix kernel's other half may have failed for an unrelated reason. The rest
// are consumed; each stage has already reported itself on stderr.
llvm::Error
joinDeviceFailures(MutableArrayRef<std::optional<llvm::Error>> slots) {
  llvm::Error chosen = llvm::Error::success();
  bool chosenIsOverflow = false;
  for (std::optional<llvm::Error> &slot : slots) {
    if (!slot)
      continue;
    llvm::Error err = std::move(*slot);
    slot.reset();
    bool isOverflow = isVFStackOverflowError(err);
    if (!chosen || (isOverflow && !chosenIsOverflow)) {
      llvm::consumeError(std::move(chosen));
      chosen = std::move(err);
      chosenIsOverflow = isOverflow;
      continue;
    }
    llvm::consumeError(std::move(err));
  }
  return chosen;
}

static constexpr llvm::StringLiteral kSIMTModule = "hacc.simt_module";
using MixedModules = std::pair<ModuleOp, SmallVector<ModuleOp, 2>>;

// Extract aux bitcode paths from the token list of `appendBishengOptions`.
// Each `-cce-link-aicore-ll-module <path>` pair contributes one path; the
// following token is taken verbatim as a filesystem path.  Non-matching tokens
// are ignored (the caller is responsible for handling `-mllvm` and driver
// flags).  Shared by `computeFinalDeltaAuxA5` (Final Delta preload, topology-
// dependent cache-warming subset) and `compileDeviceKernel` (Native fullAux
// for submitCompile, also consumed by handleCompile's delta-preload fallback)
// so the two aux path lists stay byte-identical in construction.  The regbase
// driver's `splitBaseAuxByLane` (BiShengIRCompileMain.cpp) performs the same
// scan independently for the PreloadBase stage — that path runs before the
// for-loop and does not share tokens with this file, but the parsing rule
// (token == "-cce-link-aicore-ll-module" → next token is a path) is identical.
static std::vector<std::string>
parseAppendBishengOptionsAuxFromTokens(const std::vector<std::string> &tokens) {
  std::vector<std::string> aux;
  for (size_t i = 0; i + 1 < tokens.size(); ++i) {
    if (tokens[i] == "-cce-link-aicore-ll-module")
      aux.push_back(tokens[i + 1]);
  }
  return aux;
}

MixedModules getMixedModules(ModuleOp topMod) {
  MixedModules res;
  res.first = nullptr;
  for (auto subMod : topMod.getOps<ModuleOp>()) {
    if (subMod->hasAttr(kSIMTModule)) {
      res.second.push_back(subMod);
    } else {
      assert(!res.first && "only one main module is allowed");
      res.first = subMod;
    }
  };
  // if no main module, return the top module
  if (!res.first)
    res.first = topMod;

  return res;
}

//===--------------------------------------------------------------------===//
// Per-lane Final Delta aux resolver (distinct, cache-warming subset).
//===--------------------------------------------------------------------===//
//
// `computeFinalDeltaAuxA5` rebuilds the same ordered `auxPaths` list that
// `compileDeviceKernel` constructs for the Native path
// (appendBishengOptions aux -> extras -> metaOp -> mixAux), then takes the
// distinct subset per lane.  Submitted via `submitPreloadFinalDelta` AFTER
// the final topology is known and BEFORE `translateDeviceKernelToLLVM`, so
// the Final Delta preload overlaps LLVM19 translate on the Worker thread.
//
// `fullAux` passed to `submitCompile` is STILL built by `compileDeviceKernel`
// (unchanged): delta is a cache-warming subset, does NOT affect link order.
// `handleCompile`'s delta-preload loop is the fallback for missed paths.
//
// Both builders share `parseAppendBishengOptionsAuxFromTokens` for the
// appendBishengOptions aux segment so the two aux path lists stay
// byte-identical in construction.  The regbase driver's `splitBaseAuxByLane`
// (BiShengIRCompileMain.cpp) performs the same scan for the PreloadBase
// stage (topology-independent base aux, submitted before the retry for-loop);
// it runs in a different translation unit and does not share tokens with
// this file, but applies the same parsing rule.
//
// A5 `compileDeviceKernel` auxPaths construction:
//   auxPaths = [appendBishengOptions `-cce-link-aicore-ll-module` paths]
//              + [config.getExtraDeviceBCPaths() + bitcodePaths[coreType]]
//              + ([bitcodePaths[mixTarget]] if isMixKernel && mixHas)
static std::map<LaneKind, std::vector<std::string>>
computeFinalDeltaAuxA5(const SmallVector<ModuleOp, 2> &modules,
                       const HIVMCMainConfig &config,
                       const std::map<SubCoreTarget, std::string> &bitcodePaths,
                       bool isMixKernel, bool mixKernelHasDebugOrShmem) {
  std::map<LaneKind, std::vector<std::string>> result;
  // Parse appendBishengOptions once (same scan as compileDeviceKernel's Native
  // auxPaths construction below).  Shared via
  // parseAppendBishengOptionsAuxFromTokens so the two lists stay
  // byte-identical.
  std::vector<std::string> tokens;
  const std::string appendOpts = config.getAppendBiShengOptions();
  if (!appendOpts.empty())
    splitString(appendOpts, " ", tokens);
  std::vector<std::string> appendAuxPaths =
      parseAppendBishengOptionsAuxFromTokens(tokens);
  for (ModuleOp m : modules) {
    SubCoreTarget coreType =
        hivm::isAICModule(m) ? SubCoreTarget::AIC : SubCoreTarget::AIV;
    LaneKind lane =
        (coreType == SubCoreTarget::AIC) ? LaneKind::AIC : LaneKind::AIV;
    // Mirror compileDeviceKernel's auxPaths construction (HIVMCMainA5.cpp:294).
    SmallVector<std::string, 4> auxPaths;
    for (const std::string &p : appendAuxPaths)
      auxPaths.push_back(p);
    // bitcodePathList = extras + metaOp (compileDeviceKernel:191-199).
    for (const std::string &bc : config.getExtraDeviceBCPaths())
      auxPaths.push_back(bc);
    auto itMeta = bitcodePaths.find(coreType);
    if (itMeta != bitcodePaths.end() && !itMeta->second.empty())
      auxPaths.push_back(itMeta->second);
    if (isMixKernel && mixKernelHasDebugOrShmem) {
      SubCoreTarget mixTarget = coreType == SubCoreTarget::AIC
                                    ? SubCoreTarget::MIX_AIC
                                    : SubCoreTarget::MIX_AIV;
      auto itMix = bitcodePaths.find(mixTarget);
      if (itMix != bitcodePaths.end() && !itMix->second.empty())
        auxPaths.push_back(itMix->second);
    }
    // Distinct (first-occurrence order preserved).
    std::vector<std::string> &delta = result[lane];
    for (const std::string &p : auxPaths) {
      if (p.empty())
        continue;
      if (std::find(delta.begin(), delta.end(), p) == delta.end())
        delta.push_back(p);
    }
  }
  return result;
}

// Apply these LLVM options after caller options in both backends. TLA owns
// VF boundaries, explicit memory operations and synchronization. Frontend
// provenance does not imply TLA; ordinary instruction selection stays enabled.
SmallVector<StringRef, 12> getTlaBackendOptions(const HIVMCMainConfig &config) {
  if (!config.isTlaMode())
    return {};
  // All synchronization is supplied by the frontend or NPUIR.
  return {"--cce-vf-auto-sync=off",
          "-cce-vf-enable-vf-fusion=false",
          "-cce-vf-enable-loop-fusion=false",
          "-cce-vf-enable-vf-ldst-elimination=false",
          "-cce-vf-enable-ub-dead-st-elimination=false",
          "-cce-vf-enable-vf-inside-licm=false",
          "-cce-vf-remove-membar=false",
          "-cce-vf-prefetch=false",
          "-cce-sync-inst=off",
          "-cce-remove-auto-sync=false",
          "-cce-aicore-enable-sync=false",
          "-cce-vf-mem-bar-all=false"};
}

llvm::Expected<std::string>
compileDeviceKernel(StringRef bishengPath, const llvm::Module *llvmModule,
                    const std::string &llvmirFilepath,
                    const std::string &outputBinFilepath,
                    SubCoreTarget coreType, const HIVMCMainConfig &config,
                    bool isMixKernel, bool mixKernelHasDebugOrShmem,
                    const std::map<SubCoreTarget, std::string> &bitcodePaths) {
  bool regbaseCompile = hacc::utils::isRegBasedArch(config.getTargetBackend());
  std::string extension = config.shouldSaveLinkedIR() ? ".ll" : ".o";
  std::string outputPath = config.shouldSaveLinkedIR()
                               ? tryAppendFileName(outputBinFilepath, "_linked")
                               : outputBinFilepath;

  std::string outputBin = tryReplaceExtension(outputPath, extension);

  SmallVector<StringRef> arguments;
  arguments.push_back(""); // occupied for bin
  arguments.push_back(llvmirFilepath);
  arguments.push_back("-o");
  arguments.push_back(outputBin);
  std::string archBase;
  if (hacc::utils::isAscend960(config.getTargetBackend()))
    archBase = "dav-920r1";
  else if (hacc::utils::isAscend950(config.getTargetBackend()))
    archBase = "dav-c310";
  else
    archBase = "dav-c220";
  std::string archSuffix =
      (coreType == SubCoreTarget::AIC || coreType == SubCoreTarget::MIX_AIC)
          ? "-cube"
          : "-vec";
  std::string archArg = "--cce-aicore-arch=" + archBase + archSuffix;
  arguments.push_back(archArg);
  arguments.push_back("--cce-aicore-only");

  // Early-start auto-insertion is mutually exclusive with frontend-emitted
  // wait_prev_task: if the kernel already contains an explicit
  // wait_prev_task, disable the backend pass to avoid duplicate/coarser
  // insertion; otherwise let the backend insert it automatically.
  if (hacc::utils::isAscend960(config.getTargetBackend())) {
    bool hasWaitPrevTask = false;
    if (llvmModule) {
      for (const llvm::Function &func : *llvmModule) {
        if (func.getName() == "llvm.hivm.WAIT.PREV.TASK" && !func.use_empty()) {
          hasWaitPrevTask = true;
          break;
        }
      }
    }
    arguments.push_back(hasWaitPrevTask ? "--early-start-enable=false"
                                        : "--early-start-enable=true");
  }

  if (config.shouldEnableDebugVariables()) {
    arguments.push_back("-O0");
  } else {
    arguments.push_back("-O2");
  }

  arguments.push_back("-cce-bitcode-is-aicore");
  arguments.push_back("-Wno-override-module");
  if (isMixKernel) {
    arguments.push_back("-mllvm");
    arguments.push_back("-enable-mix=true");
  }
  if (config.shouldEnableSanitizer()) {
    arguments.push_back("--cce-enable-sanitizer");
    arguments.push_back("-g");
  } else if (config.shouldEnableDebugInfo() ||
             config.shouldEnableDebugVariables()) {
    arguments.push_back("-g");
  }
  // Add extra device BC files if specified
  std::vector<std::string> bitcodePathList = config.getExtraDeviceBCPaths();
  if (!bitcodePaths.count(coreType)) {
    llvm::errs()
        << "[WARNING]cannot find bitcode from hivm attribute for coreType:"
        << static_cast<int>(coreType) << " \n";
  } else {
    std::string metaOpFilePath = bitcodePaths.at(coreType);
    bitcodePathList.push_back(metaOpFilePath);
  }

  if (regbaseCompile) {
    arguments.push_back("-mllvm");
    arguments.push_back("--cce-vf-auto-sync=global");
  }
  if (config.shouldInjectBarrierAllSync()) {
    arguments.push_back("--cce-auto-sync=bar-all");
    arguments.push_back("-mllvm");
    arguments.push_back("-cce-remove-auto-sync=true");
    arguments.push_back("-mllvm");
    arguments.push_back("-enable-deps-filter=off");
    // InjectBarrierAll should also inject barrier-all in the VF
    arguments.push_back("-mllvm");
    arguments.push_back("--cce-vf-mem-bar-all=true");
  }
  // msdebug: when compiling with debug variables, force VF memory barriers
  // so the debugger observes a consistent VF-local memory state. This mirrors
  // the barrier-all path above; skip it there to avoid a duplicate
  // (last-wins) option.
  if (config.shouldEnableDebugVariables() &&
      !config.shouldInjectBarrierAllSync()) {
    arguments.push_back("-mllvm");
    arguments.push_back("--cce-vf-mem-bar-all=true");
  }
  arguments.push_back("-mllvm");
  arguments.push_back("-cce-aicore-dcci-insert-for-scalar=false");
  // Inline functions from linked modules (e.g. template bitcode) into the
  // kernel during device compilation. The module inliner requires CANN 9.2.0
  // or newer; keep passing it when the toolkit version is unavailable.
  if (auto version = detectCannVersion();
      !version || *version >= std::make_tuple(9u, 2u, 0u)) {
    arguments.push_back("-mllvm");
    arguments.push_back("-enable-module-inliner");
  }
  // IndVarSimplify can rewrite an i64 loop accumulator into a closed form
  // that needs an i65 multiply. ccec lowers it to
  // unsupported __multi3 helper, so keep Triton loops iterative.
  if (config.shouldCompileTriton()) {
    arguments.push_back("-mllvm");
    arguments.push_back("-replexitval=unusedindvarinloop");
  }
  if (hacc::utils::isAscend950(config.getTargetBackend()) ||
      hacc::utils::isAscend960(config.getTargetBackend())) {
    arguments.push_back("-mllvm");
    arguments.push_back("-cce-vf-aa-between-iters=true");
    arguments.push_back("-mllvm");
    arguments.push_back("-cce-vf-enable-loop-fusion=false");
  }

  // Disable the reserved AscendC UB and raise the VF stack size from the
  // 6 KB default (0x1800) to 8 KB (0x2000) so deep VF-fusion kernels do
  // not spill past the stack limit. Triton frontends only: hivmc also
  // serves catlass DSL and other producers that must keep the default
  // reserved-UB layout and stack size.
  if (config.isTritonFrontend()) {
    arguments.push_back("--cce-disable-asc-reserved-ubuf");
    arguments.push_back("-mllvm");
    arguments.push_back("-cce-vf-stack-size=0x2000");
  }

  if (config.shouldEnableVFFusion())
    arguments.push_back("--cce-simd-vf-fusion=false");

  // for example, the user can call bishengir-compile with
  // `-append-bisheng-options='--cce-simd-vf-fusion=false'`
  // to disable VF fusion optimization in bisheng
  const std::string appendBishengOptions = config.getAppendBiShengOptions();
  std::vector<std::string> appendBishengOptionsList;
  if (!appendBishengOptions.empty()) {
    splitString(appendBishengOptions, " ", appendBishengOptionsList);
    std::for_each(appendBishengOptionsList.begin(),
                  appendBishengOptionsList.end(),
                  [&](std::string &arg) { arguments.push_back(arg); });
  }

  if (config.shouldSaveLinkedIR()) {
    arguments.push_back("-Xclang");
    arguments.push_back("-disable-llvm-optzns");
    arguments.push_back("-S");
    arguments.push_back("-emit-llvm");
  }

  if (config.shouldDisableFMA()) {
    arguments.push_back("-mllvm");
    arguments.push_back("-cce-simt-fpmath-combine=false");
  }

  // AFAIK, this option will be enabled by default in a future bisheng release
  arguments.push_back("--cce-long-scbz=true");

  std::string paramSizeArg =
      "--cce-aicore-input-parameter-size=" +
      std::to_string(config.deviceMaxInputParamSizeInBytes());
  arguments.push_back(paramSizeArg);

  const auto tlaBackendOptions = getTlaBackendOptions(config);
  for (StringRef option : tlaBackendOptions) {
    arguments.push_back("-mllvm");
    arguments.push_back(option);
  }

  StringRef bishengBin = getBiShengCompilerName();

#if BISHENGIR_HAVE_BISHENG_LLC
  BishengAsyncRuntime *runtime = config.getRuntime();
  // ---- Native (libbisheng-llc.so) backend path --------------------------
  // Active iff a runtime was created (BISHENG_BACKEND=native && !CPURunner).
  // Never falls back to Process.
  if (runtime) {
    // Serialize the in-memory LLVM Module to the IR string the vendor SO
    // consumes (Module::print + modifyForVersionMismatch — the same bytes
    // `saveToFiles` writes to disk), so Native and Process receive identical
    // IR without the disk round-trip.
    std::string irBytes = moduleToIrString(*llvmModule);

    // Complete ordered aux path list (same order as process argv).
    // In process mode, appendBishengOptions is pushed to argv BEFORE the
    // bitcodePathList loop, so appendBishengOptions aux comes first.
    // For A5 PureVV: libdevice.10.bc (from appendBishengOptions) then
    // meta_op.aiv.c310.O2.bc (from bitcodePathList/metaOpFilePath).
    // The appendBishengOptions aux segment is parsed via the shared
    // parseAppendBishengOptionsAuxFromTokens helper so this list matches
    // computeFinalDeltaAuxA5's construction byte-for-byte.
    llvm::SmallVector<std::string, 4> auxPaths;
    if (!appendBishengOptions.empty()) {
      std::vector<std::string> appendAux =
          parseAppendBishengOptionsAuxFromTokens(appendBishengOptionsList);
      for (const std::string &p : appendAux)
        auxPaths.push_back(p);
    }
    for (const auto &bc : bitcodePathList)
      auxPaths.push_back(bc);
    if (isMixKernel && mixKernelHasDebugOrShmem) {
      SubCoreTarget mixTarget = coreType == SubCoreTarget::AIC
                                    ? SubCoreTarget::MIX_AIC
                                    : SubCoreTarget::MIX_AIV;
      auto it = bitcodePaths.find(mixTarget);
      if (it != bitcodePaths.end())
        auxPaths.push_back(it->second);
    }

    // Map the process argv to v2 ExtraLlvmOpts (option VALUES only, no
    // "-mllvm" prefix; vendor applies them after the CPU default table,
    // last-wins).  Process mode routes several driver flags (--cce-auto-sync,
    // --cce-simd-vf-fusion, --cce-disable-asc-reserved-ubuf) through the
    // bisheng driver, which translates each into cc1 -mllvm values before the
    // manual -mllvm values are appended.  Native mode skips the driver, so
    // extraOpts must reproduce that translation in the same argv order.
    //
    // A5 runs on dav-c310 (950), dav-920r1 (960), or dav-c220.  Driver
    // translation is CPU/lane specific (measured via `bisheng -v`).  Key
    // per-CPU/lane differences:
    //   - bar-all: dav-c310-vec translates to 5 -mllvm; dav-c310-cube driver
    //     does NOT translate bar-all; dav-c220-vec/cube translate to 4.
    //   - VF fusion: dav-c310 vec+cube translate to 7 -mllvm; dav-c220 N/A.
    //   - sanitizer: dav-c310 driver does NOT translate to -mllvm; dav-c220
    //     translates to 3 (A5 on dav-c220 is rare; sanitizer handled for
    //     completeness but no -mllvm on dav-c310).
    //   - -O0: dav-c310 has no extra -mllvm vs -O2 (only dav-c220 does).
    bool isCube =
        (coreType == SubCoreTarget::AIC || coreType == SubCoreTarget::MIX_AIC);
    bool isDavC310 = hacc::utils::isAscend950(config.getTargetBackend()) ||
                     hacc::utils::isAscend960(config.getTargetBackend());
    std::vector<std::string> extraOpts;
    // 1. -enable-mix=true (manual -mllvm, first in argv)
    if (isMixKernel)
      extraOpts.push_back("-enable-mix=true");
    // 2. VF auto-sync (manual -mllvm, regbase only), matching process mode.
    if (regbaseCompile)
      extraOpts.push_back("--cce-vf-auto-sync=global");
    // 3. --cce-auto-sync=bar-all translation.  dav-c310-vec: 5 -mllvm;
    //    dav-c310-cube: driver does not translate (skip); dav-c220-vec: 4
    //    (no -api-deps-filter, already in baseline table).
    if (config.shouldInjectBarrierAllSync() && !isCube) {
      extraOpts.push_back("-cce-sync-inst=bar-all");
      extraOpts.push_back("-cce-aicore-disable-argmem-alias-check=true");
      extraOpts.push_back("-enable-deps-filter=on");
      extraOpts.push_back("-enable-sync-event-coloring");
      extraOpts.push_back("-cce-aicore-enable-sync=true");
      if (isDavC310)
        extraOpts.push_back("-api-deps-filter");
    }
    // 4. bar-all manual -mllvm (override driver's -enable-deps-filter=on).
    if (config.shouldInjectBarrierAllSync()) {
      extraOpts.push_back("-cce-remove-auto-sync=true");
      extraOpts.push_back("-enable-deps-filter=off");
      extraOpts.push_back("--cce-vf-mem-bar-all=true");
    }
    // 4b. msdebug: when compiling with debug variables, force VF memory
    //     barriers so the debugger observes a consistent VF-local memory
    //     state. Same as process mode; skipped under bar-all to avoid a
    //     duplicate (last-wins) option.
    if (config.shouldEnableDebugVariables() &&
        !config.shouldInjectBarrierAllSync())
      extraOpts.push_back("--cce-vf-mem-bar-all=true");
    // 5. -cce-aicore-dcci-insert-for-scalar=false (manual -mllvm)
    extraOpts.push_back("-cce-aicore-dcci-insert-for-scalar=false");
    // 6. -enable-module-inliner (manual -mllvm)
    if (auto version = detectCannVersion();
        !version || *version >= std::make_tuple(9u, 2u, 0u))
      extraOpts.push_back("-enable-module-inliner");
    // 7. keep Triton loops iterative: IndVarSimplify can introduce an i65
    //    multiply that ccec lowers to unsupported __multi3.
    if (config.shouldCompileTriton())
      extraOpts.push_back("-replexitval=unusedindvarinloop");
    // 8. -cce-vf-aa-between-iters=true + -cce-vf-enable-loop-fusion=false
    //    (manual -mllvm, dav-c310 / dav-920r1 only)
    if (isDavC310) {
      extraOpts.push_back("-cce-vf-aa-between-iters=true");
      extraOpts.push_back("-cce-vf-enable-loop-fusion=false");
    }
    // 9. --cce-disable-asc-reserved-ubuf translates to -user-reserved-ub-size=0
    // 10. -cce-vf-stack-size=0x2000 (manual -mllvm, overrides table 0x1800).
    //     Triton frontends only — mirrors the process-path gate above; the
    //     process argv keeps the driver flag pair gated the same way.
    if (config.isTritonFrontend()) {
      extraOpts.push_back("-user-reserved-ub-size=0");
      extraOpts.push_back("-cce-vf-stack-size=0x2000");
    }
    // 11. --cce-simd-vf-fusion=false translation (dav-c310 vec+cube: 7 -mllvm).
    //     last-wins: -cce-vf-enable-loop-fusion=false repeats step 8's value
    //     (harmless) and -cce-vf-auto-sync=off overrides step 2's setting.
    if (config.shouldEnableVFFusion() && isDavC310) {
      extraOpts.push_back("-cce-vf-enable-vf-fusion=false");
      extraOpts.push_back("-cce-vf-enable-vf-loop-extender=false");
      extraOpts.push_back("-cce-vf-enable-loop-fusion=false");
      extraOpts.push_back("-cce-vf-enable-vf-ldst-elimination=false");
      extraOpts.push_back("-cce-vf-enable-ub-dead-st-elimination=false");
      extraOpts.push_back("-cce-vf-auto-sync=off");
      extraOpts.push_back("-cce-vf-enable-vf-ifelse-extender=false");
    }
    // 12. appendBishengOptions: extract -mllvm <value> pairs as extraOpts;
    //     warn on driver flags (Native mode skips the driver, so it cannot
    //     translate driver flags like --cce-simd-vf-fusion=false — the user
    //     must pass the equivalent -mllvm form via -mllvm -<option>=<value>).
    //     -cce-link-aicore-ll-module paths go to auxPaths above (collected via
    //     parseAppendBishengOptionsAuxFromTokens); this loop skips them.
    if (!appendBishengOptions.empty()) {
      for (size_t i = 0; i < appendBishengOptionsList.size(); ++i) {
        const std::string &tok = appendBishengOptionsList[i];
        if (tok == "-cce-link-aicore-ll-module" &&
            i + 1 < appendBishengOptionsList.size()) {
          // already collected into auxPaths above
          ++i;
        } else if (tok == "-mllvm" && i + 1 < appendBishengOptionsList.size()) {
          extraOpts.push_back(appendBishengOptionsList[++i]);
        } else if (!tok.empty() && tok[0] == '-') {
          llvm::errs() << "[WARNING] Native backend: appendBishengOptions "
                       << "token '" << tok << "' is a driver flag the Native "
                       << "backend cannot translate (it skips the driver). "
                       << "Use '-mllvm -<option>=<value>' form instead.\n";
        }
        // non-flag positional tokens are ignored (not aux paths, not -mllvm).
      }
    }
    // 13. -cce-simt-fpmath-combine=false (manual -mllvm, shouldDisableFMA)
    if (config.shouldDisableFMA())
      extraOpts.push_back("-cce-simt-fpmath-combine=false");

    for (StringRef option : tlaBackendOptions)
      extraOpts.push_back(option.str());

    // Target CPU.  A5 uses dav-c310 (950), dav-920r1 (960), or dav-c220.
    // Vendor v2 currently supports dav-c220-vec/cube and dav-c310-vec/cube.
    std::string cpu = laneTargetCpu(archBase, isCube);
    uint32_t optLevel = config.shouldEnableDebugVariables() ? 0u : 2u;

    // Debug: dump native compile inputs if requested.
    if (const char *dump = getenv("BISHENG_NATIVE_DUMP")) {
      llvm::errs() << "[BishengLlcBridge dump] cpu=" << cpu
                   << " optLevel=" << optLevel << " irBytes=" << irBytes.size()
                   << " auxPaths=";
      for (const auto &a : auxPaths)
        llvm::errs() << a << ";";
      llvm::errs() << " extraOpts=";
      for (const auto &o : extraOpts)
        llvm::errs() << o << ";";
      llvm::errs() << " outputBin=" << outputBin << "\n";
      // Save the IR for offline replay.
      std::string dumpIr = outputBin + ".native.ir.ll";
      std::error_code ec;
      llvm::raw_fd_ostream os(dumpIr, ec);
      if (!ec)
        os << irBytes;
    }
    // ---- Dispatch to the lane Worker (runtime is non-null here) ----------
    // fail-closed: an inactive Worker means the lane never completed init;
    // surface the error and abort instead of producing a stale artifact.
    if (!runtime->isActive()) {
      llvm::errs() << "[ERROR] Native: runtime not active for lane\n";
      return llvm::make_error<DeviceCompileError>();
    }
    // Drain this lane's LoadInit ticket (ensures SO load + init done),
    // then PreloadBase / PreloadFinalDelta (no-op until those preloads are
    // submitted upstream), then submit compile to the lane Worker and wait.
    // fail-closed: any drain returning false means the lane failed.
    LaneKind lane =
        (coreType == SubCoreTarget::AIC || coreType == SubCoreTarget::MIX_AIC)
            ? LaneKind::AIC
            : LaneKind::AIV;
    if (!runtime->drainLoadInitTicket(lane)) {
      llvm::errs() << "[ERROR] Native: LoadInit failed for lane "
                   << (lane == LaneKind::AIC ? "AIC" : "AIV") << "\n";
      return llvm::make_error<DeviceCompileError>();
    }
    if (!runtime->drainBaseAuxTicket(lane)) {
      llvm::errs() << "[ERROR] Native: PreloadBase failed for lane "
                   << (lane == LaneKind::AIC ? "AIC" : "AIV") << "\n";
      return llvm::make_error<DeviceCompileError>();
    }
    if (!runtime->drainFinalDeltaTicket(lane)) {
      llvm::errs() << "[ERROR] Native: PreloadFinalDelta failed for lane "
                   << (lane == LaneKind::AIC ? "AIC" : "AIV") << "\n";
      return llvm::make_error<DeviceCompileError>();
    }
    BishengLlcWorker &worker = runtime->getWorkerForCore(coreType);
    runtime->emitEvent(lane == LaneKind::AIC ? "AIC" : "AIV", "compile",
                       "point");
    // `backend_wait` wraps the main-thread drain + waitCompile window
    // (the main thread blocks here until the Worker finishes llc_compile).
    // The Trace Gate verifies backend_wait begin is after compile_scope begin.
    runtime->emitEvent("MAIN", "backend_wait", "begin");
    CommandTicket ticket = worker.submitCompile(irBytes, auxPaths, cpu,
                                                optLevel, extraOpts, outputBin);
    auto res = worker.waitCompile(ticket);
    runtime->emitEvent("MAIN", "backend_wait", "end",
                       res.success ? "ok" : "fail");
    runtime->emitEvent(lane == LaneKind::AIC ? "AIC" : "AIV", "compile", "end",
                       res.success ? "ok" : "fail");
    if (!res.success) {
      llvm::errs() << "[ERROR] Native: " << res.diagnostic << "\n";
      // Map the vendor's recoverable VF-stack overflow code to the same
      // VFStackOverflowError the Process path raises, so the regbase retry
      // loop's isVFStackOverflowError() fires under both backends.
#if BISHENGIR_HAVE_BISHENG_LLC
      if (res.vendorStatus == BISHENG_LLC_VF_STACK_OVERFLOW)
        return llvm::make_error<VFStackOverflowError>();
#endif
      return llvm::make_error<DeviceCompileError>();
    }
    return outputBin;
  }
  // ---- End Native path --------------------------------------------------
#endif

  // Debug: dump process-mode IR for offline replay comparison.
  if (getenv("BISHENG_NATIVE_DUMP")) {
    std::string dumpIr = outputBin + ".process.ir.ll";
    std::error_code ec;
    llvm::raw_fd_ostream os(dumpIr, ec);
    if (!ec) {
      auto bufOrErr = llvm::MemoryBuffer::getFile(llvmirFilepath);
      if (bufOrErr)
        os << bufOrErr.get()->getBuffer();
    }
  }

  if ((!isMixKernel) || (!mixKernelHasDebugOrShmem)) {
    if (bitcodePathList.empty()) {
      llvm::errs() << "[ERROR]cannot find any bitcode files for coreType:"
                   << static_cast<int>(coreType) << " \n";
      return llvm::make_error<DeviceCompileError>();
    }
    for (const auto &BCPath : bitcodePathList) {
      arguments.push_back("-cce-link-aicore-ll-module");
      arguments.push_back(BCPath);
    }
    if (failed(execute(bishengBin, bishengPath, arguments))) {
      llvm::errs() << "[ERROR] failed to execute bisheng\n";
      // No precise signal here (only ccec's exit status, not the
      // BISHENG_LLC_VF_STACK_OVERFLOW code the Native path gets); treat any
      // execute failure as a suspected VF stack overflow so the retry loop
      // gets a chance.  The cost of guessing wrong is one extra attempt.
      return llvm::make_error<VFStackOverflowError>();
    }
    return outputBin;
  }
  // for device_print, link the llir with meta_op_mix and produce the final .o
  // TODO: may avoid StringRef since its lifetime is hard to maintain
  SubCoreTarget mixTarget = coreType == SubCoreTarget::AIC
                                ? SubCoreTarget::MIX_AIC
                                : SubCoreTarget::MIX_AIV;
  if (!bitcodePaths.count(mixTarget)) {
    llvm::errs()
        << "[WARNING] cannot find bitcode from hivm attribute for mixTarget "
        << static_cast<int>(mixTarget) << " \n";
  } else {
    std::string metaOpMixPartFilePath = bitcodePaths.at(mixTarget);
    bitcodePathList.push_back(metaOpMixPartFilePath);
  }

  if (bitcodePathList.empty()) {
    llvm::errs() << "[ERROR]cannot find any bitcode files\n";
    return llvm::make_error<DeviceCompileError>();
  }
  for (const auto &BCPath : bitcodePathList) {
    arguments.push_back("-cce-link-aicore-ll-module");
    arguments.push_back(BCPath);
  }
  if (failed(execute(bishengBin, bishengPath, arguments))) {
    llvm::errs() << "[ERROR] failed to execute bisheng\n";
    // Taken as a VF stack overflow for the reason given above.
    return llvm::make_error<VFStackOverflowError>();
  }
  if (config.shouldSaveLinkedIR()) {
    llvm::errs()
        << "Compile Command using ccec: \n"
        << llvm::sys::findProgramByName(bishengBin, {bishengPath}).get() << " "
        << outputBin << archBase << archSuffix
        << " -O2 --cce-aicore-only --cce-generic-addrspace=off "
           "-cce-bitcode-is-aicore -Wno-override-module";
    if (regbaseCompile)
      llvm::errs() << " -mllvm --cce-vf-auto-sync=global ";
    for (StringRef option : tlaBackendOptions)
      llvm::errs() << " -mllvm " << option;
    llvm::errs() << " -o " << tryReplaceExtension(outputBin, ".o") << "\n";
  }
  return outputBin;
}

std::optional<std::string> linkMixKernel(StringRef bishengPath,
                                         const SmallVector<StringRef> &inputs,
                                         const std::string &output,
                                         const HIVMCMainConfig &config) {
  StringRef exe = "ld.lld";

  SmallVector<StringRef> arguments;
  arguments.push_back(""); // occupied for bin
  arguments.push_back("-m");
  arguments.push_back("aicorelinux");
  arguments.push_back("-Ttext");
  arguments.push_back("0");
  arguments.push_back("-z");
  arguments.push_back("separate-loadable-segments");
  arguments.push_back("-z");
  arguments.push_back("norelro");
  arguments.push_back("-q"); // generate relocations
  arguments.push_back("-r");

  SmallVector<std::string> linkArgs;
  if (config.shouldEnableSanitizer()) {
    linkArgs.push_back("-L" + getAscendPath().str() +
                       "/tools/mssanitizer/lib64");
    linkArgs.push_back("-lsanitizer_stub_dav-c220-vec");
    linkArgs.push_back("-lsanitizer_stub_dav-c220-cube");
    arguments.insert(arguments.end(), linkArgs.begin(), linkArgs.end());
  }

  arguments.push_back("-o");
  arguments.push_back(output);
  for (auto &input : inputs) {
    arguments.push_back(input);
  }

  if (failed(execute(exe, bishengPath, arguments)))
    return std::nullopt;

  return output;
}

LogicalResult relocBinary(const std::string &unrelocFile,
                          const HIVMCMainConfig &config) {
  auto unrelocBin = tryReplaceExtension(unrelocFile, "o");
  SmallVector<StringRef> arguments;
  arguments.push_back(""); // occupied for bin
  arguments.push_back("-m");
  arguments.push_back("aicorelinux");
  arguments.push_back("-Ttext");
  arguments.push_back("0");
  arguments.push_back(unrelocBin);
  arguments.push_back("-q");
  arguments.push_back("-static");

  SmallVector<std::string> linkArgs;
  if (config.shouldEnableSanitizer()) {
    linkArgs.push_back("-L" + getAscendPath().str() +
                       "/tools/mssanitizer/lib64");
    linkArgs.push_back("-lsanitizer_stub_dav-c220-vec");
    linkArgs.push_back("-lsanitizer_stub_dav-c220-cube");
    arguments.insert(arguments.end(), linkArgs.begin(), linkArgs.end());
  }

  arguments.push_back("-o");
  arguments.push_back(unrelocBin);

  StringRef exe = "ld.lld";
  auto bishengPath = getBiShengInstallPath();
  if (failed(execute(exe, bishengPath, arguments)))
    return failure();

  return success();
}

llvm::Error
lowerDeviceToBinary(const SmallVector<IRModulePair> &llvmModules,
                    const SmallVector<IRFilePair> &outputLLVMIRs,
                    const std::string &outputFile,
                    const HIVMCMainConfig &config, bool isMixKernel,
                    bool mixKernelHasDebugOrShmem,
                    const std::map<SubCoreTarget, std::string> &bitcodePaths) {
  BishengAsyncRuntime *runtime = config.getRuntime();
  LDBG("Lowering device module from BiShengLIR to binary");
  SmallVector<std::string> outputObjects(llvmModules.size());
  // One slot per device kernel so the concurrent compiles below never share
  // state; joined into a single failure once they finish. Held in optionals
  // and only ever emplaced, because assigning over an llvm::Error that has
  // not been checked is itself a fatal error.
  SmallVector<std::optional<llvm::Error>> errors(llvmModules.size());

  // Derive the per-lane .o output path.  When saveToFiles was called (Process
  // mode, or --save-temps), the .ll filename already carries the mangle
  // suffix and we reuse it.  When saveToFiles was skipped (Native mode
  // without --save-temps), derive from outputFile + the same suffix logic.
  auto outputObjectPath = [&](size_t i) -> std::string {
    if (llvmModules.size() == 1)
      return outputFile;
    if (i < outputLLVMIRs.size() && outputLLVMIRs[i].first)
      return tryReplaceExtension(outputLLVMIRs[i].first->getFilename().str(),
                                 "o");
    SubCoreTarget t = llvmModules[i].second;
    std::string append =
        (t == SubCoreTarget::AIC || t == SubCoreTarget::MIX_AIC) ? "_mix_aic"
                                                                 : "_mix_aiv";
    return tryAppendFileName(tryReplaceExtension(outputFile, "o"), append);
  };

  // The .ll filepath is only needed by the Process backend (external bisheng
  // reads the file).  In Native mode the IR is passed in-memory; pass an
  // empty string so any accidental use surfaces immediately.
  auto llFilePath = [&](size_t i) -> std::string {
    if (i < outputLLVMIRs.size() && outputLLVMIRs[i].first)
      return outputLLVMIRs[i].first->getFilename().str();
    return "";
  };

  auto compileDeviceModule = [&](size_t i) {
    SubCoreTarget coreType = llvmModules[i].second;
    std::string kernelOutputPath = outputObjectPath(i);

    llvm::Expected<std::string> binOrErr = compileDeviceKernel(
        getBiShengInstallPath(), llvmModules[i].first.get(), llFilePath(i),
        kernelOutputPath, coreType, config, isMixKernel,
        mixKernelHasDebugOrShmem, bitcodePaths);
    if (binOrErr)
      outputObjects[i] = std::move(*binOrErr);
    else
      errors[i].emplace(binOrErr.takeError());
  };

  // The AIC and AIV device modules are independent: they read disjoint .ll
  // files, write disjoint .o files and link disjoint bitcode modules.
  // Everything else reachable from here is either local or read-only.
  // Compile them concurrently; the linker below still waits for all of them.
  //
  // Thread-safety of the shared `runtime` across these threads: each thread
  // operates on a distinct lane (AIC vs AIV), so it touches a distinct
  // `workers_[idx]` and a distinct `BishengLlcBridge` / context / LMID. The
  // only shared mutable state accessed is the trace sink, which is guarded
  // by `BishengAsyncRuntime::traceMtx_`. Hence the two threads never race on
  // vendor state or on the trace stream.
  if (llvmModules.size() > 1) {
    std::vector<std::thread> workers;
    workers.reserve(llvmModules.size());
    for (size_t i = 0, e = llvmModules.size(); i != e; ++i)
      workers.emplace_back(compileDeviceModule, i);
    for (std::thread &worker : workers)
      worker.join();
  } else {
    for (size_t i = 0, e = llvmModules.size(); i != e; ++i)
      compileDeviceModule(i);
  }

  // One-lane-failure cleanup.  All Writer threads are joined above
  // (join-before-remove), so any in-flight Compile has finished writing its
  // `.o`.  If any Lane failed, drain + join the async Workers for the lanes
  // used in this compile and unlink every planned output `.o` so a retry
  // (A5 multi-attempt) or a re-run does not see a stale `.o`.  No sync
  // fallback.  The planned output paths are the per-Lane `.o` paths (MixCV)
  // or the single `outputFile` (single Lane).
  if (llvm::Error err = joinDeviceFailures(errors)) {
    // A VF stack overflow is the one failure the RegBase driver retries with
    // adjusted parameters.  Keep the lane alive (it is `Consumed` after the
    // failed Compile) so the retry's recreateLane path can rebuild it;
    // shutting the Worker down here would leave it `Stopped`, which the retry
    // boundary treats as unrecoverable.  The planned outputs are still
    // unlinked so the retry cannot observe a stale `.o` from this attempt.
    // Every other error is terminal: drain + join the lanes as before.
    // VF stack overflow is currently the only retryable device-compile error
    // (the RegBase driver's tryVFStackRetry).  If more retryable error kinds
    // are added, extend this predicate to match the driver's retry policy so
    // the lane is preserved for every failure the driver will re-enter on.
    bool retryable = isVFStackOverflowError(err);
    if (runtime && runtime->isActive()) {
      std::vector<std::string> plannedOutputs;
      for (size_t i = 0, e = llvmModules.size(); i != e; ++i)
        plannedOutputs.push_back(outputObjectPath(i));
      // Mask covers both lanes (MixCV) or just the one lane used.
      LaneMask mask =
          llvmModules.size() > 1
              ? LaneMask::Both
              : (llvmModules[0].second == SubCoreTarget::AIC ? LaneMask::AIC
                                                             : LaneMask::AIV);
      runtime->cleanupAfterLaneFailure(mask, plannedOutputs,
                                       /*shutdownLanes=*/!retryable);
    }
    return err;
  }

  if (llvmModules.size() > 1) {
    SmallVector<StringRef> linkerInputs(outputObjects.size());
    std::transform(outputObjects.begin(), outputObjects.end(),
                   linkerInputs.begin(),
                   [](const std::string &o) { return StringRef(o); });
    auto bishengPath = getBiShengInstallPath();
    auto finalObjectMaybe =
        linkMixKernel(bishengPath, linkerInputs,
                      tryReplaceExtension(outputFile, "o"), config);
    if (!finalObjectMaybe) {
      return llvm::make_error<DeviceCompileError>();
    }
  }

  return llvm::Error::success();
}

SmallVector<IRModulePair>
translateDeviceKernelToLLVM(const SmallVector<ModuleOp, 2> &modulesToLower,
                            const HIVMCMainConfig &config,
                            llvm::LLVMContext &llvmContext) {
  SmallVector<IRModulePair> result;

  for (ModuleOp m : modulesToLower) {
    SubCoreTarget target;
    if (hivm::isAICModule(m)) {
      target = SubCoreTarget::AIC;
    } else if (hivm::isAIVModule(m)) {
      target = SubCoreTarget::AIV;
    } else if (config.shouldEnableSIMTOnly()) {
      target = SubCoreTarget::AIV;
    } else {
      llvm_unreachable("Can only lower AIC or AIV module!");
    }
    hivm::removeModuleCoreTypeAttr(m);
    // We need to remove hacc's attr. Otherwise, translateModuleToLLVMIR calls
    // HACCDialectLLVMIRTranslationInterface::amendOperation. That func requires
    // LLVM::LLVMFuncOp casted from the input param Op. The input Op could be
    // ModuleOp if hacc's attr exists
    // because hacc dialect has the LLVMTranslationDialectInterface.
    m->removeAttr(hacc::TargetAttr::name);
    // Some target toolchains register the v2 forms of certain vector
    // intrinsics (e.g. llvm.hivm.vdintlvv2) instead of the plain ones. Tag
    // the module so the HIVMRegbaseIntrins translation can branch on it. The
    // hivm_regbaseintrins.target function attribute cannot be used here
    // because both affected targets share the same attribute value.
    if (hacc::utils::isAscend960(config.getTargetBackend()))
      m->setAttr(hivm_regbaseintrins::kDavinciV2IntrinsicsModuleAttrName,
                 mlir::UnitAttr::get(m->getContext()));
    std::unique_ptr<llvm::Module> llvmModule =
        translateModuleToLegacyLLVMIR(m, llvmContext);
    if (!llvmModule) {
      m->emitError(
          "Failed to translate module from LLVM Dialect IR to BiShengLIR\n");
    } else if (config.shouldEnableSanitizer() &&
               failed(setSanitizerAddrArgName(m, llvmModule))) {
      m->emitError("Sanitizer arg rename failed \n");
    }
    result.push_back(std::make_pair(std::move(llvmModule), target));
  }
  return result;
}

#if (!BISHENGIR_PUBLISH)
std::optional<std::string> compileToCPUDynamicLib(
    StringRef hostDebugPath, const std::string &llvmirFilepath,
    SubCoreTarget coreType,
    const std::map<SubCoreTarget, std::string> &bitcodePaths) {
  if (!bitcodePaths.count(coreType))
    return std::nullopt;
  std::string metaOpFilePath = bitcodePaths.at(coreType);
  std::string outputBin = tryReplaceExtension(llvmirFilepath, "so");

  SmallVector<StringRef> arguments;
  arguments.push_back(""); // occupied for bin
  arguments.push_back("-shared");
  arguments.push_back(llvmirFilepath);
  arguments.push_back(metaOpFilePath);
  arguments.push_back("-o");
  arguments.push_back(outputBin);

  StringRef clangBin = "clang++";
  if (failed(execute(clangBin, hostDebugPath, arguments)))
    return std::nullopt;

  return outputBin;
}

LogicalResult
lowerToCPUDynamicLib(const SmallVector<IRFilePair> &outputLLVMIRs,
                     const HIVMCMainConfig &config,
                     const std::map<SubCoreTarget, std::string> &bitcodePaths) {
  SmallVector<std::optional<std::string>> outputObjects;

  if (outputLLVMIRs.size() > 1) {
    llvm_unreachable("Just support one module to cpu target compilation yet");
  }

  for (auto &pair : outputLLVMIRs) {
    std::optional<std::string> result;

    StringRef hostDebugPath = getHostDebugPath();
    result =
        compileToCPUDynamicLib(hostDebugPath, pair.first->getFilename().str(),
                               pair.second, bitcodePaths);

    outputObjects.push_back(result);
  }

  return success(!std::any_of(
      outputObjects.begin(), outputObjects.end(),
      [](const std::optional<std::string> &o) { return !o.has_value(); }));
}
#endif

llvm::Error runDeviceBiShengLIRCompile(
    ModuleOp mod, const HIVMCMainConfig &config, const std::string &outputFile,
    const std::string &tempFilesPath,
    const std::map<SubCoreTarget, std::string> &bitcodePaths) {
  BishengAsyncRuntime *runtime = config.getRuntime();
  LDBG("Lowering device module from BiShengLIR to binary");
  // split the input mix module to 2 separate modules
  SmallVector<ModuleOp, 2> modulesAfterSplit;

  LDBG("Split mix device kernel");
  hivm::TModuleCoreTypeAttr coreTypeAttr = hivm::getModuleCoreTypeAttr(mod);
  bool isMixKernel = false;
  bool mixKernelHasDebugOrShmem = false;
  if (coreTypeAttr &&
      coreTypeAttr.getModuleCoreType() == hivm::TModuleCoreType::MIX) {
    std::optional<std::pair<ModuleOp, ModuleOp>> splitMaybe =
        splitMixModule(mod);
    if (!splitMaybe) {
      return llvm::make_error<DeviceCompileError>();
    }
    modulesAfterSplit = {splitMaybe.value().first, splitMaybe.value().second};
    {
      isMixKernel = true;
      // short-circuiting is fine
      mixKernelHasDebugOrShmem = isDebugOrShmemPresent(modulesAfterSplit[0]) ||
                                 isDebugOrShmemPresent(modulesAfterSplit[1]);
    }
  } else {
    modulesAfterSplit.push_back(mod);
  }

  // Final Delta aux preload.  Submit AFTER the final topology is known
  // (split mix done, isMixKernel/mixKernelHasDebugOrShmem set) and BEFORE
  // `translateDeviceKernelToLLVM`, so the Final Delta preload overlaps LLVM19
  // translate on the Worker thread.  Do NOT wait here; `compileDeviceKernel`
  // drains the retained ticket before its `submitCompile` (FIFO guarantees
  // PreloadFinalDelta is processed before Compile on each Worker).
  // MixCV: each lane's PreloadFinalDelta is enqueued to its own Worker.
  // Single-lane (PureVV/PureCube): only one lane's ticket is submitted.
  // `topology` trace event marks the scenario for the Trace Gate.
  //
  // A5 multi-attempt retry handling.  The RegBase driver
  // (`runRegBasePipeline`) re-enters `runDeviceBiShengLIRCompile` when a
  // previous attempt returned a VF stack overflow, with adjusted tiling /
  // buffer parameters.  Each attempt submits a fresh PreloadFinalDelta, so
  // the previous attempt's retained `finalDeltaTickets_[lane]` is drained
  // first to avoid an overwrite leak.  The lane's Worker state then dictates
  // the retry path:
  //   - Consumed: previous Compile ran and consumed the Vendor Context
  //     (bishengLlcCompile is at most once per Context).  recreateLane builds
  //     a fresh dlmopen namespace + Context, then re-submits LoadInit +
  //     PreloadBase so the new attempt has a valid Context.
  //   - Ready / BaseAuxReady / Cold: the previous attempt returned before
  //     Compile (e.g. translate or saveToFiles failed), so the lane is still
  //     usable.  ensureLaneLoadInit covers the Cold case (early topology
  //     unknown, LoadInit never submitted).
  //   - Failed / Stopped / Compiling: the lane is in an unrecoverable or
  //     impossible state at a retry boundary.  Rather than silently
  //     recreateLane (which would mask an environment failure or a sync bug),
  //     surface the error so it propagates to the RegBase driver, which only
  //     retries VF stack overflows and aborts on any other error.
  if (runtime && runtime->isActive()) {
    for (ModuleOp m : modulesAfterSplit) {
      SubCoreTarget coreType =
          hivm::isAICModule(m) ? SubCoreTarget::AIC : SubCoreTarget::AIV;
      LaneKind lane =
          (coreType == SubCoreTarget::AIC) ? LaneKind::AIC : LaneKind::AIV;
      // Drain the previous attempt's retained PreloadFinalDelta ticket so
      // the new submitPreloadFinalDelta below does not overwrite a live
      // ticket.
      (void)runtime->drainFinalDeltaTicketForRetry(lane);
      BishengLlcWorker &worker = runtime->getWorkerForCore(coreType);
      WorkerState wst = worker.state();
      if (wst == WorkerState::Consumed) {
        // Previous Compile consumed the Context; recreate the lane (new
        // dlmopen namespace + new Context) and re-submit LoadInit +
        // PreloadBase.  Base aux is left empty here; handleCompile's delta
        // preload and PreloadFinalDelta below cover the real aux paths.
        runtime->recreateLane(lane);
        runtime->submitLoadInit(lane == LaneKind::AIC ? LaneMask::AIC
                                                      : LaneMask::AIV);
        runtime->submitPreloadBase(lane == LaneKind::AIC ? LaneMask::AIC
                                                         : LaneMask::AIV,
                                   /*aicBaseAux=*/{}, /*aivBaseAux=*/{});
      } else if (wst == WorkerState::Ready ||
                 wst == WorkerState::BaseAuxReady || wst == WorkerState::Cold ||
                 wst == WorkerState::Starting) {
        // Lane is still usable (previous attempt returned before Compile)
        // or not yet started.  ensureLaneLoadInit submits LoadInit iff the
        // worker is Cold, so a subsequent drainLoadInitTicket never blocks
        // forever on a never-started lane.
        runtime->ensureLaneLoadInit(lane);
      } else {
        // Failed (LoadInit/Preload/Compile error), Stopped (worker thread
        // joined — should not happen at a retry boundary), or Compiling
        // (Compile not drained — impossible given the synchronous
        // submitCompile + waitCompile in compileDeviceKernel).  Surface the
        // error; the RegBase driver decides whether to retry (only VF stack
        // overflows) or abort.
        llvm::errs() << "[ERROR] Native lane "
                     << (lane == LaneKind::AIC ? "AIC" : "AIV")
                     << " in unrecoverable state " << workerStateName(wst)
                     << " at retry boundary; aborting\n";
        return llvm::make_error<DeviceCompileError>();
      }
    }
    auto finalDeltaByLane =
        computeFinalDeltaAuxA5(modulesAfterSplit, config, bitcodePaths,
                               isMixKernel, mixKernelHasDebugOrShmem);
    // `final_aux_submit` is a single MAIN point marking the moment the Final
    // Delta preload is submitted (before LLVM19 translate).  The Trace Gate
    // requires exactly one MAIN/final_aux_submit/point whose timestamp
    // precedes llvm19_translate begin.  Per-lane submit markers are emitted
    // by submitPreloadFinalDelta (lane/final_aux/point).
    runtime->emitEvent("MAIN", "final_aux_submit", "point");
    for (ModuleOp m : modulesAfterSplit) {
      SubCoreTarget coreType =
          hivm::isAICModule(m) ? SubCoreTarget::AIC : SubCoreTarget::AIV;
      LaneKind lane =
          (coreType == SubCoreTarget::AIC) ? LaneKind::AIC : LaneKind::AIV;
      auto it = finalDeltaByLane.find(lane);
      if (it != finalDeltaByLane.end())
        runtime->submitPreloadFinalDelta(lane, it->second);
    }
    runtime->emitEvent("MAIN", "topology", "point",
                       modulesAfterSplit.size() > 1 ? "mix" : "single");
    runtime->emitEvent("MAIN", "llvm19_translate", "begin");
  }

  llvm::LLVMContext llvmContext;

  LDBG("Translating device from LLVM Dialect IR to BiShengLIR");
  // translate all mlir modules to llvmir modules
  SmallVector<IRModulePair> llvmModules =
      translateDeviceKernelToLLVM(modulesAfterSplit, config, llvmContext);
  if (runtime && runtime->isActive())
    runtime->emitEvent("MAIN", "llvm19_translate", "end");
  if (std::any_of(llvmModules.begin(), llvmModules.end(),
                  [](const IRModulePair &pair) { return !pair.first; })) {
    return llvm::make_error<DeviceCompileError>();
  }

  // attach necessary metadata to the generated llvm ir
  if (config.shouldEnableSanitizer()) {
    for (IRModulePair &pair : llvmModules) {
      llvm::Module &llMod = *(pair.first);
      attachMetadataToLLVMIR(llMod);
    }
  }

  // Save the LLVM IR to disk when the external `bisheng` process needs it
  // (Process mode), or when the user explicitly asked to keep temps
  // (--save-temps / --save-linked-ir / !shouldCompileLIR).  The Native
  // backend feeds the in-memory Module directly to the vendor SO and does
  // NOT require the .ll on disk.
  bool setKeepFlag = !config.shouldCompileLIR();
  if (!config.shouldSaveTemps().empty())
    setKeepFlag = true;

  bool nativeMode = (runtime != nullptr);
  bool needSaveFiles =
      !nativeMode ||                     // Process backend reads .ll file
      !config.shouldCompileLIR() ||      // user wants .ll output only
      config.shouldSaveLinkedIR() ||     // user wants linked .ll kept
      !config.shouldSaveTemps().empty(); // --save-temps
  SmallVector<IRFilePair> llvmTempFiles;
  if (needSaveFiles) {
    llvmTempFiles = saveToFiles(llvmModules, tempFilesPath, setKeepFlag);
    if (std::any_of(llvmTempFiles.begin(), llvmTempFiles.end(),
                    [](const IRFilePair &pair) { return !pair.first; })) {
      return llvm::make_error<DeviceCompileError>();
    }
  }

  if (!config.shouldCompileLIR()) {
    return llvm::Error::success();
  }

#if (!BISHENGIR_PUBLISH)
  if (config.enableCPUTraceIntrinsic()) {
    if (failed(lowerToCPUDynamicLib(llvmTempFiles, config, bitcodePaths)))
      return llvm::make_error<DeviceCompileError>();
    return llvm::Error::success();
  }
#endif

  // compile llvm ir files to the final binary
  if (llvm::Error err = lowerDeviceToBinary(
          llvmModules, llvmTempFiles, outputFile, config, isMixKernel,
          mixKernelHasDebugOrShmem, bitcodePaths)) {
    return err;
  }

  if (config.shouldSaveLinkedIR()) {
    return llvm::Error::success();
  }

  // if enable bin relocation, do relocation to verify func is all defined
  // note: the reloc binary will replace outputFile
  if (config.shouldRelocateBinary()) {
    if (failed(relocBinary(outputFile, config))) {
      return llvm::make_error<DeviceCompileError>();
    }
  }

  return llvm::Error::success();
}

// Checks per-thread stack usage and returns failure if it exceeds the
// configured limit. The check is gated on the --simt-stack-limit cmd-arg;
// if absent, the check is skipped entirely. Triton-Ascend now owns the
// policy (env var, default 1152 = CANN's per-thread stack) and always
// forwards a resolved value here.
LogicalResult checkSIMTStackLimit(const HIVMCMainConfig &config,
                                  const std::string &File) {
  auto cmdLineLimit = config.getSimtStackLimit();
  if (!cmdLineLimit)
    return success();
  int32_t stackLimit = *cmdLineLimit;

  LDBG("[DEBUG] per-thread stack limit is set to " << stackLimit << "\n");

  // The check is disabled only by a negative value. 0 is a valid (strict)
  // limit, not a disable sentinel.
  if (stackLimit < 0)
    return success();

  // ---- Read file ----
  auto FileOrErr = MemoryBuffer::getFile(File, /*IsText=*/false,
                                         /*RequiresNullTerminator=*/false);
  if (!FileOrErr) {
    LDBG("[DEBUG] Failed to open file '"
         << File << "': " << FileOrErr.getError().message());
    return success();
  }

  // ---- Parse binary ----
  auto BinaryOrErr = createBinary(FileOrErr.get()->getMemBufferRef());
  if (!BinaryOrErr) {
    LDBG("[DEBUG] Failed to parse object file '"
         << File << "': " << toString(BinaryOrErr.takeError()));
    return success();
  }

  auto *Obj = dyn_cast<ObjectFile>(BinaryOrErr->get());
  if (!Obj) {
    LDBG("[DEBUG] File '" << File << "' is not an object file");
    return success();
  }

  // ---- Iterate symbols ----
  for (SymbolRef Sym : Obj->symbols()) {
    // ---- Symbol name ----
    Expected<StringRef> NameOrErr = Sym.getName();
    if (!NameOrErr) {
      llvm::consumeError(NameOrErr.takeError());
      continue;
    }

    StringRef Name = *NameOrErr;

    if (!Name.starts_with(".AIV_Kernel_Type_"))
      continue;

    llvm::StringRef KernelName = Name;
    KernelName.consume_front(".ascend.meta.");

    // ---- Section ----
    Expected<section_iterator> SecOrErr = Sym.getSection();
    if (!SecOrErr) {
      llvm::consumeError(SecOrErr.takeError());
      continue;
    }
    if (*SecOrErr == Obj->section_end())
      continue;

    llvm::object::SectionRef Sec = **SecOrErr;

    // ---- Section Name ----
    auto SecNameOrErr = Sec.getName();
    if (!SecNameOrErr) {
      llvm::consumeError(SecNameOrErr.takeError());
      continue;
    }

    llvm::StringRef SecName = *SecNameOrErr;

    if (!SecName.starts_with(".ascend.meta."))
      continue;

    LDBG("[DEBUG] found TLV variable " << Name << " in section " << SecName);

    // --- Section base address ---
    uint64_t SecAddr = Sec.getAddress();

    // ---- Symbol address ----
    auto SymAddrOrErr = Sym.getAddress();
    if (!SymAddrOrErr) {
      llvm::consumeError(SymAddrOrErr.takeError());
      continue;
    }

    uint64_t SymAddr = *SymAddrOrErr;

    // ---- Compute offset ----
    uint64_t TLVOffset;
    if (Obj->isRelocatableObject()) {
      // ET_REL: symbol value is section-relative
      TLVOffset = SymAddr;
    } else {
      if (SymAddr < SecAddr)
        return success();
      TLVOffset = SymAddr - SecAddr;
    }

    // ---- Read section contents ----
    Expected<StringRef> ContentsOrErr = Sec.getContents();
    if (!ContentsOrErr) {
      LDBG("[DEBUG] cannot read content of section");
      return success();
    }

    StringRef Contents = *ContentsOrErr;
    // Safe reinterpretation
    ArrayRef<uint8_t> Bytes(static_cast<const uint8_t *>(
                                static_cast<const void *>(Contents.data())),
                            Contents.size());

    // now we start to read the TLV array.
    // it is defined in ccec/llvm/lib/Target/HiIPU/HiIPUMetaSection.cpp
    // HiIPUMetaSection::genAIVKernelTypeAndSuSimtStackSize
    const size_t sizeof_TLV = 2 + 2 + 4;
    const size_t arr_size = 5;
    const size_t sizeof_arr = sizeof_TLV * arr_size;
    if (TLVOffset + sizeof_arr > Bytes.size()) {
      LDBG("[DEBUG] expect content size " << TLVOffset + sizeof_arr << ", is "
                                          << Bytes.size());
      return success();
    }

    const bool IsLittleEndian = Obj->isLittleEndian();
    const uint8_t AddrSize = Obj->getBytesInAddress();
    DataExtractor DE(Bytes, IsLittleEndian, AddrSize);

    // go to third TLV
    uint64_t Off = TLVOffset + sizeof_TLV * 3;

    uint16_t Type = DE.getU16(&Off);
    uint16_t Len = DE.getU16(&Off);

    // expect FuncMetaType::SIMT_WARP_STACK_SIZE
    if (Type != 0x0009 || Len != 0x0004) {
      LDBG("[DEBUG] Unexpected TLV format in " << Name << " (type=" << Type
                                               << ", len=" << Len << ")");
      return success();
    }

    int32_t StackSize = DE.getSigned(&Off, sizeof(int32_t));

    LDBG("[DEBUG] StackSize = " << StackSize);

    // stackLimit and StackSize are both per-thread bytes. StackSize is read
    // from the SIMT_WARP_STACK_SIZE TLV emitted by the compiler.
    if (StackSize > stackLimit) {
      llvm::errs() << llvm::formatv("[ERROR] SIMT per-thread stack size ({0} "
                                    "bytes) of kernel {1} exceeds limit ({2} "
                                    "bytes/thread)\n",
                                    StackSize, KernelName, stackLimit);
      return failure();
    }
  }

  return success();
}

LogicalResult lowerHostToBinary(
    const std::string &tempLLVMFile, std::string outputFileName,
    bool compileWithFatObj,
    const SmallVector<hacc::utils::ExternalFuncInfo> &externalFuncs,
    const std::map<SubCoreTarget, std::string> &bitcodePaths,
    const HIVMCMainConfig &config) {
  LDBG("Lowering host module from BiShengHIR to binary");
  SmallVector<StringRef> arguments;

  arguments.clear();
  arguments.push_back(""); // occupied for bin

  LDBG("Linking External Functions");
  LDBG("Num External Funcs: " << externalFuncs.size());

  for (const auto &extFunc : externalFuncs) {
    if (!llvm::sys::fs::exists(extFunc.srcPath)) {
      llvm::errs() << "External source file not found: " << extFunc.srcPath
                   << "\n";
      return failure();
    }
    LDBG("ExtFunc: " << extFunc.funcName << " FuncSrc: " << extFunc.srcPath);
    arguments.push_back(extFunc.srcPath);
  }
  auto bishengPath = getBiShengInstallPath();
  arguments.push_back("-x");
  arguments.push_back("ir");
  arguments.push_back(tempLLVMFile);
  std::vector<std::string> bitcodePathList = config.getExtraHostBCPaths();
  if (!bitcodePaths.count(SubCoreTarget::HOST)) {
    llvm::errs()
        << "[WARNING]cannot find bitcode from hivm attribute for host!\n";
  } else {
    std::string hostTilingFuncFilePath = bitcodePaths.at(SubCoreTarget::HOST);
    bitcodePathList.push_back(hostTilingFuncFilePath);
  }

  if (bitcodePathList.empty()) {
    llvm::errs() << "[ERROR]cannot find any bitcode files for host!\n";
    return failure();
  }
  for (const auto &BCPath : bitcodePathList) {
    arguments.push_back(BCPath);
  }
  arguments.push_back("--shared");
  LDBG("Compile with fat obj: " << (compileWithFatObj ? "True" : "False"));
  if (compileWithFatObj)
    arguments.push_back("--cce-fatobj-link");
  auto linkArgs = getLinkArgs();
  arguments.insert(arguments.end(), linkArgs.begin(), linkArgs.end());
  arguments.push_back("-o");
  std::string outputLib = "-";
  if (!outputFileName.empty() && outputFileName != "-") {
    outputLib =
        tryModifyFileName(tryReplaceExtension(outputFileName, ".so"), "lib");
  }
  arguments.push_back(outputLib);

  StringRef bishengBin = getBiShengCompilerName();
  if (failed(execute(bishengBin, bishengPath, arguments)))
    return failure();

  return success();
}

LogicalResult runHostBiShengLIRCompile(
    ModuleOp mod, const HIVMCMainConfig &config, const std::string &outputFile,
    const std::map<SubCoreTarget, std::string> &bitcodePaths) {
  if (!(config.shouldCompileLIR() && hacc::existHost(mod)))
    return success();

  mod = hacc::filterFuncsInModule(mod,
                                  /*shouldInclude=*/hacc::notExportedAsDag);
  bool compileWithFatObj = hacc::existEntryHost(mod);
  hivm::removeModuleCoreTypeAttr(mod);
  // We need to remove hacc's attr. Otherwise, translateModuleToLLVMIR calls
  // HACCDialectLLVMIRTranslationInterface::amendOperation. That func requires
  // LLVM::LLVMFuncOp casted from the input param Op. The input Op could be
  // ModuleOp if hacc's attr exists
  // because hacc dialect has the LLVMTranslationDialectInterface.
  mod->removeAttr(hacc::TargetAttr::name);

  // Remove simt_entry attribute to avoid the internal-linkage set of simt_vf
  // decls.
  mod->walk([&](LLVM::LLVMFuncOp funcOp) {
    if (auto cconvAttr =
            funcOp->getAttr(hivm_regbaseintrins::kDavinciCallingConvAttrName)) {
      if (mlir::isa<hivm_regbaseintrins::SIMT_EntryAttr>(cconvAttr)) {
        funcOp->removeAttr(hivm_regbaseintrins::kDavinciCallingConvAttrName);
      }
    }
  });

  LDBG("Lowering host module from BiShengHIR to LLVM Dialect IR");
  if (failed(runPipeline(mod, buildBiShengHIRAVEToLLVMPipeline, config,
                         "Host BiShengHIR to LLVM"))) {
    return failure();
  }

  // Collect external funcs before module translation to llvm-ir
  SmallVector<hacc::utils::ExternalFuncInfo> externalFuncs =
      hacc::utils::collectExternalFuncs(mod);

  LLVM_DEBUG({
    if (!externalFuncs.empty()) {
      llvm::dbgs() << "Found " << externalFuncs.size()
                   << " external functions:\n";
      for (const auto &func : externalFuncs) {
        llvm::dbgs() << "  " << func.funcName << " in " << func.srcPath << "\n";
      }
    } else {
      llvm::dbgs() << "No external functions found\n";
    }
  });

  llvm::LLVMContext llvmContext;
  LDBG("Translating host module from LLVM Dialect IR to BiShengLIR");
  std::unique_ptr<llvm::Module> llvmModule =
      translateModuleToLegacyLLVMIR(mod, llvmContext);
  if (!llvmModule)
    return mod->emitError(
        "Failed to translate host module from LLVM Dialect IR to BiShengLIR\n");
  SmallVector<IRModulePair> llvmHostFile;
  llvmHostFile.emplace_back(std::move(llvmModule), SubCoreTarget::HOST);

  LDBG("Lowering host module from BiShengLIR to binary");
  auto tempLLVMFileName = saveToFiles(llvmHostFile, outputFile, false, true);
  if (failed(lowerHostToBinary(tempLLVMFileName[0].first->getFilename().str(),
                               outputFile, compileWithFatObj, externalFuncs,
                               bitcodePaths, config)))
    return mod->emitError(
        "Failed to lower host module from BiShengLIR to binary\n");

  return success();
}

bool runSIMTToLLVMCompile(ArrayRef<ModuleOp> modules, HIVMCMainConfig config) {
  config.enableSIMTOnly(true);
  bool result = true;
  for (auto module : modules) {
    result &= runPipeline(module, buildSIMTPipeline, config, "BiShengSIMT")
                  .succeeded();
  }
  return result;
}

bool runSIMDToLLVMCompile(ModuleOp module, HIVMCMainConfig &config) {
  return runPipeline(module, buildBiShengHIRAVEToLLVMPipeline, config,
                     "BiShengSIMD")
      .succeeded();
}
} // namespace

bool bishengir::isVFStackOverflowError(const llvm::Error &err) {
  return err.isA<VFStackOverflowError>();
}

llvm::Error bishengir::runBiShengLIRCompileA5(
    ModuleOp module, HIVMCMainConfig config,
    const std::map<SubCoreTarget, std::string> &bitcodePaths) {
  auto separatedModule = hacc::separateHostDeviceModule(module);
  auto &hostModule = separatedModule.first;
  auto &deviceModule = separatedModule.second;

  // if "-" is used as part of some actual file names, replace it with "_"
  std::string outputFile = config.outputFile();
  if (outputFile == "-" && config.shouldCompileLIR()) {
    outputFile = "_";
  }

  // Handle --save-temps=<directory> option to store temp files
  // Use a separate path for temp files to avoid affecting the final output path
  std::string tempFilesOutputPath = outputFile;
  if (!config.shouldSaveTemps().empty()) {
    llvm::SmallString<256> saveTempsDir(config.shouldSaveTemps());
    if (llvm::sys::fs::make_absolute(saveTempsDir)) {
      llvm::errs() << "[ERROR] Failed to get absolute path for save-temps.\n";
      return llvm::make_error<DeviceCompileError>();
    }
    if (!llvm::sys::fs::exists(saveTempsDir))
      if (auto ec = llvm::sys::fs::create_directories(saveTempsDir)) {
        llvm::errs() << "[ERROR] Failed to create save-temps directory: "
                     << saveTempsDir << "\n";
        return llvm::make_error<DeviceCompileError>();
      }
    llvm::sys::path::append(saveTempsDir,
                            llvm::sys::path::filename(outputFile));
    tempFilesOutputPath = std::string(saveTempsDir);
  }

  size_t deviceInputParamSize = hacc::countDeviceArgSizeInByte(deviceModule);
  config.updateMaxInputParamsSizeInBytes(deviceInputParamSize);
  if (llvm::Error err =
          runDeviceBiShengLIRCompile(deviceModule, config, outputFile,
                                     tempFilesOutputPath, bitcodePaths)) {
    deviceModule->emitError("Failed to compile BiShengLIR for device");
    return err;
  }

  if (failed(
          checkSIMTStackLimit(config, tryReplaceExtension(outputFile, "o")))) {
    return llvm::make_error<DeviceCompileError>();
  }

  if (!(config.shouldCompileLIR() && hacc::existHost(hostModule)))
    return llvm::Error::success();

  // set tmp output file path for host ir
  // TODO: find a better way to create temp files
  config.compileHost(true).setHostOutputFile(
      tryReplaceExtension(outputFile, "o"));
  if (failed(runHostBiShengLIRCompile(hostModule, config, outputFile,
                                      bitcodePaths))) {
    deviceModule->emitError("Failed to compile BiShengLIR for host");
    return llvm::make_error<DeviceCompileError>();
  }

  return llvm::Error::success();
}

llvm::Error bishengir::runHIVMCCompileA5(ModuleOp hirCompileModule,
                                         HIVMCMainConfig config) {
  // Echo executed command lines when --save-temps is set.
  setEchoCommandLines(!config.shouldSaveTemps().empty());

  BishengAsyncRuntime *runtime = config.getRuntime();
  MLIRContext *ctx = hirCompileModule->getContext();
  mlir::DiagnosticEngine &diagEngine = ctx->getDiagEngine();
  std::vector<Diagnostic> collectedDiagnostics;
  // Collect diagnostics and emit them afterwards because we have tuning
  // mechanism.
  auto handlerID =
      diagEngine.registerHandler([&collectedDiagnostics](Diagnostic &diag) {
        collectedDiagnostics.emplace_back(std::move(diag));
      });

  LogicalResult runPipelineStatus = failure();

  // The runtime is created at CLI main() and the LoadInit command
  // (submitLoadInit) is submitted at runRegBasePipeline entry (before the
  // first RegBase Pass).  This function reads the runtime off the config:
  // emit lir_lowering begin/end trace events for the post-RegBase HIVM
  // lowering, then runBiShengLIRCompileA5 (which also reads
  // config.getRuntime()) lets compileDeviceKernel drain LoadInit / PreloadBase
  // / PreloadFinalDelta tickets and submit compile on the lane Worker.
  if (runtime && runtime->isActive())
    runtime->emitEvent("MAIN", "lir_lowering", "begin");

  if (config.shouldEnableSIMTOnly()) {
    runPipelineStatus = success(runSIMTToLLVMCompile(hirCompileModule, config));
  } else {
    auto [mainMod, simtMods] = getMixedModules(hirCompileModule);
    // SIMT modules run triton lowering pipeline
    // Main module runs regular pipeline
    runPipelineStatus = success(runSIMTToLLVMCompile(simtMods, config) &&
                                runSIMDToLLVMCompile(mainMod, config));
  }

  if (succeeded(runPipelineStatus)) {
    runPipelineStatus = runPipeline(hirCompileModule, buildHIREpiloguePipeline,
                                    config, "BiShengHIREpilogue");
  }

  if (config.shouldOnlyRunHIVMPipeline()) {
    config.lowerToLLVMFlag(false);
  }

  if (config.shouldEnableCPURunner()) {
    config.lowerToLLVMFlag(false);
  }

  // Restore to the default handler.
  diagEngine.eraseHandler(handlerID);

  if (failed(runPipelineStatus)) {
    for (auto &diag : llvm::reverse(collectedDiagnostics)) {
      diagEngine.emit(std::move(diag));
    }
    if (runtime)
      runtime->emitEvent("MAIN", "lir_lowering", "end", "fail");
    return llvm::make_error<DeviceCompileError>();
  }

  if (config.shouldOnlyRunHIVMPipeline()) {
    auto outputFile = config.outputFile();
    std::string errorMessage;
    auto fileHandle = mlir::openOutputFile(outputFile, &errorMessage);
    if (!fileHandle) {
      llvm::errs() << "[ERROR] Failed to open: " << outputFile
                   << " error message: " << errorMessage << "\n";
      return llvm::make_error<DeviceCompileError>();
    }
    hirCompileModule.print(
        fileHandle->os(),
        mlir::OpPrintingFlags().enableDebugInfo(
            config.shouldEnableSanitizer() || config.shouldEnableDebugInfo()));
    fileHandle->keep();
    if (runtime)
      runtime->emitEvent("MAIN", "lir_lowering", "end");
    return llvm::Error::success();
  }

  if (config.shouldEnableCPURunner()) {
    auto outputFile = config.outputFile();
    auto fileHandle = mlir::openOutputFile(outputFile);
    assert(fileHandle != nullptr);
    fileHandle->os() << hirCompileModule << '\n';
    fileHandle->keep();
    if (runtime)
      runtime->emitEvent("MAIN", "lir_lowering", "end");
    return llvm::Error::success();
  }

  auto bishengPath = getBiShengInstallPath();
  auto bitcodePaths = getBitcodePathsBySubCoreTarget(hirCompileModule);
  if (runtime)
    runtime->emitEvent("MAIN", "lir_lowering", "end");
  auto result = runBiShengLIRCompileA5(hirCompileModule, config, bitcodePaths);
  // Runtime is drained + joined by ~CompileScope at main() scope exit.
  return result;
}
