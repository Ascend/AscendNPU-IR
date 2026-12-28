//===- BiShengIRCompileConfig.cpp - BiShengIR Compile Config -----*- C++-*-===//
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

#include "bishengir/Config/bishengir-config.h"
#include "bishengir/Dialect/Analysis/VFFusion/Utils.h"
#include "bishengir/Dialect/HACC/Targets/NPUTargetSpecUtils.h"
#include "bishengir/Dialect/HACC/Utils/Utils.h"
#include "bishengir/Dialect/HIVM/Utils/MultiBufferMode.h"
#include "bishengir/Tools/Utils/Utils.h"
#include "bishengir/Tools/bishengir-compile/BiShengIRCompile.h"
#include "bishengir/Tools/bishengir-compile/Config.h"

#if BISHENGIR_ENABLE_TRITON_COMPILE
#include "proton/Dialect/include/Conversion/ProtonToProtonGPU/Passes.h"
#endif

#include "mlir/Support/LLVM.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/ADT/Twine.h"
#include "llvm/Support/CommandLine.h"
#include "llvm/Support/Error.h"
#include "llvm/Support/ErrorHandling.h" // report_fatal_error
#include "llvm/Support/ManagedStatic.h"

using namespace bishengir;
using namespace llvm;
using namespace mlir::triton;

#if BISHENGIR_ENABLE_TRITON_COMPILE
static proton::ConvertProtonToProtonGPUOptions protonGPUCompileConfig;

namespace bishengir {
const proton::ConvertProtonToProtonGPUOptions &getProtonGPUCompileConfig() {
  return protonGPUCompileConfig;
}
} // namespace bishengir
#endif

namespace {
static cl::OptionCategory featCtrlCategory("BiShengIR Feature Control Options");
static cl::OptionCategory dfxCtrlCategory("BiShengIR DFX Control Options");
static cl::OptionCategory
    generalOptCategory("BiShengIR General Optimization Options");
static cl::OptionCategory
    hfusionOptCategory("BiShengIR HFusion Optimization Options");
static cl::OptionCategory
    hivmOptCategory("BiShengIR HIVM Optimization Options");
static cl::OptionCategory protonCategory("BiShengIR Proton Options");
static cl::OptionCategory targetCategory("BiShengIR Target Options");
static cl::OptionCategory
    simtOptCategory("BiShengIR SIMT Optimization Options");
static llvm::cl::OptionCategory
    enableCPURunnerCategory("BiShengIR CPU Runner Options");
static cl::OptionCategory
    sharedWithDownstreamToolchainCategory("Options Shared with HIVMC");

/// This class is intended to manage the handling of command line options for
/// creating bishengir-compile config. This is a singleton.
/// Options that are not exposed to the user should not be added here.
struct BiShengIRCompileMainConfigCLOptions : public BiShengIRCompileMainConfig {
  BiShengIRCompileMainConfigCLOptions() {
    // These options are static but all uses ExternalStorage to initialize the
    // members of the parent class. This is unusual but since this class is a
    // singleton it basically attaches command line option to the singleton
    // members.

#define GEN_OPTION_REGISTRATIONS
#include "bishengir/Tools/bishengir-compile/CompileOptions.cpp.inc"

    // -------------------------------------------------------------------------//
    //                        Input & Output setting options
    // -------------------------------------------------------------------------//

    static cl::opt<std::string, /*ExternalStorage=*/true> inputFilename(
        cl::Positional, cl::desc("<input file>"), cl::location(inputFileFlag),
        cl::init("-"));

    static cl::opt<std::string, /*ExternalStorage=*/true> outputFile(
        "o", cl::desc("Specify output bin name"), cl::location(outputFileFlag),
        cl::init("-"));

    //===--------------------------------------------------------------------===//
    //                          CPU Runner Options
    //===--------------------------------------------------------------------===//

#if MLIR_ENABLE_EXECUTION_ENGINE
    static llvm::cl::opt<CPURunnerMetadata<false>, /*ExternalStorage=*/true,
                         CPURunnerMetadataParser<false>>
        enableCPURunner{
            "enable-cpu-runner",
            llvm::cl::desc(
                "Enable CPU runner lowering pipeline on the final output."),
            llvm::cl::location(enableCPURunnerFlag),
            llvm::cl::cat(enableCPURunnerCategory)};

    static llvm::cl::opt<CPURunnerMetadata<true>, /*ExternalStorage=*/true,
                         CPURunnerMetadataParser<true>>
        enableCPURunnerBefore{
            "enable-cpu-runner-before",
            llvm::cl::desc("Enable BiShengIR CPU runner before "
                           "the specified pass and stop the execution."),
            llvm::cl::location(enableCPURunnerBeforeFlag),
            llvm::cl::cat(enableCPURunnerCategory)};

    static llvm::cl::opt<CPURunnerMetadata<true>, /*ExternalStorage=*/true,
                         CPURunnerMetadataParser<true>>
        enableCPURunnerAfter{
            "enable-cpu-runner-after",
            llvm::cl::desc(
                "Enable BiShengIR CPU runner after the specified pass "
                "and stop the execution."),
            llvm::cl::location(enableCPURunnerAfterFlag),
            llvm::cl::cat(enableCPURunnerCategory)};
#endif // MLIR_ENABLE_EXECUTION_ENGINE

    static cl::opt<int32_t, /*ExternalStorage=*/true> simtStackLimitOpt(
        "simt-stack-limit",
        cl::desc("Per-thread stack size limit (bytes) for SIMT kernels. The "
                 "compiler fails compilation if a kernel's per-thread stack "
                 "usage exceeds this limit. If unset, the check is skipped "
                 "— Triton-Ascend owns the policy (env var, default) and "
                 "always forwards a resolved value. Set to a negative value "
                 "to disable the check; 0 is a valid (strict) limit."),
        cl::value_desc("bytes-per-thread"), cl::location(simtStackLimitFlag),
        cl::cat(sharedWithDownstreamToolchainCategory));

    // when enableSanitizer/enableMemoryDisplay is true, enable
    // printDebugInfoOpt
    auto &opts = cl::getRegisteredOptions();
    if ((enableSanitizer || enableMemoryDisplay || enableDebugInfo ||
         enableDebugVariables) &&
        (opts.count("mlir-print-debuginfo") != 0)) {
      static_cast<cl::opt<bool> *>(opts["mlir-print-debuginfo"])
          ->setValue(true);
    }
  }
};
} // namespace

ManagedStatic<BiShengIRCompileMainConfigCLOptions> clOptionsConfig;
namespace option_handler {
template <typename T, bool ExternalStorage>
std::string handleOpt(const cl::opt<T, ExternalStorage> &opt) {
  llvm::report_fatal_error("not handled");
}

template <bool ExternalStorage>
std::string handleOpt(const cl::opt<bool, ExternalStorage> &opt) {
  return opt.getValue() ? "true" : "false";
}

template <bool ExternalStorage>
std::string handleOpt(const cl::opt<std::string, ExternalStorage> &opt) {
  return opt.getValue();
}

#define HANDLE_OPT_INT_OR_FLOAT(TYPE)                                          \
  template <bool ExternalStorage>                                              \
  std::string handleOpt(const cl::opt<TYPE, ExternalStorage> &opt) {           \
    return std::to_string(opt.getValue());                                     \
  }

HANDLE_OPT_INT_OR_FLOAT(unsigned)
HANDLE_OPT_INT_OR_FLOAT(int)

template <bool ExternalStorage>
std::string
handleOpt(const cl::opt<MultiBufferStrategy, ExternalStorage> &opt) {
  const std::map<MultiBufferStrategy, std::string> keyMap = {
      {MultiBufferStrategy::NO_LIMIT, "no-limit"},
      {MultiBufferStrategy::ONLY_CUBE, "only-cube"},
      {MultiBufferStrategy::ONLY_VECTOR, "only-vector"},
      {MultiBufferStrategy::CUBE_NO_L0C, "no-l0c"},
  };
  return keyMap.at(opt.getValue());
}

template <bool ExternalStorage>
std::string
handleOpt(const cl::opt<mlir::hacc::TargetDevice, ExternalStorage> &opt) {
  return mlir::hacc::stringifyTargetDeviceEnum(opt.getValue()).str();
}
} // namespace option_handler

void BiShengIRCompileMainConfig::collectHIVMCArgs() {
  std::vector<std::string> collectedArgs;
  auto &opts = cl::getRegisteredOptions();

  bool isRegBase =
      mlir::hacc::utils::isRegBasedArch(clOptionsConfig->getTarget());
  bool collectA3OnlyOptions = !isRegBase;
  bool collectA5OnlyOptions = isRegBase;
  // Referenced from generated code, disable unused variable warning.
  (void)collectA3OnlyOptions;
  (void)collectA5OnlyOptions;

  // Warning: please do not modify this part unless you know what you're doing.
  for (auto &[optStr, opt] : opts) {
    // Skip options that were not explicitly set by the user, matching A5
    // behavior. Without this check, all registered options (with their default
    // values) are forwarded to hivmc, producing a diverging argument list.
    if (opt->getNumOccurrences() == 0)
      continue;

    std::string optValue = "";

#define GEN_OPTION_COLLECTION
#include "bishengir/Tools/bishengir-compile/CompileOptions.cpp.inc"

    if (optValue.empty())
      continue;

    collectedArgs.push_back(optStr.str() + "=" + optValue);
  }

  for (auto &args : clOptionsConfig->getHIVMCArgs()) {
    if (args.empty())
      continue;

    for (auto arg : llvm::split(args, " "))
      collectedArgs.push_back(arg.str());
  }

  // collect all --link-aicore-bitcode args and merge them
  std::vector<std::string> filteredArgs;
  for (const auto &arg : collectedArgs) {
    llvm::StringRef argRef(arg);
    if (argRef.starts_with("--link-aicore-bitcode=") ||
        argRef.starts_with("link-aicore-bitcode="))
      continue;
    filteredArgs.push_back(arg);
  }
  collectedArgs = std::move(filteredArgs);

  // Collect .bc paths from --link-aicore-bitcode only.
  std::vector<std::string> linkPaths;
  for (const auto &path : clOptionsConfig->getLinkAicoreBitcode()) {
    if (!path.empty())
      linkPaths.push_back(path);
  }
  if (!linkPaths.empty()) {
    std::string linkOpt = "link-aicore-bitcode=";
    for (size_t i = 0; i < linkPaths.size(); ++i) {
      if (i > 0)
        linkOpt += ',';
      linkOpt += linkPaths[i];
    }
    collectedArgs.push_back(std::move(linkOpt));
  }

  clOptionsConfig->setHIVMCArgs(collectedArgs);
}

void BiShengIRCompileMainConfig::collectHIVMCArgs(
    BiShengIRCompileMainConfig &config) {
  std::vector<std::string> collectedArgs;
  auto &opts = cl::getRegisteredOptions();

  bool isRegBase =
      mlir::hacc::utils::isRegBasedArch(clOptionsConfig->getTarget());
  bool collectA3OnlyOptions = !isRegBase;
  bool collectA5OnlyOptions = isRegBase;
  // Referenced from generated code, disable unused variable warning.
  (void)collectA3OnlyOptions;
  (void)collectA5OnlyOptions;

  for (auto &[optStr, opt] : opts) {
    if (opt->getNumOccurrences() == 0)
      continue;

    std::string optValue = "";

#define GEN_OPTION_COLLECTION
#include "bishengir/Tools/bishengir-compile/CompileOptions.cpp.inc"

    if (optValue.empty())
      continue;

    collectedArgs.push_back(optStr.str() + "=" + optValue);
  }

  for (auto &args : config.getHIVMCArgs()) {
    if (args.empty())
      continue;

    for (auto arg : llvm::split(args, " "))
      if (!arg.empty())
        collectedArgs.push_back(arg.str());
  }

  std::vector<std::string> filteredArgs;
  for (const auto &arg : collectedArgs) {
    llvm::StringRef argRef(arg);
    if (argRef.starts_with("--link-aicore-bitcode=") ||
        argRef.starts_with("link-aicore-bitcode="))
      continue;
    filteredArgs.push_back(arg);
  }
  collectedArgs = std::move(filteredArgs);

  std::vector<std::string> linkPaths;
  for (const auto &path : config.getLinkAicoreBitcode()) {
    if (!path.empty())
      linkPaths.push_back(path);
  }
  if (!linkPaths.empty()) {
    std::string linkOpt = "link-aicore-bitcode=";
    for (size_t i = 0; i < linkPaths.size(); ++i) {
      if (i > 0)
        linkOpt += ',';
      linkOpt += linkPaths[i];
    }
    collectedArgs.push_back(std::move(linkOpt));
  }

  config.setHIVMCArgs(collectedArgs);
}

bool BiShengIRCompileMainConfig::isSharedWithDownstreamToolchain(
    llvm::StringRef argName) {
  auto &opts = cl::getRegisteredOptions();
  auto it = opts.find(argName);
  if (it == opts.end())
    return true;

  return llvm::any_of(it->second->Categories,
                      [](const cl::OptionCategory *cat) {
                        return cat == &sharedWithDownstreamToolchainCategory;
                      });
}

void BiShengIRCompileMainConfig::registerCLOptions() {
  // Make sure that the options struct has been initialized.
  *clOptionsConfig;
}

/// Apply arch-dependent defaults that must not override user-provided flags.
///
/// `--set-workspace-multibuffer` keeps the TableGen default of 4 for A3, but
/// Ascend950/RegBase defaults to 2 (double-buffer) to match A5 CV-pipelining
/// depth and avoid cbuf OOM in PlanMemory. Explicit CLI values are preserved.
///
/// `--limit-auto-multi-buffer-buffer` keeps only-cube on A3/membase. On
/// Ascend950/RegBase, MixCV vector-side buffers are included by default
/// (no-limit) unless the user explicitly set the flag.
///
/// `--enable-hivm-unit-flag-sync` is enabled by default on Ascend950/RegBase
/// unless the user explicitly set the flag.
///
/// `--enable-preload` is enabled by default on Ascend950/RegBase, but disabled
/// on A3/membase. Explicit CLI values are preserved.
///
/// `--enable-lib-call-no-inline` is enabled by default on RegBase, but disabled
/// on membase. Explicit CLI values are preserved.
static bool hasExplicitCLOption(llvm::StringRef name) {
  auto &opts = cl::getRegisteredOptions();
  auto it = opts.find(name);
  return it != opts.end() && it->second->getNumOccurrences() != 0;
}

static bool isBeforeSIMTDebugSupport(const CannVersion &version) {
  constexpr auto firstRelease = std::make_tuple(9u, 2u, 0u);
  if (version.release != firstRelease)
    return version.release < firstRelease;
  StringRef prerelease = version.prerelease;
  if (prerelease == "alpha" || prerelease.starts_with("alpha.") ||
      prerelease == "beta")
    return true;
  unsigned beta;
  return prerelease.consume_front("beta.") &&
         !prerelease.getAsInteger(10, beta) && beta < 2;
}

static void
applyArchDependentCompileDefaults(BiShengIRCompileMainConfig &config) {
  if (!mlir::hacc::utils::isRegBasedArch(config.getTarget()))
    return;
  // CANN packages before 9.2.0-beta.2 lack SIMT print support in ccelib.
  // Explicit flags can still enable debug with a compatible runtime.
  if (mlir::hacc::utils::isAscend950(config.getTarget()) &&
      !hasExplicitCLOption("enable-simt-device-debug")) {
    if (auto version = detectCannVersionWithPrerelease();
        version && isBeforeSIMTDebugSupport(*version))
      config.setEnableSIMTDeviceDebug(false);
  }
  config.setSimtVFDynamicSize(mlir::hacc::resolveSimtVFDynamicSize(
      config.getTarget(), config.getSimtVFDynamicSize(),
      hasExplicitCLOption("simt-vf-dynamic-size")));
  if (!hasExplicitCLOption("set-workspace-multibuffer"))
    config.setSetWorkspaceMultibuffer(2);
  if (!hasExplicitCLOption("limit-auto-multi-buffer-buffer"))
    config.setLimitAutoMultiBufferBuffer(MultiBufferStrategy::NO_LIMIT);
  if (!hasExplicitCLOption("enable-hivm-unit-flag-sync"))
    config.setEnableHIVMUnitFlagSync(true);
  if (!hasExplicitCLOption("enable-preload"))
    config.setEnablePreload(true);
  if (!hasExplicitCLOption("enable-lib-call-no-inline"))
    config.setEnableLibCallNoInline(true);
  // Use the target's SIMT VF default budget (A5: 216 KiB, A6: 344 KiB)
  // as the shared-memory default when the CLI option is unset.
  if (!hasExplicitCLOption("shared-mem-dynamic-size"))
    config.setSharedMemDynamicSize(
        mlir::hacc::resolveSimtVFDynamicSize(config.getTarget(), 216, false) *
        1024);
}

/// Validate --multibuffer-mode, emit deprecation warnings for the legacy
/// limit-* flags, and keep workspace depth in sync when gm > 1.
static void
applyMultiBufferModeCompatibility(BiShengIRCompileMainConfig &config) {
  const bool explicitMode = hasExplicitCLOption("multibuffer-mode");
  const bool explicitOnlyLocal =
      hasExplicitCLOption("limit-auto-multi-buffer-only-for-local-buffer");
  const bool explicitOfLocal =
      hasExplicitCLOption("limit-auto-multi-buffer-of-local-buffer");
  const bool explicitMixBuffer =
      hasExplicitCLOption("limit-auto-multi-buffer-buffer");
  const bool explicitLegacy =
      explicitOnlyLocal || explicitOfLocal || explicitMixBuffer;
  const bool isRegBased = mlir::hacc::utils::isRegBasedArch(config.getTarget());

  if (explicitMode) {
    mlir::hivm::MultiBufferMode mode;
    std::string parseError;
    if (failed(mlir::hivm::parseMultiBufferMode(config.getMultibufferMode(),
                                                mode, parseError))) {
      report_fatal_error(llvm::Twine("invalid --multibuffer-mode: ") +
                             parseError + "\n",
                         /*GenCrashDiag=*/false);
    }
    if (explicitLegacy) {
      llvm::errs()
          << "[WARNING] --limit-auto-multi-buffer-only-for-local-buffer, "
             "--limit-auto-multi-buffer-of-local-buffer and "
             "--limit-auto-multi-buffer-buffer are deprecated and ignored "
             "when --multibuffer-mode is set. They will be removed in "
             "BiShengIR 1.4.0. Keep using --multibuffer-mode=\""
          << mlir::hivm::formatMultiBufferMode(mode) << "\".\n";
    }
    // Keep CV pipeline depth aligned with the GM slot count when GM is on.
    if (mode.gm > 1)
      config.setSetWorkspaceMultibuffer(mode.gm);
    config.setLimitAutoMultiBufferOnlyForLocalBuffer(mode.gm <= 1);
    config.setLimitAutoMultiBufferOfLocalBuffer(
        mode.l0c <= 1 ? MultiBufferStrategy::CUBE_NO_L0C
                      : MultiBufferStrategy::NO_LIMIT);
    if (mode.ub <= 1 && mode.l1 > 1)
      config.setLimitAutoMultiBufferBuffer(MultiBufferStrategy::ONLY_CUBE);
    else if (mode.ub > 1 && mode.l1 <= 1)
      config.setLimitAutoMultiBufferBuffer(MultiBufferStrategy::ONLY_VECTOR);
    else
      config.setLimitAutoMultiBufferBuffer(MultiBufferStrategy::NO_LIMIT);
    return;
  }

  if (explicitLegacy) {
    mlir::hivm::MultiBufferMode recommended = mlir::hivm::legacyMultiBufferMode(
        isRegBased, config.getEnableAutoMultiBuffer(),
        config.getLimitAutoMultiBufferOnlyForLocalBuffer(),
        config.getLimitAutoMultiBufferOfLocalBuffer() ==
            MultiBufferStrategy::CUBE_NO_L0C,
        config.getLimitAutoMultiBufferBuffer() ==
            MultiBufferStrategy::ONLY_CUBE,
        config.getLimitAutoMultiBufferBuffer() ==
            MultiBufferStrategy::ONLY_VECTOR,
        config.getSetWorkspaceMultibuffer());
    llvm::errs()
        << "[WARNING] --limit-auto-multi-buffer-only-for-local-buffer, "
           "--limit-auto-multi-buffer-of-local-buffer and "
           "--limit-auto-multi-buffer-buffer are deprecated and will be "
           "removed in BiShengIR 1.4.0. Equivalent setting: "
           "--multibuffer-mode=\""
        << mlir::hivm::formatMultiBufferMode(recommended) << "\". "
        << "A3 default gm=4, A5 default gm=2; set a level to 1 to disable "
           "it.\n";
  }
}

BiShengIRCompileMainConfig BiShengIRCompileMainConfig::createFromCLOptions() {
  BiShengIRCompileMainConfig::collectHIVMCArgs();
  applyArchDependentCompileDefaults(*clOptionsConfig);
  applyMultiBufferModeCompatibility(*clOptionsConfig);
  return *clOptionsConfig;
}

BiShengIRCompileMainConfig
BiShengIRCompileMainConfig::createFromCLOptions(bool regbase) {
  if (regbase) {
    BiShengIRCompileMainConfig::collectHIVMCArgs(*clOptionsConfig);
    // Enforce <= 3 items
    if (clOptionsConfig->getSimtTritonGrid().size() > 3) {
      report_fatal_error(
          "Invalid --simt-triton-grid: at most 3 elements allowed x,y,z.\n");
    }
    StringTmpPath path(clOptionsConfig->getOutputFile());
    llvm::cantFail(llvm::errorCodeToError(canonicalizePath(path)),
                   "failed to canonicalize output file path.");
    clOptionsConfig->setOutputFile(path.str().str());
    applyArchDependentCompileDefaults(*clOptionsConfig);
    applyMultiBufferModeCompatibility(*clOptionsConfig);
    return *clOptionsConfig;
  } else {
    BiShengIRCompileMainConfig::collectHIVMCArgs();
    applyArchDependentCompileDefaults(*clOptionsConfig);
    applyMultiBufferModeCompatibility(*clOptionsConfig);
    return *clOptionsConfig;
  }
}
