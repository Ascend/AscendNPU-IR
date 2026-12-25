//===- Utils.cpp - Utilities to support the HACC dialect ------------------===//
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
//
// This file implements utilities for the HACC dialect.
//
//===----------------------------------------------------------------------===//

#include "bishengir/Dialect/HACC/Utils/Utils.h"
#include "bishengir/Dialect/HACC/IR/HACC.h"
#include "bishengir/Dialect/HACC/Targets/NPUTargetSpecUtils.h"
#include "bishengir/Target/NPU/NPUArchitectureFeatures.h"

#include "mlir/Conversion/LLVMCommon/TypeConverter.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/SCF/IR/SCF.h"

#include "llvm/Support/Casting.h"
#include "llvm/Support/FormatVariadic.h"

#include <numeric>
#include <optional>
#include <unordered_set>

#define DEBUG_TYPE "bishengir-hacc-utils"

namespace {
constexpr static llvm::StringLiteral kNPUStr = "NPU";
} // namespace

namespace mlir {
namespace hacc {
namespace utils {

//===----------------------------------------------------------------------===//
// Utility functions for HACCFunction
//===----------------------------------------------------------------------===//
constexpr const static uint64_t kBitsInByte = 8;

bool isHost(Operation *func) {
  auto haccFunction = dyn_cast_if_present<hacc::HACCFunction>(func);
  if (!haccFunction)
    return false;

  return haccFunction.isHost();
}

bool isDevice(Operation *func) {
  auto haccFunction = dyn_cast_if_present<hacc::HACCFunction>(func);
  if (!haccFunction)
    return false;

  return haccFunction.isDevice();
}

bool isDeviceEntry(Operation *func) {
  auto haccFunction = dyn_cast_if_present<hacc::HACCFunction>(func);
  if (!haccFunction)
    return false;

  return haccFunction.isDeviceEntry();
}

bool isExportedDevice(Operation *func) {
  return isDevice(func) && func->hasAttrOfType<UnitAttr>(kExportDeviceAttrName);
}

bool isCompilationRoot(Operation *func) {
  return isDeviceEntry(func) || isExportedDevice(func);
}

bool hasNoIOAlias(Operation *func) {
  return func->hasAttr(hacc::NoIOAliasAttr::name);
}

std::optional<HostFuncType> getHostFuncType(Operation *func) {
  auto haccFunction = dyn_cast_if_present<hacc::HACCFunction>(func);
  if (!haccFunction)
    return {};

  return haccFunction.getHostFuncType();
}

bool isKernelArg(Operation *func, unsigned argIdx, KernelArgType argType) {
  auto haccFunction = dyn_cast_if_present<hacc::HACCFunction>(func);
  if (!haccFunction)
    return false;

  return haccFunction.isKernelArg(argIdx, argType);
}

std::optional<BlockArgument> getBlockArgument(func::FuncOp funcOp,
                                              KernelArgType argType) {
  auto blockArgs = funcOp.getArguments();
  for (size_t idx = 0; idx < blockArgs.size(); idx++) {
    if (hacc::utils::isKernelArg(funcOp, idx, argType)) {
      return blockArgs[idx];
    }
  }
  return std::nullopt;
}

bool isTilingArg(Operation *func, unsigned argIdx) {
  auto haccFunction = dyn_cast_if_present<hacc::HACCFunction>(func);
  if (!haccFunction)
    return false;

  return haccFunction.isKernelArg(argIdx, hacc::KernelArgType::kTilingData) ||
         haccFunction.isKernelArg(argIdx, hacc::KernelArgType::kTilingKey);
}

void setDevice(Operation *func) {
  auto haccFunction = dyn_cast_if_present<hacc::HACCFunction>(func);
  if (!haccFunction)
    return;

  haccFunction.setDevice();
}

void setDeviceEntry(Operation *func) {
  auto haccFunction = dyn_cast_if_present<hacc::HACCFunction>(func);
  if (!haccFunction)
    return;

  haccFunction.setDeviceEntry();
}

void setHost(Operation *func) {
  auto haccFunction = dyn_cast_if_present<hacc::HACCFunction>(func);
  if (!haccFunction)
    return;

  haccFunction.setHost();
}

void setHostFuncType(Operation *func, HostFuncType hostFuncType) {
  auto haccFunction = dyn_cast_if_present<hacc::HACCFunction>(func);
  if (!haccFunction)
    return;

  haccFunction.setHostFuncType(hostFuncType);
}

void setAlwaysInline(Operation *func) {
  auto haccAlwaysInlineAttr = hacc::stringifyHACCToLLVMIRTranslateAttr(
      hacc::HACCToLLVMIRTranslateAttr::ALWAYS_INLINE);
  func->setAttr(haccAlwaysInlineAttr,
                OpBuilder(func->getContext()).getUnitAttr());
}

SmallVector<ExternalFuncInfo> collectExternalFuncs(ModuleOp mod) {
  SmallVector<ExternalFuncInfo> externalFuncs;
  llvm::SmallSet<typename llvm::StringRef, 1>
      seenFiles; // Assume 1 external func per host module

  mod.walk([&](LLVM::LLVMFuncOp funcOp) {
    if (auto attr = funcOp->getAttrOfType<StringAttr>(
            hacc::ExternalFunctionPathAttr::name)) {
      StringRef srcPath = attr;
      StringRef funcName = funcOp.getName();

      if (seenFiles.insert(srcPath).second) {
        externalFuncs.push_back({funcName, srcPath});
      }
    }
  });

  return externalFuncs;
}

//===----------------------------------------------------------------------===//
// Data Layout and Target Info
//===----------------------------------------------------------------------===//

std::optional<HACCTargetDeviceSpecInterface> getNPUTargetSpec(ModuleOp op) {
  auto interface = op.getTargetSystemSpec();
  if (!interface)
    return std::nullopt;

  auto deviceSpec = interface.getDeviceSpecForDeviceID(
      StringAttr::get(op->getContext(), kNPUStr));
  if (!deviceSpec)
    return std::nullopt;

  return dyn_cast<HACCTargetDeviceSpecInterface>(deviceSpec.value());
}

void setNPUTargetSpec(ModuleOp op, HACCTargetDeviceSpecInterface spec) {
  MLIRContext *ctx = op->getContext();
#ifndef __LLVM_MAJOR_VERSION_22_COMPATIBLE__
  SmallVector<DeviceIDTargetDeviceSpecPair> entries;
  entries.push_back({StringAttr::get(ctx, kNPUStr), spec});
#else
  SmallVector<DataLayoutEntryInterface> entries;
  entries.push_back(
      DataLayoutEntryAttr::get(ctx, StringAttr::get(ctx, kNPUStr), spec));
#endif
  op->setAttr(TargetSystemSpecAttr::name,
              TargetSystemSpecAttr::get(ctx, entries));
}

int64_t getIntegerSpecValue(DataLayoutEntryInterface entry) {
  return cast<IntegerAttr>(entry.getValue()).getValue().getSExtValue();
}

uint32_t getBankGroupCount(ModuleOp op) {
  constexpr uint32_t kDefaultUbBankGroupCount = 16;
  auto maybeSpecInterface = getNPUTargetSpec(op);
  if (maybeSpecInterface.has_value()) {
    DataLayoutEntryInterface entry =
        maybeSpecInterface.value().getSpecForIdentifierEnum(
            DeviceSpec::UB_BANK_GROUP_COUNT);
    if (entry) {
      if (auto intAttr = dyn_cast<IntegerAttr>(entry.getValue()))
        return static_cast<uint32_t>(intAttr.getInt());
    }
  }
  // Fall back to the generated target spec table for IR that has no device
  // spec attached yet (e.g. standalone opt invocations).
  if (auto target = getTargetDevice(op); target.has_value()) {
    if (auto spec = lookupTargetSpec(*target); spec.has_value())
      return static_cast<uint32_t>(spec.value()->UbBankGroupCount);
  }
  return kDefaultUbBankGroupCount;
}

std::optional<llvm::VersionTuple> getHIVMCVersion(ModuleOp op) {
  if (auto versionAttr =
          op->getAttrOfType<HIVMCVersionAttr>(HIVMCVersionAttr::name))
    return versionAttr.getParsedVersion();
  return std::nullopt;
}

std::optional<TargetDevice> getTargetDevice(ModuleOp op) {
  if (auto targetAttr = op->getAttrOfType<TargetAttr>(TargetAttr::name))
    return symbolizeTargetDeviceEnum(targetAttr.getTarget());
  return std::nullopt;
}

ModuleOp getEnclosingTargetModule(Operation *op) {
  auto module = dyn_cast<ModuleOp>(op);
  if (!module)
    module = op->getParentOfType<ModuleOp>();
  for (; module; module = module->getParentOfType<ModuleOp>())
    if (hasTargetAttr(module))
      return module;
  return {};
}

std::optional<bishengir::npu::NPUArchitectureKind>
getEnclosingArchitecture(Operation *op) {
  if (auto module = getEnclosingTargetModule(op))
    if (auto device = getTargetDevice(module))
      return getArchitecture(*device);
  return std::nullopt;
}

bool supportsSIMT(Operation *op) {
  auto arch = getEnclosingArchitecture(op);
  return arch && bishengir::npu::getSIMTSupport(*arch) ==
                     bishengir::npu::SIMTSupport::kSupported;
}

std::optional<std::pair<int32_t, int32_t>>
getDefaultCoreRatio(TargetDevice targetDevice) {
  auto maybeSpec = lookupTargetSpec(targetDevice);
  if (!maybeSpec.has_value())
    return std::nullopt;

  int32_t cube = maybeSpec.value()->CubeCoreCount;
  int32_t vector = maybeSpec.value()->VectorCoreCount;
  if (cube <= 0 || vector <= 0)
    return std::nullopt;

  int32_t gcd = std::gcd(cube, vector);
  return std::make_pair(cube / gcd, vector / gcd);
}

// use unordered_set to speedup because this func is frequently called
bool isAscend910_95(TargetDevice targetDevice) {
  static const std::unordered_set<TargetDevice> ascend910_95Devices = {
      // Ascend950 generic
      TargetDevice::Ascend950,
      // Ascend910_95 series
      TargetDevice::Ascend910_950z, TargetDevice::Ascend910_9579,
      TargetDevice::Ascend910_957b, TargetDevice::Ascend910_957d,
      TargetDevice::Ascend910_9581, TargetDevice::Ascend910_9589,
      TargetDevice::Ascend910_958a, TargetDevice::Ascend910_958b,
      TargetDevice::Ascend910_9599,
      // Ascend950PR series
      TargetDevice::Ascend950PR_950z, TargetDevice::Ascend950PR_9579,
      TargetDevice::Ascend950PR_9579x, TargetDevice::Ascend950PR_957a,
      TargetDevice::Ascend950PR_957b, TargetDevice::Ascend950PR_957c,
      TargetDevice::Ascend950PR_957d, TargetDevice::Ascend950PR_9589,
      TargetDevice::Ascend950PR_958a, TargetDevice::Ascend950PR_958b,
      TargetDevice::Ascend950PR_958c, TargetDevice::Ascend950PR_958d,
      TargetDevice::Ascend950PR_9599, TargetDevice::Ascend950PR_959a,
      TargetDevice::Ascend950PR_959b, TargetDevice::Ascend950PR_957bx,
      TargetDevice::Ascend950PR_958bx,
      // Ascend950DT series
      TargetDevice::Ascend950DT_950x, TargetDevice::Ascend950DT_950y,
      TargetDevice::Ascend950DT_9571, TargetDevice::Ascend950DT_9572,
      TargetDevice::Ascend950DT_9573, TargetDevice::Ascend950DT_9574,
      TargetDevice::Ascend950DT_9575, TargetDevice::Ascend950DT_9576,
      TargetDevice::Ascend950DT_9577, TargetDevice::Ascend950DT_9578,
      TargetDevice::Ascend950DT_9581, TargetDevice::Ascend950DT_9581x,
      TargetDevice::Ascend950DT_9582, TargetDevice::Ascend950DT_9582x,
      TargetDevice::Ascend950DT_9583, TargetDevice::Ascend950DT_9584,
      TargetDevice::Ascend950DT_9585, TargetDevice::Ascend950DT_9586,
      TargetDevice::Ascend950DT_9587, TargetDevice::Ascend950DT_9588,
      TargetDevice::Ascend950DT_9591, TargetDevice::Ascend950DT_9592,
      TargetDevice::Ascend950DT_9595, TargetDevice::Ascend950DT_9596,
      TargetDevice::Ascend950DT_95A1, TargetDevice::Ascend950DT_95A2,
      TargetDevice::Ascend950DT_9572x};

  return ascend910_95Devices.find(targetDevice) != ascend910_95Devices.end();
}

bool isAscend910_95(ModuleOp op) {
  auto maybeTargetDevice = getTargetDevice(op);
  if (!maybeTargetDevice.has_value())
    // Default is 910B. To ensure compatibility, return false
    // if no target device exists in the IR.
    return false;
  auto targetDevice = maybeTargetDevice.value();
  return isAscend910_95(targetDevice);
}

void setTargetDevice(ModuleOp op, TargetDevice targetDevice) {
  MLIRContext *ctx = op->getContext();
  op->setAttr(
      TargetAttr::name,
      TargetAttr::get(
          ctx, StringAttr::get(ctx, stringifyTargetDeviceEnum(targetDevice))));
}

// TODO: we should use td to check the arch automatically
bool isAscend910B(TargetDevice targetDevice) {
  return targetDevice == TargetDevice::Ascend910B1 ||
         targetDevice == TargetDevice::Ascend910B2 ||
         targetDevice == TargetDevice::Ascend910B3 ||
         targetDevice == TargetDevice::Ascend910B4 ||
         targetDevice == TargetDevice::Ascend910B4_1 ||
         targetDevice == TargetDevice::Ascend910B2C;
}

bool isAscend910_93(TargetDevice targetDevice) {
  return targetDevice == TargetDevice::Ascend910_9362 ||
         targetDevice == TargetDevice::Ascend910_9363 ||
         targetDevice == TargetDevice::Ascend910_9372 ||
         targetDevice == TargetDevice::Ascend910_9381 ||
         targetDevice == TargetDevice::Ascend910_9382 ||
         targetDevice == TargetDevice::Ascend910_9391 ||
         targetDevice == TargetDevice::Ascend910_9392;
}

bool isMemBasedArch(TargetDevice targetDevice) {
  // TargetDevice enumerators are contiguous; preserve the legacy false result
  // for Unknown and out-of-range values before calling the strict identity API.
  if (static_cast<unsigned>(targetDevice) >= targetDevices.size())
    return false;
  return bishengir::npu::getExecutionModel(getArchitecture(targetDevice)) ==
         bishengir::npu::ExecutionModel::kMemBased;
}

bool isAscend310B(TargetDevice targetDevice) {
  return targetDevice == TargetDevice::Ascend310B1 ||
         targetDevice == TargetDevice::Ascend310B2 ||
         targetDevice == TargetDevice::Ascend310B3 ||
         targetDevice == TargetDevice::Ascend310B4;
}

// use unordered_set to speedup because this func is frequently called
bool isAscend950(TargetDevice targetDevice) {
  static const std::unordered_set<TargetDevice> ascend950Devices = {
      TargetDevice::Ascend950,         TargetDevice::Ascend910_950z,
      TargetDevice::Ascend910_9579,    TargetDevice::Ascend910_957b,
      TargetDevice::Ascend910_957d,    TargetDevice::Ascend910_9581,
      TargetDevice::Ascend910_9589,    TargetDevice::Ascend910_958a,
      TargetDevice::Ascend910_958b,    TargetDevice::Ascend910_9599,
      TargetDevice::Ascend950PR_950z,  TargetDevice::Ascend950PR_9579,
      TargetDevice::Ascend950PR_9579x, TargetDevice::Ascend950PR_957a,
      TargetDevice::Ascend950PR_957b,  TargetDevice::Ascend950PR_957c,
      TargetDevice::Ascend950PR_957d,  TargetDevice::Ascend950PR_9589,
      TargetDevice::Ascend950PR_958a,  TargetDevice::Ascend950PR_958b,
      TargetDevice::Ascend950PR_958c,  TargetDevice::Ascend950PR_958d,
      TargetDevice::Ascend950PR_9599,  TargetDevice::Ascend950PR_959a,
      TargetDevice::Ascend950PR_959b,  TargetDevice::Ascend950PR_957bx,
      TargetDevice::Ascend950PR_958bx, TargetDevice::Ascend950DT_950x,
      TargetDevice::Ascend950DT_950y,  TargetDevice::Ascend950DT_9571,
      TargetDevice::Ascend950DT_9572,  TargetDevice::Ascend950DT_9573,
      TargetDevice::Ascend950DT_9574,  TargetDevice::Ascend950DT_9575,
      TargetDevice::Ascend950DT_9576,  TargetDevice::Ascend950DT_9577,
      TargetDevice::Ascend950DT_9578,  TargetDevice::Ascend950DT_9581,
      TargetDevice::Ascend950DT_9581x, TargetDevice::Ascend950DT_9582,
      TargetDevice::Ascend950DT_9582x, TargetDevice::Ascend950DT_9583,
      TargetDevice::Ascend950DT_9584,  TargetDevice::Ascend950DT_9585,
      TargetDevice::Ascend950DT_9586,  TargetDevice::Ascend950DT_9587,
      TargetDevice::Ascend950DT_9588,  TargetDevice::Ascend950DT_9591,
      TargetDevice::Ascend950DT_9592,  TargetDevice::Ascend950DT_9595,
      TargetDevice::Ascend950DT_9596,  TargetDevice::Ascend950DT_95A1,
      TargetDevice::Ascend950DT_95A2,  TargetDevice::Ascend950DT_9572x};

  return ascend950Devices.find(targetDevice) != ascend950Devices.end();
}

bool isAscend950(llvm::StringRef targetDevice) {
  return isAscend950(symbolizeTargetDeviceEnum(targetDevice));
}

bool isAscend960(TargetDevice targetDevice) {
  static const std::unordered_set<TargetDevice> ascend960Devices = {
      TargetDevice::Ascend960,         TargetDevice::Ascend960DT_969B5,
      TargetDevice::Ascend960DT_969B6, TargetDevice::Ascend960DT_968B7,
      TargetDevice::Ascend960DT_966B7, TargetDevice::Ascend960DT_966B8,
      TargetDevice::Ascend960DT_961BY, TargetDevice::Ascend960DT_961BZ,
      TargetDevice::Ascend960PR_969A1, TargetDevice::Ascend960PR_964A1,
      TargetDevice::Ascend960PR_936A1};

  return ascend960Devices.find(targetDevice) != ascend960Devices.end();
}

bool isAscend960(llvm::StringRef targetDevice) {
  return isAscend960(symbolizeTargetDeviceEnum(targetDevice));
}

bool isRegBasedArch(TargetDevice targetDevice) {
  if (static_cast<unsigned>(targetDevice) >= targetDevices.size())
    return false;
  return bishengir::npu::getExecutionModel(getArchitecture(targetDevice)) ==
         bishengir::npu::ExecutionModel::kRegBased;
}

bool isRegBasedArch(llvm::StringRef targetDevice) {
  return isRegBasedArch(symbolizeTargetDeviceEnum(targetDevice));
}

bool supportsRegBaseVectorLowering(TargetDevice targetDevice) {
  if (static_cast<unsigned>(targetDevice) >= targetDevices.size())
    return false;
  auto arch = getArchitecture(targetDevice);
  return arch == bishengir::npu::NPUArchitectureKind::kDavC310 ||
         arch == bishengir::npu::NPUArchitectureKind::kDav920R1;
}

bool supportsRegBaseVectorLowering(ModuleOp op) {
  if (!op)
    return false;
  auto targetDevice = getTargetDevice(op);
  return targetDevice && supportsRegBaseVectorLowering(*targetDevice);
}

bool supportsDmaL2CacheControl(ModuleOp op) {
  if (!op)
    return false;
  auto device = getTargetDevice(op);
  if (!device)
    return false;
  return bishengir::npu::getDmaL2CacheControl(getArchitecture(*device)) ==
         bishengir::npu::DmaL2CacheControl::kSupported;
}

bool isFFTSSupportedArch(TargetDevice targetDevice) {
  return isAscend910B(targetDevice) || isAscend910_93(targetDevice) ||
         isAscend950(targetDevice) || isAscend960(targetDevice);
}

bool isAscend910B(ModuleOp op) {
  auto maybeTargetDevice = getTargetDevice(op);
  if (!maybeTargetDevice.has_value())
    // Default is 910B. To ensure compatibility, return true
    // if no target device exists in the IR.
    return true;
  return isAscend910B(maybeTargetDevice.value());
}

bool isAscend910_93(ModuleOp op) {
  auto maybeTargetDevice = getTargetDevice(op);
  if (!maybeTargetDevice.has_value())
    // Default is 910B. To ensure compatibility, return false
    // if no target device exists in the IR.
    return false;
  return isAscend910_93(maybeTargetDevice.value());
}

bool isMemBasedArch(ModuleOp op) {
  auto maybeTargetDevice = getTargetDevice(op);
  if (!maybeTargetDevice.has_value())
    // Default is 910B. To ensure compatibility, return true
    // if no target device exists in the IR.
    return true;
  return isMemBasedArch(maybeTargetDevice.value());
}

bool isAscend310B(ModuleOp op) {
  auto maybeTargetDevice = getTargetDevice(op);
  if (!maybeTargetDevice.has_value())
    // Default is 910B. To ensure compatibility, return false
    // if no target device exists in the IR.
    return false;
  return isAscend310B(maybeTargetDevice.value());
}

bool isAscend950(ModuleOp op) {
  auto maybeTargetDevice = getTargetDevice(op);
  if (!maybeTargetDevice.has_value())
    // Default is 910B. To ensure compatibility, return false
    // if no target device exists in the IR.
    return false;
  return isAscend950(maybeTargetDevice.value());
}

bool isAscend960(ModuleOp op) {
  auto maybeTargetDevice = getTargetDevice(op);
  if (!maybeTargetDevice.has_value())
    // Default is 910B. To ensure compatibility, return false
    // if no target device exists in the IR.
    return false;
  return isAscend960(maybeTargetDevice.value());
}

bool isRegBasedArch(ModuleOp op) {
  auto maybeTargetDevice = getTargetDevice(op);
  if (!maybeTargetDevice.has_value())
    // Default is 910B. To ensure compatibility, return false
    // if no target device exists in the IR.
    return false;
  return isRegBasedArch(maybeTargetDevice.value());
}
} // namespace utils

static ModuleOp getDeviceModule(ModuleOp op) {
  ModuleOp module = op.clone();
  LLVM_DEBUG(llvm::dbgs() << "Processing to get device " << op << "\n";);
  module->walk([&](HACCFunction func) {
    if (func.isHost())
      func->erase();
  });
  return module;
}

static void
resetDeclFuncLoc(LLVM::LLVMFuncOp /* don't need reference */ llvmFunc) {
  /// In LLVM IR, there are two types of debug information (!dbg):
  /// (1) distinct, (2) uniqued.
  /// According to llvm/lib/IR/Verifier.cpp:Verifier::visitFunction,
  /// "function declaration may only have a unique !dbg attachment".
  /// We need to set this in addition to making the function's body as
  /// empty.
  if (auto originalLoc =
          llvm::dyn_cast_if_present<FusedLoc>(llvmFunc.getLoc())) {

    // This check and dyn_cast were added after merging hivmc binary into
    // bishengir-compile binary Before the merge hivmc would be called from a
    // separate file (e.g. loc("/path/test/tmp/module.hivm.opt.mlir":2:3)) After
    // the merge the location is already FUSED (e.g.
    // loc(fused["y"("/path/softcap_npu.py":104:27),
    // "/path/softcap_npu.py":83:0])) So it can't be directly casted via
    // llvm::cast, and we need to use dyn_cast to exclude exceptions. If the
    // merge will become stable, this function can be moved to exclude redundant
    // dyn_cast (the location is already fused) this can increase compile-time
    // perf a bit.
    auto originalAttr = llvm::dyn_cast_if_present<LLVM::DISubprogramAttr>(
        originalLoc.getMetadata());
    if (!originalAttr)
      return;
#if defined(__LLVM_MAJOR_VERSION_20_COMPATIBLE__) ||                           \
    defined(__LLVM_MAJOR_VERSION_22_COMPATIBLE__)
    auto newAttr = LLVM::DISubprogramAttr::get(
        llvmFunc->getContext(), DistinctAttr(), LLVM::DICompileUnitAttr(),
        originalAttr.getScope(), originalAttr.getName(),
        originalAttr.getLinkageName(), originalAttr.getFile(), unsigned(),
        unsigned(), LLVM::DISubprogramFlags::Optimized, originalAttr.getType(),
        {}, {});
#else
    auto newAttr = LLVM::DISubprogramAttr::get(
        llvmFunc->getContext(), DistinctAttr(), LLVM::DICompileUnitAttr(),
        originalAttr.getScope(), originalAttr.getName(),
        originalAttr.getLinkageName(), originalAttr.getFile(), unsigned(),
        unsigned(), LLVM::DISubprogramFlags::Optimized, originalAttr.getType());
#endif
    auto newLoc = FusedLoc::get(originalLoc.getLocations(), newAttr,
                                llvmFunc->getContext());
    llvmFunc->setLoc(newLoc);
  }
}

static ModuleOp getHostModule(ModuleOp op) {
  ModuleOp module = op.clone();

  LLVM_DEBUG(llvm::dbgs() << "Processing to get host module " << op << "\n";);
  module->walk([&](HACCFunction func) {
    if (!func->hasAttr(HACCFuncTypeAttr::name) || func.isDevice()) {
      Region emptyRegion;
      if (auto llvmFunc = utils::dynCastFunc<LLVM::LLVMFuncOp>(func)) {
        llvmFunc.getBody().takeBody(emptyRegion);
        llvmFunc.setLinkage(LLVM::Linkage::External);
        resetDeclFuncLoc(llvmFunc);
      } else if (auto funcOp = utils::dynCastFunc<func::FuncOp>(func)) {
        funcOp.getBody().takeBody(emptyRegion);
        funcOp.setVisibility(mlir::SymbolTable::Visibility::Private);
      }
    }
  });
  return module;
}

bool existHost(Operation *module) {
  bool ret = false;
  module->walk([&](HACCFunction op) { ret |= op.isHost(); });
  return ret;
}

static bool isCallLike(Operation *op) {
  return isa<LLVM::CallOp>(op) || isa<func::CallOp>(op);
}

bool existEntryHost(Operation *module) {
  bool ret = false;
  module->walk([&](HACCFunction func) {
    bool isCallingKernelHost = false;
    func->walk([&](Operation *callOp) {
      if (!isCallLike(callOp))
        return WalkResult::advance();

      LLVM_DEBUG(llvm::dbgs() << "Found call like OP " << *callOp << "\n";);
      if (auto callOpInf = dyn_cast<CallOpInterface>(callOp)) {
        CallInterfaceCallable callee = callOpInf.getCallableForCallee();

        LLVM_DEBUG(llvm::dbgs() << "got callee name "
                                << llvm::cast<SymbolRefAttr>(callee) << "\n";);
        auto calleeOp =
            dyn_cast<HACCFunction>(SymbolTable::lookupNearestSymbolFrom(
                func, llvm::cast<SymbolRefAttr>(callee)));

        LLVM_DEBUG(llvm::dbgs() << "got callee " << *calleeOp << "\n";);
        if (calleeOp.isDevice()) {
          isCallingKernelHost |= true;
          return WalkResult::interrupt();
        }
      }
      return WalkResult::advance();
    });
    isCallingKernelHost &= func.isHost();
    LLVM_DEBUG(llvm::dbgs() << *func << " " << isCallingKernelHost << "\n";);
    ret |= isCallingKernelHost;
    return WalkResult::advance();
  });
  return ret;
}

std::pair<ModuleOp, ModuleOp> separateHostDeviceModule(ModuleOp op) {
  return {getHostModule(op), getDeviceModule(op)};
}

ModuleOp filterFuncsInModule(ModuleOp &op,
                             std::function<bool(Operation *op)> shouldInclude) {
  ModuleOp module = op.clone();
  LLVM_DEBUG(llvm::dbgs() << "Processing to filter module " << op << "\n";);
  module->walk([&](HACCFunction func) {
    if (!shouldInclude(func.getOperation())) {
      func->erase();
    }
  });
  return module;
}

bool isMixEntry(Operation *func) {
  if (!func)
    return false;
  return func->hasAttr(
      hacc::stringifyEnum(hacc::HACCToLLVMIRTranslateAttr::MIX_ENTRY));
}

bool notExportedAsDag(Operation *op) {
  return !op->hasAttr(hacc::ExportAsDAGAttr::name);
}

NamedAttribute createHACCKernelArgAttr(MLIRContext *ctx,
                                       KernelArgType argType) {
  return NamedAttribute(StringAttr::get(ctx, hacc::KernelArgTypeAttr::name),
                        hacc::KernelArgTypeAttr::get(ctx, argType));
}

std::optional<unsigned> getHACCOuputIdx(func::FuncOp func, unsigned argIdx) {
  auto dictAttr = func.getArgAttrDict(argIdx);
  if (!dictAttr)
    return std::nullopt;

  Attribute attr = dictAttr.get(hacc::OutputIdxAttr::name);
  auto outputIdxAttr = dyn_cast_or_null<hacc::OutputIdxAttr>(attr);
  if (!outputIdxAttr)
    return std::nullopt;

  return outputIdxAttr.getArgIdx();
}

std::optional<unsigned> getHACCInputIdx(func::FuncOp func, unsigned argIdx) {
  auto dictAttr = func.getArgAttrDict(argIdx);
  if (!dictAttr)
    return std::nullopt;

  Attribute attr = dictAttr.get(hacc::InputIdxAttr::name);
  auto inputIndexAttr = dyn_cast_or_null<hacc::InputIdxAttr>(attr);
  if (!inputIndexAttr)
    return std::nullopt;

  return inputIndexAttr.getArgIdx();
}

std::string constructHostFunctionName(const std::string &kernelName,
                                      HostFuncType type) {
  return llvm::formatv("{0}_{1}", kernelName, stringifyHostFuncType(type));
}

size_t countDeviceArgSizeInByte(ModuleOp modOp) {
  size_t maxArgSizeInBytes = 0;
  modOp.walk([&](LLVM::LLVMFuncOp funcOp) {
    if (utils::isHost(funcOp))
      return WalkResult::advance();
    size_t curFuncArgSizeInBits = 0;
    for (auto argTypes : funcOp.getArgumentTypes()) {
      if (isa<LLVM::LLVMPointerType>(argTypes)) {
        LLVMTypeConverter llvmTypeConverter(funcOp->getContext());
        curFuncArgSizeInBits += llvmTypeConverter.getPointerBitwidth();
      } else {
        curFuncArgSizeInBits +=
            getElementTypeOrSelf(argTypes).getIntOrFloatBitWidth();
      }
    }
    size_t curFuncArgSizeInBytes = curFuncArgSizeInBits / utils::kBitsInByte;
    if (curFuncArgSizeInBytes > maxArgSizeInBytes) {
      maxArgSizeInBytes = curFuncArgSizeInBytes;
    }
    return WalkResult::advance();
  });
  return maxArgSizeInBytes;
}

static bool isCombinerLikeRegion(Region &reg, unsigned expectedNumArgs = 2) {
  if (!reg.hasOneBlock()) {
    return false;
  }
  auto &block = reg.front();
  if (block.getNumArguments() != expectedNumArgs) {
    return false;
  }
  auto yield = dyn_cast<linalg::YieldOp>(block.getTerminator());
  return yield && yield.getNumOperands() == 1;
}

static bool verifyReduceSupportedParams(linalg::ReduceOp op) {
  if (op.hasIndexSemantics()) {
    return false;
  }
  return isCombinerLikeRegion(op.getRegion());
}

static std::optional<std::pair<RankedTensorType, RankedTensorType>>
getAndVerifyReduceInputs(linalg::ReduceOp op) {
  if (op.getNumDpsInits() != 1 || op.getNumDpsInputs() != 1) {
    return {};
  }

  Value input = op.getDpsInputOperand(0)->get();
  Value outInit = op.getDpsInitOperand(0)->get();

  auto inputType = dyn_cast<RankedTensorType>(input.getType());
  auto outputType = dyn_cast<RankedTensorType>(outInit.getType());
  if (!inputType || !outputType) {
    return {};
  }

  return std::pair{inputType, outputType};
}

static std::optional<SmallVector<int64_t, 2>>
verifyReduceGeometryAndGetReduceDims(linalg::ReduceOp op) {
  auto reduceInputs = getAndVerifyReduceInputs(op);
  if (!reduceInputs) {
    return {};
  }
  auto [inputType, outputType] = *reduceInputs;

  auto inputRank = inputType.getRank();
  if (inputRank < 1) {
    return {};
  }

  auto outRank = outputType.getRank();
  if (outRank >= inputRank || outRank < 0) {
    return {};
  }

  auto maps = op.getIndexingMapsArray();
  if (maps.size() != 2) {
    return {};
  }

  auto inMap = maps[0];
  if (!inMap.isIdentity()) {
    return {};
  }
  if (inMap.getNumDims() != inputRank) {
    return {};
  }

  auto outMap = maps[1];
  if (outMap.getNumDims() != inputRank) {
    return {};
  }
  if (outMap.getNumResults() != outRank) {
    return {};
  }

  auto iters = op.getIteratorTypesArray();
  SmallVector<int64_t, 2> reduceDims;
  for (auto [i, iterType] : llvm::enumerate(op.getIteratorTypesArray())) {
    if (iterType == ::mlir::utils::IteratorType::reduction) {
      reduceDims.push_back(i);
    } else {
      if (iterType != ::mlir::utils::IteratorType::parallel) {
        return {};
      }
    }
  }

  if (inputRank - (int)reduceDims.size() != outRank) {
    return {};
  }
  return reduceDims;
}

bool isSkippable(linalg::ReduceOp op) {
  return op.getNumDpsInits() != 1 || op.getNumDpsInputs() != 1 ||
         isCombinerLikeRegion(op.getRegion(), 4); // reduce with index
}

bool isLegalToAutoVectorizeReduce(linalg::ReduceOp op) {
  assert(isLegalReduceOp(op));
  auto isComplexSingleOp = [](Operation *op) {
    return op->getDialect()->getNamespace() ==
           scf::SCFDialect::getDialectNamespace();
  };
  auto getSingleReduceOp =
      [&isComplexSingleOp](linalg::ReduceOp op) -> std::optional<Operation *> {
    auto &region = op.getRegion();
    assert(isCombinerLikeRegion(region));

    auto &ops = region.front().getOperations();
    if (ops.size() > 2 && !isComplexSingleOp(&ops.front())) {
      return {};
    }
    return &ops.front();
  };

  auto reduceOp = getSingleReduceOp(op);
  if (!reduceOp) {
    return false;
  }

  if (isa<arith::AndIOp, arith::OrIOp>(*reduceOp)) {
    // reduce i1 andi/ori will be normalized to i16 min/max in
    // hfusion-normalize-ops, so it's legal to vectorize
    auto elemType = (*reduceOp)->getOperand(0).getType();
    return elemType.isInteger(1);
  }

  return isa<linalg::YieldOp, arith::AddFOp, arith::AddIOp, arith::MaximumFOp,
             arith::MaxNumFOp, arith::MinimumFOp, arith::MinNumFOp,
             arith::MinSIOp, arith::MinUIOp, arith::MaxSIOp, arith::MaxUIOp,
             arith::XOrIOp>(*reduceOp);
}

bool isLegalReduceOp(linalg::ReduceOp op) {
  return verifyReduceGeometryAndGetReduceDims(op) &&
         verifyReduceSupportedParams(op);
}

} // namespace hacc
} // namespace mlir
