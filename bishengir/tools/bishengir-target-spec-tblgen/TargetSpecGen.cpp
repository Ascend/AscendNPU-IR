//===- TargetSpecGen.cpp - Target Device Spec generator -------------------===//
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
// TargetSpecGen generates target device specifications.
//
//===----------------------------------------------------------------------===//

#include "NPUArchitectureGen.h"
#include "mlir/TableGen/GenInfo.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/Support/FormatVariadic.h"
#include "llvm/Support/raw_ostream.h"
#include "llvm/TableGen/Error.h"
#include "llvm/TableGen/Record.h"
#include "llvm/TableGen/TableGenBackend.h"

using namespace llvm;

namespace {

constexpr StringLiteral kName = "Name";
constexpr StringLiteral kArch = "Arch";

static const char *const startOfHeaderGuard = R"(
#ifndef BISHENGIR_TARGET_SPEC_H
#define BISHENGIR_TARGET_SPEC_H
)";

static const char *const endOfHeaderGuard = R"(
#endif // BISHENGIR_TARGET_SPEC_H
)";

static const char *const startOfNameSpace = R"(
namespace mlir {
namespace hacc {
)";

static const char *const endOfNameSpace = R"(
} // namespace hacc
} // namespace mlir
)";

static const char *const wrapAttrDefs = R"(
template<typename T>
Attribute wrap(T rawVal, OpBuilder& builder) {
  llvm::report_fatal_error("Unimplemented");
}

template<>
Attribute wrap(int rawVal, OpBuilder& builder) {
  return builder.getI32IntegerAttr(rawVal);
}

template<>
Attribute wrap(std::string rawVal, OpBuilder& builder) {
  return builder.getStringAttr(rawVal);
}
)";

static const char *const getTargetSpecDef = R"(
inline std::optional<const TargetSpec *> getTargetSpec(TargetDevice target) {
  for (const auto &spec : specs) {
    if (spec.device == target) return &spec;
  }
  return std::nullopt;
}
)";

static const char *const getSpecEntryDecls = R"(
  Attribute getSpecEntry(DeviceSpec spec, OpBuilder& builder) const;
)";

static const char *const symbolizeEnumDeclStr = R"(
{0} symbolize{0}Enum(::llvm::StringRef);
)";

static const char *const stringifyEnumDeclStr = R"(
::llvm::StringRef stringify{0}Enum({0});
)";

static const char *const getArchitectureDeclStr = R"(
/// Return kUnknown for TargetDevice::Unknown.
::bishengir::npu::NPUArchitectureKind getArchitecture({0} dev);
)";
} // namespace

//===----------------------------------------------------------------------===//
// Target Specification Declaration
//===----------------------------------------------------------------------===//

/// Get the \c RecordVal from the input record.
///
/// For example, given the record:
/// ```tablegen
/// def Ascend910B1Spec {   // TargetSpec Ascend910bBaseSpec
///  string Name = "Ascend910B1";
///  int AiCoreCount = 24;
/// }
/// ```
/// Will return:
///  {string Name = "Ascend910B1";},
///  {int AiCoreCount = 24;},
static SmallVector<RecordVal>
getSpecSuperClassEntries(const Record *derivedClassRecord) {
#if defined(__LLVM_MAJOR_VERSION_22_COMPATIBLE__)
  // LLVM 22: return ArrayRef<std::pair<const Record *, SMRange>>
  auto superClasses = derivedClassRecord->getDirectSuperClasses();
  const Record *superClass = superClasses.front().first;
#elif defined(__LLVM_MAJOR_VERSION_21_COMPATIBLE__) ||                         \
    defined(__LLVM_MAJOR_VERSION_20_COMPATIBLE__)
  // LLVM 20/21: input SmallVector<const Record *>
  SmallVector<const Record *> superClasses;
  derivedClassRecord->getDirectSuperClasses(superClasses);
  const Record *superClass = superClasses.front();
#else
  // LLVM 19: input SmallVector<Record *>
  SmallVector<Record *> superClasses;
  derivedClassRecord->getDirectSuperClasses(superClasses);
  const Record *superClass = superClasses.front();
#endif
  return llvm::to_vector(superClass->getValues());
}

/// Arch is optional in a generic TargetSpec schema, but when declared it must
/// name a concrete NPUArchitecture on every device. Validate both backends so
/// an incomplete mapping fails when building the compiler, not at first use.
template <typename RecordRange>
static bool validateTargetSpecs(const RecordRange &specs) {
  bool hadError = false;
  for (const Record *spec : specs) {
    const RecordVal *architecture = spec->getValue(kArch);
    if (!architecture)
      continue;
    if (isa<UnsetInit>(architecture->getValue())) {
      PrintError(spec->getLoc(), Twine("TargetSpec '") + spec->getName() +
                                     "' must define required field 'Arch'");
      hadError = true;
      continue;
    }
    const auto *reference = dyn_cast<DefInit>(architecture->getValue());
    if (!reference || !reference->getDef()->isSubClassOf("NPUArchitecture")) {
      PrintError(spec->getLoc(),
                 Twine("TargetSpec '") + spec->getName() +
                     "' field 'Arch' must reference an NPUArchitecture");
      hadError = true;
    }
  }
  return hadError;
}

/// Main entry to emit target spec decls.
static bool emitTargetSpecDecls(const llvm::RecordKeeper &records,
                                llvm::raw_ostream &OS) {
  auto specs = records.getAllDerivedDefinitions("TargetSpec");
  llvm::emitSourceFileHeader("Target Spec Declarations", OS, records);
  if (specs.empty())
    return false;
  if (validateTargetSpecs(specs))
    return true;

  auto superClassEntry = getSpecSuperClassEntries(specs.front());
  bool hasArchitecture =
      llvm::any_of(superClassEntry,
                   [](const RecordVal &val) { return val.getName() == kArch; });

  // Emit start of namespace and header guard.
  OS << startOfHeaderGuard;
  if (hasArchitecture)
    OS << "#include \"bishengir/Target/NPU/NPUArchitecture.h\"\n";
  // Required by some var decls
  OS << "#include <string>\n";
  OS << "#include <array>\n";
  OS << startOfNameSpace;

  // Generate TargetDevice enum class.
  OS << "enum class TargetDevice {\n";
  for (auto *spec : specs) {
    OS << "  " << spec->getValueAsString(kName) << ",\n";
  }
  OS << "  Unknown\n";
  OS << "};\n\n";

  OS << formatv("constexpr std::array<TargetDevice, {0}> targetDevices = {{\n",
                specs.size());
  {
    auto it = specs.begin();
    OS << "  TargetDevice::" << (*it)->getValueAsString(kName);
    for (++it; it != specs.end(); ++it) {
      OS << ",\n  TargetDevice::" << (*it)->getValueAsString(kName);
    }
  }
  OS << "\n};\n\n";

  // Generate a function declaration to convert string to TargetDevice type.
  OS << formatv(symbolizeEnumDeclStr, "TargetDevice");
  OS << "\n";

  // Generate a function declaration to convert TargetDevice enum to string.
  OS << formatv(stringifyEnumDeclStr, "TargetDevice");
  OS << "\n";

  if (hasArchitecture) {
    OS << formatv(getArchitectureDeclStr, "TargetDevice");
    OS << "\n";
  }

  // Generate TargetSpec struct declaration.
  OS << "struct TargetSpec {\n";
  OS << "  "
     << "TargetDevice device;\n";
  for (const RecordVal &specRecord : superClassEntry) {
    auto name = specRecord.getName();
    auto printType = specRecord.getPrintType();
    if (name == kName)
      continue;
    if (specRecord.isTemplateArg())
      continue;
    if (name == kArch) {
      OS << "  ::bishengir::npu::NPUArchitectureKind Arch;\n";
      continue;
    }

    // Here, we directly use the tablegen type as the c++ type. So only
    // `int` and `string` type will be valid for now.
    // TODO: find another way to map basic spec type to c++ type.
    if (!specRecord.isTemplateArg()) {
      auto recordKind = specRecord.getType()->getRecTyKind();
      if (recordKind != RecTy::IntRecTyKind &&
          recordKind != RecTy::StringRecTyKind) {
        PrintError(specRecord.getLoc(),
                   Twine("Unsupported spec type to map to c++ type: ") +
                       printType);
        return true;
      }
      // Add std namespace for convenience
      if (recordKind == RecTy::StringRecTyKind)
        printType = "std::" + printType;
      OS << "  " << printType << " " << name << ";\n";
    }
  }
  OS << "\n";
  // Generate class function declaration.
  OS << "public:";
  OS << getSpecEntryDecls;
  OS << "};\n\n";

  // Emit end of namespace and header guard.
  OS << endOfNameSpace;
  OS << endOfHeaderGuard;
  return false;
}

//===----------------------------------------------------------------------===//
// Target Specification Definitions
//===----------------------------------------------------------------------===//

static std::string emitSpecEntryBodyCase(const std::string &deviceSpecCase,
                                         const std::string &deviceSpecVar) {
  return formatv(R"(
  if (specEntry == DeviceSpec::{0}) {
    return wrap({1}, builder);
  })",
                 deviceSpecCase, deviceSpecVar);
}

/// Emit a function to map \c DeviceSpec entry to MLIR Attribute.
///
/// For example, given the record:
///  {int AiCoreCount = 24;},
///
/// Generate a function like:
/// ```cpp
/// Attribute TargetSpec::getSpecEntry(DeviceSpec specEntry,
///                                     OpBuilder& builder) const {
///   if (specEntry == DeviceSpec::AI_CORE_COUNT) {
///    return wrap(AiCoreCount, builder);
///   }
///   return Attribute();
/// }
/// ```
static void emitGetSpecEntryFnDef(llvm::raw_ostream &OS,
                                  ArrayRef<RecordVal> targetSpecClassRecord) {
  OS << R"(
Attribute TargetSpec::getSpecEntry(DeviceSpec specEntry, OpBuilder& builder) const {
)";

  for (const RecordVal &specRecord : targetSpecClassRecord) {
    // Compiler defaults belong to TargetSpec, not the DeviceSpec IR enum.
    if (specRecord.getName() == kName ||
        specRecord.getName() == "DefaultSimtVFDynamicSize")
      continue;

    if (specRecord.isTemplateArg())
      continue;

    // The `DeviceSpec` enum class is defined in `HACCAttrs.td`, the enum case
    // is defined as snake case.
    // We require the record name defined in the `TargetSpec.td` as a camel
    // case, so we map it to snake case.
    auto recordName = specRecord.getName().str();
    auto recordSpecEnumName = convertToSnakeFromCamelCase(recordName);
    llvm::transform(recordSpecEnumName, recordSpecEnumName.begin(),
                    llvm::toUpper);
    OS << emitSpecEntryBodyCase(recordSpecEnumName, recordName);
  }
  OS << "\n";
  OS << "  return Attribute();";
  OS << "\n}\n\n";
}

/// Emit a function to map string to \c DeviceTarget enum.

#if defined(__LLVM_MAJOR_VERSION_20_COMPATIBLE__) ||                           \
    defined(__LLVM_MAJOR_VERSION_21_COMPATIBLE__)
static void
emitStrToSymFnForDeviceTarget(const std::vector<const Record *> &records,
                              raw_ostream &OS) {
#else
static void emitStrToSymFnForDeviceTarget(const std::vector<Record *> &records,
                                          raw_ostream &OS) {
#endif
  const auto *enumName = "TargetDevice";
  OS << formatv("{0} symbolize{0}Enum(::llvm::StringRef str){{\n", enumName);
  OS << formatv("  return ::llvm::StringSwitch<{0}>(str)\n", enumName);
  for (auto [idx, record] : llvm::enumerate(records)) {
    auto deviceName = record->getValueAsString(kName);

    OS << formatv("      .Case(\"{1}\", {0}::{2})\n", enumName, deviceName,
                  deviceName);
  }
  OS << "      .Default(TargetDevice::Unknown);\n";
  OS << "}\n\n";
}

/// Emit a function to map \c DeviceTarget enum to string.
#if defined(__LLVM_MAJOR_VERSION_20_COMPATIBLE__) ||                           \
    defined(__LLVM_MAJOR_VERSION_21_COMPATIBLE__)
static void
emitSymToStrFnForDeviceTarget(const std::vector<const Record *> &records,
                              raw_ostream &OS) {
#else
static void emitSymToStrFnForDeviceTarget(const std::vector<Record *> &records,
                                          raw_ostream &OS) {
#endif
  const auto *enumName = "TargetDevice";
  OS << formatv("::llvm::StringRef stringify{0}Enum({0} dev){{\n", enumName);
  OS << "  switch (dev) {\n";
  for (auto [idx, record] : llvm::enumerate(records)) {
    auto deviceName = record->getValueAsString(kName);
    OS << formatv("    case {0}::{1}: return \"{1}\";\n", enumName, deviceName);
  }
  OS << formatv("    case {0}::Unknown: return \"Unknown\";\n", enumName);
  OS << "  }\n";
  OS << formatv("  llvm::report_fatal_error(\"Unknown {0} value\");\n",
                enumName);
  OS << "}\n\n";
}

/// Emit the typed device-to-architecture mapping.
#if defined(__LLVM_MAJOR_VERSION_20_COMPATIBLE__) ||                           \
    defined(__LLVM_MAJOR_VERSION_21_COMPATIBLE__)
static void emitDeviceTargetToArch(const std::vector<const Record *> &records,
                                   raw_ostream &OS) {
#else
static void emitDeviceTargetToArch(const std::vector<Record *> &records,
                                   raw_ostream &OS) {
#endif
  const auto *enumName = "TargetDevice";
  OS << formatv(
      "::bishengir::npu::NPUArchitectureKind getArchitecture({0} dev){{\n",
      enumName);
  OS << "  switch (dev) {\n";
  for (auto [idx, record] : llvm::enumerate(records)) {
    auto deviceName = record->getValueAsString(kName);
    const Record *architecture = record->getValueAsDef(kArch);
    OS << formatv("    case {0}::{1}: return "
                  "::bishengir::npu::NPUArchitectureKind::{2};\n",
                  enumName, deviceName,
                  getNPUArchitectureEnumerator(architecture));
  }
  OS << formatv("    case {0}::Unknown: return "
                "::bishengir::npu::NPUArchitectureKind::kUnknown;\n",
                enumName);
  OS << "  }\n";
  OS << formatv("  llvm::report_fatal_error(\"Unknown {0} value\");\n",
                enumName);
  OS << "}\n\n";
}

/// Main entry to emit target spec defs.
static bool emitTargetSpecDefs(const llvm::RecordKeeper &records,
                               llvm::raw_ostream &OS) {
  auto specs = records.getAllDerivedDefinitions("TargetSpec");
  llvm::emitSourceFileHeader("Target Spec Declarations", OS, records);

  if (specs.empty())
    return false;
  if (validateTargetSpecs(specs))
    return true;

  OS << "#include \"NPUTargetSpec.h.inc\" \n\n";

  // Emit start of namespace.
  OS << startOfNameSpace;

  // Emit static const array to hold all the spec entries
  auto superClassEntry = getSpecSuperClassEntries(specs.front());
  bool hasArchitecture =
      llvm::any_of(superClassEntry,
                   [](const RecordVal &val) { return val.getName() == kArch; });
  OS << "static const TargetSpec specs[] = {\n";
  for (auto *spec : specs) {
    OS << "  {\n";
    for (const RecordVal &specRecord : superClassEntry) {
      if (specRecord.getName() == kName) {
        OS << "    TargetDevice::" << spec->getValueAsString(kName);
        OS << ",\n";
        continue;
      }

      if (specRecord.isTemplateArg())
        continue;

      if (specRecord.getName() == kArch) {
        OS << "    ::bishengir::npu::NPUArchitectureKind::"
           << getNPUArchitectureEnumerator(
                  spec->getValueAsDef(specRecord.getName()))
           << ",\n";
        continue;
      }

      switch (specRecord.getType()->getRecTyKind()) {
      case RecTy::IntRecTyKind:
        OS << "    " << spec->getValueAsInt(specRecord.getName());
        break;
      case RecTy::StringRecTyKind:
        OS << "    \"" << spec->getValueAsString(specRecord.getName()) << "\"";
        break;
      default:
        PrintError(specRecord.getLoc(), Twine("Unsupported spec type: ") +
                                            specRecord.getPrintType());
        return true;
      }
      OS << ",\n";
    }

    OS << "  },\n";
  }
  OS << "};\n\n";

  // Emit a function to get the spec by target.
  OS << getTargetSpecDef;

  // Emit functions to convert spec to attributes.
  OS << wrapAttrDefs;
  if (hasArchitecture) {
    OS << R"(
template<>
Attribute wrap(::bishengir::npu::NPUArchitectureKind rawVal, OpBuilder& builder) {
  return builder.getStringAttr(::bishengir::npu::stringifyNPUArchitecture(rawVal));
}
)";
  }
  emitGetSpecEntryFnDef(OS, superClassEntry);

  // Emit a function to convert string device target to enum.
  emitStrToSymFnForDeviceTarget(specs, OS);

  // Emit a function to convert enum device target to string.
  emitSymToStrFnForDeviceTarget(specs, OS);

  if (hasArchitecture)
    emitDeviceTargetToArch(specs, OS);

  // Emit end of namespace.
  OS << endOfNameSpace;
  return false;
}

// Registers the generator to bishengir-target-spec-tblgen.
static mlir::GenRegistration
    genEnumDecls("gen-target-spec-decls", "Generate target spec declarations",
                 [](const RecordKeeper &records, raw_ostream &os) {
                   return emitTargetSpecDecls(records, os);
                 });

static mlir::GenRegistration
    genEnumDefs("gen-target-spec-defs", "Generate target spec definitions",
                [](const RecordKeeper &records, raw_ostream &os) {
                  return emitTargetSpecDefs(records, os);
                });
