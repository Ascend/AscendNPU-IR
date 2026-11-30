//===- PythonPassesGen.cpp - Python pass API generation ---------*- C++ -*-===//
//
// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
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
// Emits typed pass builders from Passes.td. Each builder returns a textual
// pipeline element for MLIR's PassManager.add, using _format_pass to serialize
// options when needed.
//
//===----------------------------------------------------------------------===//

#include "mlir/TableGen/GenInfo.h"
#include "mlir/TableGen/Pass.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/ADT/StringSet.h"
#include "llvm/Support/CommandLine.h"
#include "llvm/Support/raw_ostream.h"
#include "llvm/TableGen/Error.h"
#include "llvm/TableGen/Record.h"

#include <cctype>
#include <string>
#include <utility>

using namespace llvm;
using namespace mlir::tblgen;

/// Restricts the generated functions to the listed pass arguments.  Empty
/// means "every pass defined in the input file".
static cl::list<std::string>
    passFilter("pass-filter", cl::CommaSeparated,
               cl::desc("Only generate builders for these pass arguments"));

/// Optional prefix stripped from a pass argument before it is turned into a
/// Python function name, e.g. ``hivm-`` turns ``hivm-plan-memory`` into
/// ``plan_memory``.  Empty keeps the full argument.
static cl::opt<std::string> namePrefix(
    "pass-name-prefix", cl::init(""),
    cl::desc("Prefix stripped from pass arguments for function names"));

/// Name inserted into the generated module docstring.
static cl::opt<std::string>
    moduleName("python-module-name", cl::init(""),
               cl::desc("Module name used in the generated docstring"));

namespace {

/// Maps a C++ option type to the matching Python scalar annotation.  Returns
/// an empty string for enums and custom types, which the caller types as
/// ``str`` and MLIR validates at run time.
StringRef scalarPythonType(StringRef cppType) {
  cppType = cppType.trim();
  if (cppType == "bool")
    return "bool";
  if (cppType == "int" || cppType == "unsigned" || cppType == "unsigned int" ||
      cppType == "int64_t" || cppType == "uint64_t" || cppType == "size_t" ||
      cppType == "int32_t" || cppType == "uint32_t" || cppType == "int16_t" ||
      cppType == "uint16_t" || cppType == "int8_t" || cppType == "uint8_t")
    return "int";
  if (cppType == "float" || cppType == "double")
    return "float";
  if (cppType == "std::string" || cppType == "::std::string" ||
      cppType == "StringRef" || cppType == "llvm::StringRef")
    return "str";
  return "";
}

/// Converts a pass or option argument into a Python identifier.
std::string pythonIdentifier(StringRef argument, const Record *record) {
  std::string name = argument.str();
  for (char &c : name)
    if (c == '-')
      c = '_';
  static const StringSet<> keywords = {
      "False",  "None",   "True",    "and",      "as",       "assert", "async",
      "await",  "break",  "class",   "continue", "def",      "del",    "elif",
      "else",   "except", "finally", "for",      "from",     "global", "if",
      "import", "in",     "is",      "lambda",   "nonlocal", "not",    "or",
      "pass",   "raise",  "return",  "try",      "while",    "with",   "yield"};
  if (keywords.contains(name))
    name += "_";
  auto isIdentifierChar = [](char c) { return isAlnum(c) || c == '_'; };
  if (name.empty() || isDigit(name.front()) ||
      !llvm::all_of(name, isIdentifierChar))
    PrintFatalError(record->getLoc(),
                    "invalid Python identifier for '" + argument + "'");
  return name;
}

/// Collapses a TableGen summary into a single docstring line.
std::string oneLine(StringRef text) {
  std::string result;
  bool pendingSpace = false;
  for (char c : text) {
    if (isspace(static_cast<unsigned char>(c))) {
      pendingSpace = !result.empty();
      continue;
    }
    if (pendingSpace) {
      result.push_back(' ');
      pendingSpace = false;
    }
    if (c == '"' || c == '\\')
      result.push_back('\\');
    result.push_back(c);
  }
  return result;
}

/// Emits one pass builder.
void emitPass(const Pass &pass, StringRef functionName, raw_ostream &os,
              bool &usesSequence) {
  StringRef argument = pass.getArgument();
  ArrayRef<PassOption> options = pass.getOptions();
  StringSet<> parameterNames;
  SmallVector<std::string> parameters;
  os << "\ndef " << functionName << "(";
  if (!options.empty())
    os << "\n    *,\n";
  for (const PassOption &option : options) {
    std::string parameter =
        pythonIdentifier(option.getArgument(), pass.getDef());
    if (!parameterNames.insert(parameter).second)
      PrintFatalError(pass.getDef()->getLoc(), "duplicate Python parameter '" +
                                                   parameter + "' for pass '" +
                                                   argument + "'");
    std::string elementType = scalarPythonType(option.getType()).str();
    if (elementType.empty())
      elementType = "str";
    if (option.isListOption()) {
      elementType = "Sequence[" + elementType + "]";
      usesSequence = true;
    }
    os << "    " << parameter << ": Optional[" << elementType << "] = None,\n";
    parameters.push_back(std::move(parameter));
  }
  os << ") -> str:\n";

  std::string summary = oneLine(pass.getSummary());
  os << "    \"\"\"" << (summary.empty() ? argument.str() : summary) << "\n\n";
  os << "    Pass: ``" << argument << "``.\n";
  os << "    \"\"\"\n";

  if (options.empty()) {
    os << "    return \"" << argument << "\"\n";
    return;
  }
  os << "    return _format_pass(\"" << argument << "\", {\n";
  for (auto [option, parameter] : llvm::zip_equal(options, parameters)) {
    os << "        \"" << option.getArgument() << "\": " << parameter << ",\n";
  }
  os << "    })\n";
}

bool emitPythonPasses(const RecordKeeper &records, raw_ostream &os) {
  os << "# Generated by bishengir-python-tblgen. Do not edit.\n";
  if (!moduleName.empty())
    os << "\"\"\"Typed pass builders for the " << moduleName
       << " passes.\"\"\"\n";
  os << "\nfrom __future__ import annotations\n\n";

  // Render the functions into a buffer first so the typing imports can be
  // emitted only for the annotations actually used.
  std::string body;
  raw_string_ostream bodyStream(body);
  bool usesSequence = false;
  bool usesOptional = false;
  StringSet<> matched;
  StringSet<> functionNames;
  for (const Record *record : records.getAllDerivedDefinitions("PassBase")) {
    Pass pass(record);
    StringRef argument = pass.getArgument();
    if (argument.empty())
      continue;
    if (!passFilter.empty() && !llvm::is_contained(passFilter, argument.str()))
      continue;
    matched.insert(argument);
    StringRef baseName = argument;
    if (baseName.size() > namePrefix.size())
      baseName.consume_front(namePrefix);
    std::string functionName = pythonIdentifier(baseName, record);
    if (!functionNames.insert(functionName).second)
      PrintFatalError(record->getLoc(),
                      "duplicate Python pass builder '" + functionName + "'");
    if (!pass.getOptions().empty())
      usesOptional = true;
    emitPass(pass, functionName, bodyStream, usesSequence);
  }

  // A -pass-filter entry that names no pass is almost always a typo or a
  // renamed .td definition; fail at build time instead of silently emitting
  // an empty (or partial) module.
  for (const std::string &filtered : passFilter) {
    if (!matched.contains(filtered))
      PrintFatalError("unknown pass in -pass-filter: '" + filtered + "'");
  }

  bodyStream.flush();

  SmallVector<StringRef> typingImports;
  if (usesOptional)
    typingImports.push_back("Optional");
  if (usesSequence)
    typingImports.push_back("Sequence");
  if (!typingImports.empty())
    os << "from typing import " << llvm::join(typingImports, ", ") << "\n";

  if (usesOptional)
    os << "from ._core import _format_pass\n";
  os << body;
  return false;
}

} // namespace

static mlir::GenRegistration genPythonPasses(
    "gen-python-passes",
    "Generate typed Python builders for passes defined in a Passes.td file",
    [](const RecordKeeper &records, raw_ostream &os) {
      return emitPythonPasses(records, os);
    });
