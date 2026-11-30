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
// Emits typed ``add_<pass>`` functions for the passes of a Passes.td file.
// The generated module is consumed by bishengir.passes: every function
// forwards to a single ``_add_pass`` helper that appends the pass through the
// MLIR pass registry, so the option surface stays in sync with TableGen and no
// C++ glue has to be written per pass.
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

using namespace llvm;
using namespace mlir::tblgen;

/// Restricts the generated functions to the listed pass arguments.  Empty
/// means "every pass defined in the input file".
static cl::list<std::string>
    passFilter("pass-filter", cl::CommaSeparated,
               cl::desc("Only generate wrappers for these pass arguments"));

/// Optional prefix stripped from a pass argument before it is turned into a
/// Python function name, e.g. ``hivm-`` turns ``hivm-plan-memory`` into
/// ``add_plan_memory``.  Empty keeps the full argument.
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

/// Returns the Python parameter name of \p option, escaping keywords.
std::string pythonParameter(StringRef argument) {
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

/// Emits one ``add_<pass>`` function.
void emitPass(const Pass &pass, raw_ostream &os, bool &usesSequence) {
  StringRef argument = pass.getArgument();
  std::string functionName = argument.str();
  if (!namePrefix.empty() && StringRef(functionName).starts_with(namePrefix) &&
      functionName.size() > namePrefix.size())
    functionName = functionName.substr(namePrefix.size());
  for (char &c : functionName)
    if (c == '-')
      c = '_';

  ArrayRef<PassOption> options = pass.getOptions();

  os << "\ndef add_" << functionName << "(\n";
  os << "    pm: OpPassManagerLike,\n";
  if (!options.empty())
    os << "    *,\n";
  for (const PassOption &option : options) {
    std::string parameter = pythonParameter(option.getArgument());
    std::string elementType = scalarPythonType(option.getType()).str();
    if (elementType.empty())
      elementType = "str";
    if (option.isListOption()) {
      elementType = "Sequence[" + elementType + "]";
      usesSequence = true;
    }
    os << "    " << parameter << ": Optional[" << elementType << "] = None,\n";
  }
  os << ") -> None:\n";

  std::string summary = oneLine(pass.getSummary());
  os << "    \"\"\"" << (summary.empty() ? argument.str() : summary) << "\n\n";
  os << "    Pass: ``" << argument << "``.\n";
  os << "    \"\"\"\n";

  os << "    _add_pass(pm, \"" << argument << "\"";
  if (options.empty()) {
    os << ")\n";
    return;
  }
  os << ", {\n";
  for (const PassOption &option : options) {
    os << "        \"" << option.getArgument()
       << "\": " << pythonParameter(option.getArgument()) << ",\n";
  }
  os << "    })\n";
}

bool emitPythonPasses(const RecordKeeper &records, raw_ostream &os) {
  os << "# Generated by bishengir-python-tblgen. Do not edit.\n";
  if (!moduleName.empty())
    os << "\"\"\"Typed pass wrappers for the " << moduleName
       << " passes.\"\"\"\n";
  os << "\nfrom __future__ import annotations\n\n";

  // Render the functions into a buffer first so the typing imports can be
  // emitted only for the annotations actually used.
  std::string body;
  raw_string_ostream bodyStream(body);
  bool usesSequence = false;
  bool usesOptional = false;
  StringSet<> matched;
  for (const Record *record : records.getAllDerivedDefinitions("PassBase")) {
    Pass pass(record);
    StringRef argument = pass.getArgument();
    if (argument.empty())
      continue;
    if (!passFilter.empty() && !llvm::is_contained(passFilter, argument.str()))
      continue;
    matched.insert(argument);
    if (!pass.getOptions().empty())
      usesOptional = true;
    emitPass(pass, bodyStream, usesSequence);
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

  os << "from ._core import OpPassManagerLike, _add_pass\n";
  os << body;
  return false;
}

} // namespace

static mlir::GenRegistration genPythonPasses(
    "gen-python-passes",
    "Generate typed Python wrappers for passes defined in a Passes.td file",
    [](const RecordKeeper &records, raw_ostream &os) {
      return emitPythonPasses(records, os);
    });
