//===- FixCallUnknownLoc.cpp --- Fix UnknownLoc on call ops --------------===//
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
//
// Replace effectively-unknown locations on func::FuncOp declarations and call
// ops (func::CallOp / LLVM::CallOp) by inheriting a location from callers,
// result users, or parent ops. This fixes the LLVM IR verifier error:
// "inlinable function call in a function with debug info must have a !dbg
// location".
//
// A location is "effectively unknown" if it is UnknownLoc, or a wrapper
// location (NameLoc / CallSiteLoc / FusedLoc) whose nested ocations are all
// unknown. This mirrors how LLVMDIScope's extractFileLoc unwraps wrapper
// locations, so a NameLoc wrapping UnknownLoc is treated as unknown and fixed
// here.
//
// The strategy:
//   1. Fix the FuncOp's own location first (from callers / body / module).
//   2. Check if the function has any non-unknown-loc op. If not, skip (no
//      debug info in this function, so no error will occur). This check is
//      skipped when `assume-debug-info` is set, because then a DISubprogram
//      is attached unconditionally and the error does occur.
//   3. For each call op with an effectively-unknown location:
//      a. Try to find a non-unknown loc from the call's result users.
//      b. If not found, traverse up parent ops until a non-unknown loc is
//         found.
//      c. If a valid location is found, set it and emit a warning.
//
// With `assume-debug-info` set, steps 1 and 3 fall back to a synthetic
// location when nothing can be inherited. This covers any configuration that
// runs DIScopeForLLVMFuncOpPass (sanitizer, debug info or debug variables)
// over IR with no locations at all -- for example line info disabled while
// variable debug info is requested, which leaves every op in the module with
// an UnknownLoc while that pass still attaches a DISubprogram to every
// function.
//
//===----------------------------------------------------------------------===//

#include "bishengir/Conversion/FixCallUnknownLoc/FixCallUnknownLoc.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Diagnostics.h"
#include "mlir/IR/Location.h"
#include "mlir/Pass/Pass.h"

namespace mlir {
#define GEN_PASS_DEF_FIXCALLUNKNOWNLOC
#include "bishengir/Conversion/Passes.h.inc"
} // namespace mlir

using namespace mlir;

namespace {

/// Check whether a location is effectively unknown: UnknownLoc, or a
/// NameLoc/CallSiteLoc/FusedLoc whose nested locations are all
/// unknown. This mirrors how LLVMDIScope's extractFileLoc unwraps wrapper
/// locations, so a NameLoc wrapping UnknownLoc is treated as unknown here.
static bool isLocUnknown(Location loc) {
  if (isa<UnknownLoc>(loc))
    return true;
  if (auto nl = dyn_cast<NameLoc>(loc))
    return isLocUnknown(nl.getChildLoc());
  if (auto cl = dyn_cast<CallSiteLoc>(loc))
    return isLocUnknown(cl.getCallee()) && isLocUnknown(cl.getCaller());
  if (auto fl = dyn_cast<FusedLoc>(loc)) {
    for (Location child : fl.getLocations())
      if (!isLocUnknown(child))
        return false;
    return true;
  }
  return false;
}

/// Build the synthetic fallback location used when nothing in the module
/// carries a location. The file name mirrors the DIFileAttr("<unknown>", "")
/// fallback in DIScopeForLLVMFuncOpPass, so a reader sees the same marker on
/// both the subprogram and the instructions attached to it.
static Location getSyntheticLoc(MLIRContext *context) {
  return FileLineColLoc::get(context, "<unknown>", /*line=*/0, /*column=*/0);
}

/// Find a non-unknown-loc location for the given operation.
/// Priority 1: from the result users (the ops that consume the call's results).
/// Priority 2: traverse up parent ops until a non-unknown-loc is found.
static Location findNonUnknownLoc(Operation *op) {
  // Priority 1: from result users.
  for (Value result : op->getResults()) {
    for (OpOperand &use : result.getUses()) {
      Operation *userOp = use.getOwner();
      if (!isLocUnknown(userOp->getLoc()))
        return userOp->getLoc();
    }
  }

  // Priority 2: traverse parent ops.
  Operation *parent = op->getParentOp();
  while (parent) {
    if (!isLocUnknown(parent->getLoc()))
      return parent->getLoc();
    parent = parent->getParentOp();
  }

  return op->getLoc();
}

/// Find a non-unknown-loc location for a FuncOp declaration/function.
/// Priority 1: from its call sites (callers). For each caller, prefer the
///             call op's own loc, then walk up the caller's parent ops.
/// Priority 2: from a non-unknown-loc op inside the function body.
/// Priority 3: from the parent module's loc.
static Location findNonUnknownLocForFunc(func::FuncOp funcOp) {
  ModuleOp module = funcOp->getParentOfType<ModuleOp>();
  if (!module)
    return funcOp.getLoc();

  // Priority 1: from call sites.
  std::optional<SymbolTable::UseRange> symbolUses =
      funcOp.getSymbolUses(module);
  if (symbolUses) {
    for (const SymbolTable::SymbolUse &use : *symbolUses) {
      Operation *user = use.getUser();
      if (!isa<func::CallOp, LLVM::CallOp>(user))
        continue;
      if (!isLocUnknown(user->getLoc()))
        return user->getLoc();
      // The call op's loc is also unknown; walk up its parents.
      Operation *parent = user->getParentOp();
      while (parent) {
        if (!isLocUnknown(parent->getLoc()))
          return parent->getLoc();
        parent = parent->getParentOp();
      }
    }
  }

  // Priority 2: from a non-unknown-loc op inside the body.
  if (!funcOp.isExternal()) {
    Location bodyLoc = findNonUnknownLoc(funcOp);
    if (!isLocUnknown(bodyLoc))
      return bodyLoc;
  }

  // Priority 3: from the parent module.
  if (!isLocUnknown(module.getLoc()))
    return module.getLoc();

  return funcOp.getLoc();
}

struct FixCallUnknownLocPass
    : public impl::FixCallUnknownLocBase<FixCallUnknownLocPass> {
  FixCallUnknownLocPass() = default;

  explicit FixCallUnknownLocPass(const FixCallUnknownLocOptions &options)
      : FixCallUnknownLocBase(options) {}

  void runOnOperation() override {
    // This pass walks module-wide symbol uses (call sites live in other
    // functions), so it must not run on individual functions in parallel:
    // concurrent FixCallUnknownLoc instances would read a call op's location
    // while another thread rewrites it. Run once over the module and process
    // functions sequentially.
    ModuleOp module = getOperation();
    module.walk([&](func::FuncOp funcOp) { fixFunc(funcOp); });
  }

private:
  void fixFunc(func::FuncOp funcOp) {
    // Step 1: Fix the function's own location first. This matters for
    // external library function declarations (func.func private @ciface_...)
    // whose loc is NameLoc("name", UnknownLoc): they have no body so the
    // walk below would otherwise skip them, leaving a malformed DISubprogram
    // that triggers the LLVM IR verifier error.
    if (isLocUnknown(funcOp.getLoc())) {
      Location newLoc = findNonUnknownLocForFunc(funcOp);
      // With debug info enabled nothing in the module may carry a location,
      // so fall back to a synthetic one; otherwise the calls fixed in step 3
      // would have nothing to inherit from.
      if (isLocUnknown(newLoc) && assumeDebugInfo)
        newLoc = getSyntheticLoc(funcOp->getContext());
      if (!isLocUnknown(newLoc)) {
        funcOp->setLoc(newLoc);
      }
    }

    // Step 2: Check if the function has any non-unknown-loc op (excluding
    // call ops). If all ops are unknown-loc, the function won't have a
    // DISubprogram in LLVM IR, so no verifier error will occur.
    //
    // This shortcut is invalid once debug info is enabled:
    // DIScopeForLLVMFuncOpPass attaches a DISubprogram to every LLVMFuncOp
    // unconditionally (falling back to DIFileAttr("<unknown>", "") when it
    // cannot extract a FileLineColLoc), so an all-unknown-loc function does
    // get a subprogram and its calls do hit the verifier error.
    if (!assumeDebugInfo) {
      bool hasNonUnknownLoc = false;
      funcOp->walk<WalkOrder::PreOrder>([&](Operation *op) {
        if (isa<func::CallOp, LLVM::CallOp>(op))
          return WalkResult::advance();
        if (!isLocUnknown(op->getLoc())) {
          hasNonUnknownLoc = true;
          return WalkResult::interrupt();
        }
        return WalkResult::advance();
      });
      if (!hasNonUnknownLoc)
        return;
    }

    // Step 3: Fix all call ops with an effectively-unknown location.
    funcOp->walk([&](Operation *op) {
      if (!isa<func::CallOp, LLVM::CallOp>(op))
        return;
      if (!isLocUnknown(op->getLoc()))
        return;

      Location loc = findNonUnknownLoc(op);
      if (isLocUnknown(loc) && assumeDebugInfo)
        loc = getSyntheticLoc(op->getContext());
      if (isLocUnknown(loc))
        return;

      op->setLoc(loc);
      op->emitWarning("has UnknownLoc, fixed by inheriting location from ")
          << loc;
    });
  }
};

} // namespace

std::unique_ptr<Pass> mlir::createFixCallUnknownLocPass() {
  return std::make_unique<FixCallUnknownLocPass>();
}

std::unique_ptr<Pass>
mlir::createFixCallUnknownLocPass(const FixCallUnknownLocOptions &options) {
  return std::make_unique<FixCallUnknownLocPass>(options);
}
