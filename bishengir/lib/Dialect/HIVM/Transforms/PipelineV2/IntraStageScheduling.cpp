//===- IntraStageScheduling.cpp - Schedule inside CV scopes -------------===//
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
// Scheduling inside one CV pipeline stage, after MergeCVScopes. The pass is a
// driver over a list of independent rules: it walks the scopes of every
// pipelined loop and offers each scope to every rule in turn.
//
// To add a rule:
//
//  1. Derive from `SchedulingRule` in the rules section below. `matches`
//     selects the scopes the rule cares about, `apply` rewrites one of them
//     and reports whether the IR changed.
//  2. Register it in `populateSchedulingRules`. Rules run in registration
//     order, so place a rule after the ones whose output it builds on.
//  3. Reuse the helpers section rather than re-deriving dependences:
//     `findNextScopeOnCore` locates the neighbouring core scope,
//     `addBackwardSlice` and `addCrossCoreCopyWriters` build a
//     dependence-closed operation set, `canHoistGroup` checks that the set may
//     move ahead of the rest of the body, and `createGroupScope`
//     performs the move and rewires the results.
//
// A rule sees each scope that existed when the walk started, once. Scopes a
// rule creates are not offered to any rule, and no rule is retried after
// another one changes the IR, so a rule must not depend on being run to a
// fixed point.
//
//===----------------------------------------------------------------------===//

#include "Util.h"

#include "bishengir/Dialect/HIVM/IR/HIVM.h"
#include "bishengir/Dialect/HIVM/Transforms/Passes.h"
#include "bishengir/Dialect/Scope/IR/Scope.h"
#include "mlir/Analysis/AliasAnalysis.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Dominance.h"
#include "mlir/Interfaces/LoopLikeInterface.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/STLFunctionalExtras.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/Debug.h"

#define DEBUG_TYPE "intra-stage-scheduling"

namespace mlir {
namespace hivm {
#define GEN_PASS_DEF_INTRASTAGESCHEDULING
#include "bishengir/Dialect/HIVM/Transforms/Passes.h.inc"
} // namespace hivm
} // namespace mlir

using namespace mlir;
using namespace mlir::hivm;

namespace {

//===----------------------------------------------------------------------===//
// Helpers shared by the scheduling rules
//===----------------------------------------------------------------------===//

/// Return the first scope after `scope` in the same block that runs on
/// `coreType`, or null when the stage has none.
ScopeOp findNextScopeOnCore(ScopeOp scope, TCoreType coreType) {
  for (Operation *next = scope->getNextNode(); next; next = next->getNextNode())
    if (auto candidate = dyn_cast<ScopeOp>(next))
      if (getScopeCoreType(candidate) == coreType)
        return candidate;
  return nullptr;
}

/// Return the ancestor of `op` that is an immediate child of `block`, or null
/// when `op` lies outside `block`.
Operation *getAncestorInBlock(Operation *op, Block *block) {
  while (op && op->getBlock() != block)
    op = op->getParentOp();
  return op;
}

/// Return the indices of the results of `scope` that `consumer` reads.
llvm::SmallVector<unsigned> getResultsReadBy(ScopeOp scope, ScopeOp consumer) {
  llvm::SmallVector<unsigned> indices;
  for (auto [idx, result] : llvm::enumerate(scope.getResults()))
    if (llvm::any_of(result.getUsers(), [&](Operation *user) {
          return consumer->isAncestor(user);
        }))
      indices.push_back(static_cast<unsigned>(idx));
  return indices;
}

/// Return true when every use of every result of `scope` lies inside
/// `consumer`.
bool feedsOnly(ScopeOp scope, ScopeOp consumer) {
  return llvm::all_of(scope.getResults(), [&](Value result) {
    return llvm::all_of(result.getUsers(), [&](Operation *user) {
      return consumer->isAncestor(user);
    });
  });
}

/// Add `op` and the operations of `body` it transitively depends on to
/// `slice`. Operands captured by nested regions are followed as well, and
/// definitions outside `body` are ignored: they stay valid wherever inside
/// `body` the slice is placed.
void addBackwardSlice(
    Operation *op, Block *body, llvm::SetVector<Operation *> &slice,
    const llvm::SetVector<Operation *> *alreadyGrouped = nullptr) {
  SmallVector<Operation *> worklist;
  auto push = [&](Operation *candidate) {
    Operation *inBody = getAncestorInBlock(candidate, body);
    if (inBody && (!alreadyGrouped || !alreadyGrouped->contains(inBody)) &&
        slice.insert(inBody))
      worklist.push_back(inBody);
  };

  push(op);
  while (!worklist.empty()) {
    worklist.pop_back_val()->walk([&](Operation *nested) {
      for (Value operand : nested->getOperands())
        push(operand.getDefiningOp());
    });
  }
}

/// Add the cross-core copies that fill the L1 buffers already in `slice`,
/// along with their own dependencies.
///
/// A cube scope reads the tensor view of an L1 buffer, not the copy that
/// writes it. That copy is therefore not a data-flow predecessor of the value
/// the cube consumes, yet the cube depends on it, so it has to be pulled in
/// through the buffer it writes.
void addCrossCoreCopyWriters(Block *body, llvm::SetVector<Operation *> &slice) {
  bool changed = true;
  while (changed) {
    changed = false;
    for (Operation &op : *body) {
      if (slice.contains(&op) || !isCrossCoreCopy(&op))
        continue;
      memref::AllocOp alloc = traceAlloc(cast<CopyOp>(&op).getDst());
      if (!alloc || !slice.contains(alloc.getOperation()))
        continue;
      addBackwardSlice(&op, body, slice);
      changed = true;
    }
  }
}

static bool isFixpipeToUB(Operation *op) {
  auto fixpipe = dyn_cast<FixpipeOp>(op);
  if (!fixpipe)
    return false;
  Value dst = fixpipe.getDst();
  Operation *def = traceValueDef(dst).getDefiningOp();
  if (!isa_and_nonnull<memref::AllocOp>(def))
    return false;

  auto memSpaceAttr = dyn_cast_or_null<AddressSpaceAttr>(
      cast<MemRefType>(def->getResult(0).getType()).getMemorySpace());
  if (!memSpaceAttr)
    return false;

  return memSpaceAttr.getAddressSpace() == AddressSpace::UB;
}

/// Add the fixpipes that fill UB already in `slice`,
/// along with their own dependencies.
///
/// A vector scope reads the tensor view of UB, not the copy that
/// writes it. That fixpipe is therefore not a data-flow predecessor of the
/// value the vector consumes, yet the vector depends on it, so it has to be
/// pulled in through the buffer it writes.
void addFixpipeToUBWriters(Block *body, llvm::SetVector<Operation *> &slice) {
  bool changed = true;
  while (changed) {
    changed = false;
    for (Operation &op : *body) {
      if (slice.contains(&op) || !isFixpipeToUB(&op))
        continue;
      memref::AllocOp alloc = traceAlloc(cast<FixpipeOp>(&op).getDst());
      if (!alloc || !slice.contains(alloc.getOperation()))
        continue;
      addBackwardSlice(&op, body, slice);
      changed = true;
    }
  }
}

/// Classify the buffers `root` and its nested operations touch: set `foreign`
/// when one of them is allocated outside `body`, and record the ones allocated
/// inside `body` in `locals`.
void collectTouchedBuffers(Operation *root, Block *body, bool &foreign,
                           llvm::DenseSet<Operation *> &locals) {
  root->walk([&](Operation *op) {
    for (Value operand : op->getOperands()) {
      if (!isa<BaseMemRefType>(operand.getType()))
        continue;
      memref::AllocOp alloc = traceAlloc(operand);
      if (alloc && getAncestorInBlock(alloc.getOperation(), body))
        locals.insert(alloc.getOperation());
      else
        foreign = true;
    }
  });
}

/// Return true when `slice` can run ahead of the operations of `body` that
/// stay behind.
///
/// Values are in SSA form, so the move preserves data flow, but memory is not:
/// a buffer the group reads could be written by an operation it now runs
/// before. Two buffers are known not to overlap when both are allocated in
/// `body` and the allocations differ, which is the case for the cross-core
/// buffer a group allocates for itself. Anything reaching the scope from the
/// outside is assumed to overlap.
///
/// TODO: Replace this with a real alias query once one is available here, so
/// that groups loading from global memory can be hoisted as well.
bool canHoistGroup(Block *body, const llvm::SetVector<Operation *> &slice) {
  bool groupTouchesForeign = false;
  llvm::DenseSet<Operation *> groupBuffers;
  for (Operation *op : slice)
    collectTouchedBuffers(op, body, groupTouchesForeign, groupBuffers);

  for (Operation &op : *body) {
    if (slice.contains(&op))
      continue;
    bool touchesForeign = false;
    llvm::DenseSet<Operation *> buffers;
    collectTouchedBuffers(&op, body, touchesForeign, buffers);
    if (groupTouchesForeign && touchesForeign)
      return false;
    if (llvm::any_of(buffers, [&](Operation *alloc) {
          return groupBuffers.contains(alloc);
        }))
      return false;
  }
  return true;
}

/// Tensor views of buffers also read memory, even when the tensor operation
/// itself has no memory effects. Keep those reads ordered with buffer writes
/// such as cross-core copies and fixpipes.
std::optional<SmallVector<MemoryEffects::EffectInstance>>
getMemoryEffects(Operation *op) {
  auto effects = getEffectsRecursively(op);
  if (!effects)
    return std::nullopt;
  op->walk([&](Operation *nested) {
    for (OpOperand &operand : nested->getOpOperands())
      if (isa<TensorType>(operand.get().getType()))
        effects->emplace_back(MemoryEffects::Read::get(), &operand);
  });
  return effects;
}

bool haveDistinctAllocations(Value a, Value b) {
  auto allocA = traceAlloc(a);
  auto allocB = traceAlloc(b);
  return allocA && allocB && allocA != allocB;
}

/// Unknown effects and potentially aliasing writes retain their order.
/// Distinct allocations and pairs of reads may be reordered.
bool hasMemoryDependence(Operation *first, Operation *second,
                         llvm::function_ref<bool(Value, Value)> areDisjoint) {
  auto firstEffects = getMemoryEffects(first);
  auto secondEffects = getMemoryEffects(second);
  if (!firstEffects || !secondEffects)
    return true;
  for (const auto &firstEffect : *firstEffects) {
    for (const auto &secondEffect : *secondEffects) {
      if (isa<MemoryEffects::Read>(firstEffect.getEffect()) &&
          isa<MemoryEffects::Read>(secondEffect.getEffect()))
        continue;
      Value firstValue = firstEffect.getValue();
      Value secondValue = secondEffect.getValue();
      if (firstValue && secondValue && areDisjoint(firstValue, secondValue))
        continue;
      return true;
    }
  }
  return false;
}

/// Move `ops` in block order into one new `scope.scope` at
/// `insertionPoint` in `parent`'s body and return that scope.
///
/// Callers must ensure that operands dominate the new position and that the
/// move preserves data flow and memory ordering. The values the rest of the
/// body still reads become the group's results and their uses are redirected,
/// so the body keeps working on the same values.
///
/// The group inherits `parent`'s core type and carries `vf-scope`, which marks
/// it as a scheduling group rather than one of the scopes OutlineCVScopes and
/// MergeCVScopes produce.
ScopeOp createGroupScope(ScopeOp parent,
                         const llvm::SetVector<Operation *> &ops,
                         Block::iterator insertionPoint) {
  Block *body = &parent.getRegion().front();

  SmallVector<Operation *> grouped;
  for (Operation &op : body->without_terminator())
    if (ops.contains(&op))
      grouped.push_back(&op);

  SmallVector<Value> returns;
  SmallVector<SmallVector<OpOperand *>> externalUses;
  for (Operation *op : grouped) {
    for (Value result : op->getResults()) {
      SmallVector<OpOperand *> uses;
      for (OpOperand &use : result.getUses()) {
        Operation *owner = getAncestorInBlock(use.getOwner(), body);
        if (!owner || !ops.contains(owner))
          uses.push_back(&use);
      }
      if (!uses.empty()) {
        returns.push_back(result);
        externalUses.push_back(std::move(uses));
      }
    }
  }

  OpBuilder builder(body, insertionPoint);
  auto group =
      builder.create<ScopeOp>(parent.getLoc(), TypeRange(ValueRange(returns)));
  if (Attribute coreType = parent->getAttr(kPipelinedLoopCoreTypeAttrName))
    group->setAttr(kPipelinedLoopCoreTypeAttrName, coreType);
  group->setAttr(kVFScopeAttrName, builder.getUnitAttr());
  Block *groupBody = builder.createBlock(&group.getRegion());
  for (Operation *op : grouped)
    op->moveBefore(groupBody, groupBody->end());
  builder.setInsertionPointToEnd(groupBody);
  builder.create<scope::ReturnOp>(group.getLoc(), returns);
  for (auto [result, uses] : llvm::zip(group.getResults(), externalUses))
    for (OpOperand *use : uses)
      use->set(result);
  return group;
}

bool hoistCubeOperations(ScopeOp producerScope,
                         const llvm::SetVector<Operation *> &ops) {
  Block *body = &producerScope.getRegion().front();
  SmallVector<Operation *> hoisted;
  Operation *firstRemaining = nullptr;
  for (Operation &op : *body) {
    if (!ops.contains(&op)) {
      if (!firstRemaining)
        firstRemaining = &op;
    } else if (firstRemaining) {
      hoisted.push_back(&op);
    }
  }
  if (hoisted.empty())
    return false;
  for (Operation *op : hoisted)
    op->moveBefore(firstRemaining);
  return true;
}

//===----------------------------------------------------------------------===//
// Scheduling rule interface
//===----------------------------------------------------------------------===//

/// One intra-stage scheduling transformation.
class SchedulingRule {
public:
  virtual ~SchedulingRule() = default;

  /// Name of the rule, used in debug output.
  virtual StringRef getName() const = 0;

  /// Return true when `scope` is the kind of scope this rule rewrites. Keep it
  /// cheap: it runs for every scope of every pipelined loop.
  virtual bool matches(ScopeOp scope) const = 0;

  /// Rewrite `scope`, which `matches` accepted. Return true when the IR
  /// changed. Returning false must leave `scope` untouched.
  ///
  /// `scope` must still be alive when this returns, because the driver offers
  /// it to the remaining rules. A rule that would replace it has to rewrite it
  /// in place instead.
  virtual bool apply(ScopeOp scope) const = 0;
};

using SchedulingRuleList = SmallVector<std::unique_ptr<SchedulingRule>>;

//===----------------------------------------------------------------------===//
// Rule: hoist the dependencies of the next cross-core scope
//===----------------------------------------------------------------------===//

bool containsScope(Operation *op) {
  return op->walk([](ScopeOp) { return WalkResult::interrupt(); })
      .wasInterrupted();
}

/// Follow uses of the original handoff and its consumers in this stage.
/// A use captured by a region belongs to the enclosing operation. Stop at
/// the stage return and other scopes.
void addHandoffUsers(Block *body, llvm::SetVector<Operation *> &group,
                     llvm::function_ref<bool(Value, Value)> areDisjoint) {
  llvm::SetVector<Operation *> users = group;
  for (unsigned i = 0; i < users.size(); ++i) {
    for (Operation *user : users[i]->getUsers()) {
      Operation *owner = getAncestorInBlock(user, body);
      if (owner && owner != body->getTerminator() && !isa<ScopeOp>(owner))
        users.insert(owner);
    }
  }

  // A consumer may also need an independent operand defined in this block.
  // Move those definitions with it only when the entire addition can cross
  // the intervening operations. A rejected branch cannot block other users.
  for (Operation &op : body->without_terminator()) {
    if (!users.contains(&op) || group.contains(&op))
      continue;
    llvm::SetVector<Operation *> additions;
    addBackwardSlice(&op, body, additions, &group);
    bool blocked = llvm::any_of(additions, [&](Operation *addition) {
      if (containsScope(addition))
        return true;
      for (Operation &prior :
           llvm::make_range(body->begin(), addition->getIterator())) {
        if (!group.contains(&prior) && !additions.contains(&prior) &&
            hasMemoryDependence(&prior, addition, areDisjoint))
          return true;
      }
      return false;
    });
    if (!blocked)
      group.insert(additions.begin(), additions.end());
  }
}

/// Schedule newly grouped computations beside their producers before the
/// rest of the handoff. Keeping the two uses of a shared value close lets
/// downstream vector fusion consume it without an intermediate buffer.
void scheduleHandoffUsers(ScopeOp scope,
                          const llvm::SetVector<Operation *> &handoff,
                          llvm::function_ref<bool(Value, Value)> areDisjoint) {
  Block *body = scope.getBody();
  Operation *lastUser = nullptr;
  for (Operation &op : llvm::make_early_inc_range(body->without_terminator())) {
    if (handoff.contains(&op))
      continue;
    // A join taking multiple inputs from the added computations can wait.
    // This leaves the shared producer close to its other handoff consumers.
    bool joinsConsumers =
        llvm::count_if(op.getOperands(), [&](Value v) {
          Operation *def = v.getDefiningOp();
          return def && def->getBlock() == body && !handoff.contains(def);
        }) > 1;
    if (!joinsConsumers && isMemoryEffectFree(&op)) {
      Operation *anchor = &op;
      for (Operation *prev = op.getPrevNode(); prev && prev != lastUser;
           prev = prev->getPrevNode()) {
        if (llvm::any_of(
                prev->getUsers(),
                [&](Operation *user) { return op.isAncestor(user); }) ||
            hasMemoryDependence(prev, &op, areDisjoint))
          break;
        anchor = prev;
      }
      if (anchor != &op)
        op.moveBefore(anchor);
    }
    lastUser = &op;
  }
}

/// Hoist the operations a scope prepares for the next cross-core scope. Group
/// vector operations in a leading sub-scope; move cube operations to the start
/// of their existing scope.
class HoistProducer : public SchedulingRule {
public:
  StringRef getName() const override { return "hoist-producer"; }

  bool matches(ScopeOp scope) const override {
    return getScopeCoreType(scope) == TCoreType::VECTOR ||
           getScopeCoreType(scope) == TCoreType::CUBE;
  }

  bool apply(ScopeOp scope) const override {
    // A scope that returns nothing hands no dependencies from other scopes.
    if (scope.getNumResults() == 0)
      return false;

    ScopeOp dependentScope;
    if (getScopeCoreType(scope) == TCoreType::VECTOR)
      dependentScope = findNextScopeOnCore(scope, TCoreType::CUBE);
    else
      dependentScope = findNextScopeOnCore(scope, TCoreType::VECTOR);
    if (!dependentScope)
      return false;

    llvm::SmallVector<unsigned> readResults =
        getResultsReadBy(scope, dependentScope);
    if (readResults.empty())
      return false;

    // The whole scope already serves the dependent scope: there is nothing to
    // run after the group, so hoisting it buys no overlap.
    if (feedsOnly(scope, dependentScope))
      return false;

    Block *body = &scope.getRegion().front();
    auto returnOp = cast<scope::ReturnOp>(body->getTerminator());

    llvm::SetVector<Operation *> slice;
    for (unsigned idx : readResults)
      addBackwardSlice(returnOp->getOperand(idx).getDefiningOp(), body, slice);
    if (getScopeCoreType(scope) == TCoreType::VECTOR)
      addCrossCoreCopyWriters(body, slice);
    else
      addFixpipeToUBWriters(body, slice);
    slice.remove(returnOp.getOperation());
    const auto bodySize = body->getOperations().size() - 1;
    if (slice.empty() || slice.size() == bodySize)
      return false;
    if (!canHoistGroup(body, slice))
      return false;

    if (getScopeCoreType(scope) == TCoreType::VECTOR) {
      if (scope->hasAttr(kVFScopeAttrName) ||
          llvm::any_of(slice, containsScope))
        return false;
      AliasAnalysis aliases(scope);
      DominanceInfo dom;
      auto predatesAlloc = [&](Value value, Value buffer) {
        auto alloc = buffer.getDefiningOp<memref::AllocOp>();
        return alloc && dom.properlyDominates(value, alloc);
      };
      auto areDisjoint = [&](Value a, Value b) {
        // Also recognize incoming tensors that predate a fresh handoff buffer.
        return predatesAlloc(a, b) || predatesAlloc(b, a) ||
               aliases.alias(a, b).isNo();
      };
      llvm::SetVector<Operation *> expanded = slice;
      addHandoffUsers(body, expanded, areDisjoint);
      // Forward users can fill the rest of the body, leaving nothing to hoist.
      if (expanded.size() == bodySize)
        return false;

      auto group = createGroupScope(scope, expanded, body->begin());
      scheduleHandoffUsers(group, slice, areDisjoint);
      return true;
    }
    return hoistCubeOperations(scope, slice);
  }
};

//===----------------------------------------------------------------------===//
// Rule: sink consumers of cross-core dependencies
//===----------------------------------------------------------------------===//

/// Delay the operations waiting for the other core until after independent
/// work in the scope. Include their users and any following memory-dependent
/// operations, preserving relative order within both parts of the body.
class SinkConsumer : public SchedulingRule {
public:
  StringRef getName() const override { return "sink-consumer"; }

  bool matches(ScopeOp scope) const override {
    auto coreType = getScopeCoreType(scope);
    return !scope->hasAttr(kVFScopeAttrName) &&
           (coreType == TCoreType::VECTOR || coreType == TCoreType::CUBE);
  }

  bool apply(ScopeOp scope) const override {
    Block *body = &scope.getRegion().front();
    TCoreType otherCore = getScopeCoreType(scope) == TCoreType::VECTOR
                              ? TCoreType::CUBE
                              : TCoreType::VECTOR;
    llvm::SetVector<Operation *> consumers;
    bool movesLater = false;
    for (Operation &op : body->without_terminator()) {
      bool dependsOnConsumer = false;
      op.walk([&](Operation *nested) {
        for (Value operand : nested->getOperands()) {
          if (consumers.contains(
                  getAncestorInBlock(operand.getDefiningOp(), body))) {
            dependsOnConsumer = true;
            continue;
          }
          // Follow views of scope results as well as direct captures. Only
          // sibling scopes belong to this stage; loop-carried dependencies
          // and values from enclosing scopes are not scheduling seeds here.
          Value source = traceValueDef(operand);
          auto producer = dyn_cast_if_present<ScopeOp>(getAncestorInBlock(
              source ? source.getDefiningOp() : nullptr, scope->getBlock()));
          if (getScopeCoreType(producer) == otherCore)
            dependsOnConsumer = true;
        }
      });
      if (dependsOnConsumer ||
          llvm::any_of(consumers, [&](Operation *consumer) {
            return hasMemoryDependence(consumer, &op, haveDistinctAllocations);
          })) {
        consumers.insert(&op);
      } else if (!consumers.empty()) {
        movesLater = true;
      }
    }
    // An empty slice or a suffix already at the end needs no sinking.
    if (!movesLater)
      return false;

    createGroupScope(scope, consumers, body->getTerminator()->getIterator());
    return true;
  }
};

//===----------------------------------------------------------------------===//
// Rule registry
//===----------------------------------------------------------------------===//

/// Build the rules the pass runs, in the order they run.
void populateSchedulingRules(SchedulingRuleList &rules) {
  rules.push_back(std::make_unique<HoistProducer>());
  rules.push_back(std::make_unique<SinkConsumer>());
}

//===----------------------------------------------------------------------===//
// Pass
//===----------------------------------------------------------------------===//

struct IntraStageSchedulingPass
    : public mlir::hivm::impl::IntraStageSchedulingBase<
          IntraStageSchedulingPass> {
  void runOnOperation() override {
    func::FuncOp funcOp = getOperation();
    if (isCVPipelineSnapshot(funcOp) || hasLegacyCVPipelinedLoop(funcOp))
      return;
    SchedulingRuleList rules;
    populateSchedulingRules(rules);
    if (rules.empty())
      return;

    for (LoopLikeOpInterface loop : collectPipelinedLoops()) {
      // Collect before rewriting: a rule inserts scopes into the bodies being
      // walked.
      SmallVector<ScopeOp> scopes;
      loop->walk([&](ScopeOp scope) { scopes.push_back(scope); });

      for (ScopeOp &scope : scopes) {
        for (const std::unique_ptr<SchedulingRule> &rule : rules) {
          if (!rule->matches(scope))
            continue;
          if (rule->apply(scope))
            LLVM_DEBUG(llvm::dbgs()
                       << "[" DEBUG_TYPE "] applied " << rule->getName()
                       << " to scope at " << scope.getLoc() << '\n');
        }
      }
    }
  }

private:
  /// Return the loops PipelineV2 has staged, outermost first, without
  /// descending into a loop that is already collected.
  SmallVector<LoopLikeOpInterface> collectPipelinedLoops() {
    SmallVector<LoopLikeOpInterface> loops;
    getOperation().walk<WalkOrder::PreOrder>([&](LoopLikeOpInterface loop) {
      if (!loop->hasAttr(CVPipelinedLoopAttr::name))
        return WalkResult::advance();
      loops.push_back(loop);
      return WalkResult::skip();
    });
    return loops;
  }
};
} // namespace

std::unique_ptr<Pass> mlir::hivm::createIntraStageSchedulingPass() {
  return std::make_unique<IntraStageSchedulingPass>();
}
