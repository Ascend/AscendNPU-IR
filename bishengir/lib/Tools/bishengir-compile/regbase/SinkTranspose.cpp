//===- SinkTranspose.cpp - Sink TA-marked load transposes -----------------===//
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

#include "SinkTranspose.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Dialect/Utils/IndexingUtils.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/RegionKindInterface.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Pass/PassManager.h"
#include "llvm/ADT/BitVector.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/ADT/SmallPtrSet.h"

using namespace mlir;

namespace {
constexpr StringLiteral implicitLoadPermuteAttr = "implicit_load_permute";

bool isPointwise(Operation *op) {
  StringRef dialect = op->getName().getDialectNamespace();
  return (dialect == "arith" || dialect == "math") &&
         op->hasTrait<OpTrait::Elementwise>() && op->getNumResults() == 1 &&
         isa<RankedTensorType>(op->getResult(0).getType());
}

// A physical value costs one transpose if any consumer needs logical layout,
// regardless of how many consumers share it. Model this with a unit-capacity
// edge per SSA value. All other edges enforce layout constraints.
class LayoutCut {
  struct Edge {
    unsigned to, reverse, capacity;
  };
  SmallVector<SmallVector<Edge, 4>> edges;

public:
  static constexpr unsigned source = 0, sink = 1;
  explicit LayoutCut(unsigned size) : edges(size) {}

  void add(unsigned from, unsigned to, unsigned capacity) {
    unsigned forward = edges[from].size(), reverse = edges[to].size();
    edges[from].push_back({to, reverse, capacity});
    edges[to].push_back({from, forward, 0});
  }

  // Search backwards in the residual network. At maximum flow, the complement
  // of the vertices that can reach the sink is the largest minimum-cut source
  // side: ties favor sinking farther. Flow is bounded by the number of marked
  // inputs, since keeping all original transposes is always a feasible cut.
  llvm::BitVector physicalSide() {
    SmallVector<unsigned> next(edges.size());
    while (true) {
      llvm::BitVector reachesSink(edges.size());
      reachesSink.set(sink);
      SmallVector<unsigned> queue{sink};
      for (size_t i = 0; i < queue.size() && !reachesSink[source]; ++i) {
        for (const Edge &back : edges[queue[i]]) {
          if (reachesSink[back.to] || !edges[back.to][back.reverse].capacity)
            continue;
          reachesSink.set(back.to);
          next[back.to] = back.reverse;
          queue.push_back(back.to);
        }
      }
      if (!reachesSink[source]) {
        reachesSink.flip();
        return reachesSink;
      }
      for (unsigned v = source; v != sink;) {
        Edge &forward = edges[v][next[v]];
        --forward.capacity;
        ++edges[forward.to][forward.reverse].capacity;
        v = forward.to;
      }
    }
  }
};

struct ElementwiseGraph {
  llvm::SetVector<Operation *> nodes;
  llvm::SetVector<Value> inputs;
  SmallVector<linalg::TransposeOp> transposes;
  SmallVector<linalg::BroadcastOp> broadcasts;
  SmallVector<int64_t> perm, inverse;

  // Discover the entire same-block component before checking legality. A bad
  // operand on a sibling branch must veto the graph, including its prefix.
  void discover(Operation *seed) {
    Block *block = seed->getBlock();
    auto addNode = [&](Operation *op) {
      if (!op || op->getBlock() != block || !isPointwise(op))
        return false;
      nodes.insert(op);
      return true;
    };
    nodes.insert(seed);
    for (size_t i = 0; i < nodes.size(); ++i) {
      Operation *op = nodes[i];
      for (Operation *user : op->getUsers())
        addNode(user);
      for (Value operand : op->getOperands()) {
        if (!isa<ShapedType>(operand.getType()))
          continue;
        Operation *def = operand.getDefiningOp();
        if (addNode(def))
          continue;
        if (!inputs.insert(operand) || !def || def->getBlock() != block)
          continue;
        // Branches may share an entry without sharing a pointwise producer.
        if (isa<linalg::TransposeOp, linalg::BroadcastOp>(def))
          for (Operation *user : operand.getUsers())
            addNode(user);
      }
    }
  }

  bool canSink() {
    Block *block = nodes.front()->getBlock();
    auto logical =
        cast<RankedTensorType>(nodes.front()->getResult(0).getType());
    auto sameTile = [&](Type type) {
      auto t = dyn_cast<RankedTensorType>(type);
      return t && !t.getEncoding() && t.getShape() == logical.getShape();
    };
    for (Operation *op : nodes)
      if (!sameTile(op->getResult(0).getType()))
        return false;
    for (Value input : inputs) {
      Operation *def = input.getDefiningOp();
      if (!sameTile(input.getType()) || !def || def->getBlock() != block)
        return false;
      if (auto t = dyn_cast<linalg::TransposeOp>(def)) {
        assert(t.hasPureTensorSemantics() && "tensor result implies tensor in");
        if (!t->getAttrOfType<UnitAttr>(implicitLoadPermuteAttr) ||
            cast<RankedTensorType>(t.getInput().getType()).getEncoding())
          return false;
        if (transposes.empty())
          perm.assign(t.getPermutation().begin(), t.getPermutation().end());
        else if (t.getPermutation() != ArrayRef(perm))
          return false;
        transposes.push_back(t);
      } else if (auto br = dyn_cast<linalg::BroadcastOp>(def)) {
        assert(br.hasPureTensorSemantics() &&
               "tensor result implies tensor ins");
        if (cast<RankedTensorType>(br.getInput().getType()).getEncoding())
          return false;
        broadcasts.push_back(br);
      } else {
        return false;
      }
    }
    if (transposes.empty())
      return false;
    inverse = invertPermutationVector(perm);
    return llvm::all_of(broadcasts, [&](linalg::BroadcastOp br) {
      return isIdentityPermutation(dropDims(inverse, br.getDimensions()));
    });
  }

  llvm::SmallPtrSet<Operation *, 16> plan() const {
    SmallVector<Operation *> vertices;
    vertices.reserve(transposes.size() + nodes.size());
    for (linalg::TransposeOp t : transposes)
      vertices.push_back(t);
    vertices.append(nodes.begin(), nodes.end());

    llvm::DenseMap<Operation *, unsigned> index;
    unsigned next = 2;
    for (Operation *op : vertices) {
      index[op] = next;
      next += 2;
    }
    LayoutCut cut(next);
    unsigned hard = transposes.size() + 1;
    for (linalg::TransposeOp t : transposes)
      cut.add(LayoutCut::source, index.at(t), hard);
    llvm::SmallPtrSet<Operation *, 4> consumers;
    for (Operation *op : vertices) {
      unsigned value = index.at(op), uses = value + 1;
      cut.add(value, uses, 1);
      bool escapes = false;
      consumers.clear();
      for (Operation *user : op->getUsers()) {
        if (!nodes.contains(user)) {
          escapes = true;
          continue;
        }
        if (!consumers.insert(user).second)
          continue;
        unsigned consumer = index.at(user);
        cut.add(uses, consumer, hard);
        // A physical consumer needs a physical producer. The producer may
        // additionally supply a logical copy to other consumers.
        cut.add(consumer, value, hard);
      }
      if (escapes)
        cut.add(uses, LayoutCut::sink, hard);
    }
    auto side = cut.physicalSide();
    llvm::SmallPtrSet<Operation *, 16> physical;
    for (Operation *op : nodes)
      if (side[index.at(op)])
        physical.insert(op);
    return physical;
  }

  void rewrite(const llvm::SmallPtrSetImpl<Operation *> &physical) {
    IRMapping mapping;
    for (auto t : transposes)
      mapping.map(t->getResult(0), t.getInput());
    for (auto br : broadcasts) {
      if (llvm::none_of(br->getUsers(),
                        [&](Operation *u) { return physical.contains(u); }))
        continue;
      OpBuilder b(br);
      Location loc = br.getLoc();
      SmallVector<int64_t> dims;
      for (int64_t dim : br.getDimensions())
        dims.push_back(perm[dim]);
      llvm::sort(dims);
      // Obtain dynamic sizes locally; the first marked input need not dominate
      // a broadcast in another branch.
      auto sizes = tensor::getMixedSizes(b, loc, br.getInit());
      Value dest =
          b.create<tensor::EmptyOp>(loc, applyPermutation(sizes, inverse),
                                    br.getInit().getType().getElementType());
      auto newBr =
          b.create<linalg::BroadcastOp>(loc, br.getInput(), dest, dims);
      newBr->setDiscardableAttrs(br->getDiscardableAttrDictionary());
      mapping.map(br->getResult(0), newBr->getResult(0));
    }
    SmallVector<Operation *> ordered(physical.begin(), physical.end());
    llvm::sort(ordered, [](Operation *a, Operation *b) {
      return a->isBeforeInBlock(b);
    });
    for (Operation *op : ordered) {
      OpBuilder b(op);
      Value result = b.clone(*op, mapping)->getResult(0);
      auto type = cast<RankedTensorType>(op->getResult(0).getType());
      result.setType(RankedTensorType::get(
          applyPermutation(type.getShape(), inverse), type.getElementType()));
      // OpBuilder::clone records the result in mapping for every successor.
    }
    for (Operation *op : llvm::reverse(ordered)) {
      // All original graph-internal consumers in physical layout are gone.
      // Materialize one transpose shared by the remaining logical consumers.
      if (!op->use_empty()) {
        OpBuilder b(op);
        Value result = mapping.lookup(op->getResult(0));
        auto sizes = tensor::getMixedSizes(b, op->getLoc(), result);
        Type elem = cast<RankedTensorType>(result.getType()).getElementType();
        Value dest = b.create<tensor::EmptyOp>(
            op->getLoc(), applyPermutation(sizes, perm), elem);
        auto t =
            b.create<linalg::TransposeOp>(op->getLoc(), result, dest, perm);
        op->getResult(0).replaceAllUsesWith(t->getResult(0));
      }
      op->erase();
    }
    // One input may be another's destination, so erase in reverse block order.
    // Walking `inputs` directly would depend on the order discover() happened
    // to meet the operands.
    SmallVector<Operation *> boundary;
    boundary.reserve(inputs.size());
    for (Value input : inputs) {
      assert(input.getDefiningOp() && "graph input without a defining op");
      boundary.push_back(input.getDefiningOp());
    }
    llvm::sort(boundary, [](Operation *a, Operation *b) {
      return b->isBeforeInBlock(a);
    });
    for (Operation *op : boundary)
      if (op->use_empty())
        op->erase();
  }
};

struct SinkTransposePass
    : public PassWrapper<SinkTransposePass, OperationPass<func::FuncOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(SinkTransposePass)
  StringRef getArgument() const final { return "sink-transpose"; }
  StringRef getDescription() const final {
    return "Sink TA-marked transposes across elementwise DAGs";
  }
  void runOnOperation() override {
    SmallVector<Operation *> seeds;
    getOperation().walk([&](linalg::TransposeOp t) {
      if (!t->getAttrOfType<UnitAttr>(implicitLoadPermuteAttr))
        return;
      // rewrite() clones in block order and erases in reverse block order, a
      // valid schedule only where a definition precedes its uses.
      if (mayBeGraphRegion(*t->getParentRegion()))
        return;
      for (Operation *user : t->getUsers())
        if (user->getBlock() == t->getBlock() && isPointwise(user))
          seeds.push_back(user);
    });
    llvm::SmallPtrSet<Operation *, 32> visited;
    for (Operation *seed : seeds) {
      if (visited.contains(seed))
        continue;
      ElementwiseGraph graph;
      graph.discover(seed);
      visited.insert(graph.nodes.begin(), graph.nodes.end());
      if (graph.canSink())
        graph.rewrite(graph.plan());
    }
  }
};
} // namespace

void bishengir::regbase::registerSinkTransposePass() {
  PassRegistration<SinkTransposePass>();
}

void bishengir::regbase::addSinkTransposePass(OpPassManager &pm) {
  pm.addNestedPass<func::FuncOp>(std::make_unique<SinkTransposePass>());
}
