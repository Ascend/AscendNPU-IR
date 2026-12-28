//===- ScheduleOps.td - Schedule operations ----------------*- tablegen -*-===//
//
// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef BISHENGIR_DIALECT_SCHEDULE_IR_SCHEDULEOPS_TD
#define BISHENGIR_DIALECT_SCHEDULE_IR_SCHEDULEOPS_TD

include "mlir/IR/OpBase.td"
include "mlir/Interfaces/LoopLikeInterface.td"

def Schedule_Dialect : Dialect {
  let name = "sched";
  let cppNamespace = "::mlir::sched";
  let summary = "Abstract operations for expressing scheduling intent";
  let description = [{
    The Schedule dialect describes how computations are grouped and ordered.
    Target-specific lowering chooses the instructions and synchronization
    that implement the schedule.
  }];
}

class Sched_Op<string mnemonic, list<Trait> traits = []>
    : Op<Schedule_Dialect, mnemonic, traits>;

def Sched_Scalar : AnyTypeOf<[Index, AnyInteger, AnyFloat]>;

def Sched_PipelineOp : Sched_Op<"pipeline", [
    SingleBlock, NoTerminator,
    DeclareOpInterfaceMethods<LoopLikeOpInterface,
      ["getLoopInductionVars", "getLoopLowerBounds", "getLoopUpperBounds",
       "getLoopSteps", "getInitsMutable", "getRegionIterArgs",
       "getYieldedValuesMutable", "getLoopResults"]>]> {
  let summary = "Logical iteration domain for timed or untimed stages";
  let description = [{
    Each stage executes once per logical iteration in `[0, trip_count)`.
    Pipeline-local `memref.alloc` and `memref_ext.alloc_workspace` require
    static shapes. A workspace may use a local or external base and an
    explicit address offset. Static `annotation.mark` operations may annotate
    local or external memrefs. Allocations and marks have no issue rank.
    Storage carrying tensor state across iterations belongs outside the loop.

    Scalar iter_args and results follow scf.for semantics. The initial values
    are returned for zero trips. Otherwise sched.yield supplies the next
    iteration's arguments and, on the last iteration, the pipeline results.

    ```mlir
    %last = sched.pipeline %iv in %n iter_args(%count = %init) -> (i32) {
      %next = sched.stage inputs(%count : i32) reads() writes() -> (i32) {
        %one = arith.constant 1 : i32
        %inc = arith.addi %count, %one : i32
        sched.yield %inc : i32
      }
      sched.yield %next : i32
    }
    ```

    All stages in a pipeline either specify an `offset` or omit it.
    Omitting offsets leaves the issue rounds unspecified. Only stages with
    offsets may specify `issue_order`. If any stage specifies a rank, the
    ranks of all N stages must form a permutation of 0 through N-1.
  }];
  let arguments = (ins Index:$trip_count, Variadic<Sched_Scalar>:$init_args);
  let results = (outs Variadic<Sched_Scalar>:$results);
  let regions = (region SizedRegion<1>:$body);
  let hasCustomAssemblyFormat = 1;
  let hasVerifier = 1;
  let hasRegionVerifier = 1;
}

def Sched_StageOp : Sched_Op<"stage", [
    HasParent<"PipelineOp">, IsolatedFromAbove, AttrSizedOperandSegments,
    SingleBlock, NoTerminator]> {
  let summary = "Isolated stage with explicit inputs and buffer accesses";
  let description = [{
    A stage is an isolated task executed once per logical pipeline iteration.
    Its body can use the logical iteration index and the values declared by
    its ports. It cannot capture other external values.

    `inputs` only accepts scalars. All memrefs used by the stage, including
    external addresses and pipeline-local scratch, must declare their
    accesses via `reads` and `writes`. List a read-modify-write buffer in
    both. Use a buffer for tensors and recover a tensor view in the stage.
    Buffers allocated inside the stage itself do not need ports.

    ```mlir
    sched.pipeline %iv in %n {
      sched.stage
        reads(%a : memref<?xi32>)
        writes(%a : memref<?xi32>)
        inputs(%step : i32) {
        %old = memref.load %a[%iv] : memref<?xi32>
        %new = arith.addi %old, %step : i32
        memref.store %new, %a[%iv] : memref<?xi32>
      }
    }
    ```

    A stage may yield scalar results. A scalar SSA dependency between stages
    requires matching offsets, including when one or more pipeline iter_args
    forward the value across iterations. Different offsets require a buffer
    declared in the producer's `writes` and the consumer's `reads`.

    Within one iteration the producer must precede the consumer in issue
    order. With explicit ranks the producer must have a smaller `issue_order`.
    Otherwise the stages issue in IR order. A loop-carried dependency does
    not constrain issue order within the current iteration.

    Each buffer in `reads` must have a Read effect in the body, and each
    buffer in `writes` must have a Write effect. All reads and writes must be
    declared. Effects in conditional regions count as possible
    accesses. An operation that only constructs a view contributes no data
    access. Effects through views count against the source buffer. An access
    through an `arith.select` of memrefs counts against both candidates. Buffers
    allocated in the stage are private to this check. Operations taking
    memrefs must expose their effects directly or through their regions.
    Accesses whose buffer origin cannot be verified are rejected.

    An `offset` of o places logical iteration i in issue round i + o.
    Active stages issue in textual order by default. In rounds where all
    stages are active and have explicit `issue_order` ranks, lower ranks
    issue first.

    Reordering must preserve dependencies on the underlying storage. The
    verifier checks reversed read/write and write/write accesses to the same
    SSA value. Choosing legal offsets requires accounting for cross-iteration
    dependencies. Proving that distinct ports cannot alias also requires
    further analysis.
  }];
  let arguments = (ins Variadic<Sched_Scalar>:$inputs,
                       Variadic<AnyMemRef>:$reads,
                       Variadic<AnyMemRef>:$writes,
                       OptionalAttr<ConfinedAttr<I64Attr, [IntNonNegative]>>:$offset,
                       OptionalAttr<ConfinedAttr<I64Attr, [IntNonNegative]>>:$issue_order);
  let results = (outs Variadic<Sched_Scalar>:$results);
  let regions = (region SizedRegion<1>:$body);
  let assemblyFormat = [{
    (`offset` $offset^)?
    (`issue_order` $issue_order^)?
    `` custom<StagePorts>($reads, type($reads), $writes, type($writes),
                         $inputs, type($inputs))
    (`->` `(` type($results)^ `)`)?
    `` custom<StageAttrs>(attr-dict)
    custom<StageBody>($body)
  }];
  let extraClassDeclaration = [{
    /// Return the external value corresponding to each entry block argument.
    ::llvm::SmallVector<::mlir::Value> getBodyBindings();

    /// Find the stage producing a scalar input, following forwarded iter_args.
    /// Returns null if the value has no producer in this pipeline.
    StageOp getScalarProducer(::mlir::Value input);
  }];
  let hasVerifier = 1;
  let hasRegionVerifier = 1;
  let hasCanonicalizeMethod = 1;
}

def Sched_YieldOp : Sched_Op<"yield", [
    Terminator, ParentOneOf<["PipelineOp", "StageOp"]>]> {
  let summary = "Return scalar values from a stage or pipeline";
  let arguments = (ins Variadic<Sched_Scalar>:$values);
  let assemblyFormat = "attr-dict ($values^ `:` type($values))?";
}

#endif // BISHENGIR_DIALECT_SCHEDULE_IR_SCHEDULEOPS_TD
