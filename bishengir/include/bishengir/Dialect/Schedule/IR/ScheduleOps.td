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

include "mlir/IR/OpAsmInterface.td"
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
       "getLoopSteps"]>]> {
  let summary = "Logical iteration domain for timed or untimed stages";
  let description = [{
    The body consists of one or more `sched.stage` operations. Each stage
    executes once per logical iteration in the range `[0, trip_count)`
    with unit step.

    All stages in a pipeline either specify an `offset` or omit it.
    Omitting offsets leaves the issue rounds unspecified. Only stages with
    offsets may specify `issue_order`. If any stage specifies a rank, the
    ranks of all N stages must form a permutation of 0 through N-1.
  }];
  let arguments = (ins Index:$trip_count);
  let regions = (region SizedRegion<1>:$body);
  let assemblyFormat = "$trip_count attr-dict-with-keyword $body";
  let hasVerifier = 1;
  let hasRegionVerifier = 1;
}

def Sched_StageOp : Sched_Op<"stage", [
    HasParent<"PipelineOp">, IsolatedFromAbove, AttrSizedOperandSegments,
    SingleBlock, NoTerminator,
    DeclareOpInterfaceMethods<OpAsmOpInterface, ["getAsmBlockArgumentNames"]>]> {
  let summary = "Isolated stage with explicit inputs and buffer accesses";
  let description = [{
    The block arguments are the stage's logical iteration index, followed
    by its scalar inputs, read buffers, and write buffers. A pipeline IV
    passed as a scalar input has the same value as the stage index.
    In this buffer form, the stage makes its outputs available through
    its `writes` operands. For a read-modify-write access, list the buffer
    once in each port list. Both block arguments refer to the same storage.

    Each buffer in `reads` must have a Read effect in the body, and each
    buffer in `writes` must have a Write effect. Each such effect on a port
    must also be declared. Effects in conditional regions count as possible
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
  let regions = (region SizedRegion<1>:$body);
  let assemblyFormat = [{
    (`offset` $offset^)?
    (`issue_order` $issue_order^)?
    `inputs` `(` ($inputs^ `:` type($inputs))? `)`
    `reads` `(` ($reads^ `:` type($reads))? `)`
    `writes` `(` ($writes^ `:` type($writes))? `)`
    attr-dict-with-keyword $body
  }];
  let hasVerifier = 1;
  let hasRegionVerifier = 1;
}

#endif // BISHENGIR_DIALECT_SCHEDULE_IR_SCHEDULEOPS_TD
