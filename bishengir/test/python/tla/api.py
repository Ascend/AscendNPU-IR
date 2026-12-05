# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#    http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# RUN: python3 %s

"""Foundation contracts, independent of hardware APIs and frontends."""

import sys

# Do not let this directory's math.py shadow the standard library.
sys.path.pop(0)

from contextlib import contextmanager
from dataclasses import FrozenInstanceError
from npuir import ir, tla
from npuir.dialects import arith, func
from npuir.passmanager import PassManager
from npuir.pipelines import tla as lowering


def rejects(call, error=TypeError, message=""):
    try:
        call()
    except error as exc:
        assert message in str(exc), exc
    else:
        raise AssertionError(f"expected {error.__name__}: {message}")


@contextmanager
def build_fn(name, types=()):
    with ir.Context(), ir.Location.unknown():
        module = ir.Module.create()
        with ir.InsertionPoint(module.body):
            fn = func.FuncOp(name, ([t.to_ir() for t in types], []))
        block = fn.add_entry_block()
        with ir.InsertionPoint(block):
            end = func.ReturnOp([])
        with ir.InsertionPoint(end):
            yield module, block.arguments
        assert module.operation.verify()


def constant(value, kind):
    type_ = kind.to_ir()
    if kind.is_floating():
        attr = ir.FloatAttr.get(type_, value)
    else:
        bits = kind.primitive_bitwidth
        value = (value + (1 << (bits - 1))) % (1 << bits) - (1 << (bits - 1))
        attr = ir.IntegerAttr.get(type_, value)
    return tla.Scalar(arith.ConstantOp(type_, attr).result, kind)


assert not any(
    name in sys.modules for name in ("npuir.tla._kernel", "triton", "torch")
)
assert not any(
    hasattr(tla, name) for name in ("from_ir", "buffer", "vector", "clear_cache", "ops")
)
assert tla.dtype("f32") == tla.dtype("float32") == tla.float32
assert hash(tla.dtype("fp32")) == hash(tla.float32)
gm, reg = tla.buffer_type((64,), tla.uint32), tla.vector_type(64, tla.uint32)
rejects(lambda: setattr(gm, "dtype", tla.int32), FrozenInstanceError)
for _ in range(2):
    with ir.Context(), ir.Location.unknown():
        assert str(gm.to_ir()) == "memref<64xi32>"
        assert str(reg.to_ir()) == "vector<64xi32>"
        assert ir.MemRefType(
            tla.buffer_type((), tla.int32).to_ir()
        ).get_strides_and_offset() == ([], 0)

with build_fn("memory", (gm, tla.uint32, reg)) as (module, args):
    src, value, vector = (
        tla.Buffer(args[0], tla.uint32),
        tla.Scalar(args[1], tla.uint32),
        tla.Vector(args[2], tla.uint32),
    )
    assert vector.handle == args[2] and vector.shape == (64,)
    for call in (
        lambda: tla.Buffer(args[0], tla.float32),
        lambda: tla.Scalar(args[0], tla.uint32),
        lambda: tla.Vector(args[2], tla.uint64),
        lambda: bool(value),
        lambda: bool(vector),
        lambda: tla.subview(args[0], (0,), (1,)),
    ):
        rejects(call)
    with ir.Context(), ir.Location.unknown():
        rejects(lambda: tla.Scalar(args[1], tla.uint32), message="physical type")
    tile = tla.alloc((64,), tla.uint32)
    assert tile.space == "ub" and tile.strides == (1,) and tile.offset == 0
    assert tla.reshape(tla.subview(tile, (0,), (32,)), (4, 8)).dtype == tla.uint32
    shifted = tla.view(src - value, (1,))
    subtraction = [
        op
        for op in module.body.operations[0].body.blocks[0].operations
        if op.operation.name == "arith.subi"
    ][-1]
    assert str(subtraction.result.type) == "index" and shifted.dtype == tla.uint32
    assert "unrealized_conversion_cast" not in str(module)
    rejects(lambda: tla.alloc((0,), tla.uint32), ValueError, "positive integers")
    rejects(lambda: tla.alloc((64,), tla.uint32, "gm"), ValueError, "kernel arguments")
    lowering.run(module)
    assert "llvm.func" in str(module)

# This protocol supplies state only; consumers own the actual IR regions.
with tla.build_context() as outer:
    try:
        with tla.build_context("cube") as inner:
            assert inner.core != outer.core and not inner.vector_function
            raise RuntimeError("restore parent")
    except RuntimeError:
        pass
    with tla.build_context(simd=True) as simd:
        assert simd.core == outer.core and simd.vector_function
    assert not outer.vector_function
for kwargs in ({"core": "cube", "simd": True}, {"core": "bad"}, {"simd": 1}):
    rejects(lambda: tla.build_context(**kwargs).__enter__(), ValueError)

with build_fn("scalar_rules"):
    for left, right, expected in (
        ("int8", "uint8", "uint8"),
        ("int16", "uint8", "int16"),
        ("float16", "bfloat16", "float32"),
        ("bfloat16", "float16", "float32"),
    ):
        result = constant(1, tla.dtype(left)) + constant(1, tla.dtype(right))
        assert result.dtype == tla.dtype(expected)
    u, i = constant(3, tla.uint32), constant(2, tla.int32)
    assert (u + 0.5).dtype == tla.float32
    for call in (
        lambda: u + True,
        lambda: u // i,
        lambda: u % i,
        lambda: constant(1, tla.dtype("fp8e4nv")) + 1,
    ):
        rejects(call)
    rejects(lambda: u / 0, ValueError, "nonzero")
    assert (-constant(0.0, tla.float32)).handle.owner.name == "arith.negf"

# MLIR folds the actual emitted arithmetic, providing a numeric oracle.
with ir.Context(), ir.Location.unknown():
    module = ir.Module.create()
    cases = (
        (lambda: constant(255, tla.uint8) + 1, 0),
        (lambda: constant(127, tla.int8) + 1, -128),
        (lambda: constant(-3, tla.int32) // 2, -1),
        (lambda: constant((1 << 64) - 1, tla.uint64) >> 1, (1 << 63) - 1),
    )
    for index, (expression, _) in enumerate(cases):
        with ir.InsertionPoint(module.body):
            fn = func.FuncOp(f"fold_{index}", ([], []))
        with ir.InsertionPoint(fn.add_entry_block()):
            value = expression()
            fn.attributes["function_type"] = ir.TypeAttr.get(
                ir.FunctionType.get([], [value.type])
            )
            func.ReturnOp([value.handle])
    PassManager.parse("builtin.module(canonicalize)").run(module.operation)
    for fn, (_, expected) in zip(module.body.operations, cases):
        result = list(fn.body.blocks[0].operations)[-1].operands[0]
        actual = ir.IntegerAttr(result.owner.attributes["value"]).value
        assert (int(bool(actual)) if str(result.type) == "i1" else actual) == expected
    assert module.operation.verify()
assert not any(
    name in sys.modules for name in ("npuir.tla._kernel", "triton", "torch")
)
