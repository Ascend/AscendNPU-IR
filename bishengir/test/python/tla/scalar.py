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

import sys

# Do not let this directory's math.py shadow the standard library.
sys.path.pop(0)

from npuir import ir, tla
from npuir.dialects import func
from npuir.pipelines import tla as lowering
from unittest import TestCase

raises = TestCase().assertRaisesRegex

with ir.Context(), ir.Location.unknown():
    module = ir.Module.create()
    with ir.InsertionPoint(module.body):

        @func.FuncOp.from_py_func(
            tla.buffer_type((1,), tla.uint32).to_ir(),
            tla.uint32.to_ir(),
            tla.int1.to_ir(),
        )
        def scalar_ops(dst, value, predicate):
            dst = tla.Buffer(dst, tla.uint32)
            value, predicate = tla.Scalar(value, tla.uint32), tla.Scalar(
                predicate, tla.int1
            )
            tile = tla.alloc((16,), tla.uint32)
            first = tla.subview(tile, (0,), (1,))
            count = len(ir.InsertionPoint.current.block.operations)
            with raises(TypeError, "bypass_dcache"):
                tla.load_scalar(first, bypass_dcache=1)
            with raises(TypeError, "bypass_dcache"):
                tla.store_scalar(first, value, bypass_dcache=1)
            assert len(ir.InsertionPoint.current.block.operations) == count
            tla.fill(tile, value)
            loaded = tla.load_scalar(first)
            tla.store_scalar(first, tla.cast(1, tla.int32))
            tla.store_scalar(
                first, tla.select(predicate, tla.maximum(tla.cdiv(loaded, 2), 1), value)
            )
            tla.store_scalar(dst, tla.load(first[0]))
            tla.load_scalar(dst, bypass_dcache=False)
            tla.store_scalar(dst, value, bypass_dcache=False)

    assert module.operation.verify()
    assert str(module).count("disableDCache = 0 : i32") == 1
    lowering.run(module)
    assert module.operation.verify() and "llvm.func" in str(module)

with ir.Context(), ir.Location.unknown():
    module = ir.Module.create()
    with ir.InsertionPoint(module.body):

        @func.FuncOp.from_py_func(tla.float32.to_ir(), tla.float64.to_ir())
        def contracts(value, wide):
            value, wide = tla.Scalar(value, tla.float32), tla.Scalar(wide, tla.float64)
            half = tla.cast(value, tla.float16)
            tla.store_scalar(tla.alloc((1,), tla.float16), value)
            tla.maximum(value, value, tla.PropagateNan.ALL)
            tla.minimum(value, value, tla.PropagateNan.NONE)
            tla.cdiv(tla.cast(-4, tla.int32), 3)
            with raises(ValueError, "propagate_nan"):
                tla.maximum(value, value, "ALL")
            with raises(TypeError, "float16"):
                tla.maximum(half, half)
            with raises(TypeError, "fp64"):
                tla.abs(wide)
            with raises(TypeError, "boolean"):
                tla.select(tla.cast(1, tla.int32), value, value)

    assert module.operation.verify()
    text = str(module)
    assert all(
        op in text
        for op in ("arith.truncf", "arith.maximumf", "arith.minnumf", "arith.ceildivsi")
    )
    assert "disableDCache" not in text
    lowering.run(module)
    assert module.operation.verify()
