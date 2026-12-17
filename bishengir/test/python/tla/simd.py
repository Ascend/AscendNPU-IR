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

from unittest import TestCase
from contextlib import contextmanager
from npuir import ir, tla
from npuir.dialects import func, hivm, scope as scope_ir
from npuir.pipelines import tla as lowering

raises = TestCase().assertRaisesRegex
s = tla.simd


@contextmanager
def vector_region():
    region = scope_ir.ScopeOp([])
    region.attributes["hivm.tcore_type"] = hivm.TCoreTypeAttr.get(hivm.TCoreType.VECTOR)
    region.attributes["hivm.func_core_type"] = hivm.TFuncCoreTypeAttr.get(
        hivm.TFuncCoreType.AIV
    )
    region.attributes["hivm.vf_mode"] = hivm.VFModeAttr.get(hivm.VFMode.SIMD)
    region.attributes["vector_mode"] = ir.StringAttr.get("vec")
    for name in ("no_inline", "outline", "hivm.vector_function"):
        region.attributes[name] = ir.UnitAttr.get()
    with ir.InsertionPoint(region.regions[0].blocks.append()), tla.build_context(
        "vector", simd=True
    ):
        yield
        scope_ir.ReturnOp([])


with ir.Context(), ir.Location.unknown():
    module = ir.Module.create()
    with ir.InsertionPoint(module.body):

        @func.FuncOp.from_py_func()
        def vector_scale():
            buf = tla.alloc((64,), tla.float32)
            with vector_region():
                mask = s.tail_mask(64)
                x = s.vlds(buf[0])
                x = s.vmul(x, s.vdup(2.0, tla.float32), mask=mask)
                x = s.vadds(x, 1.0, mask=mask)
                x = s.vmula(x, x, x, mask=mask)
                s.vsts(buf[0], s.vcadd(x), mask=mask)

    assert module.operation.verify()
    lowering.run(module)
    assert "llvm.func" in str(module)
    assert module.operation.verify()
with ir.Context(), ir.Location.unknown():
    module = ir.Module.create()
    with ir.InsertionPoint(module.body):

        @func.FuncOp.from_py_func()
        def simd_contracts():
            f32 = tla.alloc((256,), tla.float32)
            f16 = tla.alloc((256,), tla.float16)
            i32 = tla.alloc((64,), tla.int32)
            byte_view = tla.subview(tla.alloc((128,), tla.int8), (32,), (64,))
            with vector_region():
                f, u, h = (
                    s.vdup(2.0, tla.float32),
                    s.vdup(2, tla.uint32),
                    s.vdup(2, tla.uint16),
                )
                mask = s.pset(32)
                s.vshrs(u, 1)
                s.vdiv(u, u)
                value, carry = s.vaddc(u, u)
                s.vaddcs(u, value, carry)
                difference, borrow = s.vsubcs(u, value, carry, mask)
                assert difference.dtype == tla.uint32 and borrow.dtype == tla.int1
                assert s.vcgadd(h).dtype == tla.uint32
                s.pand(mask, mask)
                s.pst(byte_view[0], mask)
                s.pld(byte_view[0])
                half = s.vlds(f16[0])
                s.vextf(half, tla.float32)
                assert s.vcvt(half, tla.bfloat16).dtype == tla.bfloat16
                assert s.vcvt(f, tla.float16).dtype == tla.float16
                count = len(ir.InsertionPoint.current.block.operations)
                with raises(ValueError, "ROUND.R"):
                    s.vcvt(half, tla.bfloat16, round=s.ROUND.Z)
                with raises(ValueError, "PART.EVEN"):
                    s.vcvt(half, tla.bfloat16, part=s.PART.ODD)
                with raises(ValueError, "use vbitcast"):
                    s.vcvt(u, tla.uint16)
                assert len(ir.InsertionPoint.current.block.operations) == count
                signed = s.vbitcast(u, tla.int32)
                s.vpack(signed)
                s.vunpack(h, tla.uint32)
                s.vintlv(f, f)
                s.vsqz(u, mask)
                s.vgather(f32, u)
                s.vscatter(f, f32, u)
                with raises(ValueError, "use vld2"):
                    s.vlds(f16[0], dist=s.LOAD_DIST.DINTLV_B16)
                s.vld2(f16)
                s.vsstb(f, tla.alloc((4, 256), tla.float32), 16)
                s.membar("VST_VLD")
                s.vsts(i32[0], u)
                with raises(ValueError, "MODE.MERGING"):
                    s.vcpadd(f, mode=s.MODE.MERGING)

    assert module.operation.verify()

with ir.Context(), ir.Location.unknown():
    module = ir.Module.create()
    with ir.InsertionPoint(module.body):

        @func.FuncOp.from_py_func(tla.int32.to_ir(), tla.int32.to_ir())
        def native_vld2(index, offset):
            buf = tla.alloc((512,), tla.float32)
            with vector_region():
                even, odd = s.vld2(
                    buf[tla.Scalar(index, tla.int32)],
                    dist=s.LOAD_DIST.DINTLV_B32,
                    off=tla.Scalar(offset, tla.int32),
                )
                s.vsts(buf[0], even)
                s.vsts(buf[64], odd)

    assert module.operation.verify()
    text = str(module)
    assert text.count("ave.hir.vload <DINTLV_B32>") == 1
    assert "ave.unaligned_ub_access" in text
    assert "ave.hir.vdintlv" not in text
    assert "arith.addi" in text
    lowering.run(module)
    assert module.operation.verify()
