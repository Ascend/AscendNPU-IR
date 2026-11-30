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

from bishengir import ir
from bishengir.dialects import annotation, arith, ascend_dpx, func, gpu, hacc, hfusion
from bishengir.dialects import hivm, hivmave, linalg, math, memref, scope, vector

assert not hasattr(hivmave, "AddressSpace")
assert gpu.MappingId is not hivm.MappingId
assert vector.CombiningKind is not hivmave.CombiningKind
assert linalg.UnaryFn is not hfusion.UnaryFn
with ir.Context() as ctx, ir.Location.unknown():
    for factory, value, expected in (
        (hivm.AddressSpaceAttr, hivm.AddressSpace.UB, "#hivm.address_space<ub>"),
        (hivm.PipeAttr, hivm.PIPE.PIPE_ALL, "#hivm.pipe<PIPE_ALL>"),
        (hivmave.LoadDistAttr, hivmave.LoadDist.BRC_B32, "#ave.load_dist<BRC_B32>"),
        (hfusion.UnaryFnAttr, hfusion.UnaryFn.sqrt, "#hfusion.unary_fn<sqrt>"),
        (hacc.HACCFuncTypeAttr, hacc.HACCFuncType.HOST, "#hacc.function_kind<HOST>"),
        (
            annotation.EffectModeAttr,
            annotation.EffectMode.Read,
            "#annotation.effect_mode<read>",
        ),
        (
            ascend_dpx.AscendDPXVolatileOptionAttr,
            ascend_dpx.AscendDPXVolatileOption.VOLATILE,
            "#ascend_dpx.dpx_volatile_option<VOLATILE>",
        ),
    ):
        attr = factory.get(value, context=ctx)
        assert attr.context == ctx and str(attr) == expected, attr
        try:
            factory.get(str(value), context=ctx)
        except TypeError:
            pass
        else:
            raise AssertionError(f"{factory.__name__} accepted a string")

    module = ir.Module.create()
    i32 = ir.IntegerType.get_signless(32)
    gm_space = hivm.AddressSpaceAttr.get(hivm.AddressSpace.GM)
    ub_space = hivm.AddressSpaceAttr.get(hivm.AddressSpace.UB)
    gm = ir.MemRefType.get([64], i32, memory_space=gm_space)
    ub = ir.MemRefType.get([64], i32, memory_space=ub_space)
    vec = ir.VectorType.get([64], i32)
    pred = ir.VectorType.get([256], ir.IntegerType.get_signless(1))
    with ir.InsertionPoint(module.body):
        kernel = func.FuncOp("kernel", ([gm, gm], []))
        kernel.attributes["hacc.function_kind"] = hacc.HACCFuncTypeAttr.get(
            hacc.HACCFuncType.DEVICE
        )
        f32 = ir.F32Type.get()
        tensor = ir.RankedTensorType.get([4], f32)

        @func.FuncOp.from_py_func(tensor, tensor)
        def elemwise(src, dst):
            unary = hfusion.ElemwiseUnaryOp(
                result_tensors=[tensor],
                inputs=[src],
                outputs=[dst],
                fun=hfusion.UnaryFnAttr.get(hfusion.UnaryFn.sqrt),
            )
            block = unary.regions[0].blocks.append(f32, f32)
            with ir.InsertionPoint(block):
                linalg.YieldOp([math.SqrtOp(block.arguments[0])])
            return unary.results[0]

    with ir.InsertionPoint(kernel.add_entry_block()):
        src, dst = kernel.arguments
        a, b = memref.AllocOp(ub, [], []), memref.AllocOp(ub, [], [])
        hivm.LoadOp(None, src, a)
        hivm.VAddOp([], [a, a], [b])
        hivm.StoreOp(None, b, dst)
        hivm.CopyOp(None, a, b)
        hivm.SetFlagOp(set_pipe=hivm.PIPE.PIPE_V, wait_pipe=hivm.PIPE.PIPE_MTE2, static_event_id=hivm.EVENT.EVENT_ID0)
        hivm.WaitFlagOp(set_pipe=hivm.PIPE.PIPE_V, wait_pipe=hivm.PIPE.PIPE_MTE2, static_event_id=hivm.EVENT.EVENT_ID0)
        barrier = hivm.PipeBarrierOp(hivm.PIPE.PIPE_ALL)
        assert barrier.pipe == hivm.PipeAttr.get(hivm.PIPE.PIPE_ALL)
        annotation.MarkOp(a, [])
        ascend_dpx.ThreadIdXOp(i32)
        vf = scope.ScopeOp([])
        vf.attributes["hivm.vf_mode"] = hivm.VFModeAttr.get(hivm.VFMode.SIMD)
        vf.attributes["hivm.tcore_type"] = hivm.TCoreTypeAttr.get(hivm.TCoreType.VECTOR)
        with ir.InsertionPoint(vf.regions[0].blocks.append()):
            index = arith.ConstantOp(ir.IndexType.get(), 0)
            mask = hivmave.VFPgeOp(pred, hivmave.PgePattern.ALL)
            loaded = hivmave.VFLoadOp(vec, None, hivmave.LoadDist.BRC_B32, a, [index])
            value = hivmave.VFAddOp(vec, loaded.res, loaded.res, mask)
            hivmave.VFMaskedStoreOp(hivmave.StoreDist.NORM_B32, b, [index], mask, value)
            scope.ReturnOp([])
        func.ReturnOp([])
    assert module.operation.verify()
