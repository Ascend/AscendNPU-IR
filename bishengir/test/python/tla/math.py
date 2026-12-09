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
from npuir.dialects import func, hivm, scope as scope_ir
from npuir.pipelines import tla as lowering
from contextlib import contextmanager


@contextmanager
def vector_region():
    # External consumers own regions; build_context only supplies their semantics.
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

        @func.FuncOp.from_py_func(tla.float32.to_ir(), tla.int32.to_ir())
        def math_ops(value, integer):
            value, integer = tla.Scalar(value, tla.float32), tla.Scalar(
                integer, tla.int32
            )
            tla.sqrt(value)
            tla.truncmod(integer, 2)
            buffer = tla.alloc((64,), tla.float32)
            with vector_region():
                values = tla.simd.vlds(buffer[0])
                result = tla.compensated_rstd(values, 3072, 1e-5)
                tla.simd.vsts(buffer[0], result)

    assert module.operation.verify()
    lowering.run(module)
    assert module.operation.verify() and "llvm.func" in str(module)
