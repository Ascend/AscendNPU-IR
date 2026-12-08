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

with ir.Context(), ir.Location.unknown():
    module = ir.Module.create()
    module.operation.attributes["hivm.module_core_type"] = ir.Attribute.parse(
        "#hivm.module_core_type<AIV>"
    )
    with ir.InsertionPoint(module.body):

        @func.FuncOp.from_py_func(tla.int1.to_ir())
        def diagnostics(condition, *, func_op):
            # The debug-data pass expects a device function.
            func_op.attributes["hacc.function_kind"] = ir.Attribute.parse(
                "#hacc.function_kind<DEVICE>"
            )
            func_op.attributes["hivm.func_core_type"] = ir.Attribute.parse(
                "#hivm.func_core_type<AIV>"
            )
            condition = tla.Scalar(condition, tla.int1)
            tile = tla.alloc((16,), tla.float32)
            tla.fill(tile, 0.0)
            tla.assume(condition)
            tla.device_assert(condition, "invalid input")
            tla.device_print("tile", tile[0])
            tla.annotate_multi_buffer(tile, 2)

    assert module.operation.verify()
    assert (
        "hivm.multi_buffer" in str(module) and str(module).count("hivm.hir.debug") == 2
    )
    lowering.run(module)
    assert module.operation.verify() and "print_arg_idx" in str(module)
