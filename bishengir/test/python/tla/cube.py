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
from unittest import TestCase

raises = TestCase().assertRaisesRegex

with ir.Context(), ir.Location.unknown():
    module = ir.Module.create()
    with ir.InsertionPoint(module.body):

        @func.FuncOp.from_py_func()
        def matrix_ops():
            with tla.build_context("cube"):
                a = tla.alloc((16, 32), tla.float16, "l1")
                b = tla.alloc((32, 16), tla.float16, "l1")
                out = tla.alloc((16, 16), tla.float32, "l0c")
                tla.cube.mmad(a, b, out, clear_accum=True)
                scale = tla.alloc((16, 1), tla.int8, "l1")
                with raises(TypeError, "8-bit integer payloads"):
                    tla.cube.mmad_mx(a, b, scale, scale, out)
                a0 = tla.alloc((2, 1, 16, 16), tla.float16, "l0a")
                b0 = tla.alloc((2, 1, 16, 16), tla.float16, "l0b")
                c0 = tla.alloc((1, 1, 16, 16), tla.float32, "l0c")
                tla.cube.mmad_l0(a0, b0, c0, m=16, n=16, k=32)
                mx_a = tla.alloc((16, 32), tla.int8, "l1")
                mx_b = tla.alloc((32, 16), tla.int8, "l1")
                tla.cube.mmad_mx(
                    mx_a,
                    mx_b,
                    scale,
                    scale,
                    c0,
                    format_a=tla.MxFormat.E4M3,
                    format_b=tla.MxFormat.E4M3,
                )

    assert module.operation.verify()
    assert all(name in str(module) for name in ("mmadL1", "mmadL0", "mmadmxL1"))
