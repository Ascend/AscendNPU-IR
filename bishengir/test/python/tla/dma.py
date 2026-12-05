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
        gm = tla.buffer_type((64,), tla.uint32).to_ir()

        @func.FuncOp.from_py_func(gm, gm)
        def copy(src, dst):
            src, dst = (tla.Buffer(v, tla.uint32) for v in (src, dst))
            tile = tla.alloc((64,), tla.uint32)
            tla.load_gm_to_ub(src, tile)
            tla.store_ub_to_gm(tile, dst)

    assert module.operation.verify()
    lowering.run(module)
    assert module.operation.verify() and "llvm.func" in str(module)

with ir.Context(), ir.Location.unknown():
    module = ir.Module.create()
    with ir.InsertionPoint(module.body):

        @func.FuncOp.from_py_func(
            tla.buffer_type((16, 32), tla.float16).to_ir(),
            tla.buffer_type((16, 32), tla.float32).to_ir(),
            tla.buffer_type((16, 2), tla.int8).to_ir(),
            tla.buffer_type((16, 32), tla.dtype("fp8e4nv")).to_ir(),
        )
        def routes(gm_in, gm_out, scale, fp8):
            gm_in, gm_out, scale, fp8 = (
                tla.Buffer(v, t)
                for v, t in zip(
                    (gm_in, gm_out, scale, fp8),
                    (tla.float16, tla.float32, tla.int8, "fp8e4nv"),
                )
            )
            l1 = tla.alloc((2, 1, 16, 16), tla.float16, "l1")
            ub = tla.alloc((16, 32), tla.float16)
            ub_nz = tla.alloc((2, 1, 16, 16), tla.float16)
            l0a = tla.alloc((16, 32), tla.float16, "l0a")
            bias_l1 = tla.alloc((1, 32), tla.float32, "l1")
            bt = tla.alloc((1, 32), tla.float32, "bt")
            l0c = tla.alloc((2, 1, 16, 16), tla.float32, "l0c")
            scale_l1 = tla.alloc((1, 1, 16, 2), tla.int8, "l1")
            tla.load_gm_to_l1(gm_in, l1, tla.LoadGM2L1Params(l2_cache_ctrl=4))
            tla.load_gm_to_l1_mx_scale(scale, scale_l1)
            tla.copy_ub_to_l1(ub_nz, l1)
            tla.copy_l1_to_ub(l1, ub)
            tla.copy_l1_to_bt(bias_l1, bt)
            tla.copy_l1_to_l0(l1, l0a)
            l0b = tla.alloc((2, 1, 16, 16), tla.float16, "l0b")
            tla.copy_l1_to_l0(l1, l0b, tla.CopyL1ToL0Params(is_transpose=True))
            tla.store_l0c_to_gm(
                l0c, gm_out, tla.FixpipeL0C2GMParams(dma_mode=tla.FixpipeDMAMode.NZ2ND)
            )
            tla.copy_l0c_to_ub(
                l0c,
                ub,
                tla.FixpipeL0C2UBParams(
                    dma_mode=tla.FixpipeDMAMode.NZ2ND,
                    pre_quant=tla.FixpipePreQuantMode.F322F16,
                ),
            )
            tla.copy_l0c_to_l1(
                l0c,
                l1,
                tla.FixpipeL0C2L1Params(
                    pre_quant=tla.FixpipePreQuantMode.F322F16,
                ),
            )
            tla.set_ctrl(True, 0)
            tla.set_atomic(tla.AtomicKind.NONE, tla.float32)

            with raises(ValueError, "4-D NZ destination"):
                tla.load_gm_to_l1(fp8, tla.alloc((16, 32), fp8.dtype, "l1"))
            with raises(ValueError, "4D blocked"):
                tla.copy_l0c_to_ub(l0c, ub)
            with raises(TypeError, "dma_mode"):
                tla.copy_l0c_to_ub(l0c, ub_nz, tla.FixpipeL0C2UBParams(dma_mode=None))
            with raises(ValueError, "stride"):
                tla.copy_l0c_to_ub(l0c, tla.alloc((1, 256, 16, 16), tla.float32))

    assert module.operation.verify()
    assert str(module).count("hivm.hir.fixpipe") == 3
    assert "k_part_idx = 0" in str(module) and "k_part_loop = 1" in str(module)
