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

        @func.FuncOp.from_py_func(tla.uint32.to_ir())
        def synchronization(identifier):
            identifier = tla.Scalar(identifier, tla.uint32)
            with tla.build_context() as outer:
                try:
                    with tla.build_context("cube") as inner:
                        tla.sync.set_flag(tla.sync.PIPE.M, tla.sync.PIPE.F, identifier)
                        tla.sync.wait_flag(tla.sync.PIPE.M, tla.sync.PIPE.F, identifier)
                        tla.sync.block_set_flag(tla.sync.MODE.BLOCK, tla.sync.PIPE.M, 0)
                        tla.sync.block_wait_flag(
                            tla.sync.MODE.BLOCK, tla.sync.PIPE.M, 0
                        )
                        raise RuntimeError("restore parent")
                except RuntimeError:
                    pass
                tla.sync.barrier(tla.sync.PIPE.ALL)
                tla.sync.mutex_lock(0, tla.sync.PIPE.V)
                tla.sync.mutex_unlock(0, tla.sync.PIPE.V)
                tla.sync.sync_all(False)
                assert tla.sub_block_id().dtype == tla.int64

    assert module.operation.verify()

with ir.Context(), ir.Location.unknown():
    module = ir.Module.create()
    with ir.InsertionPoint(module.body):
        gm_i8 = tla.buffer_type((None,), tla.int8).to_ir()

        @func.FuncOp.from_py_func(gm_i8, tla.uint32.to_ir())
        def pbarrier(barrier_buf, dynamic_threshold):
            dynamic_threshold = tla.Scalar(dynamic_threshold, tla.uint32)
            barrier_buf = tla.Buffer(barrier_buf, tla.int8)
            with tla.build_context():
                bars = tla.sync.create_pbarriers(barrier_buf, 4)
                assert bars.dtype == tla.int32

                tla.sync.pbarrier_arrive(bars, 0)
                tla.sync.pbarrier_arrive(bars, 0)

                tla.sync.pbarrier_wait(bars, 0, 2)
                ready = tla.sync.pbarrier_try_wait(bars, 0, 2)
                assert ready.dtype == tla.int1

                ready = tla.sync.pbarrier_try_wait(bars, 0, dynamic_threshold)
                assert ready.dtype == tla.int1

                with raises(ValueError, "threshold must be in"):
                    tla.sync.pbarrier_wait(bars, 0, 0)
                with raises(ValueError, "threshold must be in"):
                    tla.sync.pbarrier_wait(bars, 0, -1)
                with raises(ValueError, "threshold must be in"):
                    tla.sync.pbarrier_wait(bars, 0, 1 << 32)
                with raises(TypeError, "threshold must be an integer scalar"):
                    tla.sync.pbarrier_wait(bars, 0, "oops")

    assert module.operation.verify()
