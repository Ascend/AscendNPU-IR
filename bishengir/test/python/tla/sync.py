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
