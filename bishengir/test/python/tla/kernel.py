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
"""Standalone entry specialization, helpers, control flow and pipeline compile."""
from __future__ import annotations
import sys
sys.path.pop(0)
from npuir import ir, tla
from npuir.pipelines import tla as lowering
from npuir.tla.memory import alloc

@tla.kernel
def copy_block(src, dst, BLOCK: tla.constexpr = 64, MANUAL: tla.constexpr = False):
    """Copy one block via UB."""
    buffer = alloc([BLOCK], dtype=tla.float32, space=tla.AddressSpace.UB)
    params = tla.LoadGM2UBParams(l2_cache_ctrl=tla.L2CachePolicy.NORMAL_LV)
    tla.load_gm_to_ub(src, buffer, params)
    if MANUAL:
        tla.sync.set_flag(tla.sync.PIPE.MTE2, tla.sync.PIPE.MTE3, 0)
        tla.sync.wait_flag(tla.sync.PIPE.MTE2, tla.sync.PIPE.MTE3, 0)
    tla.store_ub_to_gm(buffer, dst)


@tla.jit
def plus_one(x):
    return x + 1


@tla.kernel
def scalar_control(output, limit):
    value = 0
    for _ in tla.static_range(2):
        value = plus_one(value)
    for index in tla.range(limit):
        if index < 2:
            value += 2
        else:
            value += 3
    while value < limit:
        value += 1
    ok = tla.select(value > 0, value, 0)
    tla.store_scalar(output, ok)


@tla.kernel
def pipeline_conditionals(src, dst, limit):
    tile = tla.alloc((64,), tla.uint32)
    for i in tla.pipeline(2):
        with tla.scope.vector.task("work", stage=0):
            tla.load_gm_to_ub(src, tile)
            current = tla.load_scalar(tla.subview(tile, (0,), (1,)))
            selected = current if limit > 0 and limit < 8 else 0
            computed = selected + 1 if limit > 0 else selected + 2
            tla.store_scalar(tla.subview(tile, (0,), (1,)), computed)
            tla.store_ub_to_gm(tile, dst)

with ir.Context(), ir.Location.unknown():
    gm = tla.buffer_type((64,), tla.float32)
    for manual in (False, True):
        module = copy_block.module((gm, gm), MANUAL=manual)
        lowering.run(module)
        assert module.operation.verify()

    output = tla.buffer_type((1,), tla.int32)
    module = scalar_control.module((output, tla.int32))
    lowering.run(module)
    assert module.operation.verify()

    gm = tla.buffer_type((64,), tla.uint32)
    module = pipeline_conditionals.module((gm, gm, tla.int32))
    lowering.run(module)
    assert module.operation.verify()
