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
"""Compile SIMD scopes, masks and loop-carried vectors through the frontend."""
import sys
sys.path.pop(0)
from npuir import ir, tla
from npuir.pipelines import tla as lowering

@tla.kernel
def vector_scale(src, dst, n):
    scratch = tla.alloc((64,), tla.float32)
    tla.load_gm_to_ub(tla.view(src, (64,)), scratch)
    with tla.scope.simd():
        mask = tla.simd.tail_mask(n)
        x = tla.simd.vlds(scratch[0])
        x = tla.simd.vmul(x, tla.simd.vdup(2.0, x.dtype), mask=mask)
        for i in tla.range(2):
            x = tla.simd.vadds(x, 1.0, mask=mask)
        tla.simd.vsts(scratch[0], x, mask=mask)
    tla.store_ub_to_gm(scratch, tla.view(dst, (64,)))

with ir.Context(), ir.Location.unknown():
    gm = tla.buffer_type((64,), tla.float32)
    module = vector_scale.module((gm, gm, tla.int32))
    lowering.run(module)
    assert module.operation.verify()
