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
"""SSBUF layout, aliasing, volatile accesses, and allocation limits."""
import sys

sys.path.pop(0)
from unittest import TestCase
from npuir import ir, tla
from npuir.pipelines import tla as lowering


@tla.kernel
def votes():
    words = tla.alloc((128,), tla.uint32, space="ssbuf")
    pairs = tla.reinterpret(words, tla.uint64)
    tla.static_assert(pairs.shape == (64,))
    tla.static_assert(pairs.dtype == tla.uint64)
    with tla.scope.vector():
        tla.store_scalar(tla.subview(words, (2,), (1,)), 7)
        tla.store_scalar(tla.subview(words, (3,), (1,)), 9)
    with tla.scope.cube():
        pair = tla.subview(pairs, (1,), (1,))
        # Both observations survive even when their results are unused.
        tla.load_scalar(pair)
        tla.load_scalar(pair)


@tla.kernel
def layout(count: tla.constexpr):
    with tla.scope.cube():
        tla.alloc((1,), tla.int32, tla.AddressSpace.SSBUF)
    with tla.scope.vector():
        words = tla.alloc((2, 4), tla.int32, "ssbuf")
        pairs = tla.reinterpret(words, tla.int64)
        tla.static_assert(pairs.shape == (2, 2))
        restored = tla.reinterpret(pairs, tla.int32)
        tla.static_assert(restored.shape == words.shape)
        tla.alloc((count,), tla.int64, "ssbuf")


@tla.kernel
def reserve(count: tla.constexpr):
    tla.alloc((count,), tla.int32, "ssbuf")


raises = TestCase().assertRaisesRegex
with ir.Context(), ir.Location.unknown():
    module = votes.module(())
    text = str(module)
    assert "memref.alloc" not in text
    assert text.count("hivm.hir.pointer_cast") == 2
    assert text.count("memref_ext.load volatile") == 2
    assert text.count("memref_ext.store volatile") == 2
    lowering.run(module)
    assert module.operation.verify()
    assert "memref_ext." not in str(module)
    kernels = {
        op.attributes["sym_name"].value: str(op)
        for op in module.body.operations
        if op.operation.name == "llvm.func"
    }
    cube = kernels["votes_mix_aic"]
    vector = kernels["votes_mix_aiv"]
    assert cube.count("llvm.load volatile") == 2 and "llvm.store" not in cube
    assert vector.count("llvm.store volatile") == 2 and "llvm.load" not in vector
    assert "!llvm.ptr<11> -> i64" in cube
    assert "i32, !llvm.ptr<11>" in vector

    # 4 bytes, 28 bytes padding, 32 aliased bytes, then the remaining 3008.
    module = layout.module((), count=376)
    text = str(module)
    for offset in (0, 32, 64):
        assert f"arith.constant {offset} : i64" in text
    with raises(ValueError, "3072"):
        layout.module((), count=377)
    with raises(ValueError, "1024"):
        reserve.module((), count=257)
    reserve.module((), count=256)
