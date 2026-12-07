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

sys.path.pop(0)  # Do not shadow the standard library with math.py.

import gc
from npuir import ir, tla


def arithmetic(argument):
    scalar = tla.Scalar(argument("i32"), tla.uint32)
    vector = tla.Vector(argument("vector<64xi32>"), tla.uint32)
    tile = tla.Buffer(
        argument(tla.buffer_type((32,), tla.uint32, "ub", (2,), 5).to_ir()),
        tla.uint32,
    )
    return scalar + 1, tla.simd.vadd(vector, vector), tile, (None, 7, [True])


context = ir.Context()
fragment = tla.build_fragment(arithmetic, context=context, simd=True)
scalar, vector, tile, literals = fragment.result
assert scalar == tla.FragmentResult(0, tla.uint32)
assert vector == tla.FragmentResult(1, tla.vector_type(64, tla.uint32))
assert tile == tla.FragmentResult(2, tla.buffer_type((32,), tla.uint32, "ub", (2,), 5))
assert literals == (None, 7, [True])
assert '"scf.yield"' in fragment.ir and "vector<64xi32>" in fragment.ir

# No input, no result, and contexts independent from one another.
empty = tla.build_fragment(lambda argument: None)
assert empty.result is None
assert '"scf.yield"()' in empty.ir
printed = tla.build_fragment(
    lambda argument: tla.device_print("value", tla.cast(1, tla.int32))
)
assert "hivm.hir.debug" in printed.ir
try:
    tla.build_fragment(lambda argument: tla.device_print("value", 1), in_scope=True)
except RuntimeError as error:
    assert "inside tla.scope" in str(error)
else:
    raise AssertionError("printing inside a scope was accepted")
targeted = tla.build_fragment(arithmetic, simd=True, target="Ascend950")
assert targeted.target == "Ascend950"
other = tla.build_fragment(arithmetic, simd=True)
assert other == fragment

# Bare values cannot escape and lose their logical signedness.
try:
    tla.build_fragment(lambda argument: argument("i32"), context=context)
except TypeError as error:
    assert "typed TLA values" in str(error)
else:
    raise AssertionError("a bare MLIR Value escaped")


# A failed callback must restore insertion/scope state for the next fragment.
def fail(argument):
    argument("i32")
    raise RuntimeError("callback failed")


try:
    tla.build_fragment(fail, context=context, simd=True)
except RuntimeError as error:
    assert str(error) == "callback failed"
else:
    raise AssertionError("callback error was swallowed")
assert tla.build_fragment(arithmetic, context=context, simd=True) == fragment
assert not any(name in sys.modules for name in ("triton", "torch"))
del context
gc.collect()
assert ir.Context._get_live_count() == 0
print("FRAGMENT API PASS")
