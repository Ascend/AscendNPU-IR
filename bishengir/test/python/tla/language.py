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
"""Generated-source style entry, unsigned types, and launch bindings."""
import sys
sys.path.pop(0)
from npuir import ir, tla

assert 'npuir.tla._frontend' not in sys.modules


@tla.kernel
def unsigned_select(out, a, b, LIMIT: tla.constexpr = 32):
    assert True
    count = tla.num_programs(0)
    index = tla.program_id(0)
    result = a + 1 if a < b else b - 1
    if index < count and index < LIMIT:
        tla.store_scalar(out, result)


with ir.Context(), ir.Location.unknown():
    types = (tla.buffer_type((1,), tla.uint32), tla.uint32, tla.uint32)
    module = unsigned_select.module(types, target='Ascend950')
    assert module.operation.verify()
    text = str(module)
    assert 'ult' in text and 'arith.select' in text
    assert tla.lower(unsigned_select, types).operation.verify()

assert 'triton' not in sys.modules and 'torch' not in sys.modules
print('language contracts passed')


@tla.kernel
def invalid_assert():
    assert False, "static failure"

with ir.Context(), ir.Location.unknown():
    try:
        invalid_assert.module(())
    except AssertionError as error:
        assert "static failure" in str(error)
    else:
        raise AssertionError("false assertion accepted")
