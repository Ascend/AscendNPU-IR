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

# Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in
# all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.
# Adapted from the Triton-Ascend TLA fragment bridge.

"""Typed TLA fragments for frontends with independently linked MLIR bindings."""

from dataclasses import dataclass
from enum import Enum

from .. import ir
from ..dialects import scf
from ._scope import build_context
from ._types import buffer_type, dtype, vector_type
from ._values import Buffer, Scalar, Vector


@dataclass(frozen=True)
class FragmentResult:
    """An exported SSA result and its context-independent logical type."""

    index: int
    type: dtype | buffer_type | vector_type


@dataclass(frozen=True)
class IRFragment:
    """Transport IR and a result tree containing FragmentResult references."""

    ir: str
    result: object
    target: str | None = None


def _collect(value, values):
    if isinstance(value, Scalar):
        type_ = value.dtype
    elif isinstance(value, Vector):
        type_ = vector_type(value.shape[0], value.dtype)
    elif isinstance(value, Buffer):
        type_ = buffer_type(
            value.shape, value.dtype, value.space, value.strides, value.offset
        )
    elif isinstance(value, (tuple, list)):
        return type(value)(_collect(item, values) for item in value)
    elif value is None or isinstance(value, (bool, int, float, str, Enum)):
        return value
    else:
        raise TypeError("fragment results require typed TLA values or literals")
    values.append(value.handle)
    return FragmentResult(len(values) - 1, type_)


def build_fragment(
    build, *, context=None, target=None, core="vector", simd=False, in_scope=False
):
    """Build a typed fragment without exposing native MLIR objects to its consumer.

    ``build(argument)`` emits TLA operations and returns Scalar/Buffer/Vector
    values, Python literals/enums, or nested tuples/lists of these. The supplied
    ``argument(physical_type)`` adds an input in encounter order and returns an
    MLIR Value to wrap with Scalar/Buffer/Vector and an explicit logical dtype.
    ``physical_type`` may be assembly text or a Type in this context.
    ``in_scope`` describes an enclosing frontend scope for diagnostic restrictions.

    The caller may reuse ``context`` for a compilation. The returned fragment
    retains no Context, Type or Value. Its target must match the importer target. Its execute_region block is an interchange
    envelope with explicit block arguments and yields; the destination importer
    must bind those arguments, splice the body and map the yielded values. It
    is not a standalone operation to run through a compilation pipeline.
    """
    with context or ir.Context(), ir.Location.unknown():
        module = ir.Module.create()
        if target is not None:
            module.operation.attributes["hacc.target"] = ir.Attribute.parse(
                f'#hacc.target<{ir.StringAttr.get(target)}>'
            )
        with ir.InsertionPoint(module.body):
            envelope = scf.ExecuteRegionOp([])
        block = envelope.regions[0].blocks.append()
        values = []

        def argument(physical_type):
            if isinstance(physical_type, str):
                physical_type = ir.Type.parse(physical_type)
            return block.add_argument(physical_type, ir.Location.current)

        with ir.InsertionPoint(block), build_context(
            core=core, simd=simd, in_scope=in_scope
        ):
            result = _collect(build(argument), values)
            scf.YieldOp(values)
        return IRFragment(
            envelope.operation.get_asm(
                print_generic_op_form=True, use_local_scope=True
            ),
            result,
            target,
        )
