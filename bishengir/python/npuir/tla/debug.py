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

"""TLA device diagnostics and compiler hints."""

from .. import ir
from ..dialects import annotation, hivm, llvm
from ._scope import _active_scope
from ._types import AddressSpace, _space_attr
from .memory import subview
from ._values import (
    _memref,
    Buffer,
    BufferAccess,
    _cast,
    _condition,
    _handle,
    _scalar_dtype,
)

__all__ = ["annotate_multi_buffer", "assume", "device_assert", "device_print"]


def assume(cond):
    llvm.AssumeOp(_condition(cond))


def annotate_multi_buffer(buf, versions):
    if type(versions) is not int or versions < 1:
        raise ValueError("buffer versions must be a positive int")
    if versions == 1:
        return
    if _memref(buf).memory_space in (None, _space_attr(AddressSpace.GM)):
        raise ValueError("automatic buffer rotation requires a core-local buffer")
    mark = annotation.MarkOp(_handle(buf), [])
    mark.operation.attributes["hivm.multi_buffer"] = ir.IntegerAttr.get(
        ir.IntegerType.get_signless(32), versions
    )


def device_print(prefix, *args, hex=False):
    active = _active_scope()
    if active is not None and active.in_scope:
        raise RuntimeError("tla.device_print is unavailable inside tla.scope")
    if not isinstance(prefix, str) or type(hex) is not bool:
        raise TypeError("device_print requires a string prefix and bool hex flag")
    for value in args:
        if isinstance(value, BufferAccess):
            value = subview(value.buffer, value.indices, (1,) * len(value.indices))
        if isinstance(value, Buffer) and ir.MemRefType.isinstance(value.type):
            space = ir.MemRefType(value.type).memory_space
            if space not in (
                None,
                _space_attr(AddressSpace.GM),
                _space_attr(AddressSpace.UB),
            ):
                raise ValueError("device_print supports only GM and UB buffers")
        else:
            value = _cast(value, _scalar_dtype(value))
        hivm.DebugOp("print", prefix, hex, _handle(value))


def device_assert(cond, msg=""):
    if not isinstance(msg, str):
        raise TypeError("device_assert message must be a string")
    hivm.DebugOp("assert", msg, False, _condition(cond))
