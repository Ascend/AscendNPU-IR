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

"""TLA Python operation builders with logical types and explicit SSA values."""

# Core types and memory.
from . import memory
from ._scope import build_context, experimental, pipeline, scope
from ._types import (
    dtype,
    buffer_type,
    vector_type,
    bfloat16,
    float16,
    float32,
    float64,
    int1,
    int8,
    int16,
    int32,
    int64,
    uint8,
    uint16,
    uint32,
    uint64,
)
from ._values import Scalar, Buffer, Vector, BufferAccess
from .memory import AddressSpace, alloc, reshape, subview, view

__all__ = [
    "memory",
    "build_context",
    "experimental",
    "pipeline",
    "scope",
    "dtype",
    "buffer_type",
    "vector_type",
    "bfloat16",
    "float16",
    "float32",
    "float64",
    "int1",
    "int8",
    "int16",
    "int32",
    "int64",
    "uint8",
    "uint16",
    "uint32",
    "uint64",
    "Scalar",
    "Buffer",
    "Vector",
    "BufferAccess",
    "AddressSpace",
    "alloc",
    "reshape",
    "subview",
    "view",
]


# DMA and Cube.


# Scalar, synchronization and debugging.


# SIMD and math.


# Independent kernel frontend.


def __dir__():
    return sorted(set(globals()) | set(__all__))
