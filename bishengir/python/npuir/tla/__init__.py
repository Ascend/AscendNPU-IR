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
from .memory import AddressSpace, alloc, reinterpret, reshape, subview, view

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
    "reinterpret",
    "reshape",
    "subview",
    "view",
]


# DMA and Cube.
from . import cube, dma
from .cube import MxFormat
from .dma import (
    AtomicKind,
    CopyL12BTParams,
    CopyL1ToL0Params,
    FixpipeDMAMode,
    FixpipeDualDstMode,
    FixpipeL0C2GMParams,
    FixpipeL0C2L1Params,
    FixpipeL0C2UBParams,
    FixpipePreQuantMode,
    FixpipePreReluMode,
    FixpipeSubBlock,
    L2CachePolicy,
    LoadGM2L1Mode,
    LoadGM2L1Params,
    LoadGM2UBParams,
    UnitFlagMode,
    copy_l0c_to_l1,
    copy_l0c_to_ub,
    copy_l1_to_bt,
    copy_l1_to_l0,
    copy_l1_to_ub,
    copy_ub_to_l1,
    load_gm_to_l1,
    load_gm_to_l1_mx_scale,
    load_gm_to_ub,
    set_atomic,
    set_ctrl,
    store_l0c_to_gm,
    store_ub_to_gm,
)

__all__ += [
    "cube",
    "dma",
    "MxFormat",
    "AtomicKind",
    "CopyL12BTParams",
    "CopyL1ToL0Params",
    "FixpipeDMAMode",
    "FixpipeDualDstMode",
    "FixpipeL0C2GMParams",
    "FixpipeL0C2L1Params",
    "FixpipeL0C2UBParams",
    "FixpipePreQuantMode",
    "FixpipePreReluMode",
    "FixpipeSubBlock",
    "L2CachePolicy",
    "LoadGM2L1Mode",
    "LoadGM2L1Params",
    "LoadGM2UBParams",
    "UnitFlagMode",
    "copy_l0c_to_l1",
    "copy_l0c_to_ub",
    "copy_l1_to_bt",
    "copy_l1_to_l0",
    "copy_l1_to_ub",
    "copy_ub_to_l1",
    "load_gm_to_l1",
    "load_gm_to_l1_mx_scale",
    "load_gm_to_ub",
    "set_atomic",
    "set_ctrl",
    "store_l0c_to_gm",
    "store_ub_to_gm",
]


# Scalar, synchronization and debugging.
from . import scalar, sync, debug
from .sync import sub_block_id
from .scalar import (
    PropagateNan,
    abs,
    cast,
    cdiv,
    clamp,
    fill,
    infinity,
    load,
    load_scalar,
    maximum,
    max_value,
    minimum,
    select,
    store_scalar,
)
from .debug import annotate_multi_buffer, assume, device_assert, device_print

where = select

__all__ += [
    "scalar",
    "sync",
    "debug",
    "sub_block_id",
    "PropagateNan",
    "abs",
    "cast",
    "cdiv",
    "clamp",
    "fill",
    "infinity",
    "load",
    "load_scalar",
    "maximum",
    "max_value",
    "minimum",
    "select",
    "where",
    "store_scalar",
    "annotate_multi_buffer",
    "assume",
    "device_assert",
    "device_print",
]


# SIMD and math.
from . import simd, math
from .math import compensated_rstd, sqrt, truncmod

__all__ += ["simd", "math", "compensated_rstd", "sqrt", "truncmod"]


# Independent kernel frontend.


def __dir__():
    return sorted(set(globals()) | set(__all__))

from ._fragment import FragmentResult, IRFragment, build_fragment
__all__ += ["FragmentResult", "IRFragment", "build_fragment"]

from ._language import constexpr, range, static_range, static_assert, program_id, num_programs
__all__ += ["constexpr", "range", "static_range", "static_assert", "program_id", "num_programs", "kernel", "jit", "lower"]


def __getattr__(name):
    if name in ("kernel", "jit"):
        from ._kernel import kernel
        globals().update(kernel=kernel, jit=kernel)
        return kernel
    if name == "lower":
        from ._frontend import lower
        globals()[name] = lower
        return lower
    raise AttributeError(name)
