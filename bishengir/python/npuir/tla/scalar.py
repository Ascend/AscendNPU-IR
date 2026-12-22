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

"""TLA scalar operations lowered through arith, math and memref."""

from enum import Enum

from .. import ir
from ..dialects import arith, hivm, math, memref, memref_ext
from ._common import _bool
from ._scope import _outside_simd
from ._types import (
    AddressSpace,
    _float_max,
    _integer_range,
    _row_major,
    _space_attr,
    _ssbuf_width,
    dtype as _dtype,
)
from ._values import (
    Scalar,
    BufferAccess,
    _cast,
    _constant,
    _handle,
    _index,
    _is_pointer,
    _pair,
    _scalar_dtype,
    _public_kind,
    _scalar_cast,
    _memref,
    _literal,
    _select,
)
from .memory import subview, view

__all__ = [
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
    "store_scalar",
]


class PropagateNan(Enum):
    NONE = 0
    ALL = 1


def cast(input, dtype, fp_downcast_rounding=None, bitcast=False):
    """Explicitly convert a scalar, including narrowing and signedness changes."""
    return _scalar_cast(input, dtype, fp_downcast_rounding, bitcast)


def _scalar_buffer(buf, bypass_dcache):
    _bool(bypass_dcache, "bypass_dcache")
    type_ = _memref(buf)
    if type_.memory_space not in (
        None,
        _space_attr(AddressSpace.GM),
        _space_attr(AddressSpace.UB),
        _space_attr(AddressSpace.SSBUF),
    ):
        raise TypeError("scalar memory access expects a GM, UB or SSBUF buffer")
    if any(dim != 1 for dim in type_.shape):
        raise ValueError("scalar memory access requires every extent to be 1")
    element = buf.dtype
    if buf.space == "ssbuf":
        _ssbuf_width(element)
    if element.primitive_bitwidth % 8 or element.is_fp8():
        raise TypeError("scalar memory access requires a byte-addressable scalar dtype")
    return type_


def _scalar_dcache(op, buf, bypass_dcache):
    if buf.space == "gm" and bypass_dcache:
        op.operation.attributes["disableDCache"] = ir.IntegerAttr.get(
            ir.IntegerType.get_signless(32), 0
        )


def load_scalar(buf, *, bypass_dcache=True) -> Scalar:
    _outside_simd("load_scalar")
    type_ = _scalar_buffer(buf, bypass_dcache)
    indices = [_index(0)] * type_.rank
    if buf.space == "ssbuf":
        op = memref_ext.LoadOp(_handle(buf), indices, volatile_=True)
    else:
        op = memref.LoadOp(_handle(buf), indices)
        _scalar_dcache(op, buf, bypass_dcache)
    return Scalar(op.result, buf.dtype)


def load(ptr) -> Scalar:
    """Load one byte-addressable scalar from a GM pointer."""
    if isinstance(ptr, BufferAccess):
        return load_scalar(subview(ptr.buffer, ptr.indices, (1,) * len(ptr.indices)))
    if not _is_pointer(ptr):
        raise TypeError("tla.load expects a scalar GM pointer")
    return load_scalar(view(ptr, (1,)))


def _storage_value(value, kind):
    if isinstance(value, Scalar):
        if value.dtype != kind:
            raise TypeError(
                "stored scalar dtype must match the buffer; use an explicit cast"
            )
        return value.handle
    return _literal(value, kind).handle


def store_scalar(buf, value, *, bypass_dcache=True):
    _outside_simd("store_scalar")
    type_ = _scalar_buffer(buf, bypass_dcache)
    value = (
        cast(value, buf.dtype)
        if _scalar_dtype(value) != buf.dtype
        else _cast(value, buf.dtype)
    )
    indices = [_index(0)] * type_.rank
    if buf.space == "ssbuf":
        memref_ext.StoreOp(value.handle, _handle(buf), indices, volatile_=True)
    else:
        op = memref.StoreOp(value.handle, _handle(buf), indices)
        _scalar_dcache(op, buf, bypass_dcache)


def fill(dst, value):
    type_ = _memref(dst)
    if type_.memory_space != _space_attr(AddressSpace.UB):
        raise ValueError("tla.fill expects a UB buffer")
    strides, offset = type_.get_strides_and_offset()
    if (
        not type_.has_static_shape
        or tuple(strides) != _row_major(type_.shape)
        or offset
    ):
        raise ValueError(
            "tla.fill expects a contiguous row-major buffer with zero offset"
        )
    kind = dst.dtype
    if kind not in ("bf16", "f16", "f32", "i8", "i16", "i32", "ui8", "ui16", "ui32"):
        raise ValueError(f"tla.fill does not support {kind}")
    if type(value) is bool or (kind.is_int() and _scalar_dtype(value).is_floating()):
        raise TypeError(
            "tla.fill cannot convert this value to the destination element type"
        )
    value = _storage_value(value, dst.dtype)
    hivm.VBrcOp([], value, _handle(dst), broadcast_dims=ir.DenseI64ArrayAttr.get([]))


def select(condition, true_value, false_value):
    _outside_simd("select")
    _public_kind(true_value)
    _public_kind(false_value)
    return _select(condition, true_value, false_value)


def abs(x):
    _outside_simd("abs")
    kind = _public_kind(x)
    if kind.is_floating() and kind not in ("f16", "f32"):
        raise TypeError(f"tla.abs does not support {kind.name}")
    value = _cast(x, kind)
    if kind.is_int_unsigned():
        return value
    return Scalar(
        (math.AbsIOp if kind.is_int() else math.AbsFOp)(value.handle).result, kind
    )


def _extrema(a, b, propagate_nan, largest):
    if not isinstance(propagate_nan, PropagateNan):
        raise ValueError(f"unexpected propagate_nan {propagate_nan!r}")
    if any(_public_kind(value) == "f16" for value in (a, b)):
        raise TypeError("scalar minimum/maximum do not support float16")
    a, b, kind = _pair(a, b)
    if kind.is_floating():
        if propagate_nan is PropagateNan.ALL:
            op = arith.MaximumFOp if largest else arith.MinimumFOp
        else:
            op = arith.MaxNumFOp if largest else arith.MinNumFOp
    elif kind.is_int_unsigned():
        op = arith.MaxUIOp if largest else arith.MinUIOp
    else:
        op = arith.MaxSIOp if largest else arith.MinSIOp
    return Scalar(op(a, b).result, kind)


def maximum(a, b, propagate_nan=PropagateNan.NONE):
    _outside_simd("maximum")
    return _extrema(a, b, propagate_nan, True)


def minimum(a, b, propagate_nan=PropagateNan.NONE):
    _outside_simd("minimum")
    return _extrema(a, b, propagate_nan, False)


def cdiv(x, div):
    _outside_simd("cdiv")
    a, b, kind = _pair(x, div, division=True)
    if not kind.is_int() or kind.is_bool():
        raise TypeError("tla.cdiv expects integer scalars")
    op = arith.CeilDivUIOp if kind.is_int_unsigned() else arith.CeilDivSIOp
    return Scalar(op(a, b).result, kind)


def max_value(dtype):
    kind = _dtype(dtype)
    if kind.is_int():
        maximum = _integer_range(kind)[1] - 1
    elif kind.is_standard_floating():
        maximum = _float_max(kind)
    else:
        raise ValueError(f"tla.max_value does not support {kind}")
    return _cast(maximum, kind)


def infinity(dtype):
    kind = _dtype(dtype)
    if kind not in ("f16", "bf16", "f32"):
        raise ValueError("tla.infinity requires float16, bfloat16 or float32")
    return Scalar(_constant(kind.to_ir(), float("inf")), kind)


def clamp(x, min, max, propagate_nan=PropagateNan.NONE):
    _outside_simd("clamp")
    kinds = [_public_kind(value) for value in (x, min, max)]
    if "f16" in kinds or not any(kind.is_floating() for kind in kinds):
        raise TypeError("tla.clamp expects float32/float64 scalars")
    return minimum(maximum(x, min, propagate_nan), max, propagate_nan)
