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

"""TLA SSA values, scalar semantics and address expressions."""

import operator
from math import isfinite
from dataclasses import dataclass, replace

from .. import ir
from ..dialects import arith, memref
from ._types import (
    AddressSpace,
    _float_max,
    _integer_range,
    _promote,
    _space_attr,
    _type,
    dtype as _dtype,
)


@dataclass(frozen=True, eq=False, slots=True)
class _Value:
    handle: ir.Value

    @property
    def type(self):
        return self.handle.type

    def __bool__(self):
        raise TypeError("a runtime TLA value cannot be converted to Python bool")

    def _rebind(self, handle):
        if self.type != handle.type:
            raise TypeError("SSA rebinding requires the same physical type and context")
        return replace(self, handle=handle)


@dataclass(frozen=True, eq=False, slots=True)
class Scalar(_Value):
    """A scalar SSA value with its logical numeric dtype."""

    dtype: _dtype

    def __post_init__(self):
        object.__setattr__(self, "dtype", _dtype(self.dtype))
        if self.type != self.dtype.to_ir():
            raise TypeError(
                "Scalar handle must match its logical dtype's physical type"
            )

    def __add__(self, other):
        return _binary("add", self, other)

    def __radd__(self, other):
        return _binary("add", other, self)

    def __sub__(self, other):
        return _binary("sub", self, other)

    def __rsub__(self, other):
        return _binary("sub", other, self)

    def __mul__(self, other):
        return _binary("mul", self, other)

    def __rmul__(self, other):
        return _binary("mul", other, self)

    def __truediv__(self, other):
        return _binary("truediv", self, other)

    def __rtruediv__(self, other):
        return _binary("truediv", other, self)

    def __floordiv__(self, other):
        return _binary("floordiv", self, other)

    def __rfloordiv__(self, other):
        return _binary("floordiv", other, self)

    def __mod__(self, other):
        return _binary("mod", self, other)

    def __rmod__(self, other):
        return _binary("mod", other, self)

    def __and__(self, other):
        return _binary("and", self, other)

    def __rand__(self, other):
        return _binary("and", other, self)

    def __or__(self, other):
        return _binary("or", self, other)

    def __ror__(self, other):
        return _binary("or", other, self)

    def __xor__(self, other):
        return _binary("xor", self, other)

    def __rxor__(self, other):
        return _binary("xor", other, self)

    def __lshift__(self, other):
        return _binary("lshift", self, other)

    def __rlshift__(self, other):
        return _binary("lshift", other, self)

    def __rshift__(self, other):
        return _binary("rshift", self, other)

    def __rrshift__(self, other):
        return _binary("rshift", other, self)

    def __eq__(self, other):
        return _compare("eq", self, other)

    def __ne__(self, other):
        return _compare("ne", self, other)

    def __lt__(self, other):
        return _compare("lt", self, other)

    def __le__(self, other):
        return _compare("le", self, other)

    def __gt__(self, other):
        return _compare("gt", self, other)

    def __ge__(self, other):
        return _compare("ge", self, other)

    def __neg__(self):
        if self.dtype.is_floating():
            if self.dtype.is_fp8():
                raise TypeError("FP8 scalar arithmetic requires an explicit conversion")
            return Scalar(arith.NegFOp(self.handle).result, self.dtype)
        return _binary("sub", 0, self)

    def __pos__(self):
        return self

    def to(self, dtype, fp_downcast_rounding=None, bitcast=False):
        return _scalar_cast(self, dtype, fp_downcast_rounding, bitcast)

    def __invert__(self):
        mask = True if self.dtype.is_bool() else _integer_range(self.dtype)[1] - 1
        return _binary("xor", self, mask if self.dtype.is_int_unsigned() else -1)

    __hash__ = None


@dataclass(frozen=True, eq=False, slots=True)
class Vector(_Value):
    """A SIMD register with a logical element dtype."""

    dtype: _dtype

    def __post_init__(self):
        object.__setattr__(self, "dtype", _dtype(self.dtype))
        if (
            not ir.VectorType.isinstance(self.type)
            or ir.VectorType(self.type).element_type != self.dtype.to_ir()
        ):
            raise TypeError("Vector handle must match its logical element dtype")

    @property
    def shape(self):
        return tuple(ir.VectorType(self.type).shape)


@dataclass(frozen=True, eq=False, slots=True)
class Buffer(_Value):
    """A memref whose layout and element type remain owned by MLIR."""

    dtype: _dtype

    def __post_init__(self):
        object.__setattr__(self, "dtype", _dtype(self.dtype))
        if (
            not ir.MemRefType.isinstance(self.type)
            or ir.MemRefType(self.type).element_type != self.dtype.to_ir()
        ):
            raise TypeError("Buffer handle must match its logical element dtype")

    @property
    def shape(self):
        return tuple(_static(dim) for dim in ir.MemRefType(self.type).shape)

    @property
    def strides(self):
        strides, _ = ir.MemRefType(self.type).get_strides_and_offset()
        return tuple(_static(stride) for stride in strides)

    @property
    def offset(self):
        return _static(ir.MemRefType(self.type).get_strides_and_offset()[1])

    @property
    def space(self):
        memory = ir.MemRefType(self.type).memory_space
        if memory is None:
            return "gm"
        for space in AddressSpace:
            if memory == _space_attr(space):
                return space.value
        raise ValueError(f"unsupported TLA memory space {memory}")

    def dim(self, axis):
        if type(axis) is not int or not 0 <= axis < len(self.shape):
            raise ValueError("buffer dimension must be a valid compile-time axis")
        if self.shape[axis] is not None:
            return self.shape[axis]
        size = memref.DimOp(self.handle, _index(axis)).result
        return Scalar(
            arith.IndexCastOp(ir.IntegerType.get_signless(64), size).result, "i64"
        )

    def __getitem__(self, indices):
        return BufferAccess(self, indices if isinstance(indices, tuple) else (indices,))

    def __add__(self, offset):
        return _pointer_add(self, offset)

    def __radd__(self, offset):
        return self + offset

    def __sub__(self, offset):
        return _pointer_sub(self, offset)


@dataclass(frozen=True, slots=True)
class BufferAccess:
    buffer: Buffer
    indices: tuple


@dataclass(frozen=True, slots=True)
class _Pointer:
    buffer: Buffer
    offset: object

    def __add__(self, offset):
        return _pointer_add(self, offset)

    def __radd__(self, offset):
        return self + offset

    def __sub__(self, offset):
        return _pointer_sub(self, offset)


def _static(value):
    return None if value == ir.ShapedType.get_dynamic_size() else value


def _constant(type_, value):
    type_ = ir.IndexType.get() if type_ == "index" else _type(type_)
    if ir.IntegerType.isinstance(type_):
        # The Python binding accepts signed integers; normalize the bit pattern
        # so uint64 constants and narrowing casts also fit its signed argument.
        sign = 1 << (ir.IntegerType(type_).width - 1)
        value = (int(value) + sign) % (2 * sign) - sign
        attr = ir.IntegerAttr.get(type_, value)
    elif ir.IndexType.isinstance(type_):
        attr = ir.IntegerAttr.get(type_, int(value))
    else:
        attr = ir.FloatAttr.get(type_, float(value))
    return arith.ConstantOp(type_, attr).result


def _scalar_dtype(value):
    if isinstance(value, Scalar):
        return value.dtype
    if type(value) is bool:
        return _dtype("i1")
    if type(value) is int:
        if not -(1 << 63) <= value < (1 << 63):
            raise ValueError("integer literal outside int64 requires an explicit dtype")
        return _dtype("i32" if -(1 << 31) <= value < (1 << 31) else "i64")
    if type(value) is float:
        return _dtype("f32")
    raise TypeError("expected a TLA scalar value")


def _runtime(value):
    return isinstance(value, _Value)


def _handle(value):
    if not isinstance(value, _Value):
        raise TypeError(
            "expected a TLA value; wrap native values with Scalar, Buffer or Vector"
        )
    return value.handle


def _memref(value):
    if not isinstance(value, Buffer):
        raise TypeError(
            "expected a TLA Buffer; wrap native memrefs with Buffer(handle, dtype)"
        )
    return ir.MemRefType(value.type)


def _cast(input, dtype, fp_downcast_rounding=None, bitcast=False):
    target_dtype = _dtype(dtype)
    target = target_dtype.to_ir()
    if not _runtime(input) and not bitcast:
        if type(input) not in (bool, int, float):
            raise TypeError("cast expects a numeric scalar")
        if (
            type(input) is float
            and target_dtype.is_int()
            and not target_dtype.is_bool()
        ):
            lower, upper = _integer_range(target_dtype)
            if not isfinite(input) or not lower <= int(input) < upper:
                raise ValueError("floating literal is outside the integer target range")
        value = bool(input) if target_dtype.is_bool() else input
        return Scalar(_constant(target, value), target_dtype)
    source_dtype = _scalar_dtype(input)
    input = (
        _handle(input) if _runtime(input) else _constant(source_dtype.to_ir(), input)
    )

    if input.type == target:
        result = input
    elif bitcast:
        if source_dtype.primitive_bitwidth != target_dtype.primitive_bitwidth:
            raise ValueError("scalar bitcast requires equal widths")
        result = arith.BitcastOp(target, input).result
    elif target_dtype.is_bool():
        zero = _constant(input.type, 0)
        if source_dtype.is_int():
            result = arith.CmpIOp(arith.CmpIPredicate.ne, input, zero).result
        else:
            result = arith.CmpFOp(arith.CmpFPredicate.UNE, input, zero).result
    elif source_dtype.is_int() and target_dtype.is_int():
        if source_dtype.primitive_bitwidth > target_dtype.primitive_bitwidth:
            op = arith.TruncIOp
        else:
            op = arith.ExtUIOp if source_dtype.is_int_unsigned() else arith.ExtSIOp
        result = op(target, input).result
    elif source_dtype.is_int():
        op = arith.UIToFPOp if source_dtype.is_int_unsigned() else arith.SIToFPOp
        result = op(target, input).result
    elif target_dtype.is_int():
        op = arith.FPToUIOp if target_dtype.is_int_unsigned() else arith.FPToSIOp
        result = op(target, input).result
    elif source_dtype.primitive_bitwidth < target_dtype.primitive_bitwidth:
        result = arith.ExtFOp(target, input).result
    else:
        if fp_downcast_rounding not in (None, "rtne", "rtz"):
            raise ValueError("invalid floating-point rounding mode")
        if source_dtype.primitive_bitwidth == target_dtype.primitive_bitwidth:
            input = arith.ExtFOp(ir.F32Type.get(), input).result
        rounding = (
            arith.RoundingMode.toward_zero if fp_downcast_rounding == "rtz" else None
        )
        result = arith.TruncFOp(target, input, roundingmode=rounding).result
    return Scalar(result, target_dtype)


def _literal(value, kind):
    """Materialize a weak literal without silently narrowing its range."""
    if type(value) is bool or kind.is_bool():
        if type(value) is not bool or not kind.is_bool():
            raise TypeError("boolean and numeric scalars require an explicit cast")
    elif kind.is_int():
        if type(value) is not int:
            raise TypeError(
                "integer operands require an integer literal or explicit cast"
            )
        lower, upper = _integer_range(kind)
        if not lower <= value < upper:
            raise ValueError(
                f"literal {value} does not fit {kind.name}; use an explicit cast"
            )
    elif type(value) in (int, float):
        if (type(value) is int or isfinite(value)) and abs(value) > _float_max(kind):
            raise ValueError(f"literal does not fit {kind.name}; use an explicit cast")
    else:
        raise TypeError("expected a numeric literal")
    return _cast(value, kind)


def _pair(a, b, *, division=False):
    if division and type(b) in (int, float) and b == 0:
        raise ValueError("scalar divisor must be nonzero")
    values = (a, b)
    runtime = tuple(_runtime(value) for value in values)
    if runtime[0] != runtime[1]:
        strong, weak = (a, b) if runtime[0] else (b, a)
        kind = _scalar_dtype(strong)
        if type(weak) is float and kind.is_int() and not kind.is_bool():
            kind = _dtype("f32")
    else:
        types = tuple(_scalar_dtype(value) for value in values)
        if (
            division
            and all(kind.is_int() for kind in types)
            and (types[0].is_int_unsigned() != types[1].is_int_unsigned())
        ):
            raise TypeError("mixed signedness division requires an explicit cast")
        kind = _promote(*types)
    if kind == "bf16" or kind.is_fp8():
        raise TypeError(f"scalar operations do not support {kind.name}")
    if division and kind == "f16":
        kind = _dtype("f32")
    converted = [
        (_cast(value, kind) if is_runtime else _literal(value, kind)).handle
        for value, is_runtime in zip(values, runtime)
    ]
    return *converted, kind


def _condition(value):
    if type(value) is bool:
        return _constant("i1", value)
    if isinstance(value, Scalar) and str(value.type) == "i1":
        return _handle(value)
    raise TypeError("expected a boolean scalar (i1)")


def _select(condition, true_value, false_value):
    if isinstance(true_value, Vector) and isinstance(false_value, Vector):
        if true_value.type != false_value.type or true_value.dtype != false_value.dtype:
            raise TypeError("selected vectors must have the same type and dtype")
        result = arith.SelectOp(
            _condition(condition), true_value.handle, false_value.handle
        ).result
        return Vector(result, true_value.dtype)
    a, b, kind = _pair(true_value, false_value)
    return Scalar(arith.SelectOp(_condition(condition), a, b).result, kind)


def _dimensions(values, name, minimum):
    result = tuple(values)
    if not result:
        raise ValueError(f"{name} must have at least one dimension")
    for dim in result:
        if type(dim) is int:
            if minimum is not None and dim < minimum:
                raise ValueError(f"{name} entries must be at least {minimum}")
        elif (
            not isinstance(dim, Scalar) or not dim.dtype.is_int() or dim.dtype.is_bool()
        ):
            raise TypeError(f"{name} entries must be integer scalars")
    return result


def _index(value):
    if isinstance(value, Scalar):
        op = arith.IndexCastUIOp if value.dtype.is_int_unsigned() else arith.IndexCastOp
        if not value.dtype.is_int() or value.dtype.is_bool():
            raise TypeError("index expects a non-boolean integer scalar")
        return op(ir.IndexType.get(), value.handle).result
    if type(value) is int:
        index = ir.IndexType.get()
        return arith.ConstantOp(index, ir.IntegerAttr.get(index, value)).result
    if isinstance(value, ir.Value):
        if ir.IndexType.isinstance(value.type):
            return value
        if ir.IntegerType.isinstance(value.type):
            raise TypeError("wrap native integer indices with Scalar(handle, dtype)")
    raise TypeError("index expects a non-boolean integer scalar")


def _add(lhs, rhs):
    if type(lhs) is int and type(rhs) is int:
        return lhs + rhs
    return arith.AddIOp(_index(lhs), _index(rhs)).result


def _mul(lhs, rhs):
    if type(lhs) is int and type(rhs) is int:
        return lhs * rhs
    return arith.MulIOp(_index(lhs), _index(rhs)).result


def _mixed(values):
    dynamic = ir.ShapedType.get_dynamic_size()
    static = [value if type(value) is int else dynamic for value in values]
    operands = [_index(value) for value in values if type(value) is not int]
    return static, operands


def _is_pointer(value):
    if isinstance(value, _Pointer):
        return True
    if not isinstance(value, Buffer) or not ir.MemRefType.isinstance(value.type):
        return False
    return ir.MemRefType(value.type).memory_space in (
        None,
        _space_attr(AddressSpace.GM),
    )


def _pointer_add(pointer, delta):
    if not _is_pointer(pointer):
        raise TypeError("pointer arithmetic requires a GM buffer")
    _dimensions((delta,), "pointer offset", None)
    if isinstance(pointer, _Pointer):
        return _Pointer(pointer.buffer, _add(pointer.offset, delta))
    return _Pointer(pointer, delta)


def _pointer_sub(pointer, delta):
    if not _is_pointer(pointer):
        raise TypeError("pointer arithmetic requires a GM buffer")
    _dimensions((delta,), "pointer offset", None)
    base, offset = (
        (pointer.buffer, pointer.offset)
        if isinstance(pointer, _Pointer)
        else (pointer, 0)
    )
    difference = (
        offset - delta
        if type(offset) is int and type(delta) is int
        else arith.SubIOp(_index(offset), _index(delta)).result
    )
    return _Pointer(base, difference)


_BINARY = {
    "add": (operator.add, arith.AddIOp, arith.AddFOp),
    "sub": (operator.sub, arith.SubIOp, arith.SubFOp),
    "mul": (operator.mul, arith.MulIOp, arith.MulFOp),
    "truediv": (operator.truediv, None, arith.DivFOp),
    "floordiv": (operator.floordiv, arith.DivSIOp, None),
    "mod": (operator.mod, arith.RemSIOp, arith.RemFOp),
    "and": (operator.and_, arith.AndIOp, None),
    "or": (operator.or_, arith.OrIOp, None),
    "xor": (operator.xor, arith.XOrIOp, None),
    "lshift": (operator.lshift, arith.ShLIOp, None),
    "rshift": (operator.rshift, arith.ShRSIOp, None),
}
_UNSIGNED = {"floordiv": arith.DivUIOp, "mod": arith.RemUIOp, "rshift": arith.ShRUIOp}
_COMPARE = {
    "eq": (operator.eq, "eq", "OEQ"),
    "ne": (operator.ne, "ne", "UNE"),
    "lt": (operator.lt, "slt", "OLT"),
    "le": (operator.le, "sle", "OLE"),
    "gt": (operator.gt, "sgt", "OGT"),
    "ge": (operator.ge, "sge", "OGE"),
}


def _binary(kind, a, b):
    if kind == "add":
        if _is_pointer(a):
            return _pointer_add(a, b)
        if _is_pointer(b):
            return _pointer_add(b, a)
    if kind == "sub" and _is_pointer(a):
        return _pointer_sub(a, b)
    python, integer, floating = _BINARY[kind]
    if not _runtime(a) and not _runtime(b):
        return python(a, b)
    if kind in ("lshift", "rshift"):
        kind_, count = _scalar_dtype(a), _scalar_dtype(b)
        if (
            not kind_.is_int()
            or kind_.is_bool()
            or not count.is_int()
            or count.is_bool()
        ):
            raise TypeError("shifts require non-boolean integer scalars")
        if type(b) is int and not 0 <= b < kind_.primitive_bitwidth:
            raise ValueError("shift count must be within the left operand bitwidth")
        a, b = _cast(a, kind_).handle, _cast(b, kind_).handle
    else:
        a, b, kind_ = _pair(a, b, division=kind in ("truediv", "floordiv", "mod"))
    if kind_ == "i1" and kind not in ("and", "or", "xor"):
        raise TypeError("Boolean values support bitwise operations only")
    if kind == "truediv" and kind_.is_int():
        a, b = (_cast(Scalar(value, kind_), "f32").handle for value in (a, b))
        return Scalar(arith.DivFOp(a, b).result, "f32")
    if kind_.is_floating():
        op = floating
    elif kind_.is_int_unsigned():
        op = _UNSIGNED.get(kind, integer)
    else:
        op = integer
    if op is None:
        raise TypeError(f"unsupported scalar operation {kind} on {kind_}")
    return Scalar(op(a, b).result, kind_)


def _compare(kind, a, b):
    python, integer, floating = _COMPARE[kind]
    if not _runtime(a) and not _runtime(b):
        return python(a, b)
    # Existing TLA kernels use a static 0/1 switch to test a predicate.
    if kind in ("eq", "ne"):
        if (
            isinstance(a, Scalar)
            and a.dtype.is_bool()
            and type(b) is int
            and b in (0, 1)
        ):
            b = bool(b)
        if (
            isinstance(b, Scalar)
            and b.dtype.is_bool()
            and type(a) is int
            and a in (0, 1)
        ):
            a = bool(a)
    a, b, kind_ = _pair(a, b)
    if kind_.is_floating():
        return Scalar(arith.CmpFOp(arith.CmpFPredicate[floating], a, b).result, "i1")
    if kind_.is_int_unsigned() and integer.startswith("s"):
        integer = "u" + integer[1:]
    return Scalar(arith.CmpIOp(arith.CmpIPredicate[integer], a, b).result, "i1")


def _public_kind(value):
    kind = _scalar_dtype(value)
    if kind == "bf16" or kind.is_fp8():
        raise TypeError(f"scalar operations do not support {kind.name}")
    return kind


def _scalar_cast(input, dtype, fp_downcast_rounding=None, bitcast=False) -> Scalar:
    source = _public_kind(input) if type(input) not in (bool, int, float) else None
    target = _dtype(dtype)
    if target == "bf16" or target.is_fp8():
        raise TypeError("tla.cast does not support bfloat16 or float8")
    if source == "f64" and target.is_floating() and target != "f64" and not bitcast:
        raise TypeError("tla.cast does not support fp64 narrowing")
    return _cast(input, dtype, fp_downcast_rounding, bitcast)
