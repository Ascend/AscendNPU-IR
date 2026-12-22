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

"""Scalar dtypes and shaped types for standalone TLA."""

from enum import Enum
from dataclasses import dataclass
from operator import mul
from math import ldexp

from .. import ir
from ..dialects import hivm

_NAMES = {
    "int1": "i1",
    "int8": "i8",
    "int16": "i16",
    "int32": "i32",
    "int64": "i64",
    "uint8": "ui8",
    "uint16": "ui16",
    "uint32": "ui32",
    "uint64": "ui64",
    "fp16": "f16",
    "bf16": "bf16",
    "fp32": "f32",
    "fp64": "f64",
    "fp8e4nv": "f8E4M3FN",
    "fp8e5": "f8E5M2",
}
_SPELLINGS = {value: key for key, value in _NAMES.items()}
_SPELLINGS.update(
    float16="fp16",
    bfloat16="bf16",
    float32="fp32",
    float64="fp64",
    u8="uint8",
    u16="uint16",
    u32="uint32",
    u64="uint64",
    bool="int1",
)
_BITS = {"fp8e4nv": 8, "fp8e5": 8, "bf16": 16}


class dtype(str):
    """A canonical TLA scalar dtype convertible to a BiShengIR type."""

    def __new__(cls, name):
        name = _SPELLINGS.get(str(name), str(name))
        if name not in _NAMES:
            raise ValueError(f"unknown TLA scalar dtype {name!r}")
        return super().__new__(cls, _NAMES[name])

    __slots__ = ()

    @property
    def name(self):
        return _SPELLINGS[str(self)]

    @property
    def primitive_bitwidth(self):
        return _BITS[self.name] if self.name in _BITS else int(self.lstrip("uif"))

    def is_int(self):
        return self.startswith(("i", "ui"))

    def is_int_signed(self):
        return self.startswith("i") and not self.is_bool()

    def is_int_unsigned(self):
        return self.startswith("ui") or self.is_bool()

    def is_bool(self):
        return self == "i1"

    def is_floating(self):
        return not self.is_int()

    def is_fp8(self):
        return self.name.startswith("fp8")

    def is_standard_floating(self):
        return self.is_floating() and not self.is_fp8()

    def to_ir(self):
        """Materialize the physical scalar type in the active MLIR context."""
        return ir.Type.parse(self[1:] if self.startswith("ui") else self)


int1, int8, int16, int32, int64 = map(
    dtype, ("int1", "int8", "int16", "int32", "int64")
)
uint8, uint16, uint32, uint64 = map(dtype, ("uint8", "uint16", "uint32", "uint64"))
float16, bfloat16, float32, float64 = map(dtype, ("fp16", "bf16", "fp32", "fp64"))


@dataclass(frozen=True)
class buffer_type:
    """Context-independent buffer signature, including logical signedness."""

    shape: tuple
    dtype: dtype
    space: str = "gm"
    strides: tuple | None = None
    offset: int | None = 0

    def __post_init__(self):
        object.__setattr__(self, "shape", tuple(self.shape))
        object.__setattr__(self, "dtype", dtype(self.dtype))
        space = AddressSpace(self.space)
        object.__setattr__(self, "space", space.value)
        if any(
            dim is not None and (type(dim) is not int or dim <= 0) for dim in self.shape
        ):
            raise ValueError("buffer dimensions must be positive integers or None")
        if self.strides is not None:
            object.__setattr__(self, "strides", tuple(self.strides))
            if len(self.shape) != len(self.strides):
                raise ValueError("buffer shape and strides must have the same rank")
            if any(
                x is not None and (type(x) is not int or x <= 0) for x in self.strides
            ):
                raise ValueError("buffer strides must be positive integers or None")
        if self.offset is not None and (
            type(self.offset) is not int or self.offset < 0
        ):
            raise ValueError("buffer offset must be nonnegative or None")

    def to_ir(self):
        dynamic = ir.ShapedType.get_dynamic_size()
        shape = tuple(dynamic if dim is None else dim for dim in self.shape)
        strides = self.strides
        if strides is None and None not in self.shape:
            strides = _row_major(self.shape)
        if strides is None and self.offset != 0:
            raise ValueError("a dynamic buffer with an offset needs explicit strides")
        layout = None
        if strides is not None and (
            self.offset != 0 or None in self.shape or strides != _row_major(self.shape)
        ):
            layout = ir.StridedLayoutAttr.get(
                dynamic if self.offset is None else self.offset,
                [dynamic if stride is None else stride for stride in strides],
            )
        memory = None if self.space == "gm" else _space_attr(AddressSpace(self.space))
        return ir.MemRefType.get(shape, self.dtype.to_ir(), layout, memory)


@dataclass(frozen=True)
class vector_type:
    """Context-independent SIMD register signature."""

    lanes: int
    dtype: dtype

    def __post_init__(self):
        if type(self.lanes) is not int or self.lanes <= 0:
            raise ValueError("vector lanes must be a positive integer")
        object.__setattr__(self, "dtype", dtype(self.dtype))

    def to_ir(self):
        return ir.VectorType.get([self.lanes], self.dtype.to_ir())


def _type(spec):
    return spec if isinstance(spec, ir.Type) else dtype(spec).to_ir()


class AddressSpace(Enum):
    GM = "gm"
    UB = "ub"
    L1 = "l1"
    L0A = "l0a"
    L0B = "l0b"
    L0C = "l0c"
    SSBUF = "ssbuf"
    BT = "bt"
    FB = "fb"


def _space_attr(space):
    native_name = {"BT": "BiasBUF", "FB": "FixBUF"}.get(space.name, space.name)
    return hivm.AddressSpaceAttr.get(hivm.AddressSpace[native_name])


def _ssbuf_width(kind):
    if not kind.is_int() or kind.primitive_bitwidth not in (32, 64):
        raise TypeError("SSBUF requires 32/64-bit integer elements")
    return kind.primitive_bitwidth // 8


def _row_major(shape, multiply=mul):
    if not shape:
        return ()
    stride = 1
    strides = [1]
    for extent in reversed(shape[1:]):
        stride = multiply(stride, extent)
        strides.append(stride)
    return tuple(reversed(strides))


def _integer_range(kind):
    limit = 1 << (kind.primitive_bitwidth - kind.is_int_signed())
    return (-limit if kind.is_int_signed() else 0), limit


def _float_max(kind):
    mantissa, exponent = {
        "f16": (10, 15),
        "bf16": (7, 127),
        "f32": (23, 127),
        "f64": (52, 1023),
    }[kind]
    return ldexp(2.0 - 2.0 ** (-mantissa), exponent)


def _promote(a, b):
    """Select the logical dtype of two strong scalar operands."""
    if a.is_bool() != b.is_bool():
        raise TypeError("boolean and numeric scalars require an explicit cast")
    if a.is_fp8() or b.is_fp8():
        raise TypeError("FP8 scalar arithmetic requires an explicit conversion")
    if {a, b} == {float16, bfloat16}:
        return float32
    floating = [kind for kind in (a, b) if kind.is_floating()]
    return max(
        floating or (a, b),
        key=lambda kind: (kind.primitive_bitwidth, kind.is_int_unsigned()),
    )
