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

"""TLA Cube instructions constructed directly with the HIVM dialect."""

from enum import Enum
from math import prod

from .. import ir
from ..dialects import hivm
from ._common import UnitFlagMode, _bool, _unit_flags
from ._types import AddressSpace, _row_major, _space_attr
from ._values import _memref, _condition, _constant, _handle, _index

__all__ = ["MxFormat", "mmad", "mmad_l0", "mmad_mx"]


class MxFormat(Enum):
    E5M2 = "e5m2"
    E4M3 = "e4m3"
    E2M1 = "e2m1"


def _buffer(value, space):
    type_ = _memref(value)
    if type_.memory_space != _space_attr(space):
        raise ValueError(f"Cube operation expects a {space.value} buffer")
    if not type_.has_static_shape:
        raise ValueError("Cube operands require statically shaped buffers")
    return type_


def _shape(type_, transpose=False):
    shape = type_.shape
    if len(shape) == 2:
        rows, cols = shape
    elif len(shape) == 4:
        rows, cols = shape[1] * shape[2], shape[0] * shape[3]
    else:
        raise ValueError("mmad buffers must be 2-D ND or 4-D zN")
    return (cols, rows) if transpose else (rows, cols)


def _dims(a, b, acc, transpose_a, transpose_b, extents):
    m, k = _shape(a, transpose_a)
    other_k, n = _shape(b, transpose_b)
    if k != other_k:
        raise ValueError("mmad reduction dimensions must match after transposition")
    actual = []
    for name, bound, extent in zip(("real_m", "real_k", "real_n"), (m, k, n), extents):
        if extent is None:
            extent = bound
        elif type(extent) is not int or not 0 < extent <= bound or extent % 16:
            raise ValueError(f"{name} must be a positive multiple of 16 within {bound}")
        actual.append(extent)
    if _shape(acc) != (actual[0], actual[2]):
        raise ValueError("mmad accumulator shape must be (real_m, real_n)")
    return (m, k, n), actual


def mmad(
    a,
    b,
    acc,
    transpose_a=False,
    transpose_b=False,
    clear_accum=False,
    unit_flag_ctrl=None,
    *,
    unit_flag_group_id=None,
    real_m=None,
    real_k=None,
    real_n=None,
):
    a_type, b_type = (_buffer(value, AddressSpace.L1) for value in (a, b))
    c_type = _buffer(acc, AddressSpace.L0C)
    if a_type.element_type != b_type.element_type:
        raise ValueError("mmad a and b must have matching element types")
    _, dims = _dims(
        a_type, b_type, c_type, transpose_a, transpose_b, (real_m, real_k, real_n)
    )
    m, k, n = map(_index, dims)
    hivm.MmadL1Op(
        [],
        _handle(a),
        _handle(b),
        _condition(clear_accum),
        m,
        k,
        n,
        _handle(acc),
        [],
        [],
        a_transpose=bool(transpose_a),
        b_transpose=bool(transpose_b),
        **_unit_flags(unit_flag_ctrl, unit_flag_group_id),
    )


def _l0_buffer(value, space, types, shape, capacity, alignment, itemsize):
    type_ = _buffer(value, space)
    if tuple(type_.shape) != shape or str(type_.element_type) not in types:
        raise ValueError(
            f"mmad_l0 {space.value} expects shape {shape} and type {types}"
        )
    strides, offset = type_.get_strides_and_offset()
    if tuple(strides) != _row_major(shape):
        raise ValueError("mmad_l0 requires compact physical strides")
    size = prod(shape) * itemsize
    dynamic = ir.ShapedType.get_dynamic_size()
    if size > capacity or (
        offset != dynamic
        and (
            offset < 0
            or offset * itemsize % alignment
            or offset * itemsize + size > capacity
        )
    ):
        raise ValueError(f"mmad_l0 {space.value} exceeds capacity or alignment limits")
    return type_


def mmad_l0(
    a,
    b,
    acc,
    *,
    m,
    n,
    k,
    bias=None,
    clear_accum=False,
    disable_gemv=True,
    unit_flag_ctrl=None,
):
    for name, extent in (("m", m), ("n", n), ("k", k)):
        if type(extent) is not int or not 16 <= extent <= 2048 or extent % 16:
            raise ValueError(f"mmad_l0 {name} must be a multiple of 16 in [16, 2048]")
    half = ("f16", "bf16")
    ta = _l0_buffer(
        a, AddressSpace.L0A, half, (k // 16, m // 16, 16, 16), 65536, 512, 2
    )
    tb = _l0_buffer(
        b, AddressSpace.L0B, half, (k // 16, n // 16, 16, 16), 65536, 512, 2
    )
    if ta.element_type != tb.element_type:
        raise ValueError("mmad_l0 a and b must have matching element types")
    _l0_buffer(
        acc, AddressSpace.L0C, ("f32",), (n // 16, m // 16, 16, 16), 262144, 1024, 4
    )
    if bias is not None:
        _l0_buffer(bias, AddressSpace.BT, ("f32",), (n,), 4096, 64, 4)
        if clear_accum is not False:
            raise ValueError("mmad_l0 with bias requires clear_accum=False")
    if not _bool(disable_gemv, "disable_gemv"):
        raise ValueError("mmad_l0 requires disable_gemv=True")
    control = (
        unit_flag_ctrl.value
        if isinstance(unit_flag_ctrl, UnitFlagMode)
        else unit_flag_ctrl
    )
    if control not in (None, 0):
        raise ValueError("mmad_l0 supports only disabled unit flags")
    m, k, n = map(_index, (m, k, n))
    hivm.MmadL0Op(
        [],
        _handle(a),
        _handle(b),
        m,
        k,
        n,
        _handle(acc),
        _constant("i1", False),
        _constant("i1", bias is not None),
        _condition(clear_accum),
        [],
        bias=None if bias is None else _handle(bias),
        disable_gemv=disable_gemv,
        **_unit_flags(control),
    )


def _mx_format(value, type_):
    inferred = {"f8E4M3FN": MxFormat.E4M3, "f8E5M2": MxFormat.E5M2}.get(str(type_))
    if value is not None and not isinstance(value, MxFormat):
        raise TypeError("mmad_mx format must be a tla.MxFormat")
    if inferred is not None:
        if value is not None and value is not inferred:
            raise ValueError("mmad_mx format must match floating element type")
        return 1, None
    if str(type_) != "i8":
        raise TypeError("mmad_mx requires FP8 or 8-bit integer payloads")
    if value is None:
        raise ValueError("mmad_mx integer operands require an explicit format")
    return (2 if value is MxFormat.E2M1 else 1), {
        MxFormat.E5M2: 1,
        MxFormat.E4M3: 2,
        MxFormat.E2M1: 3,
    }[value]


def _mx_scale(value, rows, groups):
    type_ = _buffer(value, AddressSpace.L1)
    shape = type_.shape
    if len(shape) == 4:
        shape = [shape[0] * shape[2], shape[1] * shape[3]]
        groups = 2 * ((groups + 1) // 2)
    if shape != [rows, groups] or str(type_.element_type) not in ("i8", "ui8"):
        raise ValueError(
            f"mmad_mx scale must be i8 with logical shape ({rows}, {groups})"
        )


def mmad_mx(
    a,
    b,
    scale_a,
    scale_b,
    acc,
    *,
    format_a=None,
    format_b=None,
    transpose_a=False,
    transpose_b=False,
    clear_accum=False,
    bias=None,
    real_m=None,
    real_k=None,
    real_n=None,
):
    ta, tb = (_buffer(value, AddressSpace.L1) for value in (a, b))
    tc = _buffer(acc, AddressSpace.L0C)
    fa, code_a = _mx_format(format_a, ta.element_type)
    fb, code_b = _mx_format(format_b, tb.element_type)
    if fa != fb:
        raise ValueError("mmad_mx does not support mixed FP8/FP4 operands")
    bounds, dims = _dims(ta, tb, tc, transpose_a, transpose_b, (real_m, real_k, real_n))
    full_m, full_k, full_n = bounds
    if (full_k * fa) % 32:
        raise ValueError("mmad_mx reduction extent must be a multiple of 32")
    groups = full_k * fa // 32
    _mx_scale(scale_a, full_m, groups)
    _mx_scale(scale_b, full_n, groups)
    if (
        bias is not None
        and _buffer(bias, AddressSpace.L1).element_type != tc.element_type
    ):
        raise ValueError("mmad_mx bias must have the accumulator element type")
    m, k, n = map(_index, dims)
    hivm.MmadMxL1Op(
        [],
        _handle(a),
        _handle(b),
        _handle(scale_a),
        _handle(scale_b),
        _condition(clear_accum),
        m,
        k,
        n,
        _handle(acc),
        [],
        lhsFormat=code_a,
        rhsFormat=code_b,
        a_transpose=bool(transpose_a),
        b_transpose=bool(transpose_b),
        per_channel_bias=None if bias is None else _handle(bias),
    )
