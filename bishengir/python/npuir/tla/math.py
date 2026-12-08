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

"""TLA scalar math and compensated SIMD normalization."""

import struct

from .. import ir
from ..dialects import arith, math
from . import simd
from ._values import Vector, Scalar, _cast, _pair, _scalar_dtype

__all__ = ["compensated_rstd", "sqrt", "truncmod"]


def truncmod(a, b):
    a, b, kind = _pair(a, b, division=True)
    if not kind.is_int() or kind.is_bool():
        raise TypeError("truncmod requires non-boolean integer scalars")
    op = arith.RemUIOp if kind.is_int_unsigned() else arith.RemSIOp
    return Scalar(op(a, b).result, kind)


def sqrt(x):
    if isinstance(x, Vector):
        return simd.vsqrt(x)
    type_ = _scalar_dtype(x)
    if str(type_) != "f32":
        raise TypeError("sqrt requires a float32 scalar or a float16/float32 vector")
    return Scalar(math.SqrtOp(_cast(x, type_).handle).result, type_)


def _fp32(value):
    return struct.unpack("=f", struct.pack("=f", value))[0]


def _split(value):
    high = _fp32(value)
    return high, _fp32(value - high)


def compensated_rstd(square_sum, hidden, eps):
    """Compute reciprocal standard deviation using FP32 error compensation."""
    eps = float(eps)
    if eps < 2.0**-126:
        raise ValueError("eps must be at least the smallest normal FP32 value")
    kind = simd._vector(square_sum).dtype
    inverse_hi, inverse_lo = _split(1.0 / float(hidden))
    eps_hi, eps_lo = _split(eps)

    inverse = simd.vdup(inverse_hi, kind)
    product = simd.vmul(square_sum, inverse)
    variance = simd.vadds(product, eps_hi)
    virtual_eps = simd.vsub(variance, product)
    product_error = simd.vsub(product, simd.vsub(variance, virtual_eps))
    eps_error = simd.vadds(simd.vneg(virtual_eps), eps_hi)
    multiply_error = simd.vmula(simd.vneg(product), square_sum, inverse)
    low = simd.vadds(simd.vmuls(square_sum, inverse_lo), eps_lo)
    error = simd.vadd(
        simd.vadd(multiply_error, simd.vadd(product_error, eps_error)), low
    )

    one = simd.vdup(1.0, kind)
    estimate = simd.vdiv(one, simd.vsqrt(variance))
    squared = simd.vmul(estimate, estimate)
    square_error = simd.vmula(simd.vneg(squared), estimate, estimate)
    residual = one
    for component in (variance, error):
        negative = simd.vneg(component)
        residual = simd.vmula(residual, negative, squared)
        residual = simd.vmula(residual, negative, square_error)
    return simd.vmula(estimate, simd.vmuls(estimate, 0.5), residual)
