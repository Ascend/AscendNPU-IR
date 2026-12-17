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
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
# THE SOFTWARE.

"""Public TLA SIMD operations over the generated AVE bindings."""

"""AVE SIMD operations on typed Vector registers.

A missing mask selects all lanes. Explicit masks have one i1 per data lane.
MODE controls inactive lanes; individual operations document their merge source.
Registers use the full hardware width; dtype restrictions are operation-specific.
"""
import enum

from .. import ir
from ..dialects import arith, hivm, hivmave as ave, memref, vector
from ._types import (
    AddressSpace,
    _integer_range,
    _space_attr,
    dtype as _dtype,
    vector_type,
)
from ._values import (
    Scalar,
    Vector,
    BufferAccess,
    _add,
    _cast,
    _constant,
    _dimensions,
    _index,
    _runtime,
    _scalar_dtype,
    _memref,
)


class MODE(str, enum.Enum):
    ZEROING = "MODE_ZEROING"
    MERGING = "MODE_MERGING"

    def __str__(self):
        return self.value


class LOAD_DIST(str, enum.Enum):
    NORM = "NORM"
    UNPK_B8 = "UNPK_B8"
    UNPK_B16 = "UNPK_B16"
    UNPK_B32 = "UNPK_B32"
    UNPK4_B8 = "UNPK4_B8"
    BLK = "BLK"
    BRC_B8 = "BRC_B8"
    BRC_B16 = "BRC_B16"
    BRC_B32 = "BRC_B32"
    BRC_B64 = "BRC_B64"
    DINTLV_B8 = "DINTLV_B8"
    DINTLV_B16 = "DINTLV_B16"
    DINTLV_B32 = "DINTLV_B32"
    BDINTLV = "BDINTLV"
    E2B_B16 = "E2B_B16"
    E2B_B32 = "E2B_B32"
    SPLT2CHN_B8 = "SPLT2CHN_B8"
    SPLT2CHN_B16 = "SPLT2CHN_B16"
    SPLT4CHN_B8 = "SPLT4CHN_B8"
    US_B8 = "US_B8"
    US_B16 = "US_B16"
    DS_B8 = "DS_B8"
    DS_B16 = "DS_B16"
    US = "US"
    DS = "DS"
    PK = "PK"

    def __str__(self):
        return self.value


class PRED_DIST(str, enum.Enum):
    NORM = "NORM"
    US = "US"
    DS = "DS"

    def __str__(self):
        return self.value


class PRECISION(str, enum.Enum):
    FTZ_TRUE = "FTZ_TRUE"
    EXACT = "EXACT"
    VDIV_0ULP_FTZ_TRUE = "VDIV_0ULP_FTZ_TRUE"

    def __str__(self):
        return self.value


class SQUEEZE_STORE(str, enum.Enum):
    STORED = "MODE_STORED"
    NO_STORED = "MODE_NO_STORED"

    def __str__(self):
        return self.value


class POS:
    LOWEST = "POS_LOWEST"
    HIGHEST = "POS_HIGHEST"


class CMP(enum.Enum):
    EQ = "EQ"
    NE = "NE"
    GT = "GT"
    GE = "GE"
    LT = "LT"
    LE = "LE"
    UGT = "UGT"
    UGE = "UGE"
    ULT = "ULT"
    ULE = "ULE"


class ROUND:
    R = "rint"
    A = "round"
    F = "floor"
    C = "ceil"
    Z = "trunc"
    O = "odd"


class PART:
    EVEN = "part_even"
    ODD = "part_odd"
    LOWER = "lower"
    HIGHER = "higher"


class PAT:
    ALL = "ALL"
    VL1 = "VL1"
    VL2 = "VL2"
    VL3 = "VL3"
    VL4 = "VL4"
    VL8 = "VL8"
    VL16 = "VL16"
    VL32 = "VL32"
    VL64 = "VL64"
    VL128 = "VL128"
    M3 = "M3"
    M4 = "M4"
    H = "H"
    Q = "Q"
    ALLF = "ALLF"


_MEMBAR_SCOPE = (
    "VV_ALL",
    "VST_VLD",
    "VLD_VST",
    "VST_VST",
    "VS_ALL",
    "VST_LD",
    "VLD_ST",
    "VST_ST",
    "SV_ALL",
    "ST_VLD",
    "LD_VST",
    "ST_VST",
    "SS_ALL",
    "ST_LD",
    "LD_ST",
    "ST_ST",
)


_ELEMENT_SUPPORT = {
    "vdiv": ("f16 f32 i16 i32 i64", "i16 i32 i64"),
    "vexp": ("f16 f32", ""),
    "vabs": ("f16 f32 i8 i16 i32 i64", ""),
    "vneg": ("f16 f32 i8 i16 i32 i64", "i8 i16 i32 i64"),
    "vnot": ("f16 f32 i8 i16 i32 i64", "i8 i16 i32 i64"),
    "vrelu": ("f16 f32 i32", ""),
    "vsqrt": ("f16 f32", ""),
    "vabsdif": ("f16 f32", ""),
    "vexpdif": ("f16 f32", ""),
    "vshl": ("i8 i16 i32", "i8 i16 i32"),
    "vshr": ("i8 i16 i32", "i8 i16 i32"),
    "vshls": ("i8 i16 i32", "i8 i16 i32"),
    "vshrs": ("i8 i16 i32", "i8 i16 i32"),
    "vlrelu": ("f16 f32", ""),
    "vprelu": ("f16 f32", ""),
    "vmax": ("f16 bf16 f32 i8 i16 i32 i64", "i8 i16 i32 i64"),
    "vmin": ("f16 bf16 f32 i8 i16 i32 i64", "i8 i16 i32 i64"),
    "vmaxs": ("f16 f32 i8 i16 i32 i64", "i8 i16 i32 i64"),
    "vdup": ("f16 bf16 f32 fp8e4nv i8 i16 i32", "i8 i16 i32"),
    "vdupv": ("f16 bf16 f32 fp8e4nv i8 i16 i32 i64", "i8 i16 i32 i64"),
}

_ELEMENT_SUPPORT = {
    name: tuple(frozenset(kinds.split()) for kinds in pair)
    for name, pair in _ELEMENT_SUPPORT.items()
}

__all__ = [
    "MODE",
    "LOAD_DIST",
    "PRED_DIST",
    "PRECISION",
    "SQUEEZE_STORE",
    "POS",
    "CMP",
    "pld",
    "pst",
    "vgather",
    "vld",
    "vld2",
    "vgatherb",
    "vscatter",
    "vlds",
    "vsts",
    "vextf",
    "vintlv",
    "vdintlv",
    "vbitcast",
    "vmul",
    "vadd",
    "vadds",
    "vshl",
    "vshr",
    "vshls",
    "vshrs",
    "vlrelu",
    "vprelu",
    "vaddc",
    "vaddcs",
    "vsubcs",
    "vcpadd",
    "vsqz",
    "vusqz",
    "vsubc",
    "vdiv",
    "vmax",
    "vmin",
    "vmaxs",
    "vexp",
    "vdup",
    "vdups",
    "vdupv",
    "vxor",
    "vsub",
    "vabsdif",
    "vexpdif",
    "vor",
    "vand",
    "vmuls",
    "vmula",
    "vmadd",
    "vaxpy",
    "vln",
    "pand",
    "por",
    "pxor",
    "pnot",
    "psel",
    "vcmps",
    "tail_mask",
    "pge",
    "vmull",
    "ROUND",
    "PART",
    "PAT",
    "pset",
    "vunpack",
    "vcvt",
    "vmins",
    "vsstb",
    "vmod",
    "vsel",
    "vabs",
    "vneg",
    "vnot",
    "vrelu",
    "vsqrt",
    "vrsqrt",
    "vreduce",
    "vcadd",
    "vcmax",
    "vcmin",
    "vcmp",
    "vpack",
    "vreduce_min",
    "vci",
    "membar",
    "ppack",
    "punpack",
    "pintlv",
    "pdintlv",
    "vselr",
    "vcgadd",
    "vcgmax",
    "vcgmin",
]


def _vector(value):
    if not isinstance(value, Vector):
        raise TypeError("expected a TLA SIMD vector")
    return value


def _tag(kind):
    if kind.is_int_unsigned() and not kind.is_bool():
        return str(kind)[1:]
    return kind.name if kind.is_fp8() else str(kind)


def _lanes(kind):
    width = kind.primitive_bitwidth
    return 64 if width == 64 else 2048 // width


def _matching(lhs, rhs):
    lhs, rhs = _vector(lhs), _vector(rhs)
    if lhs.type != rhs.type or lhs.dtype != rhs.dtype:
        raise TypeError("SIMD operands must have matching vector types")
    return lhs, rhs


def _mask(mask, lanes):
    if mask is None:
        return ave.VFPgeOp(vector_type(lanes, "i1").to_ir(), ave.PgePattern.ALL).result
    mask = _vector(mask)
    if mask.dtype != "i1" or mask.shape != (lanes,):
        raise ValueError(f"expected a predicate with {lanes} lanes")
    return mask.handle


def _mode(value):
    if isinstance(value, MODE):
        return value.name.lower()
    if value in ("MODE_ZEROING", "ZEROING", "zeroing"):
        return "zeroing"
    if value in ("MODE_MERGING", "MERGING", "merging"):
        return "merging"
    raise ValueError(f"invalid SIMD mode {value!r}")


def _supported(name, reg):
    kinds = _ELEMENT_SUPPORT.get(name)
    if kinds is not None and _tag(reg) not in kinds[reg.is_int_unsigned()]:
        raise ValueError(f"{name} does not support {reg.name}")


def _masked_result(result, kind, mask, mode, original=None):
    if mode == "merging":
        # Some instructions merge into their source/accumulator. The others
        # retain the existing explicit zero fallback for inactive lanes.
        if original is None:
            zero = _constant(kind.to_ir(), 0)
            original = ave.VFBroadcastScalarOp(result.type, zero).result
        result = ave.VFSelectOp(result.type, mask, result, original).result
    return Vector(result, kind)


def _binary(name, op, lhs, rhs, mask, mode, *, merge=False, **attrs):
    lhs, rhs = _matching(lhs, rhs)
    _supported(name, lhs.dtype)
    mode = _mode(mode)
    pred = _mask(mask, lhs.shape[0])
    result = op(lhs.type, lhs.handle, rhs.handle, pred, **attrs).result
    return _masked_result(result, lhs.dtype, pred, mode, lhs.handle if merge else None)


def _scalar_operand(value, kind, name):
    if _runtime(value):
        source = _scalar_dtype(value)
        if source != kind and not (
            source.is_int() and not source.is_bool() and kind.is_int()
        ):
            raise TypeError(
                f"{name} scalar dtype must match {kind.name}, got {source.name}"
            )
    elif type(value) is int and kind.is_int():
        lower, limit = _integer_range(kind)
        if not lower <= value < limit:
            raise ValueError(f"{name} scalar {value} does not fit {kind.name}")
    elif type(value) not in (int, float) or not kind.is_floating():
        raise TypeError(f"{name} expects a numeric scalar compatible with {kind.name}")
    return _cast(value, kind).handle


def _with_scalar(name, op, src, value, mask, mode, *, merge=False):
    src = _vector(src)
    _supported(name, src.dtype)
    mode = _mode(mode)
    scalar = _scalar_operand(value, src.dtype, name)
    pred = _mask(mask, src.shape[0])
    result = op(src.type, src.handle, scalar, pred).result
    return _masked_result(result, src.dtype, pred, mode, src.handle if merge else None)


def _unary(name, op, src, mask, mode, *, merge=False):
    src = _vector(src)
    _supported(name, src.dtype)
    mode = _mode(mode)
    pred = _mask(mask, src.shape[0])
    result = op(src.type, src.handle, pred).result
    return _masked_result(result, src.dtype, pred, mode, src.handle if merge else None)


def _address(base, offsets, default=False):
    if isinstance(base, BufferAccess):
        if offsets is not None:
            raise ValueError("indices were specified twice")
        base, offsets = base.buffer, base.indices
    type_ = _memref(base)
    kind = base.dtype
    base = base.handle
    if type_.memory_space != _space_attr(AddressSpace.UB):
        raise ValueError("SIMD memory operations require a UB buffer")
    if offsets is None and default:
        offsets = (0,) * type_.rank
    indices = _dimensions(offsets, "offsets", 0) if offsets is not None else ()
    if len(indices) != type_.rank:
        raise ValueError("SIMD memory operation requires one index per dimension")
    return base, indices, type_, kind


def vlds(ptr, offsets=None, *, dist=LOAD_DIST.NORM, elem=None):
    """Vector-register load from UB (``ave.hir.vload``).

    :param ptr: ``Buffer`` in UB, or a subscripted element range
        ``buf[i0, i1, ...]`` whose indices become the offsets
    :param offsets: index values (int / constexpr / tensor), one per memref
        dim; omit when ``ptr`` is a subscripted buffer
    :param dist: load distribution, a :class:`LOAD_DIST` member (default
        ``LOAD_DIST.NORM``); the plain string of the same name is also
        accepted
    :param elem: result element dtype; defaults to the buffer element type.
        Use ``tla.float8e4nv`` (E4M3FN) for the packed FP8 profile.
    :return: full vector register (2048 bits, or 4096 bits for i64/u64)
    """
    ptr, offsets, type_, kind = _address(ptr, offsets)
    kind = kind if elem is None else _dtype(elem)
    return _load(ptr, offsets, kind, dist)


def _load(ptr, offsets, kind, dist):
    dist = LOAD_DIST(dist)
    if dist in (LOAD_DIST.DINTLV_B16, LOAD_DIST.DINTLV_B32):
        raise ValueError("use vld2 for a deinterleaving load")
    dist = ave.LoadDist[dist.value]
    result_type = vector_type(_lanes(kind), kind).to_ir()
    return Vector(
        ave.VFLoadOp(
            result_type, None, dist, ptr, [_index(i) for i in offsets]
        ).results[0],
        kind,
    )


def vsts(ptr, offsets_or_val, val=None, *, dist=None, mask=None):
    """Vector-register masked store to UB (``ave.hir.masked_store``).

    :param ptr: ``Buffer`` in UB, or a subscripted element range
        ``buf[i0, i1, ...]`` whose indices become the offsets
    :param offsets_or_val: index values (int / constexpr / tensor), one per
        memref dim; or the vector register to store when ``ptr`` is a
        subscripted buffer
    :param val: vector register to store
    :param dist: store distribution; defaults to ``NORM_B32``
    """
    if isinstance(ptr, BufferAccess):
        offsets, val = None, offsets_or_val
    else:
        offsets = offsets_or_val
    ptr, offsets, _, _ = _address(ptr, offsets)
    val = _vector(val)
    dist = "NORM_B32" if dist is None else dist
    pred = _mask(mask, val.shape[0])
    ave.VFMaskedStoreOp(
        ave.StoreDist[dist], ptr, [_index(i) for i in offsets], pred, val.handle
    )


def _predicate_address(ptr, offsets, count):
    ptr, offsets, type_, kind = _address(ptr, offsets)
    strides, pointer_offset = type_.get_strides_and_offset()
    if (
        type_.rank != 1
        or strides != [1]
        or str(type_.element_type) not in ("i8", "ui8")
    ):
        raise ValueError(
            "predicate memory operations expect a contiguous UB byte buffer"
        )
    offset = offsets[0]
    if type(offset) is int and (offset % 32 or offset + count > type_.shape[0]):
        raise ValueError(
            "predicate byte range must be 32-byte aligned and inside the buffer"
        )
    if pointer_offset % 32:
        raise ValueError("predicate buffer base must be 32-byte aligned")
    offset = _index(offset)
    if type_.layout != ir.AffineMapAttr.get(ir.AffineMap.get_identity(type_.rank)):
        metadata = memref.ExtractStridedMetadataOp(ptr)
        base_offset, size = metadata.results[1:3]
        offset = arith.AddIOp(base_offset, offset).result
        extent = arith.AddIOp(base_offset, size).result
        dynamic = ir.ShapedType.get_dynamic_size()
        base = ir.MemRefType.get(
            [dynamic], ir.IntegerType.get_signless(8), memory_space=type_.memory_space
        )
        ptr = memref.ReinterpretCastOp(
            base, ptr, [], [extent], [], [0], [dynamic], [1]
        ).result
    bits = ir.MemRefType.get(
        [256], ir.IntegerType.get_signless(1), memory_space=type_.memory_space
    )
    return memref.ViewOp(bits, ptr, offset, []).result


def pld(ptr, offsets=None, *, width=8, dist=PRED_DIST.NORM):
    """Load a packed predicate from a contiguous byte UB buffer.

    ``width`` (8/16/32) sets the data-lane density and the returned predicate
    has 2048/width lanes. ``dist`` is a :class:`PRED_DIST` member (default
    ``PRED_DIST.NORM``); the plain string of the same name is also accepted.
    Bits are LSB-first within bytes: NORM reads bit i, US reads bit i//2,
    DS reads bit 2*i. Offsets are in bytes. Reserve 32
    readable bytes (64 for DS) at the address, aligned to 32 bytes.
    Dynamic addresses must satisfy the same bounds and alignment constraints.
    This is an unmasked load with no destination-preserving merging mode.
    """
    if type(width) is not int or width not in (8, 16, 32):
        raise ValueError("pld width must be 8, 16 or 32")
    dist = PRED_DIST(dist)
    ptr = _predicate_address(ptr, offsets, 64 if dist is PRED_DIST.DS else 32)
    op = ave.VFLoadOp(
        vector_type(2048 // width, "i1").to_ir(),
        None,
        ave.LoadDist[dist.value],
        ptr,
        [_constant("index", 0)],
    )
    op.operation.attributes["functionType"] = ave.FunctionDistTypeAttr.get(
        ave.FunctionDistType[f"PB{width}"]
    )
    return Vector(op.results[0], "i1")


def pst(ptr, offsets_or_val, val=None):
    """Store a predicate as LSB-first packed bits in a byte UB buffer.

    The predicate's 256/128/64 lanes determine PB8/PB16/PB32 density.
    There is no store mask or merging mode: every predicate bit is stored.
    Writes exactly 32/16/8 bytes respectively. Offsets are in bytes and
    must be 32-byte aligned. Dynamic offsets must satisfy the same bounds
    and alignment requirements as static offsets.
    """
    if isinstance(ptr, BufferAccess):
        offsets, val = None, offsets_or_val
    else:
        offsets = offsets_or_val
    val = _vector(val)
    lanes = val.shape[0]
    if val.dtype != "i1" or lanes not in (64, 128, 256):
        raise ValueError("pst requires a 64/128/256-lane predicate")
    ptr = _predicate_address(ptr, offsets, lanes // 8)
    pred = ave.VFPgeOp(val.type, ave.PgePattern.ALL).result
    op = ave.VFMaskedStoreOp(
        ave.StoreDist.NORM_B8, ptr, [_constant("index", 0)], pred, val.handle
    )
    op.operation.attributes["functionType"] = ave.FunctionDistTypeAttr.get(
        ave.FunctionDistType[f"PB{2048 // lanes}"]
    )


def _indexed(ptr):
    ptr, offsets, type_, kind = _address(ptr, None, default=True)
    if type_.rank != 1 or type_.get_strides_and_offset()[0] != [1]:
        raise ValueError(
            "indexed SIMD operations require a contiguous one-dimensional UB buffer"
        )
    if (
        type(offsets[0]) is int
        and type_.has_static_shape
        and offsets[0] >= type_.shape[0]
    ):
        raise ValueError("SIMD base offset is outside the buffer")
    return ptr, offsets, kind


def _indices(index, lanes, width):
    index = _vector(index)
    if index.dtype != f"ui{width}" or index.shape != (lanes,):
        raise ValueError(f"expected {lanes} uint{width} indices")
    return index.handle


def vgather(ptr, index, mask=None, mode=MODE.ZEROING):
    """Gather a full register from contiguous UB using element indices.

    Supports signed/unsigned 16/32-bit integers and f16/bf16/f32 data.
    32-bit data requires 64 uint32 indices; 16-bit data requires 128 uint16
    indices. 8-bit data is not supported by this interface yet.

    ``ptr`` is a 1-D buffer or ``buf[base_offset]``; the base offset and
    indices are in elements. Active indices must be in bounds. The mask
    has one predicate lane per result lane and suppresses inactive memory
    accesses. Both modes return zero for inactive lanes, using the same
    masked gather without an extra select. Preserve old values with vsel.
    """
    ptr, offsets, kind = _indexed(ptr)
    if kind.primitive_bitwidth not in (16, 32):
        raise ValueError("vgather supports 16- and 32-bit values")
    _mode(mode)
    lanes = _lanes(kind)
    indices = _indices(index, lanes, kind.primitive_bitwidth)
    pred = _mask(mask, lanes)
    result_type = vector_type(lanes, kind).to_ir()
    return Vector(
        ave.VFGatherOp(
            result_type, ptr, [_index(i) for i in offsets], indices, pred
        ).result,
        kind,
    )


def vld(ptr, index, mask=None, mode=MODE.ZEROING):
    """Indexed UB load, using :func:`vgather` and its element-index contract.

    This exposes full-register indexed loads without CANN's vector_address
    object or distribution controls. It does not update address state.
    Only 16/32-bit data is supported, using one AVE gather.
    """
    return vgather(ptr, index, mask=mask, mode=mode)


def vgatherb(base, index, mask=None):
    """Gather eight 32-byte blocks using byte offsets in index lanes 0..7.

    Initially supports int32/uint32/float32 UB data and 64 uint32 indices.
    Offsets must be four-byte aligned and active lanes must be in bounds.
    AVE expands each block into element indices for the existing gather;
    masked lanes do not access memory.
    """
    ptr, offsets, kind = _indexed(base)
    if kind not in ("i32", "ui32", "f32"):
        raise ValueError("vgatherb requires 32-bit data")
    indices, pred = _indices(index, 64, 32), _mask(mask, 64)
    result_type = vector_type(64, kind).to_ir()
    return Vector(
        ave.VFBlockGatherOp(
            result_type, ptr, [_index(i) for i in offsets], indices, pred
        ).result,
        kind,
    )


def vscatter(src, dst, index, mask=None):
    """Scatter a 32-bit register to UB using uint32 element indices.

    Active indices must be in bounds and distinct. Inactive lanes do not
    write. Use membar("VST_VLD") before a dependent vector load.
    """
    dst, offsets, kind = _indexed(dst)
    src = _vector(src)
    if kind not in ("i32", "ui32", "f32") or src.dtype != kind or src.shape != (64,):
        raise ValueError(
            "vscatter requires a full 32-bit vector matching the destination"
        )
    indices, pred = _indices(index, 64, 32), _mask(mask, 64)
    ave.VFScatterOp(dst, [_index(i) for i in offsets], indices, pred, src.handle)


def vld2(src, dist=LOAD_DIST.DINTLV_B16, off=None):
    """Load two contiguous registers and return their even/odd lanes.

    ``dist`` is a :class:`LOAD_DIST` member (default ``LOAD_DIST.DINTLV_B16``);
    only ``DINTLV_B16`` / ``DINTLV_B32`` are legal and must match the element
    width.  The plain string of the same name is also accepted.  Loads a
    contiguous one-dimensional UB buffer.
    ``off`` is an additional element offset. The complete two-register
    range must be readable; this load has no mask or address update.
    """
    src, offsets, kind = _indexed(src)
    width = kind.primitive_bitwidth
    if width not in (16, 32) or LOAD_DIST(dist).value != f"DINTLV_B{width}":
        raise ValueError("vld2 distribution must match 16/32-bit data")
    base = offsets[0] if off is None else _add(offsets[0], off)
    lanes = _lanes(kind)
    type_ = ir.MemRefType(src.type)
    if (
        type(base) is int
        and type_.has_static_shape
        and not 0 <= base <= type_.shape[0] - 2 * lanes
    ):
        raise ValueError("vld2 range is outside the buffer")
    result_type = vector_type(lanes, kind).to_ir()
    op = ave.VFLoadOp(
        result_type,
        result_type,
        ave.LoadDist[LOAD_DIST(dist).value],
        src,
        [_index(base)],
    )
    _, view_offset = type_.get_strides_and_offset()
    if (
        type(base) is not int
        or type_.is_dynamic_stride_or_offset(view_offset)
        or (view_offset + base) * (width // 8) % 32
    ):
        op.attributes["ave.unaligned_ub_access"] = ir.Attribute.parse(
            "#ave.unaligned_ub_access"
        )
    return tuple(Vector(result, kind) for result in op.results)


def vmul(lhs, rhs, mask=None, mode=MODE.ZEROING):
    """Elementwise vector multiply (``ave.hir.vmul``).

    Each active lane computes ``lhs * rhs``.  Both operands must have the same
    dtype and lane count.  No broadcasting or implicit dtype conversion is
    performed.

    :param lhs: First vector register.
    :param rhs: Second vector register with the same dtype and lane count as
        ``lhs``.
    :param mode: Predication mode, ``MODE.ZEROING`` (default) or
        ``MODE.MERGING``.
    :return: Product vector with the same dtype and lane count as the inputs.

    Supported element types in the current AVE regbase lowering are
    f16/bf16/f32, i8/i16/i32 and u8/u16/u32.  Integer results wrap modulo the
    element width.  The i64/u64 vector forms are not wired into this lowering
    path.

    .. note::
        ``MODE.MERGING`` uses a zero merge source; it does not preserve the
        previous destination lanes.
    """
    return _binary("vmul", ave.VFMulOp, lhs, rhs, mask, mode)


def vadd(src0, src1, mask=None, mode=MODE.ZEROING):
    """Elementwise vector add (``ave.hir.vadd``).

    :param src0: first vector register
    :param src1: second vector register (same type as ``src0``)
    :param mode: ``MODE.ZEROING`` (default) or ``MODE.MERGING``.  MERGING
        materializes a same-typed ``+0`` merge source and selects it for the
        inactive lanes; it does not preserve ``src0``.
    """
    return _binary("vadd", ave.VFAddOp, src0, src1, mask, mode)


def vsub(lhs, rhs, mask=None, mode=MODE.ZEROING):
    """Elementwise vector subtract (``ave.hir.vsub``).

    Each active lane computes ``lhs - rhs``.  Both operands must have the same
    dtype and lane count.  No broadcasting or implicit dtype conversion is
    performed.

    :param lhs: Minuend vector register.
    :param rhs: Subtrahend vector register with the same dtype and lane count
        as ``lhs``.
    :param mode: Predication mode, ``MODE.ZEROING`` (default) or
        ``MODE.MERGING``.
    :return: Difference vector with the same dtype and lane count as the
        inputs.

    Supported element types in the current AVE regbase lowering are
    f16/bf16/f32, i8/i16/i32 and u8/u16/u32.  Integer results wrap modulo the
    element width; unsigned operands use their raw two's-complement bit
    pattern.  The i64/u64 vector forms are not wired into this lowering path.

    .. note::
        ``MODE.MERGING`` uses a zero merge source; it does not preserve the
        previous destination lanes or ``lhs`` on inactive lanes.
    """
    return _binary("vsub", ave.VFSubOp, lhs, rhs, mask, mode)


def vor(lhs, rhs, mask=None, mode=MODE.ZEROING):
    """Elementwise bitwise OR (``ave.hir.vor``).

    Each active lane computes ``lhs | rhs`` on the raw element bit pattern.
    Both operands must have the same dtype and lane count.  No broadcasting
    or implicit dtype conversion is performed.

    :param lhs: First vector register.
    :param rhs: Second vector register with the same dtype and lane count as
        ``lhs``.
    :param mode: Predication mode, ``MODE.ZEROING`` (default) or
        ``MODE.MERGING``.
    :return: OR result with the same dtype and lane count as the inputs.

    Supported element types in the current AVE regbase lowering are
    f16/bf16/f32, i8/i16/i32 and u8/u16/u32.  Floating-point operands are
    ORed as bit patterns, not as floating-point logical values.

    .. note::
        ``MODE.MERGING`` uses a zero merge source; it does not preserve the
        previous destination lanes.
    """
    return _binary("vor", ave.VFOrOp, lhs, rhs, mask, mode)


def vand(src0, src1, mask=None, mode=MODE.ZEROING):
    """Elementwise bitwise AND (``ave.hir.vand``).

    :param src0: first vector register
    :param src1: second vector register (same type as ``src0``)
    :param mode: ``MODE.ZEROING`` (default) zeroes the inactive lanes;
        ``MODE.MERGING`` keeps ``src0`` there (see :class:`MODE`)
    """
    return _binary("vand", ave.VFAndOp, src0, src1, mask, mode, merge=True)


def vxor(lhs, rhs, mask=None, mode=MODE.ZEROING):
    """Elementwise bitwise XOR (``ave.hir.vxor``).

    Each active lane computes ``lhs ^ rhs`` on the raw element bit pattern.
    Both operands must have the same dtype and lane count.  No broadcasting
    or implicit dtype conversion is performed.

    :param lhs: First vector register.
    :param rhs: Second vector register with the same dtype and lane count as
        ``lhs``.
    :param mode: Predication mode, ``MODE.ZEROING`` (default) or
        ``MODE.MERGING``.
    :return: XOR result with the same dtype and lane count as the inputs.

    Supported element types in the current AVE regbase lowering are
    f16/bf16/f32, i8/i16/i32 and u8/u16/u32.  Floating-point operands are
    XORed as bit patterns, not as floating-point logical values.

    .. note::
        ``MODE.MERGING`` uses a zero merge source; it does not preserve the
        previous destination lanes.
    """
    return _binary("vxor", ave.VFXorOp, lhs, rhs, mask, mode)


def vmod(lhs, rhs):
    """Elementwise integer modulo (``ave.hir.vmod``) under an all-true mask.
    """
    return _binary("vmod", ave.VFModOp, lhs, rhs, None, MODE.ZEROING)


def vabsdif(lhs, rhs, mask=None, mode=MODE.ZEROING):
    """Fused absolute difference (``ave.hir.vabs_diff``).

    Computes ``abs(lhs - rhs)`` in one instruction.  Both operands must have
    the same dtype and lane count.  This op performs no broadcasting and no
    implicit dtype conversion.

    Supported element types: f16/f32.  Full-register lane counts are 128 and
    64 respectively.  The AVE dialect also has integer absolute-difference
    intrinsics, but they are not wired into the current TLA lowering.

    :param lhs: Minuend vector register.
    :param rhs: Subtrahend vector register with the same dtype and lane count.
    :param mode: Predication mode.  ``MODE.ZEROING`` emits the bare masked
        AVE op; ``MODE.MERGING`` emits the same op plus a same-typed ``+0``
        merge source selected by ``ave.hir.vsel``.  ``MERGING`` does not
        preserve previous destination lanes.
    :return: Vector with the same dtype and lane count as the inputs.
    """
    return _binary("vabsdif", ave.VFAbsDiffOp, lhs, rhs, mask, mode)


def vexpdif(lhs, rhs, mask=None, mode=MODE.ZEROING):
    """Fused exponential difference (``ave.hir.vexpdif``).

    Computes ``exp(lhs - rhs)`` in one instruction.  Both operands must have
    the same dtype and lane count.  This op performs no broadcasting and no
    implicit dtype conversion.

    Supported element types: f32 in the validated TLA contract.  The AVE TD,
    intrinsic lowering and CCE stub also list f16, but the f16 simulator path
    is not part of the current stable test contract.  f32 uses 64 lanes;
    f16, when used, uses 128 lanes.

    :param lhs: First vector register.
    :param rhs: Second vector register with the same dtype and lane count.
    :param mode: Predication mode.  ``MODE.ZEROING`` emits the bare masked
        AVE op; ``MODE.MERGING`` emits the same op plus a same-typed ``+0``
        merge source selected by ``ave.hir.vsel``.  ``MERGING`` does not
        preserve previous destination lanes.
    :return: Vector with the same dtype and lane count as the inputs.

    .. note::
        ``vexpdif`` is the fused ``exp(lhs - rhs)`` instruction.  Do not
        assume it is interchangeable with ``vexp(lhs - rhs)`` for all
        precisions; the fused instruction has its own hardware rounding.
    """
    return _binary("vexpdif", ave.VFExpdifOp, lhs, rhs, mask, mode)


def vprelu(src0, src1, mask=None):
    """Parametric ReLU with per-lane slopes (``ave.hir.vprelu``).

    Computes ``dst = src0 >= 0 ? src0 : src1 * src0`` under the predicate.

    :param src0: Value vector register.
    :param src1: Per-lane slope vector with the same dtype and lane count as
        ``src0``.
    :return: Vector with the same dtype and lane count as ``src0``.

    Only f16/f32 are supported.  Inactive lanes use zeroing predication.
    """
    return _binary("vprelu", ave.VFPReluOp, src0, src1, mask, MODE.ZEROING)


def vmin(src0, src1, mask=None, mode=MODE.ZEROING):
    return _binary(
        "vmin",
        ave.VMinUIOp if _vector(src0).dtype.is_int_unsigned() else ave.VFMinOp,
        src0,
        src1,
        mask,
        mode,
    )


def vmax(src0, src1, mask=None, mode=MODE.ZEROING):
    return _binary(
        "vmax",
        ave.VMaxUIOp if _vector(src0).dtype.is_int_unsigned() else ave.VFMaxOp,
        src0,
        src1,
        mask,
        mode,
    )


def _precision(precision, name):
    if precision is None or precision is PRECISION.FTZ_TRUE:
        return False
    if name == "vdiv" and isinstance(precision, PRECISION):
        return True
    raise ValueError(f"{name} does not support precision {precision!r}")


def vdiv(src0, src1, mask=None, mode=MODE.ZEROING, precision=None):
    src0 = _vector(src0)
    unsigned = src0.dtype.is_int_unsigned()
    exact = _precision(precision, "vdiv")
    if exact and src0.dtype != "f32":
        raise ValueError("vdiv exact precision requires float32 operands")
    op = ave.VFDivFHPOp if exact else ave.VFDivOp
    attrs = {"cast": hivm.TypeFn.cast_unsigned} if unsigned else {}
    result = _binary("vdiv", op, src0, src1, mask, mode, **attrs)
    if (
        unsigned
        and src0.dtype != "ui64"
        and mask is not None
        and _mode(mode) == "zeroing"
    ):
        result = vsel(mask, result, vxor(src0, src0))
    return result


def vadds(src, scalar, mask=None, mode=MODE.ZEROING):
    """Elementwise vector-scalar add (``ave.hir.vadds``).

    :param src: source vector register
    :param scalar: Python scalar or rank-0 tensor of the register's dtype
    :param mode: ``MODE.ZEROING`` (default) or ``MODE.MERGING``
    """
    return _with_scalar("vadds", ave.VFAddsOp, src, scalar, mask, mode)


def vmuls(src, scalar, mask=None, mode=MODE.ZEROING):
    """Elementwise vector-scalar multiply (``ave.hir.vmuls``).

    :param src: source vector register
    :param scalar: Python scalar or rank-0 tensor of the register's dtype
    :param mode: ``MODE.ZEROING`` (default) zeroes the inactive lanes;
        ``MODE.MERGING`` keeps ``src`` there (see :class:`MODE`)
    """
    return _with_scalar("vmuls", ave.VFMulsOp, src, scalar, mask, mode, merge=True)


def vlrelu(src, alpha, mask=None):
    """Leaky ReLU with a scalar slope (``ave.hir.vlrelus``).

    Computes ``dst = src >= 0 ? src : alpha * src`` under the predicate.

    :param src: Value vector register.
    :param alpha: Slope for negative lanes, as a Python/``tla.constexpr``
        number or a scalar tensor.  It is materialized at the vector element
        type.
    :return: Vector with the same dtype and lane count as ``src``.

    Only f16/f32 are supported.  Inactive lanes use zeroing predication.
    """
    return _with_scalar("vlrelu", ave.VFLRelusOp, src, alpha, mask, MODE.ZEROING)


def vmaxs(src0, scalar, mask=None, mode=MODE.ZEROING):
    """Vector-vs-scalar maximum (``ave.hir.vmaxs`` / ``ave.hir.vumaxs``).

    The scalar operand must have exactly the vector's element type; it is
    either a constexpr number or a same-typed scalar tensor.  Constexpr
    integers are materialized with an exact integer constant (no Python double
    round-trip), so i64 values above 2**53 stay exact.  Unsigned 64-bit
    constexprs are passed as the equivalent two's-complement i64 bits, so the
    whole ``[0, 2**64)`` range is accepted (and out-of-range values raise
    ``ValueError``).

    :param scalar: constexpr number or scalar tensor, element type of ``src0``
    :param mode: ``MODE.ZEROING`` emits the bare masked AVE op;
        ``MODE.MERGING`` appends ``vsel(mask, result, src0)`` so inactive
        lanes retain their original ``src0`` values. ZEROING leaves inactive
        lanes zero; because the 64-bit fallback ignores its mask, i64/u64 with
        an explicit mask additionally select zero.
    Supported element types: f16/f32/i8/i16/i32/i64 (u8/u16/u32/u64); the AVE
    vector-scalar contract has no bf16/f8 scalar slot.
    """
    src = _vector(src0)
    op = ave.VMaxsUIOp if src.dtype.is_int_unsigned() else ave.VFMaxsOp
    result = _with_scalar("vmaxs", op, src, scalar, mask, mode, merge=True)
    if (
        src.dtype.primitive_bitwidth == 64
        and mask is not None
        and _mode(mode) == "zeroing"
    ):
        return vsel(mask, result, vxor(src, src))
    return result


def vmins(src, scalar, mask=None, mode=MODE.ZEROING):
    """Vector-scalar minimum (``ave.hir.vmins`` / ``ave.hir.vumins``).

    Each active lane computes ``min(src_lane, scalar)``.  Unsigned integer
    inputs select the unsigned AVE form; signed and floating-point inputs use
    the signed form.  No vector broadcasting or implicit dtype conversion is
    performed.

    :param src: Source vector register.
    :param scalar: Scalar bound as a Python/``tla.constexpr`` number or a
        scalar tensor.  It is materialized at the vector element type.
    :param mode: Predication mode, ``MODE.ZEROING`` (default) or
        ``MODE.MERGING``.
    :return: Minimum vector with the same dtype and lane count as ``src``.

    Supported element types are f16/f32, i8/i16/i32 and u8/u16/u32.  bf16,
    fp8, i64 and u64 are not supported by this vector-scalar path.

    .. note::
        ``MODE.MERGING`` uses a zero merge source; it does not preserve
        ``src`` or the previous destination lanes.
    """
    src = _vector(src)
    if _tag(src.dtype) not in ("i8", "i16", "i32", "f16", "f32"):
        raise ValueError(
            "vmins requires an 8/16/32-bit integer or float16/float32 vector"
        )
    op = ave.VMinsUIOp if src.dtype.is_int_unsigned() else ave.VFMinsOp
    return _with_scalar("vmins", op, src, scalar, mask, mode)


def _shift(name, op, lhs, rhs, mask, mode, scalar=False):
    lhs = _vector(lhs)
    _supported(name, lhs.dtype)
    if scalar:
        if type(rhs) is int and not -32768 <= rhs <= 32767:
            raise ValueError("shift scalar does not fit int16")
        rhs = _scalar_operand(rhs, lhs.dtype, name)
    else:
        lhs, rhs = _matching(lhs, rhs)
        rhs = rhs.handle
    pred = _mask(mask, lhs.shape[0])
    mode = _mode(mode)
    result = op(
        lhs.type, lhs.handle, rhs, pred, _constant("i1", lhs.dtype.is_int_signed())
    ).result
    return _masked_result(result, lhs.dtype, pred, mode)


def vshl(src0, src1, mask=None, mode=MODE.ZEROING):
    """Elementwise vector left shift (``ave.hir.vshl``).

    Each lane computes ``src0 << src1`` under the predicate.

    :param src0: Value vector register.
    :param src1: Shift-amount vector register with the same dtype and lane
        count as ``src0``.
    :param mode: Predication mode, ``MODE.ZEROING`` (default) or
        ``MODE.MERGING``.
    :return: Shifted vector with the same dtype and lane count as ``src0``.

    Supported element types: i8/i16/i32 and u8/u16/u32.  The AVE shift
    lowering has no i64 path and CCE has no i64 vector-shift overload.

    .. note::
        ``MODE.MERGING`` uses a zero merge source; it does not preserve the
        previous destination lanes.
    """
    return _shift("vshl", ave.VFShlOp, src0, src1, mask, mode)


def vshr(src0, src1, mask=None, mode=MODE.ZEROING):
    """Elementwise vector right shift (``ave.hir.vshr``).

    Each lane computes ``src0 >> src1`` under the predicate.  The AVE
    ``sign`` operand selects arithmetic (signed) or logical (unsigned) right
    shift from the frontend dtype.

    :param src0: Value vector register.
    :param src1: Shift-amount vector register with the same dtype and lane
        count as ``src0``.
    :param mode: Predication mode, ``MODE.ZEROING`` (default) or
        ``MODE.MERGING``.
    :return: Shifted vector with the same dtype and lane count as ``src0``.

    Supported element types: i8/i16/i32 and u8/u16/u32.  The AVE shift
    lowering has no i64 path and CCE has no i64 vector-shift overload.

    .. note::
        ``MODE.MERGING`` uses a zero merge source; it does not preserve the
        previous destination lanes.
    """
    return _shift("vshr", ave.VFShrOp, src0, src1, mask, mode)


def vshls(src, scalar, mask=None, mode=MODE.ZEROING):
    """Elementwise left shift by a scalar amount (``ave.hir.vshls``).

    Each lane computes ``src << scalar`` under the predicate.

    :param src: Value vector register.
    :param scalar: Shift amount as a Python/``tla.constexpr`` integer or a
        scalar tensor.  The value is materialized at the vector element type.
    :param mode: Predication mode, ``MODE.ZEROING`` (default) or
        ``MODE.MERGING``.
    :return: Shifted vector with the same dtype and lane count as ``src``.

    Supported element types: i8/i16/i32 and u8/u16/u32.  Compile-time scalar
    values must fit the CCE int16 shift slot; runtime scalar tensors are not
    range-checked at compile time.

    .. note::
        ``MODE.MERGING`` uses a zero merge source; it does not preserve the
        previous destination lanes.
    """
    return _shift("vshls", ave.VFShlsOp, src, scalar, mask, mode, scalar=True)


def vshrs(src, scalar, mask=None, mode=MODE.ZEROING):
    """Right shift each lane by a scalar amount (``ave.hir.vshrs``).

    Signed i8/i16/i32 inputs use arithmetic shift; unsigned u8/u16/u32
    inputs use logical shift. The result preserves the source type.
    ``scalar`` may be a Python/constexpr integer or a scalar tensor of the
    source dtype, and its value must fit the CCE int16 shift slot.
    Runtime scalar values are not range-checked at compile time.

    ``mask=None`` enables every lane. Both ZEROING and the existing MERGING
    compatibility mode produce zero in inactive lanes; no prior destination
    value is preserved.
    """
    return _shift("vshrs", ave.VFShrsOp, src, scalar, mask, mode, scalar=True)


def vmula(acc, src0, src1, mask=None, mode=MODE.ZEROING):
    """Vector multiply-accumulate (``ave.hir.vmula``): ``acc + src0 * src1``.

    :param acc: accumulator vector register
    :param src0: first product operand
    :param src1: second product operand (same type as ``acc``)
    :param mode: ``MODE.ZEROING`` (default) zeroes the inactive lanes;
        ``MODE.MERGING`` keeps ``acc`` there -- exactly CANN's dst-preserving
        predicate for an accumulator destination (see :class:`MODE`)
    """
    acc, src0 = _matching(acc, src0)
    _, src1 = _matching(acc, src1)
    pred = _mask(mask, acc.shape[0])
    result = ave.VFMulaOp(acc.type, acc.handle, src0.handle, src1.handle, pred).result
    return _masked_result(result, acc.dtype, pred, _mode(mode), acc.handle)


def vmadd(acc, src0, src1, mask=None, mode=MODE.ZEROING):
    """Vector multiply-add (``ave.hir.vmula``): ``acc + src0 * src1``.

    TileLang-facing alias of :func:`vmula`; both lower to the same
    ``ave.hir.vmula`` meta-op, and ``MODE.MERGING`` keeps ``acc`` on the
    inactive lanes.
    """
    return vmula(acc, src0, src1, mask, mode)


def vaxpy(acc, src, scalar, mask=None, mode=MODE.ZEROING):
    """Vector AXPY (``acc + scalar * src``), composed as an unmasked
    ``vmuls`` followed by a masked ``vadd``.

    :param acc: accumulator vector register
    :param src: source vector register (same type as ``acc``)
    :param scalar: Python scalar or rank-0 tensor of the register's dtype
    :param mode: ``MODE.ZEROING`` (default) zeroes the inactive lanes;
        ``MODE.MERGING`` keeps ``acc`` there, via the merge select on the
        final ``vadd`` (see :class:`MODE`)
    """
    acc, src = _matching(acc, src)
    pred = _mask(mask, acc.shape[0])
    result = vadd(acc, vmuls(src, scalar), mask)
    return _masked_result(result.handle, acc.dtype, pred, _mode(mode), acc.handle)


def vexp(src, mask=None, mode=MODE.ZEROING, precision=None):
    _precision(precision, "vexp")
    return _unary("vexp", ave.VFExpOp, src, mask, mode)


def vabs(src, mask=None, mode=MODE.ZEROING):
    """Elementwise absolute value (``ave.hir.vabs``).

    Computes ``abs(src)`` for each active lane and returns a vector with the
    same dtype and lane count as ``src``.  The operation is a signed absolute
    value; unsigned integer registers are rejected instead of being silently
    interpreted with signed hardware semantics.

    Supported element types: f16/f32 and signed i8/i16/i32/i64.  Full-register
    lane counts are 256 (i8), 128 (i16/f16), 64 (i32/f32), and 64 for i64
    (4096-bit).

    :param src: Source vector register.
    :param mode: Predication mode.  ``MODE.ZEROING`` emits the bare masked
        AVE op; ``MODE.MERGING`` emits the same op plus a same-typed ``+0``
        merge source selected by ``ave.hir.vsel``.  ``MERGING`` does not
        preserve previous destination lanes.
    :return: Vector with the same dtype and lane count as ``src``.

    .. note::
        For unsigned integer values use an explicit select/compare sequence
        when the value range can include the sign bit.
    """
    return _unary("vabs", ave.VFAbsOp, src, mask, mode)


def vneg(src, mask=None, mode=MODE.ZEROING):
    """Elementwise negation (``ave.hir.vneg``).

    Computes two's-complement negation for integer registers and floating
    point negation for f16/f32.  The result has the same dtype and lane count
    as ``src``; no implicit dtype conversion is performed.

    Supported element types: f16/f32 and signed or unsigned 8/16/32/64-bit
    integers.  Full-register lane counts are 256 (8-bit), 128 (16-bit/f16),
    64 (32-bit/f32), and 64 for 64-bit integers (4096-bit).  The 64-bit forms
    use the dedicated 2xVL library wrappers.

    :param src: Source vector register.
    :param mode: Predication mode.  ``MODE.ZEROING`` emits the bare masked
        AVE op; ``MODE.MERGING`` emits the same op plus a same-typed ``+0``
        merge source selected by ``ave.hir.vsel``.  ``MERGING`` does not
        preserve previous destination lanes.
    :return: Vector with the same dtype and lane count as ``src``.
    """
    return _unary("vneg", ave.VFNegOp, src, mask, mode)


def vnot(src, mask=None, mode=MODE.ZEROING):
    """Elementwise bitwise NOT (``ave.hir.vnot``).

    Inverts every bit of each active lane.  For floating-point registers this
    is a bit-pattern operation, not a logical negation and not a comparison
    result.  The returned vector has the same dtype and lane count as ``src``.

    Supported element types: f16/f32 and signed or unsigned 8/16/32/64-bit
    integers.  Full-register lane counts are 256 (8-bit), 128 (16-bit/f16),
    64 (32-bit/f32), and 64 for 64-bit integers (4096-bit).

    :param src: Source vector register.
    :param mode: Predication mode.  ``MODE.ZEROING`` emits the bare masked
        AVE op; ``MODE.MERGING`` emits the same op plus a same-typed ``+0``
        merge source selected by ``ave.hir.vsel``.  ``MERGING`` does not
        preserve previous destination lanes.
    :return: Vector with the same dtype and lane count as ``src``.

    .. note::
        This is a bitwise operation.  For logical conditions use
        :func:`vcmp` and :func:`vsel`.
    """
    return _unary("vnot", ave.VFNotOp, src, mask, mode)


def vrelu(src, mask=None, mode=MODE.ZEROING):
    """Elementwise rectified linear unit (``ave.hir.vrelu``).

    Computes ``max(src, 0)`` for each active lane.  The result has the same
    dtype and lane count as ``src``; no implicit dtype conversion is
    performed.

    Supported element types: f16/f32/i32.  Full-register lane counts are 128
    (f16), 64 (f32), and 64 (i32).  There is no dedicated 8/16/64-bit or
    unsigned-integer ReLU lowering.

    :param src: Source vector register.
    :param mode: Predication mode.  ``MODE.ZEROING`` emits the bare masked
        AVE op; ``MODE.MERGING`` emits the same op plus a same-typed ``+0``
        merge source selected by ``ave.hir.vsel``.  ``MERGING`` does not
        preserve previous destination lanes.
    :return: Vector with the same dtype and lane count as ``src``.

    .. note::
        For other supported dtypes use ``vmax(src, vdup(0, dtype))``.
    """
    return _unary("vrelu", ave.VFReluOp, src, mask, mode)


def vsqrt(src, mask=None, mode=MODE.ZEROING, precision=None):
    """Elementwise square root (``ave.hir.vsqrt``).

    Computes the square root of each active lane using the hardware SFU
    instruction.  The result has the same dtype and lane count as ``src``.
    Negative inputs follow the hardware specification; this wrapper does not
    clamp or sanitize them.

    Supported element types: f16/f32.  Full-register lane counts are 128 and
    64 respectively.  There is no integer or 64-bit square-root lowering.

    :param src: Source vector register.
    :param mode: Predication mode.  ``MODE.ZEROING`` emits the bare masked
        AVE op; ``MODE.MERGING`` emits the same op plus a same-typed ``+0``
        merge source selected by ``ave.hir.vsel``.  ``MERGING`` does not
        preserve previous destination lanes.
    :param precision: ``None`` or ``PRECISION.FTZ_TRUE`` keeps the hardware SFU
        instruction.  Other precision tiers have no committed AVE lowering and
        are rejected.  Only ``tla.simd.PRECISION`` members are accepted (plain
        strings are rejected).
    :return: Vector with the same dtype and lane count as ``src``.
    """
    _precision(precision, "vsqrt")
    return _unary("vsqrt", ave.VFSqrtOp, src, mask, mode)


def vrsqrt(src):
    """Elementwise reciprocal square root (``ave.hir.vrsqrt``).
    """
    return _unary("vrsqrt", ave.VFRsqrtOp, src, None, MODE.ZEROING)


def vln(src, mask=None, mode=MODE.ZEROING):
    """Elementwise natural logarithm (``ave.hir.vln``) for f16/f32 registers.
    ``MODE.MERGING`` keeps ``src`` on the inactive lanes.

    :param src: source vector register
    :param mode: ``MODE.ZEROING`` (default) zeroes the inactive lanes;
        ``MODE.MERGING`` keeps ``src`` there (see :class:`MODE`)
    """
    if _vector(src).dtype not in ("f16", "f32"):
        raise ValueError("vln requires float16 or float32")
    return _unary("vln", ave.VFLnOp, src, mask, mode, merge=True)


def vdup(scalar, dtype, mask=None, mode=MODE.ZEROING):
    kind = _dtype(dtype)
    _supported("vdup", kind)
    lanes = _lanes(kind)
    value = _scalar_operand(scalar, kind, "vdup")
    pred = _mask(mask, lanes)
    mode = _mode(mode)
    result = ave.VFBroadcastScalarMaskOp(
        vector_type(lanes, kind).to_ir(), value, pred
    ).result
    return _masked_result(result, kind, pred, mode)


def vdups(scalar, dtype, mask=None, mode=MODE.ZEROING):
    """Masked scalar broadcast (``ave.hir.broadcast`` -> ``vdups.z``).

    Alias of :func:`vdup`: the AVE/CCE intrinsic is named ``vdups``, while the
    TileLang-facing spelling has historically been ``vdup``.  Element support,
    lane count, mask handling and mode semantics are identical to :func:`vdup`.
    """
    return vdup(scalar, dtype, mask, mode)


def vdupv(src, mask=None, pos=POS.LOWEST, mode=MODE.ZEROING):
    """Broadcast one lane of ``src`` to the full register.

    Lowers to ``ave.hir.vector_broadcast``: ``pos=POS.LOWEST`` selects lane 0
    (``vdup.z``), ``pos=POS.HIGHEST`` selects the last lane (``vdupm.z``).
    This is a single-lane broadcast, not a half-register copy.

    :param src: source vector register
    :param pos: ``POS.LOWEST`` / ``POS.HIGHEST``
    :param mode: ``MODE.ZEROING`` emits the bare masked broadcast;
        ``MODE.MERGING`` emits it plus an ``ave.hir.vsel`` that merges a
        same-typed ``+0`` SSA vector into the inactive lanes.  MERGING is not
        CANN's native dst-preserving predicate (see :class:`MODE`)
    Supported element types: the same set as :func:`vdup` plus i64/u64.
    Unlike the masked scalar ``vdups`` path (whose 64-bit wrapper drops the
    predicate), ``vector_broadcast`` has a real 64-lane library entry
    (``_mlir_ciface_vdup_int64_t`` -> ``ave_vdup_i64``) that forwards the
    predicate and the lowest/highest selector.  i64 and u64 therefore share
    the same 64-lane ``vector<64xi64>`` / ``vector<64xi1>`` ABI; prefix,
    all-false and arbitrary masks were verified with the local simulator.
    """
    src = _vector(src)
    _supported("vdupv", src.dtype)
    if pos not in (POS.LOWEST, POS.HIGHEST, "LOWEST", "HIGHEST"):
        raise ValueError("invalid vdupv lane position")
    pred = _mask(mask, src.shape[0])
    mode = _mode(mode)
    result = ave.VFBroadcastVectorOp(
        src.type, src.handle, pred, pos in (POS.LOWEST, "LOWEST")
    ).result
    return _masked_result(result, src.dtype, pred, mode)


def vsel(mask, true_val, false_val):
    """Bitwise select (``ave.hir.vsel``): ``mask ? true_val : false_val``.
    """
    true_val, false_val = _matching(true_val, false_val)
    result = ave.VFSelectOp(
        true_val.type, _mask(mask, true_val.shape[0]), true_val.handle, false_val.handle
    ).result
    return Vector(result, true_val.dtype)


def vcmp(src0, src1, mask=None, op=CMP.EQ):
    """Elementwise compare (``ave.hir.vcmp``) returning an i1 mask.

    :param src0: first vector register
    :param src1: second vector register (same type as ``src0``)
    :param op: ``CMP`` value (EQ/NE/GT/GE/LT/LE plus the explicit unsigned
        UGT/UGE/ULT/ULE variants).  For unsigned integer operands the ordered
        comparisons are mapped to their unsigned counterparts automatically.
    """
    src0, src1 = _matching(src0, src1)
    if isinstance(mask, (str, CMP)):
        op, mask = mask, None
    op = (op if isinstance(op, CMP) else CMP(str(op).upper())).value
    if op.startswith("U") and not src0.dtype.is_int():
        raise TypeError("unsigned vector comparison requires integer operands")
    if src0.dtype.is_int_unsigned() and op in ("LT", "LE", "GT", "GE"):
        op = "U" + op
    pred = _mask(mask, src0.shape[0])
    return Vector(
        ave.VFCmpOp(pred.type, ave.CmpType[op], src0.handle, src1.handle, pred).result,
        "i1",
    )


def vcmps(src, scalar, mask=None, op=CMP.LT):
    """Elementwise vector-scalar compare returning an i1 mask, composed as a
    scalar broadcast followed by ``vcmp``.

    :param src: source vector register
    :param scalar: Python scalar or rank-0 tensor of the register's dtype
    :param op: ``CMP`` value (EQ/NE/GT/GE/LT/LE plus unsigned variants)
    """
    return vcmp(src, vdup(scalar, _vector(src).dtype), mask=mask, op=op)


def vci(base):
    """Lane-index register: lane ``i`` holds ``base + i`` (``ave.hir.vci``).

    The AVE VCI lowering supports i8/i16/i32/f16/f32 element widths; this
    interface fixes the element type to i32 with 64 lanes (2048 bits).  The
    ``base`` is either a Python int / constexpr (lowered to an ``arith.constant
    i32``) or a scalar i32 tensor (e.g. ``tla.program_id(0) * 64``).

    :param base: starting index for lane 0
    """
    if type(base) is int and not -(1 << 31) <= base < (1 << 31):
        raise ValueError("vci base must fit in int32")
    if isinstance(base, Scalar) and str(base.type) != "i32":
        raise TypeError("vci base must have type int32")
    if type(base) is not int and not isinstance(base, Scalar):
        raise TypeError("vci base must be an integer scalar")
    return Vector(
        ave.VFVCIOp(
            vector_type(64, "i32").to_ir(),
            _cast(base, "i32").handle,
            ave.VCIType.INCREASE,
        ).result,
        "i32",
    )


def tail_mask(value, width=32):
    """Dynamic prefix predicate (TileLang ``update_mask``): lanes ``[0, value)``
    are true, the rest false.  Composed as ``vci(0) ULT broadcast(value)``
    over a 64-lane i32 register.

    :param value: number of leading true lanes; compile-time int or scalar
        int32 tensor
    :param width: element width of the guarded register; only 32 (the
        64-lane i32 register) is currently supported
    """
    if width != 32:
        raise ValueError("tail_mask supports width=32")
    return vcmp(vci(0), vdup(value, _dtype("i32")), op=CMP.ULT)


def pge(n, lanes):
    """Return a predicate with its first n lanes set."""
    if type(n) is not int or n not in (1, 2, 3, 4, 8, 16, 32, 64, 128):
        raise ValueError("pge requires a supported constant VL pattern")
    if type(lanes) is not int or lanes not in (32, 64, 128, 256) or n > lanes:
        raise ValueError(
            "pge requires a supported predicate width covering the pattern"
        )
    return Vector(
        ave.VFPgeOp(vector_type(lanes, "i1").to_ir(), ave.PgePattern[f"VL{n}"]).result,
        "i1",
    )


def pset(elem_width, dist=PAT.ALL):
    """Predicate register set by pattern (``ave.hir.pge <pattern>``).

    :param elem_width: element width (8/16/32/64) of the guarded register;
        the predicate has ``2048 // elem_width`` lanes
    :param dist: :class:`PAT` pattern (or its spelling), e.g. ``PAT.ALL``,
        ``PAT.VL32``, ``PAT.H``, ``PAT.M4``, ``PAT.ALLF``
    """
    if elem_width not in (8, 16, 32, 64):
        raise ValueError("pset requires widths 8, 16, 32 or 64")
    return Vector(
        ave.VFPgeOp(
            vector_type(2048 // elem_width, "i1").to_ir(),
            ave.PgePattern[str(dist).upper()],
        ).result,
        "i1",
    )


def _preg_binary(op, src0, src1, mask):
    src0, src1 = _matching(src0, src1)
    if src0.dtype != "i1":
        raise TypeError("predicate operation requires i1 registers")
    return Vector(
        op(
            src0.type,
            ave.MaskWidth.B8,
            src0.handle,
            src1.handle,
            _mask(mask, src0.shape[0]),
        ).result,
        "i1",
    )


def pand(src0, src1, mask=None):
    """Predicate AND (``ave.hir.preg.and``) on i1 registers.

    :param src0: first predicate register
    :param src1: second predicate register (same shape as ``src0``)
    """
    return _preg_binary(ave.PregAndOp, src0, src1, mask)


def por(src0, src1, mask=None):
    """Predicate OR (``ave.hir.preg.or``) on i1 registers.

    :param src0: first predicate register
    :param src1: second predicate register (same shape as ``src0``)
    """
    return _preg_binary(ave.PregOrOp, src0, src1, mask)


def pxor(src0, src1, mask=None):
    """Predicate XOR (``ave.hir.preg.xor``) on i1 registers.

    :param src0: first predicate register
    :param src1: second predicate register (same shape as ``src0``)
    """
    return _preg_binary(ave.PregXorOp, src0, src1, mask)


def pnot(src, mask=None):
    """Predicate NOT (``ave.hir.preg.not``) on i1 registers.

    :param src: source predicate register
    """
    src = _vector(src)
    if src.dtype != "i1":
        raise TypeError("pnot requires a predicate register")
    value = src.handle
    return Vector(
        ave.PregNotOp(
            value.type, ave.MaskWidth.B8, value, _mask(mask, src.shape[0])
        ).result,
        "i1",
    )


def psel(src0, src1, mask):
    """Predicate select (``ave.hir.vsel`` over i1 registers): per lane
    ``mask ? src0 : src1``.

    :param src0: predicate chosen where ``mask`` is true
    :param src1: predicate chosen where ``mask`` is false
    """
    return por(pand(src0, mask), pand(src1, pnot(mask)))


def _pred_pack(src, part, unpack):
    src = _vector(src)
    lanes = (256, 128) if unpack else (128, 64)
    if (
        src.dtype != "i1"
        or src.shape[0] not in lanes
        or part not in (PART.LOWER, PART.HIGHER)
    ):
        raise ValueError("invalid predicate lanes or part for pack/unpack")
    op = ave.PregUnpackOp if unpack else ave.PregPackOp
    lanes = src.shape[0] // 2 if unpack else src.shape[0] * 2
    return Vector(
        op(
            vector_type(lanes, "i1").to_ir(), src.handle, int(part == PART.HIGHER)
        ).result,
        "i1",
    )


def ppack(src, part=PART.LOWER):
    """Pack a 64/128-lane predicate into half of a 128/256-lane predicate.

    LOWER/HIGHER places all source lanes in the first/second result half;
    the other half is false. This changes density by two using native ppack.
    """
    return _pred_pack(src, part, False)


def punpack(src, part=PART.LOWER):
    """Select LOWER/HIGHER half of a 256/128-lane predicate, returning 128/64 lanes.

    The selected logical bits are unchanged; native punpack adjusts their
    physical spacing to the wider data-lane density. No extra mask or mode.
    """
    return _pred_pack(src, part, True)


def _interleave(src1, src2, inverse, predicate=False):
    src1, src2 = _matching(src1, src2)
    if predicate:
        if src1.dtype != "i1" or src1.shape[0] not in (64, 128, 256):
            raise ValueError("interleave requires 64/128/256-lane predicates")
        op = ave.PregDeinterleaveOp if inverse else ave.PregInterleaveOp
        attrs = {}
    else:
        if src1.dtype.is_bool():
            raise TypeError("use predicate interleave for i1 vectors")
        op = ave.VFDeInterleaveOp if inverse else ave.VFInterleaveOp
        attrs = {"layout_change": ave.Layout_Change.SPARSE}
    results = op(src1.type, src2.type, src1.handle, src2.handle, **attrs).results
    return tuple(Vector(value, src1.dtype) for value in results)


def vintlv(src1, src2):
    """Pairwise interleave of two vector registers (``ave.hir.vintlv``,
    ``Layout_Change::SPARSE``), returning the two result registers.
    """
    return _interleave(src1, src2, False)


def vdintlv(src1, src2):
    """Pairwise deinterleave of two vector registers (``ave.hir.vdintlv``,
    ``Layout_Change::SPARSE``), the inverse of :func:`vintlv`.
    """
    return _interleave(src1, src2, True)


def pintlv(src0, src1):
    """Interleave logical predicate lanes; return the first and second halves.

    Inputs must have identical 256/128/64-lane density, selecting native
    pintlv.b8/b16/b32 respectively. Output density matches the inputs.
    """
    return _interleave(src0, src1, False, predicate=True)


def pdintlv(src0, src1):
    """Deinterleave two concatenated predicates into even and odd logical lanes.

    Inverse of pintlv at matching 256/128/64-lane density. Both outputs have
    the input density; padding physical bits are not exposed as logical lanes.
    """
    return _interleave(src0, src1, True, predicate=True)


def vbitcast(src, dtype_str):
    """Bit reinterpretation of a vector register (``vector.bitcast``).

    :param dtype_str: destination element type, e.g. ``'f32'`` or ``'bf16'``
    :return: vector with ``src_lanes * src_bits / dst_bits`` lanes
    """
    src = _vector(src)
    kind = _dtype(dtype_str)
    lanes, remainder = divmod(
        src.shape[0] * src.dtype.primitive_bitwidth, kind.primitive_bitwidth
    )
    if not lanes or remainder:
        raise ValueError("vector bitcast must preserve the total bit count")
    result_type = vector_type(lanes, kind).to_ir()
    return Vector(vector.BitCastOp(result_type, src.handle).result, kind)


def vextf(src, target_dtype, mask=None, part="part_even"):
    """Widening float conversion (``ave.hir.vextf``), e.g. bf16/f8e4m3fn -> f32.

    The result is a full F32 register: ``2048 // 32 == 64`` lanes.  The ``part``
    selector (``part_even``/``part_odd``) picks which half/quarter of the
    source register the intrinsic reads; it does not change the result width.

    :param src: source vector register
    :param target_dtype: destination element dtype (f32 for the decode chains)
    :param part: ``part_even`` / ``part_odd`` sub-register selector
    """
    src = _vector(src)
    target = _dtype(target_dtype)
    if target != "f32" or not src.dtype.is_floating() or src.dtype == "f32":
        raise ValueError("vextf only widens a floating-point register to float32")
    pred = _mask(mask, 64)
    result_type = vector_type(
        src.shape[0] * src.dtype.primitive_bitwidth // 32, "f32"
    ).to_ir()
    return Vector(
        ave.VFExtFOp(
            result_type, src.handle, pred, ave.VCVT_PartType[part.upper()]
        ).result,
        target,
    )


def vcvt(
    src,
    target_dtype,
    mask=None,
    round=ROUND.R,
    sat=True,
    part=PART.EVEN,
    mode=MODE.ZEROING,
):
    """Elementwise dtype conversion selected by the source/target dtypes:

    * fp -> narrower fp: ``ave.hir.vtruncf`` (lane count grows)
    * fp16 -> bf16: 128 lanes on Ascend950, ROUND.R and PART.EVEN only
    * fp -> wider fp: ``ave.hir.vextf`` (lane count shrinks)
    * int -> fp: ``ave.hir.vcasti``-family (``s2f``/``u2f`` by signedness)
    * fp -> int: ``ave.hir.vcastf``-family (``f2s``/``f2u`` by signedness,
      with ``round`` and ``sat``)

    The lane count always follows ``total_bits / out_bits``.  The predicate
    granularity follows the **source** element in both directions (measured on
    Ascend950PR): ``f16 -> f32`` takes the f16 register's 128-lane ``b16``
    mask and gates the source lane each output reads, while ``f32 -> f16``
    takes the f32 register's 64-lane ``b32`` mask and gates whole lane pairs.
    Each f32 lane ``i`` pairs with the f16 lanes ``(2i, 2i+1)``: widening
    reads ``f16[2i]``/``f16[2i+1]`` into ``f32[i]`` and narrowing writes
    ``f16(x[i])`` into lane ``2i``/``2i+1``; ``part`` selects the pair element.

    :param src: source vector register
    :param target_dtype: destination element dtype
    :param round: :class:`ROUND` rounding mode (fp -> int and narrowing)
    :param sat: saturate on fp -> int conversion
    :param part: :class:`PART` sub-register selector for width changes
    :param mode: only ``MODE.ZEROING`` is supported.  The result dtype
        differs from every operand, so no merge source exists and
        ``MODE.MERGING`` raises; compose ``vsel(mask, vcvt(...), keep)``
        explicitly instead.
    """
    src = _vector(src)
    target = _dtype(target_dtype)
    if _mode(mode) != "zeroing":
        raise NotImplementedError("vcvt only supports MODE.ZEROING")
    if src.dtype.is_int() and target.is_int():
        raise ValueError("use vbitcast for integer-to-integer conversion")
    if src.dtype == "f16" and target == "bf16":
        if round.lower() != ROUND.R or part.lower() != PART.EVEN:
            raise ValueError("FP16 to BF16 vcvt requires ROUND.R and PART.EVEN")
    src_bits, out_bits = src.dtype.primitive_bitwidth, target.primitive_bitwidth
    out_ty = vector_type(src.shape[0] * src_bits // out_bits, target).to_ir()
    source_kind = src.dtype
    mask = _mask(mask, src.shape[0])
    src = src.handle
    part = ave.VCVT_PartType[part.upper()]
    rnd = hivm.RoundMode[round.upper()]
    if source_kind.is_floating() and target.is_floating() and out_bits < src_bits:
        op = ave.VFTruncFOp(out_ty, src, mask, rnd, sat, part)
    elif source_kind.is_floating() and target.is_floating():
        op = ave.VFExtFOp(out_ty, src, mask, part)
    elif source_kind.is_int_signed() and target.is_floating():
        out_f16 = target == "f16"
        need_part = (
            (src_bits == 8 and out_f16)
            or (src_bits == 16 and not out_f16)
            or src_bits == 64
        )
        op = ave.VFSIntToFpOp(
            out_ty,
            src,
            mask,
            part=part if need_part else None,
            rnd=rnd if not need_part or src_bits == 64 else None,
        )
    elif source_kind.is_int_unsigned() and target.is_floating():
        op = ave.VFUIntToFpOp(
            out_ty, src, mask, part, rnd=rnd if src_bits == 64 else None
        )
    elif source_kind.is_floating() and target.is_int_signed():
        op = ave.VFFpToSIntOp(
            out_ty,
            src,
            mask,
            rnd,
            sat=None if source_kind == "f16" and out_bits == 32 else sat,
            part=part if src_bits != out_bits else None,
        )
    else:
        op = ave.VFFpToUIntOp(out_ty, src, mask, rnd, sat, part)
    return Vector(op.result, target)


def vpack(src, part="part_even"):
    """Pack wider lanes to narrower lanes (``ave.hir.vpack``).

    The source lanes are narrowed and written into one half of the
    destination register.

    :param src: Source vector register.
    :param part: ``part_even`` (default, low destination half) or
        ``part_odd`` (high destination half), matching :func:`vextf` /
        :func:`vcvt`.
    :return: Vector with twice as many lanes and half the element width.

    The AVE verifier only permits b16 -> b8 and b32 -> b16 narrowing, so the
    supported source types are i16/u16 and i32/u32.  The low/high selector
    chooses which half of the destination register receives the narrowed
    bytes; the other half is unspecified for a single ``part_even`` /
    ``part_odd`` call.  Issue a matching operation into the same destination
    when both halves must be defined.

    .. note::
        A single call does not guarantee the unwritten destination half is
        zero or contains the original destination value.
    """
    src = _vector(src)
    bits = src.dtype.primitive_bitwidth
    if (
        not src.dtype.is_int()
        or bits not in (16, 32)
        or part not in (PART.EVEN, PART.ODD)
    ):
        raise ValueError("vpack supports i16/u16 and i32/u32 with even or odd part")
    kind = _dtype(f"{'u' if src.dtype.is_int_unsigned() else ''}i{bits // 2}")
    result_type = vector_type(src.shape[0] * 2, kind).to_ir()
    return Vector(
        ave.VFVpackOp(result_type, src.handle, part=int(part == PART.ODD)).result, kind
    )


def vunpack(
    src,
    target_dtype,
    mask=None,
    part=PART.EVEN,
    pp="pp0",
    signed=False,
    mode=MODE.ZEROING,
):
    """Widen selected integer lanes to a full register through AVE extension.

    Supports 8->16, 16->32 and 8->32 bit registers. For factor-two widening,
    EVEN/ODD selects src[0::2]/src[1::2]. For 8->32, ppN selects src[N::4]
    and part must remain EVEN. Contiguous LOWER/HIGHER halves and 32->64
    widening are not supported. ``signed`` chooses sign or zero extension
    independently of the source and result integer dtype signedness.

    The mask describes output lanes. Both modes produce zero inactive
    results; preserve an old destination with an explicit vsel. Extension
    uses an all-true source predicate, followed by a select only when an
    output mask is supplied.
    """
    src = _vector(src)
    target = _dtype(target_dtype)
    _mode(mode)
    if (
        not src.dtype.is_int()
        or not target.is_int()
        or target.primitive_bitwidth <= src.dtype.primitive_bitwidth
    ):
        raise ValueError("vunpack requires a wider integer target")
    result_type = vector_type(2048 // target.primitive_bitwidth, target).to_ir()
    pred = _mask(None, src.shape[0])
    factor4 = src.dtype.primitive_bitwidth == 8 and target.primitive_bitwidth == 32
    op = ave.VFExtSIOp if signed else ave.VFExtUIOp
    value = op(
        result_type,
        src.handle,
        pred,
        part=None if factor4 else ave.VCVT_PartType[part.upper()],
        pp=ave.VCVT_PPType[pp.upper()] if factor4 else None,
    ).result
    out = Vector(value, target)
    if mask is not None:
        out = vsel(mask, out, vxor(out, out))
    return out


def vcpadd(src, mask=None, mode=MODE.ZEROING):
    """Sum adjacent source lanes and write the results to the lower half.

    For a full register with ``N`` lanes, result lane ``j < N/2`` is
    ``src[2*j] + src[2*j+1]`` for active inputs; inactive input lanes
    contribute zero.  The native op always leaves the upper half zero.

    :param src: full ``f16`` (128 lanes) or ``f32`` (64 lanes) register
    :param mode: only ``MODE.ZEROING`` is supported; ``MODE.MERGING`` is
        rejected.  Compose ``tla.simd.vsel`` explicitly to keep values.
    :return: pair sums in the lower half; the upper half is zero
    """
    if _mode(mode) == "merging":
        raise ValueError("vcpadd does not support MODE.MERGING")
    src = _vector(src)
    value = src.handle
    return Vector(
        ave.VcpaddOp(value.type, value, _mask(mask, src.shape[0])).result, src.dtype
    )


def vsqz(src, mask, mode=SQUEEZE_STORE.STORED):
    """Stable-compact selected source lanes into the lower result lanes.

    Active source values are copied in original order to result lanes
    ``0..count-1``, where ``count`` is the number of active mask lanes.
    Remaining lanes are zero. Supported full-register forms are:
    ``u8/i8`` 256 lanes, ``u16/i16`` 128 lanes, ``u32/i32`` 64 lanes,
    ``f16`` 128 lanes and ``f32`` 64 lanes.

    :param src: full source register to compact
    :param mode: native ``squeeze_store`` selector,
        ``SQUEEZE_STORE.STORED`` (default) or ``SQUEEZE_STORE.NO_STORED``.
        It is forwarded 1:1 to the hardware operand and is not a
        zeroing/merging write mode; both values leave the unused tail lanes
        zero, so the compacted result is identical.
    :return: compacted active values followed by zeros
    """
    src = _vector(src)
    mode = ave.SqueezeStoreMode[SQUEEZE_STORE(mode).name]
    return Vector(
        ave.VsqzOp(
            src.type, src.handle, _mask(mask, src.shape[0]), squeeze_store=mode
        ).result,
        src.dtype,
    )


def vusqz(mask, dtype="u32"):
    """Return the exclusive prefix count of an active-lane predicate.

    For result lane ``i``, the value is the number of active mask lanes with
    index smaller than ``i``. The result width follows ``dtype``:
    ``u8/i8`` uses 256 lanes, ``u16/i16`` uses 128 lanes, and ``u32/i32``
    uses 64 lanes.

    :param dtype: result element dtype; signed or unsigned 8/16/32-bit integer
    :return: exclusive prefix counts; signed results use the same bit pattern
    """
    kind = _dtype(dtype)
    lanes = _lanes(kind)
    result_type = vector_type(lanes, kind).to_ir()
    return Vector(ave.VusqzOp(result_type, _mask(mask, lanes)).result, kind)


def _carry(src0, src1, mask, add):
    src0, src1 = _matching(src0, src1)
    if src0.dtype not in ("i32", "ui32") or src0.shape != (64,):
        raise ValueError("carry operations require full 32-bit vectors")
    result = vadd(src0, src1, mask) if add else vsub(src0, src1, mask)
    status = (
        vcmp(result, src0, mask, CMP.ULT) if add else vcmp(src0, src1, mask, CMP.ULT)
    )
    return result, status


def vaddc(src0, src1, mask=None):
    """Vector add with carry-out (``vaddc``) for i32/u32 registers.

    Returns ``(sum, carry)`` where ``sum = src0 + src1`` (modulo 2**32) and
    ``carry`` is an i1 mask holding the two's-complement carry-out of each
    lane, derived as ``sum <u src0``.  The AVE dialect has no dedicated
    ``vaddc`` op, so the result is always zeroing.
    """
    return _carry(src0, src1, mask, True)


def vsubc(src0, src1, mask=None):
    """Vector subtract with borrow-out (``vsubc``) for i32/u32 registers.

    Returns ``(diff, borrow)`` where ``diff = src0 - src1`` (modulo 2**32) and
    ``borrow`` is an i1 mask holding the two's-complement borrow-out of each
    lane, derived as ``src0 <u src1``.  The AVE dialect has no dedicated
    ``vsubc`` op, so this is composed from a masked ``ave.hir.vsub`` and an
    unsigned ``ave.hir.vcmp``; the result is always zeroing.

    Both operands must be full 64-lane ``int32`` or ``uint32`` registers with
    the same dtype.  Inactive lanes produce a zero difference and a false
    borrow.

    :param src0: Minuend vector register.
    :param src1: Subtrahend vector register with the same dtype.
    :return: ``(diff, borrow)`` vector pair; ``borrow`` is an i1 mask.
    """
    return _carry(src0, src1, mask, False)


def _carry_in(op, src0, src1, flag, mask):
    src0, src1 = _matching(src0, src1)
    lanes = src0.shape[0]
    if src0.dtype not in ("i32", "ui32") or lanes != 64:
        raise ValueError("carry operations require full 32-bit vectors")
    flag, pred = _mask(flag, lanes), _mask(mask, lanes)
    cast = (
        hivm.TypeFn.cast_unsigned
        if src0.dtype.is_int_unsigned()
        else hivm.TypeFn.cast_signed
    )
    value, out_flag = op(
        src0.type, pred.type, src0.handle, src1.handle, flag, pred, cast=cast
    ).results
    return Vector(value, src0.dtype), Vector(out_flag, "i1")


def vaddcs(src0, src1, carry, mask=None):
    """Add two full 64-lane integer registers with carry-in and carry-out.

    :param src0: full 64-lane ``int32`` or ``uint32`` register
    :param src1: register with the same dtype and lane count
    :param carry: required 64-lane predicate; ``True`` adds one to that lane
    :return: ``(sum, carry_out)`` where
        ``sum = src0 + src1 + carry`` modulo 2**32 and ``carry_out`` is the
        unsigned carry-out

    Inactive lanes return a zero sum and a false carry-out.
    """
    return _carry_in(ave.VaddcsOp, src0, src1, carry, mask)


def vsubcs(src0, src1, borrow, mask=None):
    # AVE exposes carry/no-borrow polarity; the public API exposes borrow.
    """Subtract two full 64-lane integer registers with borrow-in and borrow-out.

    :param src0: full 64-lane ``int32`` or ``uint32`` register
    :param src1: register with the same dtype and lane count
    :param borrow: required 64-lane predicate; ``True`` subtracts one
    :return: ``(diff, borrow_out)`` where
        ``diff = src0 - src1 - borrow`` modulo 2**32 and ``borrow_out`` is the
        unsigned borrow-out

    Inactive lanes return a zero difference and a false borrow-out.
    """
    result, no_borrow = _carry_in(ave.VsubcsOp, src0, src1, pnot(borrow), mask)
    return result, pnot(no_borrow, mask)


def vmull(src0, src1, mask=None):
    """Widening multiply (``ave.hir.mull``): the full-precision product
    ``src0 * src1`` returned as ``(low, high)`` halves carried in registers
    of the operand type.

    For i32 operands the 64-bit signed product is split into the low 32 and
    high 32 bits, both in i32 registers.

    :param src0: first vector register
    :param src1: second vector register (same type as ``src0``)
    """
    src0, src1 = _matching(src0, src1)
    lhs = src0.handle
    op = ave.VFVMULLOp(lhs.type, lhs.type, lhs, src1.handle, _mask(mask, src0.shape[0]))
    return tuple(Vector(value, src0.dtype) for value in op.results)


def vreduce(src, kind, mask=None):
    """Horizontal reduction (``ave.hir.reduction``) of a vector register.

    ``kind`` is ``add`` / ``min`` / ``max`` / ``umin`` / ``umax``; the
    combining result is placed at the first lane (AVE reduction semantics).
    """
    src = _vector(src)
    kind = str(kind).lower()
    if kind not in ("add", "min", "max", "umin", "umax"):
        raise ValueError("SIMD reduction requires add, min, max, umin or umax")
    return Vector(
        ave.ReductionOp(
            src.type,
            ave.CombiningKind[kind.upper()],
            src.handle,
            _mask(mask, src.shape[0]),
        ).result,
        src.dtype,
    )


def _horizontal(src, mask, mode, kind):
    if _mode(mode) != "zeroing":
        raise NotImplementedError("horizontal reductions only support MODE.ZEROING")
    src = _vector(src)
    if src.dtype.is_int_unsigned() and kind in ("max", "min"):
        kind = "u" + kind
    return vreduce(src, kind, mask)


def vcadd(src, mask=None, mode=MODE.ZEROING):
    """Sum active lanes using AVE reduction; the sum is in lane zero.

    Other lanes follow the existing reduction contract. MERGING is not
    supported because this interface has no destination to preserve.
    """
    return _horizontal(src, mask, mode, "add")


def vcmax(src, mask=None, mode=MODE.ZEROING):
    """Horizontal max reduction (``vcmax`` -> ``ave.hir.reduction``).

    The maximum is placed in lane 0 of the result register.  Unsigned integer
    inputs use the ``umax`` combining kind.  Only ``MODE.ZEROING`` is
    supported.
    """
    return _horizontal(src, mask, mode, "max")


def vcmin(src, mask=None, mode=MODE.ZEROING):
    """Horizontal min reduction (``vcmin`` -> ``ave.hir.reduction``).

    The minimum is placed in lane 0 of the result register.  Unsigned integer
    inputs use the ``umin`` combining kind.  Only ``MODE.ZEROING`` is
    supported.
    """
    return _horizontal(src, mask, mode, "min")


def vreduce_min(regs):
    """Reduce a register or list of registers to the global min across all lanes
    and registers, broadcast to every lane.
    """
    regs = regs if isinstance(regs, (tuple, list)) else (regs,)
    if not regs:
        raise ValueError("vreduce_min needs at least one register")
    value, *others = regs
    for register in others:
        value = vmin(value, register)
    return vdupv(vcmin(value))


def vsstb(src, dst, stride, mask=None, update=False):
    """Masked strided store of a vector to a 2-D UB buffer
    (``ave.hir.store_with_stride``).

    The source vector is written as consecutive 32-byte blocks.  Block ``k``
    starts ``k * stride`` elements after the destination start offset in
    row-major order.  The destination start is supplied by the two indices of
    a ``Buffer`` or a subscripted buffer access such as ``dst[row, col]``.
    This op has no return value.

    :param src: Source vector register.
    :param dst: Two-dimensional UB buffer, or a subscripted buffer access
        carrying two indices.  Its element dtype must match ``src``.
    :param stride: Positive compile-time element stride between consecutive
        32-byte blocks.  It must be a multiple of ``32 / element_bytes``
        elements, and ``stride // (32 / element_bytes)`` must fit in 16 bits.
    :param update: Compile-time bool.  Only ``False`` is supported; ``True``
        raises ``NotImplementedError``.
    :return: This function has no return value.

    Supported element types are i8/i16/i32, u8/u16/u32, bf16/f16/f32,
    fp8e4nv and fp8e5.  The source and destination element dtypes must match.
    There is no predication ``mode`` parameter for this store.
    """
    src = _vector(src)
    dst, offsets, type_, storage_kind = _address(dst, None, default=True)
    width = src.dtype.primitive_bitwidth
    if type_.rank != 2 or storage_kind != src.dtype or width not in (8, 16, 32):
        raise ValueError("vsstb requires a matching two-dimensional UB buffer")
    if type(update) is not bool:
        raise TypeError("vsstb update must be a compile-time bool")
    if update:
        raise NotImplementedError("vsstb update=True is not supported")
    block = 256 // width
    if (
        type(stride) is not int
        or stride <= 0
        or stride % block
        or stride // block > 65535
    ):
        raise ValueError(
            "vsstb stride must be a positive 32-byte multiple fitting in 16 bits"
        )
    pred = _mask(mask, src.shape[0])
    ave.VFStoreWithStrideOp(
        dst, [_index(i) for i in offsets], _constant("index", stride), pred, src.handle
    )


def vselr(src, index, mask=None, mode=MODE.ZEROING):
    """Permute a full register: result[i] = src[index[i]], using native vselr.

    Supports integer 8/16/32-bit, f16/bf16/f32 and fp8e4nv/fp8e5. Indices
    must be a full unsigned register with the same lane width, and every
    index must be in range (including masked-off lanes). Repeated indices
    are allowed. An optional result mask zeros inactive lanes in both modes;
    preserving old values requires explicit vsel. No UB round-trip.
    """
    src, index = _vector(src), _vector(index)
    _mode(mode)
    bits = src.dtype.primitive_bitwidth
    if bits not in (8, 16, 32) or src.shape != (_lanes(src.dtype),):
        raise ValueError("vselr requires a full 8/16/32-bit vector")
    _indices(index, src.shape[0], bits)
    value = src.handle
    op = ave.VFRegisterGatherOp(
        value.type, value, index.handle, _mask(mask, src.shape[0])
    )
    return Vector(op.result, src.dtype)


def _group_reduce(kind, src, mask, mode):
    src = _vector(src)
    _mode(mode)
    if _tag(src.dtype) not in ("i16", "i32", "f16", "f32") or src.shape != (
        _lanes(src.dtype),
    ):
        raise ValueError("group reductions require a full i16/i32/f16/f32 register")
    pred = _mask(mask, src.shape[0])
    cast = (
        hivm.TypeFn.cast_unsigned
        if src.dtype.is_int_unsigned()
        else hivm.TypeFn.cast_signed
    )
    # i16 additions reduce into i32 lanes, preserving logical signedness.
    result_kind = (
        _dtype("ui32" if src.dtype.is_int_unsigned() else "i32")
        if (kind == "add" and _tag(src.dtype) == "i16")
        else src.dtype
    )
    result_type = (
        vector_type(64, "i32").to_ir() if result_kind != src.dtype else src.type
    )
    result = ave.GroupReductionOp(
        result_type, ave.CombiningKind[kind.upper()], src.handle, pred, cast=cast
    ).result
    return Vector(result, result_kind)


def vcgadd(src, mask=None, mode=MODE.ZEROING):
    """Sum active lanes in each 32-byte group on Ascend950 via AVE.

    Returns a full register: eight group results in lanes 0..7, zeros after.
    Native 8-bit group reductions are unavailable on Ascend950 and rejected.
    Mask density matches the source. Empty groups sum to zero; integer sums
    widen from i16/u16 to i32/u32 (64 output lanes), while i32/u32 wrap
    to 32 bits. Floating sums use the hardware reduction order.
    Both modes use the same native result, with no old destination operand.
    """
    return _group_reduce("add", src, mask, mode)


def vcgmax(src, mask=None, mode=MODE.ZEROING):
    """Ascend950 maximum of active lanes per 32-byte group; eight results then zeros.

    Returns the input dtype, including i16/u16. Empty groups use the
    native maximum-reduction identity. Floating special values follow the
    target's native reduction semantics, not a sequential Python max.
    """
    return _group_reduce("max", src, mask, mode)


def vcgmin(src, mask=None, mode=MODE.ZEROING):
    """Ascend950 minimum of active lanes per 32-byte group; eight results then zeros.

    Returns the input dtype, including i16/u16. Empty groups use the
    native minimum-reduction identity. Floating special values follow the
    target's native reduction semantics, not a sequential Python min.
    """
    return _group_reduce("min", src, mask, mode)


def membar(scope):
    """Memory barrier inside a VF (``ave.hir.membar``).

    ``scope`` names the AVE membar kind, e.g. ``VST_VLD`` (vector-store ->
    vector-load, used before reading values written by masked stores) or
    ``VV_ALL``.  Accepted scopes: VV_ALL, VST_VLD, VLD_VST, VST_VST, VS_ALL,
    VST_LD, VLD_ST, VST_ST, SV_ALL, ST_VLD, LD_VST, ST_VST, SS_ALL, ST_LD,
    LD_ST, ST_ST.
    """
    ave.VFMemBarOp(_constant("i32", _MEMBAR_SCOPE.index(scope)))
