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

"""Build the IR for TLA buffer operations at the current insertion point."""

from math import prod

from .. import ir
from ..dialects import hivm, memref
from ._language import _grid
from ._scope import _outside_simd
from ._types import (
    AddressSpace,
    _row_major,
    _space_attr,
    _ssbuf_width,
    buffer_type,
    dtype as _dtype,
)
from ._values import _cast, _memref, Buffer, _Pointer, _add, _dimensions, _mixed, _mul

__all__ = ["AddressSpace", "alloc", "reinterpret", "reshape", "subview", "view"]


def alloc(shape, dtype, space=None) -> Buffer:
    """Allocate a statically shaped on-chip buffer and return a Buffer."""
    shape = tuple(shape)
    if not shape or any(type(extent) is not int or extent <= 0 for extent in shape):
        raise ValueError("TLA allocation extents must be positive integers")
    if space is None:
        space = AddressSpace.UB
    if isinstance(space, str):
        space = AddressSpace(space)
    if space is AddressSpace.GM:
        raise ValueError("GM buffers must be supplied as kernel arguments")
    if not isinstance(space, AddressSpace):
        raise TypeError("space must be a TLA AddressSpace, string or None")
    ty = buffer_type(shape, dtype, space)
    if space is not AddressSpace.SSBUF:
        return Buffer(memref.AllocOp(ty.to_ir(), [], []).result, ty.dtype)

    _outside_simd("alloc")
    width = _ssbuf_width(ty.dtype)
    grid = _grid.get()
    if grid is None:
        raise RuntimeError("SSBUF allocation requires an active TLA kernel")
    # Align each independent communication region to 32 bytes on Ascend 950.
    start = (grid.ssbuf_offset + 31) // 32 * 32
    end = start + prod(shape) * width
    if end > 3072:
        raise ValueError("SSBUF allocation exceeds 3072 bytes")
    result = _ssbuf_buffer(grid, ty, _cast(start, "i64").handle)
    grid.ssbuf_offset = end
    return result


def _ssbuf_buffer(grid, ty, address):
    value = hivm.PointerCastOp(ty.to_ir(), [address], []).result
    grid.ssbuf_addresses[value] = address
    return Buffer(value, ty.dtype)


def reinterpret(src, dtype) -> Buffer:
    """Return a same-address SSBUF view with a rescaled last dimension."""
    _outside_simd("reinterpret")
    _memref(src)
    grid = _grid.get()
    if grid is None or src.handle not in grid.ssbuf_addresses:
        raise TypeError("tla.reinterpret expects a whole SSBUF allocation")
    kind = _dtype(dtype)
    row_bytes = src.shape[-1] * _ssbuf_width(src.dtype)
    extent, remainder = divmod(row_bytes, _ssbuf_width(kind))
    if remainder:
        raise ValueError("last dimension must contain whole destination elements")
    ty = buffer_type((*src.shape[:-1], extent), kind, AddressSpace.SSBUF)
    return _ssbuf_buffer(grid, ty, grid.ssbuf_addresses[src.handle])


def view(src, shape, strides=None, offsets=None) -> Buffer:
    """Form a GM view from the memref backing a kernel pointer."""
    pointer_offset = 0
    if isinstance(src, _Pointer):
        src, pointer_offset = src.buffer, src.offset
    source = _memref(src)
    kind = src.dtype
    src = src.handle
    if source.memory_space not in (None, _space_attr(AddressSpace.GM)):
        raise TypeError("tla.view expects a GM pointer argument")
    shape = _dimensions(shape, "shape", 1)
    strides = (
        _row_major(shape, _mul)
        if strides is None
        else _dimensions(strides, "strides", 1)
    )
    offsets = (
        (0,) * len(shape) if offsets is None else _dimensions(offsets, "offsets", None)
    )
    if not len(shape) == len(strides) == len(offsets):
        raise ValueError("view strides and offsets must match buffer rank")
    _, offset = source.get_strides_and_offset()
    if offset == ir.ShapedType.get_dynamic_size():
        offset = memref.ExtractStridedMetadataOp(src).results[1]
    if not isinstance(pointer_offset, int) or pointer_offset != 0:
        offset = _add(offset, pointer_offset)
    for dim, stride in zip(offsets, strides):
        if type(dim) is not int or dim != 0:
            offset = _add(offset, _mul(dim, stride))
    static_offsets, dynamic_offsets = _mixed((offset,))
    static_sizes, dynamic_sizes = _mixed(shape)
    static_strides, dynamic_strides = _mixed(strides)
    layout = ir.StridedLayoutAttr.get(static_offsets[0], static_strides)
    result = ir.MemRefType.get(
        static_sizes, source.element_type, layout, source.memory_space
    )
    return Buffer(
        memref.ReinterpretCastOp(
            result,
            src,
            dynamic_offsets,
            dynamic_sizes,
            dynamic_strides,
            static_offsets,
            static_sizes,
            static_strides,
        ).result,
        kind,
    )


def subview(src, offsets, sizes, strides=None) -> Buffer:
    """Alias a rank-preserving slice of a TLA buffer."""
    source = _memref(src)
    kind = src.dtype
    src = src.handle
    offsets = _dimensions(offsets, "offsets", 0)
    sizes = _dimensions(sizes, "sizes", 1)
    steps = (1,) * len(sizes) if strides is None else _dimensions(strides, "strides", 1)
    if not len(offsets) == len(sizes) == len(steps) == source.rank:
        raise ValueError("subview sizes, offsets and strides must match source rank")
    if source.has_static_shape and all(
        type(dim) is int for dim in (*offsets, *sizes, *steps)
    ):
        for offset, size, step, extent in zip(offsets, sizes, steps, source.shape):
            if offset + (size - 1) * step >= extent:
                raise ValueError("subview exceeds the source shape")

    static_offsets, dynamic_offsets = _mixed(offsets)
    static_sizes, dynamic_sizes = _mixed(sizes)
    static_steps, dynamic_steps = _mixed(steps)
    dynamic = ir.ShapedType.get_dynamic_size()
    source_strides, result_offset = source.get_strides_and_offset()
    result_strides = [
        dynamic if dynamic in (stride, step) else stride * step
        for stride, step in zip(source_strides, static_steps)
    ]
    for offset, stride in zip(static_offsets, source_strides):
        if dynamic in (result_offset, offset, stride):
            result_offset = dynamic
            break
        result_offset += offset * stride
    layout = ir.StridedLayoutAttr.get(result_offset, result_strides)
    result = ir.MemRefType.get(
        static_sizes, source.element_type, layout, source.memory_space
    )
    return Buffer(
        memref.SubViewOp(
            result,
            src,
            dynamic_offsets,
            dynamic_sizes,
            dynamic_steps,
            static_offsets,
            static_sizes,
            static_steps,
        ).result,
        kind,
    )


def reshape(src, shape) -> Buffer:
    """Change the rank of a static row-major buffer, preserving its offset."""
    source = _memref(src)
    kind = src.dtype
    src = src.handle
    shape = _dimensions(shape, "shape", 1)
    if not source.has_static_shape or any(type(dim) is not int for dim in shape):
        raise ValueError("tla.reshape requires static shapes")
    size = prod(source.shape)
    if size != prod(shape):
        raise ValueError("tla.reshape requires the same element count")
    strides, offset = source.get_strides_and_offset()
    if tuple(strides) != _row_major(source.shape):
        raise ValueError("tla.reshape requires a contiguous row-major buffer")
    if tuple(source.shape) == shape:
        return Buffer(src, kind)

    def result_type(sizes, preserve_layout=False):
        layout = (
            ir.StridedLayoutAttr.get(offset, _row_major(sizes))
            if offset or preserve_layout
            else None
        )
        return ir.MemRefType.get(
            sizes, source.element_type, layout, source.memory_space
        )

    flat = src
    if source.rank > 1:
        flat = memref.CollapseShapeOp(
            result_type([size], isinstance(source.layout, ir.StridedLayoutAttr)),
            src,
            [list(range(source.rank))],
        ).result
    if len(shape) == 1:
        return Buffer(flat, kind)
    return Buffer(
        memref.ExpandShapeOp(
            result_type(shape), flat, [list(range(len(shape)))], [], shape
        ).result,
        kind,
    )
