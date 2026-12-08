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

"""TLA DMA operations and their compile-time options."""

from dataclasses import dataclass
from enum import Enum

from .. import ir
from ..dialects import hivm
from ._common import UnitFlagMode, _integer, _bool, _unit_flags
from ._types import AddressSpace, _space_attr, _type
from ._values import _memref, Scalar, _cast, _dimensions, _handle, _index

__all__ = [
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


class L2CachePolicy(Enum):
    NORMAL_FV = "EvictFirst"
    NORMAL_LV = "EvictLast"


class AtomicKind(Enum):
    NONE = "none"
    ADD = "add"
    MAX = "max"
    MIN = "min"


class LoadGM2L1Mode(Enum):
    ENABLE_ND2NZ = "enable_nd2nz"


class FixpipeDMAMode(Enum):
    NZ2ND = "nz2nd"
    NZ2DN = "nz2dn"
    NZ2NZ = "normal"


class FixpipeDualDstMode(Enum):
    NO_DUAL = "NO_DUAL"
    ROW_SPLIT = "ROW_SPLIT"
    COLUMN_SPLIT = "COLUMN_SPLIT"


class FixpipeSubBlock(Enum):
    SUB_BLOCK_0 = "sub_block_0"
    SUB_BLOCK_1 = "sub_block_1"


class FixpipePreQuantMode(Enum):
    NO_QUANT = "NO_QUANT"
    F322F16 = "F322F16"
    S322I8 = "S322I8"
    QF322F32_PRE = "QF322F32_PRE"
    F322BF16 = "F322BF16"


class FixpipePreReluMode(Enum):
    NO_RELU = "NO_RELU"
    NORMAL_RELU = "NORMAL_RELU"
    LEAKY_RELU = "LEAKY_RELU"
    P_RELU = "P_RELU"


@dataclass(frozen=True)
class LoadGM2UBParams:
    l2_cache_ctrl: L2CachePolicy | None = None


@dataclass(frozen=True)
class LoadGM2L1Params:
    l2_cache_ctrl: int | None = None
    mode: LoadGM2L1Mode = LoadGM2L1Mode.ENABLE_ND2NZ


@dataclass(frozen=True)
class CopyL12BTParams:
    n: int | Scalar | None = None


@dataclass(frozen=True)
class CopyL1ToL0Params:
    is_transpose: bool = False


@dataclass(frozen=True)
class FixpipeL0C2GMParams:
    dma_mode: FixpipeDMAMode = FixpipeDMAMode.NZ2NZ
    pre_quant: FixpipePreQuantMode = FixpipePreQuantMode.NO_QUANT
    pre_relu: FixpipePreReluMode = FixpipePreReluMode.NO_RELU
    quant_scale: int | float | Scalar | None = None
    unit_flag_ctrl: UnitFlagMode | None = None
    unit_flag_group_id: int | None = None


@dataclass(frozen=True)
class FixpipeL0C2L1Params:
    dma_mode: FixpipeDMAMode = FixpipeDMAMode.NZ2NZ
    pre_quant: FixpipePreQuantMode = FixpipePreQuantMode.NO_QUANT
    pre_relu: FixpipePreReluMode = FixpipePreReluMode.NO_RELU
    channel_split: bool = False
    c0_pad_en: bool = True
    unit_flag_ctrl: UnitFlagMode | None = None
    unit_flag_group_id: int | None = None
    quant_scale: int | float | Scalar | None = None


@dataclass(frozen=True)
class FixpipeL0C2UBParams:
    dma_mode: FixpipeDMAMode = FixpipeDMAMode.NZ2NZ
    dual_dst_mode: FixpipeDualDstMode = FixpipeDualDstMode.NO_DUAL
    sub_block_idx: FixpipeSubBlock = FixpipeSubBlock.SUB_BLOCK_0
    pre_quant: FixpipePreQuantMode = FixpipePreQuantMode.NO_QUANT
    pre_relu: FixpipePreReluMode = FixpipePreReluMode.NO_RELU
    quant_scale: int | float | Scalar | None = None
    unit_flag_ctrl: UnitFlagMode | None = None
    unit_flag_group_id: int | None = None


def _route(src, dst, *routes):
    gm = _space_attr(AddressSpace.GM)
    actual = tuple(_memref(value).memory_space or gm for value in (src, dst))
    for source, destination in routes:
        if actual == (
            _space_attr(AddressSpace(source)),
            _space_attr(AddressSpace(destination)),
        ):
            return
    expected = " or ".join(
        f"{source} to {destination}" for source, destination in routes
    )
    raise ValueError(f"TLA DMA requires {expected} buffers, got {actual}")


def _params(value, cls):
    if value is None:
        return cls()
    if type(value) is not cls:
        raise TypeError(f"params must be {cls.__name__} or None")
    return value


_ENUM_ATTRS = {
    L2CachePolicy: (hivm.EvictionPolicy, hivm.EvictionPolicyAttr),
    FixpipeDMAMode: (hivm.FixpipeDMAMode, hivm.FixpipeDMAModeAttr),
    FixpipePreQuantMode: (hivm.FixpipePreQuantMode, hivm.FixpipePreQuantModeAttr),
    FixpipePreReluMode: (hivm.FixpipePreReluMode, hivm.FixpipePreReluModeAttr),
    FixpipeDualDstMode: (hivm.FixpipeDualDstMode, hivm.FixpipeDualDstModeAttr),
    FixpipeSubBlock: (hivm.FixpipeSubBlock, hivm.FixpipeSubBlockAttr),
}


def _enum_attr(value, enum):
    if not isinstance(value, enum):
        raise TypeError(f"expected {enum.__name__}, got {value!r}")
    native, factory = _ENUM_ATTRS[enum]
    name = value.value if enum is L2CachePolicy else value.name
    return factory.get(native[name])


def load_gm_to_ub(src, dst, params=None):
    """Load a GM buffer into UB."""
    _route(src, dst, ("gm", "ub"))
    policy = _params(params, LoadGM2UBParams).l2_cache_ctrl
    if policy is None:
        policy = L2CachePolicy.NORMAL_FV
    eviction = _enum_attr(policy, L2CachePolicy)
    hivm.LoadOp(None, _handle(src), _handle(dst), eviction_policy=eviction)


def store_ub_to_gm(src, dst):
    """Store a UB buffer into GM."""
    _route(src, dst, ("ub", "gm"))
    hivm.StoreOp(None, _handle(src), _handle(dst))


def load_gm_to_l1(src, dst, params=None):
    _route(src, dst, ("gm", "l1"))
    source, destination = _memref(src), _memref(dst)
    if any(str(ty.element_type).startswith("f8") for ty in (source, destination)) and (
        destination.rank != 4 or destination.shape[-1] != 32
    ):
        raise ValueError(
            "FP8 GM-to-L1 requires a 4-D NZ destination with last dimension 32"
        )
    config = _params(params, LoadGM2L1Params)
    if not isinstance(config.mode, LoadGM2L1Mode):
        raise TypeError("mode must be a compile-time LoadGM2L1Mode")
    cache = config.l2_cache_ctrl
    if cache is not None and not 0 <= _integer(cache, "l2_cache_ctrl", 32) <= 4:
        raise ValueError("l2_cache_ctrl must be between 0 and 4")
    hivm.ND2NZOp(
        [], _handle(src), _handle(dst), dst_continuous=True, l2_cache_mode=cache
    )


def load_gm_to_l1_mx_scale(src, dst, params=None):
    _route(src, dst, ("gm", "l1"))
    if params is not None:
        raise TypeError("tla.load_gm_to_l1_mx_scale takes no configuration")
    hivm.LoadMXScaleOp(None, _handle(src), _handle(dst), is_transposed=False)


def copy_ub_to_l1(src, dst):
    _route(src, dst, ("ub", "l1"))
    hivm.CopyOp(None, _handle(src), _handle(dst))


def copy_l1_to_ub(src, dst):
    _route(src, dst, ("l1", "ub"))
    hivm.L12UBOp(None, _handle(src), _handle(dst))


def copy_l1_to_bt(src, dst, params=None):
    _route(src, dst, ("l1", "bt"))
    n = _params(params, CopyL12BTParams).n
    if n is None:
        n = _memref(src).shape[-1]
        if n == ir.ShapedType.get_dynamic_size():
            raise ValueError("copy_l1_to_bt requires n for a dynamic source shape")
    _dimensions((n,), "n", 1)
    hivm.L12BTOp(None, _handle(src), _handle(dst), _index(n))


def copy_l1_to_l0(src, dst, params=None):
    _route(src, dst, ("l1", "l0a"), ("l1", "l0b"))
    config = _params(params, CopyL1ToL0Params)
    if src.dtype != dst.dtype or src.dtype not in ("f16", "bf16", "f32"):
        raise TypeError("copy_l1_to_l0 requires matching float16/bfloat16/float32")
    c0 = 256 // src.dtype.primitive_bitwidth
    for value in (src, dst):
        type_ = _memref(value)
        if not type_.has_static_shape or type_.rank not in (2, 4):
            raise ValueError("copy_l1_to_l0 requires static rank 2 or 4")
        if any(dim <= 0 for dim in type_.shape):
            raise ValueError("copy_l1_to_l0 requires positive dimensions")
        if type_.rank == 4 and tuple(type_.shape[-2:]) != (16, c0):
            raise ValueError(
                "copy_l1_to_l0 physical views require (16, C0) inner dimensions"
            )
    shape = dst.shape
    if len(shape) == 4:
        mn, k = shape[1] * shape[2], shape[0] * shape[3]
    else:
        mn, k = shape if dst.space == "l0a" else shape[::-1]
    if k % 16 or mn % 16:
        raise ValueError("copy_l1_to_l0 K and M/N must be multiples of 16")
    _integer(k, "K")
    _integer(mn, "M/N")
    hivm.L12L0Op(
        None,
        _handle(src),
        _handle(dst),
        0,
        k,
        k,
        1,
        k,
        mn,
        is_transposed=_bool(config.is_transpose, "is_transpose"),
    )


def _fixpipe(src, dst, config):
    mode = config.dma_mode if config.dma_mode is not None else FixpipeDMAMode.NZ2NZ
    quant = (
        config.pre_quant
        if config.pre_quant is not None
        else FixpipePreQuantMode.NO_QUANT
    )
    relu = (
        config.pre_relu if config.pre_relu is not None else FixpipePreReluMode.NO_RELU
    )
    attributes = {
        "dma_mode": _enum_attr(mode, FixpipeDMAMode),
        "pre_quant": _enum_attr(quant, FixpipePreQuantMode),
        "pre_relu": _enum_attr(relu, FixpipePreReluMode),
    }
    if isinstance(config, FixpipeL0C2UBParams):
        if config.dual_dst_mode not in (None, FixpipeDualDstMode.NO_DUAL):
            attributes["dual_dst_mode"] = _enum_attr(
                config.dual_dst_mode, FixpipeDualDstMode
            )
        if config.sub_block_idx is not None:
            attributes["sub_block_idx"] = _enum_attr(
                config.sub_block_idx, FixpipeSubBlock
            )
    channel_split = False
    c0_pad_en = True
    if isinstance(config, FixpipeL0C2L1Params):
        channel_split = _bool(config.channel_split, "channel_split")
        c0_pad_en = _bool(config.c0_pad_en, "c0_pad_en")

    scale = (
        None if config.quant_scale is None else _cast(config.quant_scale, "f32").handle
    )
    hivm.FixpipeOp(
        None,
        _handle(src),
        _handle(dst),
        [],
        channel_split=channel_split,
        c0_pad_en=c0_pad_en,
        quant_scale=scale,
        **_unit_flags(config.unit_flag_ctrl, config.unit_flag_group_id),
        **attributes,
    )


def store_l0c_to_gm(src, dst, params=None):
    _route(src, dst, ("l0c", "gm"))
    _fixpipe(src, dst, _params(params, FixpipeL0C2GMParams))


def copy_l0c_to_ub(src, dst, params=None):
    _route(src, dst, ("l0c", "ub"))
    config = _params(params, FixpipeL0C2UBParams)
    if not isinstance(config.dma_mode, FixpipeDMAMode):
        raise TypeError("copy_l0c_to_ub requires dma_mode to be a FixpipeDMAMode")
    if config.dma_mode is FixpipeDMAMode.NZ2NZ:
        if len(dst.shape) != 4:
            raise ValueError(
                "NZ2NZ requires a 4D blocked destination; select NZ2ND for 2D"
            )
        _, m1, m0, _ = dst.shape
        if len(src.shape) == 4 and m1 is not None and m0 is not None:
            if m1 * m0 * 16 > 65535:
                raise ValueError(
                    "NZ2NZ destination block stride exceeds 65535 elements"
                )
    _fixpipe(src, dst, config)


def copy_l0c_to_l1(src, dst, params=None):
    _route(src, dst, ("l0c", "l1"))
    _fixpipe(src, dst, _params(params, FixpipeL0C2L1Params))


def set_ctrl(enable, idx):
    hivm.SetCtrlOp(_bool(enable, "enable"), _integer(idx, "idx"))


def set_atomic(kind, dtype):
    if not isinstance(kind, AtomicKind):
        raise ValueError("set_atomic kind must be AtomicKind.NONE, ADD, MAX, or MIN")
    dtype = _type(dtype)
    if str(dtype) not in ("f32", "f16", "bf16", "i8", "i16", "i32"):
        raise ValueError("set_atomic dtype must be f32, f16, bf16, i8, i16, or i32")
    hivm.SetAtomicOp(hivm.AtomicKind[kind.name], type_=ir.TypeAttr.get(dtype))
