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

"""Shared DMA and Cube control attributes."""

from enum import IntEnum
from .. import ir
from ..dialects import hivm


class UnitFlagMode(IntEnum):
    DISABLED = 0
    RESERVED = 1
    ENABLED_WITHOUT_UPDATE = 2
    ENABLED_WITH_UPDATE = 3


def _integer(value, name, bits=64):
    if type(value) is not int or not -(1 << (bits - 1)) <= value < 1 << (bits - 1):
        raise ValueError(f"{name} must be a compile-time i{bits} integer")
    return value


def _bool(value, name):
    if type(value) is not bool:
        raise TypeError(f"{name} must be a compile-time bool")
    return value


def _unit_flags(control, group=None):
    mode = None
    if control is not None:
        if isinstance(control, UnitFlagMode):
            control = control.value
        mode = ir.ArrayAttr.get(
            [
                hivm.UnitFlagAttr.get(
                    hivm.UNIT_FLAG(_integer(control, "unit_flag_ctrl", 32))
                )
            ]
        )
    if group is not None:
        group = _integer(group, "unit_flag_group_id")
    return {"unit_flag_mode": mode, "unit_flag_group_id": group}
