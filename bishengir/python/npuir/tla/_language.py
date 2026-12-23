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
"""TLA language tokens and launch index bindings."""
import builtins
from contextvars import ContextVar
from .. import ir
from ..dialects import hacc
from ._values import Scalar


class constexpr:
    """Mark a parameter whose value is supplied when lowering a kernel."""

    def __new__(cls, value):
        return value


class range:

    def __init__(
        self,
        arg1,
        arg2=None,
        step=None,
        num_stages=None,
        loop_unroll_factor=None,
        disallow_acc_multi_buffer=False,
        flatten=False,
        warp_specialize=False,
        disable_licm=False,
    ):
        self.start, self.stop = (0, arg1) if arg2 is None else (arg1, arg2)
        self.step = 1 if step is None else step
        self.attributes = {
            "tt.num_stages": num_stages,
            "tt.loop_unroll_factor": loop_unroll_factor,
            "tt.disallow_acc_multi_buffer": disallow_acc_multi_buffer,
            "tt.flatten": flatten,
            "tt.warp_specialize": warp_specialize,
            "llvm.loop_annotation.disable_licm": disable_licm,
        }


def static_range(arg1, arg2=None, step=None):
    start, stop = (0, arg1) if arg2 is None else (arg1, arg2)
    return builtins.range(start, stop, 1 if step is None else step)


def static_assert(cond, msg=""):
    if type(cond) is not bool:
        raise TypeError("tla.static_assert requires a compile-time bool")
    if not cond:
        raise AssertionError(msg)


_grid = ContextVar("tla_grid", default=None)


class _Grid:

    def __init__(self, entry):
        self.entry = entry
        self.ids = None
        self.ssbuf_offset = 0
        self.ssbuf_addresses = {}

    def bind(self):
        if self.ids is None:
            # The existing TLA prepare pipeline replaces the last three id
            # arguments using the hardware thread index and the three grid sizes.
            block = self.entry.body.blocks[0]
            i32 = ir.IntegerType.get_signless(32)
            new_args = [
                block.add_argument(i32, ir.Location.current) for _ in builtins.range(6)
            ]
            types = [value.type for value in block.arguments]
            attrs = self.entry.attributes
            attrs["function_type"] = ir.TypeAttr.get(ir.FunctionType.get(types, []))
            attrs["hacc.entry"] = ir.UnitAttr.get()
            attrs["hacc.function_kind"] = hacc.HACCFuncTypeAttr.get(
                hacc.HACCFuncType.DEVICE)
            self.ids = new_args
        return self.ids


def program_id(axis):
    if type(axis) is not int or not 0 <= axis < 3:
        raise ValueError("tla.program_id axis must be 0, 1, or 2")
    grid = _grid.get()
    if grid is None:
        raise RuntimeError("tla.program_id requires an active kernel")
    return Scalar(grid.bind()[axis + 3], "i32")


def num_programs(axis):
    """Return the launch grid size along axis 0, 1, or 2."""
    if type(axis) is not int or not 0 <= axis < 3:
        raise ValueError("tla.num_programs axis must be 0, 1, or 2")
    grid = _grid.get()
    if grid is None:
        raise RuntimeError("tla.num_programs requires an active kernel")
    return Scalar(grid.bind()[axis], "i32")
