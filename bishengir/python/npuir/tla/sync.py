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

"""TLA synchronization operations."""

from enum import Enum

from .. import ir
from ..dialects import hivm
from ._values import Buffer, Scalar, _cast, _handle, _index, _runtime, _scalar_dtype
from ._scope import _active_scope, _core, _outside_simd

__all__ = [
    "MODE",
    "PIPE",
    "barrier",
    "block_set_flag",
    "block_wait_flag",
    "create_pbarriers",
    "mutex_lock",
    "mutex_unlock",
    "pbarrier_arrive",
    "pbarrier_try_wait",
    "pbarrier_wait",
    "set_flag",
    "sub_block_id",
    "sync_all",
    "wait_flag",
]


class MODE(Enum):
    INTER = 0
    SUBBLOCK = 1
    BLOCK = 2
    INTRA = 3


class PIPE(Enum):
    S = PIPE_S = "PIPE_S"
    V = PIPE_V = "PIPE_V"
    M = PIPE_M = "PIPE_M"
    MTE1 = PIPE_MTE1 = "PIPE_MTE1"
    MTE2 = PIPE_MTE2 = "PIPE_MTE2"
    MTE3 = PIPE_MTE3 = "PIPE_MTE3"
    F = PIPE_FIX = "PIPE_FIX"
    ALL = PIPE_ALL = "PIPE_ALL"


def _pipe(pipe, *, all_pipes=False):
    if not isinstance(pipe, PIPE):
        raise TypeError("pipe must be a tla.sync.PIPE member")
    cube = _core() == hivm.TCoreType.CUBE
    allowed = (PIPE.M, PIPE.MTE1, PIPE.F) if cube else (PIPE.V,)
    if pipe not in (PIPE.S, PIPE.MTE2, PIPE.MTE3, *allowed) and not (
        all_pipes and pipe is PIPE.ALL
    ):
        raise ValueError(f"{pipe.value} is unavailable on the enclosing core")
    return hivm.PIPE[pipe.value]


def _i64(value):
    return ir.IntegerAttr.get(ir.IntegerType.get_signless(64), value)

def _i32(value):
    return ir.IntegerAttr.get(ir.IntegerType.get_signless(32), value)


def _id(value, low, high, name, make_attr, dtype="i64"):
    if type(value) is int:
        if not low <= value <= high:
            raise ValueError(f"{name} must be in [{low}, {high}], got {value}")
        return {f"static_{name}": make_attr(value)}
    if not _runtime(value):
        raise TypeError(f"{name} must be an integer scalar")
    kind = _scalar_dtype(value)
    bitwidth = int(dtype[1:])
    if not kind.is_int() or kind.is_bool() or kind.primitive_bitwidth > bitwidth:
        raise TypeError(f"{name} must be a non-boolean integer scalar up to {dtype}")
    return {f"dynamic_{name}": _cast(value, dtype).handle}


def barrier(pipe):
    hivm.PipeBarrierOp(_pipe(pipe, all_pipes=True))


def _event(operation, pipe1, pipe2, event_id):
    ids = _id(event_id, 0, 7, "event_id", lambda value: hivm.EVENT[f"EVENT_ID{value}"])
    operation(_pipe(pipe1), _pipe(pipe2), **ids)


def set_flag(pipe1, pipe2, event_id):
    _event(hivm.SetFlagOp, pipe1, pipe2, event_id)


def wait_flag(pipe1, pipe2, event_id):
    _event(hivm.WaitFlagOp, pipe1, pipe2, event_id)


def sync_all(mode):
    if type(mode) is not bool:
        raise TypeError("sync_all mode must be bool")
    _outside_simd("sync_all")
    if not mode and _active_scope() is not None:
        core = _core()
        if core != hivm.TCoreType.VECTOR:
            raise ValueError("tla.sync.sync_all(False) requires a Vector scope")
        # Expand the barrier while its core scope is still available. A pipe
        # barrier emitted after scope inlining can otherwise land on both cores.
        barrier = hivm.PipeBarrierOp(hivm.PIPE.PIPE_ALL)
        barrier.operation.attributes["tla.implicit_sync"] = ir.UnitAttr.get()
        src, dst = hivm.PIPE.PIPE_MTE3, hivm.PIPE.PIPE_S
        inter = hivm.SyncBlockInstrMode(MODE.INTER.value)
        hivm.SyncBlockSetOp(
            core, src, dst, static_flag_id=_i64(14), tsync_instr_mode=inter
        )
        hivm.SyncBlockWaitOp(
            core, src, dst, static_flag_id=_i64(14), tsync_instr_mode=inter
        )
        return
    target = hivm.SyncBlockMode.ALL if mode else hivm.SyncBlockMode.ALL_VECTOR
    pipe = hivm.PIPE.PIPE_ALL
    hivm.SyncBlockOp(target, tcube_pipe=pipe if mode else None, tvector_pipe=pipe)


def _block(mode, pipe, flagid, *, setting):
    if not isinstance(mode, MODE):
        raise TypeError("mode must be a tla.sync.MODE member")
    core, pipe = _core(), _pipe(pipe)
    if mode is MODE.INTRA:
        operation = hivm.SyncIntraBlockSetOp if setting else hivm.SyncIntraBlockWaitOp
        ids = _id(flagid, 0, 31 if core == hivm.TCoreType.CUBE else 15, "sync_id", _i64)
        operation(core, pipe, **ids)
    else:
        operation = hivm.SyncBlockSetOp if setting else hivm.SyncBlockWaitOp
        ids = _id(flagid, 0, 15, "flag_id", _i64)
        operation(
            core,
            pipe,
            pipe,
            tsync_instr_mode=hivm.SyncBlockInstrMode(mode.value),
            **ids,
        )


def block_set_flag(mode, pipe, flagid):
    _block(mode, pipe, flagid, setting=True)


def block_wait_flag(mode, pipe, flagid):
    _block(mode, pipe, flagid, setting=False)


def _mutex(operation, bufid, pipe, mode):
    if type(mode) is not bool:
        raise TypeError("mutex mode must be bool")
    operation(_pipe(pipe), mode, **_id(bufid, 0, 31, "buf_id", _i64))


def mutex_lock(bufid, pipe, mode=False):
    _mutex(hivm.GetBufOp, bufid, pipe, mode)


def mutex_unlock(bufid, pipe, mode=False):
    _mutex(hivm.RlsBufOp, bufid, pipe, mode)


def sub_block_id():
    return Scalar(hivm.GetSubBlockIdxOp().result, "i64")


def create_pbarriers(buffer, count) -> Buffer:
    """Carve an array of counting barriers out of a zero-initialized GM buffer."""
    dynamic = ir.ShapedType.get_dynamic_size()
    result_type = ir.MemRefType.get(
        [dynamic],
        ir.IntegerType.get_signless(32),
        ir.StridedLayoutAttr.get(0, [32]),
        None,
    )
    return Buffer(
        hivm.CreatePBarriersOp(result_type, _handle(buffer), _index(count)).result,
        "i32",
    )


def pbarrier_arrive(barriers, index):
    """Signal arrival at a counting barrier."""
    hivm.PBarrierArriveOp(_handle(barriers), _index(index))


def _pbarrier_wait(operation, barriers, index, threshold):
    ids = _id(threshold, 1, 0x7FFFFFFF, "threshold", _i32, dtype="i32")
    return operation(_handle(barriers), _index(index), **ids)


def pbarrier_wait(barriers, index, threshold):
    """Block until a counting barrier reaches its threshold."""
    _pbarrier_wait(hivm.PBarrierWaitOp, barriers, index, threshold)


def pbarrier_try_wait(barriers, index, threshold):
    """Test a counting barrier without blocking."""
    op = _pbarrier_wait(hivm.PBarrierTryWaitOp, barriers, index, threshold)
    return Scalar(op.result, "i1")
