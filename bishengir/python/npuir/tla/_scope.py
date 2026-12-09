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

"""Core scopes and staged loops shared by the kernel frontend and Ops."""

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from functools import wraps
from warnings import warn

from .. import ir
from ..dialects import hivm, scope as scope_ir

__all__ = ["build_context", "experimental", "pipeline", "scope"]

_current = ContextVar("tla_scope", default=None)


@dataclass
class _BuildContext:
    core: object
    vector_function: bool
    in_scope: bool = False


@contextmanager
def build_context(core="vector", simd=False, *, in_scope=False):
    """Set instruction semantics without creating an IR region.

    Nested contexts restore their parent, including after exceptions.
    Set in_scope when the consumer already owns an enclosing scope region.
    """
    if (
        core not in ("vector", "cube")
        or type(simd) is not bool
        or (core == "cube" and simd)
    ):
        raise ValueError("build_context requires vector/cube; SIMD requires vector")
    parent = _current.get()
    state = _BuildContext(
        hivm.TCoreType.VECTOR if core == "vector" else hivm.TCoreType.CUBE,
        simd,
        in_scope or simd or (parent is not None and parent.in_scope),
    )
    token = _current.set(state)
    try:
        yield state
    finally:
        _current.reset(token)


class scope:
    core = hivm.TCoreType.VECTOR
    vector_function = False


@dataclass(frozen=True)
class _Task:
    kind: type
    name: str
    stage: int | None


class _CoreScope(scope):
    @classmethod
    def task(cls, name, *, stage=None):
        if not isinstance(name, str) or not name:
            raise ValueError("task name must be a nonempty compile-time string")
        if stage is not None and (type(stage) is not int or not 0 <= stage < 64):
            raise ValueError("task stage must be a compile-time integer in [0, 64)")
        return _Task(cls, name, stage)


class vector(_CoreScope):
    pass


class cube(_CoreScope):
    core = hivm.TCoreType.CUBE


class simd(scope):
    vector_function = True


scope.vector = vector
scope.cube = cube
scope.simd = simd


def _active_scope():
    return _current.get()


def _core():
    current = _active_scope()
    return hivm.TCoreType.VECTOR if current is None else current.core


def _outside_simd(name):
    active = _active_scope()
    if active is not None and active.vector_function:
        raise ValueError(f"tla.{name} cannot be used inside SIMD VF")


@contextmanager
def _region(spec):
    core = "cube" if spec.core == hivm.TCoreType.CUBE else "vector"
    with build_context(core, spec.vector_function, in_scope=True):
        op = scope_ir.ScopeOp([])
        attrs = op.operation.attributes
        attrs["hivm.tcore_type"] = hivm.TCoreTypeAttr.get(spec.core)
        if spec.vector_function:
            unit = ir.UnitAttr.get()
            for name in ("no_inline", "outline", "hivm.vector_function"):
                attrs[name] = unit
            attrs["hivm.func_core_type"] = hivm.TFuncCoreTypeAttr.get(
                hivm.TFuncCoreType.AIV
            )
            attrs["hivm.vf_mode"] = hivm.VFModeAttr.get(hivm.VFMode.SIMD)
            attrs["vector_mode"] = ir.StringAttr.get("vec")
        with ir.InsertionPoint(op.regions[0].blocks.append()):
            yield op
            scope_ir.ReturnOp([])


def experimental(fn):
    @wraps(fn)
    def wrapper(*args, **kwargs):
        warn(
            f"TLA API {fn.__name__} is experimental and may change.",
            UserWarning,
            stacklevel=2,
        )
        return fn(*args, **kwargs)

    return wrapper


@dataclass(frozen=True)
class _Pipeline:
    num_iters: object


@experimental
def pipeline(num_iters):
    return _Pipeline(num_iters)


def _mark_pipeline_stages(module, loop, tasks):
    from itertools import groupby

    unit = ir.UnitAttr.get()
    i32 = ir.IntegerType.get_signless(32)
    depth = tasks[-1][1] + 1
    loop.attributes["hivm.cv_pipelined_loop"] = unit
    module.operation.attributes["tla.pipeline"] = ir.IntegerAttr.get(i32, 1)
    for stage, members in groupby(tasks, key=lambda task: task[1]):
        operations = [op for _, _, op, _ in members]
        result = operations[0]
        if len(operations) > 1:
            siblings = list(loop.body.operations)
            positions = [siblings.index(op) for op in operations]
            if positions != list(range(positions[0], positions[0] + len(positions))):
                raise ValueError("tasks in the same pipeline stage must be consecutive")
            with ir.InsertionPoint(result.operation):
                result = scope_ir.ScopeOp([])
            block = result.regions[0].blocks.append()
            for op in operations:
                block.append(op.operation.detach_from_parent())
            with ir.InsertionPoint(block):
                scope_ir.ReturnOp([])
        for name, value in (
            ("hivm.preload_num", depth - stage - 1),
            ("hivm.max_preload_num", depth),
        ):
            result.attributes[name] = ir.IntegerAttr.get(i32, value)
        result.attributes["no_inline"] = unit
