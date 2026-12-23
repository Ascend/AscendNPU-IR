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
"""Shared standalone TLA AST lowering, independent of Triton."""
import ast
import builtins
import inspect
from collections import ChainMap
import operator
from dataclasses import fields, is_dataclass
from enum import Enum

from .. import ir
from ..dialects import arith, func, hivm, scf
from . import scalar
from ._types import buffer_type, dtype, vector_type
from ._scope import _Pipeline, _Task, _active_scope, _region, _mark_pipeline_stages, scope
from ._values import (
    Buffer,
    Scalar,
    Vector,
    BufferAccess,
    _Pointer,
    _Value,
    _binary,
    _cast,
    _compare,
    _condition,
    _index,
    _literal,
    _scalar_dtype,
    _select,
)

from ._language import constexpr, range, static_assert, _Grid, _grid
from ._kernel import _Kernel

_PURE_EXPRESSIONS = (
    ast.Name,
    ast.Constant,
    ast.BinOp,
    ast.UnaryOp,
    ast.Compare,
    ast.BoolOp,
    ast.IfExp,
    ast.Load,
    ast.operator,
    ast.unaryop,
    ast.cmpop,
    ast.boolop,
)


def _pure_expression(node):
    return all(isinstance(child, _PURE_EXPRESSIONS) for child in ast.walk(node))


class _Return(Exception):

    def __init__(self, value):
        self.value = value


_BINARY = {
    ast.Add: "add",
    ast.Sub: "sub",
    ast.Mult: "mul",
    ast.Div: "truediv",
    ast.FloorDiv: "floordiv",
    ast.Mod: "mod",
    ast.BitAnd: "and",
    ast.BitOr: "or",
    ast.BitXor: "xor",
    ast.LShift: "lshift",
    ast.RShift: "rshift",
}
_COMPARE = {
    ast.Eq: "eq",
    ast.NotEq: "ne",
    ast.Lt: "lt",
    ast.LtE: "le",
    ast.Gt: "gt",
    ast.GtE: "ge",
}
_STATIC_COMPARE = {
    ast.Is: operator.is_,
    ast.IsNot: operator.is_not,
    ast.In: lambda a, b: a in b,
    ast.NotIn: lambda a, b: a not in b,
}
_BUILTINS = {
    "range": range,
    "len": len,
    "int": int,
    "float": float,
    "bool": bool,
    "min": min,
    "max": max,
}


def _is_compile_time(value):
    if isinstance(value, (tuple, list)):
        return all(_is_compile_time(item) for item in value)
    if is_dataclass(value) and not isinstance(value, type):
        return value.__dataclass_params__.frozen and all(
            _is_compile_time(getattr(value, field.name)) for field in fields(value))
    return value is None or isinstance(value, (bool, int, float, str, Enum, ir.Type))


def _attribute(value, name):
    if name.startswith("_"):
        raise AttributeError(f"unsupported TLA attribute {name!r}")
    return getattr(value, name)


def _lower_body(kernel, values, module, cores):
    for name in kernel._constexprs:
        if not _is_compile_time(values[name]):
            raise TypeError(f"TLA constexpr {name!r} requires a compile-time value")
    function = kernel.fn
    statements, file, start = kernel._source
    closure = inspect.getclosurevars(function)
    # Names used only by local annotations can be absent from bytecode.
    namespace = ChainMap(closure.nonlocals, function.__globals__)
    lower = _Body(
        namespace,
        values,
        kernel._constexprs,
        module,
        cores,
        file,
        start,
        frozenset(function.__code__.co_varnames),
    )
    try:
        lower.statements(statements)
    except _Return as returned:
        return returned.value
    return None


class _Body:

    def __init__(self, namespace, values, constexprs, module, cores, file, start,
                 local_names):
        self.namespace = namespace
        self.local_names = local_names
        self.values = values
        self.constexprs = set(constexprs)
        self.module = module
        self.cores = cores
        self.file = file
        self.start = start
        self.tasks = None

    def child(self):
        return _Body(
            self.namespace,
            dict(self.values),
            self.constexprs,
            self.module,
            self.cores,
            self.file,
            self.start,
            self.local_names,
        )

    def statements(self, body):
        for node in body:
            with ir.Location.file(self.file, self.start + node.lineno - 1,
                                  node.col_offset + 1):
                try:
                    self.statement(node)
                except (
                        TypeError,
                        ValueError,
                        NotImplementedError,
                        SyntaxError,
                        NameError,
                ) as error:
                    if not hasattr(error, "tla_source"):
                        error.tla_source = f"{self.file}:{self.start + node.lineno - 1}"
                        error.args = (f"{error}\nTLA source: {error.tla_source}", )
                        if isinstance(error, SyntaxError):
                            error.msg = error.args[0]
                    raise

    def region(self, body):
        try:
            self.statements(body)
        except _Return:
            raise SyntaxError("return inside a TLA region is unsupported") from None

    def assign(self, target, value):
        match target:
            case ast.Name(id=name):
                if name in self.constexprs:
                    raise SyntaxError(f"cannot assign to TLA constexpr {name!r}")
                self.values[name] = value
            case ast.Tuple(elts=items) | ast.List(elts=items):
                if len(items) != len(value):
                    raise ValueError("TLA tuple assignment arity mismatch")
                for item, part in zip(items, value):
                    self.assign(item, part)
            case _:
                raise SyntaxError(
                    f"unsupported TLA assignment: {type(target).__name__}")

    def statement(self, node):
        match node:
            case ast.Assign(targets=targets, value=value):
                result = self.expression(value)
                for target in targets:
                    self.assign(target, result)
            case ast.AnnAssign(target=ast.Name() as target,
                               annotation=annotation,
                               value=value):
                if value is None or self.expression(annotation) is not constexpr:
                    raise SyntaxError(
                        "a TLA annotated assignment requires a constexpr initializer")
                result = self.expression(value)
                if not _is_compile_time(result):
                    raise TypeError(
                        f"TLA constexpr {target.id!r} requires a compile-time value")
                self.assign(target, result)
                self.constexprs.add(target.id)
            case ast.AugAssign(target=target, op=op, value=value):
                if type(op) not in _BINARY:
                    raise SyntaxError(f"unsupported TLA operator: {type(op).__name__}")
                self.assign(
                    target,
                    _binary(
                        _BINARY[type(op)],
                        self.expression(target),
                        self.expression(value),
                    ),
                )
            case ast.Expr(value=value):
                self.expression(value)
            case ast.Pass():
                pass
            case ast.Return(value=value):
                raise _Return(None if value is None else self.expression(value))
            case ast.Assert(test=test, msg=msg):
                static_assert(self.expression(test),
                              "" if msg is None else self.expression(msg))
            case ast.With(items=[ast.withitem(context_expr=expr, optional_vars=None)],
                          body=body):
                self.scope_region(self.expression(expr), body, node)
            case ast.If(test=test, body=body, orelse=alternate):
                self.branch(self.expression(test), body, alternate)
            case ast.For(target=ast.Name(id=name), iter=iterator, body=body, orelse=[]):
                self.loop(name, self.expression(iterator), body)
            case ast.While(test=test, body=body, orelse=[]):
                self.while_loop(test, body)
            case _:
                raise SyntaxError(f"unsupported TLA statement: {type(node).__name__}")

    def expression(self, node):
        match node:
            case ast.Constant(value=value):
                return value
            case ast.Tuple(elts=items) | ast.List(elts=items):
                return tuple(self.expression(item) for item in items)
            case ast.Name(id=name):
                if name in self.values:
                    return self.values[name]
                if name in self.local_names:
                    raise NameError(f"undefined TLA name {name!r}")
                if name in self.namespace:
                    return self.namespace[name]
                if name in _BUILTINS:
                    return _BUILTINS[name]
                raise NameError(f"undefined TLA name {name!r}")
            case ast.Attribute(value=value, attr=name):
                return _attribute(self.expression(value), name)
            case ast.Subscript(value=value, slice=index):
                value, index = self.expression(value), self.expression(index)
                return value[index]
            case ast.BinOp(left=a, op=kind, right=b):
                if type(kind) not in _BINARY:
                    raise SyntaxError(
                        f"unsupported TLA operator: {type(kind).__name__}")
                return _binary(_BINARY[type(kind)], self.expression(a),
                               self.expression(b))
            case ast.Compare(left=left, ops=operators, comparators=terms):
                left, result = self.expression(left), True
                for kind, right in zip(operators, terms):
                    right = self.expression(right)
                    comparison = (_STATIC_COMPARE[type(kind)](left, right)
                                  if type(kind) in _STATIC_COMPARE else _compare(
                                      _COMPARE[type(kind)], left, right))
                    result = (comparison if result is True else _binary(
                        "and", result, comparison))
                    if result is False:
                        break
                    left = right
                return result
            case ast.UnaryOp(op=ast.USub(), operand=value):
                return -self.expression(value)
            case ast.UnaryOp(op=ast.UAdd(), operand=value):
                return +self.expression(value)
            case ast.UnaryOp(op=ast.Invert(), operand=value):
                return ~self.expression(value)
            case ast.UnaryOp(op=ast.Not(), operand=value):
                value = self.expression(value)
                if isinstance(value, Scalar):
                    _condition(value)
                    return _binary("xor", value, True)
                return not value
            case ast.BoolOp(op=kind, values=items):
                operation = "and" if isinstance(kind, ast.And) else "or"
                result = self.expression(items[0])
                for item in items[1:]:
                    if _is_compile_time(result):
                        if bool(result) == isinstance(kind, ast.Or):
                            break
                        result = self.expression(item)
                    else:
                        other = self.expression(item)
                        _condition(result)
                        _condition(other)
                        result = _binary(operation, result, other)
                return result
            case ast.IfExp(test=test, body=yes, orelse=no):
                test = self.expression(test)
                if _is_compile_time(test):
                    return self.expression(yes if test else no)
                if not all(_pure_expression(branch) for branch in (yes, no)):
                    raise SyntaxError(
                        "dynamic conditional expressions require pure values; "
                        "use an explicit if for calls")
                return _select(test, self.expression(yes), self.expression(no))
            case ast.Call(func=function, args=args, keywords=keywords):
                op, values = self.expression(function), []
                if any(keyword.arg is None for keyword in keywords):
                    raise SyntaxError("TLA calls do not support **kwargs unpacking")
                values.extend(self.expression(arg) for arg in args)
                named = {kw.arg: self.expression(kw.value) for kw in keywords}
                if isinstance(op, _Kernel):
                    return _lower_body(op, op._bind(values, named), self.module,
                                       self.cores)
                if op in (min, max) and any(
                        isinstance(value, Scalar) for value in values):
                    if len(values) != 2 or named:
                        raise TypeError(
                            "runtime TLA min/max expects two scalar arguments")
                    return scalar._extrema(*values, scalar.PropagateNan.NONE, op is max)
                if callable(op) and (op in _BUILTINS.values() or getattr(
                        op, "__module__", "").startswith(__package__ + ".")):
                    return op(*values, **named)
        raise SyntaxError(f"unsupported TLA expression: {type(node).__name__}")

    def _assigned(self, body):
        assigned = set()

        def static(node):
            if not _pure_expression(node):
                return unknown
            for child in ast.walk(node):
                if not isinstance(child, ast.Name):
                    continue
                value = self.values.get(child.id, unknown)
                if value is unknown and child.id not in self.local_names:
                    value = self.namespace.get(child.id, unknown)
                if value is unknown or not _is_compile_time(value):
                    return unknown
            return self.expression(node)

        unknown = object()
        pending = list(body)
        while pending:
            node = pending.pop()
            if isinstance(node, ast.With):
                continue
            if isinstance(node, ast.If):
                condition = static(node.test)
                if condition is not unknown:
                    pending.extend(node.body if condition else node.orelse)
                    continue
            if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
                assigned.add(node.id)
            pending.extend(ast.iter_child_nodes(node))
        return assigned

    def _carried(self, body, ignore=None):
        assigned = self._assigned(body)
        names, values = [], []
        for name, value in self.values.items():
            if name == ignore or name not in assigned:
                continue
            if name in self.constexprs or isinstance(value,
                                                     (Buffer, _Pointer, BufferAccess)):
                raise SyntaxError(
                    f"{name} cannot be reassigned across TLA control flow")
            names.append(name)
            if not isinstance(value, (Scalar, Vector)):
                value = _cast(value, _scalar_dtype(value))
                self.values[name] = value
            values.append(value)
        return names, values

    def _bind_results(self, names, values):
        for name, value in zip(names, values):
            self.values[name] = self.values[name]._rebind(value)

    @staticmethod
    def _yield(child, names, initial):
        result = []
        for name, before in zip(names, initial):
            value = child.values[name]
            if not isinstance(value, _Value) and isinstance(before, Scalar):
                value = _literal(value, before.dtype)
            if (type(value) is not type(before) or value.dtype != before.dtype
                    or value.type != before.type):
                raise TypeError(
                    f"TLA control-flow value {name!r} must preserve its type and dtype")
            result.append(value.handle)
        return result

    def _finish_if(self, operation, results):
        if any(isinstance(value, Vector) for branch in results for value in branch):
            raise NotImplementedError(
                "dynamic if Vector results require the backend vector-layout fix; "
                "store inside each branch or select existing vectors instead")
        prototypes = []
        for i, (left, right) in enumerate(zip(*results)):
            if not isinstance(left, (Scalar, Vector)) and not isinstance(
                    right, (Scalar, Vector)):
                kind = _scalar_dtype(left)
                if kind != _scalar_dtype(right):
                    raise TypeError("branch results must preserve their logical dtype")
                with ir.InsertionPoint(operation.then_block):
                    left = _literal(left, kind)
                results[0][i] = left
            prototype = left if isinstance(left, (Scalar, Vector)) else right
            for branch, value in enumerate((left, right)):
                if not isinstance(value, _Value) and isinstance(prototype, Scalar):
                    block = (operation.then_block
                             if branch == 0 else operation.else_block)
                    with ir.InsertionPoint(block):
                        value = _literal(value, prototype.dtype)
                    results[branch][i] = value
                if (type(value) is not type(prototype) or value.dtype != prototype.dtype
                        or value.type != prototype.type):
                    raise TypeError(
                        "each branch result must preserve its type and dtype")
            prototypes.append(prototype)
        with ir.InsertionPoint(operation.operation):
            final = scf.IfOp(operation.condition, [v.type for v in prototypes],
                             hasElse=True)
        for old, new, values in zip(
            (operation.then_block, operation.else_block),
            (final.then_block, final.else_block),
                results,
        ):
            for op in list(old.operations):
                new.append(op.operation.detach_from_parent())
            with ir.InsertionPoint(new):
                scf.YieldOp([v.handle for v in values])
        operation.operation.erase()
        return [value._rebind(raw) for value, raw in zip(prototypes, final.results)]

    def branch(self, condition, body, alternate):
        if _is_compile_time(condition):
            self.statements(body if condition else alternate)
            return
        assigned = self._assigned([*body, *alternate])
        names, _ = self._carried([*body, *alternate])
        operation = scf.IfOp(_condition(condition), [], hasElse=True)
        children = []
        for block, statements in (
            (operation.then_block, body),
            (operation.else_block, alternate),
        ):
            child = self.child()
            with ir.InsertionPoint(block):
                child.region(statements)
            children.append(child)
        for name in sorted(assigned - self.values.keys()):
            if all(name in child.values for child in children):
                if any(
                        isinstance(child.values[name], (Buffer, _Pointer, BufferAccess))
                        for child in children):
                    raise TypeError(
                        "Buffer identities cannot be merged across dynamic branches")
                names.append(name)
        results = self._finish_if(operation, [[child.values[name] for name in names]
                                              for child in children])
        self.values.update(zip(names, results))

    def loop(self, name, loop, body):
        if name in self.constexprs:
            raise SyntaxError(f"loop induction shadows TLA constexpr {name!r}")
        if isinstance(loop, builtins.range):
            for value in loop:
                self.values[name] = value
                self.statements(body)
            return
        if isinstance(loop, _Pipeline):
            self.pipeline_loop(name, loop, body)
            return
        if not isinstance(loop, range):
            raise TypeError("TLA for expects a range, static_range, or pipeline")
        if type(loop.step) is int and loop.step <= 0:
            raise ValueError("TLA range step must be positive")
        names, values = self._carried(body, ignore=name)
        operation = scf.ForOp(
            *(_index(arg) for arg in (loop.start, loop.stop, loop.step)),
            [value.handle for value in values],
        )
        for key, value in loop.attributes.items():
            if value is not None and value is not False:
                operation.attributes[key] = (
                    ir.UnitAttr.get() if type(value) is bool else ir.IntegerAttr.get(
                        ir.IntegerType.get_signless(32), value))
        child = self.child()
        with ir.InsertionPoint(operation.body):
            child._bind_results(names, operation.inner_iter_args)
            child.values[name] = Scalar(
                arith.IndexCastOp(ir.IntegerType.get_signless(64),
                                  operation.induction_variable).result,
                "i64",
            )
            child.region(body)
            scf.YieldOp(self._yield(child, names, values))
        self._bind_results(names, operation.results)

    def while_loop(self, test, body):
        names, values = self._carried(body)
        if any(isinstance(value, Vector) for value in values):
            raise NotImplementedError(
                "while-carried Vector values require the backend vector-layout fix; "
                "use a for loop when the iteration count is known")
        types = [value.type for value in values]
        operation = scf.WhileOp(types, [value.handle for value in values])
        before, after = [region.blocks.append(*types) for region in operation.regions]
        child = self.child()
        with ir.InsertionPoint(before):
            child._bind_results(names, before.arguments)
            scf.ConditionOp(_condition(child.expression(test)), list(before.arguments))
        with ir.InsertionPoint(after):
            child._bind_results(names, after.arguments)
            child.region(body)
            scf.YieldOp(self._yield(child, names, values))
        self._bind_results(names, operation.results)

    def scope_region(self, spec, body, source):
        task = spec if isinstance(spec, _Task) else None
        if task is not None:
            spec = task.kind()
        if not isinstance(spec, scope):
            raise TypeError("with expects a TLA core scope")
        if self.tasks is None and task is not None and task.stage is not None:
            raise ValueError("task stage requires an enclosing tla.pipeline loop")
        self.cores.add(spec.core)
        with _region(spec) as op:
            self.child().region(body)
        if self.tasks is not None:
            if task is None or task.stage is None:
                raise ValueError("direct pipeline scopes require a task name and stage")
            if any(task.name == name and source is not previous
                   for name, _, _, previous in self.tasks):
                raise ValueError(f"duplicate pipeline task {task.name!r}")
            if self.tasks and self.tasks[-1][1] > task.stage:
                raise ValueError("pipeline stages must be nondecreasing")
            self.tasks.append((task.name, task.stage, op, source))

    def pipeline_loop(self, name, loop, body):
        if self.tasks is not None or _active_scope() is not None:
            raise ValueError(
                "tla.pipeline cannot be nested in a pipeline or core scope")
        stop = loop.num_iters
        if type(stop) is not int and (not isinstance(stop, Scalar)
                                      or stop.dtype not in ("i32", "i64")):
            raise TypeError(
                "tla.pipeline requires a signed int32 or int64 iteration count")
        carried = (self._assigned(body) - {name}) & self.values.keys()
        if carried:
            raise ValueError("tla.pipeline does not support loop-carried values")
        operation = scf.ForOp(_index(0), _index(stop), _index(1))
        child = self.child()
        child.tasks = []
        with ir.InsertionPoint(operation.body):
            child.values[name] = Scalar(
                arith.IndexCastOp(ir.IntegerType.get_signless(64),
                                  operation.induction_variable).result,
                "i64",
            )
            child.region(body)
            if not child.tasks:
                raise ValueError(
                    "tla.pipeline requires at least one direct vector or cube task")
            if type(stop) is not int or stop > 1:
                _mark_pipeline_stages(self.module, operation, child.tasks)
            elif "tla.pipeline" not in self.module.operation.attributes:
                self.module.operation.attributes["tla.pipeline"] = ir.IntegerAttr.get(
                    ir.IntegerType.get_signless(32), 0)
            scf.YieldOp([])


def lower(function, argument_types, *, target=None, **constants):
    """Lower in the active MLIR context for the optional device target."""
    kernel = function if isinstance(function, _Kernel) else _Kernel(function)
    argument_types = tuple(argument_types)
    if any(not isinstance(t, (dtype, buffer_type, vector_type))
           for t in argument_types):
        raise TypeError("module arguments must be TLA logical types")
    if len(argument_types) != len(kernel._arguments):
        raise TypeError(f"expected {len(kernel._arguments)} runtime argument types")
    if constants.keys() - kernel._constexprs:
        names = ", ".join(sorted(constants.keys() - kernel._constexprs))
        raise TypeError(f"unknown TLA constexpr arguments: {names}")
    for name in kernel._constexprs:
        if name not in constants:
            default = kernel._signature.parameters[name].default
            if default is inspect.Parameter.empty:
                raise TypeError(f"missing TLA constexpr argument {name!r}")
            constants[name] = default

    file, line = (
        inspect.getfile(kernel.fn),
        kernel.fn.__code__.co_firstlineno,
    )
    with ir.Location.file(file, line, 1):
        module = ir.Module.create()
        if target is not None:
            module.operation.attributes["hacc.target"] = ir.Attribute.parse(
                f"#hacc.target<{ir.StringAttr.get(target)}>")
        with ir.InsertionPoint(module.body):
            physical = [type_.to_ir() for type_ in argument_types]
            entry = func.FuncOp(kernel.__name__, (physical, []))
        block = entry.add_entry_block()
        cores = set()
        with ir.InsertionPoint(block):
            values = dict(constants)
            runtime_args = block.arguments
            for name, value, type_ in zip(kernel._arguments, runtime_args,
                                          argument_types):
                if isinstance(type_, buffer_type):
                    values[name] = Buffer(value, type_.dtype)
                elif isinstance(type_, vector_type):
                    values[name] = Vector(value, type_.dtype)
                else:
                    values[name] = Scalar(value, type_)
            grid = _Grid(entry)
            token = _grid.set(grid)
            try:
                if _lower_body(kernel, values, module, cores) is not None:
                    raise TypeError("TLA kernel entry cannot return a value")
                func.ReturnOp([])
            finally:
                _grid.reset(token)
        core = ("MIX"
                if len(cores) > 1 else "AIC" if hivm.TCoreType.CUBE in cores else "AIV")
        # Only a MIX kernel shares all three 1 KiB SSBUF partitions.
        if core != "MIX" and grid.ssbuf_offset > 1024:
            raise ValueError("SSBUF allocation exceeds 1024 bytes outside MIX mode")
        module.operation.attributes["hivm.module_core_type"] = (
            hivm.TModuleCoreTypeAttr.get(hivm.TModuleCoreType[core]))
        entry.attributes["hivm.func_core_type"] = hivm.TFuncCoreTypeAttr.get(
            hivm.TFuncCoreType[core])
        module.operation.verify()
    return module
