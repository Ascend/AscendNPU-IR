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
"""Standalone kernel specialization and module construction."""
import ast
import functools
import inspect
import textwrap
from types import ModuleType

from ._language import constexpr


def _constexpr_annotation(annotation, function):
    if annotation is constexpr:
        return True
    if not isinstance(annotation, str):
        return False
    parts = annotation.strip("\"'").split(".")
    namespace = {**function.__globals__, **inspect.getclosurevars(function).nonlocals}
    value = namespace.get(parts[0])
    for name in parts[1:]:
        value = getattr(value, name, None) if isinstance(value, ModuleType) else None
    if value is constexpr:
        return True
    if parts[-1] == "constexpr":
        raise TypeError(f"cannot resolve constexpr annotation {annotation!r}")
    return False


def kernel(function=None):
    """Compile a standalone kernel to IR through its module() entry."""
    return _Kernel if function is None else _Kernel(function)


jit = kernel


class _Kernel:

    def __init__(self, function):
        functools.update_wrapper(self, function)
        self.fn = inspect.unwrap(function)
        self._signature = inspect.signature(self.fn, eval_str=False)
        parameters = self._signature.parameters.values()
        if any(p.kind in (p.VAR_POSITIONAL, p.VAR_KEYWORD) for p in parameters):
            raise TypeError("TLA kernels require a fixed parameter list")
        self._constexprs = {
            p.name
            for p in parameters if _constexpr_annotation(p.annotation, self.fn)
        }
        self._arguments = [p.name for p in parameters if p.name not in self._constexprs]

    def _bind(self, args, kwargs):
        bound = self._signature.bind(*args, **kwargs)
        bound.apply_defaults()
        return bound.arguments

    @functools.cached_property
    def _source(self):
        lines, start = inspect.getsourcelines(self.fn)
        tree = ast.parse(textwrap.dedent("".join(lines))).body[0]
        if not isinstance(tree, ast.FunctionDef):
            raise TypeError("a TLA kernel must be a synchronous function")
        statements = tree.body[1:] if ast.get_docstring(tree) is not None else tree.body
        return statements, inspect.getfile(self.fn), start

    def module(self, argument_types, target=None, **constants):
        """Lower this kernel using logical argument types in the active context."""
        from ._frontend import lower
        return lower(self, argument_types, target=target, **constants)
