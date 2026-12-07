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

"""Format pass options and compose nested MLIR pass pipelines."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Union

from ..passmanager import PassManager as _MlirPassManager


def _format_scalar(value: object) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    text = str(value)
    if not text:
        return '""'
    if not any(ch.isspace() or ch in "{}=,\"'()" for ch in text):
        return text
    # MLIR's PassOptions parser strips delimiters without unescaping them.
    if '"' not in text:
        return f'"{text}"'
    if "'" not in text:
        return f"'{text}'"
    raise ValueError("pass option values cannot contain both quote delimiters")


def _format_pass(pass_arg: str, options: Mapping[str, object]) -> str:
    parts = []
    for key, value in options.items():
        if value is None:
            continue
        if isinstance(value, Sequence) and not isinstance(
            value, (str, bytes, bytearray)
        ):
            items = [_format_scalar(item) for item in value]
            if any("," in item for item in items):
                raise ValueError(f"pass option '{key}' list elements cannot contain commas")
            rendered = ",".join(items)
        else:
            rendered = _format_scalar(value)
        parts.append(f"{key}={rendered}")
    return f"{pass_arg}{{{' '.join(parts)}}}" if parts else pass_arg


def _op_name(op: Union[str, type]) -> str:
    name = op if isinstance(op, str) else getattr(op, "OPERATION_NAME", None)
    if not isinstance(name, str) or not name:
        raise TypeError(f"expected an operation name or MLIR Op class, got {op!r}")
    return name


class _NestedPassManager:
    """Append pipelines at an operation path in an owning PassManager."""

    def __init__(self, root: PassManager, anchors: tuple[str, ...]) -> None:
        self._root = root
        self._anchors = anchors

    def add(self, *passes: str) -> None:
        for pipeline in passes:
            for anchor in reversed(self._anchors):
                pipeline = f"{anchor}({pipeline})"
            self._root.add(pipeline)

    def nest(self, op: Union[str, type]) -> _NestedPassManager:
        return _NestedPassManager(self._root, (*self._anchors, _op_name(op)))

    def __enter__(self) -> _NestedPassManager:
        return self

    def __exit__(self, *exc_info: object) -> None:
        pass


class PassManager(_MlirPassManager):
    """MLIR PassManager with variadic add and operation-anchored nesting."""

    def add(self, *passes: str) -> None:
        for pipeline in passes:
            super().add(pipeline)

    def nest(self, op: Union[str, type]) -> _NestedPassManager:
        return _NestedPassManager(self, (_op_name(op),))
