# Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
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

"""Compiler module for AscendNPU IR.

This module provides the compile function that wraps the bishengir-compile binary.
"""

import os
import subprocess
from pathlib import Path
from typing import Optional, List, Union, NamedTuple


class CompileResult(NamedTuple):
    """Compiler exit status, captured output and output path."""

    returncode: int
    stdout: str
    stderr: str
    output_path: str


def _get_compiler_path() -> Path:
    """Locate the compiler bundled with this package."""
    package_dir = Path(__file__).parent

    binary_name = "bishengir-compile"

    binary_path = package_dir / "bin" / binary_name
    if binary_path.exists():
        return binary_path

    raise FileNotFoundError(f"Package compiler is missing: {binary_path}")


def compile(
    input: str,
    output_path: Optional[Union[str, Path]] = None,
    option: Optional[List[str]] = None,
) -> CompileResult:
    """Compile MLIR with the packaged toolchain and external CANN dependencies.

    Returns the compiler exit status, captured output and output path. Empty
    input raises ValueError; a missing packaged compiler raises FileNotFoundError."""
    if not input or not input.strip():
        raise ValueError("Input MLIR string cannot be empty")

    compiler_path = _get_compiler_path()

    cmd = [str(compiler_path)]

    cmd.append("-")

    if output_path:
        cmd.extend(["-o", str(output_path)])

    if option:
        cmd.extend(option)

    result = subprocess.run(
        cmd, input=input, capture_output=True, text=True, check=False,
        env={**os.environ, "PATH": str(compiler_path.parent) + os.pathsep + os.environ.get("PATH", "")}
    )

    if output_path:
        final_output_path = str(output_path)
    else:
        final_output_path = "a.out"

    return CompileResult(
        returncode=result.returncode,
        stdout=result.stdout,
        stderr=result.stderr,
        output_path=final_output_path,
    )


__all__ = ["compile", "CompileResult"]
