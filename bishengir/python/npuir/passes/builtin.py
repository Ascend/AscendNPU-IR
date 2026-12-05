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

"""Pass builders for upstream MLIR passes."""

__all__ = [
    "arith_expand",
    "canonicalize",
    "convert_arith_to_llvm",
    "convert_index_to_llvm",
    "convert_scf_to_cf",
    "cse",
    "expand_strided_metadata",
    "lower_affine",
    "reconcile_unrealized_casts",
]


def arith_expand() -> str:
    """Expand arithmetic operations."""
    return "arith-expand"


def canonicalize() -> str:
    """Canonicalize operations."""
    return "canonicalize"


def convert_arith_to_llvm() -> str:
    """Lower arithmetic operations to the LLVM dialect."""
    return "convert-arith-to-llvm"


def convert_index_to_llvm() -> str:
    """Lower index operations to the LLVM dialect."""
    return "convert-index-to-llvm"


def convert_scf_to_cf() -> str:
    """Lower structured control flow to control-flow operations."""
    return "convert-scf-to-cf"


def cse() -> str:
    """Eliminate common subexpressions."""
    return "cse"


def expand_strided_metadata() -> str:
    """Expand operations that manipulate strided metadata."""
    return "expand-strided-metadata"


def lower_affine() -> str:
    """Lower affine operations to arithmetic and control flow."""
    return "lower-affine"


def reconcile_unrealized_casts() -> str:
    """Reconcile unrealized conversion casts."""
    return "reconcile-unrealized-casts"
