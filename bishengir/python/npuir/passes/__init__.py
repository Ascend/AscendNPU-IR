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

"""Build BiShengIR passes and compose MLIR pipelines."""

from . import _gen_annotation as annotation
from . import _gen_conversion as conversion
from . import _gen_hacc as hacc
from . import _gen_hfusion as hfusion
from . import _gen_hivm as hivm
from . import _gen_hivmave as hivmave
from . import _gen_scope as scope
from . import _gen_transforms as transforms
from . import _gen_triton as triton
from . import builtin
from ._core import PassManager

__all__ = [
    "PassManager",
    "annotation",
    "builtin",
    "conversion",
    "hacc",
    "hfusion",
    "hivm",
    "hivmave",
    "scope",
    "transforms",
    "triton",
]
