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

"""Compose the RegBase TLA affinity pipeline with MLIR's PassManager."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, fields, replace
from typing import Optional

from ..dialects import func, hivm as hivm_ir
from ..ir import IntegerAttr, Module, WalkResult
from ..passes import (
    PassManager,
    annotation,
    builtin,
    conversion,
    hacc,
    hfusion,
    hivm,
    hivmave,
    scope,
    transforms,
    triton,
)

__all__ = [
    "TLAConfig",
    "add_prepare_passes",
    "add_ave_prepare_passes",
    "add_memory_and_sync_passes",
    "add_lower_to_llvm_passes",
    "add_tla_passes",
    "run",
]


@dataclass
class TLAConfig:
    """Options used by the TLA affinity pipeline, with RegBase defaults."""

    target: str = "Ascend950PR_9579"
    custom_aic_number: int = -1
    custom_aiv_number: int = -1
    hivmc_version: str = ""
    enable_tla_cv_pipelining: bool = False
    disable_auto_inject_block_sync: bool = False
    disable_hivm_auto_inject_sync: bool = False
    disable_tightly_coupled_buffer_reuse: bool = False
    disable_vf_reachable_check: bool = False
    enable_memory_display: bool = False
    enable_print_memory_allocated_size: bool = False
    plan_memory_strategy: str = "default"
    plan_memory_ub_copy_bank_mode: str = "off"
    hivm_sync_solver_version: str = "v2"
    enable_hivm_unit_flag_sync: bool = True
    enable_hivm_auto_storage_align: bool = True
    enable_lib_call_no_inline: bool = True
    enable_sanitizer: bool = False
    enable_debug_info: bool = False
    enable_debug_variables: bool = False

    @classmethod
    def from_options(cls, options: Sequence[str]) -> TLAConfig:
        """Read the relevant bishengir-compile flags from an argument list."""
        by_flag = {field.name.replace("_", "-"): field for field in fields(cls)}
        bool_values = {"true": True, "1": True, "false": False, "0": False}
        values = {}
        index = 0
        while index < len(options):
            token = options[index]
            index += 1
            if token == "--":
                break
            if not token.startswith("-") or token[1:2].isdigit():
                continue
            flag, equals, raw = token.partition("=")
            field = by_flag.get(flag.lstrip("-"))
            if field is None:
                continue
            kind = type(field.default)
            if not equals:
                following = options[index] if index < len(options) else None
                if kind is bool and (
                    following is None or following.lower() not in bool_values
                ):
                    raw = "true"
                else:
                    if following is None or (
                        following.startswith("-")
                        and len(following) > 1
                        and not following[1].isdigit()
                    ):
                        raise ValueError(f"missing value for {flag}")
                    raw = following
                    index += 1
            if kind is bool:
                if raw.lower() not in bool_values:
                    raise ValueError(f"invalid boolean value for {flag}: {raw!r}")
                values[field.name] = bool_values[raw.lower()]
            else:
                values[field.name] = kind(raw)
        return cls(**values)


def add_prepare_passes(pm: PassManager, config: TLAConfig) -> None:
    """Attach the device spec and prepare task scopes and core types."""
    pm.add(
        hacc.append_device_spec(
            target=config.target,
            custom_aic_number=config.custom_aic_number,
            custom_aiv_number=config.custom_aiv_number,
            hivmc_version=config.hivmc_version or None,
        ),
        hfusion.adapt_triton_kernel(),
    )
    pm.nest(func.FuncOp).add(hivm.triton_global_kernel_args_to_hivm_op())
    pm.add(transforms.canonicalize_module())
    if config.enable_tla_cv_pipelining:
        pm.add(hivm.mark_preload_buffers())
    pm.add(
        scope.outline_scope(outline_marked_scopes_only=True),
        hivm.mark_real_core_type(bypass_shape_registry=True),
        scope.inline_scope(),
    )


def add_ave_prepare_passes(pm: PassManager, config: TLAConfig) -> None:
    """Materialize the input AVE's instruction and layout choices."""
    pm.nest(func.FuncOp).add(
        hivmave.process_membar(),
        hivmave.normalize_ops(),
        hivmave.remove_vector_layout_attr(),
        hivm.decompose_op(),
    )


def add_memory_and_sync_passes(pm: PassManager, config: TLAConfig) -> None:
    """Plan memory, split kernels and resolve synchronization."""
    pm.add(hivm.infer_mem_scope())
    pm.nest(func.FuncOp).add(hivm.mark_tightly_coupled_buffer())
    pm.add(
        hivm.plan_memory(
            enable_memory_display=(
                config.enable_memory_display
                or config.enable_print_memory_allocated_size
            ),
            disable_tightly_coupled_buffer_reuse=(
                config.disable_tightly_coupled_buffer_reuse
                or config.disable_auto_inject_block_sync
            ),
            disable_vf_reachable_check=config.disable_vf_reachable_check,
            plan_memory_strategy=config.plan_memory_strategy,
            enable_tla_mode=True,
            plan_memory_ub_copy_bank_mode=config.plan_memory_ub_copy_bank_mode,
        )
    )
    if not config.disable_auto_inject_block_sync:
        pm.nest(func.FuncOp).add(
            hivm.cross_core_gss(solver_version=config.hivm_sync_solver_version)
        )
    pm.add(hivm.v2_split_kernel())
    if config.enable_tla_cv_pipelining:
        pm.add(hivm.create_preload(bypass_shape_registry=True))

    pm.nest(func.FuncOp).add(builtin.cse())
    pm.add(builtin.canonicalize())
    with pm.nest(func.FuncOp) as fpm:
        if not config.disable_hivm_auto_inject_sync:
            fpm.add(
                hivm.graph_sync_solver(
                    enable_unit_flag=config.enable_hivm_unit_flag_sync,
                    solver_version=config.hivm_sync_solver_version,
                )
            )
        fpm.add(hivm.enable_multi_buffer(), hivm.lower_multi_buffer_counter())
    pm.add(builtin.canonicalize())
    pm.nest(func.FuncOp).add(builtin.cse())


def add_lower_to_llvm_passes(pm: PassManager, config: TLAConfig) -> None:
    """Lower RegBase TLA kernels to the LLVM dialect."""
    pm.add(annotation.annotation_lowering(), hivm.memref_alloc_to_alloca())
    pm.nest(func.FuncOp).add(hivm.insert_init_and_finish_for_debug())
    pm.add(
        hivm.mark_disable_load(),
        conversion.convert_hivm_to_std(
            is_ops_aligned=config.enable_hivm_auto_storage_align,
            mark_libcall_noinline=(
                config.enable_lib_call_no_inline
                and not (config.enable_sanitizer or config.enable_debug_info)
            ),
        ),
        conversion.convert_hivmave_to_std(),
    )
    pm.add(
        conversion.fix_call_unknown_loc(
            assume_debug_info=(
                config.enable_sanitizer
                or config.enable_debug_info
                or config.enable_debug_variables
            )
        )
    )
    pm.add(
        builtin.expand_strided_metadata(),
        conversion.convert_hivmave_to_ave_intrin(),
        conversion.convert_ascend_dpx_to_hivmregbaseintrins(),
        triton.decompose_frem(),
        builtin.convert_scf_to_cf(),
        builtin.lower_affine(),
        builtin.arith_expand(),
        conversion.convert_hivm_to_llvm(use_bare_ptr_memref_call_conv=True),
        conversion.convert_memref_ext_to_llvm(),
        builtin.lower_affine(),
        builtin.convert_index_to_llvm(),
        builtin.convert_arith_to_llvm(),
        builtin.reconcile_unrealized_casts(),
        conversion.triton_globalkernelargs_to_llvm(),
        conversion.append_use_print_debug_data(),
    )


def add_tla_passes(pm: PassManager, config: TLAConfig) -> None:
    """Append the four TLA pipeline stages in driver order."""
    add_prepare_passes(pm, config)
    add_ave_prepare_passes(pm, config)
    add_memory_and_sync_passes(pm, config)
    add_lower_to_llvm_passes(pm, config)


def run(
    module: Module, config: Optional[TLAConfig] = None, options: Sequence[str] = ()
) -> Module:
    """Lower the TLA module to the LLVM dialect in place and return it."""
    if config is None:
        config = TLAConfig.from_options(options)
    # Handwritten synchronization owns only its corresponding automatic solver.
    intra = cross = False

    def inspect(operation):
        nonlocal intra, cross
        if "tla.implicit_sync" not in operation.attributes:
            intra |= operation.name in (
                hivm_ir.SetFlagOp.OPERATION_NAME, hivm_ir.WaitFlagOp.OPERATION_NAME,
                hivm_ir.PipeBarrierOp.OPERATION_NAME, hivm_ir.GetBufOp.OPERATION_NAME,
                hivm_ir.RlsBufOp.OPERATION_NAME,
            )
            cross |= operation.name in (
                hivm_ir.SyncBlockOp.OPERATION_NAME, hivm_ir.SyncBlockSetOp.OPERATION_NAME,
                hivm_ir.SyncBlockWaitOp.OPERATION_NAME, hivm_ir.SyncIntraBlockSetOp.OPERATION_NAME,
                hivm_ir.SyncIntraBlockWaitOp.OPERATION_NAME,
                hivm_ir.PBarrierArriveOp.OPERATION_NAME, hivm_ir.PBarrierWaitOp.OPERATION_NAME,
                hivm_ir.PBarrierTryWaitOp.OPERATION_NAME,
            )
        return WalkResult.ADVANCE

    module.operation.walk(inspect)
    attrs = module.operation.attributes
    stage = attrs["tla.pipeline"] if "tla.pipeline" in attrs else None
    if stage is not None and (intra or cross):
        raise ValueError("tla.pipeline owns synchronization; remove handwritten synchronization")
    config = replace(
        config,
        enable_tla_cv_pipelining=(
            config.enable_tla_cv_pipelining
            or (stage is not None and bool(IntegerAttr(stage).value))
        ),
        disable_hivm_auto_inject_sync=config.disable_hivm_auto_inject_sync or intra,
        disable_auto_inject_block_sync=config.disable_auto_inject_block_sync or cross,
    )
    pm = PassManager("builtin.module", context=module.context)
    add_tla_passes(pm, config)
    pm.run(module.operation)
    return module
