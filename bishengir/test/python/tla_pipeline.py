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

# RUN: python3 %s

from bishengir import ir
from bishengir.dialects import func
from bishengir.passes import PassManager, builtin, hacc, hfusion, hivm, hivmave
from bishengir.passmanager import PassManager as MlirPassManager
from bishengir.pipelines import tla

opts = {"enable_tla_mode": True, "plan_memory_strategy": "largest-first"}
assert hivm.mark_tightly_coupled_buffer() == "hivm-mark-tightly-coupled-buffer"
assert 'hivmc-version=""' in hacc.append_device_spec(hivmc_version="")

with ir.Context():
    native = MlirPassManager("builtin.module")
    native.add(hivm.plan_memory(**opts))
    assert "plan-memory-strategy=largest-first" in str(native)

    native.add(hfusion.tensor_results_to_out_params(include_symbols=["left", "right"]))
    assert "include-symbols=left,right" in str(native)
    try:
        hfusion.tensor_results_to_out_params(include_symbols=["left,right"])
    except ValueError as error:
        assert "list elements cannot contain commas" in str(error)
    else:
        raise AssertionError("a comma inside a list element was accepted")

    try:
        MlirPassManager("builtin.module").add("not-a-pass")
    except ValueError:
        pass
    else:
        raise AssertionError("unknown pass was accepted")

    nested = PassManager("builtin.module")
    named = PassManager("builtin.module")
    nested.nest(func.FuncOp).add(builtin.cse())
    named.nest("func.func").add(builtin.cse())
    assert str(nested) == str(named)
    nested.nest(func.FuncOp).add(hivmave.process_membar(), hivmave.normalize_ops())
    with nested.nest(func.FuncOp) as fpm:
        fpm.add(hivm.mark_tightly_coupled_buffer())
    nested_text = str(nested)
    assert "func.func(ave-process-membar),func.func(ave-normalize-ops)" in nested_text
    assert "func.func(hivm-mark-tightly-coupled-buffer" in nested_text

    pm = PassManager("builtin.module")
    tla.add_tla_passes(pm, tla.TLAConfig())
    text = str(pm)
    names = (
        "hacc-append-device-spec", "ave-process-membar", "hivm-plan-memory",
        "hivm-v2-split-kernel", "hivm-graph-sync-solver", "annotation-lowering",
    )
    order = [text.index(name) for name in names]
    assert order == sorted(order)

    config = tla.TLAConfig.from_options([
        "--hivmc-version=old", "-hivmc-version", "", "-custom-aic-number", "-1",
        "-disable-auto-inject-block-sync", "true",
        "--plan-memory-strategy=largest-first",
    ])
    assert config.hivmc_version == "" and config.custom_aic_number == -1
    tuned = PassManager("builtin.module")
    tla.add_prepare_passes(tuned, config)
    tla.add_ave_prepare_passes(tuned, config)
    tla.add_memory_and_sync_passes(tuned, config)
    tuned.add(builtin.cse())
    tla.add_lower_to_llvm_passes(tuned, config)
    assert "hivm-cross-core-gss" not in str(tuned)
    assert "plan-memory-strategy=largest-first" in str(tuned)
    assert ",cse,annotation-lowering" in str(tuned)

    module = ir.Module.parse("""
module attributes {hivm.module_core_type = #hivm.module_core_type<AIV>} {
  func.func @simple() attributes {hivm.func_core_type = #hivm.func_core_type<AIV>} {
    return
  }
}
""")
    assert tla.run(module) is module
    assert module.operation.verify()
    assert module.body.operations[0].operation.name == "llvm.func"
