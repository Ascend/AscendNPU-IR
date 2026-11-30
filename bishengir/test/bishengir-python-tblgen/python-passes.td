// RUN: bishengir-python-tblgen -gen-python-passes -pass-name-prefix=test- %s \
// RUN:   -I %p/../../include/ -I %p/../../../third-party/llvm-project/mlir/include \
// RUN:   -I %p/../../../third-party/llvm-project/llvm/include -o %t.py
// RUN: FileCheck %s < %t.py
// RUN: python3 -m py_compile %t.py

// RUN: bishengir-python-tblgen -gen-python-passes -pass-name-prefix=test- \
// RUN:   -pass-filter=test-plain %s \
// RUN:   -I %p/../../include/ -I %p/../../../third-party/llvm-project/mlir/include \
// RUN:   -I %p/../../../third-party/llvm-project/llvm/include | FileCheck %s --check-prefix=FILTER

// A filter that names no pass must fail at generation time.
// RUN: not bishengir-python-tblgen -gen-python-passes -pass-filter=no-such-pass %s \
// RUN:   -I %p/../../include/ -I %p/../../../third-party/llvm-project/mlir/include \
// RUN:   -I %p/../../../third-party/llvm-project/llvm/include 2>&1 \
// RUN:   | FileCheck %s --check-prefix=UNKNOWN-FILTER

include "mlir/Pass/PassBase.td"

def Plain : Pass<"test-plain", "ModuleOp"> {
  let summary = "A pass without options.";
}

def Rich : Pass<"test-rich"> {
  let summary = "A pass exercising every option kind.";
  let options = [
    Option<"flag", "flag", "bool", /*default=*/"false", "A boolean flag">,
    Option<"count", "count", "int", /*default=*/"-1", "An integer option">,
    Option<"name", "name", "std::string", /*default=*/"\"\"",
           "A string option">,
    ListOption<"values", "values", "int64_t", "A list option">,
    Option<"target", "target", "::test::Target", "::test::Target::Unknown",
           "A plain enum option with a hand-written table",
           [{::llvm::cl::values(
              clEnumValN(::test::Target::Foo, "foo", "foo"))}]>
  ];
}

// CHECK: from typing import Optional, Sequence
// CHECK: def add_plain(
// CHECK-NEXT:     pm: OpPassManagerLike,
// CHECK-NEXT: ) -> None:
// CHECK:     """A pass without options.
// CHECK:     Pass: ``test-plain``.
// CHECK:     _add_pass(pm, "test-plain")
// CHECK: def add_rich(
// CHECK-NEXT:     pm: OpPassManagerLike,
// CHECK-NEXT:     *,
// CHECK-NEXT:     flag: Optional[bool] = None,
// CHECK-NEXT:     count: Optional[int] = None,
// CHECK-NEXT:     name: Optional[str] = None,
// CHECK-NEXT:     values: Optional[Sequence[int]] = None,
// CHECK-NEXT:     target: Optional[str] = None,
// CHECK-NEXT: ) -> None:
// CHECK:     """A pass exercising every option kind.
// CHECK:     Pass: ``test-rich``.
// CHECK:     _add_pass(pm, "test-rich", {
// CHECK-NEXT:         "flag": flag,
// CHECK-NEXT:         "count": count,
// CHECK-NEXT:         "name": name,
// CHECK-NEXT:         "values": values,
// CHECK-NEXT:         "target": target,

// FILTER: def add_plain(
// FILTER-NOT: def add_rich(

// UNKNOWN-FILTER: unknown pass in -pass-filter: 'no-such-pass'
