// RUN: bishengir-python-tblgen -gen-python-passes -pass-name-prefix=test- %s \
// RUN:   -I %p/../../include/ -I %p/../../../third-party/llvm-project/mlir/include \
// RUN:   -I %p/../../../third-party/llvm-project/llvm/include -o %t.py && \
// RUN: FileCheck %s < %t.py && \
// RUN: python3 -m py_compile %t.py

// RUN: bishengir-python-tblgen -gen-python-passes -pass-name-prefix=test- \
// RUN:   -pass-filter=test-plain %s \
// RUN:   -I %p/../../include/ -I %p/../../../third-party/llvm-project/mlir/include \
// RUN:   -I %p/../../../third-party/llvm-project/llvm/include | FileCheck %s --check-prefix=FILTER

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

def ZKeyword : Pass<"test-pass"> {
  let options = [
    Option<"enable", "in", "bool", "false", "An option with a Python keyword">
  ];
}

// CHECK: from typing import Optional, Sequence
// CHECK-NEXT: from ._core import _format_pass
// CHECK: def plain() -> str:
// CHECK:     """A pass without options.
// CHECK:     Pass: ``test-plain``.
// CHECK:     return "test-plain"
// CHECK: def rich(
// CHECK-NEXT:     *,
// CHECK-NEXT:     flag: Optional[bool] = None,
// CHECK-NEXT:     count: Optional[int] = None,
// CHECK-NEXT:     name: Optional[str] = None,
// CHECK-NEXT:     values: Optional[Sequence[int]] = None,
// CHECK-NEXT:     target: Optional[str] = None,
// CHECK-NEXT: ) -> str:
// CHECK:     """A pass exercising every option kind.
// CHECK:     Pass: ``test-rich``.
// CHECK:     return _format_pass("test-rich", {
// CHECK-NEXT:         "flag": flag,
// CHECK-NEXT:         "count": count,
// CHECK-NEXT:         "name": name,
// CHECK-NEXT:         "values": values,
// CHECK-NEXT:         "target": target,
// CHECK: def pass_(
// CHECK-NEXT:     *,
// CHECK-NEXT:     in_: Optional[bool] = None,
// CHECK-NEXT: ) -> str:
// CHECK:     return _format_pass("test-pass", {
// CHECK-NEXT:         "in": in_,

// FILTER-NOT: from typing import
// FILTER-NOT: from ._core import
// FILTER: def plain() -> str:
// FILTER:     return "test-plain"
// FILTER-NOT: def rich(
