// RUN: bishengir-python-tblgen -gen-python-attrs -bind-dialect=test %s \
// RUN:   -I %p/../../../third-party/llvm-project/mlir/include -o %t.py
// RUN: FileCheck %s < %t.py --implicit-check-not=ForeignAttr \
// RUN:   --implicit-check-not=PairAttr --implicit-check-not=PlainAttr
// RUN: python3 -m py_compile %t.py

include "mlir/IR/EnumAttr.td"

def Test : Dialect { let name = "test"; }
def Other : Dialect { let name = "other"; }

def Mode : I32EnumAttr<"Mode", "", [I32EnumAttrCase<"On", 0, "on">]> {
  let cppNamespace = "::mlir::test";
}

def GlobalMode : I32EnumAttr<"GlobalMode", "", [I32EnumAttrCase<"On", 0, "on">]>;

def ACompact : EnumAttr<Test, Mode, "compact"> {
  let cppClassName = "CompactAttr";
}
def BQualified : EnumAttr<Test, Mode, "qualified"> {
  let cppClassName = "QualifiedAttr";
  let assemblyFormat = "`<` $value `>`";
}

def Wrapped : AttrDef<Test, "Wrapped"> {
  let mnemonic = "wrapped";
  let parameters = (ins EnumParameter<Mode>:$mode);
  let assemblyFormat = "`<` params `>`";
}

def Named : AttrDef<Test, "Named"> {
  let mnemonic = "named";
  let parameters = (ins EnumParameter<GlobalMode>:$mode);
  let assemblyFormat = "`<` $mode `>`";
}

def Foreign : AttrDef<Other, "Foreign"> {
  let mnemonic = "foreign";
  let parameters = (ins EnumParameter<Mode>:$mode);
  let assemblyFormat = "`<` params `>`";
}

def Pair : AttrDef<Test, "Pair"> {
  let mnemonic = "pair";
  let parameters = (ins EnumParameter<Mode>:$mode, "int":$count);
  let assemblyFormat = "`<` params `>`";
}

def Plain : AttrDef<Test, "Plain"> {
  let mnemonic = "plain";
  let parameters = (ins "int":$count);
  let assemblyFormat = "`<` params `>`";
}

// CHECK-LABEL: class CompactAttr:
// CHECK: _Attribute.parse(f'#test<compact {value}>', context=context)
// CHECK-LABEL: class QualifiedAttr:
// CHECK: _Attribute.parse(f'#test.qualified<{value}>', context=context)
// CHECK-LABEL: class NamedAttr:
// CHECK: def get(value: _enums.GlobalMode, context=None):
// CHECK: _Attribute.parse(f'#test.named<{value}>', context=context)
// CHECK: @_register_builder('Named')
// CHECK-LABEL: class WrappedAttr:
// CHECK: def get(value: _enums.Mode, context=None):
// CHECK: if not isinstance(value, _enums.Mode):
// CHECK-NEXT: raise TypeError
// CHECK-NEXT: return _Attribute.parse(f'#test.wrapped<{value}>', context=context)
// CHECK: @_register_builder('Wrapped')
// CHECK: def _build_WrappedAttr(value, context):
// CHECK: if isinstance(value, _Attribute):
// CHECK-NEXT: return value
// CHECK-NEXT: return WrappedAttr.get(value, context=context)
