// RUN: not bishengir-opt %s -split-input-file -convert-hivmave-to-ave-intrin \
// RUN:   2>&1 | FileCheck %s

/// AVENormalizeOps expands byte multiplication, so none reaches this
/// conversion. The registry slots are unsupported, which on its own would
/// leave the operation behind and defer the failure to a later pass, so the
/// conversion target rejects them here instead.

// CHECK: failed to legalize operation 'ave.hir.vmul' that was explicitly marked illegal
func.func @reject_vmul(%a: vector<256xi8>, %b: vector<256xi8>,
                       %mask: vector<256xi1>) -> vector<256xi8> {
  %res = ave.hir.vmul %a, %b, %mask : vector<256xi8>, vector<256xi1>
  return %res : vector<256xi8>
}

// -----

// CHECK: failed to legalize operation 'ave.hir.vmuls' that was explicitly marked illegal
func.func @reject_vmuls(%a: vector<256xi8>, %scalar: i8,
                        %mask: vector<256xi1>) -> vector<256xi8> {
  %res = ave.hir.vmuls %a, %scalar, %mask : vector<256xi8>, i8,
      vector<256xi1>
  return %res : vector<256xi8>
}

// -----

/// Signed and unsigned byte element types take the same route.

// CHECK: failed to legalize operation 'ave.hir.vmul' that was explicitly marked illegal
func.func @reject_vmul_ui8(%a: vector<256xui8>, %b: vector<256xui8>,
                           %mask: vector<256xi1>) -> vector<256xui8> {
  %res = ave.hir.vmul %a, %b, %mask : vector<256xui8>, vector<256xi1>
  return %res : vector<256xui8>
}
