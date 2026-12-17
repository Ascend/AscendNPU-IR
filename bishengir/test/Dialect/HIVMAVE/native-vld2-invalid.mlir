// RUN: bishengir-opt %s --split-input-file --verify-diagnostics
func.func @one_result(%buf: memref<256xf32, 6>, %offset: index) {
  // expected-error@+1 {{deinterleaving load requires two matching 2048-bit registers}}
  %a = ave.hir.vload <DINTLV_B32> %buf[%offset] : memref<256xf32, 6> into vector<64xf32>
  return
}
// -----
func.func @wrong_width(%buf: memref<256xf32, 6>, %offset: index) {
  // expected-error@+1 {{deinterleaving load requires two matching 2048-bit registers}}
  %a, %b = ave.hir.vload <DINTLV_B16> %buf[%offset] : memref<256xf32, 6> into vector<64xf32>, vector<64xf32>
  return
}
// -----
func.func @short_register(%buf: memref<256xf32, 6>, %offset: index) {
  // expected-error@+1 {{deinterleaving load requires two matching 2048-bit registers}}
  %a, %b = ave.hir.vload <DINTLV_B32> %buf[%offset] : memref<256xf32, 6> into vector<32xf32>, vector<32xf32>
  return
}
// -----
func.func @unexpected_second_result(%buf: memref<128xf32, 6>, %offset: index) {
  // expected-error@+1 {{a second result requires DINTLV_B16 or DINTLV_B32}}
  %a, %b = ave.hir.vload <NORM> %buf[%offset] : memref<128xf32, 6> into vector<64xf32>, vector<64xf32>
  return
}
// -----
func.func @wrong_source_width(%buf: memref<256xi32, 6>, %offset: index) {
  // expected-error@+1 {{deinterleaving load requires a source element width matching the distribution}}
  %a, %b = ave.hir.vload <DINTLV_B16> %buf[%offset] : memref<256xi32, 6> into vector<128xf16>, vector<128xf16>
  return
}
