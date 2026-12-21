// RUN: bishengir-opt %s -split-input-file -verify-diagnostics

#ub = #hivm.address_space<ub>
func.func @partial_block(%s: memref<48xf32, #ub>, %i: memref<48xi32, #ub>, %d: memref<96xf32, #ub>) {
  // expected-error @+1 {{requires score count divisible by 32}}
  hivm.hir.vbs32 %s, %i into %d : memref<48xf32, #ub>, memref<48xi32, #ub>, memref<96xf32, #ub>
  return
}
// -----
#ub = #hivm.address_space<ub>
!matrix = memref<1x32xf32, #ub>
func.func @bad_rank(%s: !matrix, %i: memref<32xi32, #ub>, %d: memref<64xf32, #ub>) {
  // expected-error @+1 {{requires static rank-1}}
  hivm.hir.vbs32 %s, %i into %d : !matrix, memref<32xi32, #ub>, memref<64xf32, #ub>
  return
}
// -----
#ub = #hivm.address_space<ub>
!scores = memref<32xf16, strided<[1], offset: 8>, #ub>
func.func @unaligned_half(%s: !scores, %i: memref<32xi32, #ub>, %d: memref<128xf16, #ub>) {
  // expected-error @+1 {{static 32-byte-aligned offsets}}
  hivm.hir.vbs32 %s, %i into %d : !scores, memref<32xi32, #ub>, memref<128xf16, #ub>
  return
}
// -----
#ub = #hivm.address_space<ub>
func.func @integer_output(%s: memref<32xf32, #ub>, %i: memref<32xi32, #ub>, %d: memref<64xi32, #ub>) {
  // expected-error @+1 {{matching pair output}}
  hivm.hir.vbs32 %s, %i into %d : memref<32xf32, #ub>, memref<32xi32, #ub>, memref<64xi32, #ub>
  return
}
// -----
#ub = #hivm.address_space<ub>
func.func @half_result_type(%s: memref<32xf16, #ub>, %i: memref<32xi32, #ub>, %d: memref<64xi32, #ub>) {
  // expected-error @+1 {{matching pair output}}
  hivm.hir.vbs32 %s, %i into %d : memref<32xf16, #ub>, memref<32xi32, #ub>, memref<64xi32, #ub>
  return
}
// -----
#ub = #hivm.address_space<ub>
!base = memref<96xf32, #ub>
!scores = memref<32xf32, strided<[1]>, #ub>
!ids = memref<32xi32, #ub>
!pairs = memref<64xf32, strided<[1], offset: 32>, #ub>
!overlap = memref<64xf32, strided<[1], offset: 24>, #ub>
func.func @vbs32_subviews(%b: !base, %i: !ids) {
  %s = memref.subview %b[0] [32] [1] : !base to !scores
  %d = memref.subview %b[32] [64] [1] : !base to !pairs
  hivm.hir.vbs32 %s, %i into %d : !scores, !ids, !pairs
  %a = memref.subview %b[24] [64] [1] : !base to !overlap
  // expected-error @+1 {{requires non-overlapping UB buffers for operands #0 and #2}}
  hivm.hir.vbs32 %s, %i into %a : !scores, !ids, !overlap
  return
}
// -----
!buf = memref<128xi32, #hivm.address_space<ub>>
func.func @integer_pairs(%s: !buf, %d: !buf) {
  // expected-error @+1 {{requires f16 or f32 pair storage}}
  hivm.hir.mergesort %s into %d run_size = 32 : !buf, !buf
  return
}
// -----
!buf = memref<128xf32, #hivm.address_space<ub>>
func.func @zero_run(%s: !buf, %d: !buf) {
  // expected-error @+1 {{invalid merge size or run_size}}
  hivm.hir.mergesort %s into %d run_size = 0 : !buf, !buf
  return
}
// -----
!buf = memref<16384xf32, #hivm.address_space<ub>>
func.func @too_long_run(%s: !buf, %d: !buf) {
  // expected-error @+1 {{invalid merge size or run_size}}
  hivm.hir.mergesort %s into %d run_size = 4096 : !buf, !buf
  return
}
// -----
!buf = memref<384xf32, #hivm.address_space<ub>>
func.func @six_runs(%s: !buf, %d: !buf) {
  // expected-error @+1 {{requires two or three runs or a multiple of four runs}}
  hivm.hir.mergesort %s into %d run_size = 32 : !buf, !buf
  return
}
// -----
!buf = memref<258xf16, #hivm.address_space<ub>>
func.func @incomplete_pair(%s: !buf, %d: !buf) {
  // expected-error @+1 {{invalid merge size or run_size}}
  hivm.hir.mergesort %s into %d run_size = 32 : !buf, !buf
  return
}
// -----
#ub = #hivm.address_space<ub>
!src = memref<4xf32, strided<[1], offset: 1>, #ub>
func.func @unaligned_merge(%s: !src, %d: memref<4xf32, #ub>) {
  // expected-error @+1 {{8-byte input and 32-byte output alignment}}
  hivm.hir.mergesort %s into %d run_size = 1 : !src, memref<4xf32, #ub>
  return
}
// -----
#ub = #hivm.address_space<ub>
!base = memref<40xf32, #ub>
!src = memref<16xf32, strided<[1]>, #ub>
!overlap = memref<16xf32, strided<[1], offset: 8>, #ub>
!adjacent = memref<24xf32, strided<[1], offset: 16>, #ub>
func.func @merge_subviews(%b: !base) {
  %s = memref.subview %b[0] [16] [1] : !base to !src
  %d = memref.subview %b[16] [24] [1] : !base to !adjacent
  hivm.hir.mergesort %s into %d run_size = 4 : !src, !adjacent
  %alias = memref.subview %b[8] [16] [1] : !base to !overlap
  // expected-error @+1 {{requires non-overlapping UB buffers for operands #0 and #1}}
  hivm.hir.mergesort %s into %alias run_size = 4 : !src, !overlap
  return
}
// -----
#ub = #hivm.address_space<ub>
!base = memref<96xi8, #ub>
!buf = memref<32xf16, #ub>
func.func @merge_byte_views(%b: !base) {
  %c0 = arith.constant 0 : index
  %c32 = arith.constant 32 : index
  %s = memref.view %b[%c32][] : !base to !buf
  %d = memref.view %b[%c0][] : !base to !buf
  // expected-error @+1 {{requires non-overlapping UB buffers for operands #0 and #1}}
  hivm.hir.mergesort %s into %d run_size = 4 : !buf, !buf
  return
}
// -----
#ub = #hivm.address_space<ub>
!buf = memref<16448xi32, #ub>
func.func @too_many_blocks(%s: memref<8224xf32, #ub>, %i: !buf, %d: memref<16448xf32, #ub>, %w: !buf) {
  // expected-error @+1 {{requires a multiple of 32 scores}}
  hivm.hir.vsort_pairs ins(%s, %i : memref<8224xf32, #ub>, !buf) outs(%d : memref<16448xf32, #ub>) scratch(%w : !buf)
  return
}
// -----
#ub = #hivm.address_space<ub>
!buf = memref<64xi32, #ub>
func.func @short_scratch(%s: memref<64xf16, #ub>, %i: !buf, %d: memref<256xf16, #ub>, %w: !buf) {
  // expected-error @+1 {{matching pair output and i32 scratch}}
  hivm.hir.vsort_pairs ins(%s, %i : memref<64xf16, #ub>, !buf)
      outs(%d : memref<256xf16, #ub>) scratch(%w : !buf)
  return
}
// -----
#ub = #hivm.address_space<ub>
!base = memref<1024xi8, #ub>
!pairs = memref<256xf16, #ub>
!scratch = memref<128xi32, #ub>
func.func @sort_pairs_byte_views(%b: !base, %s: memref<64xf16, #ub>, %i: memref<64xi32, #ub>) {
  %c0 = arith.constant 0 : index
  %c480 = arith.constant 480 : index
  %c512 = arith.constant 512 : index
  %d = memref.view %b[%c0][] : !base to !pairs
  %w = memref.view %b[%c512][] : !base to !scratch
  hivm.hir.vsort_pairs ins(%s, %i : memref<64xf16, #ub>, memref<64xi32, #ub>) outs(%d : !pairs) scratch(%w : !scratch)
  %a = memref.view %b[%c480][] : !base to !scratch
  // expected-error @+1 {{requires non-overlapping UB buffers for operands #2 and #3}}
  hivm.hir.vsort_pairs ins(%s, %i : memref<64xf16, #ub>, memref<64xi32, #ub>) outs(%d : !pairs) scratch(%a : !scratch)
  return
}
// -----
#ub = #hivm.address_space<ub>
!buf = memref<128xi32, #ub>
func.func @scratch_alias(%s: memref<64xf32, #ub>, %i: !buf, %d: memref<128xf32, #ub>) {
  // expected-error @+1 {{requires non-overlapping UB buffers for operands #1 and #3}}
  hivm.hir.vsort_pairs ins(%s, %i : memref<64xf32, #ub>, !buf) outs(%d : memref<128xf32, #ub>) scratch(%i : !buf)
  return
}
// -----
#ub = #hivm.address_space<ub>
!buf = memref<128xi32, #ub>
func.func @in_vf(%s: memref<64xf32, #ub>, %i: !buf, %d: memref<128xf32, #ub>, %w: !buf)
    attributes {hivm.vector_function} {
  // expected-error @+1 {{must execute outside a register vector function}}
  hivm.hir.vsort_pairs ins(%s, %i : memref<64xf32, #ub>, !buf) outs(%d : memref<128xf32, #ub>) scratch(%w : !buf)
  return
}
