// RUN: bishengir-opt %s -hivm-mark-multi-buffer="enable-auto=false enable-preload=true" -verify-each | FileCheck %s
// RUN: bishengir-opt %s -hivm-mark-multi-buffer="enable-auto=false enable-preload=false" -verify-each | FileCheck %s --check-prefix=DISABLED
// DISABLED-NOT: hivm.multi_buffer

!buf = memref<1xf32, #hivm.address_space<ub>>
!tile = memref<1x1xf32, #hivm.address_space<ub>>
!view = memref<?xf32, #hivm.address_space<ub>>
func.func private @produce(!buf, !tile)
func.func private @consume(!buf, !view)

// Stage 1 copies the mask, ending its lifetime after three slots.
// Only the last of the two score aliases reaches stage 0, requiring four slots.
// CHECK-LABEL: func.func @forwarded_score
// CHECK: %[[MASK:.*]] = memref.alloc
// CHECK-NEXT: annotation.mark %[[MASK]] {hivm.multi_buffer = 3 : i32, hivm.preload_local_buffer}
// CHECK: %[[SCORE:.*]] = memref.alloc
// CHECK-NEXT: annotation.mark %[[SCORE]] {hivm.multi_buffer = 4 : i32, hivm.preload_local_buffer}
// CHECK: %[[COPY:.*]] = memref.alloc
// CHECK-NEXT: annotation.mark %[[COPY]] {hivm.multi_buffer = 2 : i32, hivm.preload_local_buffer}
func.func @forwarded_score(%len: index) {
  %pair:2 = scope.scope : () -> (!buf, !tile) {
    %mask = memref.alloc() : !buf
    %score = memref.alloc() : !buf
    %tile = memref.expand_shape %score [[0, 1]] output_shape [1, 1] : !buf into !tile
    func.call @produce(%mask, %tile) : (!buf, !tile) -> ()
    scope.return %mask, %tile : !buf, !tile
  } {hivm.preload_num = 3 : i32, no_inline}
  %result:3 = scope.scope : () -> (!view, !view, !view) {
    %score = memref.collapse_shape %pair#1 [[0, 1]] : !tile into !buf
    %src = memref.subview %pair#0[0] [%len] [1] : !buf to !view
    %dst = memref.subview %score[0] [%len] [1] : !buf to !view
    hivm.hir.copy ins(%src : !view) outs(%dst : !view)
    %views:2 = scope.scope : () -> (!view, !view) {
      %mask_view = memref.cast %pair#0 : !buf to !view
      %score_view = memref.cast %score : !buf to !view
      scope.return %mask_view, %score_view : !view, !view
    } {no_inline}
    scope.return %views#0, %views#1, %views#1 : !view, !view, !view
  } {hivm.preload_num = 2 : i32, no_inline}
  %copy = scope.scope : () -> !buf {
    %buf = memref.alloc() : !buf
    memref.copy %result#0, %buf : !view to !buf
    scope.return %buf : !buf
  } {hivm.preload_num = 1 : i32, no_inline}
  scope.scope : () -> () {
    func.call @consume(%copy, %result#2) : (!buf, !view) -> ()
    scope.return
  } {hivm.preload_num = 0 : i32, no_inline}
  return
}
