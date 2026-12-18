// RUN: bishengir-opt --split-input-file --verify-diagnostics %s

func.func @counter_must_be_i32(%buf: memref<?xi8>, %n: index) {
  // expected-error @+1 {{must be 1D memref of 32-bit signless integer values}}
  %bars = hivm.hir.create_pbarriers from %buf, %n
            : from memref<?xi8> to memref<?xi64, strided<[8]>>
  return
}

// -----

func.func @unsupported_stride(%buf: memref<?xi8>, %n: index) {
  // expected-error @+1 {{barrier stride must be 32 or 16 i32 elements}}
  %bars = hivm.hir.create_pbarriers from %buf, %n
            : from memref<?xi8> to memref<?xi32, strided<[1]>>
  return
}

// -----

func.func @threshold_required(%bars: memref<?xi32, strided<[32]>>, %idx: index) {
  // expected-error @+1 {{a threshold is needed}}
  "hivm.hir.pbarrier_wait"(%bars, %idx)
    : (memref<?xi32, strided<[32]>>, index) -> ()
  return
}

// -----

func.func @only_one_threshold(%bars: memref<?xi32, strided<[32]>>, %idx: index,
                              %dyn: i32) {
  // expected-error @+1 {{only one threshold form is supported}}
  "hivm.hir.pbarrier_wait"(%bars, %idx, %dyn) {static_threshold = 16 : i32}
    : (memref<?xi32, strided<[32]>>, index, i32) -> ()
  return
}

// -----

func.func @threshold_must_be_positive(%bars: memref<?xi32, strided<[32]>>,
                                      %idx: index) {
  // expected-error @+1 {{static threshold must be positive}}
  hivm.hir.pbarrier_wait %bars[%idx], threshold = 0 : memref<?xi32, strided<[32]>>
  return
}

// -----

func.func @try_wait_threshold_required(%bars: memref<?xi32, strided<[32]>>,
                                       %idx: index) -> i1 {
  // expected-error @+1 {{a threshold is needed}}
  %ready = "hivm.hir.pbarrier_try_wait"(%bars, %idx)
    : (memref<?xi32, strided<[32]>>, index) -> i1
  return %ready : i1
}

// -----

func.func @dynamic_stride(%bars: memref<?xi32, strided<[?]>>, %idx: index) {
  // expected-error @+1 {{barrier stride must be 32 or 16}}
  hivm.hir.pbarrier_arrive %bars[%idx] : memref<?xi32, strided<[?]>>
  return
}

// -----

func.func @local_counter(%bars: memref<?xi32, strided<[32]>, #hivm.address_space<ub>>, %idx: index) {
  // expected-error @+1 {{barriers must reside in global memory}}
  hivm.hir.pbarrier_wait %bars[%idx], threshold = 1 : memref<?xi32, strided<[32]>, #hivm.address_space<ub>>
  return
}

// -----

func.func @threshold_truncation(%bars: memref<?xi32, strided<[32]>>, %idx: index) -> i1 {
  // expected-error @+1 {{static threshold must be positive and fit in i32}}
  %r = hivm.hir.pbarrier_try_wait %bars[%idx], threshold = 4294967297 : memref<?xi32, strided<[32]>> -> i1
  return %r : i1
}

// -----

func.func @small_buffer(%buf: memref<128xi8>) {
  %two = arith.constant 2 : index
  // expected-error @+1 {{buffer is too small}}
  %bars = hivm.hir.create_pbarriers from %buf, %two : from memref<128xi8> to memref<?xi32, strided<[32]>>
  return
}

// -----

func.func @nonpositive_ssa_threshold(%bars: memref<?xi32, strided<[32]>>, %idx: index) {
  %zero = arith.constant 0 : i32
  // expected-error @+1 {{constant threshold must be positive}}
  hivm.hir.pbarrier_wait %bars[%idx], threshold = %zero : memref<?xi32, strided<[32]>>
  return
}
