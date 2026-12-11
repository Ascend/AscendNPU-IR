// RUN: bishengir-opt %s --hacc-append-device-spec=target=Ascend960DT_968B7 \
// RUN:   --hivm-vectorize=phase=backend --verify-diagnostics

// A sub-VL strided store whose lane span does not fit the scatter index type
// must be diagnosed instead of silently narrowing the offsets.

module attributes {hacc.target = #hacc.target<"Ascend960DT_968B7">} {
  func.func @halfword_span(
      %dst: memref<?xf16, strided<[9363], offset: ?>, #hivm.address_space<ub>>,
      %value: vector<8xf16>, %base: index)
      attributes {hivm.vector_function} {
    // expected-error @+1 {{strided UB store element offset exceeds the unsigned 16-bit scatter index}}
    vector.transfer_write %value, %dst[%base] {in_bounds = [true]}
        : vector<8xf16>, memref<?xf16, strided<[9363], offset: ?>, #hivm.address_space<ub>>
    return
  }
}
