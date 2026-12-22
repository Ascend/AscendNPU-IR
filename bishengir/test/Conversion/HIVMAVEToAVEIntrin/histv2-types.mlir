// RUN: bishengir-opt %s -split-input-file -verify-diagnostics

func.func @dhistv2_acc_unsigned(%acc: vector<128xui16>, %src: vector<256xi8>, %mask: vector<256xi1>) -> vector<128xui16> {
  // expected-error @+1 {{operand #0 must be fixed vector<128xi16>}}
  %0 = "ave.hir.dhistv2"(%acc, %src, %mask) {bin = 1 : i32} : (vector<128xui16>, vector<256xi8>, vector<256xi1>) -> vector<128xui16>
  return %0 : vector<128xui16>
}

// -----

func.func @chistv2_src_128_lanes(%acc: vector<128xi16>, %src: vector<128xi8>, %mask: vector<256xi1>) -> vector<128xi16> {
  // expected-error @+1 {{operand #1 must be fixed vector<256xi8>}}
  %0 = "ave.hir.chistv2"(%acc, %src, %mask) {bin = 0 : i32} : (vector<128xi16>, vector<128xi8>, vector<256xi1>) -> vector<128xi16>
  return %0 : vector<128xi16>
}

// -----

func.func @dhistv2_mask_rank2(%acc: vector<128xi16>, %src: vector<256xi8>, %mask: vector<1x256xi1>) -> vector<128xi16> {
  // expected-error @+1 {{operand #2 must be fixed vector<256xi1>}}
  %0 = "ave.hir.dhistv2"(%acc, %src, %mask) {bin = 0 : i32} : (vector<128xi16>, vector<256xi8>, vector<1x256xi1>) -> vector<128xi16>
  return %0 : vector<128xi16>
}

// -----

func.func @chistv2_src_scalable(%acc: vector<128xi16>, %src: vector<[256]xi8>, %mask: vector<256xi1>) -> vector<128xi16> {
  // expected-error @+1 {{operand #1 must be fixed vector<256xi8>}}
  %0 = "ave.hir.chistv2"(%acc, %src, %mask) {bin = 0 : i32} : (vector<128xi16>, vector<[256]xi8>, vector<256xi1>) -> vector<128xi16>
  return %0 : vector<128xi16>
}

// -----

func.func @dhistv2_bin_too_large(%acc: vector<128xi16>, %src: vector<256xi8>, %mask: vector<256xi1>) -> vector<128xi16> {
  // expected-error @+1 {{attribute 'bin' failed to satisfy constraint}}
  %0 = "ave.hir.dhistv2"(%acc, %src, %mask) {bin = 2 : i32} : (vector<128xi16>, vector<256xi8>, vector<256xi1>) -> vector<128xi16>
  return %0 : vector<128xi16>
}

// -----

func.func @chistv2_bin_negative(%acc: vector<128xi16>, %src: vector<256xi8>, %mask: vector<256xi1>) -> vector<128xi16> {
  // expected-error @+1 {{attribute 'bin' failed to satisfy constraint}}
  %0 = "ave.hir.chistv2"(%acc, %src, %mask) {bin = -1 : i32} : (vector<128xi16>, vector<256xi8>, vector<256xi1>) -> vector<128xi16>
  return %0 : vector<128xi16>
}
