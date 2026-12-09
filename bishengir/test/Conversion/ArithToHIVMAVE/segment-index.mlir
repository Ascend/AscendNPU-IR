// RUN: bishengir-opt %s --hacc-append-device-spec=target=Ascend960DT_968B7 --convert-arith-to-hivmave | FileCheck %s --check-prefix=NATIVE
// RUN: bishengir-opt %s --hacc-append-device-spec=target=Ascend950PR_9579 --convert-arith-to-hivmave | FileCheck %s --check-prefix=OTHER
// RUN: bishengir-opt %s --hacc-append-device-spec=target=Ascend910_9391 --convert-arith-to-hivmave | FileCheck %s --check-prefix=OTHER
// RUN: bishengir-opt %s --convert-arith-to-hivmave | FileCheck %s --check-prefix=OTHER

// OTHER-LABEL: @power_two_segments_i16(
// OTHER: ave.hir.vdiv {{.*}}{cast = #hivm.cast<cast_unsigned>}
// NATIVE-LABEL: @power_two_segments_i16(
// NATIVE-DAG: %[[S:.*]] = arith.constant 2 : i16
// NATIVE-DAG: %[[U:.*]] = arith.constant false
// NATIVE: ave.hir.vshrs {{.*}}, %[[S]], {{.*}}, %[[U]] : vector<8xi16>
func.func @power_two_segments_i16() -> vector<8xi16> attributes {hivm.vector_function} {
  %c = arith.constant dense<[0, 1, 2, 3, 8, 9, 10, 11]> : vector<8xi16>
  return %c : vector<8xi16>
}

// OTHER-LABEL: @power_two_segments_i32(
// OTHER: ave.hir.vdiv {{.*}}{cast = #hivm.cast<cast_unsigned>}
// NATIVE-LABEL: @power_two_segments_i32(
// NATIVE-DAG: %[[S32:.*]] = arith.constant 2 : i32
// NATIVE-DAG: %[[U32:.*]] = arith.constant false
// NATIVE: ave.hir.vshrs {{.*}}, %[[S32]], {{.*}}, %[[U32]] : vector<8xi32>
func.func @power_two_segments_i32() -> vector<8xi32> attributes {hivm.vector_function} {
  %c = arith.constant dense<[0, 1, 2, 3, 8, 9, 10, 11]> : vector<8xi32>
  return %c : vector<8xi32>
}

// OTHER-LABEL: @three_lane_segments(
// OTHER: ave.hir.vdiv {{.*}}{cast = #hivm.cast<cast_unsigned>}
// NATIVE-LABEL: @three_lane_segments(
// NATIVE: ave.hir.vdiv {{.*}}{cast = #hivm.cast<cast_unsigned>}
func.func @three_lane_segments() -> vector<12xi32> attributes {hivm.vector_function} {
  %c = arith.constant dense<[0, 1, 2, 8, 9, 10, 16, 17, 18, 24, 25, 26]> : vector<12xi32>
  return %c : vector<12xi32>
}

// OTHER-LABEL: @power_two_segments_i64(
// OTHER: ave.hir.vdiv {{.*}}{cast = #hivm.cast<cast_unsigned>}
// NATIVE-LABEL: @power_two_segments_i64(
// NATIVE: ave.hir.vdiv {{.*}}{cast = #hivm.cast<cast_unsigned>}
func.func @power_two_segments_i64() -> vector<8xi64> attributes {hivm.vector_function} {
  %c = arith.constant dense<[0, 1, 2, 3, 8, 9, 10, 11]> : vector<8xi64>
  return %c : vector<8xi64>
}
