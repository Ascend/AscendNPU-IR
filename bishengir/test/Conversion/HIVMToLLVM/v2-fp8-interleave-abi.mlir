// REQUIRES: hivmc, enable-lir-compile
// RUN: split-file %s %t
// RUN: hivmc %t/input.mlir --target=Ascend960DT_968B7 --enable-hivm-compile=false --link-aicore-bitcode=%t/support.ll --save-temps=%t -o %t/kernel
// RUN: FileCheck %s --check-prefix=A6 --implicit-check-not=v256float8e4m3 --implicit-check-not=v256float8e5m2 --implicit-check-not=@llvm.hivm.vintlvv2.v256f8e4m3. --input-file=%t/kernel.ll
// RUN: sed '/^  llvm.func @llvm.hivm.vintlvv2.v256f8e4m3(/s/i32) ->/i64) ->/' %t/input.mlir > %t/conflict.mlir
// RUN: not hivmc %t/conflict.mlir --target=Ascend960DT_968B7 --enable-hivm-compile=false --link-aicore-bitcode=%t/support.ll -o %t/conflict 2>&1 | FileCheck %s --check-prefix=CONFLICT

// CONFLICT: incompatible declaration of CANN intrinsic llvm.hivm.vintlvv2.v256f8e4m3

//--- support.ll
source_filename = "support"

//--- input.mlir
module attributes {hacc.target = #hacc.target<"Ascend960DT_968B7">, hivm.module_core_type = #hivm.module_core_type<AIV>} {
  // A declaration from linked MLIR may already have the CANN FP8 spelling.
  llvm.func @llvm.hivm.vintlvv2.v256f8e4m3(vector<256xf8E4M3FN>, vector<256xf8E4M3FN>, i32) -> vector<256xf8E4M3FN>

  llvm.func @shuffle_fp8(%src: !llvm.ptr<6>, %dst: !llvm.ptr<6>) attributes {hacc.function_kind = #hacc.function_kind<DEVICE>, hivm_regbaseintrins.target = #hivm_regbaseintrins.target<"dav-920r1">, hivm.func_core_type = #hivm.func_core_type<AIV>, hivm.vector_function} {
    %lo = llvm.mlir.constant(0 : i32) : i32
    %hi = llvm.mlir.constant(1 : i32) : i32
    %dist = llvm.mlir.constant(3 : i32) : i32
    %a = "hivm_regbaseintrins.intr.hivm.vldsx1.v256f8e4m3"(%src, %lo, %lo, %lo) : (!llvm.ptr<6>, i32, i32, i32) -> vector<256xf8E4M3FN>
    // A6: call <256 x float8e4m3> @llvm.hivm.vintlvv2.v256f8e4m3({{.*}}i32 0)
    %b = "hivm_regbaseintrins.intr.hivm.vintlvv2"(%a, %a, %lo) : (vector<256xf8E4M3FN>, vector<256xf8E4M3FN>, i32) -> vector<256xf8E4M3FN>
    // A6: call <256 x float8e4m3> @llvm.hivm.vdintlvv2.v256f8e4m3({{.*}}i32 1)
    %c = "hivm_regbaseintrins.intr.hivm.vdintlvv2"(%b, %b, %hi) : (vector<256xf8E4M3FN>, vector<256xf8E4M3FN>, i32) -> vector<256xf8E4M3FN>
    // A6: call <256 x float8e4m3> @llvm.hivm.vdintlvv2.v256f8e4m3({{.*}}i32 0)
    // A6: call <256 x float8e4m3> @llvm.hivm.vdintlvv2.v256f8e4m3({{.*}}i32 1)
    %pair = "hivm_regbaseintrins.intr.hivm.vdintlv"(%c, %c) : (vector<256xf8E4M3FN>, vector<256xf8E4M3FN>) -> !llvm.struct<(vector<256xf8E4M3FN>, vector<256xf8E4M3FN>)>
    %d = llvm.extractvalue %pair[1] : !llvm.struct<(vector<256xf8E4M3FN>, vector<256xf8E4M3FN>)>
    %e5 = llvm.bitcast %d : vector<256xf8E4M3FN> to vector<256xf8E5M2>
    // A6: call <256 x float8e5m2> @llvm.hivm.vintlvv2.v256f8e5m2({{.*}}i32 0)
    %e5i = "hivm_regbaseintrins.intr.hivm.vintlvv2"(%e5, %e5, %lo) : (vector<256xf8E5M2>, vector<256xf8E5M2>, i32) -> vector<256xf8E5M2>
    // A6: call <256 x float8e5m2> @llvm.hivm.vdintlvv2.v256f8e5m2({{.*}}i32 1)
    %e5d = "hivm_regbaseintrins.intr.hivm.vdintlvv2"(%e5i, %e5i, %hi) : (vector<256xf8E5M2>, vector<256xf8E5M2>, i32) -> vector<256xf8E5M2>
    %out = llvm.bitcast %e5d : vector<256xf8E5M2> to vector<256xf8E4M3FN>
    %mask = "hivm_regbaseintrins.intr.hivm.pge.b8"(%lo, %lo) {mask_bit_width = 8 : i32} : (i32, i32) -> vector<256xi1>
    "hivm_regbaseintrins.intr.hivm.vstsx1.v256f8e4m3"(%out, %dst, %lo, %dist, %lo, %mask) : (vector<256xf8E4M3FN>, !llvm.ptr<6>, i32, i32, i32, vector<256xi1>) -> ()
    llvm.return
  }

  llvm.func @kernel(%in: i64, %out: i64) attributes {hacc.entry, hacc.function_kind = #hacc.function_kind<DEVICE>, hivm_regbaseintrins.target = #hivm_regbaseintrins.target<"dav-920r1">, hivm.func_core_type = #hivm.func_core_type<AIV>} {
    %src = llvm.inttoptr %in : i64 to !llvm.ptr<6>
    %dst = llvm.inttoptr %out : i64 to !llvm.ptr<6>
    llvm.call @shuffle_fp8(%src, %dst) {hivm.vector_function} : (!llvm.ptr<6>, !llvm.ptr<6>) -> ()
    llvm.return
  }
}

// A6: ; Function Attrs: nounwind readnone
// A6-NEXT: declare <256 x float8e4m3> @llvm.hivm.vintlvv2.v256f8e4m3(
// A6: declare <256 x float8e4m3> @llvm.hivm.vdintlvv2.v256f8e4m3(
// A6: declare <256 x float8e5m2> @llvm.hivm.vintlvv2.v256f8e5m2(
// A6: declare <256 x float8e5m2> @llvm.hivm.vdintlvv2.v256f8e5m2(
