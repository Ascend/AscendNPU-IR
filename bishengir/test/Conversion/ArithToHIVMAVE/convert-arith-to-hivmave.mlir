// RUN: bishengir-opt %s -convert-arith-to-hivmave -split-input-file -o %t.mlir
// RUN: cat %t.mlir | FileCheck %s

// CHECK-LABEL: @triton_cast_1d_outlined_vf_0
func.func @triton_cast_1d_outlined_vf_0(%arg0: memref<13xi16, #hivm.address_space<ub>>, %arg1: memref<13xf32, #hivm.address_space<ub>>) attributes {hivm.func_core_type = #hivm.func_core_type<AIV>, hivm.vector_function} {
  %c0 = arith.constant 0 : index
  %c13 = arith.constant 13 : index
  %res, %new_true_shape = ave.hir.plt %c13 {mask_op_idx = 0 : i32} : vector<64xi1>, index
  annotation.mark %res {mask_op_idx = 0 : i32} : vector<64xi1>
  %0 = ave.hir.vload <NORM> %arg0[%c0] : memref<13xi16, #hivm.address_space<ub>> into vector<64xi16>
  annotation.mark %0 {reached_mask_ops_idx = 0 : i32} : vector<64xi16>
  // CHECK: %[[EXT1:.*]] = ave.hir.vextui %{{.*}}, %{{.*}} {part = #ave.vcvt_part_type<part_even>} : vector<64xi16>, vector<64xi32>, vector<64xi1>
  // CHECK: %[[PG:.*]] = ave.hir.pge <ALL> : vector<64xi1>
  %1 = arith.uitofp %0 {enable_saturate = false, round_mode = #hfusion.round_mode<rint>} : vector<64xi16> to vector<64xf32>
  annotation.mark %1 {reached_mask_ops_idx = 0 : i32} : vector<64xf32>
  ave.hir.masked_store <NORM_B32> %arg1[%c0], %res, %1 : memref<13xf32, #hivm.address_space<ub>>, vector<64xi1>, vector<64xf32>
  return
}

// -----

// CHECK-LABEL: @triton_trans_3d_outlined_vf_0
func.func @triton_trans_3d_outlined_vf_0(%arg0: memref<3x2x257xi16, strided<[544, 272, 1]>, #hivm.address_space<ub>>, %arg1: memref<2x3x257xi16, strided<[816, 272, 1]>, #hivm.address_space<ub>>) attributes {hivm.func_core_type = #hivm.func_core_type<AIV>, hivm.vector_function} {
  // CHECK: %[[C0_I16:.*]] = arith.constant 0 : i16
  // CHECK: %[[IDX_VEC:.*]] = ave.hir.vci %[[C0_I16]], <INCREASE> : i16, vector<128xi16>
  %cst = arith.constant dense<"0x00000100020003000400050006000700080009000A000B000C000D000E000F0010001100120013001400150016001700180019001A001B001C001D001E001F0020002100220023002400250026002700280029002A002B002C002D002E002F0030003100320033003400350036003700380039003A003B003C003D003E003F0040004100420043004400450046004700480049004A004B004C004D004E004F0050005100520053005400550056005700580059005A005B005C005D005E005F0060006100620063006400650066006700680069006A006B006C006D006E006F0070007100720073007400750076007700780079007A007B007C007D007E007F00"> : vector<128xi16>
  %c256 = arith.constant 256 : index
  %c1 = arith.constant 1 : index
  %c2 = arith.constant 2 : index
  %c0 = arith.constant 0 : index
  %c3 = arith.constant 3 : index
  %c128 = arith.constant 128 : index
  scf.for %arg2 = %c0 to %c2 step %c1 {
    scf.for %arg3 = %c0 to %c3 step %c1 {
      scf.for %arg4 = %c0 to %c256 step %c128 {
        %subview_1 = memref.subview %arg0[%arg3, %arg2, %arg4] [1, 1, 128] [1, 1, 1] : memref<3x2x257xi16, strided<[544, 272, 1]>, #hivm.address_space<ub>> to memref<1x1x128xi16, strided<[544, 272, 1], offset: ?>, #hivm.address_space<ub>>
        %subview_2 = memref.subview %arg1[%arg2, %arg3, %arg4] [1, 1, 128] [1, 1, 1] : memref<2x3x257xi16, strided<[816, 272, 1]>, #hivm.address_space<ub>> to memref<1x1x128xi16, strided<[816, 272, 1], offset: ?>, #hivm.address_space<ub>>
        %3 = ave.hir.pge <ALL> : vector<128xi1>
        %4 = ave.hir.vgather %subview_1[%c0, %c0, %c0] [%cst], %3 : memref<1x1x128xi16, strided<[544, 272, 1], offset: ?>, #hivm.address_space<ub>>, vector<128xi16>, vector<128xi1> into vector<128xi16>
        %subview_3 = memref.subview %subview_2[0, 0, 0] [1, 1, 128] [1, 1, 1] : memref<1x1x128xi16, strided<[816, 272, 1], offset: ?>, #hivm.address_space<ub>> to memref<128xi16, affine_map<(d0)[s0] -> (d0 + s0)>, #hivm.address_space<ub>>
        %5 = ave.hir.pge <ALL> : vector<128xi1>
        ave.hir.masked_store <NORM_B16> %subview_3[%c0], %5, %4 : memref<128xi16, affine_map<(d0)[s0] -> (d0 + s0)>, #hivm.address_space<ub>>, vector<128xi1>, vector<128xi16>
      }
      %subview = memref.subview %arg0[%arg3, %arg2, 256] [1, 1, 1] [1, 1, 1] : memref<3x2x257xi16, strided<[544, 272, 1]>, #hivm.address_space<ub>> to memref<1x1x1xi16, strided<[544, 272, 1], offset: ?>, #hivm.address_space<ub>>
      %subview_0 = memref.subview %arg1[%arg2, %arg3, 256] [1, 1, 1] [1, 1, 1] : memref<2x3x257xi16, strided<[816, 272, 1]>, #hivm.address_space<ub>> to memref<1x1x1xi16, strided<[816, 272, 1], offset: ?>, #hivm.address_space<ub>>
      %0 = ave.hir.pge <VL1> : vector<128xi1>
      %1 = builtin.unrealized_conversion_cast %0 : vector<128xi1> to vector<1x1x128xi1>
      annotation.mark %1 {mask_op_idx = -1 : i32} : vector<1x1x128xi1>
      %2 = ave.hir.vload <BRC_B16> %subview[%c0, %c0, %c0] : memref<1x1x1xi16, strided<[544, 272, 1], offset: ?>, #hivm.address_space<ub>> into vector<128xi16>
      ave.hir.masked_store <ONEPT_B16> %subview_0[%c0, %c0, %c0], %0, %2 : memref<1x1x1xi16, strided<[816, 272, 1], offset: ?>, #hivm.address_space<ub>>, vector<128xi1>, vector<128xi16>
    }
  }
  return
}


// -----

// CHECK-LABEL: @triton_mod_4d_outlined_vf_0
func.func @triton_mod_4d_outlined_vf_0(%arg0: memref<32xi64, #hivm.address_space<ub>>, %arg1: memref<32xi64, #hivm.address_space<ub>>, %arg2: memref<32xi64, #hivm.address_space<ub>>) attributes {hivm.func_core_type = #hivm.func_core_type<AIV>, hivm.vector_function} {
  // %[[PGE:.*]] = ave.hir.pge <VL32> : vector<64xi1>
  // %[[VMOD_VEC:.*]] = ave.hir.vmod %1, %2, %[[PGE:.*]] : vector<64xi64>, vector<64xi1>
  %c0 = arith.constant 0 : index
  %0 = ave.hir.pge <VL32> {mask_op_idx = 0 : i32} : vector<64xi1>
  annotation.mark %0 {mask_op_idx = 0 : i32} : vector<64xi1>
  %1 = ave.hir.vload <NORM> %arg0[%c0] : memref<32xi64, #hivm.address_space<ub>> into vector<64xi64>
  annotation.mark %1 {reached_mask_ops_idx = 0 : i32} : vector<64xi64>
  %2 = ave.hir.vload <NORM> %arg1[%c0] : memref<32xi64, #hivm.address_space<ub>> into vector<64xi64>
  annotation.mark %2 {reached_mask_ops_idx = 0 : i32} : vector<64xi64>
  %3 = arith.remsi %1, %2 : vector<64xi64>
  annotation.mark %3 {reached_mask_ops_idx = 0 : i32} : vector<64xi64>
  ave.hir.masked_store <NORM_B64> %arg2[%c0], %0, %3 : memref<32xi64, #hivm.address_space<ub>>, vector<64xi1>, vector<64xi64>
  return
}

// -----

// CHECK-LABEL: @triton_indirect_store_1D_contiguous_kernel_outlined_vf_0
func.func @triton_indirect_store_1D_contiguous_kernel_outlined_vf_0(%arg0: memref<5xi8, #hivm.address_space<ub>>) attributes {hivm.func_core_type = #hivm.func_core_type<AIV>, hivm.vector_function} {
  // CHECK: %[[CONSTANT5:.*]] = arith.constant 5 : index
  // CHECK: %[[RES:.*]], %[[NEWSHAPE:.*]] = ave.hir.plt %[[CONSTANT5]] : vector<64xi1>, index
  // CHECK: %[[PGE:.*]] = ave.hir.pge <ALL> : vector<64xi1>
  // CHECK: %[[CONSTANT1:.*]] = arith.constant 1 : i8
  // CHECK: %[[BRC1:.*]] = ave.hir.broadcast %[[CONSTANT1]], %[[PGE]] : i8, vector<64xi1> -> vector<64xi8>
  // CHECK: %[[CONSTANT0:.*]] = arith.constant 0 : i8
  // CHECK: %[[BRC2:.*]] = ave.hir.broadcast %[[CONSTANT0]], %[[PGE]] : i8, vector<64xi1> -> vector<64xi8>
  // CHECK: %[[VSEL:.*]] = ave.hir.vsel %[[RES]], %[[BRC1]], %[[BRC2]] : vector<64xi1>, vector<64xi8>
  %cst = arith.constant dense<[1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]> : vector<64xi8>
  %c0 = arith.constant 0 : index
  %c5 = arith.constant 5 : index
  %res, %new_true_shape = ave.hir.plt %c5 {mask_op_idx = 0 : i32} : vector<64xi1>, index
  annotation.mark %res {mask_op_idx = 0 : i32} : vector<64xi1>
  ave.hir.masked_store <NORM_B8> %arg0[%c0], %res, %cst : memref<5xi8, #hivm.address_space<ub>>, vector<64xi1>, vector<64xi8>
  return
}

// -----

// CHECK-LABEL: @handwrite_case
func.func @handwrite_case(%arg0: memref<15xi8, #hivm.address_space<ub>>) attributes {hivm.func_core_type = #hivm.func_core_type<AIV>, hivm.vector_function} {
  // CHECK: arith.constant 7 : index
  // CHECK: ave.hir.plt
  // CHECK: ave.hir.pge <ALL>
  // CHECK: arith.constant 5 : i32
  // CHECK: ave.hir.broadcast
  // CHECK: arith.constant 6 : i32
  // CHECK: ave.hir.vsel
  %cst = arith.constant dense<[5, 5, 5, 5, 5, 5, 5, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6]> : vector<64xi32>
  %c0 = arith.constant 0 : index
  %c15 = arith.constant 15 : index
  %res, %new_true_shape = ave.hir.plt %c15 {mask_op_idx = 0 : i32} : vector<64xi1>, index
  annotation.mark %res {mask_op_idx = 0 : i32} : vector<64xi1>
  ave.hir.masked_store <NORM_B8> %arg0[%c0], %res, %cst : memref<15xi8, #hivm.address_space<ub>>, vector<64xi1>, vector<64xi32>
  return
}


// -----

// CHECK-LABEL: @triton_ge_1D_outlined_vf_0
// CHECK: ave.hir.vcmp <ULE> {{.*}} {{.*}} {{.*}} : vector<256xi8>, vector<256xi1> -> vector<256xi1>
// CHECK: ave.hir.vcmp <UGE> {{.*}} {{.*}} {{.*}} : vector<256xi8>, vector<256xi1> -> vector<256xi1>
// CHECK: ave.hir.vcmp <UGT> {{.*}} {{.*}} {{.*}} : vector<256xi8>, vector<256xi1> -> vector<256xi1>
// CHECK: ave.hir.vcmp <ULT> {{.*}} {{.*}} {{.*}} : vector<256xi8>, vector<256xi1> -> vector<256xi1>
func.func @triton_ge_1D_outlined_vf_0(%arg0: memref<5xi8>, %arg1: memref<5xi8>) -> (vector<256xi1>, vector<256xi1>, vector<256xi1>, vector<256xi1>) {
  %c0 = arith.constant 0 : index
  %0 = ave.hir.vload <NORM> %arg0[%c0] : memref<5xi8> into vector<256xi8>
  annotation.mark %0 {reached_mask_ops_idx = 0 : i32} : vector<256xi8>
  %1 = ave.hir.vload <NORM> %arg1[%c0] : memref<5xi8> into vector<256xi8>
  annotation.mark %1 {reached_mask_ops_idx = 0 : i32} : vector<256xi8>
  %2 = arith.cmpi ule, %0, %1 : vector<256xi8>
  %3 = arith.cmpi uge, %0, %1 : vector<256xi8>
  %4 = arith.cmpi ugt, %0, %1 : vector<256xi8>
  %5 = arith.cmpi ult, %0, %1 : vector<256xi8>
  return %2, %3, %4, %5 : vector<256xi1>, vector<256xi1>, vector<256xi1>, vector<256xi1>
}

// -----

// CHECK-LABEL: @triton_unk_fused__npu_dtype_cast__unsafe_index_0_outlined_vf_8
func.func @triton_unk_fused__npu_dtype_cast__unsafe_index_0_outlined_vf_8(%arg0: tensor<32xf32>, %arg1: tensor<32xf32>) -> tensor<32xf32> attributes {hivm.vector_function} {
  // CHECK: %[[CST:.*]] = arith.constant 0.000000e+00 : f32
  // CHECK: %[[VCI:.*]] = ave.hir.vci %[[CST]], <INCREASE> : f32, vector<64xf32>
  // CHECK: %[[PGE:.*]] = ave.hir.pge <ALL> : vector<64xi1>
  // CHECK: %[[K:.*]] = arith.constant 1.562500e+00 : f32
  // CHECK: %[[KX:.*]] = ave.hir.vmuls %[[VCI]], %[[K]], %[[PGE]] : vector<64xf32>, f32, vector<64xi1>
  // CHECK: %[[B:.*]] = arith.constant 2.812500e-01 : f32
  // CHECK: %[[RES:.*]] = ave.hir.vadds %[[KX]], %[[B]], %[[PGE]] : vector<64xf32>, f32, vector<64xi1>
  %cst = arith.constant dense<[2.812500e-01, 1.843750e+00, 3.406250e+00, 4.968750e+00, 6.531250e+00, 8.093750e+00, 9.656250e+00, 11.21875, 12.78125, 14.34375, 15.90625, 17.46875, 19.03125, 20.59375, 22.15625, 23.71875, 25.28125, 26.84375, 28.40625, 29.96875, 31.53125, 33.09375, 34.65625, 36.21875, 37.78125, 39.34375, 40.90625, 42.46875, 44.03125, 45.59375, 47.15625, 48.71875, 50.28125, 51.84375, 53.40625, 54.96875, 56.53125, 58.09375, 59.65625, 61.21875, 62.78125, 64.34375, 65.90625, 67.46875, 69.03125, 70.59375, 72.15625, 73.71875, 75.28125, 76.84375, 78.40625, 79.96875, 81.53125, 83.09375, 84.65625, 86.21875, 87.78125, 89.34375, 90.90625, 92.46875, 94.03125, 95.59375, 97.15625, 98.71875]> : vector<64xf32>
  %cst_0 = arith.constant 0.000000e+00 : f32
  %c0 = arith.constant 0 : index
  %0 = vector.constant_mask [32] : vector<64xi1>
  %1 = vector.transfer_read %arg0[%c0], %cst_0, %0 {in_bounds = [true]} : tensor<32xf32>, vector<64xf32>
  %2 = arith.maximumf %1, %cst : vector<64xf32>
  %3 = vector.transfer_write %2, %arg1[%c0], %0 {in_bounds = [true]} : vector<64xf32>, tensor<32xf32>
  return %3 : tensor<32xf32>
}

// -----

// CHECK-LABEL: @fn_npu_021_outlined_vf_0
func.func @fn_npu_021_outlined_vf_0(%arg0: memref<256x256xi8, #hivm.address_space<ub>>, %arg1: memref<256x256xi8, #hivm.address_space<ub>>) attributes {hivm.func_core_type = #hivm.func_core_type<AIV>, hivm.vector_function} {
  %c0_i8 = arith.constant 0 : i8
  // CHECK: arith.constant 0 : i16
  // CHECK: ave.hir.vci
  // CHECK: ave.hir.pge <ALL> : vector<128xi1>
  // CHECK: arith.constant 512 : i16
  // CHECK: ave.hir.vmuls
  // CHECK: arith.constant 256 : i16
  // CHECK: ave.hir.vadds
  // CHECK: arith.constant 0 : i16
  // CHECK: ave.hir.vci
  // CHECK: ave.hir.pge <ALL> : vector<128xi1>
  // CHECK: arith.constant 512 : i16
  // CHECK: ave.hir.vmuls
  %cst = arith.constant dense<"0x00010003000500070009000B000D000F00110013001500170019001B001D001F00210023002500270029002B002D002F00310033003500370039003B003D003F00410043004500470049004B004D004F00510053005500570059005B005D005F00610063006500670069006B006D006F00710073007500770079007B007D007F00810083008500870089008B008D008F00910093009500970099009B009D009F00A100A300A500A700A900AB00AD00AF00B100B300B500B700B900BB00BD00BF00C100C300C500C700C900CB00CD00CF00D100D300D500D700D900DB00DD00DF00E100E300E500E700E900EB00ED00EF00F100F300F500F700F900FB00FD00FF"> : vector<128xi16>
  %cst_0 = arith.constant dense<"0x00000002000400060008000A000C000E00100012001400160018001A001C001E00200022002400260028002A002C002E00300032003400360038003A003C003E00400042004400460048004A004C004E00500052005400560058005A005C005E00600062006400660068006A006C006E00700072007400760078007A007C007E00800082008400860088008A008C008E00900092009400960098009A009C009E00A000A200A400A600A800AA00AC00AE00B000B200B400B600B800BA00BC00BE00C000C200C400C600C800CA00CC00CE00D000D200D400D600D800DA00DC00DE00E000E200E400E600E800EA00EC00EE00F000F200F400F600F800FA00FC00FE"> : vector<128xi16>
  %c1 = arith.constant 1 : index
  %c256 = arith.constant 256 : index
  %c0 = arith.constant 0 : index
  scf.for %arg2 = %c0 to %c256 step %c1 {
    %subview = memref.subview %arg0[0, %arg2] [256, 1] [1, 1] : memref<256x256xi8, #hivm.address_space<ub>> to memref<256x1xi8, strided<[256, 1], offset: ?>, #hivm.address_space<ub>>
    %subview_1 = memref.subview %arg1[%arg2, 0] [1, 256] [1, 1] : memref<256x256xi8, #hivm.address_space<ub>> to memref<1x256xi8, strided<[256, 1], offset: ?>, #hivm.address_space<ub>>
    %0 = ave.hir.pge <ALL> : vector<256xi1>
    %1 = ave.hir.vgather %subview[%c0, %c0] [%cst_0], %0 : memref<256x1xi8, strided<[256, 1], offset: ?>, #hivm.address_space<ub>>, vector<128xi16>, vector<256xi1> into vector<256xi8>
    %2 = ave.hir.vgather %subview[%c0, %c0] [%cst], %0 : memref<256x1xi8, strided<[256, 1], offset: ?>, #hivm.address_space<ub>>, vector<128xi16>, vector<256xi1> into vector<256xi8>
    %3 = ave.hir.scalar_broadcast %c0_i8 : i8 -> vector<256xi8>
    %res1, %res2 = ave.hir.vdintlv %1, %3 {layout_change = #ave<layout_change DENSE>}: vector<256xi8>, vector<256xi8>
    %res1_2, %res2_3 = ave.hir.vdintlv %2, %3 {layout_change = #ave<layout_change DENSE>}: vector<256xi8>, vector<256xi8>
    %res1_4, %res2_5 = ave.hir.vintlv %res1, %res1_2 : vector<256xi8>, vector<256xi8>
    %subview_6 = memref.subview %subview_1[0, 0] [1, 256] [1, 1] : memref<1x256xi8, strided<[256, 1], offset: ?>, #hivm.address_space<ub>> to memref<256xi8, affine_map<(d0)[s0] -> (d0 + s0)>, #hivm.address_space<ub>>
    %4 = ave.hir.pge <ALL> : vector<256xi1>
    ave.hir.masked_store <NORM_B8> %subview_6[%c0], %4, %res1_4 : memref<256xi8, affine_map<(d0)[s0] -> (d0 + s0)>, #hivm.address_space<ub>>, vector<256xi1>, vector<256xi8>
  }
  return
}

// -----

// CHECK-LABEL: @bitcast
func.func @bitcast(%arg0: memref<64xf32, #hivm.address_space<ub>>, %arg1: memref<64xi32, #hivm.address_space<ub>>) attributes {hivm.func_core_type = #hivm.func_core_type<AIV>, hivm.vector_function} {
  %c0 = arith.constant 0 : index
  %0 = ave.hir.vload <NORM> %arg0[%c0]: memref<64xf32, #hivm.address_space<ub>> into vector<64xf32>
  // CHECK: vector.bitcast
  %1 = arith.bitcast %0: vector<64xf32> to vector<64xi32>
  %2 = ave.hir.pge <ALL> : vector<256xi1>
  ave.hir.masked_store <NORM_B32> %arg1[%c0], %2, %1 : memref<64xi32, #hivm.address_space<ub>>, vector<256xi1>, vector<64xi32>
  return
}

// -----

// CHECK-LABEL: @divsi_int64
func.func @divsi_int64(%arg0: memref<64xi64, #hivm.address_space<ub>>, %arg1: memref<64xi64, #hivm.address_space<ub>>, %arg2: memref<64xi64, #hivm.address_space<ub>>) attributes {hivm.func_core_type = #hivm.func_core_type<AIV>, hivm.vector_function} {
  %c0 = arith.constant 0 : index
  %0 = ave.hir.vload <NORM> %arg0[%c0] : memref<64xi64, #hivm.address_space<ub>> into vector<64xi64>
  %1 = ave.hir.vload <NORM> %arg1[%c0] : memref<64xi64, #hivm.address_space<ub>> into vector<64xi64>
  // CHECK: ave.hir.vdiv
  %2 = arith.divsi %1, %0 : vector<64xi64>
  %3 = ave.hir.pge <ALL> : vector<64xi1>
  ave.hir.masked_store <NORM_B64> %arg2[%c0], %3, %2 : memref<64xi64, #hivm.address_space<ub>>, vector<64xi1>, vector<64xi64>
  return
}

// -----

// CHECK-LABEL: @divui_uint64
func.func @divui_uint64(%arg0: memref<64xi64, #hivm.address_space<ub>>, %arg1: memref<64xi64, #hivm.address_space<ub>>, %arg2: memref<64xi64, #hivm.address_space<ub>>) attributes {hivm.func_core_type = #hivm.func_core_type<AIV>, hivm.vector_function} {
  %c0 = arith.constant 0 : index
  %0 = ave.hir.vload <NORM> %arg0[%c0] : memref<64xi64, #hivm.address_space<ub>> into vector<64xi64>
  %1 = ave.hir.vload <NORM> %arg1[%c0] : memref<64xi64, #hivm.address_space<ub>> into vector<64xi64>
  // CHECK: ave.hir.vdiv {{.*}}{cast = #hivm.cast<cast_unsigned>}
  %2 = arith.divui %1, %0 : vector<64xi64>
  %3 = ave.hir.pge <ALL> : vector<64xi1>
  ave.hir.masked_store <NORM_B64> %arg2[%c0], %3, %2 : memref<64xi64, #hivm.address_space<ub>>, vector<64xi1>, vector<64xi64>
  return
}

// -----
// CHECK-LABEL:   func.func @triton_load_mask_outlined_vf_0(
func.func @triton_load_mask_outlined_vf_0(%arg0: memref<32xi8, #hivm.address_space<ub>>, %arg1: memref<32xf8E5M2, #hivm.address_space<ub>>, %arg2: memref<32xf8E5M2, #hivm.address_space<ub>>) attributes {hivm.func_core_type = #hivm.func_core_type<AIV>, hivm.vector_function, no_inline} {
// CHECK:           %[[VAL_3:.*]] = arith.constant 0.000000e+00 : f8E5M2
// CHECK:           %[[VAL_4:.*]] = arith.constant 0 : i8
// CHECK:           %[[VAL_5:.*]] = ave.hir.pge <ALL> : vector<64xi1>
// CHECK:           %[[VAL_6:.*]] = ave.hir.broadcast %[[VAL_4:.*]], %[[VAL_5:.*]] : i8, vector<64xi1> -> vector<64xi8>
// CHECK:           %[[VAL_7:.*]] = vector.bitcast %[[VAL_6:.*]] : vector<64xi8> to vector<64xf8E5M2>
// CHECK:           %[[VAL_8:.*]] = arith.constant 0 : i32
// CHECK:           %[[VAL_9:.*]] = ave.hir.pge <ALL> : vector<64xi1>
// CHECK:           %[[VAL_10:.*]] = ave.hir.broadcast %[[VAL_8:.*]], %[[VAL_9:.*]] : i32, vector<64xi1> -> vector<64xi32>
// CHECK:           %[[VAL_11:.*]] = arith.constant 0 : index
// CHECK:           %[[VAL_12:.*]] = ave.hir.vload <NORM> %[[VAL_0:.*]]{{\[}}%[[VAL_11:.*]]] : memref<32xi8, #hivm.address_space<ub>> into vector<64xi8>
// CHECK:           %[[VAL_13:.*]] = ave.hir.vload <NORM> %[[VAL_1:.*]]{{\[}}%[[VAL_11:.*]]] : memref<32xf8E5M2, #hivm.address_space<ub>> into vector<64xf8E5M2>
// CHECK:           %[[VAL_14:.*]] = ave.hir.pge <ALL> : vector<64xi1>
  %cst = arith.constant dense<0.000000e+00> : vector<64xf8E5M2>
  %cst_0 = arith.constant dense<0> : vector<64xi32>
  %c0 = arith.constant 0 : index
  %res = ave.hir.vload <NORM> %arg0[%c0] : memref<32xi8, #hivm.address_space<ub>> into vector<64xi8>
  %res_1 = ave.hir.vload <NORM> %arg1[%c0] : memref<32xf8E5M2, #hivm.address_space<ub>> into vector<64xf8E5M2>
  %1 = arith.extsi %res {enable_saturate = false, round_mode = #hfusion.round_mode<rint>} : vector<64xi8> to vector<64xi32>
  // CHECK:           %[[VAL_16:.*]] = ave.hir.pge <ALL> : vector<64xi1>
  // CHECK:           %[[VAL_17:.*]] = ave.hir.vcmp <NE> %{{.*}}, %[[VAL_10:.*]], %[[VAL_16:.*]] : vector<64xi32>, vector<64xi1> -> vector<64xi1>
  // CHECK:           %[[VAL_18:.*]] = vector.bitcast %[[VAL_13:.*]] : vector<64xf8E5M2> to vector<64xi8>
  // CHECK:           %[[VAL_19:.*]] = vector.bitcast %[[VAL_7:.*]] : vector<64xf8E5M2> to vector<64xi8>
  // CHECK:           %[[VAL_20:.*]] = ave.hir.vsel %[[VAL_17:.*]], %[[VAL_18:.*]], %[[VAL_19:.*]] : vector<64xi1>, vector<64xi8>
  // CHECK:           %[[VAL_21:.*]] = vector.bitcast %[[VAL_20:.*]] : vector<64xi8> to vector<64xf8E5M2>
  %2 = arith.cmpi ne, %1, %cst_0 : vector<64xi32>
  %3 = arith.select %2, %res_1, %cst : vector<64xi1>, vector<64xf8E5M2>
  return
}

// CHECK-LABEL: @arith_two_dim
func.func @arith_two_dim(%arg0: memref<64xf32, #hivm.address_space<ub>>) attributes {hivm.func_core_type = #hivm.func_core_type<AIV>, hivm.vector_function} {
  %c0 = arith.constant 0 : index
  %cst = arith.constant dense<0.000000e+00> : vector<4x16xf32>
// CHECK: %[[cst:.*]] = arith.constant 0.000000e+00 : f32
// CHECK-NEXT: %[[pge:.*]] = ave.hir.pge <ALL> : vector<64xi1>
// CHECK-NEXT: %[[brc:.*]] = ave.hir.broadcast %[[cst]], %[[pge]] : f32, vector<64xi1> -> vector<64xf32>
// CHECK-NEXT: %[[ucc:.*]] = builtin.unrealized_conversion_cast %[[brc]] : vector<64xf32> to vector<4x16xf32>
  %1 = ave.hir.pge <ALL> : vector<64xi1>
  %2 = builtin.unrealized_conversion_cast %cst : vector<4x16xf32> to vector<64xf32>
  ave.hir.masked_store <NORM_B32> %arg0[%c0], %1, %2 : memref<64xf32, #hivm.address_space<ub>>, vector<64xi1>, vector<64xf32>
  return
}

// -----

// CHECK-LABEL: func.func @test_unsigned_i1_cmp
// CHECK: ave.hir.preg.not
// CHECK: ave.hir.preg.or
func.func @test_unsigned_i1_cmp() -> vector<256xi1> {
  %lhs = vector.constant_mask [128] : vector<256xi1>
  %rhs = vector.constant_mask [64] : vector<256xi1>

  // i1 unsigned comparison, should be converted to logical gate combination
  %cmp = arith.cmpi uge, %lhs, %rhs : vector<256xi1>

  return %cmp : vector<256xi1>
}

// CHECK-LABEL: @test_mulsi_extended
// CHECK: ave.hir.mull
func.func @test_mulsi_extended(%arg0: vector<64xi64>, %arg1: vector<64xi64>) -> (vector<64xi64>, vector<64xi64>){
  %low, %high = arith.mulsi_extended  %arg0, %arg1 : vector<64xi64>
  return %low, %high : vector<64xi64>, vector<64xi64>
}

// -----

// CHECK-LABEL: @test_mului_extended
// CHECK: ave.hir.mull {{.*}} {cast = #hivm.cast<cast_unsigned>}
func.func @test_mului_extended(%arg0: vector<64xi64>, %arg1: vector<64xi64>) -> (vector<64xi64>, vector<64xi64>){
  %low, %high = arith.mului_extended  %arg0, %arg1 : vector<64xi64>
  return %low, %high : vector<64xi64>, vector<64xi64>
}

// -----

// CHECK-LABEL: @lower_fma
// CHECK-SAME: (%[[A:.*]]: vector<64xf32>, %[[B:.*]]: vector<64xf32>, %[[C:.*]]: vector<64xf32>)
// CHECK: %[[MASK:.*]] = ave.hir.pge <ALL> : vector<64xi1>
// CHECK: ave.hir.vmula %[[C]], %[[A]], %[[B]], %[[MASK]]
// CHECK-SAME: vector<64xf32>
func.func @lower_fma(%a: vector<64xf32>, %b: vector<64xf32>, %c: vector<64xf32>) -> vector<64xf32> {
  %result = math.fma %a, %b, %c : vector<64xf32>
  return %result: vector<64xf32>
}

// -----

// On dav-920r1 (Ascend960) math.fma lowers to the native vfma op.
// CHECK-LABEL: @lower_fma_ascend960
// CHECK-SAME: (%[[A:.*]]: vector<64xf32>, %[[B:.*]]: vector<64xf32>, %[[C:.*]]: vector<64xf32>)
// CHECK: %[[MASK:.*]] = ave.hir.pge <ALL> : vector<64xi1>
// CHECK: ave.hir.vfma %[[C]], %[[A]], %[[B]], %[[MASK]]
// CHECK-SAME: vector<64xf32>
module attributes {hacc.target = #hacc.target<"Ascend960">} {
  func.func @lower_fma_ascend960(%a: vector<64xf32>, %b: vector<64xf32>, %c: vector<64xf32>) -> vector<64xf32> {
    %result = math.fma %a, %b, %c : vector<64xf32>
    return %result: vector<64xf32>
  }
}

// -----

// CHECK-LABEL: @test_create_preg_from_constant_op
// Test for createPRegFromConstantOp function with multi-dimensional vector
func.func @test_create_preg_from_constant_op(%arg0: memref<16x2x1xi1, strided<[65536, 256, 1]>, #hivm.address_space<ub>>) attributes {hivm.func_core_type = #hivm.func_core_type<AIV>, hivm.vector_function} {
  // This constant will trigger createPRegFromConstantOp
  %cst = arith.constant dense<true> : vector<1x1x64xi1>
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c2 = arith.constant 2 : index
  %c16 = arith.constant 16 : index
  scf.for %i = %c0 to %c16 step %c1 {
    scf.for %j = %c0 to %c2 step %c1 {
      %subview = memref.subview %arg0[%i, %j, 0] [1, 1, 1] [1, 1, 1] : memref<16x2x1xi1, strided<[65536, 256, 1]>, #hivm.address_space<ub>> to memref<1x1x1xi1, strided<[65536, 256, 1], offset: ?>, #hivm.address_space<ub>>
      %mask = ave.hir.pge <VL1> : vector<64xi1>
      // CHECK: %[[PG:.*]] = ave.hir.pge <ALL> : vector<64xi1>
      // CHECK: %[[CAST:.*]] = builtin.unrealized_conversion_cast %[[PG]] : vector<64xi1> to vector<1x1x64xi1>
      // CHECK: %[[CAST2:.*]] = builtin.unrealized_conversion_cast %[[CAST]] : vector<1x1x64xi1> to vector<64xi1>
      %0 = builtin.unrealized_conversion_cast %cst : vector<1x1x64xi1> to vector<64xi1>
      ave.hir.masked_store <NORM_B8> %subview[%c0, %c0, %c0], %mask, %0 : memref<1x1x1xi1, strided<[65536, 256, 1], offset: ?>, #hivm.address_space<ub>>, vector<64xi1>, vector<64xi1>
    }
  }
  return
}

// -----

// NaN splat constants must NOT be lowered to ave.hir.vci. IEEE 754 NaN breaks
// every float comparison in extractArithmeticSequenceParams (NaN > epsilon is
// always false, NaN == 0 is false), so a NaN splat was misdetected as an
// arithmetic sequence and generated vci with an unsupported type (e.g. bf16).
// The fix adds an early NaN check so the splat falls through to broadcast.

// CHECK-LABEL: @nan_splat_bf16
// CHECK-NOT: ave.hir.vci
// CHECK: ave.hir.broadcast
func.func @nan_splat_bf16() -> vector<128xbf16> {
  %cst = arith.constant dense<0x7FC0> : vector<128xbf16>
  return %cst : vector<128xbf16>
}

// -----

// CHECK-LABEL: @nan_splat_f16
// CHECK-NOT: ave.hir.vci
// CHECK: ave.hir.broadcast
func.func @nan_splat_f16() -> vector<128xf16> {
  %cst = arith.constant dense<0x7E00> : vector<128xf16>
  return %cst : vector<128xf16>
}

// -----

// CHECK-LABEL: @nan_splat_f32
// CHECK-NOT: ave.hir.vci
// CHECK: ave.hir.broadcast
func.func @nan_splat_f32() -> vector<64xf32> {
  %cst = arith.constant dense<0x7FC00000> : vector<64xf32>
  return %cst : vector<64xf32>
}

// -----

// Signed i32->i8 wrap must keep the low 8 bits. Hardware has no s322s8;
// s322u8 alone drops negatives, so mask 0xFF then unsigned-narrow.

// CHECK-LABEL: @trunci_i32_to_i8_si2si_wrap
// CHECK: %[[C255:.*]] = arith.constant 255 : i32
// CHECK: %[[SPLAT:.*]] = ave.hir.broadcast %[[C255]], %{{.*}} : i32, vector<64xi1> -> vector<64xi32>
// CHECK: %[[AND:.*]] = ave.hir.vand %{{.*}}, %[[SPLAT]], %{{.*}} : vector<64xi32>, vector<64xi1>
// CHECK: ave.hir.vtrunci %[[AND]], false, %{{.*}} {pp = #ave.vcvt_pp_type<pp0>, uni = #hivm.unsigned_mode<si2ui>} : vector<64xi32>, vector<64xi8>, vector<64xi1>
func.func @trunci_i32_to_i8_si2si_wrap(%arg0: memref<64xi32, #hivm.address_space<ub>>, %arg1: memref<64xi8, #hivm.address_space<ub>>) attributes {hivm.func_core_type = #hivm.func_core_type<AIV>, hivm.vector_function} {
  %c0 = arith.constant 0 : index
  %mask = ave.hir.pge <ALL> : vector<64xi1>
  %0 = ave.hir.vload <NORM> %arg0[%c0] : memref<64xi32, #hivm.address_space<ub>> into vector<64xi32>
  %1 = arith.trunci %0 {enable_saturate = false, unsigned_mode = #hfusion.unsigned_mode<si2si>, round_mode = #hfusion.round_mode<truncwithoverflow>} : vector<64xi32> to vector<64xi8>
  ave.hir.masked_store <NORM_B8> %arg1[%c0], %mask, %1 : memref<64xi8, #hivm.address_space<ub>>, vector<64xi1>, vector<64xi8>
  return
}

// -----

// CHECK-LABEL: @trunci_i16_to_i8_si2si_wrap
// CHECK: %[[C255:.*]] = arith.constant 255 : i16
// CHECK: %[[SPLAT:.*]] = ave.hir.broadcast %[[C255]], %{{.*}} : i16, vector<128xi1> -> vector<128xi16>
// CHECK: %[[AND:.*]] = ave.hir.vand %{{.*}}, %[[SPLAT]], %{{.*}} : vector<128xi16>, vector<128xi1>
// CHECK: ave.hir.vtrunci %[[AND]], false, %{{.*}} {part = #ave.vcvt_part_type<part_even>, uni = #hivm.unsigned_mode<si2ui>} : vector<128xi16>, vector<128xi8>, vector<128xi1>
func.func @trunci_i16_to_i8_si2si_wrap(%arg0: memref<128xi16, #hivm.address_space<ub>>, %arg1: memref<128xi8, #hivm.address_space<ub>>) attributes {hivm.func_core_type = #hivm.func_core_type<AIV>, hivm.vector_function} {
  %c0 = arith.constant 0 : index
  %mask = ave.hir.pge <ALL> : vector<128xi1>
  %0 = ave.hir.vload <NORM> %arg0[%c0] : memref<128xi16, #hivm.address_space<ub>> into vector<128xi16>
  %1 = arith.trunci %0 {enable_saturate = false, unsigned_mode = #hfusion.unsigned_mode<si2si>, round_mode = #hfusion.round_mode<truncwithoverflow>} : vector<128xi16> to vector<128xi8>
  ave.hir.masked_store <NORM_B8> %arg1[%c0], %mask, %1 : memref<128xi8, #hivm.address_space<ub>>, vector<128xi1>, vector<128xi8>
  return
}

// -----

// Unsigned-destination i32->i8 wrap must also keep the low 8 bits.
// s322u8/u322u8 saturate above 255 even with sat cleared, so an
// unmasked narrow would clamp overflow to 255 instead of wrapping.

// CHECK-LABEL: @trunci_i32_to_i8_si2ui_wrap
// CHECK: %[[C255:.*]] = arith.constant 255 : i32
// CHECK: %[[SPLAT:.*]] = ave.hir.broadcast %[[C255]], %{{.*}} : i32, vector<64xi1> -> vector<64xi32>
// CHECK: %[[AND:.*]] = ave.hir.vand %{{.*}}, %[[SPLAT]], %{{.*}} : vector<64xi32>, vector<64xi1>
// CHECK: ave.hir.vtrunci %[[AND]], false, %{{.*}} {pp = #ave.vcvt_pp_type<pp0>, uni = #hivm.unsigned_mode<si2ui>} : vector<64xi32>, vector<64xi8>, vector<64xi1>
func.func @trunci_i32_to_i8_si2ui_wrap(%arg0: memref<64xi32, #hivm.address_space<ub>>, %arg1: memref<64xi8, #hivm.address_space<ub>>) attributes {hivm.func_core_type = #hivm.func_core_type<AIV>, hivm.vector_function} {
  %c0 = arith.constant 0 : index
  %mask = ave.hir.pge <ALL> : vector<64xi1>
  %0 = ave.hir.vload <NORM> %arg0[%c0] : memref<64xi32, #hivm.address_space<ub>> into vector<64xi32>
  %1 = arith.trunci %0 {enable_saturate = false, unsigned_mode = #hfusion.unsigned_mode<si2ui>, round_mode = #hfusion.round_mode<trunc>} : vector<64xi32> to vector<64xi8>
  ave.hir.masked_store <NORM_B8> %arg1[%c0], %mask, %1 : memref<64xi8, #hivm.address_space<ub>>, vector<64xi1>, vector<64xi8>
  return
}

// -----

// CHECK-LABEL: @trunci_i32_to_i8_ui2ui_wrap
// CHECK: %[[C255:.*]] = arith.constant 255 : i32
// CHECK: %[[SPLAT:.*]] = ave.hir.broadcast %[[C255]], %{{.*}} : i32, vector<64xi1> -> vector<64xi32>
// CHECK: %[[AND:.*]] = ave.hir.vand %{{.*}}, %[[SPLAT]], %{{.*}} : vector<64xi32>, vector<64xi1>
// CHECK: ave.hir.vtrunci %[[AND]], false, %{{.*}} {pp = #ave.vcvt_pp_type<pp0>, uni = #hivm.unsigned_mode<si2ui>} : vector<64xi32>, vector<64xi8>, vector<64xi1>
func.func @trunci_i32_to_i8_ui2ui_wrap(%arg0: memref<64xi32, #hivm.address_space<ub>>, %arg1: memref<64xi8, #hivm.address_space<ub>>) attributes {hivm.func_core_type = #hivm.func_core_type<AIV>, hivm.vector_function} {
  %c0 = arith.constant 0 : index
  %mask = ave.hir.pge <ALL> : vector<64xi1>
  %0 = ave.hir.vload <NORM> %arg0[%c0] : memref<64xi32, #hivm.address_space<ub>> into vector<64xi32>
  %1 = arith.trunci %0 {enable_saturate = false, unsigned_mode = #hfusion.unsigned_mode<ui2ui>, round_mode = #hfusion.round_mode<trunc>} : vector<64xi32> to vector<64xi8>
  ave.hir.masked_store <NORM_B8> %arg1[%c0], %mask, %1 : memref<64xi8, #hivm.address_space<ub>>, vector<64xi1>, vector<64xi8>
  return
}

// -----

// CHECK-LABEL: @trunci_i16_to_i8_ui2ui_wrap
// CHECK: %[[C255:.*]] = arith.constant 255 : i16
// CHECK: %[[SPLAT:.*]] = ave.hir.broadcast %[[C255]], %{{.*}} : i16, vector<128xi1> -> vector<128xi16>
// CHECK: %[[AND:.*]] = ave.hir.vand %{{.*}}, %[[SPLAT]], %{{.*}} : vector<128xi16>, vector<128xi1>
// CHECK: ave.hir.vtrunci %[[AND]], false, %{{.*}} {part = #ave.vcvt_part_type<part_even>, uni = #hivm.unsigned_mode<si2ui>} : vector<128xi16>, vector<128xi8>, vector<128xi1>
func.func @trunci_i16_to_i8_ui2ui_wrap(%arg0: memref<128xi16, #hivm.address_space<ub>>, %arg1: memref<128xi8, #hivm.address_space<ub>>) attributes {hivm.func_core_type = #hivm.func_core_type<AIV>, hivm.vector_function} {
  %c0 = arith.constant 0 : index
  %mask = ave.hir.pge <ALL> : vector<128xi1>
  %0 = ave.hir.vload <NORM> %arg0[%c0] : memref<128xi16, #hivm.address_space<ub>> into vector<128xi16>
  %1 = arith.trunci %0 {enable_saturate = false, unsigned_mode = #hfusion.unsigned_mode<ui2ui>, round_mode = #hfusion.round_mode<trunc>} : vector<128xi16> to vector<128xi8>
  ave.hir.masked_store <NORM_B8> %arg1[%c0], %mask, %1 : memref<128xi8, #hivm.address_space<ub>>, vector<128xi1>, vector<128xi8>
  return
}

// -----

// Saturating SI2SI i32->i8 keeps sign via sitofp. 3e9 as signed i32 is
// negative and must saturate to -128, not wrap.

// CHECK-LABEL: @trunci_i32_to_i8_si2si_sat
// CHECK: %[[F32:.*]] = ave.hir.vsitofp %{{.*}}, %{{.*}} {rnd = #hivm.round_mode<round>} : vector<64xi32>, vector<64xi1>, vector<64xf32>
// CHECK: %[[F16:.*]] = ave.hir.vtruncf %[[F32]], <round>, true, <part_even>, %{{.*}} : vector<64xf32>, vector<64xf16>, vector<64xi1>
// CHECK: ave.hir.vfptosi %[[F16]], <round>, %{{.*}} {part = #ave.vcvt_part_type<part_even>, sat = true} : vector<64xf16>, vector<64xi1>, vector<64xi8>
func.func @trunci_i32_to_i8_si2si_sat(%arg0: memref<64xi32, #hivm.address_space<ub>>, %arg1: memref<64xi8, #hivm.address_space<ub>>) attributes {hivm.func_core_type = #hivm.func_core_type<AIV>, hivm.vector_function} {
  %c0 = arith.constant 0 : index
  %mask = ave.hir.pge <ALL> : vector<64xi1>
  %0 = ave.hir.vload <NORM> %arg0[%c0] : memref<64xi32, #hivm.address_space<ub>> into vector<64xi32>
  %1 = arith.trunci %0 {enable_saturate = true, unsigned_mode = #hfusion.unsigned_mode<si2si>, round_mode = #hfusion.round_mode<round>} : vector<64xi32> to vector<64xi8>
  ave.hir.masked_store <NORM_B8> %arg1[%c0], %mask, %1 : memref<64xi8, #hivm.address_space<ub>>, vector<64xi1>, vector<64xi8>
  return
}

// -----

// Saturating UI2SI i32->i8 must treat the source as unsigned. VFSIntToFp
// would turn 3e9 into a negative and saturate to -128; expected is 127.

// CHECK-LABEL: @trunci_i32_to_i8_ui2si_sat
// CHECK: %[[U8:.*]] = ave.hir.vtrunci %{{.*}}, true, %{{.*}} {pp = #ave.vcvt_pp_type<pp0>, uni = #hivm.unsigned_mode<ui2ui>} : vector<64xi32>, vector<64xi8>, vector<64xi1>
// CHECK: %[[F16:.*]] = ave.hir.vuitofp %[[U8]], <part_even>, %{{.*}} : vector<64xi8>, vector<64xi1>, vector<64xf16>
// CHECK: ave.hir.vfptosi %[[F16]], <round>, %{{.*}} {part = #ave.vcvt_part_type<part_even>, sat = true} : vector<64xf16>, vector<64xi1>, vector<64xi8>
// CHECK-NOT: ave.hir.vsitofp
func.func @trunci_i32_to_i8_ui2si_sat(%arg0: memref<64xi32, #hivm.address_space<ub>>, %arg1: memref<64xi8, #hivm.address_space<ub>>) attributes {hivm.func_core_type = #hivm.func_core_type<AIV>, hivm.vector_function} {
  %c0 = arith.constant 0 : index
  %mask = ave.hir.pge <ALL> : vector<64xi1>
  %0 = ave.hir.vload <NORM> %arg0[%c0] : memref<64xi32, #hivm.address_space<ub>> into vector<64xi32>
  %1 = arith.trunci %0 {enable_saturate = true, unsigned_mode = #hfusion.unsigned_mode<ui2si>, round_mode = #hfusion.round_mode<round>} : vector<64xi32> to vector<64xi8>
  ave.hir.masked_store <NORM_B8> %arg1[%c0], %mask, %1 : memref<64xi8, #hivm.address_space<ub>>, vector<64xi1>, vector<64xi8>
  return
}

// -----

// Saturating i16->i8 keeps the source unsigned_mode on a direct vtrunci.

// CHECK-LABEL: @trunci_i16_to_i8_si2si_sat
// CHECK: ave.hir.vtrunci %{{.*}}, true, %{{.*}} {part = #ave.vcvt_part_type<part_even>, uni = #hivm.unsigned_mode<si2si>} : vector<128xi16>, vector<128xi8>, vector<128xi1>
func.func @trunci_i16_to_i8_si2si_sat(%arg0: memref<128xi16, #hivm.address_space<ub>>, %arg1: memref<128xi8, #hivm.address_space<ub>>) attributes {hivm.func_core_type = #hivm.func_core_type<AIV>, hivm.vector_function} {
  %c0 = arith.constant 0 : index
  %mask = ave.hir.pge <ALL> : vector<128xi1>
  %0 = ave.hir.vload <NORM> %arg0[%c0] : memref<128xi16, #hivm.address_space<ub>> into vector<128xi16>
  %1 = arith.trunci %0 {enable_saturate = true, unsigned_mode = #hfusion.unsigned_mode<si2si>, round_mode = #hfusion.round_mode<round>} : vector<128xi16> to vector<128xi8>
  ave.hir.masked_store <NORM_B8> %arg1[%c0], %mask, %1 : memref<128xi8, #hivm.address_space<ub>>, vector<128xi1>, vector<128xi8>
  return
}

// -----

// CHECK-LABEL: @trunci_i16_to_i8_ui2si_sat
// CHECK: ave.hir.vtrunci %{{.*}}, true, %{{.*}} {part = #ave.vcvt_part_type<part_even>, uni = #hivm.unsigned_mode<ui2si>} : vector<128xi16>, vector<128xi8>, vector<128xi1>
func.func @trunci_i16_to_i8_ui2si_sat(%arg0: memref<128xi16, #hivm.address_space<ub>>, %arg1: memref<128xi8, #hivm.address_space<ub>>) attributes {hivm.func_core_type = #hivm.func_core_type<AIV>, hivm.vector_function} {
  %c0 = arith.constant 0 : index
  %mask = ave.hir.pge <ALL> : vector<128xi1>
  %0 = ave.hir.vload <NORM> %arg0[%c0] : memref<128xi16, #hivm.address_space<ub>> into vector<128xi16>
  %1 = arith.trunci %0 {enable_saturate = true, unsigned_mode = #hfusion.unsigned_mode<ui2si>, round_mode = #hfusion.round_mode<round>} : vector<128xi16> to vector<128xi8>
  ave.hir.masked_store <NORM_B8> %arg1[%c0], %mask, %1 : memref<128xi8, #hivm.address_space<ub>>, vector<128xi1>, vector<128xi8>
  return
}

// -----

// Saturating i64->i8 has no direct vcvt. SI2SI goes s64->u32->u8->f16->s8.

// CHECK-LABEL: @trunci_i64_to_i8_si2si_sat
// CHECK: %[[U32:.*]] = ave.hir.vtrunci %{{.*}}, true, %{{.*}} {part = #ave.vcvt_part_type<part_even>, uni = #hivm.unsigned_mode<si2ui>} : vector<32xi64>, vector<32xi32>, vector<32xi1>
// CHECK: %[[U8:.*]] = ave.hir.vtrunci %[[U32]], true, %{{.*}} {pp = #ave.vcvt_pp_type<pp0>, uni = #hivm.unsigned_mode<ui2ui>} : vector<32xi32>, vector<32xi8>, vector<32xi1>
// CHECK: %[[F16:.*]] = ave.hir.vuitofp %[[U8]], <part_even>, %{{.*}} : vector<32xi8>, vector<32xi1>, vector<32xf16>
// CHECK: ave.hir.vfptosi %[[F16]], <round>, %{{.*}} {part = #ave.vcvt_part_type<part_even>, sat = true} : vector<32xf16>, vector<32xi1>, vector<32xi8>
func.func @trunci_i64_to_i8_si2si_sat(%arg0: memref<32xi64, #hivm.address_space<ub>>, %arg1: memref<32xi8, #hivm.address_space<ub>>) attributes {hivm.func_core_type = #hivm.func_core_type<AIV>, hivm.vector_function} {
  %c0 = arith.constant 0 : index
  %mask = ave.hir.pge <ALL> : vector<32xi1>
  %0 = ave.hir.vload <NORM> %arg0[%c0] : memref<32xi64, #hivm.address_space<ub>> into vector<32xi64>
  %1 = arith.trunci %0 {enable_saturate = true, unsigned_mode = #hfusion.unsigned_mode<si2si>, round_mode = #hfusion.round_mode<round>} : vector<32xi64> to vector<32xi8>
  ave.hir.masked_store <NORM_B8> %arg1[%c0], %mask, %1 : memref<32xi8, #hivm.address_space<ub>>, vector<32xi1>, vector<32xi8>
  return
}

// -----

// Saturating UI2SI i64->i8 uses u64->u32->u8->f16->s8 so values >= 2^63
// clamp to 127, not -128.

// CHECK-LABEL: @trunci_i64_to_i8_ui2si_sat
// CHECK: %[[U32:.*]] = ave.hir.vtrunci %{{.*}}, true, %{{.*}} {part = #ave.vcvt_part_type<part_even>, uni = #hivm.unsigned_mode<ui2ui>} : vector<32xi64>, vector<32xi32>, vector<32xi1>
// CHECK: %[[U8:.*]] = ave.hir.vtrunci %[[U32]], true, %{{.*}} {pp = #ave.vcvt_pp_type<pp0>, uni = #hivm.unsigned_mode<ui2ui>} : vector<32xi32>, vector<32xi8>, vector<32xi1>
// CHECK: %[[F16:.*]] = ave.hir.vuitofp %[[U8]], <part_even>, %{{.*}} : vector<32xi8>, vector<32xi1>, vector<32xf16>
// CHECK: ave.hir.vfptosi %[[F16]], <round>, %{{.*}} {part = #ave.vcvt_part_type<part_even>, sat = true} : vector<32xf16>, vector<32xi1>, vector<32xi8>
// CHECK-NOT: ave.hir.vsitofp
func.func @trunci_i64_to_i8_ui2si_sat(%arg0: memref<32xi64, #hivm.address_space<ub>>, %arg1: memref<32xi8, #hivm.address_space<ub>>) attributes {hivm.func_core_type = #hivm.func_core_type<AIV>, hivm.vector_function} {
  %c0 = arith.constant 0 : index
  %mask = ave.hir.pge <ALL> : vector<32xi1>
  %0 = ave.hir.vload <NORM> %arg0[%c0] : memref<32xi64, #hivm.address_space<ub>> into vector<32xi64>
  %1 = arith.trunci %0 {enable_saturate = true, unsigned_mode = #hfusion.unsigned_mode<ui2si>, round_mode = #hfusion.round_mode<round>} : vector<32xi64> to vector<32xi8>
  ave.hir.masked_store <NORM_B8> %arg1[%c0], %mask, %1 : memref<32xi8, #hivm.address_space<ub>>, vector<32xi1>, vector<32xi8>
  return
}

// -----

// An index constant whose arithmetic sequence (0, 32, ..., 3168) is followed
// by a zero tail of a length with no pge pattern (100 of 128 lanes): only the
// first 100 lanes may take the sequence, the tail must stay 0.
// CHECK-LABEL: @tail_padding_non_pattern_prefix
// CHECK: %[[VCI:.*]] = ave.hir.vci %{{.*}}, <INCREASE> : i16, vector<128xi16>
// CHECK: %[[SEQ:.*]] = ave.hir.vmuls %[[VCI]], %{{.*}}, %{{.*}} : vector<128xi16>, i16, vector<128xi1>
// CHECK: %[[ZERO:.*]] = ave.hir.broadcast
// CHECK: %[[C100:.*]] = arith.constant 100 : index
// CHECK: %[[PREFIX:.*]], %{{.*}} = ave.hir.plt %[[C100]] : vector<128xi1>, index
// CHECK: ave.hir.vsel %[[PREFIX]], %[[SEQ]], %[[ZERO]] : vector<128xi1>, vector<128xi16>
func.func @tail_padding_non_pattern_prefix(%arg0: memref<200x1xi8, strided<[16, 1]>, #hivm.address_space<ub>>) -> vector<128xi16> attributes {hivm.vector_function} {
  %c0 = arith.constant 0 : index
  %cst = arith.constant dense<"0x00002000400060008000A000C000E00000012001400160018001A001C001E00100022002400260028002A002C002E00200032003400360038003A003C003E00300042004400460048004A004C004E00400052005400560058005A005C005E00500062006400660068006A006C006E00600072007400760078007A007C007E00700082008400860088008A008C008E00800092009400960098009A009C009E009000A200A400A600A800AA00AC00AE00A000B200B400B600B800BA00BC00BE00B000C200C400C600C0000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000"> : vector<128xi16>
  %mask = ave.hir.pge <ALL> : vector<128xi1>
  %0 = ave.hir.vgather %arg0[%c0, %c0] [%cst], %mask : memref<200x1xi8, strided<[16, 1]>, #hivm.address_space<ub>>, vector<128xi16>, vector<128xi1> into vector<128xi16>
  return %0 : vector<128xi16>
}

// -----

// DTS2026110462202: arith.fptosi carries no round_mode and must truncate
// toward zero (IEEE 754 / C semantics). The default lowering round mode is
// TRUNC, not ROUND, so 1.75 lowers as 1 rather than 2.
// CHECK-LABEL: @fptosi_f16_to_i32_no_round_mode_defaults_trunc
// CHECK: ave.hir.vfptosi %{{.*}}, <trunc>, %{{.*}} : vector<64xf16>, vector<64xi1>, vector<64xi32>
func.func @fptosi_f16_to_i32_no_round_mode_defaults_trunc(%arg0: memref<64xf16, #hivm.address_space<ub>>, %arg1: memref<64xi32, #hivm.address_space<ub>>) attributes {hivm.func_core_type = #hivm.func_core_type<AIV>, hivm.vector_function} {
  %c0 = arith.constant 0 : index
  %mask = ave.hir.pge <ALL> : vector<64xi1>
  %0 = ave.hir.vload <NORM> %arg0[%c0] : memref<64xf16, #hivm.address_space<ub>> into vector<64xf16>
  %1 = arith.fptosi %0 : vector<64xf16> to vector<64xi32>
  ave.hir.masked_store <NORM_B32> %arg1[%c0], %mask, %1 : memref<64xi32, #hivm.address_space<ub>>, vector<64xi1>, vector<64xi32>
  return
}

// -----

// An explicit round_mode on the arith.fptosi is still honored (not overridden).
// CHECK-LABEL: @fptosi_f16_to_i32_explicit_round_is_honored
// CHECK: ave.hir.vfptosi %{{.*}}, <round>, %{{.*}} : vector<64xf16>, vector<64xi1>, vector<64xi32>
func.func @fptosi_f16_to_i32_explicit_round_is_honored(%arg0: memref<64xf16, #hivm.address_space<ub>>, %arg1: memref<64xi32, #hivm.address_space<ub>>) attributes {hivm.func_core_type = #hivm.func_core_type<AIV>, hivm.vector_function} {
  %c0 = arith.constant 0 : index
  %mask = ave.hir.pge <ALL> : vector<64xi1>
  %0 = ave.hir.vload <NORM> %arg0[%c0] : memref<64xf16, #hivm.address_space<ub>> into vector<64xf16>
  %1 = arith.fptosi %0 {round_mode = #hfusion.round_mode<round>} : vector<64xf16> to vector<64xi32>
  ave.hir.masked_store <NORM_B32> %arg1[%c0], %mask, %1 : memref<64xi32, #hivm.address_space<ub>>, vector<64xi1>, vector<64xi32>
  return
}

// -----

// arith.fptoui without round_mode must also default to TRUNC toward zero.
// CHECK-LABEL: @fptoui_f16_to_i16_no_round_mode_defaults_trunc
// CHECK: ave.hir.vfptoui %{{.*}}, <trunc>, false, <part_even>, %{{.*}} : vector<64xf16>, vector<64xi1>, vector<64xi16>
func.func @fptoui_f16_to_i16_no_round_mode_defaults_trunc(%arg0: memref<64xf16, #hivm.address_space<ub>>, %arg1: memref<64xi16, #hivm.address_space<ub>>) attributes {hivm.func_core_type = #hivm.func_core_type<AIV>, hivm.vector_function} {
  %c0 = arith.constant 0 : index
  %mask = ave.hir.pge <ALL> : vector<64xi1>
  %0 = ave.hir.vload <NORM> %arg0[%c0] : memref<64xf16, #hivm.address_space<ub>> into vector<64xf16>
  %1 = arith.fptoui %0 : vector<64xf16> to vector<64xi16>
  ave.hir.masked_store <NORM_B16> %arg1[%c0], %mask, %1 : memref<64xi16, #hivm.address_space<ub>>, vector<64xi1>, vector<64xi16>
  return
}

// -----

// Equal-bitwidth arith.fptosi (f32 -> i32) is the common (int)x path and the
// direct DTS2026110462202 reproduction case. It lowers through the
// equal-bitwidth branch (a distinct create<VFFpToSIntOp> site from the f16->i32
// case above), so it must be covered separately: without round_mode it must
// still default to TRUNC, not ROUND.
// CHECK-LABEL: @fptosi_f32_to_i32_no_round_mode_defaults_trunc
// CHECK: ave.hir.vfptosi %{{.*}}, <trunc>, %{{.*}} : vector<64xf32>, vector<64xi1>, vector<64xi32>
func.func @fptosi_f32_to_i32_no_round_mode_defaults_trunc(%arg0: memref<64xf32, #hivm.address_space<ub>>, %arg1: memref<64xi32, #hivm.address_space<ub>>) attributes {hivm.func_core_type = #hivm.func_core_type<AIV>, hivm.vector_function} {
  %c0 = arith.constant 0 : index
  %mask = ave.hir.pge <ALL> : vector<64xi1>
  %0 = ave.hir.vload <NORM> %arg0[%c0] : memref<64xf32, #hivm.address_space<ub>> into vector<64xf32>
  %1 = arith.fptosi %0 : vector<64xf32> to vector<64xi32>
  ave.hir.masked_store <NORM_B32> %arg1[%c0], %mask, %1 : memref<64xi32, #hivm.address_space<ub>>, vector<64xi1>, vector<64xi32>
  return
}
