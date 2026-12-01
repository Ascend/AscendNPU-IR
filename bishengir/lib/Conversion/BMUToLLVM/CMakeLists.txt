add_bishengir_conversion_library(BiShengIRBMUToLLVM
  BMUToLLVM.cpp

  ADDITIONAL_HEADER_DIRS
  ${MLIR_MAIN_INCLUDE_DIR}/bishengir/Conversion/BMUToLLVM

  DEPENDS
  BiShengIRBMUIncGen
  BiShengIRBMUOpsIncGen
  BiShengIRBMUIntrinOpsIncGen

  LINK_LIBS PUBLIC
  BiShengIRBMUDialect
  BiShengIRHACCUtils
  BiShengIRHIVMDialect
  MLIRLLVMDialect
  MLIRLLVMCommonConversion
)
