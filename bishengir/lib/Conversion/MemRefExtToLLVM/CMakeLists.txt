add_bishengir_conversion_library(BiShengIRMemRefExtToLLVM
  MemRefExtToLLVM.cpp

  ADDITIONAL_HEADER_DIRS
  ${BISHENGIR_MAIN_INCLUDE_DIR}/bishengir/Conversion/MemRefExtToLLVM

  DEPENDS
  BiShengIRConversionPassIncGen

  LINK_LIBS PUBLIC
  BiShengIRHIVMDialect
  BiShengIRMemRefExtDialect
  MLIRLLVMCommonConversion
  MLIRLLVMDialect
  MLIRPass
  MLIRTransformUtils
)
