add_bishengir_conversion_library(BiShengIRWaitPrevTaskToHIVM
  WaitPrevTaskToHIVM.cpp

  ADDITIONAL_HEADER_DIRS
  ${BISHENGIR_MAIN_INCLUDE_DIR}/bishengir/Conversion/WaitPrevTaskToHIVM

  DEPENDS
  BiShengIRConversionPassIncGen

  LINK_COMPONENTS
  Core

  LINK_LIBS PUBLIC
  BiShengIRHIVMDialect
  MLIRArithDialect
  MLIRFuncDialect
  MLIRRewrite
  MLIRPass
  MLIRTransforms
)
