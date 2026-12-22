add_bishengir_dialect_library(BiShengIRArithExtDialect
  ArithExtOps.cpp
  ArithExtDialect.cpp

  ADDITIONAL_HEADER_DIRS
  ${MLIR_MAIN_INCLUDE_DIR}/bishengir/Dialect/ArithExt

  DEPENDS
  BiShengIRArithExtOpsIncGen

  LINK_LIBS PUBLIC
  MLIRIR
  MLIRArithDialect
  MLIRUBDialect
  MLIRSideEffectInterfaces
  MLIRSupport
)
