add_bishengir_dialect_library(MLIRAVEDialect
  HIVMAVE.cpp
  HIVMAVEOps.cpp
  ComputeOffset.cpp

  ADDITIONAL_HEADER_DIRS
  ${MLIR_MAIN_INCLUDE_DIR}/bishengir/Dialect/HIVMAVE

  DEPENDS
  MLIRAVEIncGen
  MLIRAVEEnumsIncGen
  MLIRAVEAttributesIncGen
  MLIRAVEOpsIncGen
  MLIRAVETypesIncGen
  BiShengIRHIVMEnumsIncGen
  BiShengIRHIVMAttributesIncGen

  LINK_LIBS PUBLIC
  BiShengIRHIVMDialect
  BiShengIRHACCUtils
  MLIRArithDialect
  MLIRDestinationStyleOpInterface
  MLIRLinalgDialect
  MLIRLLVMDialect
  MLIRMathDialect
  MLIRMemRefDialect
  BiShengIRMemRefDialect
  BiShengIRMemRefExtDialect
  MLIRSideEffectInterfaces
  MLIRSCFDialect
  MLIRVectorDialect
  MLIRTransformUtils
  MLIRViewLikeInterface
  BiShengIRDialectUtils
)
