add_bishengir_library(BiShengIRTransform
  AffineMinMaxValueBounds.cpp
  CanonicalizeModule.cpp
  DeadFunctionElimination.cpp
  EliminateSingleIterationScfFor.cpp
  DebugLLVM.cpp
  DebugMemory.cpp
  InjectIR.cpp
  InjectIRInstrumentation.cpp
  ExtendedCanonicalizer.cpp
  FuseReductionIntoLoop.cpp
  LowerPreciseMath.cpp
  LowerToCPUBackend.cpp
  Transforms.cpp

  ADDITIONAL_HEADER_DIRS
  ${MLIR_MAIN_INCLUDE_DIR}/bishengir/Transforms

  DEPENDS
  BiShengIRTransformsPassIncGen

  LINK_LIBS PUBLIC
  MLIRAffineDialect
  MLIRArithDialect
  MLIRMathDialect
  BiShengIRAscendDPXDialect
  BiShengIRMathExtDialect
  BiShengIRArithExtDialect
  BiShengIRHFusionDialect
  MLIRFuncDialect
  MLIRLinalgDialect
  BiShengIRLinalgCanonicalizations
  BiShengIRMemRefDialect
  MLIRSCFDialect
  MLIRTensorDialect
  MLIRAVEDialect
)
