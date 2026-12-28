add_bishengir_dialect_library(BiShengIRScheduleDialect
  Schedule.cpp

  DEPENDS
  BiShengIRScheduleIncGen

  LINK_LIBS PUBLIC
  BiShengIRAnnotationDialect
  BiShengIRMemRefExtDialect
  MLIRArithDialect
  MLIRDestinationStyleOpInterface
  MLIRIR
  MLIRLoopLikeInterface
  MLIRMemRefDialect
  MLIRSideEffectInterfaces
  MLIRViewLikeInterface
)
