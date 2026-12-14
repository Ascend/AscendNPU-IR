add_bishengir_dialect_library(BiShengIRScheduleDialect
  Schedule.cpp

  DEPENDS
  BiShengIRScheduleIncGen

  LINK_LIBS PUBLIC
  MLIRArithDialect
  MLIRIR
  MLIRLoopLikeInterface
  MLIRSideEffectInterfaces
  MLIRViewLikeInterface
)
