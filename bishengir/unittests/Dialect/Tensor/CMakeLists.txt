add_bishengir_unittest(BiShengIRRankGrowthAnalysisTests
  RankGrowthAnalysisTest.cpp
)

target_link_libraries(BiShengIRRankGrowthAnalysisTests PRIVATE
  BiShengIRTensorTransforms
  MLIRFuncDialect
  MLIRParser
  MLIRIR
  MLIRTensorDialect
)
