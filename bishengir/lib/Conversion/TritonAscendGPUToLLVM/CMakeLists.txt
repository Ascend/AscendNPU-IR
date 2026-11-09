add_bishengir_conversion_library(TritonAscendGPUToLLVM
  PARTIAL_SOURCES_INTENDED
  TritonOpToDPX.cpp
  LoadStoreOpToLLVM.cpp
  DotOpToLLVM.cpp
  DotOpToLLVM/FMA.cpp
  DotOpToLLVM/FMADotUtility.cpp
  DebugOpToLLVM.cpp
  ReduceOpToLLVM.cpp
  SharedMemorySwizzle.cpp
  TargetInfo.cpp
  TritonAscendGPUToLLVMPass.cpp
  ElementwiseOpToLLVM.cpp
  FractalMemoryOpToLLVM.cpp
  SinkDPXLoadPass.cpp
  ${LLVM_EXTERNAL_TRITON_SOURCE_DIR}/lib/Conversion/TritonGPUToLLVM/MemoryOpToLLVM.cpp

  DEPENDS
  BiShengIRConversionPassIncGen
  TritonAscendGPUToLLVMPassIncGen

  LINK_LIBS PUBLIC
  BiShengIRHACCUtils
  MLIRArithDialect
  BiShengIRDialectUtils
  MLIRIR
  MLIRPass
  MLIRSupport
  MLIRSCFDialect
  MLIRLLVMDialect
  BiShengIRAscendDPXDialect
  BiShengIRTritonExtIR
  TritonAnalysis
  TritonGPUToLLVM
)
