file(GLOB Mix_PASSES CONFIGURE_DEPENDS
     ${CMAKE_CURRENT_SOURCE_DIR}/V2/*.cpp)
file(GLOB ALIGN_BUFFER ${CMAKE_CURRENT_SOURCE_DIR}/AlignBuffer/*.cpp)
file(GLOB BUBBLE_UP_EXTRACT_SLICE CONFIGURE_DEPENDS
     ${CMAKE_CURRENT_SOURCE_DIR}/BubbleUpExtractSlice/*.cpp)
file(GLOB GRAPH_SYNC_CONFLICT_SOLVER CONFIGURE_DEPENDS
     ${CMAKE_CURRENT_SOURCE_DIR}/GraphSyncSolver/*.cpp)
file(GLOB INTRACORE_BUF_GSS CONFIGURE_DEPENDS
     ${CMAKE_CURRENT_SOURCE_DIR}/GraphSyncSolver/IntraCoreBufGSS/*.cpp)
file(GLOB INJECT_SYNC ${CMAKE_CURRENT_SOURCE_DIR}/InjectSync/*.cpp)
file(GLOB INSERT_LOAD_STORE_FOR_MIX_CV ${CMAKE_CURRENT_SOURCE_DIR}/InsertLoadStoreForMixCV/*.cpp)
file(GLOB NDDMA CONFIGURE_DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/NDDMA/*.cpp)
file(GLOB TILING ${CMAKE_CURRENT_SOURCE_DIR}/Tiling/*.cpp)
file(GLOB NORMALIZE ${CMAKE_CURRENT_SOURCE_DIR}/regbase/Normalize/*.cpp)
file(GLOB SMS_ALG_UTILS CONFIGURE_DEPENDS
     ${CMAKE_CURRENT_SOURCE_DIR}/../Utils/PipeSchedule/Alg/Sms/*.cpp)
file(GLOB MS_COST_MODEL_UTILS CONFIGURE_DEPENDS
     ${CMAKE_CURRENT_SOURCE_DIR}/../Utils/PipeSchedule/CostModel/*.cpp)
file(GLOB MS_UTILS CONFIGURE_DEPENDS
     ${CMAKE_CURRENT_SOURCE_DIR}/../Utils/PipeSchedule/*.cpp)
set(TILE_AND_BIND_SUB_BLOCK
    ${CMAKE_CURRENT_SOURCE_DIR}/TileAndBindSubBlock/Helper.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/TileAndBindSubBlock/TileUtils.cpp)
file(GLOB PARTITION_AND_BIND_SUB_BLOCK CONFIGURE_DEPENDS
     ${CMAKE_CURRENT_SOURCE_DIR}/PartitionAndBindSubBlock/*.cpp)
file(GLOB BUFFER_POOL CONFIGURE_DEPENDS
     ${CMAKE_CURRENT_SOURCE_DIR}/BufferPool/*.cpp)
file(GLOB PIPELINE_V2 CONFIGURE_DEPENDS
     ${CMAKE_CURRENT_SOURCE_DIR}/PipelineV2/*.cpp)
file(GLOB PLAN_MEMORY CONFIGURE_DEPENDS
     ${CMAKE_CURRENT_SOURCE_DIR}/PlanMemory/*.cpp)

set(HIVM_VECTORIZE_SEQUENCE_FILE "${CMAKE_CURRENT_SOURCE_DIR}/HIVMVectorize/Sequences/HIVMVectorize.mlir")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${HIVM_VECTORIZE_SEQUENCE_FILE}")
file(READ "${HIVM_VECTORIZE_SEQUENCE_FILE}" HIVM_VECTORIZE_SEQUENCE)
string(REPLACE "\\" "\\\\" HIVM_VECTORIZE_SEQUENCE "${HIVM_VECTORIZE_SEQUENCE}")
string(REPLACE "\"" "\\\"" HIVM_VECTORIZE_SEQUENCE "${HIVM_VECTORIZE_SEQUENCE}")
string(REPLACE "\n" "\\n\"\n    \"" HIVM_VECTORIZE_SEQUENCE "${HIVM_VECTORIZE_SEQUENCE}")
set(HIVM_VECTORIZE_SEQUENCE "\"${HIVM_VECTORIZE_SEQUENCE}\"")
configure_file(HIVMVectorize/HIVMVectorize.inc.in HIVMVectorize/HIVMVectorize.inc @ONLY)

add_bishengir_dialect_library(BiShengIRHIVMTransforms
  PromoteL1Gather.cpp
  OptimizeRowLoads.cpp
  LoopInvariantCodeMotion.cpp
  ${Mix_PASSES}
  ${ALIGN_BUFFER}
  ${BUBBLE_UP_EXTRACT_SLICE}
  ${GRAPH_SYNC_CONFLICT_SOLVER}
  ${INTRACORE_BUF_GSS}
  ${INJECT_SYNC}
  ${INSERT_LOAD_STORE_FOR_MIX_CV}
  ${NDDMA}
  ${TILING}
  ${TILE_AND_BIND_SUB_BLOCK}
  ${PARTITION_AND_BIND_SUB_BLOCK}
  ${PIPELINE_V2}
  ${BUFFER_POOL}
  ${PLAN_MEMORY}
  ${NORMALIZE}
  ${SMS_ALG_UTILS}
  ${MS_COST_MODEL_UTILS}
  ${MS_UTILS}
  AddFFTSToSyncBlockSetOp.cpp
  AllocExtraBuffer.cpp
  AllocToAlloca.cpp
  AnnotateVFAlias.cpp
  AutoBlockifyParallelLoop.cpp
  AutoInferBufferSize.cpp
  BmuLayout.cpp
  BmuPlan.cpp
  BmuPlan/MemberAnalysis.cpp
  BmuPlan/UbRegionPlanner.cpp
  BindSyncBlockLockArg.cpp
  BindWorkSpaceArg.cpp
  BufferizableOpInterfaceImpl.cpp
  CloneTensorEmpty.cpp
  ComposeCollapseExpand.cpp
  ComposeMemRefViews.cpp
  ConstantizeBufferSize.cpp
  ConvertAndVerifyCopy.cpp
  DecomposeAllocTensorCopy.cpp
  ConvertNonContiguousReshapeToCopy.cpp
  ConvertToHIVMOp.cpp
  InferBufferSizeFromSlice.cpp
  InsertAnchorsAndBackup.cpp
  ConvertLayout/ShapeConversion/ConvertLayoutToFractalsUtils.cpp
  ConvertLayout/ShapeConversion/ConvertLayoutFromFractalsUtils.cpp
  ConvertLayout/ShapeConversion/ConvertLayoutOffsetUtils.cpp
  ConvertLayout/CombineOptimizedConvertLayout.cpp
  ConvertLayout/ConvertLayoutToTranspose.cpp
  ConvertLayout/ConvertLayoutUtils.cpp
  ConvertLayout/HoistConvertLayout.cpp
  ConvertLayout/InsertConvertLayout.cpp
  ConvertLayout/Propagate/PropagateConvertLayout.cpp
  ConvertLayout/Propagate/PropagateConvertLayoutElementwise.cpp
  ConvertLayout/Propagate/PropagateConvertLayoutScfIf.cpp
  ConvertLayout/Propagate/PropagateConvertLayoutScfFor.cpp
  ConvertLayout/Propagate/PropagateConvertLayoutScfWhile.cpp
  ConvertLayout/Propagate/PropagateConvertLayoutExtractSlice.cpp
  ConvertLayout/Propagate/PropagateConvertLayoutInsertSlice.cpp
  ConvertLayout/Propagate/PropagateConvertLayoutVBrc.cpp
  MarkPreAllocation.cpp
  MarkPreloadBuffers.cpp
  CreatePreload.cpp
  PeelPreload.cpp
  CVPipelining.cpp
  EnableHIVMCCompatiblePrint.cpp
  EnableMultiBuffer.cpp
  FinalizeProtonScopes.cpp
  FlattenModule.cpp
  FlattenOps.cpp
  HIVMAggregatedDecomposeOp.cpp
  HIVMGuardStoreAlignment.cpp
  HIVMBubbleUpExtractSlice.cpp
  HIVMDecomposeOp.cpp
  HIVMInlineOTFLoadStore.cpp
  HIVMLowerToLoops.cpp
  HIVMMapForallToBlocks.cpp
  HIVMOptFuncOutput.cpp
  HIVMOptSinglePoint.cpp
  HIVMVectorize.cpp
  HIVMVectorizeBuffers.cpp
  HIVMVectorizeLowering.cpp
  HoistTightlyCoupledAlloc.cpp
  InferFuncCoreType.cpp
  InferHIVMDataLayout.cpp
  MaterializeL12L0Layout.cpp
  InferHIVMMemScope.cpp
  InferVFMode.cpp
  InferSimtVFMemEffect.cpp
  InferSimtVFMemScopeHint.cpp
  InitEntryKernel.cpp
  InjectBlockSync.cpp
  CacheModuleTarget.cpp
  FixpipeCapabilityQuery.cpp
  FixpipeUtils.cpp
  InlineFixpipe/InlineFixpipe.cpp
  InlineFixpipe/InlineFixpipeFallback.cpp
  InlineFixpipe/InlineFixpipeFusion.cpp
  InlineFixpipe/InlineFixpipeUtils.cpp
  InsertFixpipe.cpp
  InlineLoadCopy.cpp
  InlineOTFBroadcast.cpp
  InlineVFScope.cpp
  InsertAllocBasePlaceholder.cpp
  InsertCVTightCoupledBuffer.cpp
  InsertMemSemanticForSimtVF.cpp
  InsertFreeLockVarBeforeReturn.cpp
  InsertInferSyncBlockLockNumAndInitFunc.cpp
  InsertInferTaskTypeFunc.cpp
  InsertInferVFModeFunc.cpp
  InsertInferWorkSpaceSizeFunc.cpp
  InsertInitAndFinishForDebug.cpp
  InsertLoadStoreForMixCV.cpp
  InsertLoadStoreForScalar.cpp
  InsertNZ2NDForDebug.cpp
  InsertL12UBForDebug.cpp
  InsertWorkSpaceForMixCV.cpp
  LegalizeBoolForSimtVF.cpp
  LegalizeForLLVMExport.cpp
  LiftLowestStride.cpp
  LiftZeroRank.cpp
  LowerCreateSyncBlockLock.cpp
  LowerMultiBufferCounter.cpp
  MarkDisableLoad.cpp
  MarkMatmulRowCollapses.cpp
  MarkMultiBuffer.cpp
  MarkSimtScopeNoInline.cpp
  MarkSyncBlockLockWithSubblock.cpp
  HIVMCanonicalizationPipeline.cpp
  MarkRealCoreType.cpp
  MarkTightlyCoupledBuffer.cpp
  MaterializeSimtVFMemScope.cpp
  MergeSamePreloadScopes.cpp
  NormalizeBitwiseSelect.cpp
  NormalizeConvOps.cpp
  NormalizeMatmul.cpp
  NormalizeMatmul/FoldTransposeIntoMatmul.cpp
  NormalizeTmpBufferInVf.cpp
  OptimizeTransposePlacement/OptimizeTransposePlacement.cpp
  OptimizeTransposePlacement/RootReachability.cpp
  OptimizeTransposePlacement/Utils.cpp
  OutlineAllocInVF.cpp
  OutlineCopyInVF.cpp
  RecognizeDeinterleaveOp.cpp
  RecognizeDiscontiguousStore.cpp
  ReduceRankSubview.cpp
  RemoveHIVMDataLayoutAnnotation.cpp
  RemoveCopyOps.cpp
  SetBufferSize.cpp
  PrefetchMmadInputs.cpp
  RepositionPreloadWork.cpp
  SinkOpToConsumerInLoop.cpp
  SinkScalarReadback.cpp
  SIMTVFSubTiling.cpp
  SplitKernelUtils.cpp
  SplitSimtModule.cpp
  SplitMixedIfConditionals.cpp
  SplitMixKernel.cpp
  SyncBlockHoisting.cpp
  TcbPoolOpInsertion.cpp
  TcbPoolPlan.cpp
  TileAndBindSubBlock.cpp
  TileBatchMMIntoLoop.cpp
  TileCubeVectorLoop.cpp
  TightlyCoupledBufferUtils.cpp
  TritonGlobalKernelArgsToHIVMOp.cpp
  UnitFlagInfoBase.cpp
  VerifyCapability.cpp
  VFOperandSubstitution.cpp
  AnalyzeArithVectorMask.cpp
  WriteBackShared.cpp
  ADDITIONAL_HEADER_DIRS
  ${MLIR_MAIN_INCLUDE_DIR}/bishengir/Dialect/HIVM/Transforms
  ${MLIR_MAIN_INCLUDE_DIR}/bishengir/Dialect/HIVM/Utils
  ${MLIR_MAIN_INCLUDE_DIR}/bishengir/Dialect/Symbol

  DEPENDS
  BiShengIRHIVMTransformsIncGen
  BiShengIRNPUArchitectureFeaturesIncGen
  BiShengIRMmadCapabilityIncGen
  BiShengIRMmadCapabilityBindingIncGen
  BiShengIRFixpipeCapabilityIncGen
  BiShengIRFixpipeCapabilityBindingIncGen
  BiShengIRCubeLoadCapabilityIncGen
  BiShengIRCubeLoadCapabilityBindingIncGen
  BiShengIRSyncCapabilityIncGen
  BiShengIRSyncCapabilityBindingIncGen

  LINK_LIBS PUBLIC
  BiShengIRArithTransforms
  BiShengIRVectorTransforms
  TritonIR
  MLIRAffineDialect
  MLIRAffineTransforms
  MLIRAnalysis
  MLIRArithValueBoundsOpInterfaceImpl
  MLIRValueBoundsOpInterface
  MLIRArithDialect
  MLIRArithUtils
  BiShengIRAnnotationDialect
  MLIRBufferizationDialect
  MLIRBufferizationTransforms
  MLIRBufferizationTransformOps
  MLIRDestinationStyleOpInterface
  MLIRDialectUtils
  BiShengIRBMUDialect
  BiShengIRHACCUtils
  BiShengIRHACCDialect
  BiShengIRNPUMmadCapability
  BiShengIRNPUFixpipeCapability
  BiShengIRNPUSyncCapability
  BiShengIRHIVMAnalysis
  BiShengIRHIVMDialect
  BiShengIRHIVMVectorizeTransformOps
  BiShengIRMathExtDialect
  BiShengIRScopeDialect
  MLIRIR
  MLIRLinalgDialect
  MLIRLinalgTransforms
  MLIRLinalgUtils
  MLIRLLVMCommonConversion
  MLIRLLVMDialect
  MLIRMathDialect
  MLIRMemRefDialect
  MLIRMemRefTransforms
  MLIRParser
  MLIRTransformDialect
  MLIRTransformDialectTransforms
  MLIRVectorDialect
  BiShengIRMemRefExtDialect
  BiShengIRDialectUtils
  BiShengIRTransform
  )
