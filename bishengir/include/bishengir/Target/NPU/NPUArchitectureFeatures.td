//===- NPUArchitectureFeatures.td - NPU features ---------*- tablegen -*-===//
//
// Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//    http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
//
//===----------------------------------------------------------------------===//

#ifndef BISHENGIR_TARGET_NPU_NPUARCHITECTUREFEATURES_TD
#define BISHENGIR_TARGET_NPU_NPUARCHITECTUREFEATURES_TD

include "bishengir/Target/NPU/NPUArchitectureFeatureBase.td"

//===----------------------------------------------------------------------===//
// Execution model
//===----------------------------------------------------------------------===//

// Describes how Vector compute instructions access their data operands. This
// is independent of Cube/Vector core organization and data-exchange paths.
def ExecutionModelFeature : EnumArchitectureFeature<"ExecutionModel">;

// Vector compute instructions read and write data directly in on-chip Unified
// Buffer (UB), without an explicit vector-register load/compute/store sequence.
def MemBased : EnumArchitectureFeatureValue<ExecutionModelFeature, "MemBased">;

// Vector compute instructions operate on vector registers. Explicit vector
// loads and stores transfer data between those registers and UB.
def RegBased : EnumArchitectureFeatureValue<ExecutionModelFeature, "RegBased">;

//===----------------------------------------------------------------------===//
// Cube/Vector core organization
//===----------------------------------------------------------------------===//

// Describes whether Cube and Vector execution units share Scalar control.
// This does not describe the data paths available between the units.
def CubeVectorModeFeature : EnumArchitectureFeature<"CubeVectorMode">;

// Cube and Vector units belong to a coupled core and share a Scalar control
// unit for instruction dispatch.
def Coupled : EnumArchitectureFeatureValue<CubeVectorModeFeature, "Coupled">;

// Cube and Vector reside in separate cores, each with its own Scalar control
// unit for instruction dispatch.
def Separated
    : EnumArchitectureFeatureValue<CubeVectorModeFeature, "Separated">;

//===----------------------------------------------------------------------===//
// Cube/Vector data exchange
//===----------------------------------------------------------------------===//

// Describes hardware paths for exchanging data between Cube-side and
// Vector-side storage, independently of whether the units share a core.
// This does not select a compiler pipeline or synchronization mechanism.
// Individual transfer legality still depends on Op/type/layout/attribute
// constraints.
def CubeVectorDataExchangeFeature
    : EnumArchitectureFeature<"CubeVectorDataExchange">;

// Data exchange requires staging through global memory (GM); no direct
// on-chip Cube/Vector data-exchange path is available.
def GlobalMemoryOnly
    : EnumArchitectureFeatureValue<CubeVectorDataExchangeFeature,
                                   "GlobalMemoryOnly">;

// Direct on-chip exchange is available through UB <-> L1 and Fixpipe -> UB
// paths, without staging through GM. Exchange through GM remains possible.
def OnChipSupported
    : EnumArchitectureFeatureValue<CubeVectorDataExchangeFeature,
                                   "OnChipSupported">;

// SIMT execution is independent of the vector register model. In particular,
// dav-m300 uses registers but cannot execute SIMT kernels.
def SIMTSupportFeature : EnumArchitectureFeature<"SIMTSupport">;
def SIMTSupported
    : EnumArchitectureFeatureValue<SIMTSupportFeature, "Supported">;
def SIMTUnsupported
    : EnumArchitectureFeatureValue<SIMTSupportFeature, "Unsupported">;

// Determines when ordinary matmul consumes input transposes. MMAD MX always
// needs its transpose flags during conversion.
def MatmulTransposeFoldingFeature
    : EnumArchitectureFeature<"MatmulTransposeFolding">;
def FoldDuringConversion
    : EnumArchitectureFeatureValue<MatmulTransposeFoldingFeature,
                                   "DuringConversion">;
def FoldDuringNormalization
    : EnumArchitectureFeatureValue<MatmulTransposeFoldingFeature,
                                   "DuringNormalization">;

// Whether vector arithmetic and reductions preserve unsigned operands.
def VectorIntegerModeFeature : EnumArchitectureFeature<"VectorIntegerMode">;
def VectorIntegerModeSignedOnly
    : EnumArchitectureFeatureValue<VectorIntegerModeFeature, "SignedOnly">;
def VectorIntegerModeSignedAndUnsigned
    : EnumArchitectureFeatureValue<VectorIntegerModeFeature, "SignedAndUnsigned">;

// Whether indexed reductions can consume caller indices or return positions.
def VectorReductionIndicesFeature : EnumArchitectureFeature<"VectorReductionIndices">;
def VectorReductionIndicesSupplied
    : EnumArchitectureFeatureValue<VectorReductionIndicesFeature, "Supplied">;
def VectorReductionIndicesPositional
    : EnumArchitectureFeatureValue<VectorReductionIndicesFeature, "Positional">;

// Gather templates available after vectorization.
def VectorGatherFeature : EnumArchitectureFeature<"VectorGather">;
def VectorGatherLastAxis
    : EnumArchitectureFeatureValue<VectorGatherFeature, "LastAxis">;
def VectorGatherUnavailable
    : EnumArchitectureFeatureValue<VectorGatherFeature, "Unavailable">;
def VectorGatherSIMT
    : EnumArchitectureFeatureValue<VectorGatherFeature, "SIMT">;

// Extended scans provide cumulative extrema and compensated sums.
def VectorScanFeature : EnumArchitectureFeature<"VectorScan">;
def VectorScanBasic
    : EnumArchitectureFeatureValue<VectorScanFeature, "Basic">;
def VectorScanExtended
    : EnumArchitectureFeatureValue<VectorScanFeature, "Extended">;

// Compiler default when the caller leaves the HIVM pipeline unspecified.
def DefaultHIVMPipelineFeature : EnumArchitectureFeature<"DefaultHIVMPipeline">;
def HIVMPipelineV1
    : EnumArchitectureFeatureValue<DefaultHIVMPipelineFeature, "V1">;
def HIVMPipelineV2
    : EnumArchitectureFeatureValue<DefaultHIVMPipelineFeature, "V2">;

// Explicit L2 cache fields on GM-to-UB and UB-to-GM DMA transfers.
def DmaL2CacheControlFeature : EnumArchitectureFeature<"DmaL2CacheControl">;
def DmaL2CacheSupported
    : EnumArchitectureFeatureValue<DmaL2CacheControlFeature, "Supported">;
def DmaL2CacheUnsupported
    : EnumArchitectureFeatureValue<DmaL2CacheControlFeature, "Unsupported">;

//===----------------------------------------------------------------------===//
// Architecture feature profiles
//===----------------------------------------------------------------------===//

def Dav_C220FeatureProfile
    : ArchitectureFeatureProfile<Dav_C220, [MemBased, Separated,
                                            GlobalMemoryOnly, HIVMPipelineV1,
                                            DmaL2CacheUnsupported,
                                            SIMTUnsupported,
                                            FoldDuringConversion,
                                            VectorIntegerModeSignedOnly,
                                            VectorReductionIndicesSupplied,
                                            VectorGatherLastAxis,
                                            VectorScanBasic]>;
def Dav_M300FeatureProfile
    : ArchitectureFeatureProfile<Dav_M300, [RegBased, Coupled, OnChipSupported,
                                            HIVMPipelineV1,
                                            DmaL2CacheUnsupported,
                                            SIMTUnsupported,
                                            FoldDuringNormalization,
                                            VectorIntegerModeSignedAndUnsigned,
                                            VectorReductionIndicesPositional,
                                            VectorGatherUnavailable,
                                            VectorScanBasic]>;
def Dav_C310FeatureProfile
    : ArchitectureFeatureProfile<Dav_C310, [RegBased, Separated,
                                            OnChipSupported, HIVMPipelineV1,
                                            DmaL2CacheSupported,
                                            SIMTSupported,
                                            FoldDuringNormalization,
                                            VectorIntegerModeSignedAndUnsigned,
                                            VectorReductionIndicesPositional,
                                            VectorGatherSIMT,
                                            VectorScanExtended]>;
// dav-920r1 (Ascend960 / A6) follows the dav-c310 reg-based lineage: vector
// register execution model, separated Cube/Vector cores, and on-chip
// Cube/Vector data exchange paths (UB <-> L1, Fixpipe -> UB).
def Dav_920R1FeatureProfile
    : ArchitectureFeatureProfile<Dav_920R1, [RegBased, Separated,
                                             OnChipSupported, HIVMPipelineV1,
                                             DmaL2CacheUnsupported,
                                             SIMTSupported,
                                             FoldDuringNormalization,
                                             VectorIntegerModeSignedAndUnsigned,
                                             VectorReductionIndicesPositional,
                                             VectorGatherSIMT,
                                             VectorScanExtended]>;

#endif // BISHENGIR_TARGET_NPU_NPUARCHITECTUREFEATURES_TD
