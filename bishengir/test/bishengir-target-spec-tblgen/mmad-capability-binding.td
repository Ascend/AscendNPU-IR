// clang-format off
// RUN: bishengir-target-spec-tblgen -gen-mmad-capability-binding %s \
// RUN:   -I %bishengir_src_root/include -I %mlir_src_root/include \
// RUN:   -I %llvm_src_root/include | FileCheck %s
// clang-format on

include "bishengir/Dialect/HIVM/IR/Capability/Cube/Mmad/MmadCapabilityBinding.td"

// CHECK: class BatchMmadCapabilityRequestBuilder
// CHECK: class MmadCapabilityRequestBuilder
// CHECK: static MmadCapabilityRequestBuilder create(
// Optional bias is filled with f32 / L1 when the operand is absent.
// CHECK: ::mlir::Float32Type::get(op->getContext())
// CHECK: ::mlir::hivm::AddressSpace::L1
// CHECK: class MmadMxCapabilityRequestBuilder
// Missing formats use the placeholder for unformatted FP8 rows.
// CHECK-COUNT-2: return ::mlir::hivm::absentMmadMxFormat()
// The packed formats determine how many logical elements real_k covers.
// CHECK: ::mlir::hivm::isMmadMxKMultipleOf64(*cst,
// CHECK-SAME: ::mlir::getElementTypeOrSelf(op.getA().getType()), op.getLhsFormat())
// CHECK: visitBoundCapabilityOps
// CHECK: struct CapabilityCatalogue
