//===- HFusionOps.cpp - Implementation of HFusion Dialect Ops ---*- C++ -*-===//
//
// Copyright (c) Huawei Technologies Co., Ltd. 2025. All rights reserved.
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

#include "bishengir/Config/bishengir-config.h"
#include "bishengir/Dialect/HACC/Utils/Utils.h"
#include "bishengir/Dialect/HFusion/IR/HFusion.h"
#include "bishengir/Dialect/HFusion/IR/HFusionImpl.h"
#include "bishengir/Dialect/HFusion/Utils/Utils.h"
#include "bishengir/Dialect/HIVM/IR/Capability/Cube/Mmad/MmadCapabilityQuery.h"
#include "bishengir/Dialect/MathExt/IR/MathExt.h"
#include "bishengir/Dialect/Utils/Util.h"
#include "mlir/AsmParser/AsmParser.h"
#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Arith/Utils/Utils.h"
#include "mlir/Dialect/Complex/IR/Complex.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/IR/AffineExpr.h"
#include "mlir/IR/Attributes.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/OpDefinition.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/IR/TypeUtilities.h"
#include "mlir/IR/ValueRange.h"
#include "mlir/Support/LLVM.h"

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallSet.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringSet.h"
#include "llvm/ADT/TypeSwitch.h"
#include "llvm/Support/Casting.h"
#include "llvm/Support/ErrorHandling.h"
#include "llvm/Support/FormatVariadic.h"
#include "llvm/Support/MathExtras.h"
#include "llvm/Support/raw_ostream.h"

#include <array>
#include <cmath>
#include <cstdint>
#include <optional>
#include <variant>

#if BSPUB_DAVINCI_BISHENGIR
#include "mlir/Dialect/Linalg/IR/LinalgExtensions.h"
#endif

using namespace mlir;
using namespace mlir::hfusion;

static constexpr llvm::StringLiteral kVgatherDecomposeAttr = "VgatherDecompose";

bool mlir::hfusion::isPositionalIndexOperand(Value indexInput,
                                             int64_t reduceDim) {
  Value current = indexInput;
  int64_t dim = reduceDim;
  // Walk the value-preserving chain of the index operand. Broadcasts are not
  // value-preserving along the broadcast dimensions, so they are checked
  // explicitly instead of being peeled blindly.
  while (Operation *defOp = current.getDefiningOp()) {
    // A make_range carries the position along its (single) axis, so it is
    // positional only when that axis is the reduced one.
    if (defOp->hasAttr("tt.from_make_range")) {
      auto offset = defOp->getAttrOfType<IntegerAttr>("tt.make_range_offset");
      if (!offset || offset.getInt() != 0)
        return false;
      auto type = dyn_cast<ShapedType>(current.getType());
      return type && type.getRank() == 1 && dim == 0;
    }

    if (auto arange = dyn_cast<hfusion::ArangeOp>(defOp)) {
      // The offset is optional and defaults to zero.
      if (Value offsetValue = arange.getOffset()) {
        std::optional<int64_t> offset = getConstantIntValue(offsetValue);
        if (!offset || *offset != 0)
          return false;
      }
      if (!arange.getResultTensor())
        return false;
      auto type = dyn_cast<ShapedType>(current.getType());
      if (!type)
        return false;
      ValueRange strides = arange.getStrides();
      if (dim < 0 || dim >= type.getRank() ||
          static_cast<int64_t>(strides.size()) != type.getRank())
        return false;
      for (auto [i, stride] : llvm::enumerate(strides)) {
        std::optional<int64_t> value = getConstantIntValue(stride);
        if (!value)
          return false;
        if (static_cast<int64_t>(i) == dim ? *value != 1 : *value != 0)
          return false;
      }
      return true;
    }

    if (auto broadcast = dyn_cast<linalg::BroadcastOp>(defOp)) {
      // The tensor is constant along the broadcast dimensions, so it can never
      // carry the position along one of them.
      ArrayRef<int64_t> broadcastDims = broadcast.getDimensions();
      if (llvm::is_contained(broadcastDims, dim))
        return false;
      dim -= llvm::count_if(broadcastDims, [&](int64_t d) { return d < dim; });
      current = broadcast.getInput();
      continue;
    }

    if (auto expand = dyn_cast<tensor::ExpandShapeOp>(defOp)) {
      // Map the reduced axis back through the reassociation. A group spanning
      // several non-unit dims carries a linear index (e.g. 16*i+j), not the
      // position along one axis, so only unit dims may be folded in.
      SmallVector<ReassociationIndices, 4> reassoc =
          expand.getReassociationIndices();
      auto type = dyn_cast<ShapedType>(current.getType());
      if (!type)
        return false;
      int64_t group = -1;
      for (auto [i, indices] : llvm::enumerate(reassoc)) {
        if (!llvm::is_contained(indices, dim))
          continue;
        for (int64_t d : indices)
          if (d != dim && type.getDimSize(d) != 1)
            return false;
        group = static_cast<int64_t>(i);
        break;
      }
      if (group < 0)
        return false;
      dim = group;
      current = expand.getSrc();
      continue;
    }

    if (auto fill = dyn_cast<linalg::FillOp>(defOp)) {
      // A constant index tensor equals the positions only when the constant is
      // zero and the reduced axis holds a single element.
      std::optional<int64_t> constant = getConstantIntValue(fill.value());
      if (!constant || *constant != 0)
        return false;
      auto type = dyn_cast<ShapedType>(current.getType());
      return type && type.hasStaticShape() && dim >= 0 &&
             dim < type.getRank() && type.getDimSize(dim) == 1;
    }
    return false;
  }
  return false;
}

namespace {

//===----------------------------------------------------------------------===//
// Utils for Conv Ops
//===----------------------------------------------------------------------===//

template <size_t Rank>
FailureOr<std::array<int64_t, Rank>>
getConvIntArrayAttr(Attribute attr, StringRef attrName,
                    function_ref<InFlightDiagnostic()> emitError) {
  auto emitInvalidAttr = [&]() {
    emitError() << "`" << attrName << "` must be an integer scalar or a "
                << Rank << "-element integer array";
    return failure();
  };

  if (auto intAttr = dyn_cast<IntegerAttr>(attr)) {
    int64_t value = intAttr.getInt();
    std::array<int64_t, Rank> values;
    values.fill(value);
    return values;
  }

  if (auto denseAttr = dyn_cast<DenseI64ArrayAttr>(attr)) {
    if (denseAttr.size() != Rank)
      return emitInvalidAttr();
    std::array<int64_t, Rank> values;
    for (size_t idx = 0; idx < Rank; ++idx)
      values[idx] = denseAttr[idx];
    return values;
  }

  if (auto arrayAttr = dyn_cast<ArrayAttr>(attr)) {
    if (arrayAttr.size() != Rank)
      return emitInvalidAttr();

    std::array<int64_t, Rank> values;
    for (auto [idx, element] : llvm::enumerate(arrayAttr)) {
      auto intAttr = dyn_cast<IntegerAttr>(element);
      if (!intAttr)
        return emitInvalidAttr();
      values[idx] = intAttr.getInt();
    }
    return values;
  }

  return emitInvalidAttr();
}

enum class Conv2DDim : size_t { H = 0, W = 1 };
enum class Conv3DDim : size_t { D = 0, H = 1, W = 2 };

template <size_t Rank, typename Dim>
FailureOr<int64_t>
getConvIntArrayAttrElement(Attribute attr, StringRef attrName, Dim dim,
                           function_ref<InFlightDiagnostic()> emitError) {
  auto values = getConvIntArrayAttr<Rank>(attr, attrName, emitError);
  if (failed(values))
    return failure();
  return (*values)[static_cast<size_t>(dim)];
}

FailureOr<int64_t>
getConvPaddingAttrElement(Attribute attr, size_t spatialRank,
                          size_t symmetricDim, size_t explicitSide,
                          function_ref<InFlightDiagnostic()> emitError) {
  if (auto intAttr = dyn_cast<IntegerAttr>(attr))
    return intAttr.getInt();

  SmallVector<int64_t, 6> values;
  if (auto denseAttr = dyn_cast<DenseI64ArrayAttr>(attr)) {
    values.append(denseAttr.asArrayRef().begin(), denseAttr.asArrayRef().end());
  } else if (auto arrayAttr = dyn_cast<ArrayAttr>(attr)) {
    values.reserve(arrayAttr.size());
    for (Attribute element : arrayAttr) {
      auto intAttr = dyn_cast<IntegerAttr>(element);
      if (!intAttr) {
        emitError() << "`padding` array elements must be integers";
        return failure();
      }
      values.push_back(intAttr.getInt());
    }
  } else {
    emitError() << "`padding` must be an integer scalar or an integer array";
    return failure();
  }

  if (spatialRank > 1 && values.size() == spatialRank)
    return values[symmetricDim];
  if (values.size() == 2 * spatialRank)
    return values[explicitSide];

  auto diag = emitError();
  diag << "`padding` must be an integer scalar";
  if (spatialRank > 1)
    diag << ", a " << spatialRank << "-element integer array, or a ";
  else
    diag << ", or a ";
  diag << 2 * spatialRank << "-element integer array";
  return failure();
}

LogicalResult checkConvOutputDim(Operation *op, ShapedType inputTy,
                                 ShapedType weightTy, ShapedType outputTy,
                                 int64_t inputDim, int64_t weightDim,
                                 int64_t outputDim, int64_t paddingBegin,
                                 int64_t paddingEnd, int64_t dilation,
                                 int64_t stride, StringRef dimName) {
  if (inputTy.isDynamicDim(inputDim) || weightTy.isDynamicDim(weightDim) ||
      outputTy.isDynamicDim(outputDim))
    return success();

  int64_t inputSize = inputTy.getDimSize(inputDim);
  int64_t weightSize = weightTy.getDimSize(weightDim);
  int64_t expectedOutputSize = (inputSize + paddingBegin + paddingEnd -
                                dilation * (weightSize - 1) - 1) /
                                   stride +
                               1;
  if (outputTy.getDimSize(outputDim) != expectedOutputSize)
    return op->emitOpError()
           << "requires output " << dimName << " to be computed as: "
           << "(inputSize + paddingBegin + paddingEnd - dilation * "
              "(weightSize - 1) - 1) / stride + 1";
  return success();
}

} // namespace

//===----------------------------------------------------------------------===//
// Support for named HFusion ops defined in ods-gen.
//===----------------------------------------------------------------------===//

#ifndef __LLVM_MAJOR_VERSION_22_COMPATIBLE__
using RegionBuilderFn = llvm::function_ref<void(ImplicitLocOpBuilder &, Block &,
                                                ArrayRef<NamedAttribute>)>;
#else
using RegionBuilderFn = llvm::function_ref<void(
    ImplicitLocOpBuilder &, Block &, ArrayRef<NamedAttribute>,
    function_ref<InFlightDiagnostic()>)>;
#endif

/// Fills the region of a structured operation using the provided
/// `regionBuilder`. The method is used by both named structured ops created by
/// ods-gen and by manually defined C++ ops. It is called by both builders and
/// parsers and creates a block with arguments corresponding to the elemental
/// types of `inputTypes` and `outputTypes`. `loc` is attached to the block
/// arguments and used as the implicit location for ops created by
/// `regionBuilder`. All output types are asserted to be ShapedType.
static void fillStructuredOpRegion(OpBuilder &opBuilder, Region &region,
                                   TypeRange inputTypes, TypeRange outputTypes,
                                   ArrayRef<NamedAttribute> attrs, Location loc,
                                   RegionBuilderFn regionBuilder) {
  assert(llvm::all_of(outputTypes,
                      [](Type t) { return llvm::isa<ShapedType>(t); }));

  SmallVector<Type, 8> argTypes;
  SmallVector<Location, 8> argLocs;
  for (auto containers : {inputTypes, outputTypes}) {
    for (auto t : containers) {
      argTypes.push_back(
          isa<MemRefType, RankedTensorType>(t) ? getElementTypeOrSelf(t) : t);

      argLocs.push_back(loc);
    }
  }

  // RAII.
  OpBuilder::InsertionGuard guard(opBuilder);
  Block *body =
      opBuilder.createBlock(&region, /*insertPt=*/{}, argTypes, argLocs);

  opBuilder.setInsertionPointToStart(body);
  ImplicitLocOpBuilder b(loc, opBuilder);
#ifndef __LLVM_MAJOR_VERSION_22_COMPATIBLE__
  regionBuilder(b, *body, attrs);
#else
  regionBuilder(b, *body, attrs,
                [&]() { return mlir::emitError(opBuilder.getUnknownLoc()); });
#endif

  // indexing_maps is an auto-generated method.

  // iterator_types is an auto-generated method.
}

/// Creates a structured operation given `inputs`, `outputs`, and `attributes`.
/// The result types are derived automatically if `resultTensorTypes` is none.
/// The body of the operation is filled using `regionBuilder`. All ods-gen
/// created structured operations use the method to implement their builders.
static void buildStructuredOp(OpBuilder &b, OperationState &state,
                              std::optional<TypeRange> resultTensorTypes,
                              ValueRange inputs, ValueRange outputs,
                              ArrayRef<NamedAttribute> attributes,
                              RegionBuilderFn regionBuilder) {
  // Derive the result types if needed.
  SmallVector<Type> derivedResultTypes =
      resultTensorTypes.value_or(TypeRange());
  if (!resultTensorTypes)
    copy_if(outputs.getTypes(), std::back_inserter(derivedResultTypes),
            [](Type type) { return llvm::isa<RankedTensorType>(type); });

  state.addOperands(inputs);
  state.addOperands(outputs);
  state.addTypes(derivedResultTypes);
  state.addAttributes(attributes);
  state.addAttribute(
      "operandSegmentSizes",
      b.getDenseI32ArrayAttr({static_cast<int32_t>(inputs.size()),
                              static_cast<int32_t>(outputs.size())}));

  // Create and fill the region of the structured operation.
  Region &region = *state.addRegion();
  fillStructuredOpRegion(b, region, TypeRange(inputs), TypeRange(outputs),
                         state.attributes.getAttrs(), state.location,
                         regionBuilder);
}

void addOperandSegmentSizesAttr(
    OpAsmParser &parser, OperationState &result,
    const SmallVector<OpAsmParser::UnresolvedOperand, 4> &inputsOperands,
    const SmallVector<OpAsmParser::UnresolvedOperand, 4> &outputsOperands) {
  if (result.propertiesAttr) {
    NamedAttrList attrs = llvm::cast<DictionaryAttr>(result.propertiesAttr);
    attrs.append("operandSegmentSizes",
                 parser.getBuilder().getDenseI32ArrayAttr(
                     {static_cast<int32_t>(inputsOperands.size()),
                      static_cast<int32_t>(outputsOperands.size())}));
    result.propertiesAttr = attrs.getDictionary(parser.getContext());
  } else {
    result.addAttribute("operandSegmentSizes",
                        parser.getBuilder().getDenseI32ArrayAttr(
                            {static_cast<int32_t>(inputsOperands.size()),
                             static_cast<int32_t>(outputsOperands.size())}));
  }
}

/// Common parsing used for both named structured ops created by ods-gen and by
/// manually defined C++ ops. Does not handle regions.
static ParseResult
parseCommonStructuredOpParts(OpAsmParser &parser, OperationState &result,
                             SmallVectorImpl<Type> &inputTypes,
                             SmallVectorImpl<Type> &outputTypes,
                             bool addOperandSegmentSizes = true) {
  SMLoc attrsLoc;
  SMLoc inputsOperandsLoc;
  SMLoc outputsOperandsLoc;
  SmallVector<OpAsmParser::UnresolvedOperand, 4> inputsOperands;
  SmallVector<OpAsmParser::UnresolvedOperand, 4> outputsOperands;

  if (succeeded(parser.parseOptionalLess())) {
    if (parser.parseAttribute(result.propertiesAttr) || parser.parseGreater())
      return failure();
  }
  attrsLoc = parser.getCurrentLocation();
  if (parser.parseOptionalAttrDict(result.attributes))
    return failure();

  if (succeeded(parser.parseOptionalKeyword("ins"))) {
    if (parser.parseLParen())
      return failure();

    inputsOperandsLoc = parser.getCurrentLocation();
    if (parser.parseOperandList(inputsOperands) ||
        parser.parseColonTypeList(inputTypes) || parser.parseRParen())
      return failure();
  }

  if (succeeded(parser.parseOptionalKeyword("outs"))) {
    outputsOperandsLoc = parser.getCurrentLocation();
    if (parser.parseLParen() || parser.parseOperandList(outputsOperands) ||
        parser.parseColonTypeList(outputTypes) || parser.parseRParen())
      return failure();
  }

  if (parser.resolveOperands(inputsOperands, inputTypes, inputsOperandsLoc,
                             result.operands) ||
      parser.resolveOperands(outputsOperands, outputTypes, outputsOperandsLoc,
                             result.operands))
    return failure();

  if (addOperandSegmentSizes) {
    // This is a bit complex because we're trying to be backward compatible with
    // operation syntax that mix the inherent attributes and the discardable
    // ones in the same dictionary. If the properties are used, we append the
    // operandSegmentSizes there directly. Otherwise we append it to the
    // discardable attributes dictionary where it is handled by the generic
    // Operation::create(...) method.
    addOperandSegmentSizesAttr(parser, result, inputsOperands, outputsOperands);
  }
  if (!result.propertiesAttr) {
    std::optional<RegisteredOperationName> info =
        result.name.getRegisteredInfo();
    if (info) {
      if (failed(info->verifyInherentAttrs(result.attributes, [&]() {
            return parser.emitError(attrsLoc)
                   << "'" << result.name.getStringRef() << "' op ";
          })))
        return failure();
    }
  }
  return success();
}

static void printCommonStructuredOpParts(OpAsmPrinter &p, ValueRange inputs,
                                         ValueRange outputs) {
  if (!inputs.empty())
    p << " ins(" << inputs << " : " << inputs.getTypes() << ")";
  if (!outputs.empty())
    p << " outs(" << outputs << " : " << outputs.getTypes() << ")";
}

//===----------------------------------------------------------------------===//
// Specific parsing and printing for named structured ops created by ods-gen.
//===----------------------------------------------------------------------===//

static ParseResult parseNamedStructuredOpRegion(
    OpAsmParser &parser, Region &region, unsigned numRegionArgs,
    TypeRange inputTypes, TypeRange outputTypes, ArrayRef<NamedAttribute> attrs,
    RegionBuilderFn regionBuilder) {
  if (numRegionArgs != inputTypes.size() + outputTypes.size()) {
    return parser.emitError(
        parser.getCurrentLocation(),
        llvm::formatv("[parseNamedStructuredOpRegion] ods-gen generated "
                      "region expects {0} args, got {1}",
                      numRegionArgs, inputTypes.size() + outputTypes.size()));
  }

  OpBuilder opBuilder(parser.getContext());
  fillStructuredOpRegion(
      opBuilder, region, inputTypes, outputTypes, attrs,
      parser.getEncodedSourceLoc(parser.getCurrentLocation()), regionBuilder);
  return success();
}

static ParseResult
parseNamedStructuredOpResults(OpAsmParser &parser,
                              SmallVectorImpl<Type> &resultTypes) {
  if (parser.parseOptionalArrowTypeList(resultTypes))
    return failure();
  return success();
}

static ParseResult parseNamedStructuredOp(OpAsmParser &parser,
                                          OperationState &result,
                                          unsigned numRegionArgs,
                                          RegionBuilderFn regionBuilder) {
  // TODO: Enable when ods-gen supports captures.
  SmallVector<Type, 1> inputTypes;
  SmallVector<Type, 1> outputTypes;
  if (parseCommonStructuredOpParts(parser, result, inputTypes, outputTypes))
    return failure();

  // TODO: consider merging results parsing into region parsing.
  // Need to wait for declarative assembly resolution to decide.
  SmallVector<Type, 1> outputTensorsTypes;
  if (parseNamedStructuredOpResults(parser, outputTensorsTypes))
    return failure();
  result.addTypes(outputTensorsTypes);

  std::unique_ptr<Region> region = std::make_unique<Region>();
  if (parseNamedStructuredOpRegion(parser, *region, numRegionArgs, inputTypes,
                                   outputTypes, result.attributes.getAttrs(),
                                   regionBuilder))
    return failure();
  result.addRegion(std::move(region));

  return success();
}

static void printNamedStructuredOpResults(OpAsmPrinter &p,
                                          TypeRange resultTypes) {
  if (resultTypes.empty())
    return;
  p.printOptionalArrowTypeList(resultTypes);
}

static void printNamedStructuredOp(OpAsmPrinter &p, Operation *op,
                                   ValueRange inputs, ValueRange outputs) {
  p.printOptionalAttrDict(
      op->getAttrs(),
      /*elidedAttrs=*/{"operandSegmentSizes",
                       // See generated code in
                       // HFusionNamedStructuredOps.yamlgen.cpp.inc
                       "hfusion.memoized_indexing_maps"});

  // Printing is shared with generic ops, except for the region and
  // attributes.
  printCommonStructuredOpParts(p, inputs, outputs);

  // Results printing.
  printNamedStructuredOpResults(p, op->getResultTypes());

  // Region is elided.
}

//===----------------------------------------------------------------------===//
// Region builder helper.
// TODO: Move this to a utility library.
// The public methods on this class are referenced directly from generated code.
// Helper build the unary, binary, and type conversion functions defined by the
// DSL. See HFusionNamedStructuredOps.yamlgen.cpp.inc for the code that uses
// this class.
//
// Implementations of the math functions must be polymorphic over numeric types,
// internally performing necessary casts. If the function application makes no
// sense, then the only recourse is to assert and return nullptr. This can be
// extended later if it becomes possible to fail construction of the region. The
// invariant should be enforced at a higher level.
//
// TODO: These helpers are currently type polymorphic over the class of integer
// and floating point types, but they will not internally cast within bit
// widths of a class (mixed precision such as i8->i32) or across classes
// (i.e. mixed float and integer). Many such combinations are ambiguous or need
// to be handled with care and work is being considered to extend the op
// language to make such cases explicit. In the mean-time, violating this will
// fail verification, which is deemed acceptable.
//===----------------------------------------------------------------------===//

namespace {

class RegionBuilderHelper {
public:
  RegionBuilderHelper(MLIRContext *context, Block &block, Location loc)
      : context(context), block(block), loc(loc) {}

  // Build the unary functions defined by OpDSL.
  Value buildUnaryFn(UnaryFn unaryFn, Value arg) {
    OpBuilder builder = getBuilder();
    switch (unaryFn) {
    case UnaryFn::sqrt:
      return builder.create<math::SqrtOp>(arg.getLoc(), arg);
    case UnaryFn::rsqrt:
      return builder.create<math::RsqrtOp>(arg.getLoc(), arg);
    case UnaryFn::tanh:
      return builder.create<math::TanhOp>(arg.getLoc(), arg);
    case UnaryFn::tan:
      return builder.create<math::TanOp>(arg.getLoc(), arg);
    case UnaryFn::sin:
      return builder.create<math::SinOp>(arg.getLoc(), arg);
    case UnaryFn::cos:
      return builder.create<math::CosOp>(arg.getLoc(), arg);
    case UnaryFn::acos:
      return builder.create<math::AcosOp>(arg.getLoc(), arg);
    case UnaryFn::acosh:
      return builder.create<math::AcoshOp>(arg.getLoc(), arg);
    case UnaryFn::asin:
      return builder.create<math::AsinOp>(arg.getLoc(), arg);
    case UnaryFn::asinh:
      return builder.create<math::AsinhOp>(arg.getLoc(), arg);
    case UnaryFn::atan:
      return builder.create<math::AtanOp>(arg.getLoc(), arg);
    case UnaryFn::atanh:
      return builder.create<math::AtanhOp>(arg.getLoc(), arg);
    case UnaryFn::absi:
      return builder.create<math::AbsIOp>(arg.getLoc(), arg);
    case UnaryFn::erf:
      return builder.create<math::ErfOp>(arg.getLoc(), arg);
    case UnaryFn::log2:
      return builder.create<math::Log2Op>(arg.getLoc(), arg);
    case UnaryFn::log10:
      return builder.create<math::Log10Op>(arg.getLoc(), arg);
    case UnaryFn::log1p:
      return builder.create<math::Log1pOp>(arg.getLoc(), arg);
    case UnaryFn::exp2:
      return builder.create<math::Exp2Op>(arg.getLoc(), arg);
    case UnaryFn::expm1:
      return builder.create<math::ExpM1Op>(arg.getLoc(), arg);
    case UnaryFn::ilogb:
      return builder.create<mathExt::IlogbOp>(arg.getLoc(), arg);
    case UnaryFn::sinh:
      return builder.create<math::SinhOp>(arg.getLoc(), arg);
    case UnaryFn::cosh:
      return builder.create<math::CoshOp>(arg.getLoc(), arg);
    case UnaryFn::nearbyint:
      return builder.create<math::RoundEvenOp>(arg.getLoc(), arg);
    case UnaryFn::relu:
      return buildUnaryRelu(builder, arg);
    case UnaryFn::rec:
      return buildUnaryRec(builder, arg);
    case UnaryFn::vnot:
      return buildUnaryVNot(builder, arg);
    case UnaryFn::lgamma:
      return builder.create<mathExt::LgammaOp>(arg.getLoc(), arg);
    case UnaryFn::sqrtfhp:
      return builder.create<mathExt::SqrtFHPOp>(arg.getLoc(), arg);
    }
    llvm::report_fatal_error("unsupported unary function");
  }

  Value buildUnaryRelu(OpBuilder &builder, Value arg) {
    if (isFloatingPoint(arg)) {
      Type type = arg.getType();
      Value zero = builder.create<arith::ConstantOp>(
          arg.getLoc(), type, builder.getFloatAttr(type, 0.0));
      return builder.create<arith::MaximumFOp>(arg.getLoc(), zero, arg);
    }
    if (isInteger(arg)) {
      Type type = arg.getType();
      Value zero = builder.create<arith::ConstantOp>(
          arg.getLoc(), type, builder.getIntegerAttr(type, 0));
      return builder.create<arith::MaxSIOp>(arg.getLoc(), zero, arg);
    }
    llvm::report_fatal_error("unsupported type for relu");
  }

  Value buildUnaryRec(OpBuilder &builder, Value arg) {
    if (isFloatingPoint(arg)) {
      Type type = arg.getType();
      Value one = builder.create<arith::ConstantOp>(
          arg.getLoc(), type, builder.getFloatAttr(type, 1.0));
      return builder.create<arith::DivFOp>(arg.getLoc(), one, arg);
    }
    if (isInteger(arg)) {
      Type type = arg.getType();
      Value one = builder.create<arith::ConstantOp>(
          arg.getLoc(), type, builder.getIntegerAttr(type, 1));
      return builder.create<arith::DivSIOp>(arg.getLoc(), one, arg);
    }
    llvm::report_fatal_error("unsupported type for reciprocal");
  }

  Value buildUnaryVNot(OpBuilder &builder, Value arg) {
    if (isInteger(arg)) {
      Type type = arg.getType();
      Value negOne = builder.create<arith::ConstantOp>(
          arg.getLoc(), type, builder.getIntegerAttr(type, -1));
      return builder.create<arith::XOrIOp>(arg.getLoc(), negOne, arg);
    }
    llvm::report_fatal_error("unsupported type for not");
  }

  // Build the binary functions defined by OpDSL.
  Value buildBinaryFn(BinaryFn binaryFn, Value arg0, Value arg1) {
    bool allComplex = isComplex(arg0) && isComplex(arg1);
    bool allFloatingPoint = isFloatingPoint(arg0) && isFloatingPoint(arg1);
    bool allInteger = isInteger(arg0) && isInteger(arg1);
    if (!allComplex && !allFloatingPoint && !allInteger)
      llvm::report_fatal_error("unsupported non numeric type");
    OpBuilder builder = getBuilder();
    switch (binaryFn) {
    case BinaryFn::vor:
      if (allInteger)
        return builder.create<arith::OrIOp>(arg0.getLoc(), arg0, arg1);
      llvm::report_fatal_error("unsupported type for vor");
    case BinaryFn::vxor:
      if (allInteger)
        return builder.create<arith::XOrIOp>(arg0.getLoc(), arg0, arg1);
      llvm::report_fatal_error("unsupported type for vxor");
    case BinaryFn::vand:
      if (allInteger)
        return builder.create<arith::AndIOp>(arg0.getLoc(), arg0, arg1);
      llvm::report_fatal_error("unsupported type for vand");
    case BinaryFn::minf:
      if (allFloatingPoint) {
        return builder.create<arith::MinimumFOp>(arg0.getLoc(), arg0, arg1);
      }
      llvm::report_fatal_error("unsupported type for vmin");
    case BinaryFn::maxf:
      if (allFloatingPoint) {
        return builder.create<arith::MaximumFOp>(arg0.getLoc(), arg0, arg1);
      }
      llvm::report_fatal_error("unsupported type for vmax");
    case BinaryFn::minnumf:
      if (allFloatingPoint)
        return builder.create<arith::MinNumFOp>(arg0.getLoc(), arg0, arg1);
      llvm::report_fatal_error("unsupported type for vmin");
    case BinaryFn::maxnumf:
      if (allFloatingPoint)
        return builder.create<arith::MaxNumFOp>(arg0.getLoc(), arg0, arg1);
      llvm::report_fatal_error("unsupported type for vmax");
    case BinaryFn::powf:
      if (allFloatingPoint)
        return builder.create<math::PowFOp>(arg0.getLoc(), arg0, arg1);
      llvm::report_fatal_error("unsupported type for vpow");
    case BinaryFn::atan2:
      if (allFloatingPoint)
        return builder.create<math::Atan2Op>(arg0.getLoc(), arg0, arg1);
      llvm::report_fatal_error("unsupported type for atan2");
    case BinaryFn::copysign:
      if (allFloatingPoint)
        return builder.create<math::CopySignOp>(arg0.getLoc(), arg0, arg1);
      llvm::report_fatal_error("unsupported type for copysign");
    case BinaryFn::powi:
      if (allInteger)
        return builder.create<math::IPowIOp>(arg0.getLoc(), arg0, arg1);
      llvm::report_fatal_error("unsupported type for vpowi");
    case BinaryFn::mod:
      if (allInteger)
        return builder.create<arith::RemSIOp>(arg0.getLoc(), arg0, arg1);
      if (allFloatingPoint)
        return builder.create<arith::RemFOp>(arg0.getLoc(), arg0, arg1);
      llvm::report_fatal_error("unsupported type for mod");
    case BinaryFn::modui:
      if (allInteger)
        return builder.create<arith::RemUIOp>(arg0.getLoc(), arg0, arg1);
      if (allFloatingPoint)
        return builder.create<arith::RemFOp>(arg0.getLoc(), arg0, arg1);
      llvm::report_fatal_error("unsupported type for modui");
    case BinaryFn::shli:
      if (allInteger)
        return builder.create<arith::ShLIOp>(arg0.getLoc(), arg0, arg1);
      llvm::report_fatal_error("unsupported type for shli");
    case BinaryFn::shrsi:
      if (allInteger)
        return builder.create<arith::ShRSIOp>(arg0.getLoc(), arg0, arg1);
      llvm::report_fatal_error("unsupported type for shrsi");
    case BinaryFn::shrui:
      if (allInteger)
        return builder.create<arith::ShRUIOp>(arg0.getLoc(), arg0, arg1);
      llvm::report_fatal_error("unsupported type for shrui");
    case BinaryFn::ldexp:
      if (allFloatingPoint)
        return builder.create<mathExt::LdexpOp>(arg0.getLoc(), arg0, arg1);
      llvm::report_fatal_error("unsupported type for ldexp");
    case BinaryFn::floordivsi:
      if (allInteger)
        return builder.create<arith::FloorDivSIOp>(arg0.getLoc(), arg0, arg1);
      llvm::report_fatal_error("unsupported type for floordivsi");
    case BinaryFn::ceildivsi:
      if (allInteger)
        return builder.create<arith::CeilDivSIOp>(arg0.getLoc(), arg0, arg1);
      llvm::report_fatal_error("unsupported type for ceildivsi");
    case BinaryFn::ceildivui:
      if (allInteger)
        return builder.create<arith::CeilDivUIOp>(arg0.getLoc(), arg0, arg1);
      llvm::report_fatal_error("unsupported type for ceildivui");
    case BinaryFn::divfhp:
      if (allFloatingPoint)
        return builder.create<mathExt::DivFHPOp>(arg0.getLoc(), arg0.getType(),
                                                 arg0, arg1);
      llvm::report_fatal_error("unsupported type for divfhp");
    }
    llvm::report_fatal_error("unsupported binary function");
  }

  // Build the compare functions defined by OpDSL.
  Value buildCompareFn(CompareFn compareFn, Value arg0, Value arg1) {
    bool allComplex = isComplex(arg0) && isComplex(arg1);
    bool allFloatingPoint = isFloatingPoint(arg0) && isFloatingPoint(arg1);
    bool allInteger = isInteger(arg0) && isInteger(arg1);
    if (!allComplex && !allFloatingPoint && !allInteger)
      llvm::report_fatal_error("unsupported non numeric type");
    OpBuilder builder = getBuilder();
    switch (compareFn) {
    case CompareFn::veq:
      if (allInteger)
        return builder.create<arith::CmpIOp>(
            arg0.getLoc(), arith::CmpIPredicate::eq, arg0, arg1);
      if (allFloatingPoint)
        return builder.create<arith::CmpFOp>(
            arg0.getLoc(), arith::CmpFPredicate::OEQ, arg0, arg1);
      llvm::report_fatal_error("unsupported type for veq");
    case CompareFn::vne:
      if (allInteger)
        return builder.create<arith::CmpIOp>(
            arg0.getLoc(), arith::CmpIPredicate::ne, arg0, arg1);
      if (allFloatingPoint)
        return builder.create<arith::CmpFOp>(
            arg0.getLoc(), arith::CmpFPredicate::UNE, arg0, arg1);
      llvm::report_fatal_error("unsupported type for vne");
    case CompareFn::vle:
      if (allInteger)
        return builder.create<arith::CmpIOp>(
            arg0.getLoc(), arith::CmpIPredicate::sle, arg0, arg1);
      if (allFloatingPoint)
        return builder.create<arith::CmpFOp>(
            arg0.getLoc(), arith::CmpFPredicate::OLE, arg0, arg1);
      llvm::report_fatal_error("unsupported type for vle");
    case CompareFn::vule:
      if (allInteger)
        return builder.create<arith::CmpIOp>(
            arg0.getLoc(), arith::CmpIPredicate::ule, arg0, arg1);
      llvm::report_fatal_error("unsupported type for vule");
    case CompareFn::vlt:
      if (allInteger)
        return builder.create<arith::CmpIOp>(
            arg0.getLoc(), arith::CmpIPredicate::slt, arg0, arg1);
      if (allFloatingPoint)
        return builder.create<arith::CmpFOp>(
            arg0.getLoc(), arith::CmpFPredicate::OLT, arg0, arg1);
      llvm::report_fatal_error("unsupported type for vlt");
    case CompareFn::vult:
      if (allInteger)
        return builder.create<arith::CmpIOp>(
            arg0.getLoc(), arith::CmpIPredicate::ult, arg0, arg1);
      llvm::report_fatal_error("unsupported type for vult");
    case CompareFn::vge:
      if (allInteger)
        return builder.create<arith::CmpIOp>(
            arg0.getLoc(), arith::CmpIPredicate::sge, arg0, arg1);
      if (allFloatingPoint)
        return builder.create<arith::CmpFOp>(
            arg0.getLoc(), arith::CmpFPredicate::OGE, arg0, arg1);
      llvm::report_fatal_error("unsupported type for vge");
    case CompareFn::vuge:
      if (allInteger)
        return builder.create<arith::CmpIOp>(
            arg0.getLoc(), arith::CmpIPredicate::uge, arg0, arg1);
      llvm::report_fatal_error("unsupported type for vuge");
    case CompareFn::vgt:
      if (allInteger)
        return builder.create<arith::CmpIOp>(
            arg0.getLoc(), arith::CmpIPredicate::sgt, arg0, arg1);
      if (allFloatingPoint)
        return builder.create<arith::CmpFOp>(
            arg0.getLoc(), arith::CmpFPredicate::OGT, arg0, arg1);
      llvm::report_fatal_error("unsupported type for vgt");
    case CompareFn::vugt:
      if (allInteger)
        return builder.create<arith::CmpIOp>(
            arg0.getLoc(), arith::CmpIPredicate::ugt, arg0, arg1);
      llvm::report_fatal_error("unsupported type for vugt");
    }
    llvm::report_fatal_error("unsupported binary function");
  }

  // Build the Ternary functions defined by OpDSL.
  Value buildTernaryFn(TernaryFn ternaryFn, Value arg0, Value arg1,
                       Value arg2) {
    bool allComplex = isComplex(arg1) && isComplex(arg2);
    bool allFloatingPoint = isFloatingPoint(arg1) && isFloatingPoint(arg2);
    bool allInteger = isInteger(arg1) && isInteger(arg2);
    if (!allComplex && !allFloatingPoint && !allInteger)
      llvm::report_fatal_error("unsupported non numeric type");
    OpBuilder builder = getBuilder();
    switch (ternaryFn) {
    case TernaryFn::select:
      if (allInteger || allFloatingPoint)
        return builder.create<arith::SelectOp>(arg0.getLoc(), arg0, arg1, arg2);
      llvm::report_fatal_error("unsupported type for select");
    // TODO-A5: make an appropriate port
    case TernaryFn::fma:
      if (allFloatingPoint)
        return builder.create<math::FmaOp>(arg0.getLoc(), arg0, arg1, arg2);
      llvm::report_fatal_error("unsupported type for multiply add");
    }
    llvm::report_fatal_error("unsupported select function");
  }

  // Build the type functions defined by OpDSL.
  Value buildTypeFn(TypeFn typeFn, Type toType, Value operand) {
    switch (typeFn) {
    case TypeFn::cast_signed:
      return cast(toType, operand, false);
    case TypeFn::cast_unsigned:
      return cast(toType, operand, true);
    case TypeFn::bitcast:
      OpBuilder builder = getBuilder();
      Location loc = operand.getLoc();
      auto op = builder.create<arith::BitcastOp>(loc, toType, operand);
      return op;
    }
    llvm::report_fatal_error("unsupported type conversion function");
  }

  // Build the type functions defined by OpDSL.
  Value buildRoundMode(TypeFn cast, RoundMode round, UnsignedMode unsignedMode,
                       Type toType, Value operand) {
    bool isUnsignedCast = cast == TypeFn::cast_unsigned;
    if (operand.getType().isInteger() && toType.isInteger()) {
      // SI2SI is also the default: retain the legacy cast label in that case.
      // The other modes distinguish the two integer sides of the conversion.
      if (unsignedMode != UnsignedMode::SI2SI)
        isUnsignedCast = unsignedMode == UnsignedMode::UI2SI ||
                         unsignedMode == UnsignedMode::UI2UI;
      // trunci has no signed/unsigned opcode pair; retain unsigned narrowing.
      else if (isUnsignedCast && operand.getType().getIntOrFloatBitWidth() >
                                     toType.getIntOrFloatBitWidth())
        unsignedMode = UnsignedMode::UI2UI;
    }
    if (operand.getType().isInteger(1) && toType.getIntOrFloatBitWidth() > 1) {
      isUnsignedCast = true;
    }

    Value castedOp = castRound(toType, operand, isUnsignedCast);
    Operation *defOp = castedOp.getDefiningOp();
    OpBuilder builder = getBuilder();

    if (!defOp) {
      return castedOp;
    }
    auto roundingAttr = builder.getAttr<hfusion::RoundModeAttr>(round);
    auto unsignedAttr =
        builder.getAttr<hfusion::UnsignedModeAttr>(unsignedMode);

    if (!roundingAttr) {
      llvm::report_fatal_error("Round type not supported");
    }
    if (!unsignedAttr) {
      llvm::report_fatal_error("Unsigned mode not supported");
    }

    defOp->setAttr("round_mode", roundingAttr);
    // TODO: Temporarily disable default-valued attributes so the printed IR
    // stays backward-compatible.
    if (operand.getType().isInteger() && toType.isInteger() &&
        unsignedMode != UnsignedMode::SI2SI)
      defOp->setAttr("unsigned_mode", unsignedAttr);
    return castedOp;
  }

  // Build the enable_saturate attr defined by OpDSL.
  // TODO: Temporarily disable default-valued attributes so the printed IR stays
  // backward-compatible.
  void buildEnableSaturate(bool enable_saturateVal, Value operand) {
    if (!enable_saturateVal)
      return;
    Operation *defOp = operand.getDefiningOp();
    OpBuilder builder = getBuilder();

    if (!defOp) {
      return;
    }

    defOp->setAttr("enable_saturate", builder.getBoolAttr(enable_saturateVal));
  }

  // Build the type functions defined by OpDSL.
  Value buildAtomicKind(AtomicKind atkind, Type toType, Value operand) {
    return cast(toType, operand, false);
  }

  void yieldOutputs(ValueRange values) {
    OpBuilder builder = getBuilder();
    builder.create<linalg::YieldOp>(loc, values);
  }

  Value constant(const std::string &value) {
    OpBuilder builder = getBuilder();
    Attribute valueAttr = parseAttribute(value, builder.getContext());
    return builder.create<arith::ConstantOp>(loc, ::cast<TypedAttr>(valueAttr));
  }

  Value index(int64_t dim) {
    OpBuilder builder = getBuilder();
    return builder.create<linalg::IndexOp>(loc, dim);
  }

  Type getIntegerType(unsigned width) {
    return IntegerType::get(context, width);
  }

  Type getFloat32Type() { return Float32Type::get(context); }
  Type getFloat64Type() { return Float64Type::get(context); }

private:
  // Cast with rounding: applies math::RoundOp when operand is already the
  // target float type, otherwise delegates to convertScalarToDtype.
  Value castRound(Type toType, Value operand, bool isUnsignedCast) {
    OpBuilder builder = getBuilder();
    auto loc = operand.getLoc();
    if (operand.getType() == toType && dyn_cast<FloatType>(toType)) {
      return builder.create<math::RoundOp>(loc, operand);
    }
    return convertScalarToDtype(builder, loc, operand, toType, isUnsignedCast);
  }

  // Generates operations to cast the given operand to a specified type.
  // If the cast cannot be performed, a warning will be issued and the
  // operand returned as-is (which will presumably yield a verification
  // issue downstream).
  Value cast(Type toType, Value operand, bool isUnsignedCast) {
    OpBuilder builder = getBuilder();
    auto loc = operand.getLoc();
    return convertScalarToDtype(builder, loc, operand, toType, isUnsignedCast);
  }

  bool isComplex(Value value) {
    return llvm::isa<ComplexType>(value.getType());
  }
  bool isFloatingPoint(Value value) {
    return llvm::isa<FloatType>(value.getType());
  }
  bool isInteger(Value value) {
    return llvm::isa<IntegerType>(value.getType());
  }

  OpBuilder getBuilder() {
    OpBuilder builder(context);
    builder.setInsertionPointToEnd(&block);
    return builder;
  }

  MLIRContext *context;
  Block &block;
  Location loc;
};

template <typename CumOpTy> LogicalResult verifyCumOp(CumOpTy op) {
  ArrayRef<int64_t> cumDims = op.getCumDims();
  if (cumDims.empty()) {
    return op.emitOpError() << "have empty cum dims array";
  }

  ShapedType inputType = cast<ShapedType>(op.getInput().getType());
  if (static_cast<int64_t>(cumDims.size()) > inputType.getRank()) {
    return op.emitOpError() << "have too many indices in the cum dims array";
  }

  std::set<int64_t> cumDimSet;
  ShapedType outputType = cast<ShapedType>(op.getOutput().getType());
  for (int64_t idx : cumDims) {
    if (idx < 0 || idx >= outputType.getRank()) {
      return op.emitOpError()
             << "have invalid index '" << idx << "' inside cum dims array";
    }
    if (cumDimSet.find(idx) != cumDimSet.end()) {
      return op.emitOpError()
             << "have duplicate index '" << idx << "' inside cum dims array";
    }
    cumDimSet.insert(idx);
  }

  if (cumDimSet.size() > 1) {
    return op.emitOpError() << "have more than one cumulative dims";
  }
  return success();
}

} // namespace

static void getGenericEffectsImpl(
    SmallVectorImpl<SideEffects::EffectInstance<MemoryEffects::Effect>>
        &effects,
    linalg::LinalgOp linalgOp) {
  for (auto [index, operand] : llvm::enumerate(linalgOp.getDpsInputs())) {
    if (!llvm::isa<MemRefType>(operand.getType()))
      continue;
    effects.emplace_back(
        MemoryEffects::Read::get(), &linalgOp->getOpOperand(index), /*stage=*/0,
        /*effectOnFullRegion=*/true, SideEffects::DefaultResource::get());
  }

  for (OpOperand &operand : linalgOp.getDpsInitsMutable()) {
    if (!llvm::isa<MemRefType>(operand.get().getType()))
      continue;
    if (linalgOp.payloadUsesValueFromOperand(&operand)) {
      effects.emplace_back(MemoryEffects::Read::get(), &operand, /*stage=*/0,
                           /*effectOnFullRegion=*/true,
                           SideEffects::DefaultResource::get());
    }
    effects.emplace_back(MemoryEffects::Write::get(), &operand, /*stage=*/0,
                         /*effectOnFullRegion=*/true,
                         SideEffects::DefaultResource::get());
  }
}

namespace mlir {
namespace hfusion {

ParseResult parseHFusionDeinterleave(OpAsmParser &parser,
                                     IntegerAttr &channelIndex) {
  if (failed(parser.parseKeyword("channel")) || failed(parser.parseLess())) {
    parser.emitError(parser.getCurrentLocation())
        << "expects the keyword `channel<`";
    return failure();
  }
  // Check if it's "all" or a number
  auto builder = parser.getBuilder();
  if (succeeded(parser.parseOptionalKeyword("all"))) {
    channelIndex = builder.getI64IntegerAttr(-1);
  } else {
    // Parse a number
    int64_t channelVal;
    if (failed(parser.parseInteger(channelVal))) {
      parser.emitError(parser.getCurrentLocation())
          << "expects a channel integer or keyword `all`";
      return failure();
    }
    channelIndex = builder.getI64IntegerAttr(channelVal);
  }
  if (failed(parser.parseGreater())) {
    parser.emitError(parser.getCurrentLocation())
        << "expects a closing bracket `>`";
    return failure();
  }
  return success();
}

void printHFusionDeinterleave(OpAsmPrinter &printer, Operation *op,
                              IntegerAttr foo) {
  auto &s = printer.getStream();
  s << "channel<";
  if (foo.getInt() == -1)
    s << "all";
  else
    s << foo.getInt();
  s << ">";
}

static LogicalResult appendMangledType(llvm::raw_string_ostream &ss, Type t) {
  if (auto memref = llvm::dyn_cast<MemRefType>(t)) {
    ss << "view";
    for (auto size : memref.getShape())
      if (size < 0)
        ss << "sx";
      else
        ss << size << "x";
    if (failed(appendMangledType(ss, memref.getElementType())))
      return failure();
    if (auto as = memref.getMemorySpace()) {
      if (auto attr = llvm::dyn_cast<IntegerAttr>(as))
        ss << "as" << attr.getInt();
      else
        return failure();
    }
    return success();
  }
  if (auto vec = llvm::dyn_cast<VectorType>(t)) {
    ss << "vector";
    llvm::interleave(
        vec.getShape(), [&](int64_t i) { ss << i; }, [&]() { ss << "x"; });
    if (failed(appendMangledType(ss, vec.getElementType())))
      return failure();
    return success();
  }
  if (t.isSignlessIntOrIndexOrFloat()) {
    ss << t;
    return success();
  }
  return failure();
}

std::string generateLibraryCallName(Operation *op) {
  assert(isa<linalg::LinalgOp>(op));
  std::string name(op->getName().getStringRef().str());
  std::string fun = "";
  for (NamedAttribute kv : op->getAttrs()) {
    if (UnaryFnAttr ufa = llvm::dyn_cast<UnaryFnAttr>(kv.getValue())) {
      fun = stringifyEnum(ufa.getValue()).str() + "_";
    } else if (BinaryFnAttr bfa = llvm::dyn_cast<BinaryFnAttr>(kv.getValue())) {
      fun = stringifyEnum(bfa.getValue()).str() + "_";
    }
  }
  name.reserve(128);
  std::replace(name.begin(), name.end(), '.', '_');
  llvm::raw_string_ostream ss(name);
  ss << "_" << fun;
  for (Type t : op->getOperandTypes()) {
    if (failed(appendMangledType(ss, t)))
      return std::string();
    ss << "_";
  }
  std::string res = ss.str();
  res.pop_back();
  return res;
}

} // namespace hfusion
} // namespace mlir

//===----------------------------------------------------------------------===//
// CummaxOp
//===----------------------------------------------------------------------===//

LogicalResult CummaxOp::verify() { return verifyCumOp(*this); }

//===----------------------------------------------------------------------===//
// CumminOp
//===----------------------------------------------------------------------===//

LogicalResult CumminOp::verify() { return verifyCumOp(*this); }

//===----------------------------------------------------------------------===//
// EmbeddingGatherOp
//===----------------------------------------------------------------------===//

LogicalResult EmbeddingGatherOp::verify() { return success(); }

void EmbeddingGatherOp::getEffects(
    SmallVectorImpl<SideEffects::EffectInstance<MemoryEffects::Effect>>
        &effects) {
  effects.emplace_back(MemoryEffects::Read::get(), &getSrcMutable(),
                       SideEffects::DefaultResource::get());
  effects.emplace_back(MemoryEffects::Read::get(), &getIndexMutable(),
                       SideEffects::DefaultResource::get());
  effects.emplace_back(MemoryEffects::Write::get(), &getDstMutable(),
                       SideEffects::DefaultResource::get());
}

//===----------------------------------------------------------------------===//
// IndirectLoadOp
//===----------------------------------------------------------------------===//

LogicalResult IndirectLoadOp::verify() {
  auto srcType = getSrc().getType();
  auto offsetsType = getOffsets().getType();
  auto offsetsTensorType = mlir::cast<TensorType>(offsetsType);
  if (!offsetsTensorType)
    return emitOpError("offsets must be a tensor type");
  auto dstType = getDst().getType();
  auto dstTensorType = mlir::cast<TensorType>(dstType);
  if (!dstTensorType)
    return emitOpError("dst must be a tensor type");
  auto srcMemrefType = mlir::cast<MemRefType>(srcType);
  if (!srcMemrefType)
    return emitOpError("src must be a memref type");

  auto srcElementType = srcMemrefType.getElementType();
  auto dstElementType = dstTensorType.getElementType();
  if (dstElementType != srcElementType) {
    return emitOpError("dst of hfusion::IndirectLoadOp must have the same "
                       "element type as src");
  }

  if (dstTensorType.getShape() != offsetsTensorType.getShape()) {
    return emitOpError(
        "dst of hfusion::IndirectLoadOp must have the same shape as offsets");
  }

  auto mask = getMask();
  auto maskType = mask.getType();
  auto maskTensorType = mlir::cast<TensorType>(maskType);
  if (!maskTensorType)
    return emitOpError("mask must be a tensor type");

  if (maskTensorType.getShape() != offsetsTensorType.getShape()) {
    return emitOpError("mask of hfusion::IndirectLoadOp must have the same "
                       "shape and rank as offsets");
  }

  auto other = getOther();
  auto otherType = other.getType();
  auto otherTensorType = mlir::cast<TensorType>(otherType);
  if (!otherTensorType)
    return emitOpError("other must be a tensor type");

  if (otherTensorType.getShape() != offsetsTensorType.getShape()) {
    return emitOpError("other of hfusion::IndirectLoadOp must have the same "
                       "shape and rank as offsets");
  }

  auto otherElementType = otherTensorType.getElementType();
  auto mod = (*this)->getParentOfType<ModuleOp>();
  bool isReg = mod && hacc::utils::isRegBasedArch(mod);
  bool isF64ToF32Other = srcElementType.isF64() && otherElementType.isF32();
  if (srcElementType != otherElementType && !(isReg && isF64ToF32Other)) {
    return emitOpError("other of hfusion::IndirectLoadOp must have the same "
                       "element type as src");
  }

  return success();
}

void IndirectLoadOp::getEffects(
    SmallVectorImpl<SideEffects::EffectInstance<MemoryEffects::Effect>>
        &effects) {
  effects.emplace_back(MemoryEffects::Read::get(), &getSrcMutable(),
                       SideEffects::DefaultResource::get());
  effects.emplace_back(MemoryEffects::Read::get(), &getOffsetsMutable(),
                       SideEffects::DefaultResource::get());
  effects.emplace_back(MemoryEffects::Write::get(), &getDstMutable(),
                       SideEffects::DefaultResource::get());
  effects.emplace_back(MemoryEffects::Read::get(), &getMaskMutable()),
      SideEffects::DefaultResource::get();
  effects.emplace_back(MemoryEffects::Read::get(), &getOtherMutable()),
      SideEffects::DefaultResource::get();
}

//===----------------------------------------------------------------------===//
// StrideLoadOp
//===----------------------------------------------------------------------===//

LogicalResult StrideLoadOp::verify() {
  auto srcMemrefType = dyn_cast<MemRefType>(getSrc().getType());
  auto dstTensorType = dyn_cast<TensorType>(getDst().getType());

  if (!srcMemrefType)
    return emitOpError("src must be a memref type");
  if (!dstTensorType)
    return emitOpError("dst must be a tensor type");

  int64_t rank = dstTensorType.getRank();
  if (rank < 1 || rank > 3)
    return emitOpError("only support 1-3D");

  if (static_cast<int64_t>(getStride().size()) != rank ||
      static_cast<int64_t>(getNumel().size()) != rank) {
    return emitOpError("stride and numel operand counts must match dst rank");
  }

  auto getIndexType = [&](ValueRange values,
                          StringRef name) -> FailureOr<Type> {
    if (values.empty())
      return emitOpError() << name << " operands must not be empty";
    Type type = values.front().getType();
    for (Value value : values) {
      if (value.getType() != type)
        return emitOpError() << name << " operands must have the same type";
    }
    return type;
  };

  Type indexType = getOffset().getType();
  FailureOr<Type> strideType = getIndexType(getStride(), "stride");
  FailureOr<Type> numelType = getIndexType(getNumel(), "numel");
  if (failed(strideType) || failed(numelType))
    return failure();
  if (indexType != *strideType || indexType != *numelType)
    return emitOpError(
        "offset, stride and numel operands must have the same type");

  if (dstTensorType.getElementType() != srcMemrefType.getElementType()) {
    return emitOpError(
        "dst of hfusion::StrideLoadOp must have the same element type as src");
  }
  if (getOther().getType() != srcMemrefType.getElementType())
    return emitOpError("other must have the same element type as src");

  if (getResult() && getResult().getType() != getDst().getType())
    return emitOpError("result must have the same type as dst");

  return success();
}

void StrideLoadOp::getEffects(
    SmallVectorImpl<SideEffects::EffectInstance<MemoryEffects::Effect>>
        &effects) {
  effects.emplace_back(MemoryEffects::Read::get(), &getSrcMutable(),
                       SideEffects::DefaultResource::get());
  effects.emplace_back(MemoryEffects::Write::get(), &getDstMutable(),
                       SideEffects::DefaultResource::get());
}

//===----------------------------------------------------------------------===//
// StrideStoreOp
//===----------------------------------------------------------------------===//

LogicalResult StrideStoreOp::verify() {
  auto dstMemrefType = dyn_cast<MemRefType>(getDst().getType());
  auto srcTensorType = dyn_cast<TensorType>(getSrc().getType());

  if (!dstMemrefType)
    return emitOpError("dst must be a memref type");
  if (!srcTensorType)
    return emitOpError("src must be a tensor type");

  int64_t rank = srcTensorType.getRank();
  if (rank < 1 || rank > 3)
    return emitOpError("only support 1-3D");

  if (static_cast<int64_t>(getStride().size()) != rank ||
      static_cast<int64_t>(getNumel().size()) != rank) {
    return emitOpError("stride and numel operand counts must match src rank");
  }

  auto getIndexType = [&](ValueRange values,
                          StringRef name) -> FailureOr<Type> {
    if (values.empty())
      return emitOpError() << name << " operands must not be empty";
    Type type = values.front().getType();
    for (Value value : values) {
      if (value.getType() != type)
        return emitOpError() << name << " operands must have the same type";
    }
    return type;
  };

  Type indexType = getOffset().getType();
  FailureOr<Type> strideType = getIndexType(getStride(), "stride");
  FailureOr<Type> numelType = getIndexType(getNumel(), "numel");
  if (failed(strideType) || failed(numelType))
    return failure();
  if (indexType != *strideType || indexType != *numelType)
    return emitOpError(
        "offset, stride and numel operands must have the same type");

  if (srcTensorType.getElementType() != dstMemrefType.getElementType()) {
    return emitOpError(
        "src of hfusion::StrideStoreOp must have the same element type as dst");
  }

  return success();
}

void StrideStoreOp::getEffects(
    SmallVectorImpl<SideEffects::EffectInstance<MemoryEffects::Effect>>
        &effects) {
  effects.emplace_back(MemoryEffects::Read::get(), &getSrcMutable(),
                       SideEffects::DefaultResource::get());
  effects.emplace_back(MemoryEffects::Write::get(), &getDstMutable(),
                       SideEffects::DefaultResource::get());
}

//===----------------------------------------------------------------------===//
// IndirectStoreOp
//===----------------------------------------------------------------------===//

LogicalResult IndirectStoreOp::verify() {
  auto dstType = getDst().getType();
  auto dstMemrefType = mlir::cast<MemRefType>(dstType);
  if (!dstMemrefType)
    return emitOpError("dst must be a memref type");
  auto dstElementType = dstMemrefType.getElementType();
  auto srcType = getSrc().getType();
  auto srcTensorType = mlir::cast<TensorType>(srcType);
  if (!srcTensorType)
    return emitOpError("src must be a tensor type");
  auto srcElementType = srcTensorType.getElementType();
  if (dstElementType != srcElementType) {
    return emitOpError("src of hfusion::IndirectStoreOp must have the same "
                       "element type as dst");
  }

  auto offsetsType = getOffsets().getType();
  auto offsetsTensorType = mlir::cast<TensorType>(offsetsType);
  if (!offsetsTensorType)
    return emitOpError("offsets must be a tensor type");
  if (offsetsTensorType.getShape() != srcTensorType.getShape()) {
    return emitOpError("offsets of hfusion::IndirectStoreOp must have the same "
                       "shape and rank as src");
  }

  auto mask = getMask();
  if (mask) {
    auto maskType = mask.getType();
    auto maskTensorType = mlir::cast<TensorType>(maskType);
    if (!maskTensorType)
      return emitOpError("mask must be a tensor type");
    if (maskTensorType.getShape() != offsetsTensorType.getShape()) {
      return emitOpError("mask of hfusion::IndirectStoreOp must have the same "
                         "shape and rank as offsets");
    }
  }

  return success();
}

void IndirectStoreOp::getEffects(
    SmallVectorImpl<SideEffects::EffectInstance<MemoryEffects::Effect>>
        &effects) {
  effects.emplace_back(MemoryEffects::Write::get(), &getDstMutable(),
                       SideEffects::DefaultResource::get());
  effects.emplace_back(MemoryEffects::Read::get(), &getOffsetsMutable(),
                       SideEffects::DefaultResource::get());
  effects.emplace_back(MemoryEffects::Read::get(), &getSrcMutable(),
                       SideEffects::DefaultResource::get());

  if (getMask()) {
    effects.emplace_back(
        MemoryEffects::Read::get(),
        &getOperation()->getOpOperand(getODSOperandIndexAndLength(3).first),
        SideEffects::DefaultResource::get());
  }
}

//===----------------------------------------------------------------------===//
// GatherTOp
//===----------------------------------------------------------------------===//

void GatherTOp::getEffects(
    SmallVectorImpl<SideEffects::EffectInstance<MemoryEffects::Effect>>
        &effects) {
  effects.emplace_back(MemoryEffects::Read::get(), &getSrcMutable(),
                       SideEffects::DefaultResource::get());
  effects.emplace_back(MemoryEffects::Read::get(), &getIndexMutable(),
                       SideEffects::DefaultResource::get());
  effects.emplace_back(MemoryEffects::Write::get(), &getDstMutable(),
                       SideEffects::DefaultResource::get());
}

//===----------------------------------------------------------------------===//
// IndexPutOp
//===----------------------------------------------------------------------===//

void IndexPutOp::getEffects(
    SmallVectorImpl<SideEffects::EffectInstance<MemoryEffects::Effect>>
        &effects) {
  effects.emplace_back(MemoryEffects::Write::get(), &getDstMutable(),
                       SideEffects::DefaultResource::get());
  effects.emplace_back(MemoryEffects::Read::get(), &getIndexMutable(),
                       SideEffects::DefaultResource::get());
  effects.emplace_back(MemoryEffects::Read::get(), &getValueMutable(),
                       SideEffects::DefaultResource::get());
}

//===----------------------------------------------------------------------===//
// ScatterTOp
//===----------------------------------------------------------------------===//

LogicalResult ScatterTOp::verify() {
  auto valueType = getValue().getType();
  auto valueTensorType = mlir::cast<TensorType>(valueType);
  if (!valueTensorType) {
    return emitOpError("value must be a tensor type");
  }
  auto indexTileType = getIndexTile().getType();
  auto indexTileTensorType = mlir::cast<TensorType>(indexTileType);
  if (!indexTileTensorType) {
    return emitOpError("index_tile must be a tensor type");
  }
  if (valueTensorType.getShape() != indexTileTensorType.getShape()) {
    return emitOpError("tensor of value and index_tile of hfusion::ScatterTOp "
                       "must have the same shape");
  }

  return success();
}

void ScatterTOp::getEffects(
    SmallVectorImpl<SideEffects::EffectInstance<MemoryEffects::Effect>>
        &effects) {
  effects.emplace_back(MemoryEffects::Write::get(), &getDstMutable(),
                       SideEffects::DefaultResource::get());
}

#define GET_OP_CLASSES
#include "bishengir/Dialect/HFusion/IR/HFusionNamedStructuredOps.yamlgen.cpp.inc"

#define GET_OP_CLASSES
#include "bishengir/Dialect/HFusion/IR/HFusionOps.cpp.inc"

#define GET_OP_CLASSES
#include "bishengir/Dialect/HFusion/IR/HFusionStructuredOps.cpp.inc"

//===----------------------------------------------------------------------===//
// ReduceWithIndexOp
//===----------------------------------------------------------------------===//

namespace mlir {
namespace hfusion {

void ReduceWithIndexOp::build(OpBuilder &odsBuilder, OperationState &odsState,
                              TypeRange types, ValueRange inputs,
                              ValueRange inits,
                              ReduceWithIndexKindAttr reduce_kind,
                              BoolAttr tie_break_left,
                              DenseI64ArrayAttr dimensions) {
  odsState.addAttribute("reduce_kind", reduce_kind);
  odsState.addAttribute("tie_break_left", tie_break_left);
  odsState.addAttribute("dimensions", dimensions);
  buildStructuredOp(odsBuilder, odsState, types, inputs, inits, {},
                    ReduceWithIndexOp::getRegionBuilder());
}

void ReduceWithIndexOp::build(OpBuilder &odsBuilder, OperationState &odsState,
                              TypeRange types, ValueRange inputs,
                              ValueRange inits,
                              ReduceWithIndexKindAttr reduce_kind,
                              BoolAttr tie_break_left,
                              ArrayRef<int64_t> dimensions) {
  odsState.addAttribute("reduce_kind", reduce_kind);
  odsState.addAttribute("tie_break_left", tie_break_left);
  odsState.addAttribute("dimensions",
                        odsBuilder.getDenseI64ArrayAttr(dimensions));
  buildStructuredOp(odsBuilder, odsState, types, inputs, inits, {},
                    ReduceWithIndexOp::getRegionBuilder());
}

void ReduceWithIndexOp::build(OpBuilder &odsBuilder, OperationState &odsState,
                              TypeRange types, ValueRange inputs,
                              ValueRange inits,
                              ReduceWithIndexKindAttr reduce_kind,
                              BoolAttr unsigned_src, BoolAttr tie_break_left,
                              DenseI64ArrayAttr dimensions) {
  odsState.addAttribute("reduce_kind", reduce_kind);
  odsState.addAttribute("unsigned_src", unsigned_src);
  odsState.addAttribute("tie_break_left", tie_break_left);
  odsState.addAttribute("dimensions", dimensions);
  buildStructuredOp(odsBuilder, odsState, types, inputs, inits, {},
                    ReduceWithIndexOp::getRegionBuilder());
}

void ReduceWithIndexOp::build(OpBuilder &odsBuilder, OperationState &odsState,
                              TypeRange types, ValueRange inputs,
                              ValueRange inits,
                              ReduceWithIndexKindAttr reduce_kind,
                              BoolAttr unsigned_src, BoolAttr tie_break_left,
                              ArrayRef<int64_t> dimensions) {
  odsState.addAttribute("reduce_kind", reduce_kind);
  odsState.addAttribute("unsigned_src", unsigned_src);
  odsState.addAttribute("tie_break_left", tie_break_left);
  odsState.addAttribute("dimensions",
                        odsBuilder.getDenseI64ArrayAttr(dimensions));
  buildStructuredOp(odsBuilder, odsState, types, inputs, inits, {},
                    ReduceWithIndexOp::getRegionBuilder());
}

std::string ReduceWithIndexOp::getLibraryCallName() {
  return generateLibraryCallName(getOperation());
}

MutableOperandRange ReduceWithIndexOp::getDpsInitsMutable() {
  return getInitsMutable();
}

SmallVector<utils::IteratorType> ReduceWithIndexOp::getIteratorTypesArray() {
  int64_t inputRank =
      llvm::cast<ShapedType>(getInputs()[0].getType()).getRank();
  auto result = SmallVector<utils::IteratorType>(inputRank,
                                                 utils::IteratorType::parallel);
  auto reductionDims = getDimensions();
  for (int64_t d : reductionDims)
    result[d] = utils::IteratorType::reduction;
  return result;
}

ArrayAttr ReduceWithIndexOp::getIndexingMaps() {
  int64_t inputRank =
      llvm::cast<ShapedType>(getInputs()[0].getType()).getRank();
  SmallVector<AffineMap> affineMaps(
      getNumDpsInputs(),
      AffineMap::getMultiDimIdentityMap(inputRank, getContext()));
  AffineMap resultMap =
      AffineMap::getMultiDimIdentityMap(inputRank, getContext())
          .dropResults(
              getDimensions()); // reduction dimensions don't get result indices
  for (int64_t i = 0, e = getNumDpsInits(); i < e; ++i)
    affineMaps.push_back(resultMap);
  return Builder(getContext()).getAffineMapArrayAttr(affineMaps);
}

template <typename BinaryOp, typename CmpOp, typename CmpPred>
void codeGenWithoutIndex(
    OpBuilder &builder, Value inValue, Value outValue, Value outIndex,
    Type indexType, int64_t theDimension,
    ::std::variant<arith::CmpFPredicate, arith::CmpIPredicate> cmpPred) {
  auto resultValue =
      builder.create<BinaryOp>(inValue.getLoc(), inValue, outValue);
  auto predicate =
      builder.create<CmpOp>(resultValue.getLoc(), ::std::get<CmpPred>(cmpPred),
                            resultValue, outValue);
  auto linalgIndex = builder.create<arith::IndexCastOp>(
      predicate.getLoc(), indexType,
      builder.create<linalg::IndexOp>(predicate.getLoc(), theDimension));
  auto resultIndex = builder.create<arith::SelectOp>(
      linalgIndex.getLoc(), predicate, linalgIndex, outIndex);
  builder.create<linalg::YieldOp>(resultValue.getLoc(),
                                  ValueRange({resultValue, resultIndex}));
}

template <typename BinaryOp, typename CmpOp, typename CmpPred>
void codeGenWithIndex(
    OpBuilder &builder, Value inValue, Value inIndex, Value outValue,
    Value outIndex,
    ::std::variant<arith::CmpFPredicate, arith::CmpIPredicate> cmpPred) {
  auto resultValue =
      builder.create<BinaryOp>(inValue.getLoc(), inValue, outValue);
  auto predicate =
      builder.create<CmpOp>(resultValue.getLoc(), ::std::get<CmpPred>(cmpPred),
                            resultValue, outValue);
  auto resultIndex = builder.create<arith::SelectOp>(
      inIndex.getLoc(), predicate, inIndex, outIndex);
  builder.create<linalg::YieldOp>(resultValue.getLoc(),
                                  ValueRange({resultValue, resultIndex}));
}

void codeGenWithoutIndexDispatch(OpBuilder &builder, Block &block,
                                 Type elemType, int64_t theDimension,
                                 ReduceWithIndexKind reduce_kind) {
  /// Region (use <max> as example):
  /// ^bb0(inValue, outValue, outIndex):
  ///   resultValue = max(inValue, outValue)
  ///   predicate = resultValue > outValue
  ///   linalgIndex = linalg.index(d)
  ///   resultIndex = predicate ? linalgIndex, outIndex
  ///   yield resultValue, resultIndex
  Value inValue = block.getArgument(0);
  Value outValue = block.getArgument(1);
  Value outIndex = block.getArgument(2);
  // get index type
  Type indexType = outIndex.getType();
  // generate code
  if (isa<FloatType>(elemType)) {
    if (reduce_kind == ReduceWithIndexKind::MAX) {
      codeGenWithoutIndex<arith::MaximumFOp, arith::CmpFOp,
                          arith::CmpFPredicate>(
          builder, inValue, outValue, outIndex, indexType, theDimension,
          arith::CmpFPredicate::OGT);
    } else {
      codeGenWithoutIndex<arith::MinimumFOp, arith::CmpFOp,
                          arith::CmpFPredicate>(
          builder, inValue, outValue, outIndex, indexType, theDimension,
          arith::CmpFPredicate::OLT);
    }
  } else if (isa<IntegerType>(elemType)) {
    switch (reduce_kind) {
    case ReduceWithIndexKind::MAX:
      codeGenWithoutIndex<arith::MaxSIOp, arith::CmpIOp, arith::CmpIPredicate>(
          builder, inValue, outValue, outIndex, indexType, theDimension,
          arith::CmpIPredicate::sgt);
      break;
    case ReduceWithIndexKind::MAXUI:
      codeGenWithoutIndex<arith::MaxUIOp, arith::CmpIOp, arith::CmpIPredicate>(
          builder, inValue, outValue, outIndex, indexType, theDimension,
          arith::CmpIPredicate::ugt);
      break;
    case ReduceWithIndexKind::MIN:
      codeGenWithoutIndex<arith::MinSIOp, arith::CmpIOp, arith::CmpIPredicate>(
          builder, inValue, outValue, outIndex, indexType, theDimension,
          arith::CmpIPredicate::slt);
      break;
    case ReduceWithIndexKind::MINUI:
      codeGenWithoutIndex<arith::MinUIOp, arith::CmpIOp, arith::CmpIPredicate>(
          builder, inValue, outValue, outIndex, indexType, theDimension,
          arith::CmpIPredicate::ult);
      break;
    }
  } else {
    llvm::report_fatal_error("unsupported element type for reduce_with_index");
  }
}

void codeGenWithIndexDispatch(OpBuilder &builder, Block &block, Type elemType,
                              ReduceWithIndexKind reduce_kind) {
  /// Region (use <max> as example):
  /// ^bb0(inValue, inIndex, outValue, outIndex):
  ///   resultValue = max(inValue, outValue)
  ///   predicate = resultValue > outValue
  ///   resultIndex = predicate ? inIndex : outIndex
  ///   yield resultValue, resultIndex
  Value inValue = block.getArgument(0);
  Value inIndex = block.getArgument(1);
  Value outValue = block.getArgument(2);
  Value outIndex = block.getArgument(3);
  // generate code
  if (isa<FloatType>(elemType)) {
    if (reduce_kind == ReduceWithIndexKind::MAX) {
      codeGenWithIndex<arith::MaximumFOp, arith::CmpFOp, arith::CmpFPredicate>(
          builder, inValue, inIndex, outValue, outIndex,
          arith::CmpFPredicate::OGT);
    } else {
      codeGenWithIndex<arith::MinimumFOp, arith::CmpFOp, arith::CmpFPredicate>(
          builder, inValue, inIndex, outValue, outIndex,
          arith::CmpFPredicate::OLT);
    }
  } else if (isa<IntegerType>(elemType)) {
    IntegerType::SignednessSemantics sgn =
        cast<IntegerType>(elemType).getSignedness();
    if (reduce_kind == ReduceWithIndexKind::MAX) {
      if (sgn == IntegerType::SignednessSemantics::Signed ||
          sgn == IntegerType::SignednessSemantics::Signless) {
        codeGenWithIndex<arith::MaxSIOp, arith::CmpIOp, arith::CmpIPredicate>(
            builder, inValue, inIndex, outValue, outIndex,
            arith::CmpIPredicate::sgt);
      } else {
        llvm::report_fatal_error(
            "Unsigned reduce_with_index is not currently supported by HFusion");
      }
    } else {
      if (sgn == IntegerType::SignednessSemantics::Signed ||
          sgn == IntegerType::SignednessSemantics::Signless) {
        codeGenWithIndex<arith::MinSIOp, arith::CmpIOp, arith::CmpIPredicate>(
            builder, inValue, inIndex, outValue, outIndex,
            arith::CmpIPredicate::slt);
      } else {
        llvm::report_fatal_error(
            "Unsigned reduce_with_index is not currently supported by HFusion");
      }
    }
  } else {
    llvm::report_fatal_error("unsupported element type for reduce_with_index");
  }
}

#ifndef __LLVM_MAJOR_VERSION_22_COMPATIBLE__
std::function<void(ImplicitLocOpBuilder &, Block &, ArrayRef<NamedAttribute>)>
#else
std::function<void(ImplicitLocOpBuilder &, Block &, ArrayRef<NamedAttribute>,
                   function_ref<InFlightDiagnostic()>)>
#endif
ReduceWithIndexOp::getRegionBuilder() {
  return [](ImplicitLocOpBuilder &b, Block &block,
            ArrayRef<NamedAttribute> attrs
#ifdef __LLVM_MAJOR_VERSION_22_COMPATIBLE__
            ,
            function_ref<InFlightDiagnostic()> emitError
#endif
         ) {
    // check numArgs
    constexpr int kNumArgsWithoutIndex = 3;
    auto numArgs = block.getNumArguments();
#ifndef NDEBUG
    constexpr int kNumArgsWithIndex = 4;
    assert((numArgs == kNumArgsWithoutIndex || numArgs == kNumArgsWithIndex) &&
           "ReduceWithIndexOp regionBuilder expects 3 or 4 block args");
#endif
    // obtain reduce_kind
    ReduceWithIndexKind reduce_kind = ReduceWithIndexKind::MIN;
    auto reduce_kind_iter =
        llvm::find_if(attrs, [&](const NamedAttribute &attr) {
          return attr.getName() == "reduce_kind";
        });
    assert(reduce_kind_iter != attrs.end() && "reduce_kind not found");
    auto reduce_kind_attr =
        llvm::dyn_cast<ReduceWithIndexKindAttr>(reduce_kind_iter->getValue());
    assert(reduce_kind_attr && "failed to get reduce_kind_attr");
    reduce_kind = reduce_kind_attr.getReduceWithIndexKind();
    // get elem type
    Type elemType =
        block.getArgument(0)
            .getType(); // these are wrappers of pointers to shared storage
    // TODO: currently only supports one reduction dimension
    // get **the** reduction dimension
    int64_t theDimension = -1;
    auto dimensions_iter =
        llvm::find_if(attrs, [&](const NamedAttribute &attr) {
          return attr.getName() == "dimensions";
        });
    auto dimensions_attr =
        llvm::dyn_cast<DenseI64ArrayAttr>(dimensions_iter->getValue());
    theDimension = dimensions_attr[0];
    // build region (TODO: how to properly update loc?)
    OpBuilder builder(block.getArgument(0).getContext());
    builder.setInsertionPointToEnd(&block);
    if (numArgs == kNumArgsWithoutIndex) {
      codeGenWithoutIndexDispatch(builder, block, elemType, theDimension,
                                  reduce_kind);
    } else {
      codeGenWithIndexDispatch(builder, block, elemType, reduce_kind);
    }
  };
}

void ReduceWithIndexOp::getEffects(
    SmallVectorImpl<SideEffects::EffectInstance<MemoryEffects::Effect>>
        &effects) {
  getGenericEffectsImpl(effects, cast<linalg::LinalgOp>(getOperation()));
}

ParseResult ReduceWithIndexOp::parse(OpAsmParser &parser,
                                     OperationState &result) {
  // ParseResult parser.parse...()
  // For "ParseResult", failure is true in a Boolean context

  // cannot reuse Linalg's parseDstStyleOp since it ignores <max>/<min> before
  // ins/outs

  // parse attr-dict
  if (parser.parseOptionalAttrDict(result.attributes))
    return failure();

  // parse <max> or <min>
  // The second argument of ReduceWithIndexKindAttr::parse is **not** used in
  // its implementation.
  result.addAttribute("reduce_kind",
                      ReduceWithIndexKindAttr::parse(parser, Type{}));

  // parse ins and outs
  // TODO: parseCommonStructuredOpParts also handles
  // optional result.propertiesAttr and optional result.attributes,
  // which are **not** needed here.
  SmallVector<Type, 2> inputTypes;
  SmallVector<Type, 2> outputTypes;
  if (parseCommonStructuredOpParts(parser, result, inputTypes, outputTypes))
    return failure();

  // parse dimensions
  if (parser.parseKeyword("dimensions") || parser.parseEqual())
    return failure();
  result.addAttribute("dimensions", DenseI64ArrayAttr::parse(parser, Type{}));

  // parse optional result types
  if (!(parser.parseOptionalArrow())) { // TODO: this is a complicated bool
                                        // condition
    SmallVector<Type, 2> outputTensorsTypes;
    if (parser.parseTypeList(outputTensorsTypes)) // incorrect parser type
      return failure();
    result.addTypes(outputTensorsTypes);
  }

  // build the region
  OpBuilder opBuilder(parser.getContext());
  fillStructuredOpRegion(opBuilder, *(result.addRegion()), inputTypes,
                         outputTypes, result.attributes.getAttrs(),
                         result.location, getRegionBuilder());

  return success();
}

void ReduceWithIndexOp::print(OpAsmPrinter &p) {
  // attr-dict
  p.printOptionalAttrDict(getOperation()->getAttrs(),
                          /*elidedAttrs=*/{"operandSegmentSizes", "reduce_kind",
                                           "dimensions",
                                           "hfusion.memoized_indexing_maps"});
  p << ' ';

  // reduce_kind
  auto reduceKindAttr = getReduceKindAttr();
  reduceKindAttr.print(p);
  p << ' ';

  // inputs
  auto inputs = getInputs();
  if (!inputs.empty())
    p << "ins(" << inputs << " : " << inputs.getTypes() << ") ";

  // inits
  auto inits = getInits();
  if (!inits.empty())
    p << "outs(" << inits << " : " << inits.getTypes() << ") ";

  // dimensions
  auto dimensionsAttr = getDimensionsAttr();
  p << "dimensions = ";
  dimensionsAttr.print(p);
  p << ' ';

  // result type
  auto resultTypes = getOperation()->getResultTypes();
  if (resultTypes.begin() != resultTypes.end()) {
    p << " -> ";
    llvm::interleaveComma(resultTypes, p);
  }
}

/// Return the arith reduction kind of a reduce_with_index.
static arith::AtomicRMWKind getReduceWithIndexRMWKind(ReduceWithIndexOp op,
                                                      Type elemType) {
  ReduceWithIndexKind kind = op.getReduceKind().getReduceWithIndexKind();
  bool isMax =
      kind == ReduceWithIndexKind::MAX || kind == ReduceWithIndexKind::MAXUI;
  if (isa<FloatType>(elemType))
    return isMax ? arith::AtomicRMWKind::maximumf
                 : arith::AtomicRMWKind::minimumf;
  // Unsignedness is carried either by the MAXUI/MINUI kinds or, on regbase
  // archs, by the `unsigned_src` attribute.
  bool isUnsigned = kind == ReduceWithIndexKind::MAXUI ||
                    kind == ReduceWithIndexKind::MINUI || op.getUnsignedSrc();
  if (isMax)
    return isUnsigned ? arith::AtomicRMWKind::maxu : arith::AtomicRMWKind::maxs;
  return isUnsigned ? arith::AtomicRMWKind::minu : arith::AtomicRMWKind::mins;
}

/// If result index is not used, replace hfusion.reduce_with_index with
/// linalg.reduce.
struct ReplaceWithLinalgReduce : public OpRewritePattern<ReduceWithIndexOp> {
  using OpRewritePattern<ReduceWithIndexOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(ReduceWithIndexOp reduceWithIndexOp,
                                PatternRewriter &rewriter) const override {
    if (!(reduceWithIndexOp.hasPureTensorSemantics()))
      return failure();

    Value indexResult = reduceWithIndexOp.getResult()[1];
    if (!(indexResult.getUses().empty()))
      return failure();

    Value inValue = reduceWithIndexOp.getInputs()[0];
    Value outValue = reduceWithIndexOp.getInits()[0];
    Value shapeResult = reduceWithIndexOp.getResult()[0];
    Type elemType = getElementTypeOrSelf(inValue.getType());

    arith::AtomicRMWKind rmwKind =
        getReduceWithIndexRMWKind(reduceWithIndexOp, elemType);
    auto linalgReduceOp = rewriter.create<linalg::ReduceOp>(
        inValue.getLoc(), ValueRange{inValue}, ValueRange{outValue},
        reduceWithIndexOp.getDimensions(),
        [&](OpBuilder &nestedBuilder, Location nestedLoc,
            ValueRange blockArgs) {
          Value result = arith::getReductionOp(
              rmwKind, nestedBuilder, nestedLoc, blockArgs[0], blockArgs[1]);
          nestedBuilder.create<linalg::YieldOp>(nestedLoc, result);
        });
    rewriter.replaceAllUsesWith(shapeResult,
                                linalgReduceOp.getODSResults(0)[0]);
    rewriter.eraseOp(reduceWithIndexOp);
    return success();
  }
};

/// Folds a plain `linalg.reduce` that recomputes the very value this
/// `hfusion.reduce_with_index` already produces, so that only one full-width
/// pass over the tile is left.  This is the shape Triton's
///   chunk_max = tl.max(x); chunk_arg = tl.argmax(x)
/// reaches us in:
///   %v    = linalg.reduce (maximumf) ins(%src) outs(fill -inf)  // value used
///   %wi:2 = hfusion.reduce_with_index {already_initialize_init} <max>
///             ins(%src, %idx) outs(...)                          // index used
/// `%wi#0` is the reduced value but is thrown away, while `%v` computes it a
/// second time.  The two agree because the reduction's init is already the
/// identity (`already_initialize_init`) and the plain reduction's init is the
/// matching identity constant.
///
/// Both bodies are matched structurally rather than positionally: the yielded
/// value has to be produced by a binary op over the two accumulator operands,
/// and the declared `reduce_kind` has to agree with it.  A body that was
/// reshaped or had other ops fused into it is therefore rejected instead of
/// being folded into a value it no longer computes.
struct FoldPlainReduceIntoReduceWithIndex
    : public OpRewritePattern<ReduceWithIndexOp> {
  using OpRewritePattern<ReduceWithIndexOp>::OpRewritePattern;

  /// True when `init` fills the identity element of the max/min combiner
  /// `binOp` (i.e. `-inf` for max, `+inf` for min), which is what makes the
  /// plain reduction equal to the one with an already-normalized init.
  static bool isIdentityInit(Value init, Operation &binOp) {
    auto fillOp = init.getDefiningOp<linalg::FillOp>();
    if (!fillOp || fillOp.getInputs().size() != 1)
      return false;
    auto cstOp = fillOp.getInputs()[0].getDefiningOp<arith::ConstantOp>();
    if (!cstOp)
      return false;
    auto floatAttr = dyn_cast<FloatAttr>(cstOp.getValue());
    if (!floatAttr)
      return false;

    StringRef name = binOp.getName().getStringRef();
    bool isMax = name.contains("max");
    bool isMin = name.contains("min");
    if (isMax == isMin)
      return false;
    const llvm::APFloat &initValue = floatAttr.getValue();
    return initValue.isInfinity() &&
           (isMax ? initValue.isNegative() : !initValue.isNegative());
  }

  /// Returns the value combiner of a reduction body that is still in the shape
  /// the region builder emits:
  ///   ^bb0(%elem, ..., %acc, ...):
  ///     %v = <combiner>(%elem, %acc)
  ///     linalg.yield(%v, ...)
  /// The combiner has to combine the reduced element (`block argument 0`) with
  /// the accumulator (`block argument numInputs`, in either order, max/min
  /// commute). Anything else -- the yielded value was post-processed, an op was
  /// fused between the element and the combiner, or the accumulator is combined
  /// with itself -- returns null, so a body that no longer reduces exactly the
  /// source is never mistaken for the plain reduction.
  static Operation *getValueCombiner(Region &region, unsigned numYieldedValues,
                                     unsigned numInputs) {
    if (!region.hasOneBlock() || region.front().empty())
      return nullptr;
    Block &block = region.front();
    if (block.getNumArguments() < numInputs + 1)
      return nullptr;
    auto yieldOp = dyn_cast<linalg::YieldOp>(block.getTerminator());
    if (!yieldOp || yieldOp.getValues().size() != numYieldedValues)
      return nullptr;

    Operation *combiner = yieldOp.getValues()[0].getDefiningOp();
    if (!combiner || combiner->getBlock() != &block ||
        combiner->getNumOperands() != 2 || combiner->getNumResults() != 1)
      return nullptr;

    Value element = block.getArgument(0);
    Value accumulator = block.getArgument(numInputs);
    bool combinesElement = false;
    bool combinesAccumulator = false;
    for (Value operand : combiner->getOperands()) {
      if (operand == element)
        combinesElement = true;
      else if (operand == accumulator)
        combinesAccumulator = true;
      else
        return nullptr;
    }
    // Both sides have to take part: combining the accumulator with itself would
    // just fold the init, not the source, and combining the element with itself
    // is not a reduction over the source either.
    if (!combinesElement || !combinesAccumulator)
      return nullptr;
    return combiner;
  }

  /// The declared `reduce_kind` must agree with the combiner found in the body,
  /// so a MAX op whose value body computes a min -- or whose body was reshaped
  /// into something else -- is rejected instead of being trusted blindly.
  static bool matchesReduceKind(ReduceWithIndexOp op, Operation &combiner) {
    StringRef name = combiner.getName().getStringRef();
    bool isMax = name.contains("max");
    bool isMin = name.contains("min");
    if (isMax == isMin)
      return false;
    switch (op.getReduceKind().getReduceWithIndexKind()) {
    case ReduceWithIndexKind::MAX:
      return isMax;
    case ReduceWithIndexKind::MIN:
      return isMin;
    // Integer reductions never reach the fold: the identity init accepted below
    // is a float, and only the float argmin/argmax normalization marks the init
    // as normalized.
    case ReduceWithIndexKind::MAXUI:
    case ReduceWithIndexKind::MINUI:
      return false;
    }
    return false;
  }

  LogicalResult matchAndRewrite(ReduceWithIndexOp op,
                                PatternRewriter &rewriter) const override {
    static constexpr llvm::StringLiteral kAlreadyInitializeInit =
        "already_initialize_init";
    if (!op.hasPureTensorSemantics() || op->getResultTypes().size() < 2 ||
        !op->hasAttr(kAlreadyInitializeInit) || op.getInputs().empty())
      return failure();

    Value src = op.getInputs()[0];
    Value value = op.getResult()[0];
    Operation *opCombiner =
        getValueCombiner(op.getRegion(),
                         /*numYieldedValues=*/2,
                         /*numInputs=*/op.getInputs().size());
    if (!opCombiner || !matchesReduceKind(op, *opCombiner))
      return failure();

    for (Operation *user : llvm::make_early_inc_range(src.getUsers())) {
      auto reduceOp = dyn_cast<linalg::ReduceOp>(user);
      if (!reduceOp)
        continue;
      Operation *combiner = getValueCombiner(reduceOp.getRegion(),
                                             /*numYieldedValues=*/1,
                                             /*numInputs=*/1);
      if (!combiner || reduceOp.getNumResults() != 1 ||
          reduceOp.getInputs().size() != 1 || reduceOp.getInits().size() != 1 ||
          reduceOp.getDimensions() != op.getDimensions() ||
          reduceOp.getResult(0).getType() != value.getType())
        continue;
      if (combiner->getName() != opCombiner->getName() ||
          !isIdentityInit(reduceOp.getInits()[0], *combiner))
        continue;

      // In the Triton pattern above the plain reduction is emitted first, so
      // its uses sit before the reduce_with_index whose value we want to reuse.
      // Everything involved is side-effect free, so hoist the op -- together
      // with the pure producers of its operands, typically the `tensor.empty`
      // inits -- in front of the plain reduction, unless an operand could not
      // be made available there.
      if (op->getBlock() != reduceOp->getBlock())
        continue;
      if (!op->isBeforeInBlock(reduceOp)) {
        SmallVector<Operation *> hoistable;
        auto dominatesReduce = [&](Value v) {
          Operation *def = v.getDefiningOp();
          return !def || (def->getBlock() == op->getBlock() &&
                          def->isBeforeInBlock(reduceOp));
        };
        bool operandsAvailable =
            llvm::all_of(op->getOperands(), [&](Value operand) {
              Operation *def = operand.getDefiningOp();
              if (!def)
                return true;
              if (dominatesReduce(operand))
                return true;
              // Only move producers that live in this block: moving an op
              // defined in an enclosing region into it would break the
              // dominance of its remaining uses.
              if (def->getBlock() != op->getBlock())
                return false;
              if (isMemoryEffectFree(def) &&
                  llvm::all_of(def->getOperands(), dominatesReduce)) {
                hoistable.push_back(def);
                return true;
              }
              return false;
            });
        if (!operandsAvailable)
          continue;
        for (Operation *def : hoistable)
          def->moveBefore(reduceOp);
        op->moveBefore(reduceOp);
      }

      rewriter.replaceAllUsesWith(reduceOp.getResult(0), value);
      rewriter.eraseOp(reduceOp);
      return success();
    }
    return failure();
  }
};

void ReduceWithIndexOp::getCanonicalizationPatterns(RewritePatternSet &results,
                                                    MLIRContext *context) {
  results.add<ReplaceWithLinalgReduce>(context);
  results.add<FoldPlainReduceIntoReduceWithIndex>(context);
}

LogicalResult ReduceWithIndexOp::verify() {
  if (getDimensions().size() <= 0 || getInputs().size() <= 0) {
    return emitError(
        "ReduceWithIndexOp requires positive number of dimensions and inputs");
  }
  auto inputType = llvm::cast<ShapedType>(getInputs()[0].getType());
  auto initType = llvm::cast<ShapedType>(getInits()[0].getType());

  DenseSet<int64_t> dimensionsToReduce;
  ArrayRef<int64_t> dimensionsRef = getDimensions();
  for (int64_t dimension : dimensionsRef) {
    if (dimension < 0 || dimension >= inputType.getRank()) {
      return emitOpError()
             << "dimensions for reduction should be in the range [0, "
             << (inputType.getRank() - 1) << "].";
    }
    dimensionsToReduce.insert(dimension);
  }

  auto inputDims = inputType.getShape();
  auto initDims = initType.getShape();

  // Input dimensions that will be left after the reduction.
  SmallVector<int64_t> reducedInputDims;
  for (const auto &en : llvm::enumerate(inputDims)) {
    if (dimensionsToReduce.count(en.index()) == 0)
      reducedInputDims.push_back(en.value());
  }

  if (reducedInputDims.size() != static_cast<size_t>(initType.getRank())) {
    return emitOpError() << "number of dimensions after reduction "
                         << reducedInputDims.size()
                         << " doesn't match the init rank "
                         << initType.getRank();
  }

  if (reducedInputDims != initDims)
    return emitOpError() << "init dimensions [" << initDims
                         << "] doesn't match input dimensions after reduction ["
                         << reducedInputDims << "]";
  return success();
}

} // namespace hfusion
} // namespace mlir

/// Pattern to fold cast into emtpy.
///
/// Before:
/// tensor.empty(shape1, dtype1) + hfusion.cast(dtype2)
///
/// After:
/// tensor.empty(shape1, dtype2)
///
/// Restrictions:
/// the output of cast op should be an empty op
struct FoldCastEmpty : public OpRewritePattern<hfusion::CastOp> {
  using OpRewritePattern<hfusion::CastOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(hfusion::CastOp castOp,
                                PatternRewriter &rewriter) const override {
    auto defEmptyOp = castOp.getInputs()[0].getDefiningOp<tensor::EmptyOp>();
    if (!defEmptyOp)
      return failure();
    auto output = castOp.getOutputs()[0];
    if (!output.getDefiningOp<tensor::EmptyOp>())
      return failure();
    rewriter.replaceOp(castOp, output);
    return success();
  }
};

struct ConstantFolding : public OpRewritePattern<hfusion::CastOp> {
  using OpRewritePattern<hfusion::CastOp>::OpRewritePattern;
  template <typename T> inline T roundToOdd(T x) const {
    T rounded = std::round(x);
    const double epsilon = 1e-9;
    if (std::fabs(std::fabs(x - std::floor(x)) - 0.5) < epsilon) {
      if (static_cast<int>(rounded) % 2 != 0) {
        if (x > 0) {
          rounded = std::floor(x);
        } else {
          rounded = std::ceil(x);
        }
      }
    }
    return rounded;
  }

  const llvm::fltSemantics &getFltSemantics(Type eltType) const {
    if (eltType.isF16())
      return llvm::APFloatBase::IEEEhalf();
    if (eltType.isF32())
      return llvm::APFloatBase::IEEEsingle();
    if (eltType.isF64()) {
      return llvm::APFloatBase::IEEEdouble();
    }
    return llvm::APFloatBase::Bogus();
  }

  APFloat::roundingMode getLLVMRoundingMode(RoundMode rMode) const {
    APFloat::roundingMode rm;
    switch (rMode) {
    case RoundMode::RINT:
      rm = APFloat::rmNearestTiesToEven;
      break;
    case RoundMode::ROUND:
      rm = APFloat::rmNearestTiesToAway;
      break;
    case RoundMode::FLOOR:
      rm = APFloat::rmTowardNegative;
      break;
    case RoundMode::CEIL:
      rm = APFloat::rmTowardPositive;
      break;
    case RoundMode::TRUNC:
      rm = APFloat::rmTowardZero;
      break;
    case RoundMode::ODD:
      // let Dynamic denote round to odd
      rm = llvm::RoundingMode::Dynamic;
      break;
    default:
      rm = llvm::RoundingMode::Invalid;
    }
    return rm;
  }

  LogicalResult castfpToInt(APSInt &ret, const APFloat &oldAPVal,
                            RoundMode rMode) const {
    APFloat::roundingMode rm = getLLVMRoundingMode(rMode);
    if (rm == llvm::RoundingMode::Dynamic) {
      ret =
          static_cast<int64_t>(roundToOdd<double>(oldAPVal.convertToDouble()));
      return success();
    }
    bool isExact;
    auto status = oldAPVal.convertToInteger(ret, rm, &isExact);
    if ((status != APFloat::opStatus::opOK) &&
        (status != APFloat::opStatus::opInexact)) {
      return failure();
    }
    return success();
  }

  void castIntToFp(APInt &oldAPVal, APFloat &ret, bool signless,
                   const llvm::fltSemantics &sem, RoundMode rMode) const {
    APFloat::roundingMode rm = getLLVMRoundingMode(rMode);
    if (rm == llvm::RoundingMode::Dynamic) {
      ret = APFloat(sem, oldAPVal);
      return;
    }
    ret.convertFromAPInt(oldAPVal, !signless, rm);
  }

  std::optional<DenseIntOrFPElementsAttr>
  intToIntAttr(RankedTensorType &outputTensorType, RoundMode &roundMode,
               DenseIntOrFPElementsAttr &denseAttr) const {
    auto origArray = denseAttr.getValues<IntegerAttr>();
    SmallVector<APInt> newArray;
    Type outputDataType = outputTensorType.getElementType();
    bool signless = outputDataType.isSignlessInteger();
    if (denseAttr.isSplat()) {
      const auto size = origArray.size();
      APInt oldAPVal = origArray[0].getValue();
      APInt newAPVal =
          signless
              ? oldAPVal.zextOrTrunc(outputDataType.getIntOrFloatBitWidth())
              : oldAPVal.sextOrTrunc(outputDataType.getIntOrFloatBitWidth());
      newArray = SmallVector<APInt>(size, newAPVal);
    } else {
      for (auto ele : origArray) {
        APInt oldAPVal = ele.getValue();
        APInt newAPVal =
            signless
                ? oldAPVal.zextOrTrunc(outputDataType.getIntOrFloatBitWidth())
                : oldAPVal.sextOrTrunc(outputDataType.getIntOrFloatBitWidth());
        newArray.push_back(newAPVal);
      }
    }
    return DenseIntElementsAttr::get(outputTensorType, newArray);
  }

  std::optional<DenseIntOrFPElementsAttr>
  intToFpAttr(RankedTensorType &outputTensorType, RoundMode &roundMode,
              DenseIntOrFPElementsAttr &denseAttr) const {
    auto origArray = denseAttr.getValues<IntegerAttr>();
    bool signless = denseAttr.getElementType().isSignlessInteger();
    SmallVector<APFloat> newArray;
    Type outputDataType = outputTensorType.getElementType();
    if (denseAttr.isSplat()) {
      const auto size = origArray.size();
      APInt oldAPVal = origArray[0].getValue();
      if (&getFltSemantics(outputDataType) == &llvm::APFloatBase::Bogus()) {
        return std::nullopt;
      }
      APFloat newAPVal(getFltSemantics(outputDataType));
      castIntToFp(oldAPVal, newAPVal, signless, getFltSemantics(outputDataType),
                  roundMode);
      newArray = SmallVector<APFloat>(size, newAPVal);
    } else {
      for (auto ele : origArray) {
        APInt oldAPVal = ele.getValue();
        if (&getFltSemantics(outputDataType) == &llvm::APFloatBase::Bogus()) {
          return std::nullopt;
        }
        APFloat newAPVal(getFltSemantics(outputDataType));
        castIntToFp(oldAPVal, newAPVal, signless,
                    getFltSemantics(outputDataType), roundMode);
        newArray.push_back(newAPVal);
      }
    }
    return DenseFPElementsAttr::get(outputTensorType, newArray);
  }

  std::optional<DenseIntOrFPElementsAttr>
  fpToIntAttr(RankedTensorType &outputTensorType, RoundMode &roundMode,
              DenseIntOrFPElementsAttr &denseAttr) const {
    auto origArray = denseAttr.getValues<FloatAttr>();
    SmallVector<APInt> newArray;
    if (denseAttr.isSplat()) {
      const auto size = origArray.size();
      APFloat oldAPVal = origArray[0].getValue();
      APSInt ret(outputTensorType.getElementTypeBitWidth(),
                 outputTensorType.isUnsignedInteger());
      if (failed(castfpToInt(ret, oldAPVal, roundMode))) {
        return std::nullopt;
      }
      newArray = SmallVector<APInt>(size, ret);
    } else {
      for (auto ele : origArray) {
        APFloat oldAPVal = ele.getValue();
        APSInt ret(outputTensorType.getElementTypeBitWidth(),
                   outputTensorType.isUnsignedInteger());
        if (failed(castfpToInt(ret, oldAPVal, roundMode))) {
          return std::nullopt;
        }
        newArray.push_back(ret);
      }
    }
    return DenseIntElementsAttr::get(outputTensorType, newArray);
  }

  LogicalResult getRoundToOddVal(Type &outputDataType, APFloat &aPVal) const {
    if (outputDataType.isF32()) {
      float f32Val = aPVal.convertToFloat();
      float f32ValAfterRounding = roundToOdd<float>(f32Val);
      aPVal = APFloat(f32ValAfterRounding);
    } else if (outputDataType.isF64()) {
      double f64Val = aPVal.convertToDouble();
      double f64ValAfterRounding = roundToOdd<double>(f64Val);
      aPVal = APFloat(f64ValAfterRounding);
    } else {
      return failure();
    }
    return success();
  }

  LogicalResult sameFloatTypeCast(const RoundMode &roundMode,
                                  const Type &outputDataType,
                                  APFloat &aPVal) const {
    // fp -> int -> fp if src and dst are the same type
    APSInt temp(64, 0);
    if (failed(castfpToInt(temp, aPVal, roundMode))) {
      return failure();
    }
    castIntToFp(temp, aPVal, true, getFltSemantics(outputDataType), roundMode);
    return success();
  }

  LogicalResult fpToFpSingle(APFloat &aPVal, Type inputDataType,
                             Type outputDataType, RoundMode roundMode) const {
    bool loseInfo;
    APFloat::roundingMode rMode = getLLVMRoundingMode(roundMode);
    if (rMode == llvm::RoundingMode::Dynamic) {
      return getRoundToOddVal(outputDataType, aPVal);
    }
    if (inputDataType == outputDataType) {
      return sameFloatTypeCast(roundMode, outputDataType, aPVal);
    }
    const auto &semantics = getFltSemantics(outputDataType);
    if (&semantics == &llvm::APFloatBase::Bogus())
      return failure();
    aPVal.convert(semantics, rMode, &loseInfo);
    return success();
  }

  std::optional<DenseIntOrFPElementsAttr>
  fpToFpAttr(RankedTensorType &outputTensorType, RoundMode &roundMode,
             DenseIntOrFPElementsAttr &denseAttr) const {
    auto origArray = denseAttr.getValues<FloatAttr>();

    Type outputDataType = outputTensorType.getElementType();
    SmallVector<APFloat> newArray;
    if (denseAttr.isSplat()) {
      const auto size = origArray.size();
      APFloat aPVal = origArray[0].getValue();
      if (failed(fpToFpSingle(aPVal, denseAttr.getElementType(), outputDataType,
                              roundMode))) {
        return std::nullopt;
      }
      newArray = SmallVector<APFloat>(size, aPVal);
    } else {
      for (auto ele : origArray) {
        APFloat aPVal = ele.getValue();
        if (failed(fpToFpSingle(aPVal, denseAttr.getElementType(),
                                outputDataType, roundMode))) {
          return std::nullopt;
        }
        newArray.push_back(aPVal);
      }
    }
    return DenseFPElementsAttr::get(outputTensorType, newArray);
  }

  std::optional<DenseIntOrFPElementsAttr>
  intToAnyAttr(RankedTensorType &outputTensorType, RoundMode &roundMode,
               DenseIntOrFPElementsAttr &denseAttr) const {
    if (isa<IntegerType>(outputTensorType.getElementType()))
      return intToIntAttr(outputTensorType, roundMode, denseAttr);
    if (isa<FloatType>(outputTensorType.getElementType()))
      return intToFpAttr(outputTensorType, roundMode, denseAttr);
    return std::nullopt;
  }

  std::optional<DenseIntOrFPElementsAttr>
  fpToAnyAttr(RankedTensorType &outputTensorType, RoundMode &roundMode,
              DenseIntOrFPElementsAttr &denseAttr) const {
    if (isa<IntegerType>(outputTensorType.getElementType()))
      return fpToIntAttr(outputTensorType, roundMode, denseAttr);
    if (isa<FloatType>(outputTensorType.getElementType()))
      return fpToFpAttr(outputTensorType, roundMode, denseAttr);
    return std::nullopt;
  }

  LogicalResult matchAndRewrite(hfusion::CastOp castOp,
                                PatternRewriter &rewriter) const override {
#if defined(BSPUB_DAVINCI_BISHENGIR) && BSPUB_DAVINCI_BISHENGIR
    if (isa<HiFloat8Type>(
            getElementTypeOrSelf(castOp.getInputs()[0].getType())) ||
        isa<HiFloat8Type>(
            getElementTypeOrSelf(castOp.getOutputs()[0].getType())))
      return failure();
#endif
    auto output = castOp.getOutputs()[0];
    auto tensorEmptyOp = output.getDefiningOp<tensor::EmptyOp>();
    if (!tensorEmptyOp)
      return failure();
    auto input = castOp.getInputs()[0];
    auto cstOp = input.getDefiningOp<arith::ConstantOp>();
    if (!cstOp || !isa<RankedTensorType>(cstOp.getType()))
      return failure();

    auto roundMode = castOp.getRoundMode();
    auto denseAttr = dyn_cast<DenseIntOrFPElementsAttr>(cstOp.getValue());
    if (!denseAttr)
      return failure();
    RankedTensorType outTensorType =
        dyn_cast<RankedTensorType>(output.getType());
    Type denseElmType = denseAttr.getElementType();
    // BF16 is not handled by this pattern
    if (denseElmType.isBF16() || denseElmType.isBF16()) {
      return failure();
    }

    std::optional<DenseIntOrFPElementsAttr> newArrAttr;

    if (isa<IntegerType>(denseElmType))
      newArrAttr = intToAnyAttr(outTensorType, roundMode, denseAttr);
    else if (isa<FloatType>(denseElmType))
      newArrAttr = fpToAnyAttr(outTensorType, roundMode, denseAttr);
    else
      return failure();

    if (!newArrAttr.has_value())
      return failure();

    rewriter.replaceOp(
        castOp, rewriter.create<arith::ConstantOp>(
                    castOp.getLoc(), output.getType(), (TypedAttr)*newArrAttr));
    return success();
  }
};

void CastOp::getCanonicalizationPatterns(RewritePatternSet &results,
                                         MLIRContext *context) {
  results.add<FoldCastEmpty, ConstantFolding>(context);
}

LogicalResult CastOp::verify() {
  auto roundMode = getRoundMode();
#if defined(BSPUB_DAVINCI_BISHENGIR) && BSPUB_DAVINCI_BISHENGIR
  if (roundMode == hfusion::RoundMode::HYBRID &&
      !isa<HiFloat8Type>(getElementTypeOrSelf(getOutputs()[0].getType())))
    return emitOpError("HYBRID rounding requires a HiFloat8 result");
#endif
  if (roundMode == hfusion::RoundMode::TRUNCWITHOVERFLOW) {
    auto inputType = getElementTypeOrSelf(getInputs()[0].getType());
    auto outputType = getElementTypeOrSelf(getOutputs()[0].getType());
    // TODO: constraint src to be only float type after bug fix
    if ((llvm::isa<FloatType>(inputType) || inputType.isInteger()) &&
        outputType.isInteger()) {
      return success();
    }
    return emitOpError(
        "inputs of castOp in TRUNCWITHOVERFLOW rounding mode "
        "must be float or integer type and outputs must be integer type");
  }
  return success();
}

LogicalResult InterleaveOp::verify() {
  int64_t inputSize = static_cast<int64_t>(getInput().size());
  if (inputSize != getInterLeaveChannelNums()) {
    return emitOpError("num of interleave op input must equal channel num");
  }

  auto outputType = llvm::dyn_cast<ShapedType>(getOutput().getType());
  int64_t interleaveAxis = outputType.getRank() - 1;
  if (outputType.isDynamicDim(interleaveAxis)) {
    // not check interleave axis with dynamic size
    return success();
  }
  if (outputType.getDimSize(interleaveAxis) % getInterLeaveChannelNums() != 0)
    return emitOpError("last dimension size of output RankedTensorType must be "
                       "multiples of current channel num");
  return success();
}

LogicalResult InterleaveOp::reifyResultShapes(
    OpBuilder &b, ReifiedRankedShapedTypeDims &reifiedReturnShapes) {
  ShapedType firstShape = cast<ShapedType>(getInput().front().getType());
  int64_t rank = firstShape.getRank();
  int64_t interleaveAxis = rank - 1;
  int64_t chanNum = this->getInterLeaveChannelNums();

  // output[i] = input[i],            if i != interleave_axis
  // output[i] = input[i] * chan_num, if i == interleave_axis
  SmallVector<OpFoldResult> outputShape =
      tensor::getMixedSizes(b, this->getLoc(), getInput().front());
  AffineExpr mulExpr = b.getAffineSymbolExpr(0) * b.getAffineSymbolExpr(1);
  auto reifySize = affine::makeComposedFoldedAffineApply(
      b, this->getLoc(), mulExpr,
      {outputShape.back(), b.getIndexAttr(chanNum)});
  outputShape[interleaveAxis] = reifySize;

  reifiedReturnShapes.push_back(outputShape);
  return success();
}

LogicalResult DeinterleaveOp::verify() {
  auto inputType = llvm::dyn_cast<ShapedType>(getInput().getType());
  if (inputType.getRank() < 1) {
    return emitOpError() << "requires input rank to be at least 1";
  }
  int64_t deinterleaveAxis = inputType.getRank() - 1;
  if (inputType.isDynamicDim(deinterleaveAxis)) {
    // not check deinterleave axis with dynamic size
    return success();
  }
  if (inputType.getDimSize(deinterleaveAxis) % getDeInterLeaveChannelNum() != 0)
    return emitOpError("last dimension size of input RankedTensorType must be "
                       "multiples of 2");

  if (static_cast<int64_t>(getOutput().size()) >= getDeInterLeaveChannelNum())
    return emitOpError("num of deinterleave op output is either one or zero");

  return success();
}

int64_t DeinterleaveOp::getDeInterLeaveChannelIdx() {
  return static_cast<int64_t>(getChannelIndex());
}

LogicalResult DeinterleaveOp::reifyResultShapes(
    OpBuilder &b, ReifiedRankedShapedTypeDims &reifiedReturnShapes) {
  ShapedType shapedType = cast<ShapedType>(getInput().getType());
  int64_t rank = shapedType.getRank();
  int64_t deinterleaveAxis = rank - 1;
  int64_t chanNum = this->getDeInterLeaveChannelNum();

  // output[i] = input[i],            if i != deinterleave_axis
  // output[i] = input[i] / chan_num, if i == deinterleave_axis
  SmallVector<OpFoldResult> outputShape =
      tensor::getMixedSizes(b, this->getLoc(), getInput());
  AffineExpr divExpr =
      b.getAffineSymbolExpr(0).floorDiv(b.getAffineSymbolExpr(1));
  auto reifySize = affine::makeComposedFoldedAffineApply(
      b, this->getLoc(), divExpr,
      {outputShape.back(), b.getIndexAttr(chanNum)});
  outputShape[deinterleaveAxis] = reifySize;

  reifiedReturnShapes.append(getNumResults(), outputShape);
  return success();
}

//===----------------------------------------------------------------------===//
// ArangeOp
//===----------------------------------------------------------------------===//
void ArangeOp::getOffsetFromValue(OpBuilder &builder, Location loc,
                                  Value &offset) {
  offset = offset == nullptr
               ? builder.createOrFold<arith::ConstantIndexOp>(loc, 0)
               : offset;
}

void ArangeOp::build(OpBuilder &odsBuilder, OperationState &odsState,
                     Value init) {
  SmallVector<Value, 8> strides;
  hfusion::ArangeOp::getStridesFromValue(odsBuilder, odsState.location, init,
                                         strides);
  hfusion::ArangeOp::build(odsBuilder, odsState, strides, init);
}

void ArangeOp::build(OpBuilder &odsBuilder, OperationState &odsState,
                     ValueRange strides, Value init) {
  Value offset = Value();
  hfusion::ArangeOp::getOffsetFromValue(odsBuilder, odsState.location, offset);
  SmallVector<Value, 8> inputs{offset};
  inputs.append(strides.begin(), strides.end());
  odsState.addOperands(offset);
  odsState.addOperands(strides);
  odsState.addOperands(init);
  if (isa<TensorType>(init.getType()))
    odsState.addTypes(init.getType());
  odsState.addAttribute("operandSegmentSizes",
                        odsBuilder.getDenseI32ArrayAttr(
                            {1, static_cast<int32_t>(strides.size()), 1}));
  Region &region = *odsState.addRegion();
  fillStructuredOpRegion(odsBuilder, region, ValueRange(inputs), init.getType(),
                         odsState.attributes.getAttrs(), odsState.location,
                         ArangeOp::getRegionBuilder());
}

void ArangeOp::build(OpBuilder &odsBuilder, OperationState &odsState,
                     Value offset, ValueRange strides, Value init) {
  hfusion::ArangeOp::getOffsetFromValue(odsBuilder, odsState.location, offset);
  SmallVector<Value, 8> inputs{offset};
  inputs.append(strides.begin(), strides.end());
  odsState.addOperands(inputs);
  odsState.addOperands(init);
  if (isa<TensorType>(init.getType()))
    odsState.addTypes(init.getType());
  odsState.addAttribute("operandSegmentSizes",
                        odsBuilder.getDenseI32ArrayAttr(
                            {1, static_cast<int32_t>(strides.size()), 1}));
  Region &region = *odsState.addRegion();
  fillStructuredOpRegion(odsBuilder, region, ValueRange(inputs), init.getType(),
                         odsState.attributes.getAttrs(), odsState.location,
                         ArangeOp::getRegionBuilder());
}

void ArangeOp::print(OpAsmPrinter &printer) {
  if (getOffset())
    printer << " offset[" << getOffset() << ']';
  printer << " strides[" << getStrides() << ']';

  printCommonStructuredOpParts(printer, {}, getInit());

  if (getResultTensor())
    printer << " -> " << getResultTensor().getType();
}

ParseResult ArangeOp::parse(OpAsmParser &parser, OperationState &result) {
  // Storage for operandSegmentSizes attribute, include the 1 for the must-have
  // init operand
  SmallVector<int32_t, 8> operandSizes;
  auto indexTy = IndexType::get(parser.getContext());
  bool hasOffset = false;
  if (succeeded(parser.parseOptionalKeyword("offset"))) {
    OpAsmParser::UnresolvedOperand offset;
    if (parser.parseLSquare() || parser.parseOperand(offset) ||
        parser.parseRSquare())
      return parser.emitError(parser.getNameLoc(), "Expecting offset");

    if (parser.resolveOperand(offset, indexTy, result.operands))
      return parser.emitError(parser.getNameLoc(),
                              "Expecting offset of index type");
    operandSizes.push_back(1);
    hasOffset = true;
  } else
    operandSizes.push_back(0);

  // There should be as many strides as dimensions of the init operand.
  SmallVector<OpAsmParser::UnresolvedOperand> strides;
  if (parser.parseKeyword("strides") ||
      parser.parseOperandList(strides, OpAsmParser::Delimiter::Square))
    return failure();

  if (parser.resolveOperands(strides, indexTy, result.operands))
    return parser.emitError(parser.getNameLoc(),
                            "Expecting strides to be of index type");

  SmallVector<Type, 1> inputTys;
  SmallVector<Type, 1> outputTys;
  if (parseCommonStructuredOpParts(parser, result, inputTys, outputTys, false))
    return failure();

  // Number of strides should equal to rank
  auto shapeTy = cast<ShapedType>(outputTys.back());
  int rank = shapeTy.getRank();

  operandSizes.push_back(rank);

  // Parse optional result type for tensors only
  if (parser.parseOptionalArrowTypeList(result.types)) {
    if (!isa<MemRefType>(shapeTy))
      return parser.emitError(parser.getCurrentLocation(),
                              "expecting tensor output for tensor init value");
  }

  // Insert operandSegmentSize attribute, push back another one for the init
  // operand
  operandSizes.push_back(1);
  result.addAttribute("operandSegmentSizes",
                      parser.getBuilder().getDenseI32ArrayAttr(operandSizes));

  // Generate the implicit block
  Location loc = result.location;
  Block &block = result.addRegion()->emplaceBlock();
  // Create the block arguments
  SmallVector<Type, 8> argTypes(rank, indexTy);
  if (hasOffset)
    argTypes.push_back(indexTy);
  argTypes.push_back(shapeTy.getElementType());
  block.addArguments(argTypes, SmallVector<Location>(argTypes.size(), loc));
  ImplicitLocOpBuilder builder(loc, parser.getContext());
  builder.setInsertionPointToStart(&block);
  // Build the region
#ifndef __LLVM_MAJOR_VERSION_22_COMPATIBLE__
  getRegionBuilder()(builder, block, result.attributes.getAttrs());
#else
  getRegionBuilder()(builder, block, result.attributes.getAttrs(),
                     [&]() { return mlir::emitError(builder.getLoc()); });
#endif

  return success();
}

std::string ArangeOp::getLibraryCallName() {
  return generateLibraryCallName(getOperation());
}

MutableOperandRange ArangeOp::getDpsInitsMutable() { return getInitMutable(); }

SmallVector<utils::IteratorType> ArangeOp::getIteratorTypesArray() {
  int64_t rank = getRank(getDpsInitOperand(0));
  return SmallVector<utils::IteratorType>(rank, utils::IteratorType::parallel);
}

ArrayAttr ArangeOp::getIndexingMaps() {
  SmallVector<AffineMap, 8> maps;
  auto builder = Builder(getContext());
  int rank = cast<ShapedType>(getInit().getType()).getRank();
  auto scalarMap = AffineMap::get(rank, 0, getContext());
  maps.append(rank, scalarMap);
  if (getOffset())
    maps.push_back(scalarMap);
  maps.push_back(AffineMap::getMultiDimIdentityMap(rank, getContext()));

  return builder.getAffineMapArrayAttr(maps);
}

#ifndef __LLVM_MAJOR_VERSION_22_COMPATIBLE__
std::function<void(ImplicitLocOpBuilder &, Block &, ArrayRef<NamedAttribute>)>
#else
std::function<void(ImplicitLocOpBuilder &, Block &, ArrayRef<NamedAttribute>,
                   function_ref<InFlightDiagnostic()>)>
#endif
ArangeOp::getRegionBuilder() {
  return [](ImplicitLocOpBuilder &builder, Block &block,
            ArrayRef<NamedAttribute> attrs
#ifdef __LLVM_MAJOR_VERSION_22_COMPATIBLE__
            ,
            function_ref<InFlightDiagnostic()> emitError
#endif
         ) {
    OpBuilder::InsertionGuard guard(builder);

    auto segmentSizes = cast_or_null<DenseI32ArrayAttr>(
        llvm::find_if(attrs, [](NamedAttribute attr) {
          return attr.getName() == "operandSegmentSizes";
        })->getValue());
    assert(segmentSizes && "Must have operandSegmentSizes attribute");
    // Check if offset exists
    Value offset;
    int argIdx = 0;
    int dim = 0;

    Type resultTy = block.getArguments().back().getType();
    if (segmentSizes[0])
      offset = block.getArgument(argIdx++);

    Value result = builder.create<arith::MulIOp>(
        block.getArgument(argIdx++), builder.create<linalg::IndexOp>(dim++));

    while (segmentSizes[1] > dim) {
      result = builder.create<arith::AddIOp>(
          result, builder.create<arith::MulIOp>(
                      block.getArgument(argIdx++),
                      builder.create<linalg::IndexOp>(dim++)));
    }

    if (offset)
      result = builder.create<arith::AddIOp>(result, offset);

    auto casted =
        builder
            .create<arith::IndexCastOp>(TypeRange{resultTy}, ValueRange{result})
            .getResult();
    builder.create<linalg::YieldOp>(casted);
  };
}

void ArangeOp::getStridesFromValue(OpBuilder &builder, Location loc, Value val,
                                   SmallVectorImpl<Value> &strides) {
  auto shapedTy = cast<ShapedType>(val.getType());
  Value constOne = builder.createOrFold<arith::ConstantIndexOp>(loc, 1);
  int rank = shapedTy.getRank();
  // Number of strides equal to number of ranks, fill with one's
  strides.append(rank, constOne);
  // Reverse iterater to fill rank from back to forward
  for (int dim = rank - 1; dim > 0; --dim) {
    Value size;
    if (isa<MemRefType>(shapedTy))
      size = builder.createOrFold<memref::DimOp>(loc, val, dim);
    else if (isa<TensorType>(shapedTy))
      size = builder.createOrFold<tensor::DimOp>(loc, val, dim);
    else
      llvm::report_fatal_error(
          "Expected arange to be initialized with tensor or memref type.");
    strides[dim - 1] =
        builder.createOrFold<arith::MulIOp>(loc, strides[dim], size);
  }
}

void ArangeOp::getEffects(
    SmallVectorImpl<SideEffects::EffectInstance<MemoryEffects::Effect>>
        &effects) {
  getGenericEffectsImpl(effects, cast<linalg::LinalgOp>(getOperation()));
}

//===----------------------------------------------------------------------===//
// isFiniteOp
//===----------------------------------------------------------------------===//

/// isFiniteOp decompose:
/// eg.
/// isFiniteOp = !(isnanOp(x) || isinfOp(x))
FailureOr<SmallVector<Value>>
IsFiniteOp::decomposeOperation(PatternRewriter &b) {
  auto loc = getLoc();
  auto input = getInput();

  auto emptyInf = utils::createEmptyOp(b, loc, getResult());
  auto emptyNan = utils::createEmptyOp(b, loc, getResult());

  // create IsInfOp and IsNanOp
  auto isInf = b.create<hfusion::IsInfOp>(loc, emptyInf.getType(), input);
  auto isNan = b.create<hfusion::IsNanOp>(loc, emptyNan.getType(), input);
  auto isInfReuslt = isInf.getResult();
  auto isNanResult = isNan.getResult();

  auto emptyVorOp = utils::createEmptyOp(b, loc, getResult());
  auto vorOp =
      hfusion::createBinaryOp<hfusion::ElemwiseBinaryOp, hfusion::BinaryFn,
                              hfusion::BinaryFnAttr>(
          b, loc, hfusion::BinaryFn::vor, {isInfReuslt, isNanResult},
          ValueRange(emptyVorOp));

  auto emptyVnot = utils::createEmptyOp(b, loc, getResult());
  auto vnotOp = hfusion::createUnaryOp<hfusion::ElemwiseUnaryOp,
                                       hfusion::UnaryFn, hfusion::UnaryFnAttr>(
      b, loc, hfusion::UnaryFn::vnot, ValueRange{vorOp->getResults()},
      ValueRange{emptyVnot});

  return SmallVector<Value>{vnotOp->getResults()};
}

//===----------------------------------------------------------------------===//
// GatherOp
//===----------------------------------------------------------------------===//

struct GatherUnitDimCanonicalization : public OpRewritePattern<GatherOp> {
  using OpRewritePattern<GatherOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(GatherOp gatherOp,
                                PatternRewriter &rewriter) const override {
    Value src = gatherOp.getDpsInputs()[0];
    Value index = gatherOp.getDpsInputs()[1];
    Value output = gatherOp.getDpsInits()[0];
    int64_t gatherAxis = (int64_t)gatherOp.getAxis();
    auto srcShape = utils::getShape(src.getType());
    auto indexShape = utils::getShape(index.getType());
    auto outShape = utils::getShape(output.getType());

    if (srcShape.size() == 1) {
      return failure();
    }
    if (srcShape[gatherAxis] != 1) {
      return failure();
    }
    if (indexShape[gatherAxis] == 1) {
      rewriter.replaceOp(gatherOp, src);
      return success();
    }
    SmallVector<ReassociationIndices> reassociation;
    if (gatherAxis > 0) {
      for (int64_t i = 0; i < gatherAxis - 1; ++i)
        reassociation.push_back({i});
      reassociation.push_back({gatherAxis - 1, gatherAxis});
      for (int64_t i = gatherAxis + 1; i < (int)srcShape.size(); ++i)
        reassociation.push_back({i});
    } else {
      reassociation.push_back({0, 1});
      for (int64_t i = 2; i < (int)srcShape.size(); ++i)
        reassociation.push_back({i});
    }
    SmallVector<int64_t> newShape;
    for (int64_t i = 0; i < (int)srcShape.size(); ++i) {
      if (i == gatherAxis)
        continue;
      newShape.push_back(srcShape[i]);
    }
    RankedTensorType collapsedType =
        RankedTensorType::get(newShape, getElementTypeOrSelf(src));
    auto collapseOp = rewriter.create<tensor::CollapseShapeOp>(
        src.getLoc(), collapsedType, src, reassociation);
    rewriter.setInsertionPointAfter(gatherOp);
    auto broadcastOp = rewriter.create<linalg::BroadcastOp>(
        gatherOp->getLoc(), collapseOp.getResult(), output, gatherAxis);
    rewriter.replaceAllUsesWith(gatherOp.getResults(),
                                broadcastOp->getResults());
    rewriter.eraseOp(gatherOp);
    return success();
  }
};

void GatherOp::getCanonicalizationPatterns(RewritePatternSet &results,
                                           MLIRContext *context) {
  results.add<GatherUnitDimCanonicalization>(context);
}

std::string GatherOp::getLibraryCallName() {
  return generateLibraryCallName(getOperation());
}

MutableOperandRange GatherOp::getDpsInitsMutable() { return getInitMutable(); }

SmallVector<utils::IteratorType> GatherOp::getIteratorTypesArray() {
#if BISHENGIR_BUILD_STANDALONE_IR_ONLY
  llvm::report_fatal_error("Not implemented");
#else
  SmallVector<utils::IteratorType> result(getInit().getType().getRank() + 1,
                                          utils::IteratorType::parallel);
  // The gather dim for indicies and src each take a loop, since we want the src
  // loop (reduction dim) to be on the inside, we set the gatherDim+1 to reduce
  result[getAxis() + 1] = utils::IteratorType::gather;
  return result;
#endif // BISHENGIR_BUILD_STANDALONE_IR_ONLY
}

/// The source gather axis will be inside the index gather axis. For src
/// <ixjxk>, indices <ixlxk> and gather axis 1, we want the resulting loop nest
/// to look like this:
///
/// for i ...
///   for l ...    <- parallel axis in indices corresponding to gather axis
///     for j ...  <- gather axis (cannot be tiled)
///       for k ...
ArrayAttr GatherOp::getIndexingMaps() {
  MLIRContext *ctx = getContext();
  int64_t numIters = getInit().getType().getRank() + 1;
  SmallVector<AffineExpr> dims(numIters);
  auto dimsArrayRef = MutableArrayRef(dims);
  bindDimsList(ctx, dimsArrayRef);

  // Create the src and indexing affine expressions according to the desired
  // loop order
  const auto gatherDim = getAxis();
  auto dimsBeforeGatherAxis = dimsArrayRef.take_front(gatherDim);
  // The gather dim for indicies and src each take a loop, thus the +2
  auto dimsAfterGatherAxis = dimsArrayRef.drop_front(2 + gatherDim);

  // We want src dim to be on the inside
  AffineExpr idxGatherDim = dims[gatherDim];
  AffineExpr srcGatherDim = dims[gatherDim + 1];

  // The dims up until the gather axis are the same for src and idx
  auto srcDims = llvm::concat<AffineExpr>(
      dimsBeforeGatherAxis, MutableArrayRef{srcGatherDim}, dimsAfterGatherAxis);
  auto idxDims = llvm::concat<AffineExpr>(
      dimsBeforeGatherAxis, MutableArrayRef{idxGatherDim}, dimsAfterGatherAxis);

  // Dance to convert from concat_range to ArrayRef used by affine map
  auto srcDimVec = llvm::to_vector(srcDims);
  auto idxDimVec = llvm::to_vector(idxDims);

  auto srcMap = AffineMapAttr::get(AffineMap::get(numIters, 0, srcDimVec, ctx));
  auto indexMap =
      AffineMapAttr::get(AffineMap::get(numIters, 0, idxDimVec, ctx));
  // Init has the same indexing map as index
  return ArrayAttr::get(ctx, {srcMap, indexMap, indexMap});
}

void GatherOp::getEffects(
    SmallVectorImpl<SideEffects::EffectInstance<MemoryEffects::Effect>>
        &effects) {
  getGenericEffectsImpl(effects, cast<linalg::LinalgOp>(getOperation()));
}

void GatherOp::build(OpBuilder &odsBuilder, OperationState &odsState, Value src,
                     Value indices, Value init, int64_t gather_axis) {
  odsState.addAttribute(getAttributeNames()[0],
                        IntegerAttr::get(odsBuilder.getI64Type(), gather_axis));
  auto resultTy = dyn_cast<TensorType>(init.getType());
  buildStructuredOp(odsBuilder, odsState, resultTy, {src, indices}, init, {},
                    getRegionBuilder());
}

/// Creates the following body:
///   %iter = linalg.index <gatherAxis>
///   %cmp = arith.cmpi eq, <indexVal>, %iter
///   %sel = arith.select %cmp, <srcVal>, <outVal>
///   linalg.yield %sel
#ifndef __LLVM_MAJOR_VERSION_22_COMPATIBLE__
std::function<void(ImplicitLocOpBuilder &, Block &, ArrayRef<NamedAttribute>)>
#else
std::function<void(ImplicitLocOpBuilder &, Block &, ArrayRef<NamedAttribute>,
                   function_ref<InFlightDiagnostic()>)>
#endif
GatherOp::getRegionBuilder() {
  return [](ImplicitLocOpBuilder &builder, Block &block,
            ArrayRef<NamedAttribute> attrs
#ifdef __LLVM_MAJOR_VERSION_22_COMPATIBLE__
            ,
            function_ref<InFlightDiagnostic()> emitError
#endif
         ) {
    assert(block.getNumArguments() == 3 &&
           "GatherOp expecting 3 block arguments");
    Value srcVal = block.getArgument(0);
    Value indexVal = block.getArgument(1);
    Value outVal = block.getArgument(2);
    StringRef kAxisName = GatherOp::getGatherAxisAttrName();
    const NamedAttribute *axisAttr =
        llvm::find_if(attrs, [kAxisName](NamedAttribute attr) {
          return attr.getName().strref() == kAxisName;
        });

    assert(axisAttr && "gather axis attribute must exist");
    assert(isa<IntegerAttr>(axisAttr->getValue()) &&
           "gather axis attribute must be an integer");
    int64_t gatherAxis = cast<IntegerAttr>(axisAttr->getValue()).getInt();
    // Since the src index is the inside the indices loop, need to increment 1
    // to get the value at the corresponding index
    Value iterIdx = builder.create<linalg::IndexOp>(gatherAxis + 1);
    if (iterIdx.getType() != indexVal.getType())
      iterIdx = builder.create<arith::IndexCastOp>(indexVal.getType(), iterIdx);

    Value isIndexVal = builder.create<arith::CmpIOp>(arith::CmpIPredicate::eq,
                                                     iterIdx, indexVal);
    Value yieldVal =
        builder.create<arith::SelectOp>(isIndexVal, srcVal, outVal);
    builder.create<linalg::YieldOp>(yieldVal);
  };
}

void GatherOp::print(OpAsmPrinter &p) {
  // attr-dict
  p.printOptionalAttrDict(getOperation()->getAttrs(),
                          /*elidedAttrs=*/getAttributeNames());
  printCommonStructuredOpParts(p, {getSrc(), getIndex()}, getInit());
  p << ' ';
  p.printKeywordOrString(getGatherAxisAttrName());
  p << " = " << getAxis();
  if (getNumResults())
    p.printArrowTypeList(getResultTypes());
}

ParseResult GatherOp::parse(OpAsmParser &p, OperationState &result) {
  // Parse attr-dict
  if (p.parseOptionalAttrDict(result.attributes))
    return failure();

  SmallVector<Type, 2> inputTypes;
  SmallVector<Type, 1> outputTypes;
  if (parseCommonStructuredOpParts(p, result, inputTypes, outputTypes,
                                   /*OperandSegmentSizes*/ false))
    return failure();

  StringRef kAxisAttrName = getAttributeNames()[0];
  int64_t axis;
  if (p.parseKeyword(kAxisAttrName) || p.parseEqual() || p.parseInteger(axis))
    return failure();

  result.addAttribute(
      kAxisAttrName,
      IntegerAttr::get(IntegerType::get(p.getContext(), 64), axis));

  // Parse optional result type
  if (p.parseOptionalArrowTypeList(result.types))
    return failure();

  // Build implicit region
  OpBuilder opBuilder(p.getContext());
  fillStructuredOpRegion(opBuilder, *(result.addRegion()), inputTypes,
                         outputTypes, result.attributes.getAttrs(),
                         result.location, getRegionBuilder());

  return success();
}

LogicalResult GatherOp::verify() {
  unsigned gatherAxis = getAxis();
  for (auto [dim, srcDim, initDim] : llvm::enumerate(
           getSrc().getType().getShape(), getInit().getType().getShape())) {
    if (dim == gatherAxis) {
      continue;
    }
    if (srcDim != initDim)
      return emitOpError("All dimensions must match except the gather axis");
  }

  // Result must be same type as init if present
  if (hasPureTensorSemantics()) {
    if (getNumResults() != 1)
      return emitOpError(
          "Expecting single result for gather op with tensor semantics");
    if (getResult().front().getType() != getInit().getType())
      return emitOpError(
          "Expecting gather op to have same result type as init type");
  }
  return success();
}

/// Since hardware vgather instruction can only support gathering on the last
/// dimension, we decompose gather ops that does not have the axis as the last
/// dimension, into loops performing gather with scalar. e.g.
///
/// hfusion.gather from <16x16x16> with index <16x2x16>
/// ==== Transform into ===>
/// scf.for i = 0 -> 16
///   scf.for j = 0 -> 2
///     scf.for k = 0 -> 16
///       idx = tensor.extract index[i, j, k]
///       extract = tensor.extract src[i, idx, k]
///       insert = tensor.insert extract into dest[i, j, k]
///
FailureOr<SmallVector<Value>> GatherOp::decomposeOperation(PatternRewriter &b) {
  // According to numpy.take_along_axis (which triton.gather calls), the
  // dimensions that are not the gather axis are just broadcasts of the index
  OpBuilder::InsertionGuard guard(b);

  // Only match gathers with tensor semantics. Otherwise if the hardware can
  // support this instruction (gather axis = innermost dim and no cast needed),
  // then we do not match
  if (!this->hasPureTensorSemantics())
    return failure();

  b.setInsertionPoint(getOperation());

  Location loc = getLoc();
  Value src = getSrc();
  Value idx = getIndex();
  Value init = getInit();
  unsigned gatherAxis = getAxis();

  auto idxElmTy = getElementTypeOrSelf(idx);
  if (idxElmTy.isInteger(64)) {
    auto idx32 = castTo(b, idx, b.getI32Type());
    auto newGatherOp = b.create<GatherOp>(loc, src, idx32, init, gatherAxis);
    return SmallVector<Value>{newGatherOp.getResult()};
  }

  const auto rank = static_cast<unsigned>(getSrc().getType().getRank());
  auto srcElmTy = getElementTypeOrSelf(src);
  // Do not decompose if gather axis is last axis - can use gather instruction
  if (gatherAxis == rank - 1 && !srcElmTy.isInteger(64))
    return failure();

  ModuleOp moduleOp = getOperation()->getParentOfType<ModuleOp>();
  bool isRegBasedArch = hacc::utils::isRegBasedArch(moduleOp);
  if (gatherAxis != rank - 1) {
    if (isRegBasedArch)
      return failure();
  }

  Value cst0 = b.create<arith::ConstantIndexOp>(loc, 0);
  Value cst1 = b.create<arith::ConstantIndexOp>(loc, 1);
  Value idxGatherDimSize = b.create<tensor::DimOp>(loc, idx, gatherAxis);

  SmallVector<scf::ForOp> loopNest;

  // Create nested for loops encapsulating the dimensions that needs
  // decompose
  auto nestFor = [&](Value upperBound) -> Value {
    Value iterArg =
        loopNest.empty() ? init : loopNest.back().getRegionIterArg(0);
    auto forOp = b.create<scf::ForOp>(loc, cst0, upperBound, cst1, iterArg);
    if (isRegBasedArch)
      forOp->setAttr(kVgatherDecomposeAttr, UnitAttr::get(b.getContext()));
    if (!loopNest.empty())
      b.create<scf::YieldOp>(loc, forOp.getResult(0));
    loopNest.push_back(forOp);
    b.setInsertionPointToStart(forOp.getBody());
    return forOp.getInductionVar();
  };

  SmallVector<Value> idxOffset;
  for (unsigned i = 0; i < rank; ++i) {
    if (i == gatherAxis) {
      idxOffset.push_back(nestFor(idxGatherDimSize));
    } else {
      Value upperBound = b.create<tensor::DimOp>(loc, src, i);
      idxOffset.push_back(nestFor(upperBound));
    }
  }

  // Index needs to extract the single element
  Value idxElement = b.create<tensor::ExtractOp>(loc, idx, idxOffset);
  Type idxTy = b.getIndexType();
  // Cast to index type
  if (idxElement.getType() != idxTy)
    idxElement = b.create<arith::IndexCastOp>(loc, idxTy, idxElement);

  // Extract element from src according to the index in the gather dim
  SmallVector<Value> srcOffset(idxOffset);
  srcOffset[gatherAxis] = idxElement;
  Value srcElement = b.create<tensor::ExtractOp>(loc, src, srcOffset);

  // Insert element extracted from src into dst
  // the offset is the same as index
  Value target = loopNest.back().getRegionIterArg(0);
  Value result = b.create<tensor::InsertOp>(loc, srcElement, target, idxOffset);
  b.create<scf::YieldOp>(loc, result);

  return SmallVector<Value>{loopNest.front().getResult(0)};
}

//===----------------------------------------------------------------------===//
// GatherMaskOp
//===----------------------------------------------------------------------===//

MutableOperandRange GatherMaskOp::getDpsInitsMutable() {
  return getInitMutable();
}

SmallVector<utils::IteratorType> GatherMaskOp::getIteratorTypesArray() {
#if BISHENGIR_BUILD_STANDALONE_IR_ONLY
  llvm::report_fatal_error("Not implemented");
#else
  mlir::Value initData = getInit()[0];
  mlir::Type initDataType = initData.getType();
  mlir::ShapedType initShapeType = mlir::cast<mlir::ShapedType>(initDataType);
  SmallVector<utils::IteratorType> result(initShapeType.getRank(),
                                          utils::IteratorType::parallel);
  return result;
#endif // BISHENGIR_BUILD_STANDALONE_IR_ONLY
}

ArrayAttr GatherMaskOp::getIndexingMaps() {
  MLIRContext *ctx = getContext();
  mlir::Value initData = getInit()[0];
  mlir::Type initDataType = initData.getType();
  mlir::ShapedType initShapeType = mlir::cast<mlir::ShapedType>(initDataType);
  int64_t numIters = initShapeType.getRank();

  SmallVector<AffineExpr> dims(numIters);
  auto dimsArrayRef = MutableArrayRef(dims);
  bindDimsList(ctx, dimsArrayRef);

  AffineMap identityMap = AffineMap::getMultiDimIdentityMap(numIters, ctx);
  AffineMapAttr identityMapAttr = AffineMapAttr::get(identityMap);

  AffineMap scalarMap =
      AffineMap::get(1, 0, getAffineConstantExpr(0, ctx), ctx);
  AffineMapAttr scalarMapAttr = AffineMapAttr::get(scalarMap);

  return ArrayAttr::get(
      ctx, {identityMapAttr, identityMapAttr, identityMapAttr, scalarMapAttr});
}

void GatherMaskOp::getEffects(
    SmallVectorImpl<SideEffects::EffectInstance<MemoryEffects::Effect>>
        &effects) {
  getGenericEffectsImpl(effects, cast<linalg::LinalgOp>(getOperation()));
}

void GatherMaskOp::build(OpBuilder &odsBuilder, OperationState &odsState,
                         Value src, Value mask, ValueRange init) {
  SmallVector<Type, 2> resultTys;
  for (Value initVal : init) {
    resultTys.push_back(initVal.getType());
  }

  buildStructuredOp(odsBuilder, odsState, resultTys, {src, mask}, init, {},
                    getRegionBuilder());
}

#ifndef __LLVM_MAJOR_VERSION_22_COMPATIBLE__
std::function<void(ImplicitLocOpBuilder &, Block &, ArrayRef<NamedAttribute>)>
#else
std::function<void(ImplicitLocOpBuilder &, Block &, ArrayRef<NamedAttribute>,
                   function_ref<InFlightDiagnostic()>)>
#endif
GatherMaskOp::getRegionBuilder() {
  return [](ImplicitLocOpBuilder &builder, Block &block,
            ArrayRef<NamedAttribute> attrs
#ifdef __LLVM_MAJOR_VERSION_22_COMPATIBLE__
            ,
            function_ref<InFlightDiagnostic()> emitError
#endif
         ) {
    Value srcVal = block.getArgument(0);
    Value maskVal = block.getArgument(1);
    ValueRange initArgs = block.getArguments().drop_front(2);

    Type i1Type = builder.getI1Type();
    if (maskVal.getType() != i1Type) {
      maskVal =
          builder.create<arith::TruncIOp>(builder.getLoc(), i1Type, maskVal);
    }

    SmallVector<Value, 2> yieldVals;
    for (size_t i = 0; i < initArgs.size(); ++i) {
      Value initVal = initArgs[i];
      if (i == 0) {
        yieldVals.push_back(
            builder.create<arith::SelectOp>(maskVal, srcVal, initVal));
      } else {
        yieldVals.push_back(builder.create<arith::ConstantOp>(
            builder.getLoc(), builder.getI32IntegerAttr(0)));
      }
    }

    builder.create<linalg::YieldOp>(builder.getLoc(), yieldVals);
  };
}

void GatherMaskOp::print(OpAsmPrinter &p) {
  p.printOptionalAttrDict(getOperation()->getAttrs(), /*elidedAttrs=*/{});
  printCommonStructuredOpParts(p, {getSrc(), getMask()}, getInit());
  if (getNumResults())
    p.printArrowTypeList(getResultTypes());
}

ParseResult GatherMaskOp::parse(OpAsmParser &p, OperationState &result) {
  if (p.parseOptionalAttrDict(result.attributes))
    return failure();

  SmallVector<Type, 2> inputTypes;
  SmallVector<Type, 1> outputTypes;
  if (parseCommonStructuredOpParts(p, result, inputTypes, outputTypes,
                                   /*OperandSegmentSizes*/ false)) {
    return failure();
  }

  if (p.parseOptionalArrowTypeList(result.types))
    return failure();

  OpBuilder opBuilder(p.getContext());
  fillStructuredOpRegion(opBuilder, *(result.addRegion()), inputTypes,
                         outputTypes, result.attributes.getAttrs(),
                         result.location, getRegionBuilder());

  return success();
}

LogicalResult GatherMaskOp::verify() {
  bool isTensorSemantic = hasPureTensorSemantics();
  bool isMemrefSemantic = hasPureBufferSemantics();
  // Check: must be pure tensor or pure memref semantics, cannot mix
  if (!isTensorSemantic && !isMemrefSemantic) {
    return emitOpError("must have pure tensor or pure memref semantics (cannot "
                       "mix tensor/memref operands)");
  }

  if (isTensorSemantic) {
    if (getNumResults() != 2) {
      return emitOpError(
                 "expecting exactly 2 result for tensor semantics, but got ")
             << getNumResults();
    }
    Value resultValue = getResult()[0];
    Type resultType = resultValue.getType();
    Type initType = getInit()[0].getType();
    if (resultType != initType) {
      return emitOpError("tensor semantics: result type (")
             << resultType << ") must match init type (" << initType << ")";
    }
  }

  // Memref semantics: no result allowed (memref is in-place write, no return
  // value)
  if (isMemrefSemantic) {
    if (getNumResults() != 0) {
      return emitOpError("expecting 0 results for memref semantics, but got ")
             << getNumResults();
    }
  }

  Value mask = getMask();
  Type maskElementType = getElementTypeOrSelf(mask);
  // Check: mask must be I1 or I8 (compatible with any shape, only check element
  // type)
  if (!maskElementType.isInteger(1) && !maskElementType.isInteger(8)) {
    return emitOpError("mask element type must be i1 or i8, but got ")
           << maskElementType;
  }

  auto getRank = [&](Value value) -> std::optional<int64_t> {
    Type type = value.getType();
    if (auto tensorTy = mlir::dyn_cast<RankedTensorType>(type)) {
      return tensorTy.getRank();
    }
    if (auto memrefTy = mlir::dyn_cast<MemRefType>(type)) {
      return memrefTy.getRank();
    }
    return -1;
  };

  std::optional<int64_t> srcRank = getRank(getSrc());
  std::optional<int64_t> maskRank = getRank(getMask());
  std::optional<int64_t> initRank = getRank(getInit()[0]);

  // Check: ranks must match for ranked types; skip for unranked types (adapt to
  // any shape)
  if (srcRank != -1 && maskRank != -1 && initRank != -1) {
    if (srcRank != maskRank || srcRank != initRank) {
      return emitOpError("src rank (")
             << srcRank.value() << "), mask rank (" << maskRank.value()
             << "), init rank (" << initRank.value()
             << ") must be the same (for ranked types)";
    }
  }

  Type srcElementType = getElementTypeOrSelf(getSrc());
  Type initElementType = getElementTypeOrSelf(getInit()[0]);
  if (srcElementType != initElementType) {
    return emitOpError("src element type (")
           << srcElementType << ") must match init element type ("
           << initElementType << ")";
  }
  return success();
}

//===----------------------------------------------------------------------===//
// CumsumOp
//===----------------------------------------------------------------------===//

namespace {
// Fold hfusion.cast i32→i64 into the following cumsum so the SIMT library call
// reads i32 directly and the separate cast kernel is dropped (1D dim0 only).
struct CumsumFuseSextInput : public OpRewritePattern<CumsumOp> {
  using OpRewritePattern<CumsumOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(CumsumOp op,
                                PatternRewriter &rewriter) const override {
    // Only the RegBase SIMT template can consume i32 input directly.
    // Keep the sign extension for the MemBase i64 scalar loop.
    auto moduleOp = op->getParentOfType<ModuleOp>();
    if (!moduleOp || !hacc::utils::isRegBasedArch(moduleOp))
      return failure();

    // Match cumsum(i64) whose producer is cast_signed i32 → i64, same shape.
    auto inputType = dyn_cast<RankedTensorType>(op.getInput().getType());
    auto outputType = dyn_cast<RankedTensorType>(op.getOutput().getType());
    if (!inputType || !outputType ||
        !inputType.getElementType().isInteger(64) ||
        !outputType.getElementType().isInteger(64))
      return failure();

    // Only 1D dim0 has the fused SIMT symbol.
    auto cumDims = op.getCumDims();
    if (cumDims.size() != 1 || cumDims[0] != 0 || inputType.getRank() != 1 ||
        !inputType.getShape().equals(outputType.getShape()))
      return failure();

    // Producer must be a sign-extending hfusion.cast i32 → i64.
    auto producer = op.getInput().getDefiningOp<hfusion::CastOp>();
    if (!producer)
      return failure();
    if (producer.getCast() != hfusion::TypeFn::cast_signed)
      return failure();
    if (producer.getInputs().empty())
      return failure();
    auto origInput = producer.getInputs()[0];
    auto producerInputType = dyn_cast<RankedTensorType>(origInput.getType());
    if (!producerInputType ||
        !producerInputType.getElementType().isInteger(32) ||
        !producerInputType.getShape().equals(inputType.getShape()))
      return failure();

    rewriter.modifyOpInPlace(op, [&]() { op->setOperand(0, origInput); });
    // Erase the cast if it is now dead.
    if (producer->use_empty())
      rewriter.eraseOp(producer);
    return success();
  }
};
} // namespace

void CumsumOp::getCanonicalizationPatterns(RewritePatternSet &results,
                                           MLIRContext *context) {
  results.add<CumsumFuseSextInput>(context);
}

LogicalResult CumsumOp::verify() { return verifyCumOp(*this); }

//===----------------------------------------------------------------------===//
// CumprodOp
//===----------------------------------------------------------------------===//

LogicalResult CumprodOp::verify() { return verifyCumOp(*this); }

//===----------------------------------------------------------------------===//
// AtomicRMWOp
//===----------------------------------------------------------------------===//

void AtomicRMWOp::getEffects(
    SmallVectorImpl<SideEffects::EffectInstance<MemoryEffects::Effect>>
        &effects) {
  if (llvm::isa<MemRefType>(this->getInput().getType()))
    effects.emplace_back(MemoryEffects::Read::get(),
                         &getOperation()->getOpOperand(0), /*stage=*/0,
                         /*effectOnFullRegion=*/true,
                         SideEffects::DefaultResource::get());
  OpOperand &operand = this->getDstMutable();
  if (!llvm::isa<MemRefType>(operand.get().getType()))
    return;
  effects.emplace_back(MemoryEffects::Write::get(), &operand, /*stage=*/0,
                       /*effectOnFullRegion=*/true,
                       SideEffects::DefaultResource::get());
}

//===----------------------------------------------------------------------===//
// AtomicCasOp
//===----------------------------------------------------------------------===//

void AtomicCasOp::getEffects(
    SmallVectorImpl<SideEffects::EffectInstance<MemoryEffects::Effect>>
        &effects) {
  for (auto [index, operand] : llvm::enumerate(this->getInput())) {
    if (!llvm::isa<MemRefType>(operand.getType()))
      continue;
    effects.emplace_back(MemoryEffects::Read::get(),
                         &getOperation()->getOpOperand(index), /*stage=*/0,
                         /*effectOnFullRegion=*/true,
                         SideEffects::DefaultResource::get());
  }
  OpOperand &operand = this->getDstMutable();
  if (!llvm::isa<MemRefType>(operand.get().getType()))
    return;
  effects.emplace_back(MemoryEffects::Write::get(), &operand, /*stage=*/0,
                       /*effectOnFullRegion=*/true,
                       SideEffects::DefaultResource::get());
}

//===----------------------------------------------------------------------===//
// AtomicXchgOp
//===----------------------------------------------------------------------===//

void AtomicXchgOp::getEffects(
    SmallVectorImpl<SideEffects::EffectInstance<MemoryEffects::Effect>>
        &effects) {
  if (llvm::isa<MemRefType>(this->getInput().getType()))
    effects.emplace_back(MemoryEffects::Read::get(),
                         &getOperation()->getOpOperand(0), /*stage=*/0,
                         /*effectOnFullRegion=*/true,
                         SideEffects::DefaultResource::get());
  OpOperand &operand = this->getDstMutable();
  if (!llvm::isa<MemRefType>(operand.get().getType()))
    return;
  effects.emplace_back(MemoryEffects::Write::get(), &operand, /*stage=*/0,
                       /*effectOnFullRegion=*/true,
                       SideEffects::DefaultResource::get());
}

void AtomicXchgOp::build(OpBuilder &odsBuilder, OperationState &odsState,
                         TypeRange output, Value src, Value dst) {
  build(odsBuilder, odsState, output, src, dst, /*mask=*/nullptr);
}

//===----------------------------------------------------------------------===//
// HFusionDialect
//===----------------------------------------------------------------------===//
void HFusionDialect::getCanonicalizationPatterns(
    RewritePatternSet &results) const {
#if (!BISHENGIR_BUILD_STANDALONE_IR_ONLY)
  results.add<
      mlir::linalg::InlineDenseSplatToGenericRegion<hfusion::ElemwiseBinaryOp>,
      mlir::linalg::InlineDenseSplatToGenericRegion<hfusion::ElemwiseUnaryOp>,
      mlir::linalg::InlineDenseSplatToGenericRegion<hfusion::CompareOp>,
      mlir::linalg::InlineDenseSplatToGenericRegion<hfusion::CastOp>,
      mlir::linalg::SimplifySplatDenseForBinary<hfusion::ElemwiseBinaryOp>,
      mlir::linalg::SimplifySplatDenseForBinary<hfusion::CompareOp>>(
      getContext());
#endif // BISHENGIR_BUILD_STANDALONE_IR_ONLY
}

//===----------------------------------------------------------------------===//
// SortOp
//===----------------------------------------------------------------------===//

int64_t SortOp::getSignedSortAxis() {
  return getSortAxisAttr().getValue().getSExtValue();
}

LogicalResult SortOp::verify() {
  int64_t sortAxis = getSignedSortAxis();
  ShapedType srcVecType = cast<ShapedType>(getSrc().getType());
  if (sortAxis != srcVecType.getRank() - 1 && sortAxis != -1) {
    return emitOpError() << "Currently only tail axis sorting is supported";
  }
  return success();
}

//===----------------------------------------------------------------------===//
// HistogramOp
//===----------------------------------------------------------------------===//
LogicalResult HistogramOp::verify() {
  auto inTy = dyn_cast<RankedTensorType>(getInput().getType());
  auto outTy = dyn_cast<RankedTensorType>(getOutput().getType());
  Value mask = getMask();

  // Input/output must be ranked tensors
  if (!inTy || !outTy)
    return emitOpError() << "requires ranked tensor types for input and output";

  // Input element type must be i32 or i64
  Type inEltTy = inTy.getElementType();
  if (!isa<IntegerType>(inEltTy) || (inEltTy.getIntOrFloatBitWidth() != 8 &&
                                     inEltTy.getIntOrFloatBitWidth() != 16 &&
                                     inEltTy.getIntOrFloatBitWidth() != 32 &&
                                     inEltTy.getIntOrFloatBitWidth() != 64))
    return emitOpError() << "input element type must be i8, i16, i32, i64, u8";

  // Output must be 1D statically sized
  if (outTy.getRank() != 1)
    return emitOpError() << "output must be rank-1";
  if (!outTy.hasStaticShape())
    return emitOpError() << "output must have static shape";

  // Output element type must be i32 or i64
  Type outEltTy = outTy.getElementType();
  if (!isa<IntegerType>(outEltTy) || (outEltTy.getIntOrFloatBitWidth() != 32 &&
                                      outEltTy.getIntOrFloatBitWidth() != 64))
    return emitOpError() << "output element type must be i32 or i64";

  // Output length must match num_bins
  auto bins = static_cast<int64_t>(getNumBins());
  if (outTy.getDimSize(0) != bins)
    return emitOpError() << "output length (" << outTy.getDimSize(0)
                         << ") must equal num_bins (" << bins << ")";

  // If mask is provided, it must match input shape
  if (mask) {
    auto maskTy = dyn_cast<RankedTensorType>(mask.getType());
    if (!maskTy)
      return emitOpError() << "mask must be a ranked tensor";
    if (maskTy.getElementType() != IntegerType::get(getContext(), 1) &&
        maskTy.getElementType() != IntegerType::get(getContext(), 8) &&
        maskTy.getElementType() != IntegerType::get(getContext(), 16))
      return emitOpError() << "mask element type must be i1, i8, or i16";
    if (maskTy.getShape() != inTy.getShape())
      return emitOpError() << "mask shape must match input shape";
  }

  return success();
}

Value createConstIntZero(OpBuilder &b, Location loc, Value src) {
  auto ty = cast<IntegerType>(src.getType());
#if !defined(__LLVM_MAJOR_VERSION_22_COMPATIBLE__) &&                          \
    !defined(BSPUB_DAVINCI_BISHENGIR_A5)
  return b.create<arith::ConstantIntOp>(loc, 0, ty);
#else
  return b.create<arith::ConstantIntOp>(loc, ty, static_cast<int64_t>(0));
#endif
}

Value buildHistogramWriteMask(OpBuilder &b, Location loc, Value maskI16,
                              Value i, Value isNeg, Value outRange) {
  // calc write mask
  Value maskCond;
  if (maskI16) {
    Value maskElem = b.create<tensor::ExtractOp>(loc, maskI16, ValueRange{i});
    maskCond = b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::ne, maskElem,
                                       createConstIntZero(b, loc, maskElem));
  } else {
    maskCond = b.create<arith::ConstantIntOp>(loc, 1, 1);
  }
  Value skipCond = b.create<arith::OrIOp>(loc, isNeg, outRange);
  return b.create<arith::AndIOp>(
      loc, maskCond,
      b.create<arith::XOrIOp>(loc, skipCond,
                              b.create<arith::ConstantIntOp>(loc, 1, 1)));
}

Value buildHistogramConditionalWrite(OpBuilder &b, Location loc, Value hist,
                                     Value binIdx, Value writeMask,
                                     Value oneOut) {
  auto ifOp = b.create<scf::IfOp>(loc, TypeRange{hist.getType()}, writeMask,
                                  /*withElseRegion=*/true);
  {
    // then: extract + addi + insert
    OpBuilder::InsertionGuard g(b);
    b.setInsertionPointToStart(ifOp.thenBlock());
    Value oldVal = b.create<tensor::ExtractOp>(loc, hist, ValueRange{binIdx});
    Value newVal = b.create<arith::AddIOp>(loc, oldVal, oneOut);
    Value updatedHist =
        b.create<tensor::InsertOp>(loc, newVal, hist, ValueRange{binIdx});
    b.create<scf::YieldOp>(loc, updatedHist);
  }
  {
    // else: yield original hist
    OpBuilder::InsertionGuard g(b);
    b.setInsertionPointToStart(ifOp.elseBlock());
    b.create<scf::YieldOp>(loc, hist);
  }
  return ifOp.getResult(0);
}

FailureOr<SmallVector<Value>>
HistogramOp::decomposeOperation(PatternRewriter &b) {
  OpBuilder::InsertionGuard guard(b);
  b.setInsertionPoint(getOperation());

  Location loc = getLoc();
  auto inputBins = static_cast<int64_t>(getNumBins());
  Value input = getInput();
  Value mask = getMask();

  auto inTy = cast<RankedTensorType>(input.getType());
  auto outTy = cast<RankedTensorType>(getOutput().getType());
  Type outEltTy = outTy.getElementType();
  [[maybe_unused]] Type idxTy = b.getIndexType();

  // Helpers
  auto cstIdx = [&](int64_t v) -> Value {
    return b.create<arith::ConstantIndexOp>(loc, v);
  };
  auto cstOut = [&](int64_t v) -> Value {
    return b.create<arith::ConstantOp>(loc, b.getIntegerAttr(outEltTy, v));
  };

  // Constants
  Value c0 = cstIdx(0);
  Value c1 = cstIdx(1);
  Value bins = cstIdx(inputBins);
  Value oneOut = cstOut(1);
  Value zeroOut = cstOut(0);

  // Create zero-initialized histogram tensor
  Value histEmpty = b.create<tensor::EmptyOp>(loc, outTy.getShape(), outEltTy);
  Value histInit =
      b.create<linalg::FillOp>(loc, zeroOut, histEmpty).getResult(0);

  // Upper bound: number of elements in input
  Value ub = inTy.hasStaticShape() ? cstIdx(inTy.getDimSize(0))
                                   : b.create<tensor::DimOp>(loc, input, 0);

  // If mask is provided and is i1, extend it to i16 for later use in the loop
  Value maskI16 = mask;
  if (mask) {
    auto maskTy = cast<RankedTensorType>(mask.getType());
    if (maskTy.getElementType().getIntOrFloatBitWidth() == 1) {
      maskI16 = castTo(b, mask, b.getIntegerType(16));
    }
  }

  // Single loop over input elements
  auto forOp = b.create<scf::ForOp>(loc, c0, ub, c1, ValueRange{histInit});
  {
    OpBuilder::InsertionGuard bodyGuard(b);
    b.setInsertionPointToStart(forOp.getBody());

    Value i = forOp.getInductionVar();
    Value hist = forOp.getRegionIterArg(0);
    // calc safe index for histogram
    Value elem = b.create<tensor::ExtractOp>(loc, input, ValueRange{i});

    Value isNeg = b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::ult, elem,
                                          createConstIntZero(b, loc, elem));
    Value elemIdx = b.create<arith::IndexCastUIOp>(loc, b.getIndexType(), elem);
    Value posIdx = b.create<arith::SelectOp>(loc, isNeg, c0, elemIdx);
    Value outRange =
        b.create<arith::CmpIOp>(loc, arith::CmpIPredicate::uge, posIdx, bins);
    Value safeIdx = b.create<arith::SelectOp>(loc, outRange, c0, posIdx);
    Value writeMask =
        buildHistogramWriteMask(b, loc, maskI16, i, isNeg, outRange);
    Value resultHist = buildHistogramConditionalWrite(b, loc, hist, safeIdx,
                                                      writeMask, oneOut);
    b.create<scf::YieldOp>(loc, resultHist);
  }

  Value finalHist = forOp.getResult(0);
  return SmallVector<Value>{finalHist};
}

void MatMulMxOp::build(OpBuilder &builder, OperationState &state, Value inputA,
                       Value inputB, Value scaleA, Value scaleB, Value acc) {
  build(builder, state, /*result=*/acc.getType(), inputA, inputB, scaleA,
        scaleB, acc, /*lhsFormat=*/DataformatAttr{},
        /*rhsFormat=*/DataformatAttr{});
}

LogicalResult MatMulMxOp::verify() {
  auto inputATy = mlir::cast<ShapedType>(getInputA().getType());
  auto inputBTy = mlir::cast<ShapedType>(getInputB().getType());
  auto lhsFormat = getLhsFormat();
  auto rhsFormat = getRhsFormat();
  if (lhsFormat.has_value() != rhsFormat.has_value())
    return emitOpError()
           << "lhsFormat and rhsFormat must be specified together";
  if (!lhsFormat && (inputATy.getElementType().isInteger(8) ||
                     inputBTy.getElementType().isInteger(8)))
    return emitOpError()
           << "format attributes are required for 8-bit integer inputs";
  // Both inputs share the same storage K, so their packing factors must match.
  if ((lhsFormat == hfusion::Dataformat::FP4E2M1_T) !=
      (rhsFormat == hfusion::Dataformat::FP4E2M1_T))
    return emitOpError() << "mixed FP4 and non-FP4 formats are unsupported";

  // Integer storage is interpreted by its format. Typed FP8 values already
  // carry that information and must agree before software emulation.
  auto matchesFormat = [](Type element, Dataformat format) {
    return element.isInteger(8) ||
           (isa<Float8E5M2Type>(element) && format == Dataformat::FP8E5M2_T) ||
           (isa<Float8E4M3FNType>(element) && format == Dataformat::FP8E4M3_T);
  };
  if (lhsFormat && (!matchesFormat(inputATy.getElementType(), *lhsFormat) ||
                    !matchesFormat(inputBTy.getElementType(), *rhsFormat)))
    return emitOpError("format attributes must match typed FP8 inputs");

  auto resultTy = mlir::cast<ShapedType>(getResult().getType());
  if (!inputATy.hasRank() || !inputBTy.hasRank() || inputATy.getRank() != 2 ||
      inputBTy.getRank() != 2)
    return emitOpError("requires both inputs to have rank 2");
  if (!resultTy.hasRank() || resultTy.getRank() != 2)
    return emitOpError("requires output to have rank 2");

  static constexpr int dim0 = 0;
  static constexpr int dim1 = 1;
  if (inputATy.getDimSize(dim1) != inputBTy.getDimSize(dim0))
    return emitOpError()
           << "requires inner dimension of matmul matrix to match";

  if (resultTy.getDimSize(dim0) != inputATy.getDimSize(dim0) ||
      resultTy.getDimSize(dim1) != inputBTy.getDimSize(dim1))
    return emitOpError() << "requires output shape to match with input shapes";

  // if acc is provided
  if (getAcc()) {
    auto accTy = mlir::cast<ShapedType>(getAcc().getType());
    if (!accTy.hasRank() || accTy.getRank() != resultTy.getRank())
      return emitOpError() << "acc and output should have the same shape";

    for (int dim = 0; dim < accTy.getRank(); dim++) {
      if (accTy.getDimSize(dim) != resultTy.getDimSize(dim))
        return emitOpError() << "acc and output should have the same shape";
    }
  }

  return success();
}

bool MatMulMxOp::canLowerToMmadMx(Value a, Value b) {
  // HFusion formats are forwarded as integer attributes to HIVM.
  static_assert(static_cast<unsigned>(Dataformat::FP8E5M2_T) ==
                static_cast<unsigned>(hivm::HIVMMatmulDataformat::FP8E5M2_T));
  static_assert(static_cast<unsigned>(Dataformat::FP8E4M3_T) ==
                static_cast<unsigned>(hivm::HIVMMatmulDataformat::FP8E4M3_T));
  static_assert(static_cast<unsigned>(Dataformat::FP4E2M1_T) ==
                static_cast<unsigned>(hivm::HIVMMatmulDataformat::FP4E2M1_T));
  // Read storage K before folding transposes into the HIVM flags.
  auto aType = cast<ShapedType>(a.getType());
  auto lhsFormat = getLhsFormat();
  auto rhsFormat = getRhsFormat();
  // In HFusion the scales are [M, groups] and [N, groups]. Each E8M0
  // value covers 32 logical elements, or 16 bytes for packed FP4.
  int64_t storageK = aType.getDimSize(1);
  if (!aType.hasStaticShape() ||
      !cast<ShapedType>(b.getType()).hasStaticShape() ||
      !cast<ShapedType>(getAcc().getType()).hasStaticShape())
    return false;
  uint64_t lhs = lhsFormat ? static_cast<uint64_t>(*lhsFormat) : 0;
  int64_t groupWidth =
      hivm::getMmadMxScaleGroupWidth(aType.getElementType(), lhs);
  auto hasScaleShape = [&](Value scale, int64_t rows) {
    auto type = cast<ShapedType>(scale.getType());
    return type.hasRank() &&
           type.getShape() == ArrayRef<int64_t>{rows, storageK / groupWidth};
  };
  if (!hasScaleShape(getScaleA(), aType.getDimSize(0)) ||
      !hasScaleShape(getScaleB(), cast<ShapedType>(b.getType()).getDimSize(1)))
    return false;

  auto isTransposed = [](Value value) {
    auto transpose = value.getDefiningOp<linalg::TransposeOp>();
    return transpose && transpose.getPermutation() == ArrayRef<int64_t>{1, 0};
  };
  return hivm::isNativeMmadMx(
      getOperation(), aType.getElementType(), getElementTypeOrSelf(b.getType()),
      getElementTypeOrSelf(getScaleA().getType()),
      getElementTypeOrSelf(getScaleB().getType()),
      getElementTypeOrSelf(getAcc().getType()), lhsFormat && rhsFormat, lhs,
      rhsFormat ? static_cast<uint64_t>(*rhsFormat) : 0, storageK,
      isTransposed(a), isTransposed(b));
}

FailureOr<SmallVector<Value>>
MatMulMxOp::decomposeOperation(PatternRewriter &builder) {
  Value a = getInputA();
  Value b = getInputB();
  auto aType = dyn_cast<RankedTensorType>(a.getType());
  auto bType = dyn_cast<RankedTensorType>(b.getType());
  if (!aType || !bType || canLowerToMmadMx(a, b))
    return failure();

  // Software emulation broadcasts each scale over 32 FP8 values. It cannot
  // unpack integer storage or construct dynamically sized temporaries.
  if (!isFP8(aType.getElementType()) || !isFP8(bType.getElementType()) ||
      !getElementTypeOrSelf(getAcc().getType()).isF32())
    return failure();

  constexpr int64_t scaleGroupSize = 32;
  auto scaleAType = dyn_cast<RankedTensorType>(getScaleA().getType());
  auto scaleBType = dyn_cast<RankedTensorType>(getScaleB().getType());
  if (!scaleAType || !scaleBType || !aType.hasStaticShape() ||
      !bType.hasStaticShape() || aType.getDimSize(1) <= 0 ||
      aType.getDimSize(1) % scaleGroupSize != 0)
    return failure();
  int64_t groups = aType.getDimSize(1) / scaleGroupSize;
  if (scaleAType.getShape() != ArrayRef<int64_t>{aType.getDimSize(0), groups} ||
      scaleBType.getShape() != ArrayRef<int64_t>{bType.getDimSize(1), groups})
    return failure();

  OpBuilder::InsertionGuard guard(builder);
  builder.setInsertionPoint(getOperation());
  Location location = getLoc();

  Value c = getAcc();
  Value scaleA = getScaleA();
  Value scaleB = getScaleB();

  auto shapeScaleA = scaleAType.getShape();
  auto shapeScaleB = scaleBType.getShape();

  // Cast scale to u16 (unsigned)
  const Type i16Ty = builder.getI16Type();
  Value scaleAI16 =
      castTo(builder, scaleA, i16Ty, hfusion::TypeFn::cast_unsigned,
             hfusion::UnsignedMode::UI2UI);
  Value scaleBI16 =
      castTo(builder, scaleB, i16Ty, hfusion::TypeFn::cast_unsigned,
             hfusion::UnsignedMode::UI2UI);

  // scale <<= 7
  auto shlFnAttr = builder.getNamedAttr(
      "fun", builder.getAttr<hfusion::BinaryFnAttr>(hfusion::BinaryFn::shli));

#if !defined(__LLVM_MAJOR_VERSION_22_COMPATIBLE__) &&                          \
    !defined(BSPUB_DAVINCI_BISHENGIR_A5)
  Value const7 =
      builder.create<arith::ConstantIntOp>(location, 7, builder.getI16Type());
#else
  Value const7 =
      builder.create<arith::ConstantIntOp>(location, builder.getI16Type(), 7);
#endif

  Value emptyScaleAI16 = builder.create<tensor::EmptyOp>(
      location, RankedTensorType::get(shapeScaleA, i16Ty), ValueRange{});
  Value sevenA =
      builder.create<linalg::FillOp>(location, const7, emptyScaleAI16)
          .getResult(0);
  Value scaleAShl = builder
                        .create<hfusion::ElemwiseBinaryOp>(
                            location, ValueRange{scaleAI16, sevenA},
                            ValueRange{emptyScaleAI16}, shlFnAttr)
                        ->getResult(0);

  Value emptyScaleBI16 = builder.create<tensor::EmptyOp>(
      location, RankedTensorType::get(shapeScaleB, i16Ty), ValueRange{});
  Value sevenB =
      builder.create<linalg::FillOp>(location, const7, emptyScaleBI16)
          .getResult(0);
  Value scaleBShl = builder
                        .create<hfusion::ElemwiseBinaryOp>(
                            location, ValueRange{scaleBI16, sevenB},
                            ValueRange{emptyScaleBI16}, shlFnAttr)
                        ->getResult(0);

  // Bitcast to bf16
  const Type bf16Ty = builder.getBF16Type();
  Value emptyScaleABF16 = builder.create<tensor::EmptyOp>(
      location, RankedTensorType::get(shapeScaleA, bf16Ty), ValueRange{});
  Value scaleABF16 = builder
                         .create<hfusion::BitcastOp>(
                             location, TypeRange{emptyScaleABF16.getType()},
                             ValueRange{scaleAShl}, ValueRange{emptyScaleABF16})
                         .getResult(0);
  Value emptyScaleBBF16 = builder.create<tensor::EmptyOp>(
      location, RankedTensorType::get(shapeScaleB, bf16Ty), ValueRange{});
  Value scaleBBF16 = builder
                         .create<hfusion::BitcastOp>(
                             location, TypeRange{emptyScaleBBF16.getType()},
                             ValueRange{scaleBShl}, ValueRange{emptyScaleBBF16})
                         .getResult(0);

  // Cast scale to f32
  const Type f32Ty = builder.getF32Type();
  Value scaleAF32 = castTo(builder, scaleABF16, f32Ty);
  Value scaleBF32 = castTo(builder, scaleBBF16, f32Ty);

  // Keep E8M0 scales and scaled operands in f32. Narrowing a scale such
  // as 2^-30 to f16 would turn every product in that group into zero.
  a = castTo(builder, a, f32Ty, hfusion::RoundMode::RINT);
  b = castTo(builder, b, f32Ty, hfusion::RoundMode::RINT);
  aType = cast<RankedTensorType>(a.getType());
  bType = cast<RankedTensorType>(b.getType());

  // Broadcast scale
  Value emptyScaleABroadcasted = builder.create<tensor::EmptyOp>(
      location,
      RankedTensorType::get({shapeScaleA[0], shapeScaleA[1], scaleGroupSize},
                            aType.getElementType()),
      ValueRange{});
  Value scaleABroadcasted =
      builder
          .create<linalg::BroadcastOp>(
              location, scaleAF32, emptyScaleABroadcasted, ArrayRef<int64_t>{2})
          .getResult()[0];
  SmallVector<ReassociationIndices> reassocIdxScaleA{{0}, {1, 2}};
  Value scaleACollapsed = builder.create<tensor::CollapseShapeOp>(
      location, scaleABroadcasted, reassocIdxScaleA);
  Value emptyScaleBBroadcasted = builder.create<tensor::EmptyOp>(
      location,
      RankedTensorType::get({shapeScaleB[0], shapeScaleB[1], scaleGroupSize},
                            bType.getElementType()),
      ValueRange{});
  Value scaleBBroadcasted =
      builder
          .create<linalg::BroadcastOp>(
              location, scaleBF32, emptyScaleBBroadcasted, ArrayRef<int64_t>{2})
          .getResult()[0];
  SmallVector<ReassociationIndices> reassocIdxScaleB{{0}, {1, 2}};
  Value scaleBCollapsed = builder.create<tensor::CollapseShapeOp>(
      location, scaleBBroadcasted, reassocIdxScaleB);

  // Transpose scale B
  auto scaleBCollapsedType = cast<RankedTensorType>(scaleBCollapsed.getType());
  auto shapeScaleBCollapsed = scaleBCollapsedType.getShape();
  SmallVector<int64_t> shapeScaleBTransposed{shapeScaleBCollapsed[1],
                                             shapeScaleBCollapsed[0]};
  Value emptyScaleBTransposed = builder.create<tensor::EmptyOp>(
      location,
      RankedTensorType::get(shapeScaleBTransposed,
                            scaleBCollapsedType.getElementType()),
      ValueRange{});
  Value scaleBTransposed =
      builder
          .create<linalg::TransposeOp>(location, scaleBCollapsed,
                                       emptyScaleBTransposed,
                                       ArrayRef<int64_t>{1, 0})
          ->getResult(0);

  // Multiply input and scale
#ifndef __LLVM_MAJOR_VERSION_22_COMPATIBLE__
  auto linalgFnAttr = builder.getNamedAttr(
      "fun", builder.getAttr<linalg::BinaryFnAttr>(linalg::BinaryFn::mul));
  Value emptyA = builder.create<tensor::EmptyOp>(location, aType, ValueRange{});
  Value emptyB = builder.create<tensor::EmptyOp>(location, bType, ValueRange{});
  Value aFinal = builder
                     .create<linalg::ElemwiseBinaryOp>(
                         location, ValueRange{a, scaleACollapsed},
                         ValueRange{emptyA}, linalgFnAttr)
                     ->getResult(0);
  Value bFinal = builder
                     .create<linalg::ElemwiseBinaryOp>(
                         location, ValueRange{b, scaleBTransposed},
                         ValueRange{emptyB}, linalgFnAttr)
                     ->getResult(0);
#else
  auto linalgKindAttr = builder.getNamedAttr(
      "kind", linalg::ElementwiseKindAttr::get(builder.getContext(),
                                               linalg::ElementwiseKind::mul));
  Value emptyA = builder.create<tensor::EmptyOp>(location, aType, ValueRange{});
  Value emptyB = builder.create<tensor::EmptyOp>(location, bType, ValueRange{});
  Value aFinal = builder
                     .create<linalg::ElementwiseOp>(
                         location, ValueRange{a, scaleACollapsed},
                         ValueRange{emptyA}, linalgKindAttr)
                     ->getResult(0);
  Value bFinal = builder
                     .create<linalg::ElementwiseOp>(
                         location, ValueRange{b, scaleBTransposed},
                         ValueRange{emptyB}, linalgKindAttr)
                     ->getResult(0);
#endif

  // Replace hfusion.matmul_mx with linalg.matmul
  return SmallVector<Value>{
      builder
          .create<linalg::MatmulOp>(location, ValueRange{aFinal, bFinal},
                                    ValueRange{c})
          ->getResult(0)};
}

//===----------------------------------------------------------------------===//
// GatherLoadOp
//===----------------------------------------------------------------------===//

LogicalResult GatherLoadOp::inferReturnTypes(
    MLIRContext *context, std::optional<Location> location,
    GatherLoadOp::Adaptor adaptor, SmallVectorImpl<Type> &inferredReturnTypes) {
  auto dstType = dyn_cast<RankedTensorType>(adaptor.getDst().getType());
  if (dstType)
    inferredReturnTypes.push_back(dstType);
  return success();
}

LogicalResult GatherLoadOp::verify() {
  auto indicesType = getIndices().getType();
  if (auto mask = getMask()) {
    if (mask.getType().getShape() != indicesType.getShape()) {
      return emitOpError("mask of hfusion::GatherLoadOp must have the same "
                         "shape and rank as indices");
    }
  }
  if (auto other = getOther()) {
    auto otherType = cast<RankedTensorType>(other.getType());
    if (otherType.getShape() != indicesType.getShape()) {
      return emitOpError("other of hfusion::GatherLoadOp must have the same "
                         "shape and rank as indices");
    }
    auto otherElementType = otherType.getElementType();
    if (otherElementType != getElementTypeOrSelf(getBase())) {
      return emitOpError("other of hfusion::GatherLoadOp must have the same "
                         "element type as base");
    }
  }
  return success();
}

void GatherLoadOp::getEffects(
    SmallVectorImpl<SideEffects::EffectInstance<MemoryEffects::Effect>>
        &effects) {
  effects.emplace_back(MemoryEffects::Read::get(), &getBaseMutable(),
                       SideEffects::DefaultResource::get());
  effects.emplace_back(MemoryEffects::Write::get(), &getDstMutable(),
                       SideEffects::DefaultResource::get());
}

//===----------------------------------------------------------------------===//
// ScatterStoreOp
//===----------------------------------------------------------------------===//

LogicalResult ScatterStoreOp::verify() {
  auto dataType = getData().getType();
  if (auto mask = getMask()) {
    if (mask.getType().getShape() != dataType.getShape()) {
      return emitOpError("mask of hfusion::ScatterStoreOp must have the same "
                         "shape and rank as data");
    }
  }
  return success();
}

void ScatterStoreOp::getEffects(
    SmallVectorImpl<SideEffects::EffectInstance<MemoryEffects::Effect>>
        &effects) {
  effects.emplace_back(MemoryEffects::Write::get(), &getBaseMutable(),
                       SideEffects::DefaultResource::get());
}

//===----------------------------------------------------------------------===//
// Conv1DOp
//===----------------------------------------------------------------------===//

int64_t Conv1DOp::getStrideW() { return getStride(); }

FailureOr<int64_t> Conv1DOp::getPaddingL() {
  return getConvPaddingAttrElement(getPaddingAttr(), /*spatialRank=*/1,
                                   /*symmetricDim=*/0, /*explicitSide=*/0,
                                   [&]() { return emitOpError(); });
}

FailureOr<int64_t> Conv1DOp::getPaddingR() {
  return getConvPaddingAttrElement(getPaddingAttr(), /*spatialRank=*/1,
                                   /*symmetricDim=*/0, /*explicitSide=*/1,
                                   [&]() { return emitOpError(); });
}

int64_t Conv1DOp::getDilationW() { return getDilation(); }

LogicalResult Conv1DOp::verify() {
  auto inputTy = mlir::dyn_cast<ShapedType>(getInput().getType());
  auto weightTy = mlir::dyn_cast<ShapedType>(getWeight().getType());
  auto initTy = mlir::dyn_cast<ShapedType>(getInit().getType());
  auto resultTy = mlir::dyn_cast<ShapedType>(getResult().getType());

  if (!inputTy || !weightTy || !initTy || !resultTy)
    return emitOpError()
           << "requires shaped types for input/weight/init/result";

  // init and result must be consistent
  if (initTy.getRank() != resultTy.getRank())
    return emitOpError() << "init and result must have the same rank";

  for (int i = 0; i < initTy.getRank(); ++i) {
    if (!initTy.isDynamicDim(i) && !resultTy.isDynamicDim(i) &&
        initTy.getDimSize(i) != resultTy.getDimSize(i))
      return emitOpError() << "init and result must have the same shape";
  }

  // input and init must be 2D or 3D and have same rank
  int64_t inputRank = inputTy.getRank();
  int64_t initRank = initTy.getRank();
  if (inputRank != initRank)
    return emitOpError() << "requires input and init to have the same rank";

  if (inputRank != 2 && inputRank != 3)
    return emitOpError() << "requires input and init to be 2D or 3D tensors";

  // weight must be [oC, iC/groups, wW]
  if (weightTy.getRank() != 3)
    return emitOpError()
           << "requires weight to have rank 3: [oC, iC/groups, wW]";

  // bias must be 1D if present, and match oC
  if (getBias()) {
    auto biasTy = mlir::dyn_cast<ShapedType>(getBias().getType());
    if (!biasTy)
      return emitOpError() << "requires shaped type for bias";

    if (biasTy.getRank() != 1)
      return emitOpError() << "requires bias to be 1D tensor";

    if (!weightTy.isDynamicDim(0) && !biasTy.isDynamicDim(0) &&
        biasTy.getDimSize(0) != weightTy.getDimSize(0))
      return emitOpError() << "requires bias shape to be oC from weight";

    // init: [oC, oW] or [N, oC, oW]
    int64_t oCDimInInit = (initRank == 2) ? 0 : 1;
    if (!initTy.isDynamicDim(oCDimInInit) && !biasTy.isDynamicDim(0) &&
        biasTy.getDimSize(0) != initTy.getDimSize(oCDimInInit))
      return emitOpError() << "requires bias shape to be oC from init";
  }

  // input.shape[C] == weight.shape[1] * groups
  int64_t groups = getGroups();
  int64_t inputCDim = (inputRank == 2) ? 0 : 1;

  if (!inputTy.isDynamicDim(inputCDim) && !weightTy.isDynamicDim(1)) {
    int64_t expectedIC = weightTy.getDimSize(1) * groups;
    if (inputTy.getDimSize(inputCDim) != expectedIC)
      return emitOpError()
             << "requires input channels == weight.shape[1] * groups";
  }

  // batch check: if 3D, input.shape[0] == init.shape[0]
  if (inputRank == 3) {
    if (!inputTy.isDynamicDim(0) && !initTy.isDynamicDim(0) &&
        inputTy.getDimSize(0) != initTy.getDimSize(0))
      return emitOpError() << "requires batch size of input and init to match";
  }

  int64_t strideW = getStrideW();
  int64_t dilationW = getDilationW();

  if (strideW <= 0 || strideW > 255)
    return emitOpError() << "requires stride to be in the range [1, 255]";

  if (dilationW <= 0 || dilationW > 255)
    return emitOpError() << "requires dilation to be in the range [1, 255]";

  // Check output width oW
  // oW = floor((iW + paddingL + paddingR
  //             - dilation * (wW - 1) - 1) / stride + 1)
  auto paddingL = getPaddingL();
  if (failed(paddingL))
    return failure();
  auto paddingR = getPaddingR();
  if (failed(paddingR))
    return failure();
  int64_t inputWDim = (inputRank == 2) ? 1 : 2;
  int64_t outputWDim = (initRank == 2) ? 1 : 2;

  return checkConvOutputDim(getOperation(), inputTy, weightTy, initTy,
                            inputWDim, /*weightDim=*/2, outputWDim, *paddingL,
                            *paddingR, dilationW, strideW, "width oW");
}

void Conv1DOp::build(OpBuilder &odsBuilder, OperationState &odsState,
                     ValueRange inputs, Value output, int32_t stride,
                     Attribute padding, int32_t dilation, int32_t groups) {
  odsState.addAttribute("stride", odsBuilder.getI32IntegerAttr(stride));
  odsState.addAttribute("padding", padding);
  odsState.addAttribute("dilation", odsBuilder.getI32IntegerAttr(dilation));
  odsState.addAttribute("groups", odsBuilder.getI32IntegerAttr(groups));
  auto outType = output.getType();
  odsState.addOperands(inputs);
  odsState.addOperands(output);
  odsState.addTypes(outType);
  Region &region = *odsState.addRegion();
  fillStructuredOpRegion(odsBuilder, region, TypeRange(inputs),
                         TypeRange(output), odsState.attributes.getAttrs(),
                         odsState.location, getRegionBuilder());
}

void Conv1DOp::build(OpBuilder &odsBuilder, OperationState &odsState,
                     ValueRange inputs, Value output, int32_t stride,
                     int32_t padding, int32_t dilation, int32_t groups) {
  build(odsBuilder, odsState, inputs, output, stride,
        odsBuilder.getI32IntegerAttr(padding), dilation, groups);
}

MutableOperandRange Conv1DOp::getDpsInitsMutable() { return getInitMutable(); }

SmallVector<utils::IteratorType> Conv1DOp::getIteratorTypesArray() {
  bool hasBatch = false;
  if (auto inputType = mlir::dyn_cast<ShapedType>(getInput().getType())) {
    if (inputType.hasRank() && inputType.getRank() == 3) {
      hasBatch = true;
    }
  }

  if (hasBatch) {
    // [N, ic, iw] [oc, ic/groups, ww] -> [N, oc, ow]
    return SmallVector<utils::IteratorType>{
        utils::IteratorType::parallel,  utils::IteratorType::reduction,
        utils::IteratorType::reduction, utils::IteratorType::parallel,
        utils::IteratorType::reduction, utils::IteratorType::reduction,
        utils::IteratorType::parallel};
  } else {
    // [ic, iw] [oc, ic/groups, ww] -> [oc, ow]
    return SmallVector<utils::IteratorType>{
        utils::IteratorType::reduction, utils::IteratorType::reduction,
        utils::IteratorType::parallel,  utils::IteratorType::reduction,
        utils::IteratorType::reduction, utils::IteratorType::parallel};
  }
}

void Conv1DOp::getEffects(
    SmallVectorImpl<SideEffects::EffectInstance<MemoryEffects::Effect>>
        &effects) {
  getGenericEffectsImpl(effects, cast<linalg::LinalgOp>(getOperation()));
}

ArrayAttr Conv1DOp::getIndexingMaps() {
  MLIRContext *ctx = getContext();
  AffineMap scalarMap = AffineMap::get(getNumParallelLoops(), 0, ctx);
  SmallVector<AffineMap> indexingMaps(getNumOperands(), scalarMap);
  bool hasBatch = false;
  if (auto inputType = mlir::dyn_cast<ShapedType>(getInput().getType())) {
    if (inputType.hasRank() && inputType.getRank() == 3) {
      hasBatch = true;
    }
  }
  if (hasBatch) {
    // [N, ic, iw] [oc, ic/groups, ww] -> [N, oc, ow]
    AffineMap iMap =
        parseAffineMap("(d0, d1, d2, d3, d4, d5, d6) -> (d0, d1, d2)", ctx);
    indexingMaps[getInputMutable().getOperandNumber()] = iMap;

    AffineMap wMap =
        parseAffineMap("(d0, d1, d2, d3, d4, d5, d6) -> (d3, d4, d5)", ctx);
    indexingMaps[getWeightMutable().getOperandNumber()] = wMap;

    auto bias = getBiasMutable();
    if (!bias.empty()) {
      AffineMap bMap =
          parseAffineMap("(d0, d1, d2, d3, d4, d5, d6) -> (d3)", ctx);
      indexingMaps[bias.begin()->getOperandNumber()] = bMap;
    }
    AffineMap oMap =
        parseAffineMap("(d0, d1, d2, d3, d4, d5, d6) -> (d0, d3, d6)", ctx);
    indexingMaps[getInitMutable().getOperandNumber()] = oMap;
    return Builder(ctx).getAffineMapArrayAttr(indexingMaps);
  } else {
    // [ic, iw] [oc, ic/groups, ww] -> [oc, ow]
    AffineMap iMap =
        parseAffineMap("(d0, d1, d2, d3, d4, d5) -> (d0, d1)", ctx);
    indexingMaps[getInputMutable().getOperandNumber()] = iMap;

    AffineMap wMap =
        parseAffineMap("(d0, d1, d2, d3, d4, d5) -> (d2, d3, d4)", ctx);
    indexingMaps[getWeightMutable().getOperandNumber()] = wMap;

    auto bias = getBiasMutable();
    if (!bias.empty()) {
      AffineMap bMap = parseAffineMap("(d0, d1, d2, d3, d4, d5) -> (d2)", ctx);
      indexingMaps[bias.begin()->getOperandNumber()] = bMap;
    }
    AffineMap oMap =
        parseAffineMap("(d0, d1, d2, d3, d4, d5) -> (d2, d5)", ctx);
    indexingMaps[getInitMutable().getOperandNumber()] = oMap;
    return Builder(ctx).getAffineMapArrayAttr(indexingMaps);
  }
}

void Conv1DOp::print(OpAsmPrinter &p) {
  // attr-dict
  p.printOptionalAttrDict((*this)->getAttrs(), ArrayRef<StringRef>{});
  if (getODSOperands(2).empty())
    printCommonStructuredOpParts(p, {getInput(), getWeight()}, getInit());
  else
    printCommonStructuredOpParts(p, {getInput(), getWeight(), getBias()},
                                 getInit());
  p.printArrowTypeList(TypeRange{getResult().getType()});
}

ParseResult Conv1DOp::parse(OpAsmParser &p, OperationState &result) {
  // Parse attr-dict
  if (p.parseOptionalAttrDict(result.attributes))
    return failure();

  SmallVector<Type> inputTypes;
  SmallVector<Type, 1> outputTypes;
  if (parseCommonStructuredOpParts(p, result, inputTypes, outputTypes,
                                   /*OperandSegmentSizes*/ false))
    return failure();

  // Parse optional result type
  if (p.parseOptionalArrowTypeList(result.types))
    return failure();

  // Build implicit region
  OpBuilder opBuilder(p.getContext());
  fillStructuredOpRegion(opBuilder, *(result.addRegion()), inputTypes,
                         outputTypes, result.attributes.getAttrs(),
                         result.location, getRegionBuilder());

  return success();
}

#ifndef __LLVM_MAJOR_VERSION_22_COMPATIBLE__
std::function<void(ImplicitLocOpBuilder &, Block &, ArrayRef<NamedAttribute>)>
#else
std::function<void(ImplicitLocOpBuilder &, Block &, ArrayRef<NamedAttribute>,
                   function_ref<InFlightDiagnostic()>)>
#endif
Conv1DOp::getRegionBuilder() {
  return [](ImplicitLocOpBuilder &builder, Block &block,
            ArrayRef<NamedAttribute> attrs
#ifdef __LLVM_MAJOR_VERSION_22_COMPATIBLE__
            ,
            function_ref<InFlightDiagnostic()> emitError
#endif
         ) {
    RegionBuilderHelper helper(builder.getContext(), block, builder.getLoc());
    SmallVector<Value> yields;

    if (block.getNumArguments() == 4) {
      Value arg0 = block.getArgument(0);
      Type targetType = block.getArgument(3).getType();
      yields.push_back(
          helper.buildTypeFn(TypeFn::cast_signed, targetType, arg0));
    } else {
      assert(block.getNumArguments() == 3 &&
             "Conv1DOp regionBuilder expects 3 (>=0) args");
      Value arg0 = block.getArgument(0);
      Type targetType = block.getArgument(2).getType();
      yields.push_back(
          helper.buildTypeFn(TypeFn::cast_signed, targetType, arg0));
    }

    helper.yieldOutputs(yields);
  };
}

//===----------------------------------------------------------------------===//
// Conv2DOp
//===----------------------------------------------------------------------===//

FailureOr<int64_t> Conv2DOp::getStrideH() {
  return getConvIntArrayAttrElement<2>(getStrideAttr(), "stride", Conv2DDim::H,
                                       [&]() { return emitOpError(); });
}

FailureOr<int64_t> Conv2DOp::getStrideW() {
  return getConvIntArrayAttrElement<2>(getStrideAttr(), "stride", Conv2DDim::W,
                                       [&]() { return emitOpError(); });
}

FailureOr<int64_t> Conv2DOp::getPaddingT() {
  return getConvPaddingAttrElement(getPaddingAttr(), /*spatialRank=*/2,
                                   /*symmetricDim=*/0, /*explicitSide=*/0,
                                   [&]() { return emitOpError(); });
}

FailureOr<int64_t> Conv2DOp::getPaddingB() {
  return getConvPaddingAttrElement(getPaddingAttr(), /*spatialRank=*/2,
                                   /*symmetricDim=*/0, /*explicitSide=*/1,
                                   [&]() { return emitOpError(); });
}

FailureOr<int64_t> Conv2DOp::getPaddingL() {
  return getConvPaddingAttrElement(getPaddingAttr(), /*spatialRank=*/2,
                                   /*symmetricDim=*/1, /*explicitSide=*/2,
                                   [&]() { return emitOpError(); });
}

FailureOr<int64_t> Conv2DOp::getPaddingR() {
  return getConvPaddingAttrElement(getPaddingAttr(), /*spatialRank=*/2,
                                   /*symmetricDim=*/1, /*explicitSide=*/3,
                                   [&]() { return emitOpError(); });
}

FailureOr<int64_t> Conv2DOp::getDilationH() {
  return getConvIntArrayAttrElement<2>(getDilationAttr(), "dilation",
                                       Conv2DDim::H,
                                       [&]() { return emitOpError(); });
}

FailureOr<int64_t> Conv2DOp::getDilationW() {
  return getConvIntArrayAttrElement<2>(getDilationAttr(), "dilation",
                                       Conv2DDim::W,
                                       [&]() { return emitOpError(); });
}

LogicalResult Conv2DOp::verify() {
  auto inputTy = mlir::dyn_cast<ShapedType>(getInput().getType());
  auto weightTy = mlir::dyn_cast<ShapedType>(getWeight().getType());
  auto initTy = mlir::dyn_cast<ShapedType>(getInit().getType());
  auto resultTy = mlir::dyn_cast<ShapedType>(getResult().getType());

  if (!inputTy || !weightTy || !initTy || !resultTy)
    return emitOpError()
           << "requires shaped types for input/weight/init/result";

  // init and result must be consistent
  if (initTy.getRank() != resultTy.getRank())
    return emitOpError() << "init and result must have the same rank";

  for (int i = 0; i < initTy.getRank(); ++i) {
    if (!initTy.isDynamicDim(i) && !resultTy.isDynamicDim(i) &&
        initTy.getDimSize(i) != resultTy.getDimSize(i))
      return emitOpError() << "init and result must have the same shape";
  }

  // input and init must be 3D or 4D and have same rank
  int64_t inputRank = inputTy.getRank();
  int64_t initRank = initTy.getRank();
  if (inputRank != initRank)
    return emitOpError() << "requires input and init to have the same rank";

  if (inputRank != 3 && inputRank != 4)
    return emitOpError() << "requires input and init to be 3D or 4D tensors";

  // weight must be [oC, iC/groups, wH, wW]
  if (weightTy.getRank() != 4)
    return emitOpError()
           << "requires weight to have rank 4: [oC, iC/groups, wH, wW]";

  // bias must be 1D if present, and match oC
  if (getBias()) {
    auto biasTy = mlir::dyn_cast<ShapedType>(getBias().getType());
    if (!biasTy)
      return emitOpError() << "requires shaped type for bias";

    if (biasTy.getRank() != 1)
      return emitOpError() << "requires bias to be 1D tensor";

    if (!weightTy.isDynamicDim(0) && !biasTy.isDynamicDim(0) &&
        biasTy.getDimSize(0) != weightTy.getDimSize(0))
      return emitOpError() << "requires bias shape to be oC from weight";

    // init: [oC, oH, oW] or [N, oC, oH, oW]
    int64_t oCDimInInit = (initRank == 3) ? 0 : 1;
    if (!initTy.isDynamicDim(oCDimInInit) && !biasTy.isDynamicDim(0) &&
        biasTy.getDimSize(0) != initTy.getDimSize(oCDimInInit))
      return emitOpError() << "requires bias shape to be oC from init";
  }

  // input.shape[C] == weight.shape[1] * groups
  int64_t groups = getGroups();
  int64_t inputCDim = (inputRank == 3) ? 0 : 1;

  if (!inputTy.isDynamicDim(inputCDim) && !weightTy.isDynamicDim(1)) {
    int64_t expectedIC = weightTy.getDimSize(1) * groups;
    if (inputTy.getDimSize(inputCDim) != expectedIC)
      return emitOpError()
             << "requires input channels == weight.shape[1] * groups";
  }

  // batch check: if 4D, input.shape[0] == init.shape[0]
  if (inputRank == 4) {
    if (!inputTy.isDynamicDim(0) && !initTy.isDynamicDim(0) &&
        inputTy.getDimSize(0) != initTy.getDimSize(0))
      return emitOpError() << "requires batch size of input and init to match";
  }

  auto strideH = getStrideH();
  if (failed(strideH))
    return failure();
  auto strideW = getStrideW();
  if (failed(strideW))
    return failure();
  auto dilationH = getDilationH();
  if (failed(dilationH))
    return failure();
  auto dilationW = getDilationW();
  if (failed(dilationW))
    return failure();
  auto paddingT = getPaddingT();
  if (failed(paddingT))
    return failure();
  auto paddingB = getPaddingB();
  if (failed(paddingB))
    return failure();
  auto paddingL = getPaddingL();
  if (failed(paddingL))
    return failure();
  auto paddingR = getPaddingR();
  if (failed(paddingR))
    return failure();

  if (*strideH <= 0 || *strideH > 255 || *strideW <= 0 || *strideW > 255)
    return emitOpError()
           << "requires stride values to be in the range [1, 255]";

  if (*dilationH <= 0 || *dilationH > 255 || *dilationW <= 0 ||
      *dilationW > 255)
    return emitOpError()
           << "requires dilation values to be in the range [1, 255]";

  // Check output height oH
  // oH = floor((iH + paddingT + paddingB
  //             - dilationH * (wH - 1) - 1) / strideH + 1)
  int64_t inputHDim = (inputRank == 3) ? 1 : 2;
  int64_t outputHDim = (initRank == 3) ? 1 : 2;

  if (failed(checkConvOutputDim(getOperation(), inputTy, weightTy, initTy,
                                inputHDim,
                                /*weightDim=*/2, outputHDim, *paddingT,
                                *paddingB, *dilationH, *strideH, "height oH")))
    return failure();

  // Check output width oW
  // oW = floor((iW + paddingL + paddingR
  //             - dilationW * (wW - 1) - 1) / strideW + 1)
  int64_t inputWDim = (inputRank == 3) ? 2 : 3;
  int64_t outputWDim = (initRank == 3) ? 2 : 3;

  return checkConvOutputDim(getOperation(), inputTy, weightTy, initTy,
                            inputWDim, /*weightDim=*/3, outputWDim, *paddingL,
                            *paddingR, *dilationW, *strideW, "width oW");
}

void Conv2DOp::build(OpBuilder &odsBuilder, OperationState &odsState,
                     ValueRange inputs, Value output, int32_t stride,
                     int32_t padding, int32_t dilation, int32_t groups) {
  build(odsBuilder, odsState, inputs, output,
        odsBuilder.getI32IntegerAttr(stride),
        odsBuilder.getI32IntegerAttr(padding),
        odsBuilder.getI32IntegerAttr(dilation), groups);
}

void Conv2DOp::build(OpBuilder &odsBuilder, OperationState &odsState,
                     ValueRange inputs, Value output, Attribute stride,
                     Attribute padding, Attribute dilation, int32_t groups) {
  odsState.addAttribute("stride", stride);
  odsState.addAttribute("padding", padding);
  odsState.addAttribute("dilation", dilation);
  odsState.addAttribute("groups", odsBuilder.getI32IntegerAttr(groups));
  auto outType = output.getType();
  odsState.addOperands(inputs);
  odsState.addOperands(output);
  odsState.addTypes(outType);
  Region &region = *odsState.addRegion();
  fillStructuredOpRegion(odsBuilder, region, TypeRange(inputs),
                         TypeRange(output), odsState.attributes.getAttrs(),
                         odsState.location, getRegionBuilder());
}

MutableOperandRange Conv2DOp::getDpsInitsMutable() { return getInitMutable(); }

SmallVector<utils::IteratorType> Conv2DOp::getIteratorTypesArray() {
  bool hasBatch = false;
  if (auto inputType = mlir::dyn_cast<ShapedType>(getInput().getType())) {
    if (inputType.hasRank() && inputType.getRank() == 4) {
      hasBatch = true;
    }
  }

  if (hasBatch) {
    // [N, ic, ih, iw] [oc, ic/groups, wh, ww] -> [N, oc, oh, ow]
    return SmallVector<utils::IteratorType>{
        utils::IteratorType::parallel,  utils::IteratorType::reduction,
        utils::IteratorType::reduction, utils::IteratorType::reduction,
        utils::IteratorType::parallel,  utils::IteratorType::reduction,
        utils::IteratorType::reduction, utils::IteratorType::reduction,
        utils::IteratorType::parallel,  utils::IteratorType::parallel};
  } else {
    // [ic, ih, iw] [oc, ic/groups, wh, ww] -> [oc, oh, ow]
    return SmallVector<utils::IteratorType>{
        utils::IteratorType::reduction, utils::IteratorType::reduction,
        utils::IteratorType::reduction, utils::IteratorType::parallel,
        utils::IteratorType::reduction, utils::IteratorType::reduction,
        utils::IteratorType::reduction, utils::IteratorType::parallel,
        utils::IteratorType::parallel};
  }
}

void Conv2DOp::getEffects(
    SmallVectorImpl<SideEffects::EffectInstance<MemoryEffects::Effect>>
        &effects) {
  getGenericEffectsImpl(effects, cast<linalg::LinalgOp>(getOperation()));
}

ArrayAttr Conv2DOp::getIndexingMaps() {
  MLIRContext *ctx = getContext();
  AffineMap scalarMap = AffineMap::get(getNumParallelLoops(), 0, ctx);
  SmallVector<AffineMap> indexingMaps(getNumOperands(), scalarMap);
  bool hasBatch = false;
  if (auto inputType = mlir::dyn_cast<ShapedType>(getInput().getType())) {
    if (inputType.hasRank() && inputType.getRank() == 4) {
      hasBatch = true;
    }
  }
  if (hasBatch) {
    // [N, ic, ih, iw] [oc, ic/groups, wh, ww] -> [N, oc, oh, ow]
    AffineMap iMap = parseAffineMap(
        "(d0, d1, d2, d3, d4, d5, d6, d7, d8, d9) -> (d0, d1, d2, d3)", ctx);
    indexingMaps[getInputMutable().getOperandNumber()] = iMap;

    AffineMap wMap = parseAffineMap(
        "(d0, d1, d2, d3, d4, d5, d6, d7, d8, d9) -> (d4, d5, d6, d7)", ctx);
    indexingMaps[getWeightMutable().getOperandNumber()] = wMap;

    auto bias = getBiasMutable();
    if (!bias.empty()) {
      AffineMap bMap = parseAffineMap(
          "(d0, d1, d2, d3, d4, d5, d6, d7, d8, d9) -> (d4)", ctx);
      indexingMaps[bias.begin()->getOperandNumber()] = bMap;
    }
    AffineMap oMap = parseAffineMap(
        "(d0, d1, d2, d3, d4, d5, d6, d7, d8, d9) -> (d0, d4, d8, d9)", ctx);
    indexingMaps[getInitMutable().getOperandNumber()] = oMap;
    return Builder(ctx).getAffineMapArrayAttr(indexingMaps);
  } else {
    // [ic, ih, iw] [oc, ic/groups, wh, ww] -> [oc, oh, ow]
    AffineMap iMap = parseAffineMap(
        "(d0, d1, d2, d3, d4, d5, d6, d7, d8) -> (d0, d1, d2)", ctx);
    indexingMaps[getInputMutable().getOperandNumber()] = iMap;

    AffineMap wMap = parseAffineMap(
        "(d0, d1, d2, d3, d4, d5, d6, d7, d8) -> (d3, d4, d5, d6)", ctx);
    indexingMaps[getWeightMutable().getOperandNumber()] = wMap;

    auto bias = getBiasMutable();
    if (!bias.empty()) {
      AffineMap bMap =
          parseAffineMap("(d0, d1, d2, d3, d4, d5, d6, d7, d8) -> (d3)", ctx);
      indexingMaps[bias.begin()->getOperandNumber()] = bMap;
    }
    AffineMap oMap = parseAffineMap(
        "(d0, d1, d2, d3, d4, d5, d6, d7, d8) -> (d3, d7, d8)", ctx);
    indexingMaps[getInitMutable().getOperandNumber()] = oMap;
    return Builder(ctx).getAffineMapArrayAttr(indexingMaps);
  }
}

void Conv2DOp::print(OpAsmPrinter &p) {
  // attr-dict
  p.printOptionalAttrDict((*this)->getAttrs(), ArrayRef<StringRef>{});
  if (getODSOperands(2).empty())
    printCommonStructuredOpParts(p, {getInput(), getWeight()}, getInit());
  else
    printCommonStructuredOpParts(p, {getInput(), getWeight(), getBias()},
                                 getInit());
  p.printArrowTypeList(TypeRange{getResult().getType()});
}

ParseResult Conv2DOp::parse(OpAsmParser &p, OperationState &result) {
  // Parse attr-dict
  if (p.parseOptionalAttrDict(result.attributes))
    return failure();

  SmallVector<Type> inputTypes;
  SmallVector<Type, 1> outputTypes;
  if (parseCommonStructuredOpParts(p, result, inputTypes, outputTypes,
                                   /*OperandSegmentSizes*/ false))
    return failure();

  // Parse optional result type
  if (p.parseOptionalArrowTypeList(result.types))
    return failure();

  // Build implicit region
  OpBuilder opBuilder(p.getContext());
  fillStructuredOpRegion(opBuilder, *(result.addRegion()), inputTypes,
                         outputTypes, result.attributes.getAttrs(),
                         result.location, getRegionBuilder());

  return success();
}

#ifndef __LLVM_MAJOR_VERSION_22_COMPATIBLE__
std::function<void(ImplicitLocOpBuilder &, Block &, ArrayRef<NamedAttribute>)>
#else
std::function<void(ImplicitLocOpBuilder &, Block &, ArrayRef<NamedAttribute>,
                   function_ref<InFlightDiagnostic()>)>
#endif
Conv2DOp::getRegionBuilder() {
  return [](ImplicitLocOpBuilder &builder, Block &block,
            ArrayRef<NamedAttribute> attrs
#ifdef __LLVM_MAJOR_VERSION_22_COMPATIBLE__
            ,
            function_ref<InFlightDiagnostic()> emitError
#endif
         ) {
    RegionBuilderHelper helper(builder.getContext(), block, builder.getLoc());
    SmallVector<Value> yields;

    if (block.getNumArguments() == 4) {
      Value arg0 = block.getArgument(0);
      Type targetType = block.getArgument(3).getType();
      yields.push_back(
          helper.buildTypeFn(TypeFn::cast_signed, targetType, arg0));
    } else {
      assert(block.getNumArguments() == 3 &&
             "Conv2DOp regionBuilder expects 3 (>=0) args");
      Value arg0 = block.getArgument(0);
      Type targetType = block.getArgument(2).getType();
      yields.push_back(
          helper.buildTypeFn(TypeFn::cast_signed, targetType, arg0));
    }

    helper.yieldOutputs(yields);
  };
}

//===----------------------------------------------------------------------===//
// Conv3DOp
//===----------------------------------------------------------------------===//

FailureOr<int64_t> Conv3DOp::getStrideD() {
  return getConvIntArrayAttrElement<3>(getStrideAttr(), "stride", Conv3DDim::D,
                                       [&]() { return emitOpError(); });
}

FailureOr<int64_t> Conv3DOp::getStrideH() {
  return getConvIntArrayAttrElement<3>(getStrideAttr(), "stride", Conv3DDim::H,
                                       [&]() { return emitOpError(); });
}

FailureOr<int64_t> Conv3DOp::getStrideW() {
  return getConvIntArrayAttrElement<3>(getStrideAttr(), "stride", Conv3DDim::W,
                                       [&]() { return emitOpError(); });
}

FailureOr<int64_t> Conv3DOp::getPaddingFront() {
  return getConvPaddingAttrElement(getPaddingAttr(), /*spatialRank=*/3,
                                   /*symmetricDim=*/0, /*explicitSide=*/0,
                                   [&]() { return emitOpError(); });
}

FailureOr<int64_t> Conv3DOp::getPaddingBack() {
  return getConvPaddingAttrElement(getPaddingAttr(), /*spatialRank=*/3,
                                   /*symmetricDim=*/0, /*explicitSide=*/1,
                                   [&]() { return emitOpError(); });
}

FailureOr<int64_t> Conv3DOp::getPaddingT() {
  return getConvPaddingAttrElement(getPaddingAttr(), /*spatialRank=*/3,
                                   /*symmetricDim=*/1, /*explicitSide=*/2,
                                   [&]() { return emitOpError(); });
}

FailureOr<int64_t> Conv3DOp::getPaddingB() {
  return getConvPaddingAttrElement(getPaddingAttr(), /*spatialRank=*/3,
                                   /*symmetricDim=*/1, /*explicitSide=*/3,
                                   [&]() { return emitOpError(); });
}

FailureOr<int64_t> Conv3DOp::getPaddingL() {
  return getConvPaddingAttrElement(getPaddingAttr(), /*spatialRank=*/3,
                                   /*symmetricDim=*/2, /*explicitSide=*/4,
                                   [&]() { return emitOpError(); });
}

FailureOr<int64_t> Conv3DOp::getPaddingR() {
  return getConvPaddingAttrElement(getPaddingAttr(), /*spatialRank=*/3,
                                   /*symmetricDim=*/2, /*explicitSide=*/5,
                                   [&]() { return emitOpError(); });
}

FailureOr<int64_t> Conv3DOp::getDilationD() {
  return getConvIntArrayAttrElement<3>(getDilationAttr(), "dilation",
                                       Conv3DDim::D,
                                       [&]() { return emitOpError(); });
}

FailureOr<int64_t> Conv3DOp::getDilationH() {
  return getConvIntArrayAttrElement<3>(getDilationAttr(), "dilation",
                                       Conv3DDim::H,
                                       [&]() { return emitOpError(); });
}

FailureOr<int64_t> Conv3DOp::getDilationW() {
  return getConvIntArrayAttrElement<3>(getDilationAttr(), "dilation",
                                       Conv3DDim::W,
                                       [&]() { return emitOpError(); });
}

LogicalResult Conv3DOp::verify() {
  auto inputTy = mlir::dyn_cast<ShapedType>(getInput().getType());
  auto weightTy = mlir::dyn_cast<ShapedType>(getWeight().getType());
  auto initTy = mlir::dyn_cast<ShapedType>(getInit().getType());
  auto resultTy = mlir::dyn_cast<ShapedType>(getResult().getType());

  if (!inputTy || !weightTy || !initTy || !resultTy)
    return emitOpError()
           << "requires shaped types for input/weight/init/result";

  if (!inputTy.hasStaticShape() || !weightTy.hasStaticShape() ||
      !initTy.hasStaticShape() || !resultTy.hasStaticShape())
    return emitOpError() << "currently only supports static shape for "
                            "input/weight/init/result";

  // init and result must be consistent
  if (initTy.getRank() != resultTy.getRank())
    return emitOpError() << "init and result must have the same rank";

  for (int i = 0; i < initTy.getRank(); ++i) {
    if (initTy.getDimSize(i) != resultTy.getDimSize(i))
      return emitOpError() << "init and result must have the same shape";
  }

  // input and init must be 4D or 5D and have same rank
  int64_t inputRank = inputTy.getRank();
  int64_t initRank = initTy.getRank();
  if (inputRank != initRank)
    return emitOpError() << "requires input and init to have the same rank";

  if (inputRank != 4 && inputRank != 5)
    return emitOpError() << "requires input and init to be 4D or 5D tensors";

  // weight must be [oC, iC/groups, wD, wH, wW]
  if (weightTy.getRank() != 5)
    return emitOpError()
           << "requires weight to have rank 5: [oC, iC/groups, wD, wH, wW]";

  // bias must be 1D if present, and match oC
  if (getBias()) {
    auto biasTy = mlir::dyn_cast<ShapedType>(getBias().getType());
    if (!biasTy)
      return emitOpError() << "requires shaped type for bias";

    if (!biasTy.hasStaticShape())
      return emitOpError() << "currently only supports static shape for bias";

    if (biasTy.getRank() != 1)
      return emitOpError() << "requires bias to be 1D tensor";

    if (biasTy.getDimSize(0) != weightTy.getDimSize(0))
      return emitOpError() << "requires bias shape to be oC from weight";

    // init: [oC, oD, oH, oW] or [N, oC, oD, oH, oW]
    int64_t oCDimInInit = (initRank == 4) ? 0 : 1;
    if (biasTy.getDimSize(0) != initTy.getDimSize(oCDimInInit))
      return emitOpError() << "requires bias shape to be oC from init";
  }

  // input.shape[C] == weight.shape[1] * groups
  int64_t groups = getGroups();
  int64_t inputCDim = (inputRank == 4) ? 0 : 1;

  int64_t expectedIC = weightTy.getDimSize(1) * groups;
  if (inputTy.getDimSize(inputCDim) != expectedIC)
    return emitOpError()
           << "requires input channels == weight.shape[1] * groups";

  // batch check: if 5D, input.shape[0] == init.shape[0]
  if (inputRank == 5) {
    if (inputTy.getDimSize(0) != initTy.getDimSize(0))
      return emitOpError() << "requires batch size of input and init to match";
  }

  auto strideD = getStrideD();
  if (failed(strideD))
    return failure();
  auto strideH = getStrideH();
  if (failed(strideH))
    return failure();
  auto strideW = getStrideW();
  if (failed(strideW))
    return failure();
  auto dilationD = getDilationD();
  if (failed(dilationD))
    return failure();
  auto dilationH = getDilationH();
  if (failed(dilationH))
    return failure();
  auto dilationW = getDilationW();
  if (failed(dilationW))
    return failure();
  auto paddingFront = getPaddingFront();
  if (failed(paddingFront))
    return failure();
  auto paddingBack = getPaddingBack();
  if (failed(paddingBack))
    return failure();
  auto paddingT = getPaddingT();
  if (failed(paddingT))
    return failure();
  auto paddingB = getPaddingB();
  if (failed(paddingB))
    return failure();
  auto paddingL = getPaddingL();
  if (failed(paddingL))
    return failure();
  auto paddingR = getPaddingR();
  if (failed(paddingR))
    return failure();

  // DecomposeConv3d batches consecutive output-depth planes, so only the
  // depth stride is restricted to one. H/W strides are forwarded to Conv2d.
  if (*strideD != 1)
    return emitOpError() << "currently requires strideD to be 1";
  if (*strideH <= 0 || *strideH > 255 || *strideW <= 0 || *strideW > 255)
    return emitOpError()
           << "requires strideH and strideW to be in the range [1, 255]";
  if (*dilationD != 1)
    return emitOpError() << "currently requires dilationD to be 1";
  if (*dilationH <= 0 || *dilationH > 255 || *dilationW <= 0 ||
      *dilationW > 255)
    return emitOpError()
           << "requires dilationH and dilationW to be in the range [1, 255]";

  // Check output depth/height/width.
  // oX = floor((iX + paddingBegin + paddingEnd
  //             - dilationX * (wX - 1) - 1) / strideX + 1)
  int64_t inputDDim = (inputRank == 4) ? 1 : 2;
  int64_t inputHDim = (inputRank == 4) ? 2 : 3;
  int64_t inputWDim = (inputRank == 4) ? 3 : 4;
  int64_t outputDDim = (initRank == 4) ? 1 : 2;
  int64_t outputHDim = (initRank == 4) ? 2 : 3;
  int64_t outputWDim = (initRank == 4) ? 3 : 4;

  if (failed(checkConvOutputDim(
          getOperation(), inputTy, weightTy, initTy, inputDDim,
          /*weightDim=*/2, outputDDim, *paddingFront, *paddingBack, *dilationD,
          *strideD, "depth oD")) ||
      failed(checkConvOutputDim(
          getOperation(), inputTy, weightTy, initTy, inputHDim,
          /*weightDim=*/3, outputHDim, *paddingT, *paddingB, *dilationH,
          *strideH, "height oH")) ||
      failed(checkConvOutputDim(getOperation(), inputTy, weightTy, initTy,
                                inputWDim,
                                /*weightDim=*/4, outputWDim, *paddingL,
                                *paddingR, *dilationW, *strideW, "width oW")))
    return failure();

  return success();
}

void Conv3DOp::build(OpBuilder &odsBuilder, OperationState &odsState,
                     ValueRange inputs, Value output, int32_t stride,
                     int32_t padding, int32_t dilation, int32_t groups) {
  build(odsBuilder, odsState, inputs, output,
        odsBuilder.getI32IntegerAttr(stride),
        odsBuilder.getI32IntegerAttr(padding),
        odsBuilder.getI32IntegerAttr(dilation), groups);
}

void Conv3DOp::build(OpBuilder &odsBuilder, OperationState &odsState,
                     ValueRange inputs, Value output, Attribute stride,
                     Attribute padding, Attribute dilation, int32_t groups) {
  odsState.addAttribute("stride", stride);
  odsState.addAttribute("padding", padding);
  odsState.addAttribute("dilation", dilation);
  odsState.addAttribute("groups", odsBuilder.getI32IntegerAttr(groups));
  auto outType = output.getType();
  odsState.addOperands(inputs);
  odsState.addOperands(output);
  odsState.addTypes(outType);
  Region &region = *odsState.addRegion();
  fillStructuredOpRegion(odsBuilder, region, TypeRange(inputs),
                         TypeRange(output), odsState.attributes.getAttrs(),
                         odsState.location, getRegionBuilder());
}

MutableOperandRange Conv3DOp::getDpsInitsMutable() { return getInitMutable(); }

SmallVector<utils::IteratorType> Conv3DOp::getIteratorTypesArray() {
  bool hasBatch = false;
  if (auto inputType = mlir::dyn_cast<ShapedType>(getInput().getType())) {
    if (inputType.hasRank() && inputType.getRank() == 5) {
      hasBatch = true;
    }
  }

  if (hasBatch) {
    // [N, ic, id, ih, iw] [oc, ic/groups, wd, wh, ww] -> [N, oc, od, oh, ow]
    return SmallVector<utils::IteratorType>{
        utils::IteratorType::parallel,  utils::IteratorType::reduction,
        utils::IteratorType::reduction, utils::IteratorType::reduction,
        utils::IteratorType::reduction, utils::IteratorType::parallel,
        utils::IteratorType::reduction, utils::IteratorType::reduction,
        utils::IteratorType::reduction, utils::IteratorType::reduction,
        utils::IteratorType::parallel,  utils::IteratorType::parallel,
        utils::IteratorType::parallel};
  } else {
    // [ic, id, ih, iw] [oc, ic/groups, wd, wh, ww] -> [oc, od, oh, ow]
    return SmallVector<utils::IteratorType>{
        utils::IteratorType::reduction, utils::IteratorType::reduction,
        utils::IteratorType::reduction, utils::IteratorType::reduction,
        utils::IteratorType::parallel,  utils::IteratorType::reduction,
        utils::IteratorType::reduction, utils::IteratorType::reduction,
        utils::IteratorType::reduction, utils::IteratorType::parallel,
        utils::IteratorType::parallel,  utils::IteratorType::parallel};
  }
}

void Conv3DOp::getEffects(
    SmallVectorImpl<SideEffects::EffectInstance<MemoryEffects::Effect>>
        &effects) {
  getGenericEffectsImpl(effects, cast<linalg::LinalgOp>(getOperation()));
}

ArrayAttr Conv3DOp::getIndexingMaps() {
  MLIRContext *ctx = getContext();
  AffineMap scalarMap = AffineMap::get(getNumParallelLoops(), 0, ctx);
  SmallVector<AffineMap> indexingMaps(getNumOperands(), scalarMap);
  bool hasBatch = false;
  if (auto inputType = mlir::dyn_cast<ShapedType>(getInput().getType())) {
    if (inputType.hasRank() && inputType.getRank() == 5) {
      hasBatch = true;
    }
  }
  if (hasBatch) {
    // [N, ic, id, ih, iw] [oc, ic/groups, wd, wh, ww] -> [N, oc, od, oh, ow]
    AffineMap iMap =
        parseAffineMap("(d0, d1, d2, d3, d4, d5, d6, d7, d8, d9, d10, d11, "
                       "d12) -> (d0, d1, d2, d3, d4)",
                       ctx);
    indexingMaps[getInputMutable().getOperandNumber()] = iMap;

    AffineMap wMap =
        parseAffineMap("(d0, d1, d2, d3, d4, d5, d6, d7, d8, d9, d10, d11, "
                       "d12) -> (d5, d6, d7, d8, d9)",
                       ctx);
    indexingMaps[getWeightMutable().getOperandNumber()] = wMap;

    auto bias = getBiasMutable();
    if (!bias.empty()) {
      AffineMap bMap = parseAffineMap(
          "(d0, d1, d2, d3, d4, d5, d6, d7, d8, d9, d10, d11, d12) -> (d5)",
          ctx);
      indexingMaps[bias.begin()->getOperandNumber()] = bMap;
    }
    AffineMap oMap =
        parseAffineMap("(d0, d1, d2, d3, d4, d5, d6, d7, d8, d9, d10, d11, "
                       "d12) -> (d0, d5, d10, d11, d12)",
                       ctx);
    indexingMaps[getInitMutable().getOperandNumber()] = oMap;
    return Builder(ctx).getAffineMapArrayAttr(indexingMaps);
  } else {
    // [ic, id, ih, iw] [oc, ic/groups, wd, wh, ww] -> [oc, od, oh, ow]
    AffineMap iMap = parseAffineMap(
        "(d0, d1, d2, d3, d4, d5, d6, d7, d8, d9, d10, d11) -> (d0, d1, d2, "
        "d3)",
        ctx);
    indexingMaps[getInputMutable().getOperandNumber()] = iMap;

    AffineMap wMap = parseAffineMap(
        "(d0, d1, d2, d3, d4, d5, d6, d7, d8, d9, d10, d11) -> (d4, d5, d6, "
        "d7, d8)",
        ctx);
    indexingMaps[getWeightMutable().getOperandNumber()] = wMap;

    auto bias = getBiasMutable();
    if (!bias.empty()) {
      AffineMap bMap = parseAffineMap(
          "(d0, d1, d2, d3, d4, d5, d6, d7, d8, d9, d10, d11) -> (d4)", ctx);
      indexingMaps[bias.begin()->getOperandNumber()] = bMap;
    }
    AffineMap oMap = parseAffineMap(
        "(d0, d1, d2, d3, d4, d5, d6, d7, d8, d9, d10, d11) -> (d4, d9, d10, "
        "d11)",
        ctx);
    indexingMaps[getInitMutable().getOperandNumber()] = oMap;
    return Builder(ctx).getAffineMapArrayAttr(indexingMaps);
  }
}

void Conv3DOp::print(OpAsmPrinter &p) {
  // attr-dict
  p.printOptionalAttrDict((*this)->getAttrs(), ArrayRef<StringRef>{});
  if (getODSOperands(2).empty())
    printCommonStructuredOpParts(p, {getInput(), getWeight()}, getInit());
  else
    printCommonStructuredOpParts(p, {getInput(), getWeight(), getBias()},
                                 getInit());
  p.printArrowTypeList(TypeRange{getResult().getType()});
}

ParseResult Conv3DOp::parse(OpAsmParser &p, OperationState &result) {
  // Parse attr-dict
  if (p.parseOptionalAttrDict(result.attributes))
    return failure();

  SmallVector<Type> inputTypes;
  SmallVector<Type, 1> outputTypes;
  if (parseCommonStructuredOpParts(p, result, inputTypes, outputTypes,
                                   /*OperandSegmentSizes*/ false))
    return failure();

  // Parse optional result type
  if (p.parseOptionalArrowTypeList(result.types))
    return failure();

  // Build implicit region
  OpBuilder opBuilder(p.getContext());
  fillStructuredOpRegion(opBuilder, *(result.addRegion()), inputTypes,
                         outputTypes, result.attributes.getAttrs(),
                         result.location, getRegionBuilder());

  return success();
}

#ifndef __LLVM_MAJOR_VERSION_22_COMPATIBLE__
std::function<void(ImplicitLocOpBuilder &, Block &, ArrayRef<NamedAttribute>)>
#else
std::function<void(ImplicitLocOpBuilder &, Block &, ArrayRef<NamedAttribute>,
                   function_ref<InFlightDiagnostic()>)>
#endif
Conv3DOp::getRegionBuilder() {
  return [](ImplicitLocOpBuilder &builder, Block &block,
            ArrayRef<NamedAttribute> attrs
#ifdef __LLVM_MAJOR_VERSION_22_COMPATIBLE__
            ,
            function_ref<InFlightDiagnostic()> emitError
#endif
         ) {
    RegionBuilderHelper helper(builder.getContext(), block, builder.getLoc());
    SmallVector<Value> yields;

    if (block.getNumArguments() == 4) {
      // With bias: input, weight, bias, init -> 4 arguments
      Value arg0 = block.getArgument(0);
      Type targetType = block.getArgument(3).getType();
      yields.push_back(
          helper.buildTypeFn(TypeFn::cast_signed, targetType, arg0));
    } else if (block.getNumArguments() == 3) {
      // Without bias: input, weight, init -> 3 arguments
      Value arg0 = block.getArgument(0);
      Type targetType = block.getArgument(2).getType();
      yields.push_back(
          helper.buildTypeFn(TypeFn::cast_signed, targetType, arg0));
    } else {
      llvm::report_fatal_error("Conv3DOp region expects 3 or 4 arguments");
    }

    helper.yieldOutputs(yields);
  };
}

LogicalResult HypotOp::verify() {
  auto xType = dyn_cast<RankedTensorType>(getX().getType());
  auto yType = dyn_cast<RankedTensorType>(getY().getType());
  auto outType = dyn_cast<RankedTensorType>(getOutput().getType());
  if (!xType || !yType || !outType)
    return emitOpError() << "requires ranked tensor types for x, y and output";
  if (yType != xType)
    return emitOpError() << "requires x and y to have the same type";
  if (outType != xType)
    return emitOpError() << "requires output to have the same type as inputs";
  if (Value z = getZ()) {
    auto zType = dyn_cast<RankedTensorType>(z.getType());
    if (!zType)
      return emitOpError() << "requires z to be a ranked tensor";
    if (zType != xType)
      return emitOpError() << "requires z to have the same type as x and y";
    auto elemType = dyn_cast<FloatType>(xType.getElementType());
    if (elemType && elemType.isBF16()) {
      return emitOpError() << "supports bf16 only for the 2-input form";
    }
  }
  return success();
}
