//===- LowerPreciseMath.h - lower precise div/sqrt ------------------------===//
#ifndef BISHENGIR_TRANSFORMS_LOWERPRECISEMATH_H
#define BISHENGIR_TRANSFORMS_LOWERPRECISEMATH_H

#include <memory>

namespace mlir {
class Pass;
} // namespace mlir

namespace bishengir {
std::unique_ptr<mlir::Pass> createLowerPreciseMathPass();
} // namespace bishengir

#endif // BISHENGIR_TRANSFORMS_LOWERPRECISEMATH_H
