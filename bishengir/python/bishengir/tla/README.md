# TLA Python API

TLA provides Python operation builders using logical types, typed SSA values
and generated NPU-IR Ops. Python 3.10 or newer is required. Importing the shared API does not import
Triton, Torch, the independent AST or a runtime.

## Logical types and SSA values

`dtype`, `buffer_type` and `vector_type` are immutable logical declarations.
They can be created outside an MLIR Context; `.to_ir()` materializes a native
type in the current Context. Physical integers are signless. Logical `int32`
and `uint32` both use `i32`, but select signed and unsigned instructions.

```python
from bishengir import ir, tla

gm = tla.buffer_type((64,), tla.uint32)
register = tla.vector_type(64, tla.uint32)
with ir.Context(), ir.Location.unknown():
    assert str(gm.to_ir()) == "memref<64xi32>"
    assert str(register.to_ir()) == "vector<64xi32>"
```

Runtime values are `Scalar(handle, dtype)`, `Buffer(handle, dtype)` or
`Vector(handle, dtype)`. These constructors check and wrap an existing SSA
value; they do not emit a conversion. Public operations accept these wrappers,
legal literals and typed buffer accesses, not bare `ir.Value`. Use `.handle`
when calling a generated dialect Op directly.

| Property | Meaning |
|---|---|
| `handle` | Native SSA value, owned by its original MLIR Context |
| `type` | Physical MLIR type |
| `dtype` | Logical element type, including signedness |
| `shape` | Buffer/vector dimensions; dynamic buffer dimensions are `None` |
| `strides`, `offset`, `space` | Buffer metadata read from its native type |

`Buffer.dim(axis)` returns a Python integer for a static dimension or an
int64 Scalar for a dynamic dimension. Allocation, views, loads, helpers and
control-flow rebinding retain logical dtype. There is no `from_ir` factory or
second lowercase `buffer()`/`vector()` constructor.

```python
# Inside a native Context and insertion point:
buf = tla.alloc((64,), tla.uint32)
first = tla.subview(buf, (0,), (32,))
tile = tla.reshape(first, (4, 8))
assert tile.dtype == tla.uint32
```

## Construction context

Consumers own their MLIR Context, insertion point and IR regions.
`tla.build_context(core="vector", simd=False)` supplies instruction semantics,
restores parent state on exceptions and keeps separate compilations isolated.
Nested manual synchronization requests merge into their parent state.
SIMD requires vector core. Native SSA values cannot cross independently linked
MLIR instances; a consumer must retain its textual bridge in that case.

## Components

The foundation contains logical declarations (`_types`), typed SSA values and
scalar arithmetic (`_values`), shared construction state (`_scope`), hardware
attributes (`_common`) and direct memory operations (`memory`). DMA/Cube,
scalar/synchronization/debug, and SIMD/math are independent extensions of this
foundation. Each extension adds its own imports, CMake sources and tests.
The independent kernel frontend is delivered separately.
