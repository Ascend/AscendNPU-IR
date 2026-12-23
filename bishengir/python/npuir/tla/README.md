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
from npuir import ir, tla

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

Inside a TLA kernel, allocate SSBUF once and share it across core scopes.
Each allocation starts on a 32-byte boundary. Ascend 950 provides 1 KiB per
core or 3 KiB shared in MIX mode, including alignment padding. Use 32-bit
or 64-bit integer elements. `reinterpret` aliases a whole allocation and
resizes its last dimension to preserve the byte count of each row.

```python
votes = tla.alloc((128,), tla.int32, space="ssbuf")
pairs = tla.reinterpret(votes, tla.int64)  # 64 pairs, same 512 bytes
```

Scalar SSBUF loads and stores are volatile. Callers must synchronize
producers and consumers across cores.

## Construction context

Consumers own their MLIR Context, insertion point and IR regions.
`tla.build_context(core="vector", simd=False)` supplies instruction semantics,
restores parent state on exceptions and keeps separate compilations isolated.
Nested manual synchronization requests merge into their parent state.
`in_scope=True` marks an enclosing frontend scope without constructing a region;
ordinary build contexts do not impose scope-only restrictions on diagnostics.
SIMD requires vector core. Native SSA values cannot cross independently linked
MLIR instances; a consumer must retain its textual bridge in that case.

## Components

Operation builders share logical types (`_types`), SSA values (`_values`)
and construction state (`_scope`). The kernel wrapper stores source and
specialization information; the frontend owns AST lowering and IR construction.
Both independent and embedded frontends call the same operation builders.

## Operation contracts

Scalar GM loads and stores bypass DCache by default; set
`bypass_dcache=False` to retain caching. UB accesses ignore this option.
Scalar stores convert values using `cast`'s dtype restrictions. Scalar dtype
support and NaN modes follow the corresponding Triton-Ascend TLA interfaces.
`cdiv` uses mathematical ceiling division, and `select` requires a boolean
condition. Device assertions are always emitted.

`copy_l1_to_l0(src, dst, params=None)` derives a single copy's extents from
the destination view; its only option is `is_transpose`. Fixpipe defaults to
NZ2NZ, which requires a 4D blocked UB destination; select NZ2ND for 2D output.
`simd.vsts` forwards AVE storage semantics without requiring equal logical
dtypes or inserting casts. Use `vcvt` for numeric conversion.


## Standalone frontend

`@tla.kernel` exposes `.module(argument_types, **constants)`. Argument types
are the logical declarations above; no separate dtype list is required.
`tla.lower(function, argument_types, **constants)` invokes the same lowering.
These compile source files to IR; they do not provide a device launcher.

`constexpr`, `static_range`, and `static_assert` express compile-time behavior.
`range` generates loops; `program_id` and `num_programs` refer to launch indices
and grid dimensions. Dynamic `and`/`or` require i1 and evaluate eagerly. Pure
conditional expressions use select; protect calls and side effects with an
explicit `if`. Descending dynamic loops and early returns inside dynamic
regions are not supported. Vector results from `if`/`while` remain blocked by
the backend layout-removal defect; branch-local stores remain supported.

`tla.pipeline` records task stages. The pipeline infers preload configuration
from those markers; the AST does not schedule instructions. Python pipeline
`run` independently disables automatic intra/cross-core synchronization when
corresponding handwritten operations are present. Internal barriers retain
provenance so they are not mistaken for handwritten intra-core synchronization.

## Frontend interoperability

`build_fragment` exports operations between independently linked MLIR instances.
Results preserve logical types and tuple/list structure. Its execute-region
text is a transport envelope: import the body with SSA mapping before verifying
the destination module. Whole-kernel standalone lowering needs no fragment.
GM pointer adaptation remains the embedding frontend's responsibility.

The standalone frontend retains Triton-compatible range annotations. The current
TLA pipeline does not run Triton GPU pipelining/fusion or loop-unroll passes;
these annotations do not imply those optimizations are performed.
