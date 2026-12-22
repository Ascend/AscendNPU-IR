# Disables generation of "version soname" (i.e. libFoo.so.<version>), which
# causes pure duplication as part of Python wheels.
set(CMAKE_PLATFORM_NO_VERSIONED_SONAME ON)

# The directory at which the Python import tree begins.
# See documentation for `declare_mlir_python_sources`'s ROOT_DIR
# argument.
set(BISHENGIR_PYTHON_ROOT_DIR "${CMAKE_CURRENT_SOURCE_DIR}/npuir")

add_compile_definitions("MLIR_PYTHON_PACKAGE_PREFIX=npuir.")

################################################################################
# Sources
################################################################################

declare_mlir_python_sources(BiShengIRPythonSources
  ROOT_DIR "${BISHENGIR_PYTHON_ROOT_DIR}"
  SOURCES __init__.py compiler.py
)
declare_mlir_python_sources(BiShengIRPythonExtensions)
file(CONFIGURE OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/_version.py" CONTENT
  "__version__ = \"${BISHENGIR_VERSION}\"\n")
declare_mlir_python_sources(BiShengIRPythonSources.Version
  ROOT_DIR "${CMAKE_CURRENT_BINARY_DIR}"
  ADD_TO_PARENT BiShengIRPythonSources
  SOURCES _version.py
)

declare_mlir_python_sources(BiShengIRPythonSources.Dialects
  ROOT_DIR "${BISHENGIR_PYTHON_ROOT_DIR}"
  ADD_TO_PARENT BiShengIRPythonSources
)

declare_mlir_python_sources(BiShengIRSiteInitialize
  ROOT_DIR "${BISHENGIR_PYTHON_ROOT_DIR}"
  ADD_TO_PARENT BiShengIRPythonSources
  SOURCES
    _mlir_libs/_site_initialize_0.py
)

################################################################################
# Pass and pipeline bindings
################################################################################

declare_mlir_python_sources(BiShengIRPythonSources.Passes
  ROOT_DIR "${BISHENGIR_PYTHON_ROOT_DIR}"
  ADD_TO_PARENT BiShengIRPythonSources
  SOURCES
    passes/__init__.py
    passes/_core.py
    passes/builtin.py
)

function(add_bishengir_python_pass_bindings name td_file)
  cmake_parse_arguments(ARG "" "NAME_PREFIX" "PASSES;EXTRA_TD_FLAGS" ${ARGN})
  set(td_flags ${ARG_EXTRA_TD_FLAGS})
  if(ARG_NAME_PREFIX)
    list(APPEND td_flags "-pass-name-prefix=${ARG_NAME_PREFIX}")
  endif()
  if(ARG_PASSES)
    list(JOIN ARG_PASSES "," pass_filter)
    list(APPEND td_flags "-pass-filter=${pass_filter}")
  endif()
  set(LLVM_TARGET_DEFINITIONS "${BISHENGIR_SRC_DIR}/include/${td_file}")
  set(generated_file "passes/_gen_${name}.py")
  file(MAKE_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/passes")
  tablegen(BISHENGIR_PYTHON "${generated_file}"
    -gen-python-passes
    "-python-module-name=${name}"
    ${td_flags}
  )
  add_public_tablegen_target(BiShengIRPythonPassesGen_${name})
  declare_mlir_python_sources(BiShengIRPythonSources.Passes.${name}
    ROOT_DIR "${CMAKE_CURRENT_BINARY_DIR}"
    ADD_TO_PARENT BiShengIRPythonSources.Passes
    SOURCES "${generated_file}"
  )
endfunction()

set(_triton_td_flags)
if(BISHENGIR_ENABLE_TRITON_COMPILE)
  list(APPEND _triton_td_flags -DBISHENGIR_ENABLE_TRITON_COMPILE)
endif()

add_bishengir_python_pass_bindings(annotation bishengir/Dialect/Annotation/Transforms/Passes.td)
add_bishengir_python_pass_bindings(conversion bishengir/Conversion/Passes.td)
add_bishengir_python_pass_bindings(hacc bishengir/Dialect/HACC/Transforms/Passes.td NAME_PREFIX hacc-)
add_bishengir_python_pass_bindings(hfusion bishengir/Dialect/HFusion/Transforms/Passes.td NAME_PREFIX hfusion-)
add_bishengir_python_pass_bindings(hivm bishengir/Dialect/HIVM/Transforms/Passes.td NAME_PREFIX hivm-)
add_bishengir_python_pass_bindings(hivmave bishengir/Dialect/HIVMAVE/Transforms/Passes.td NAME_PREFIX ave-)
add_bishengir_python_pass_bindings(scope bishengir/Dialect/Scope/Transforms/Passes.td)
add_bishengir_python_pass_bindings(transforms bishengir/Transforms/Passes.td)
add_bishengir_python_pass_bindings(triton bishengir/Dialect/Triton/Transforms/Passes.td
  EXTRA_TD_FLAGS ${_triton_td_flags}
)

declare_mlir_python_sources(BiShengIRPythonSources.Pipelines
  ROOT_DIR "${BISHENGIR_PYTHON_ROOT_DIR}"
  ADD_TO_PARENT BiShengIRPythonSources
  SOURCES
    pipelines/__init__.py
    pipelines/tla.py
)

declare_mlir_python_sources(BiShengIRPythonSources.TLA
  ROOT_DIR "${BISHENGIR_PYTHON_ROOT_DIR}"
  ADD_TO_PARENT BiShengIRPythonSources
  SOURCES
    tla/__init__.py
    # Core types and memory
    tla/_fragment.py
    tla/_common.py
    tla/_scope.py
    tla/_types.py
    tla/_values.py
    tla/memory.py
    # DMA and Cube
    tla/cube.py
    tla/dma.py
    tla/scalar.py
    tla/sync.py
    tla/debug.py
    tla/simd.py
    tla/math.py
    tla/_language.py
    tla/_frontend.py
    tla/_kernel.py
)

################################################################################
# Dialect bindings
################################################################################

function(add_bishengir_dialect_python_bindings dialect module)
  cmake_parse_arguments(ARG "" "ATTR_TD" "OPS_TDS;DEPENDS" ${ARGN})
  set(parent BiShengIRPythonSources.Dialects)
  file(MAKE_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/dialects")

  declare_mlir_python_sources(${parent}.${dialect}
    ROOT_DIR "${BISHENGIR_PYTHON_ROOT_DIR}"
    ADD_TO_PARENT ${parent}
    SOURCES "dialects/${module}.py"
  )

  list(LENGTH ARG_OPS_TDS ops_count)
  if(ops_count EQUAL 1)
    set(LLVM_TARGET_DEFINITIONS "${BISHENGIR_SRC_DIR}/include/${ARG_OPS_TDS}")
  else()
    set(ops_includes "")
    foreach(td IN LISTS ARG_OPS_TDS)
      string(APPEND ops_includes "include \"${td}\"\n")
    endforeach()
    set(LLVM_TARGET_DEFINITIONS "${CMAKE_CURRENT_BINARY_DIR}/dialects/_${dialect}_ops.td")
    file(CONFIGURE OUTPUT "${LLVM_TARGET_DEFINITIONS}" CONTENT "${ops_includes}")
  endif()

  set(generated_files "dialects/_${dialect}_ops_gen.py")
  mlir_tablegen("${generated_files}" -gen-python-op-bindings -bind-dialect=${dialect}
    DEPENDS ${ARG_DEPENDS})

  if(ARG_ATTR_TD)
    set(LLVM_TARGET_DEFINITIONS "${BISHENGIR_SRC_DIR}/include/${ARG_ATTR_TD}")
    set(enum_file "dialects/_${dialect}_enum_gen.py")
    set(attr_file "dialects/_${dialect}_attr_gen.py")
    mlir_tablegen("${enum_file}" -gen-python-enum-bindings)
    tablegen(BISHENGIR_PYTHON "${attr_file}" -gen-python-attrs -bind-dialect=${dialect})
    list(APPEND generated_files "${enum_file}" "${attr_file}")
  endif()

  add_public_tablegen_target(BiShengIRPythonDialectGen_${dialect})
  declare_mlir_python_sources(${parent}.${dialect}.gen
    ROOT_DIR "${CMAKE_CURRENT_BINARY_DIR}"
    ADD_TO_PARENT ${parent}.${dialect}
    SOURCES ${generated_files}
  )
endfunction()

add_bishengir_dialect_python_bindings(hivm hivm
  OPS_TDS
    bishengir/Dialect/HIVM/IR/HIVMOps.td
    bishengir/Dialect/HIVM/IR/HIVMDMAOps.td
    bishengir/Dialect/HIVM/IR/HIVMMacroOps.td
    bishengir/Dialect/HIVM/IR/HIVMSynchronizationOps.td
    bishengir/Dialect/HIVM/IR/HIVMVectorOps.td
  ATTR_TD bishengir/Dialect/HIVM/IR/HIVMAttrs.td
)
add_bishengir_dialect_python_bindings(ave hivmave
  OPS_TDS bishengir/Dialect/HIVMAVE/IR/HIVMAVEOps.td
  ATTR_TD bishengir/Dialect/HIVMAVE/IR/HIVMAVEAttrs.td
)
add_bishengir_dialect_python_bindings(memref_ext memref_ext
  OPS_TDS bishengir/Dialect/MemRefExt/IR/MemRefExtOps.td
)
add_bishengir_dialect_python_bindings(scope scope
  OPS_TDS bishengir/Dialect/Scope/IR/ScopeOps.td
)
add_bishengir_dialect_python_bindings(hfusion hfusion
  OPS_TDS
    bishengir/Dialect/HFusion/IR/HFusionOps.td
    bishengir/Dialect/HFusion/IR/HFusionStructuredOps.td
  ATTR_TD bishengir/Dialect/HFusion/IR/HFusionAttrs.td
  DEPENDS HFusionOdsGen
)
add_bishengir_dialect_python_bindings(hacc hacc
  # Point to HACCOps.td when HACC gains operations.
  OPS_TDS bishengir/Dialect/HACC/IR/HACCAttrs.td
  ATTR_TD bishengir/Dialect/HACC/IR/HACCAttrs.td
)
add_bishengir_dialect_python_bindings(annotation annotation
  OPS_TDS bishengir/Dialect/Annotation/IR/AnnotationOps.td
  ATTR_TD bishengir/Dialect/Annotation/IR/AnnotationAttrs.td
)
add_bishengir_dialect_python_bindings(ascend_dpx ascend_dpx
  OPS_TDS bishengir/Dialect/AscendDPX/IR/AscendDPXOps.td
  ATTR_TD bishengir/Dialect/AscendDPX/IR/AscendDPXAttrs.td
)

################################################################################
# Extensions
################################################################################

set(PYTHON_SOURCE_DIR "${BISHENGIR_SRC_DIR}/lib/Bindings/Python")

declare_mlir_python_extension(BiShengIRPythonExtensions.Main
  MODULE_NAME _bishengirRegisterEverything
  ADD_TO_PARENT BiShengIRPythonExtensions
  ROOT_DIR "${PYTHON_SOURCE_DIR}"
  SOURCES
    RegisterEverything.cpp
  PRIVATE_LINK_LIBS
    LLVMSupport
  EMBED_CAPI_LINK_LIBS
    BiShengIRCAPIRegisterEverything
)

################################################################################
# Generate packages and shared library
################################################################################

set(_source_components
  # TODO: Core is now implicitly building/registering all dialects, increasing
  # build burden by ~5x. Make it stop.
  # TODO: Reduce dependencies. We need ExecutionEngine and a bunch of passes
  # for the reference backend, but logically they can be separate. But seemingly
  # the only way to handle that is to create a separate mlir python package
  # tree, which seems excessive.
  MLIRPythonSources
  MLIRPythonExtension.Core
  MLIRPythonExtension.RegisterEverything
  BiShengIRPythonSources
  BiShengIRPythonExtensions
  BiShengIRSiteInitialize
)

add_mlir_python_common_capi_library(BiShengIRAggregateCAPI
  INSTALL_COMPONENT BiShengIRPythonModules
  INSTALL_DESTINATION python_packages/npuir/npuir/_mlir_libs
  OUTPUT_DIRECTORY "${BISHENGIR_PYTHON_PACKAGES_DIR}/npuir/npuir/_mlir_libs"
  RELATIVE_INSTALL_ROOT ".."
  DECLARED_SOURCES ${_source_components}
)

add_mlir_python_modules(BiShengIRPythonModules
  ROOT_PREFIX "${BISHENGIR_PYTHON_PACKAGES_DIR}/npuir/npuir"
  INSTALL_PREFIX "python_packages/npuir/npuir"
  DECLARED_SOURCES ${_source_components}
  COMMON_CAPI_LINK_LIBS
  BiShengIRAggregateCAPI
  )
