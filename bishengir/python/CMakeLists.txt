# Disables generation of "version soname" (i.e. libFoo.so.<version>), which
# causes pure duplication as part of Python wheels.
set(CMAKE_PLATFORM_NO_VERSIONED_SONAME ON)

# The directory at which the Python import tree begins.
# See documentation for `declare_mlir_python_sources`'s ROOT_DIR
# argument.
set(BISHENGIR_PYTHON_ROOT_DIR "${CMAKE_CURRENT_SOURCE_DIR}/bishengir")

add_compile_definitions("MLIR_PYTHON_PACKAGE_PREFIX=bishengir.")

################################################################################
# Sources
################################################################################

declare_mlir_python_sources(BiShengIRPythonSources)
declare_mlir_python_sources(BiShengIRPythonExtensions)

declare_mlir_python_sources(BiShengIRPythonSources.Dialects
  ROOT_DIR "${BISHENGIR_PYTHON_ROOT_DIR}"
  ADD_TO_PARENT BiShengIRPythonSources
)

declare_mlir_python_sources(BiShengIRPythonSources.Core
  ROOT_DIR "${BISHENGIR_PYTHON_ROOT_DIR}"
  ADD_TO_PARENT BiShengIRPythonSources
)

declare_mlir_python_sources(BiShengIRPythonSources.Core.Python
  ROOT_DIR "${BISHENGIR_PYTHON_ROOT_DIR}"
  ADD_TO_PARENT BiShengIRPythonSources.Core
  SOURCES
    helper.py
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

################################################################################
# Dialect bindings
################################################################################

declare_mlir_dialect_python_bindings(
  ADD_TO_PARENT BiShengIRPythonSources.Dialects
  ROOT_DIR "${BISHENGIR_PYTHON_ROOT_DIR}"
  TD_FILE dialects/HIVMOps.td
  SOURCES_GLOB dialects/hivm.py
  DIALECT_NAME hivm
)

declare_mlir_dialect_python_bindings(
  ADD_TO_PARENT BiShengIRPythonSources.Dialects
  ROOT_DIR "${BISHENGIR_PYTHON_ROOT_DIR}"
  TD_FILE dialects/HFusionOps.td
  SOURCES_GLOB dialects/hfusion.py
  DIALECT_NAME hfusion
  DEPENDS HFusionOdsGen
)

declare_mlir_dialect_python_bindings(
  ADD_TO_PARENT BiShengIRPythonSources.Dialects
  ROOT_DIR "${BISHENGIR_PYTHON_ROOT_DIR}"
  TD_FILE dialects/AnnotationOps.td
  SOURCES_GLOB dialects/annotation.py
  DIALECT_NAME annotation
)

declare_mlir_dialect_python_bindings(
  ADD_TO_PARENT BiShengIRPythonSources.Dialects
  ROOT_DIR "${BISHENGIR_PYTHON_ROOT_DIR}"
  TD_FILE dialects/HACCOps.td
  SOURCES_GLOB dialects/hacc.py
  DIALECT_NAME hacc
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
  INSTALL_DESTINATION python_packages/bishengir/bishengir/_mlir_libs
  OUTPUT_DIRECTORY "${BISHENGIR_PYTHON_PACKAGES_DIR}/bishengir/bishengir/_mlir_libs"
  RELATIVE_INSTALL_ROOT ".."
  DECLARED_SOURCES ${_source_components}
)

add_mlir_python_modules(BiShengIRPythonModules
  ROOT_PREFIX "${BISHENGIR_PYTHON_PACKAGES_DIR}/bishengir/bishengir"
  INSTALL_PREFIX "python_packages/bishengir/bishengir"
  DECLARED_SOURCES ${_source_components}
  COMMON_CAPI_LINK_LIBS
  BiShengIRAggregateCAPI
  )
