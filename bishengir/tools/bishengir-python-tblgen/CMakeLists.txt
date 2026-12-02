set(LLVM_LINK_COMPONENTS
  CodeGenTypes
  Demangle
  Support
  TableGen
)

add_tablegen(bishengir-python-tblgen BISHENGIR_PYTHON
  bishengir-python-tblgen.cpp
  PythonAttrsGen.cpp
  PythonPassesGen.cpp
)

target_link_libraries(bishengir-python-tblgen PRIVATE MLIRTblgenLib)
mlir_check_all_link_libraries(bishengir-python-tblgen)
