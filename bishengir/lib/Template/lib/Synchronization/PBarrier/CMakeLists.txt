# PBarrier must be callable from both core types: synchronizing a subset of
# cores with another subset of the SAME type is the reason it exists.
# Ascend910D is the A5 platform in this naming scheme.
compile_cpp_to_bc("aic" "Ascend910D")
compile_cpp_to_bc("aiv" "Ascend910D")
