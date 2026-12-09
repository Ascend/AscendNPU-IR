#!/usr/bin/env python3
"""Compile sampler near misses and check that their original launch survives."""

import argparse
import json
from pathlib import Path
import subprocess


HELPER = "_bishengir_guarded_native_u32_remainder"


def replace_once(source, before, after):
    assert source.count(before) == 1, f"expected one occurrence of {before!r}"
    return source.replace(before, after)


def variants(source):
    return {
        "missing-fine-pattern": (
            replace_once(source, "%fine_le = arith.cmpf ole", "%fine_le = arith.cmpf olt"), []
        ),
        "reverse-scan": (source.replace("reverse = false", "reverse = true"), []),
        "explicit-layout-contract": (
            replace_once(source, "attributes {noinline = false}",
                         "attributes {noinline = false, test_warp_contract = 2 : i32}"), []
        ),
        "unproven-alignment": (
            source.replace("tt.divisibility = 16 : i32", "tt.divisibility = 8 : i32"), []
        ),
        # The source rank-one reductions ignore this mode. A rank-three
        # pair-fold must not activate a different floating reduction tree.
        "nondefault-reduction-mode": (source, ["--simt-optimization-mode=901101"]),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--compiler", required=True)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("compiler_args", nargs=argparse.REMAINDER)
    options = parser.parse_args()
    compiler_args = options.compiler_args
    if compiler_args[:1] == ["--"]:
        compiler_args = compiler_args[1:]
    for name, (source, extra_args) in variants(options.input.read_text()).items():
        directory = options.output_dir / name
        directory.mkdir(parents=True, exist_ok=True)
        input_path = directory / "input.ttir"
        input_path.write_text(source)
        metadata_path = directory / "metadata.json"
        output_path = directory / "kernel.ll"
        command = [options.compiler, str(input_path), *compiler_args, *extra_args,
                   f"--triton-metadata-output={metadata_path}",
                   f"--save-temps={directory}", "-o", str(directory / "kernel.o")]
        result = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, check=False)
        (directory / "compile.log").write_text(result.stdout)
        assert result.returncode == 0, f"{name}: compilation failed:\n{result.stdout}"
        metadata = json.loads(metadata_path.read_text())
        assert metadata["num_warps"] == 2, f"{name}: changed launch metadata: {metadata}"
        assert HELPER not in result.stdout, f"{name}: installed the candidate remainder helper"
        assert HELPER not in output_path.read_text(), f"{name}: emitted the candidate remainder helper"
        print(f"PASS {name}: original two-warp lowering", flush=True)


if __name__ == "__main__":
    main()
