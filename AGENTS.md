# AscendNPU-IR Agent Guidelines

## LLVM/MLIR Coding Rules

- Follow the [LLVM Coding Standards](https://llvm.org/docs/CodingStandards.html)
  and the conventions used by the surrounding LLVM/MLIR code.
- Format C and C++ changes with the repository-root `.clang-format`. Before a
  commit is created, run the following command on every changed C/C++ source and
  header file:

  ```bash
  clang-format -i -style=file <changed-files>
  ```

- Format only files touched by the change. Do not reformat unrelated code.
- Do not hand-edit generated files. Change the corresponding TableGen source,
  template, or generator instead.
- Keep changes focused and consistent with nearby code. Avoid unrelated cleanup
  or refactoring in the same change.

## Copyright and License Headers

- When creating a project-owned source, header, script, or source template,
  include the complete Apache 2.0 notice from the root `LICENSE` appendix.
  Use the exact project copyright line:
  `Copyright 2025 Huawei Technologies Co., Ltd.`
- For C/C++, retain the LLVM-style filename banner and separator. Replace the
  example filename below with the actual filename; include a short description
  when useful. For Python, shell, CMake, and other languages, use their comment
  syntax and preserve any required shebang or encoding declaration position.
- Check newly created files for the complete notice before committing. A filename
  banner or a copyright line alone is not a complete license header.
- Preserve existing LLVM attribution, LLVM exceptions, and other upstream or
  third-party notices. Do not copy `Part of the LLVM Project` or
  `WITH LLVM-exception` into independently developed project files. Do not
  replace an existing license without explicit authorization.
- Do not edit generated outputs to add headers; update their source template or
  generator. The scan exclusions in `.gitcode/opensource-repo-layout.yaml` do not
  authorize removal of existing notices.

Use this header for new independently developed C++ files:

```cpp
//===- Example.cpp -------------------------------------------------------===//
//
// Copyright 2025 Huawei Technologies Co., Ltd.
//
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
```

## Commit Messages

Use the following commit-message format:

```text
[<Module>] <type>: <short description>
[<Module>][<Submodule>] <type>: <short description>

Motivation: <why this change is needed and what problem it solves>
Design: <the general approach and any important algorithm or design choice>
Risks: <potential risks or side effects; write "None" when there are none>

Assisted-by: AI
```

Rules:

- Use one of these commit types: `feat`, `fix`, `doc`, `refactor`, or `chore`.
- `Module` must be exactly one of the following case-sensitive values. This set
  contains the first-level directories under `bishengir/include/bishengir`,
  except `Dialect`, plus the concrete directories under `Dialect`:

  ```text
  Analysis Annotation Arith AscendDPX Bufferization Config Conversion
  ExecutionEngine HACC HFusion HIVM HIVMAVE HIVMRegbaseIntrins Interfaces
  LLVMIR Linalg MathExt MemRef MemRefExt Pass SCF Schedule Scope Symbol Template
  Target Tensor Tools Torch Transform Transforms Triton TritonExt Utils Vector
  Version
  ```

- For changes under the `Dialect` directory, use the concrete dialect name as
  the module, such as `Annotation`, `HIVM`, or `HFusion`, rather than the literal
  module name `Dialect`.
- Use one or two module levels. When a change targets a specific pass or
  component, add it as the second level, for example `[HIVM][PlanMemory]`.
- Use the closest owning module for cross-cutting changes and omit the second
  level when there is no useful, more specific scope.
- Keep the title concise (about 50 characters when practical) and use imperative
  mood.
- Separate the title and body with a blank line. Wrap body text at about 72
  characters per line.
- Delete all placeholders before committing. Keep `Motivation`, `Design`, and
  `Risks` in the body; use `None` when there is no known risk.
- If AI assisted with the implementation, documentation, review, or commit
  message, the commit message must contain the exact trailer `Assisted-by: AI`.
  Do not include the agent name or model version. Omit the trailer only when the
  change is completely human-written.

## Commit Message Hook

Install the repository hooks once per checkout:

```bash
git config core.hooksPath .githooks
```

The versioned `pre-push` hook checks every outgoing commit subject with this
POSIX extended regular expression:

```text
^\[(Analysis|Annotation|Arith|AscendDPX|Bufferization|Config|Conversion|ExecutionEngine|HACC|HFusion|HIVM|HIVMAVE|HIVMRegbaseIntrins|Interfaces|LLVMIR|Linalg|MathExt|MemRef|MemRefExt|Pass|SCF|Schedule|Scope|Symbol|Template|Target|Tensor|Tools|Torch|Transform|Transforms|Triton|TritonExt|Utils|Vector|Version)\](\[[[:alnum:]_][[:alnum:]_-]*\])? (feat|fix|doc|refactor|chore): [^[:space:]].*$
```

The hook validates the subject format only. The commit body and the mandatory
`Assisted-by: AI` trailer remain the author's responsibility.
When a first-level component or dialect is added or renamed, update the module
list and regex in `AGENTS.md`, `.gitmessage`, and `.githooks/pre-push` together.

## LLVM/MLIR Submodule Changes

`third-party/llvm-project` is a separate upstream-derived submodule. Keep
AscendNPU-IR-specific behavior isolated from community LLVM/MLIR behavior.

- Guard AscendNPU-IR-specific LLVM/MLIR changes with the common
  `BSPUB_DAVINCI_BISHENGIR` feature macro.

- Do not expose AscendNPU-IR-specific APIs or semantics to a community build
  unless the change is intended and suitable for upstream LLVM/MLIR.
- If a community LLVM/MLIR test fails, first determine whether it is an actual
  regression. Fix regressions instead of disabling their tests.
- Only when the failure is caused by an intentional, macro-isolated BiShengIR
  semantic difference may the community test be disabled for the BiShengIR
  configuration. Add this directive to the original test:

  ```text
  // UNSUPPORTED: bspub_davinci_bishengir
  ```

- When disabling a community test this way, copy the test into the matching
  location under `bishengir/test/`, adapt it to the BiShengIR behavior, and keep
  the relevant assertions. For example, an upstream test at
  `mlir/test/Dialect/Tensor/example.mlir` should normally be mirrored as
  `bishengir/test/Dialect/Tensor/example.mlir`.
- Do not weaken, remove, or mark a test unsupported merely to make a test suite
  pass. The copied test must exercise the intended BiShengIR behavior.
- Validate submodule changes with the relevant focused tests, followed by both
  suites before submission:

  ```bash
  ninja -C build check-mlir
  ninja -C build check-bishengir
  ```

## CODEOWNERS Organization

- Give each dialect, including `Schedule`, one contiguous top-level block.
  Give shared components such as `Analysis`, `Conversion`, and `Pipelines`
  their own top-level blocks. Group related rules and tests by area, such
  as `IR`, `Pass`, and `Interfaces`, within each dialect.
- Frame headings with matching rows of `#` characters. Use the wider frame
  and a final period for top-level titles such as `# HIVM.`. Use the shorter
  frame for areas such as `# Pass`. Omit final periods on area titles and
  notes so the dashboard keeps the current group.
- List each pattern once. The last matching rule wins across all blocks.
  Headings do not scope globs. Keep specific exceptions after the general
  rules they override, as with `HIVMBufferizationPipeline.*` in `Pipelines`.
- For a reorganization, verify that every pattern and owner list is intact.
  Use the local checker below to compare effective owners on the same
  tracked tree, including unmatched paths. Check the dashboard groups too.
- Check reordered globs for overlap on future paths. Unchanged owners on
  tracked files alone do not establish equivalence. Report priority changes
  with example paths and the reviewers gained or lost for each example.

## CODEOWNERS Local Check Tool

`tools/codeowners-check/` is a local CODEOWNERS impact checker. Use it when a
change touches `CODEOWNERS` or reassigns file owners, or when confirming a path's
owners without a GitCode round-trip.

Agent behavior: after a change that touches file ownership, remind the developer
to verify locally before wrapping up — point at the DEVELOPER guide for the exact
command, do not inline it here.

- Edited `CODEOWNERS` → prompt the developer to confirm the owner-reassignment
  diff (see DEVELOPER, workflow 1).
- Added, moved, or deleted files → prompt the developer to confirm the affected
  paths land on the intended owners (see DEVELOPER, workflow 2).

- [tools/codeowners-check/TLDR.md](tools/codeowners-check/TLDR.md) (中文) /
  [TLDR.en.md](tools/codeowners-check/TLDR.en.md) — command reference, common
  scenarios, edge behavior.
- [tools/codeowners-check/DEVELOPER.md](tools/codeowners-check/DEVELOPER.md) (中文) /
  [DEVELOPER.en.md](tools/codeowners-check/DEVELOPER.en.md) — three developer
  workflows (diff confirm, owner self-check, local-vs-GitCode mismatch triage)
  and how the tool encodes GitCode matching semantics.
