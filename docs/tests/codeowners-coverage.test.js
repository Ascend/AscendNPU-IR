// Copyright 2025 Huawei Technologies Co., Ltd.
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

const assert = require("node:assert/strict");
const { test } = require("node:test");

global.window = {};
require("../_static/codeowners-coverage.js");
const coverage = window.codeownersCoverage;

test("use the last rule in file order, including default reviewers", () => {
  const data = coverage({
    source: [
      "# Same heading.", "/src/ @first", "# Override.", "/src/**/IR/ @second",
      "# Same heading.", "/src/**/ops.* @third", "/CODEOWNERS @hid90099092 @tanshengshun",
    ].join("\n"),
    files: ["src/IR/ops.cpp", "src/foo/IR/attrs.cpp", "CODEOWNERS", "other"],
    links: ["third-party/llvm-project"],
  });
  assert.equal(data.covered, 3);
  assert.deepEqual(data.rows[0].matches.map((r) => r.line), [2, 4, 6]);
  assert.deepEqual(data.rows[0].winner.owners, ["@third"]);
  assert.deepEqual(data.rules.map((r) => r.effective), [0, 1, 1, 1]);
  assert.equal(data.rows[4].link, true);
  assert.equal(data.groups.reduce((n, g) => n + g.total, 0), 5);
  assert.equal(data.groups.reduce((n, g) => n + g.covered, 0), 3);
});

test("distinguish direct children, directory prefixes, and rooted patterns", () => {
  const data = coverage({
    source: "/x/* @direct\n/x/abc* @prefix\n/x/**/file?.td @name\n/pkg/ @pkg\n/sub @gitlink",
    files: ["x/a", "x/a/b", "x/abc/d", "x/file1.td", "x/a/b/file1.td", "x/file2Xtd",
      "other/x/file1.td", "pkg", "pkg/main", "pkg_other/main"],
    links: ["sub"],
  });
  assert.deepEqual(data.rows.map((r) => r.winner?.line), [
    1, undefined, 2, 3, 3, 1, undefined, undefined, 4, undefined, 5,
  ]);
});

test("directory-only globstars do not claim files or gitlinks at the root", () => {
  for (const pattern of ["/**/", "/**/**/", "/*/"]) {
    const data = coverage({
      source: "/AGENTS.md @repo\n" + pattern + " @nested",
      files: ["AGENTS.md", "README.md", "docs/index.rst", "src/IR/ops.cpp"],
      links: ["vendor", "third-party/llvm"],
    });
    assert.deepEqual(data.rows.map((r) => r.winner?.line),
      [1, undefined, 2, 2, undefined, 2], pattern);
    assert.equal(data.rules[1].matched, 3, pattern);
  }
});

test("globstars may still match zero directories under a prefix or before a file", () => {
  const data = coverage({
    source: "/** @all\n/src/**/ @src\n/**/README.md @docs",
    files: ["LICENSE", "src/index.cpp", "src/IR/ops.cpp", "README.md", "src/README.md"],
    links: [],
  });
  assert.deepEqual(data.rows.map((r) => r.winner?.line), [1, 2, 2, 3, 3]);
});

test("do not silently skip a rule that needs an unsupported pattern", () => {
  assert.throws(() => coverage({ source: "/src/ @a\n/src/[ab].td @b", files: [], links: [] }), /L2/);
});

test("group IR tests with the matching sources, away from pass tests", () => {
  const data = coverage({
    source: "/bishengir/**/Dialect/Scope/IR/ @a",
    files: ["include/bishengir", "lib", "test", "unittests"].map(
      (dir) => "bishengir/" + dir + "/Dialect/Scope/IR/ops.mlir"
    ).concat("bishengir/test/Dialect/Scope/bufferize.mlir"),
    links: [],
  });
  assert.deepEqual(data.groups.find((g) => g.name === "Scope / IR"),
    { name: "Scope / IR", covered: 4, total: 4 });
  assert.equal(data.rows[4].winner, undefined);
});
