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

// Run with node --test docs/tests/codeowners-git.test.js.
const assert = require("node:assert/strict");
const { readFileSync } = require("node:fs");
const { test } = require("node:test");
const { runInNewContext } = require("node:vm");

const script = readFileSync(require.resolve("../_static/codeowners-git.js"), "utf8");
const sha = "a".repeat(40);
const cached = "b".repeat(40);
const changed = "c".repeat(40);
const source = "# 代码负责人\n/src/ @alice\n";
const snapshot = {
  sha: "d".repeat(40), source: "old", dirs: { src: cached, "src/a": changed },
  files: ["src/a/foo", "src-old/stale"], links: ["src/sub", "removed"],
};
const branch = "/branches/master";
const tree = (id, page = 1) => `/git/trees/${id}?per_page=100&page=${page}`;
const rules = `/contents/CODEOWNERS?ref=${sha}`;
const entry = (name, mode = "100644", id = cached) => ({
  name, path: name, mode, sha: id,
});
const responses = {
  [branch]: { commit: { id: sha } },
  [tree(sha)]: { sha, tree: [
    entry("CODEOWNERS"), entry("src", "040000"), entry("lib", "040000", changed),
  ] },
  [rules]: {
    sha: cached, size: Buffer.byteLength(source), encoding: "base64",
    content: Buffer.from(source).toString("base64"),
  },
  [tree(changed)]: { sha: changed, tree: [
    entry("file"), entry("bin", "100755"), entry("link", "120000"), entry("sub", "160000"),
  ] },
};

function refresh(routes, build) {
  const window = {};
  const { signal } = new AbortController();
  const fetch = async (url, options) => {
    assert.equal(options.signal, signal);
    assert.equal(options.credentials, "omit");
    const prefix = "https://api.gitcode.com/api/v5/repos/Ascend/AscendNPU-IR";
    assert.ok(url.startsWith(prefix));
    const data = routes[url.slice(prefix.length)];
    assert.ok(data, "Unexpected request: " + url);
    return data === 429 ? { ok: false, status: 429 } : { ok: true, json: () => data };
  };
  runInNewContext(script, { window, fetch, atob, TextDecoder });
  return window.refreshCodeowners(snapshot, signal, build);
}

test("same commit only checks master", async () => {
  assert.equal(await refresh({ [branch]: { commit: { id: snapshot.sha } } }), snapshot);
});

test("master matching the build needs no tree fetch even with a different cache", async () => {
  const build = { ...snapshot, sha };
  assert.equal(await refresh({ [branch]: responses[branch], [tree(sha)]: 429 }, build), build);
});

test("one pinned revision, cached subtrees, deleted paths, file modes and UTF-8", async () => {
  const result = await refresh(responses);
  assert.deepEqual(JSON.parse(JSON.stringify(result)), {
    sha, source, dirs: { ...snapshot.dirs, lib: changed },
    files: ["CODEOWNERS", "lib/bin", "lib/file", "lib/link", "src/a/foo"],
    links: ["lib/sub", "src/sub"],
  });
});

test("a full page is followed by another page, including an empty final one", async () => {
  const first = Array.from({ length: 100 }, (_, i) => entry(String(i)));
  for (const last of [[], [entry("last")]]) {
    const result = await refresh({
      ...responses, [tree(changed)]: { sha: changed, tree: first },
      [tree(changed, 2)]: { sha: changed, tree: last },
    });
    assert.equal(result.files.length, 102 + last.length);
  }
});

test("incomplete, repeated or mismatched data never replace the snapshot", async () => {
  const original = JSON.stringify(snapshot);
  const full = { sha: changed, tree: Array.from({ length: 100 }, (_, i) => entry(String(i))) };
  for (const [override, error] of [
    [{ [tree(changed)]: full, [tree(changed, 2)]: full }, /repeated/],
    [{ [tree(changed)]: full, [tree(changed, 2)]: 429 }, /429/],
    [{ [tree(changed)]: { ...full, sha: cached } }, /tree/],
    [{ [rules]: { ...responses[rules], sha: changed } }, /match/],
    [{ [rules]: { ...responses[rules], size: 9999 } }, /Incomplete/],
  ]) {
    await assert.rejects(refresh({ ...responses, ...override }), error);
    assert.equal(JSON.stringify(snapshot), original);
  }
});
