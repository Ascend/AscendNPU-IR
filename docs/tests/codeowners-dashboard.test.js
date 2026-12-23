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

// Run with node --test docs/tests/codeowners*.test.js.
const assert = require("node:assert/strict");
const { webcrypto } = require("node:crypto");
const { readFileSync } = require("node:fs");
const { test } = require("node:test");
const { runInNewContext } = require("node:vm");

const build = {
  sha: "a".repeat(40), dirs: { src: "b".repeat(40) },
  files: ["CODEOWNERS", "src/foo.cpp"], links: [],
  source: "# Broad.\n/src/ @old\n# Specific.\n/src/foo.cpp @new\n\n\n\n\n\n\n\n/README @other",
};
const latest = { ...build, sha: "c".repeat(40), files: [...build.files, "src/bar.cpp"] };
const offline = () => { throw new Error("offline"); };

// Drive the page's event handlers without requiring a browser or a live server.
async function dashboard(seed, refresh, cache = new Map(), crypto = webcrypto) {
  const elements = new Map();
  function element(id) {
    if (!elements.has(id)) elements.set(id, {
      dataset: {}, value: "", querySelector: element, querySelectorAll: () => [],
      addEventListener(type, fn) { this["on" + type] = fn; },
      after() {}, before() {}, replaceChildren() {}, setAttribute() {},
    });
    return elements.get(id);
  }
  const get = (name) => element("#co-" + name);
  get("snapshot").textContent = JSON.stringify(seed);
  const listeners = [];
  const document = {
    documentElement: { lang: "en" }, createElement: element,
    querySelector: (id) => id === "#codeowners-search" ? null : element(id),
    addEventListener(type, fn) { if (type === "DOMContentLoaded") listeners.push(fn); },
  };
  const window = { refreshCodeowners: refresh, addEventListener() {} };
  const context = {
    document, window, AbortController, TextEncoder, crypto,
    localStorage: { getItem: (key) => cache.get(key), setItem: (key, value) => cache.set(key, value) },
    Option: function () {}, setTimeout() {}, clearTimeout() {},
  };
  for (const name of ["codeowners-coverage", "codeowners"]) {
    runInNewContext(readFileSync(require.resolve("../_static/" + name + ".js"), "utf8"), context);
  }
  for (const init of listeners) await init();
  const click = (node, dataset) => node.onclick({ target: { closest: () => ({ dataset }) } });
  const panel = element("section");
  return {
    get, panel,
    view: (view) => click(panel, { view }),
    drill: (dataset) => click(get("list"), dataset),
    search(value) {
      get("query").value = value;
      get("query").oninput();
      return get("count").textContent;
    },
  };
}

test("an incomplete cache cannot verify itself or supply unchanged subtrees", async () => {
  const cache = new Map();
  await dashboard(build, () => latest, cache);
  const [[key, saved]] = cache;
  const cached = await dashboard(build, offline, cache);
  assert.equal(cached.get("commit").title, latest.sha);
  assert.equal(cached.panel.dataset.state, "stale");
  for (const corrupt of [saved.replace(',"src/bar.cpp"', ""), saved.replace("@new", "@bad")]) {
    assert.notEqual(corrupt, saved);
    cache.set(key, corrupt);
    let baseline;
    const page = await dashboard(build, (snapshot) => {
      baseline = snapshot;
      if (snapshot.sha === latest.sha) return snapshot;
      return offline();
    }, cache);
    assert.equal(baseline.sha, build.sha);
    assert.equal(page.panel.dataset.state, "stale");
    assert.equal(page.get("commit").title, build.sha);
  }
});

test("a new documentation build does not inherit the previous build's cache", async () => {
  const cache = new Map();
  await dashboard(build, () => latest, cache);
  const fresh = { ...build, sha: "d".repeat(40) };
  const page = await dashboard(fresh, offline, cache);
  assert.equal(page.get("commit").title, fresh.sha);
  assert.equal(page.get("version").textContent, "Build");
});

test("unavailable storage or Web Crypto does not block live updates", async () => {
  const cache = new Map();
  await dashboard(build, () => latest, cache);
  for (const [storage, crypto] of [[null, webcrypto], [cache, {}]]) {
    let baseline;
    const page = await dashboard(build, (snapshot) => {
      baseline = snapshot;
      return latest;
    }, storage, crypto);
    assert.equal(baseline.sha, build.sha);
    assert.equal(page.panel.dataset.state, "verified");
    assert.equal(page.get("commit").title, latest.sha);
  }
});

test("files match every rule line, section and pattern but only effective owners", async () => {
  const page = await dashboard(build, () => build);
  page.view("paths");
  for (const query of ["L2", "l4", "Broad", "/src/", "@new"]) {
    assert.equal(page.search(query), "1–1 / 1", query);
  }
  assert.equal(page.search("@old"), "No matching results");
  assert.equal(page.search("L1"), "No matching results");
  page.view("rules");
  assert.equal(page.search("L1"), "No matching results");
  assert.equal(page.search("l12"), "1–1 / 1");
  assert.equal(page.search("@old"), "1–1 / 1");
});

test("removed drill-downs stay empty until restored or explicitly cleared", async () => {
  for (const [view, query, selection] of [
    ["rules", "L2", { rule: "0" }], ["groups", "src", { group: "0" }],
  ]) {
    let data = build;
    const page = await dashboard(build, () => data);
    page.view(view);
    page.search(query);
    page.drill(selection);
    page.get("filter").value = "covered";
    page.search("foo");
    assert.equal(page.get("count").textContent, "1–1 / 1");
    data = { ...latest, files: ["CODEOWNERS", "lib/foo.cpp"], source: "/lib/ @new" };
    await page.get("refresh").onclick();
    assert.equal(page.get("count").textContent, "No matching results");
    assert.equal(page.get("export").disabled, true);
    assert.equal(page.get("filter").value, "covered");
    assert.equal(page.get("query").value, "foo");
    assert.match(page.get("clear").textContent, /removed/i);
    data = build;
    await page.get("refresh").onclick();
    assert.equal(page.get("count").textContent, "1–1 / 1");
    assert.equal(page.get("export").disabled, false);
    page.get("filter").value = "all";
    page.get("clear").onclick();
    assert.equal(page.get("count").textContent, "1–2 / 2");
  }
});

test("a fixed master can recover automatically on the first load", async () => {
  const bad = { ...build, source: "/src/[ab].cpp @alice" };
  const page = await dashboard(bad, () => latest);
  assert.equal(page.panel.dataset.state, "verified");
  assert.equal(page.get("results").hidden, false);
  assert.equal(page.get("error").hidden, true);
  assert.equal(page.get("commit").title, latest.sha);
});

test("an unsupported build keeps refresh available and never verifies the same bad rules", async () => {
  const bad = { ...build, source: "/src/[ab].cpp @alice" };
  let data = bad;
  const page = await dashboard(bad, () => data);
  assert.equal(page.panel.dataset.state, "stale");
  assert.equal(page.get("results").hidden, true);
  assert.match(page.get("status").textContent, /Unsupported.*L1/);
  data = latest;
  await page.get("refresh").onclick();
  assert.equal(page.panel.dataset.state, "verified");
  assert.equal(page.get("results").hidden, false);
  assert.equal(page.get("commit").title, latest.sha);
  data = bad;
  await page.get("refresh").onclick();
  assert.equal(page.panel.dataset.state, "stale");
  assert.equal(page.get("commit").title, latest.sha);
});
