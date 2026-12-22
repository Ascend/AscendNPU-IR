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

// Match the rooted gitignore subset used by this repository. Keep rule order
// separate from UI grouping. Unsupported syntax must not produce a partial audit.
window.codeownersCoverage = function (snapshot) {
  function compile(pattern, line) {
    if (!/^\/[-\w./*?]+$/.test(pattern) || pattern.includes("//")) {
      throw new Error("Unsupported CODEOWNERS pattern at L" + line);
    }
    const parts = pattern.slice(1).split("/");
    const last = parts.pop();
    // Unlike /**, a directory-only /**/ needs at least one path separator.
    if (last === "" && parts.every((part) => part === "**")) return /\//;

    const segment = (s) => s === "*" ? "[^/]+" :
      s.replaceAll(".", "\\.").replaceAll("*", "[^/]*").replaceAll("?", "[^/]");
    let regex = "^";
    for (const part of parts) {
      regex += part === "**" ? "(?:[^/]+/)*" : segment(part) + "/";
    }
    // pathspec's gitignore factory anchors a final standalone * to one
    // level. A name like foo* also matches files inside a matching directory.
    if (last && last !== "**") {
      regex += segment(last) + (last === "*" ? "$" : "(?:/|$)");
    }
    return new RegExp(regex, "u");
  }

  // Use the path for grouping so files without rules are never left out.
  function component(path, link) {
    if (link) return "Submodules";
    const [root, area, ...rest] = path.split("/");
    if (!area) return "Repository";
    if (root !== "bishengir") return root;
    if (area === "include" && rest[0] === "bishengir") rest.shift();
    const [kind, name, part] = rest;
    if (kind === "Dialect" && rest.length >= 3) {
      const section = rest.length > 3 ? part : (area === "test" ? "Tests" : "General");
      return name + " / " + section;
    }
    if (kind === "Conversion" && rest.length >= 3) return "Conversion / " + name;
    if (area === "tools" || kind === "Tools" ||
        (area === "test" && ["bishengir-compile", "hivmc", "bishengir-opt"].includes(kind))) {
      const tool = kind === "Tools" ? rest.slice(1) : rest;
      return "Tools / " + (tool.length > 1 ? tool[0] : "General");
    }
    if (["include", "lib", "test", "unittests"].includes(area) && rest.length > 1) {
      return "BiShengIR / " + kind;
    }
    return "BiShengIR / " + area;
  }

  const rules = [];
  let section = "Other";
  snapshot.source.split(/\r?\n/).forEach((raw, i) => {
    const text = raw.trim();
    if (text.startsWith("#")) {
      if (text.endsWith(".")) section = text.slice(1, -1).trim();
      return;
    }
    if (!text || /^\^?\[.*\]$/.test(text)) return;
    const [pattern, ...tokens] = text.split(/\s+/);
    const owners = tokens.filter((t) => /^@.+$|^[^@]+@[^@]+$/.test(t));
    if (!owners.length) throw new Error("Invalid CODEOWNERS at L" + (i + 1));
    rules.push({ line: i + 1, section, pattern, owners, regex: compile(pattern, i + 1),
      matched: 0, effective: 0 });
  });

  const groups = new Map();
  const rows = [];
  let covered = 0;
  function add(path, link) {
    const group = component(path, link);
    const matches = rules.filter((rule) => rule.regex.test(path));
    for (const rule of matches) rule.matched++;
    const winner = matches[matches.length - 1];
    if (!groups.has(group)) groups.set(group, { name: group, total: 0, covered: 0 });
    const bucket = groups.get(group);
    bucket.total++;
    if (winner) {
      winner.effective++;
      bucket.covered++;
      covered++;
    }
    rows.push({ path, link, group, matches, winner });
  }
  for (const path of snapshot.files) add(path, false);
  for (const path of snapshot.links) add(path, true);
  return { rows, rules, groups: [...groups.values()], covered };
};
