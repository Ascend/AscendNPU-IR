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

// Read one immutable master revision. Publish nothing until the root rules
// and the full set of paths (including submodule pointers) agree.
window.refreshCodeowners = async function (snapshot, signal, build = snapshot) {
  const api = "https://api.gitcode.com/api/v5/repos/Ascend/AscendNPU-IR";
  const validId = (id) => typeof id === "string" && /^[a-f0-9]{40}$/.test(id);

  async function get(path) {
    const response = await fetch(api + path, {
      cache: "no-store", credentials: "omit", referrerPolicy: "no-referrer", signal,
    });
    if (!response.ok) throw new Error(`GitCode HTTP ${response.status}`);
    return response.json();
  }

  const sha = (await get("/branches/master")).commit?.id;
  if (!validId(sha)) throw new Error("Invalid GitCode master revision");
  if (sha === build.sha) return build;
  if (sha === snapshot.sha) return snapshot;

  const dirs = Object.create(null);
  const files = [];
  const links = [];
  const pending = [];
  const unchanged = [];
  let ownersBlob;

  // GitCode does not expose pagination headers to cross-origin scripts.
  // A full page needs another request, including exact multiples of 100.
  async function readTree([prefix, id]) {
    const names = new Set();
    for (let page = 1; ; page++) {
      const data = await get(`/git/trees/${id}?per_page=100&page=${page}`);
      const entries = data.tree;
      if (data.sha !== id || !Array.isArray(entries) || entries.length > 100 ||
          data.truncated || (!entries.length && page === 1)) {
        throw new Error("Invalid or incomplete GitCode tree");
      }
      for (const entry of entries) {
        const { name, mode } = entry;
        if (!validId(entry.sha) || typeof name !== "string" || !name ||
            name === "." || name === ".." || name.includes("/") ||
            entry.path !== name || names.has(name)) {
          throw new Error("Invalid or repeated GitCode tree entry");
        }
        names.add(name);
        const path = prefix + name;
        if (mode === "040000") {
          dirs[path] = entry.sha;
          if (snapshot.dirs[path] === entry.sha) unchanged.push(path + "/");
          else pending.push([path + "/", entry.sha]);
        } else if (mode === "160000") {
          links.push(path);
        } else if (["100644", "100755", "120000"].includes(mode)) {
          files.push(path);
          if (path === "CODEOWNERS") ownersBlob = entry.sha;
        } else {
          throw new Error("Unknown GitCode file mode");
        }
      }
      if (entries.length < 100) return;
    }
  }

  await readTree(["", sha]);
  if (!ownersBlob) throw new Error("CODEOWNERS missing from the root tree");
  const blob = await get(`/contents/CODEOWNERS?ref=${sha}`);
  if (blob.sha !== ownersBlob || blob.encoding !== "base64" ||
      typeof blob.content !== "string") {
    throw new Error("CODEOWNERS does not match the root tree");
  }
  const bytes = Uint8Array.from(atob(blob.content), (c) => c.charCodeAt(0));
  if (bytes.length !== blob.size) throw new Error("Incomplete CODEOWNERS");
  const source = new TextDecoder("utf-8", { fatal: true }).decode(bytes);

  // Keep the request fan-out bounded even for an old documentation build.
  while (pending.length) {
    await Promise.all(pending.splice(0, 4).map(readTree));
  }

  // Reuse only directories still present at the same path with the same
  // Git tree ID. Deleted and renamed subtrees cannot leave stale paths.
  const reused = (path) => unchanged.some((prefix) => path.startsWith(prefix));
  for (const [path, id] of Object.entries(snapshot.dirs)) {
    if (reused(path)) dirs[path] = id;
  }
  return {
    sha, source, dirs,
    files: files.concat(snapshot.files.filter(reused)).sort(),
    links: links.concat(snapshot.links.filter(reused)).sort(),
  };
};
