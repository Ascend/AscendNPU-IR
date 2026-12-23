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

document.addEventListener("DOMContentLoaded", () => {
  const input = document.querySelector("#codeowners-search");
  if (!input) return;

  const cards = [...document.querySelectorAll(".co-card")];
  const empty = document.querySelector("#codeowners-empty");

  input.addEventListener("input", () => {
    const query = input.value.trim().toLowerCase();
    let visibleCards = 0;

    cards.forEach((card) => {
      const rows = [...card.querySelectorAll(".co-rule")];
      const groupMatches = card.dataset.search.includes(query);
      let visibleRows = 0;

      rows.forEach((row) => {
        const visible = !query || groupMatches || row.dataset.search.includes(query);
        row.hidden = !visible;
        if (visible) visibleRows += 1;
      });

      card.hidden = visibleRows === 0;
      if (visibleRows) visibleCards += 1;
    });

    empty.hidden = visibleCards !== 0;
  });
});

document.addEventListener("DOMContentLoaded", async () => {
  const en = !document.documentElement.lang.toLowerCase().startsWith("zh");
  const t = (zh, english) => en ? english : zh;
  const seed = document.querySelector("#co-snapshot");
  const legacy = document.querySelector(".codeowners-dashboard");
  if (!seed) {
    legacy?.before(t("当前构建没有与规则一致的 Git 快照，仅显示文档规则。",
      "No matching Git snapshot is available. Showing the documentation rules only."));
    return;
  }
  const esc = (text) => String(text).replaceAll("&", "&amp;").replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;").replaceAll('"', "&quot;");
  const n = (value) => value.toLocaleString(en ? "en-US" : "zh-CN");
  const percent = (a, b) => (b ? (100 * a / b).toFixed(2) : "0.00") + "%";
  const repo = "https://gitcode.com/Ascend/AscendNPU-IR";
  const cacheKey = "Ascend/AscendNPU-IR:master:coverage-v2";
  const interval = 5 * 60 * 1000;
  const pageSize = 12;
  const build = JSON.parse(seed.textContent);
  let snapshot = build, audit, checked, lastAttempt = 0, poll;
  let view = "groups", page = 0, drill = null, csv;
  const all = t("全部路径", "All paths");
  const covered = t("已覆盖", "Covered");
  const gaps = t("未覆盖", "Uncovered");
  const links = t("子模块指针", "Submodules");
  const rate = t("覆盖率", "Coverage");
  const group = t("功能分组", "Components");
  const owners = t("有效负责人", "Effective owners");
  const total = t("路径数", "Paths");
  const pattern = t("规则", "Rule");
  const panel = document.createElement("section");
  panel.className = "co-live";
  panel.innerHTML = `
    <div class="co-sync">
      <div><b id="co-version"></b> <a id="co-commit" target="_blank" rel="noopener"></a>
        <span id="co-status" role="status"></span></div>
      <button id="co-refresh" type="button" disabled>↻ ${t("刷新", "Refresh")}</button>
    </div>
    <div id="co-error" role="alert" hidden></div>
    <div id="co-results" hidden>
      <div id="co-metrics"></div>
      <p id="co-scope"></p>
      <div class="co-views">
        <button data-view="groups">${group}</button>
        <button data-view="paths">${t("逐文件", "Files")}</button>
        <button data-view="rules">${t("规则明细", "Rules")}</button>
        <button id="co-export" title="${t("导出所有筛选结果", "Export all filtered results")}">↓ CSV</button>
      </div>
      <div class="co-filters">
        <input id="co-query" type="search" autocomplete="off">
        <select id="co-filter" aria-label="${t("筛选", "Filter")}"></select>
      </div>
      <button id="co-clear" hidden></button>
      <div class="co-table-wrap"><table id="co-list"></table></div>
      <div class="co-pages"><span id="co-count" aria-live="polite"></span>
        <button id="co-prev">${t("上一页", "Previous")}</button>
        <button id="co-next">${t("下一页", "Next")}</button>
      </div>
    </div>`;
  seed.after(panel);
  const el = (id) => panel.querySelector("#co-" + id);
  const heading = document.createElement("h2");
  heading.textContent = t("文档构建时的规则", "Rules in this documentation build") + " · " + build.sha.slice(0, 9);
  legacy.before(heading);

  function summary() {
    const { rows, covered: count } = audit;
    const pct = percent(count, rows.length);
    const metric = (name, value, filter) =>
      `<button data-paths="${filter}"><strong>${n(value)}</strong>${name}</button>`;
    el("metrics").innerHTML = `
      <div><strong>${pct}</strong>${rate}<progress value="${count}" max="${rows.length}"></progress></div>
      ${metric(all, rows.length, "all")}${metric(covered, count, "covered")}
      ${metric(gaps, rows.length - count, "gaps")}`;
    const sub = rows.filter((r) => r.link && r.winner).length;
    el("scope").textContent = t(
      `普通文件 ${n(count - sub)} / ${n(snapshot.files.length)} 已覆盖，子模块指针 ${sub} / ${snapshot.links.length}。按最后一条命中规则统计，包含默认负责人。`,
      `Files covered: ${n(count - sub)} / ${n(snapshot.files.length)} · Submodules: ${sub} / ${snapshot.links.length}. Last match wins, including default reviewers.`);
    const commit = el("commit");
    commit.href = repo + "/commit/" + snapshot.sha;
    commit.textContent = snapshot.sha.slice(0, 9);
    commit.title = snapshot.sha;
  }

  function selectView(name, filter = "all", selection = null, query = "") {
    view = name;
    drill = selection;
    page = 0;
    for (const button of panel.querySelectorAll("[data-view]")) {
      button.setAttribute("aria-pressed", button.dataset.view === view);
    }
    const pathFilters = { all, gaps, covered, links: links, multi: t("多重命中", "Multiple matches") };
    const groupFilters = { all: t("全部分组", "All components"), gaps: t("有缺口", "With gaps"),
      none: t("完全未覆盖", "No coverage"), full: t("全部覆盖", "Fully covered") };
    const ruleFilters = { all: t("全部规则", "All rules"), empty: t("无命中", "No matches"),
      shadowed: t("被完全覆盖", "Overridden"), active: t("已生效", "Effective") };
    const filters = { paths: pathFilters, groups: groupFilters, rules: ruleFilters }[view];
    el("filter").replaceChildren(...Object.entries(filters).map(([key, text]) => new Option(text, key)));
    el("filter").value = filter;
    el("query").value = query;
    const label = view === "groups" ? t("搜索分组，如 HIVM", "Search components, e.g. HIVM")
      : t("搜索路径、规则或 @负责人", "Search path, rule or @owner");
    el("query").placeholder = label;
    el("query").setAttribute("aria-label", label);
    el("clear").hidden = !drill;
    const removed = drill?.missing ? t("已移除 · ", "Removed · ") : "";
    el("clear").textContent = drill
      ? removed + (drill.name || "L" + drill.line + " " + drill.pattern) + "  ×" : "";
    render();
  }

  function render() {
    const query = el("query").value.trim().toLowerCase();
    const filter = el("filter").value;
    const found = (items) => !query || items.join(" ").toLowerCase().includes(query);
    const open = (url, text) => `<a href="${esc(url)}" target="_blank" rel="noopener">${esc(text)}</a>`;
    const fileURL = (path) => repo + "/blob/" + snapshot.sha + "/" +
      path.split("/").map(encodeURIComponent).join("/");
    const ruleRef = (rule) => open(fileURL("CODEOWNERS") + "#L" + rule.line, "L" + rule.line);
    const ownerText = (rule) => rule ? rule.owners.join(" ") : "";
    const bare = (row) => !row.winner;
    const lineQuery = /^l\d+$/.test(query);
    const matchesRule = (r) => lineQuery ? query === "l" + r.line : found([r.section, r.pattern]);
    let items, columns, cells, values;
    if (view === "groups") {
      const missing = (g) => g.total - g.covered;
      items = audit.groups.filter((g) => found([g.name]) && ({
        all: true, gaps: missing(g) > 0, none: !g.covered, full: !missing(g),
      })[filter]).sort((a, b) => missing(b) - missing(a) || b.total - a.total);
      columns = [group, total, covered, gaps, rate];
      cells = (g, i) => [
        `<button class="co-jump" data-group="${i}">${esc(g.name)}</button>`, n(g.total), n(g.covered),
        missing(g) ? `<button class="co-jump co-gap" data-gap="${i}">${n(missing(g))}</button>` : "0",
        `<div class="co-rate">${percent(g.covered, g.total)}<progress max="${g.total}" value="${g.covered}"></progress></div>`,
      ];
      values = (g) => [g.name, g.total, g.covered, missing(g), percent(g.covered, g.total)];
    } else if (view === "rules") {
      items = audit.rules.filter((r) => (matchesRule(r) || (!lineQuery && found(r.owners))) && ({
        all: true, active: r.effective > 0, empty: !r.matched, shadowed: r.matched && !r.effective,
      })[filter]);
      columns = [pattern, t("负责人", "Owners"), t("命中", "Matches"), t("生效", "Effective")];
      cells = (r, i) => [
        ruleRef(r) + " " + esc(r.section) + "<code>" + esc(r.pattern) + "</code>", esc(ownerText(r)),
        r.matched ? `<button class="co-jump" data-rule="${i}">${n(r.matched)}</button>` : "0", n(r.effective),
      ];
      values = (r) => ["L" + r.line, r.section, r.pattern, ownerText(r), r.matched, r.effective];
    } else {
      items = audit.rows.filter((r) => {
        if (drill?.missing) return false;
        if (drill && (drill.name ? drill.name !== r.group : !r.matches.includes(drill))) return false;
        if (!({ all: true, gaps: bare(r), covered: !!r.winner, links: r.link, multi: r.matches.length > 1 })[filter]) return false;
        // Rule searches include overridden matches. Owners describe the winner only.
        if (lineQuery) return r.matches.some(matchesRule);
        if (query.startsWith("@")) return found([ownerText(r.winner)]);
        return found([r.path, r.group, ownerText(r.winner)]) || r.matches.some(matchesRule);
      });
      columns = [t("路径", "Path"), owners, t("命中顺序", "Match order")];
      cells = (r) => [
        (r.link ? esc(r.path) : open(fileURL(r.path), r.path)) + "<small>" + esc(r.group) + "</small>",
        r.winner ? esc(ownerText(r.winner)) : `<span class="co-gap">${gaps}</span>`,
        r.matches.map(ruleRef).join(" → ") + (r.winner ? "<code>" + esc(r.winner.pattern) + "</code>" : "—"),
      ];
      values = (r) => [r.path, r.group, r.winner ? covered : gaps, ownerText(r.winner),
        r.matches.map((m) => "L" + m.line).join(" → "), r.winner?.pattern || ""];
    }

    const headers = { groups: columns, rules: ["Line", "Section", "Pattern", "Owners", "Matched", "Effective"],
      paths: ["Path", "Group", "Status", "Owners", "Match order", "Effective pattern"] }[view];
    csv = () => [headers, ...items.map(values)];
    const start = page * pageSize;
    const batch = items.slice(start, start + pageSize);
    const table = el("list");
    table.innerHTML = "<thead><tr>" + columns.map((c) => `<th>${c}</th>`).join("") +
      "</tr></thead><tbody>" + batch.map((item, i) => "<tr>" +
        cells(item, i).map((c) => `<td>${c}</td>`).join("") + "</tr>").join("") + "</tbody>";
    table.onclick = (e) => {
      const button = e.target.closest("button");
      if (!button) return;
      const { group, gap, rule } = button.dataset;
      selectView("paths", gap !== undefined ? "gaps" : "all", batch[group ?? gap ?? rule]);
    };
    el("count").textContent = items.length ? `${n(start + 1)}–${n(start + batch.length)} / ${n(items.length)}`
      : t("没有符合条件的记录", "No matching results");
    el("prev").disabled = page === 0;
    el("next").disabled = start + pageSize >= items.length;
    el("export").disabled = !items.length;
  }

  el("prev").onclick = () => { page--; render(); };
  el("next").onclick = () => { page++; render(); };
  el("query").oninput = el("filter").onchange = () => { page = 0; render(); };
  el("clear").onclick = () => selectView("paths", el("filter").value);
  panel.addEventListener("click", (event) => {
    const { view, paths } = event.target.closest("button")?.dataset || {};
    if (view) selectView(view);
    if (paths) selectView("paths", paths);
  });

  el("export").onclick = () => {
    const quote = (value) => {
      // Quote untrusted spreadsheet formulas as literal text.
      const text = String(value).replace(/^[\s]*[=+\-@]/, "'$&");
      return '"' + text.replaceAll('"', '""') + '"';
    };
    const text = csv().map((row) => row.map(quote).join(",")).join("\r\n");
    const url = URL.createObjectURL(new Blob(["\uFEFF", text], { type: "text/csv;charset=utf-8" }));
    const download = document.createElement("a");
    download.href = url;
    download.download = `CODEOWNERS-${snapshot.sha.slice(0, 9)}-${view}.csv`;
    download.click();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  };

  const refresh = el("refresh");
  const status = el("status");
  const version = el("version");
  const time = () => new Date(checked).toLocaleString();
  function show(data) {
    const next = window.codeownersCoverage(data);
    const query = el("query").value;
    const filter = el("filter").value || "all";
    const selection = drill?.name ? next.groups.find((g) => g.name === drill.name)
      : drill && next.rules.find((r) => r.pattern === drill.pattern);
    snapshot = data;
    audit = next;
    summary();
    // Never widen a removed drill-down to the whole repository on refresh.
    selectView(view, filter, selection || (drill && { ...drill, missing: true }), query);
    el("error").hidden = true;
    el("results").hidden = false;
  }

  // Detect storage corruption before reusing cached directory IDs or paths.
  // Browsers without Web Crypto can still use the build and live updates.
  async function checksum(payload) {
    const bytes = new TextEncoder().encode(JSON.stringify(payload));
    const digest = await crypto.subtle.digest("SHA-256", bytes);
    return Array.from(new Uint8Array(digest), (b) => b.toString(16).padStart(2, "0")).join("");
  }

  async function sync() {
    if (refresh.disabled) return;
    clearTimeout(poll);
    lastAttempt = Date.now();
    refresh.disabled = true;
    status.textContent = t("正在核对 master…", "Checking master…");
    const request = new AbortController();
    const timer = setTimeout(() => request.abort(), 90000);
    try {
      const data = await window.refreshCodeowners(snapshot, request.signal, build);
      if (!audit || data.sha !== snapshot.sha) show(data);
      checked = Date.now();
      version.textContent = "master";
      status.textContent = t("已核验 ", "Checked ") + time() + t(" · 每 5 分钟检查", " · Every 5 min");
      panel.dataset.state = "verified";
      try {
        const payload = { build: build.sha, checked, snapshot: snapshot === build ? null : snapshot };
        localStorage.setItem(cacheKey, JSON.stringify({ payload, digest: await checksum(payload) }));
      } catch { /* Quota limits and private browsing do not block updates. */ }
    } catch (error) {
      request.abort();
      panel.dataset.state = "stale";
      version.textContent = checked ? t("历史快照", "Cached") : t("文档快照", "Build");
      status.textContent = t("无法核实最新版本", "Update failed") +
        (checked ? t(" · 上次核验 ", " · Last checked ") + time() : "") + " · " + error.message;
    } finally {
      clearTimeout(timer);
      refresh.disabled = false;
      poll = setTimeout(checkVisible, interval);
    }
  }

  try {
    const cache = JSON.parse(localStorage.getItem(cacheKey));
    const payload = cache?.payload;
    if (payload?.build === build.sha && Number.isFinite(payload.checked) &&
        (payload.snapshot === null || /^[0-9a-f]{40}$/.test(payload.snapshot?.sha)) &&
        cache.digest === await checksum(payload)) {
      show(payload.snapshot ?? build);
      checked = payload.checked;
    }
  } catch { /* Start from the documentation build if storage is unavailable. */ }
  version.textContent = checked ? t("历史快照", "Cached") : t("文档快照", "Build");
  if (!audit) {
    try {
      show(build);
    } catch (error) {
      el("error").textContent = t("未计算覆盖率 · ", "Coverage unavailable · ") + error.message;
      el("error").hidden = false;
      el("results").hidden = true;
    }
  }
  refresh.disabled = false;
  refresh.onclick = sync;
  const checkVisible = () => {
    if (!document.hidden && Date.now() - lastAttempt >= interval) sync();
  };
  document.addEventListener("visibilitychange", checkVisible);
  window.addEventListener("online", sync);
  return sync();
});
